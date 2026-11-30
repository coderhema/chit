"""Provider clients. Each takes a base URL that is either a Sprites gateway URL
(no key needed) or the provider's own URL plus a key for local runs."""

from __future__ import annotations

import logging
import time
from typing import Any

from .http import HttpError, JsonClient, Transport, urllib_transport
from .telegram_html import TELEGRAM_LIMIT, chunk_html, strip_markdown, to_html

log = logging.getLogger(__name__)


def chunk_text(text: str, limit: int = TELEGRAM_LIMIT) -> list[str]:
    """Split text into Telegram-sized chunks, preferring line breaks."""
    text = text or "(empty)"
    chunks: list[str] = []
    while len(text) > limit:
        cut = text.rfind("\n", 0, limit)
        if cut <= 0:
            cut = limit
        chunks.append(text[:cut])
        text = text[cut:].lstrip("\n")
    chunks.append(text)
    return chunks



def _is_html_parse_error(exc: HttpError) -> bool:
    if exc.status != 400:
        return False
    body = (exc.body or "").lower()
    return "parse" in body or "entities" in body or "entity" in body


def _keyboard_button(btn: tuple) -> dict:
    """A callback button (label, data) or a Mini App button (label, 'web_app', url)."""
    if len(btn) >= 3 and btn[1] == "web_app":
        return {"text": btn[0], "web_app": {"url": btn[2]}}
    return {"text": btn[0], "callback_data": btn[1]}


class Telegram(JsonClient):
    def send_message(self, chat_id: int, text: str) -> None:
        self._send_formatted(chat_id, text)

    def send_card(self, chat_id: int, text: str, buttons: list[tuple[str, str]],
                  per_row: int | None = None) -> None:
        """Inline buttons: [(label, callback_data), ...]. per_row=1 puts each on its own row."""
        keyboard: list[list[dict]] = []
        n = per_row or len(buttons) or 1
        row: list[dict] = []
        for btn in buttons:
            row.append(_keyboard_button(btn))
            if len(row) >= n:
                keyboard.append(row)
                row = []
        if row:
            keyboard.append(row)
        self._send_formatted(chat_id, text, extra={"reply_markup": {"inline_keyboard": keyboard}})

    def _send_formatted(self, chat_id: int, text: str, extra: dict | None = None) -> None:
        """Send markdown as Telegram HTML; fall back to stripped plain text on 400."""
        source = text if text else "(empty)"
        try:
            self._post_parts(chat_id, chunk_html(to_html(source)), "HTML", extra)
        except HttpError as exc:
            if not _is_html_parse_error(exc):
                raise
            log.warning("telegram rejected HTML, falling back to plain text")
            self._post_parts(chat_id, chunk_text(strip_markdown(source)), None, extra)

    def _post_parts(self, chat_id: int, parts: list[str], parse_mode: str | None,
                    extra: dict | None) -> None:
        for i, part in enumerate(parts):
            body: dict = {"chat_id": chat_id, "text": part or "(empty)",
                          "disable_web_page_preview": True}
            if parse_mode:
                body["parse_mode"] = parse_mode
            if extra and i == 0:
                body.update(extra)
            self.request("POST", "sendMessage", body)

    def answer_callback(self, callback_id: str, text: str = "") -> None:
        self.request("POST", "answerCallbackQuery", {"callback_query_id": callback_id, "text": text})

    def send_typing(self, chat_id: int) -> None:
        self.request("POST", "sendChatAction", {"chat_id": chat_id, "action": "typing"})

    def send_sticker(self, chat_id: int, file_id: str) -> None:
        self.request("POST", "sendSticker", {"chat_id": chat_id, "sticker": file_id})

    def set_message_reaction(self, chat_id: int, message_id: int, emoji: str) -> None:
        self.request("POST", "setMessageReaction", {
            "chat_id": chat_id, "message_id": message_id,
            "reaction": [{"type": "emoji", "emoji": emoji}]})

    def delete_message(self, chat_id: int, message_id: int) -> None:
        self.request("POST", "deleteMessage", {"chat_id": chat_id, "message_id": message_id})

    def edit_message(self, chat_id: int, message_id: int, text: str) -> None:
        source = text if text else "(empty)"
        body = {"chat_id": chat_id, "message_id": message_id, "disable_web_page_preview": True}
        try:
            self.request("POST", "editMessageText",
                         {**body, "text": to_html(source), "parse_mode": "HTML"})
        except HttpError as exc:
            if not _is_html_parse_error(exc):
                raise
            log.warning("telegram rejected HTML on edit, falling back to plain text")
            self.request("POST", "editMessageText", {**body, "text": strip_markdown(source)})

    def set_webhook(self, url: str, secret: str) -> Any:
        return self.request("POST", "setWebhook", {
            "url": url, "secret_token": secret, "allowed_updates": ["message", "callback_query"],
            "drop_pending_updates": True})

    def get_me(self) -> Any:
        return self.request("GET", "getMe")

    def set_my_commands(self, commands: list[dict], scope: dict | None = None) -> Any:
        body: dict[str, Any] = {"commands": commands}
        if scope:
            body["scope"] = scope
        return self.request("POST", "setMyCommands", body)

    def get_my_commands(self, scope: dict | None = None) -> Any:
        body: dict[str, Any] = {}
        if scope:
            body["scope"] = scope
        return self.request("POST", "getMyCommands", body)

    def set_chat_menu_button(self, menu_button: dict | None = None) -> Any:
        body: dict[str, Any] = {}
        if menu_button:
            body["menu_button"] = menu_button
        return self.request("POST", "setChatMenuButton", body)


class LLM(JsonClient):
    """OpenAI-compatible chat + embeddings (NVIDIA NIM)."""

    def __init__(self, base_url: str, model: str, embed_model: str, api_key: str = "",
                 transport: Transport = urllib_transport, timeout: float = 60):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        super().__init__(base_url, headers, transport, timeout=timeout)
        self.model = model
        self.embed_model = embed_model

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int | None = None, model: str | None = None) -> dict:
        use_model = model or self.model
        body: dict[str, Any] = {"model": use_model, "messages": messages,
                                "temperature": 0.2,
                                "max_tokens": 4096 if max_tokens is None else max_tokens}
        if tools:
            body["tools"] = tools
            body["tool_choice"] = "auto"
        t0 = time.perf_counter()
        resp = self.request("POST", "chat/completions", body)
        dt = time.perf_counter() - t0
        usage = resp.get("usage") or {}
        details = usage.get("completion_tokens_details") or {}
        msg = resp["choices"][0]["message"]
        log.info(
            "llm chat model=%s %.2fs prompt=%s completion=%s reasoning=%s tools=%s finish=%s",
            use_model, dt, usage.get("prompt_tokens"), usage.get("completion_tokens"),
            details.get("reasoning_tokens"), bool(tools),
            (resp.get("choices") or [{}])[0].get("finish_reason"))
        return msg

    def list_models(self) -> list[str]:
        resp = self.request("GET", "models")
        return [m["id"] for m in resp.get("data", []) if m.get("id")]

    def embed(self, text: str, input_type: str) -> list[float]:
        resp = self.request("POST", "embeddings", {
            "model": self.embed_model, "input": [text],
            "input_type": input_type, "encoding_format": "float", "truncate": "END"})
        return resp["data"][0]["embedding"]


class GitHub(JsonClient):
    def __init__(self, base_url: str, token: str = "", transport: Transport = urllib_transport):
        headers = {"Accept": "application/vnd.github+json",
                   "X-GitHub-Api-Version": "2022-11-28",
                   "User-Agent": "chit-agent"}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        super().__init__(base_url, headers, transport)

    def create_issue(self, repo: str, title: str, body: str) -> dict:
        return self.request("POST", f"repos/{repo}/issues", {"title": title, "body": body})

    def get_ref_sha(self, repo: str, branch: str) -> str:
        return self.request("GET", f"repos/{repo}/git/ref/heads/{branch}")["object"]["sha"]

    def get_commit_tree(self, repo: str, sha: str) -> str:
        return self.request("GET", f"repos/{repo}/git/commits/{sha}")["tree"]["sha"]

    def create_blob(self, repo: str, content_b64: str) -> str:
        return self.request("POST", f"repos/{repo}/git/blobs",
                            {"content": content_b64, "encoding": "base64"})["sha"]

    def create_tree(self, repo: str, base_tree: str, entries: list[dict]) -> str:
        return self.request("POST", f"repos/{repo}/git/trees",
                            {"base_tree": base_tree, "tree": entries})["sha"]

    def create_commit(self, repo: str, message: str, tree: str, parent: str) -> str:
        return self.request("POST", f"repos/{repo}/git/commits",
                            {"message": message, "tree": tree, "parents": [parent]})["sha"]

    def create_ref(self, repo: str, branch: str, sha: str) -> None:
        self.request("POST", f"repos/{repo}/git/refs", {"ref": f"refs/heads/{branch}", "sha": sha})

    def create_pull(self, repo: str, title: str, head: str, base: str, body: str) -> dict:
        return self.request("POST", f"repos/{repo}/pulls",
                            {"title": title, "head": head, "base": base, "body": body})


class Pinecone(JsonClient):
    """Vector upsert/query through the Sprites Pinecone connector.

    The gateway resolves the index host, so paths are /indexes/<name>/... ."""

    def __init__(self, base_url: str, index: str, api_version: str, api_key: str = "",
                 transport: Transport = urllib_transport):
        headers = {"X-Pinecone-Api-Version": api_version}
        if api_key:
            headers["Api-Key"] = api_key
        super().__init__(base_url, headers, transport)
        self.index = index

    def upsert(self, namespace: str, vec_id: str, values: list[float], metadata: dict) -> None:
        self.request("POST", f"indexes/{self.index}/vectors/upsert", {
            "namespace": namespace,
            "vectors": [{"id": vec_id, "values": values, "metadata": metadata}]})

    def embed(self, text: str, input_type: str, model: str = "multilingual-e5-large") -> list[float]:
        """Pinecone hosted inference (POST /embed). input_type is 'passage' or 'query'."""
        resp = self.request("POST", "embed", {
            "model": model, "parameters": {"input_type": input_type, "truncate": "END"},
            "inputs": [{"text": text}]})
        return resp["data"][0]["values"]

    def query(self, namespace: str, values: list[float], top_k: int = 5) -> list[dict]:
        resp = self.request("POST", f"indexes/{self.index}/query", {
            "namespace": namespace, "vector": values, "topK": top_k, "includeMetadata": True})
        return resp.get("matches", [])


class Jev(JsonClient):
    """TypeSafe AI's Jev decision model (POST /v1/systemone) through the Sprites
    TypeSafeAI connector. Jev isn't a chat model: it answers typed questions
    (noul = yes/no probability, choice, score) about a `state`, with calibrated
    probabilities and confidence."""

    def __init__(self, base_url: str, model: str = "jev-latest", api_key: str = "",
                 transport: Transport = urllib_transport, timeout: float = 20):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        super().__init__(base_url, headers, transport, timeout=timeout)
        self.model = model

    def _path(self) -> str:
        # Accept a base with or without the trailing /v1.
        return "systemone" if self.base_url.endswith("/v1") else "v1/systemone"

    def ask(self, state: Any, questions: dict[str, dict]) -> dict[str, dict]:
        resp = self.request("POST", self._path(),
                            {"model": self.model, "state": state, "questions": questions})
        return (resp or {}).get("answers") or {}


class Apify(JsonClient):
    """Runs Apify's RAG Web Browser Actor through the Sprites Apify connector and
    returns the page as Markdown."""

    ACTOR = "apify~rag-web-browser"

    def __init__(self, base_url: str, api_key: str = "",
                 transport: Transport = urllib_transport, timeout: float = 90):
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        super().__init__(base_url, headers, transport, timeout=timeout)

    def _items(self, query: str, max_results: int = 1, wait_seconds: float = 80,
               sleep=time.sleep) -> list[dict]:
        """Run the RAG Web Browser Actor. `query` may be a URL or a search phrase."""
        run = self.request("POST", f"v2/actors/{self.ACTOR}/runs",
                           {"query": query, "maxResults": max_results,
                            "outputFormats": ["markdown"]})
        run = (run or {}).get("data") or {}
        run_id = run.get("id")
        if not run_id:
            raise RuntimeError("Apify didn't start the run")
        deadline = time.monotonic() + wait_seconds
        while run.get("status") not in {"SUCCEEDED", "FAILED", "ABORTED", "TIMED-OUT"}:
            if time.monotonic() > deadline:
                raise RuntimeError("Apify run took too long")
            sleep(2)
            run = (self.request("GET", f"v2/actor-runs/{run_id}") or {}).get("data") or {}
        if run.get("status") != "SUCCEEDED":
            raise RuntimeError(f"Apify run {run.get('status', 'failed').lower()}")
        items = self.request("GET", f"v2/datasets/{run.get('defaultDatasetId')}/items")
        if isinstance(items, dict):
            items = items.get("data") or items.get("items") or []
        out = []
        for item in (items or []) if isinstance(items, list) else []:
            meta = item.get("metadata") or {}
            url = meta.get("url") or item.get("url") or ""
            out.append({"url": url, "title": meta.get("title") or item.get("title") or "",
                        "markdown": item.get("markdown") or item.get("text") or ""})
        return out

    def fetch_page(self, url: str, wait_seconds: float = 80, sleep=time.sleep) -> dict:
        """{'url', 'title', 'markdown'} for one URL (empty markdown if nothing came back).

        The Sprites Apify connector forwards the async run endpoints only: start a run,
        poll it, then read its dataset. The Actor also accepts a search phrase as `query`."""
        items = self._items(url, 1, wait_seconds, sleep)
        return items[0] if items else {"url": url, "title": "", "markdown": ""}

    def search(self, query: str, max_results: int = 3, wait_seconds: float = 80,
               sleep=time.sleep) -> list[dict]:
        """Web search via the same Actor: query is a search phrase, not a URL."""
        return self._items(query, max_results, wait_seconds, sleep)
