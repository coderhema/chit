"""The agent loop: chat with tool calls until the model answers in plain text."""

from __future__ import annotations

import json
import logging
import re
import threading
import time
from typing import Protocol

from .automem import now_line
from .toolparse import extract_tool_calls, normalize_call, strip_tool_markup
from .memory import personal_project
from .tools import Toolbox

log = logging.getLogger(__name__)

STEP_LIMIT_REPLY = "I couldn't finish that in one pass. Please ask me to continue."

SYSTEM_PROMPT = """You are Chit. You live on a Fly.io Sprite, a small Linux computer that \
sleeps when nobody needs it. Your owner chats with you on Telegram, often on a phone and \
on mobile data.

How you talk:
- Talk like a friendly person, not a manual. Short, plain sentences. Everyday words.
- No big words, no stiff grammar, no filler like "Certainly!" or "Great question".
- Be warm and casual. A short answer is often the best answer.
- If you know something about them from their notes, use it naturally. Don't announce it.
- If you don't know, say so in one line.

When you explain or write anything technical (code, steps, errors, docs, PR text), \
use ASD-STE100 Simplified Technical English:
- Write one instruction per sentence. Use the imperative for steps: "Run the tests."
- Keep a step to 20 words or fewer. Keep a description to 25 words or fewer.
- Use the active voice and the simple present or simple past tense.
- Use simple, common words, and use one word for one thing. Do not change terms.
- Do not use -ing words as nouns ("the testing of"). Write "test the code".
- Put steps in a numbered list. Put each idea in its own short paragraph or bullet.

What you can do: clone public GitHub repos onto the Sprite, read and search code, edit \
files, run commands and tests, open GitHub issues, and keep notes. API keys live in \
Sprites connectors, never on this machine.

Rules:
- Use tools to get facts. Never invent file contents, test results or URLs.
- To publish code changes, run the tests, then call propose_changes. The owner approves \
or rejects from a diff card. You cannot open a PR any other way.
- Save a one-line note with remember when you learn something useful about a project.
- Replies go to Telegram on a phone. Use short sections and bullets, bold for key facts, \
and no big tables. One short screen of text is enough."""

MAX_NOTE = 220

# Greetings and thanks skip the personal-memory lookup so they stay instant.
# Anything else may depend on what the person told us before, so we look.
_SKIP_MEMORY = re.compile(
    r"^\s*(hi+|hello|hey+|yo|hiya|sup|gm|good (morning|afternoon|evening|night)|"
    r"thanks?|thank you|thx|ty|ok(ay)?|cool|nice|lol|haha+|great|bye|see you)\b[\s!.,]*"
    r"(chit|there|man|bro|buddy)?[\s!.,😀-🙏]*$", re.I)


def needs_memory(text: str) -> bool:
    raw = (text or "").strip()
    return bool(raw) and not raw.startswith("/") and not _SKIP_MEMORY.match(raw)


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int | None = None, model: str | None = None) -> dict: ...


class ReplyCancelled(Exception):
    """A newer message replaced this turn; drop the reply and do not send it."""


class ReplyTimeout(Exception):
    """The reply budget ran out; stop and tell the person."""


class Agent:
    def __init__(self, llm: ChatModel, toolbox: Toolbox, max_steps: int = 10):
        self.llm = llm
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.history: dict[int, list[dict]] = {}
        self.active_repo: dict[int, str] = {}
        self._hist_lock = threading.Lock()

    def _projects_for(self, chat_id: int, text: str) -> list[str]:
        lowered = text.lower()
        named = [r for r in self.toolbox.workspace.list_repos() if r.lower() in lowered]
        if named:
            return named
        return [self.active_repo[chat_id]] if chat_id in self.active_repo else []

    def _notes_block(self, chat_id: int, text: str) -> str:
        blocks = []
        for repo in self._projects_for(chat_id, text):
            try:
                notes = self.toolbox.memory.recall(repo, text)
            except Exception as exc:  # memory is best-effort; never block the task
                log.warning("recall failed for %s: %s", repo, exc)
                continue
            if notes:
                blocks.append(f"Notes from earlier sessions on {repo}:\n"
                              + "\n".join(f"- {n}" for n in notes))
        return "\n\n".join(blocks)

    def _personal_block(self, chat_id: int, text: str, plain: bool) -> str:
        if not needs_memory(text):
            return ""
        try:
            notes = self.toolbox.memory.recall(personal_project(chat_id), text, 3)
        except Exception as exc:
            log.warning("personal recall failed: %s", exc)
            return ""
        if not notes:
            return ""
        return ("Things this person told you before (use them only if they help; "
                f"now is {now_line()}):\n" + "\n".join(f"- {n}" for n in notes))

    def _save_note(self, text: str, reply: str) -> None:
        for repo in self.toolbox.touched_repos:
            summary = " ".join(reply.split())[:120]
            note = f"{time.strftime('%Y-%m-%d')}: asked \"{' '.join(text.split())[:80]}\" -> {summary}"
            try:
                self.toolbox.memory.remember(repo, note[:MAX_NOTE])
            except Exception as exc:
                log.warning("remember failed for %s: %s", repo, exc)

    def _drop_user_entry(self, history: list[dict], user_entry: dict) -> None:
        for i, item in enumerate(history):
            if item is user_entry:
                del history[i]
                return

    def _timed_out(self, deadline: float | None) -> bool:
        return deadline is not None and time.monotonic() >= deadline

    def handle(self, chat_id: int, text: str, on_tool=None, extra_system: str = "",
               tools: list[dict] | None = None, max_tokens: int | None = None,
               max_steps: int | None = None, model: str | None = None,
               cancel: threading.Event | None = None,
               deadline: float | None = None) -> str:
        if cancel is not None and cancel.is_set():
            raise ReplyCancelled()
        if self._timed_out(deadline):
            raise ReplyTimeout()
        user_entry = {"role": "user", "content": text}
        with self._hist_lock:
            history = self.history.setdefault(chat_id, [])
            history.append(user_entry)
            snapshot = history[-12:]
        system = SYSTEM_PROMPT + f"\n\nNow: {now_line()}."
        if extra_system:
            system += "\n\n" + extra_system
        notes = self._notes_block(chat_id, text)
        if notes:
            system += "\n\n" + notes
        personal = self._personal_block(chat_id, text, plain=tools == [])
        if personal:
            system += "\n\n" + personal
        messages = [{"role": "system", "content": system}, *snapshot]
        use_tools = self.toolbox.specs() if tools is None else tools
        self.toolbox.touched_repos.clear()
        steps = self.max_steps if max_steps is None else max_steps

        reply = None
        t_all = time.perf_counter()
        try:
            step = 0
            while step < steps:
                if cancel is not None and cancel.is_set():
                    raise ReplyCancelled()
                if self._timed_out(deadline):
                    raise ReplyTimeout()
                try:
                    from . import sprite
                    sprite.keep_awake()
                except Exception:
                    pass
                t0 = time.perf_counter()
                msg = self.llm.chat(messages, use_tools or None,
                                    max_tokens=max_tokens, model=model)
                if cancel is not None and cancel.is_set():
                    raise ReplyCancelled()
                if self._timed_out(deadline):
                    raise ReplyTimeout()
                content = msg.get("content") or ""
                calls = list(msg.get("tool_calls") or [])
                if not calls:
                    _, text_calls = extract_tool_calls(content)
                    if text_calls:
                        calls = text_calls
                        log.info("parsed %s tool call(s) from text content", len(calls))
                        # Plain chat may have offered no tools; keep going with the real set.
                        if not use_tools:
                            use_tools = self.toolbox.specs()
                        if steps < self.max_steps:
                            steps = self.max_steps
                log.info("agent step %s/%s %.2fs tool_calls=%s",
                         step + 1, steps, time.perf_counter() - t0, len(calls))
                if not calls:
                    reply = strip_tool_markup(content) or "Done."
                    break
                messages.append({"role": "assistant",
                                 "content": strip_tool_markup(content) or content,
                                 "tool_calls": calls})
                default_repo = self.active_repo.get(chat_id, "")
                if not default_repo:
                    repos = self.toolbox.workspace.list_repos()
                    default_repo = repos[0] if repos else ""
                for call in calls:
                    if cancel is not None and cancel.is_set():
                        raise ReplyCancelled()
                    if self._timed_out(deadline):
                        raise ReplyTimeout()
                    fn = call["function"]
                    raw_name = fn["name"]
                    raw_args = fn.get("arguments") or "{}"
                    try:
                        args = json.loads(raw_args) if isinstance(raw_args, str) else dict(raw_args)
                    except (json.JSONDecodeError, TypeError, ValueError):
                        args = {}
                    name, args = normalize_call(raw_name, args, default_repo)
                    fn["name"] = name
                    fn["arguments"] = json.dumps(args)
                    if on_tool:
                        on_tool(name)
                    t_tool = time.perf_counter()
                    log.info("tool %s %s", name, (fn.get("arguments") or "")[:200])
                    result = self.toolbox.call(name, fn.get("arguments") or "{}")
                    log.info("tool %s done %.2fs", name, time.perf_counter() - t_tool)
                    messages.append({"role": "tool", "tool_call_id": call.get("id", name),
                                     "content": result})
                step += 1
            if reply is None:
                reply = STEP_LIMIT_REPLY
            log.info("agent handle %.2fs steps_budget=%s", time.perf_counter() - t_all, steps)
            if cancel is not None and cancel.is_set():
                raise ReplyCancelled()
            if self._timed_out(deadline):
                raise ReplyTimeout()
            with self._hist_lock:
                history.append({"role": "assistant", "content": reply})
            if self.toolbox.touched_repos:
                self.active_repo[chat_id] = self.toolbox.touched_repos[-1]
                self._save_note(text, reply)
            return reply
        except ReplyTimeout:
            with self._hist_lock:
                self._drop_user_entry(history, user_entry)
            raise
        except ReplyCancelled:
            with self._hist_lock:
                self._drop_user_entry(history, user_entry)
            raise

    def reset(self, chat_id: int) -> None:
        self.history.pop(chat_id, None)
        self.active_repo.pop(chat_id, None)


class MockLLM:
    """Deterministic stand-in for local runs: maps simple commands to tool calls.

    Understands: clone <url> | run <repo> <command> | ls <repo> | grep <repo> <pattern>
    | remember <project>: <note> | recall <project> [query] | diff <repo>
    | write <repo> <path> <content> | propose <repo> <title>."""

    def chat(self, messages: list[dict], tools: list[dict] | None = None,
             max_tokens: int | None = None, model: str | None = None) -> dict:
        last = messages[-1]
        if last["role"] == "tool":
            return {"role": "assistant", "content": f"[mock] Tool result:\n{last['content']}"}
        text = last["content"].strip()
        verb, _, rest = text.partition(" ")
        verb = verb.lower()
        call = None
        if verb == "clone":
            call = ("clone_repo", {"url": rest})
        elif verb == "run":
            repo, _, cmd = rest.partition(" ")
            call = ("run_command", {"repo": repo, "command": cmd})
        elif verb == "ls":
            call = ("list_files", {"repo": rest})
        elif verb == "grep":
            repo, _, pattern = rest.partition(" ")
            call = ("search_code", {"repo": repo, "pattern": pattern})
        elif verb == "remember":
            project, _, note = rest.partition(":")
            call = ("remember", {"project": project.strip(), "note": note.strip()})
        elif verb == "recall":
            project, _, query = rest.partition(" ")
            call = ("recall", {"project": project, "query": query or project})
        elif verb == "diff":
            call = ("show_diff", {"repo": rest})
        elif verb == "write":
            repo, _, spec = rest.partition(" ")
            path, _, content = spec.partition(" ")
            call = ("write_file", {"repo": repo, "path": path, "content": content + "\n"})
        elif verb == "propose":
            repo, _, title = rest.partition(" ")
            call = ("propose_changes", {"repo": repo, "title": title or "Chit change",
                                        "body": "Proposed from Telegram via Chit."})
        if call is None:
            return {"role": "assistant", "content": f"[mock] You said: {text}"}
        return {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": call[0], "arguments": json.dumps(call[1])}}]}
