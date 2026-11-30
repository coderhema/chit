"""Wires config into clients, memory, tools and the agent; handles Telegram updates."""

from __future__ import annotations

import dataclasses
import json
import re
import time
from pathlib import Path
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

from . import sprite
from .agent import Agent, MockLLM, ReplyCancelled, ReplyTimeout, STEP_LIMIT_REPLY
from .bot_menu import register_bot_menu
from .clients import LLM, Apify, GitHub, Jev, Pinecone, Telegram
from .config import Config
from .diffstore import DiffStore
from .automem import AutoMemory, worth_checking
from .intent import CHAT, CODE, DIFF, READ_URL, RECALL, REMEMBER, REPOS, SEARCH_WEB, STATUS, route
from .jev_review import review_diff
from .initdata import InitDataError, make_diff_token, valid_diff_token, validate_init_data
from .limits import CHAT as LIMIT_CHAT, CODE as LIMIT_CODE, SEARCH as LIMIT_SEARCH, GuestLimits
from .memory import LocalMemory, Memory, NoMemory, PineconeMemory, personal_project
from .policy import GuestPolicy
from .reader import find_url, read_and_summarize, search_and_summarize
from .stickers import (REACTION_EMOJI, StickerPolicy, classify_reaction, classify_reply,
                       is_plain_chat, load_pack, pack_meta)
from .demofix import (CODE_MAX_STEPS, DEMO_FIX_STEPS, collect_demo_brief,
                      finish_demo_fix, looks_like_demo_fix)
from .toolparse import strip_tool_markup
from .tools import Toolbox
from .workspace import Workspace

log = logging.getLogger(__name__)

# Telegram shows "typing" for about 5s; refresh a bit sooner.
TYPING_PULSE = 4.0
# After a mid-reply message, wait briefly so close-together messages can be combined.
STEER_WAIT = 0.4
CHAT_TIMEOUT = 60.0
CODE_TIMEOUT = 180.0
BUSY_CODE = ("I'm still working on the last coding task. I'll keep going with that. "
             "Send a normal question if you want a chat reply now.")
TIMEOUT_REPLY = "That took too long. Try a shorter request, or ask me again."
CODE_ACK = "On it. I'll send what I find when I'm done."
MINIAPP_V = "3"  # bump to cache-bust Telegram's webview
PLAIN_CHAT_MAX_TOKENS = 256
EXPLAIN_MAX_TOKENS = 700
_EXPLAIN = re.compile(r"\b(explain|how (do|does|can|should) (i|you|it|we)|what is|what are|"
                      r"what's the difference|why does|walk me through|steps? to|write)\b", re.I)


class TypingPulse:
    """Send sendChatAction=typing immediately and keep it alive until stop()."""

    def __init__(self, messenger: "Messenger", chat_id: int, interval: float = TYPING_PULSE):
        self.messenger = messenger
        self.chat_id = chat_id
        self.interval = interval
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> "TypingPulse":
        try:
            self.messenger.send_typing(self.chat_id)
        except Exception:
            pass
        self._thread = threading.Thread(target=self._run, name=f"typing-{self.chat_id}",
                                        daemon=True)
        self._thread.start()
        return self

    def _run(self) -> None:
        while not self._stop.wait(self.interval):
            try:
                self.messenger.send_typing(self.chat_id)
            except Exception:
                return

    def stop(self) -> None:
        self._stop.set()


class ReplyJob:
    """One in-flight reply for a chat. Chat and intent jobs can be cancelled; code cannot."""

    def __init__(self, kind: str, pending: list):
        self.kind = kind  # "chat" | "code" | "callback"
        self.pending = list(pending)  # [(message_id, text, t), ...]
        self.cancel = threading.Event()
        self.finished = threading.Event()
        self.pulse: TypingPulse | None = None
        self.draft: tuple[int, int] | None = None  # partial streamed message, if any


def _steer_prompt(pending: list) -> tuple[str, str]:
    """Latest message, plus optional context from earlier ones in the same burst."""
    latest = pending[-1][1]
    if len(pending) == 1:
        return latest, ""
    earlier = "\n".join(f"- {t}" for _, t, _ in pending[:-1])
    ctx = ("The person sent several messages in a short span. "
           "The latest user message is the main request; use these earlier ones only as context:\n"
           + earlier)
    return latest, ctx


OWNER_HELP = """Chit: your coding agent on a Fly.io Sprite.

You have full access. Try:
- clone https://github.com/coderhema/chit and run the tests in demo/
- fix the failing test
- what do you remember about that repo?

When I change code you get a diff card: Approve opens a real PR, Reject throws it away.
Just talk to me. No commands needed:
- Tell me plans or dates ("my exam is Friday at 9") and I'll keep them.
- Ask "when is my exam?" or "what do you remember about me?"
- Paste a link and I'll sum it up.
Shortcuts: /status /repos /diff /remember /recall /read /reset /model /stickers /help"""

GUEST_HELP = """Chit: a coding agent on a Fly.io Sprite.

You're in guest mode, so we stay in the demo/ folder of coderhema/chit.
Say "fix the failing test in demo" — I'll run the tests, propose a fix,
and send you a diff card. Tap View changes to see the diff.
Approve shows a simulated PR (nothing is pushed).

You can chat, run the demo, and search the web (say "search the web for X"
or paste a link). You cannot push to the real repo or change settings.

Shortcuts: /help /status /repos /diff /remember /recall /read /search /reset"""

GUEST_SYSTEM = """You are talking to a guest, not the owner. Strict limits:
- You may only use the cloned coderhema/chit repo, and only files under demo/.
- The only command you may run is python3 -m unittest (in demo/).
- Do not clone other repos, open issues, or change settings.
- Call propose_changes when the fix is ready. Approve will simulate a PR; nothing is pushed.
- Keep replies to a few short lines."""

APPROVE, REJECT, DIFF, MODEL_CB = "ap", "rj", "df", "md"

# Verified 2026-11-28 on this NIM key (listed on /v1/models and returned a chat completion).
DEFAULT_CHAT_MODEL = "moonshotai/kimi-k3.1-pro"
CURATED_CHAT_MODELS = [
    ("moonshotai/kimi-k3.1-pro", "Kimi K3.1 Pro"),
    ("nvidia/nemotron-3-ultra-550b-a55b", "Nemotron 3 Ultra"),
    ("nvidia/nemotron-3.5-lightning-30b-a3b", "Nemotron 3.5 Lightning"),
    ("poolside/laguna-xs-2.1", "Poolside Laguna"),
]


def _quiet(fn) -> None:
    try:
        fn()
    except Exception:
        log.warning("background warm-up failed", exc_info=True)


def _read_json(path: Path) -> dict:
    if path.is_file():
        try:
            return json.loads(path.read_text())
        except json.JSONDecodeError:
            return {}
    return {}


def _write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1))



class Messenger(Protocol):
    def send_message(self, chat_id: int, text: str) -> None: ...
    def send_card(self, chat_id: int, text: str, buttons: list[tuple],
                  per_row: int | None = None) -> None: ...
    def answer_callback(self, callback_id: str, text: str = "") -> None: ...
    def send_typing(self, chat_id: int) -> None: ...
    def send_sticker(self, chat_id: int, file_id: str) -> None: ...
    def set_message_reaction(self, chat_id: int, message_id: int, emoji: str) -> None: ...
    def delete_message(self, chat_id: int, message_id: int) -> None: ...
    def edit_message(self, chat_id: int, message_id: int, text: str) -> None: ...


class ConsoleMessenger:
    """Prints replies instead of calling Telegram (local simulation)."""

    def __init__(self, quiet: bool = False) -> None:
        self.quiet = quiet
        self.sent: list[tuple[int, str]] = []
        self.cards: list[tuple[int, str, list[tuple[str, str]]]] = []
        self.stickers: list[tuple[int, str]] = []
        self.reactions: list[tuple[int, int, str]] = []
        self.typings: list[int] = []
        self.deleted: list[tuple[int, int]] = []
        self.edits: list[tuple[int, int, str]] = []
        self.events: list[str] = []

    def send_message(self, chat_id: int, text: str) -> None:
        self.events.append("message")
        self.sent.append((chat_id, text))
        if not self.quiet:
            print(f"\n[bot -> {chat_id}]\n{text}\n")

    def send_card(self, chat_id: int, text: str, buttons: list[tuple],
                  per_row: int | None = None) -> None:
        self.events.append("card")
        self.sent.append((chat_id, text))
        self.cards.append((chat_id, text, buttons))
        labels = "  ".join(
            f"[{b[0]} -> {b[2] if len(b) > 2 and b[1] == 'web_app' else b[1]}]" for b in buttons)
        if not self.quiet:
            print(f"\n[bot card -> {chat_id}]\n{text}\n{labels}\n")

    def answer_callback(self, callback_id: str, text: str = "") -> None:
        pass

    def send_typing(self, chat_id: int) -> None:
        self.events.append("typing")
        self.typings.append(chat_id)

    def send_sticker(self, chat_id: int, file_id: str) -> None:
        self.events.append("sticker")
        self.stickers.append((chat_id, file_id))
        if not self.quiet:
            print(f"\n[bot sticker -> {chat_id}] {file_id}\n")

    def set_message_reaction(self, chat_id: int, message_id: int, emoji: str) -> None:
        self.events.append("reaction")
        self.reactions.append((chat_id, message_id, emoji))

    def delete_message(self, chat_id: int, message_id: int) -> None:
        self.events.append("delete")
        self.deleted.append((chat_id, message_id))

    def edit_message(self, chat_id: int, message_id: int, text: str) -> None:
        self.events.append("edit")
        self.edits.append((chat_id, message_id, text))


def with_discovered_connectors(cfg: Config) -> Config:
    """Fill in Pinecone / TypeSafeAI / Apify gateway URLs from the Sprite's connector
    list when .env leaves them empty, so adding a connector in the dashboard is enough."""
    wanted = {"pinecone": "pinecone_api_url", "typesafe": "typesafe_api_url",
              "apify": "apify_api_url"}
    missing = tuple(p for p, f in wanted.items() if not getattr(cfg, f))
    if not missing or cfg.mock_llm:
        return cfg
    found = sprite.discover_connectors(missing)
    if found:
        log.info("discovered connectors: %s", ", ".join(sorted(found)))
    return dataclasses.replace(cfg, **{wanted[p]: url for p, url in found.items()})


def build_memory(cfg: Config) -> Memory:
    local = LocalMemory(cfg.data_dir / "memory.json")
    if cfg.memory_backend == "off":
        return NoMemory()
    if cfg.memory_backend in {"pinecone", "auto"} and cfg.pinecone_api_url and not cfg.mock_llm:
        pc = Pinecone(cfg.pinecone_api_url, cfg.pinecone_index, cfg.pinecone_api_version,
                      cfg.pinecone_api_key)
        return PineconeMemory(pc, fallback=local, embed_model=cfg.pinecone_embed_model)
    return local


def build_jev(cfg: Config) -> Jev | None:
    if not cfg.typesafe_api_url or cfg.mock_llm:
        return None
    return Jev(cfg.typesafe_api_url, cfg.jev_model, cfg.typesafe_api_key)


def build_apify(cfg: Config) -> Apify | None:
    if not cfg.apify_api_url or cfg.mock_llm:
        return None
    return Apify(cfg.apify_api_url, cfg.apify_api_key)


@dataclass
class App:
    cfg: Config
    agent: Agent
    messenger: Messenger
    memory: Memory
    github_enabled: bool
    limits: GuestLimits | None = None
    _llm: object | None = None
    _guest_llm: object | None = None
    sticker_ids: dict = field(default_factory=dict)
    sticker_policy: StickerPolicy = field(default_factory=StickerPolicy)
    diffs: DiffStore | None = None
    _seen: set[int] = field(default_factory=set)
    _locks: dict[int, threading.Lock] = field(default_factory=dict)
    _guests: dict[int, Agent] = field(default_factory=dict)
    jev: Any = None
    apify: Any = None
    last_intent: dict = field(default_factory=dict)
    _automem_obj: Any = None
    _bg: list = field(default_factory=list)
    _steer_lock: threading.Lock = field(default_factory=threading.Lock)
    _chat_jobs: dict = field(default_factory=dict)
    _protected: dict = field(default_factory=dict)
    steer_wait: float = STEER_WAIT
    chat_timeout: float = CHAT_TIMEOUT
    code_timeout: float = CODE_TIMEOUT

    @classmethod
    def from_config(cls, cfg: Config, messenger: Messenger | None = None) -> "App":
        cfg = with_discovered_connectors(cfg)
        llm = None if cfg.mock_llm else LLM(cfg.llm_api_url, cfg.llm_model, cfg.embed_model,
                                            cfg.llm_api_key, timeout=cfg.llm_timeout)
        memory = build_memory(cfg)
        github = GitHub(cfg.github_api_url, cfg.github_token) if cfg.github_api_url else None
        workspace = Workspace(cfg.workspace_dir, cfg.allow_file_urls, cfg.command_timeout,
                              cfg.coauthor_name, cfg.coauthor_email)
        model = llm or MockLLM()
        workspace.coauthor_github = cfg.coauthor_github
        agent = Agent(model, Toolbox(workspace, memory, github), cfg.max_agent_steps)
        if messenger is None:
            messenger = Telegram(cfg.telegram_api_url) if cfg.telegram_api_url else ConsoleMessenger()
        limits = GuestLimits(
            cfg.data_dir / "guest_limits.json",
            chat_per_chat=cfg.guest_daily_limit,
            code_per_chat=cfg.guest_code_daily_limit,
            search_per_chat=cfg.guest_search_daily_limit,
            chat_global=cfg.guest_global_daily_limit,
            code_global=cfg.guest_code_global_daily_limit,
            search_global=cfg.guest_search_global_daily_limit,
        )
        settings = _read_json(cfg.data_dir / "settings.json")
        enabled = cfg.stickers and settings.get("stickers", True)
        app = cls(cfg, agent, messenger, memory, github is not None, limits, model,
                  sticker_ids=load_pack(), sticker_policy=StickerPolicy(enabled=enabled),
                  diffs=DiffStore(cfg.data_dir / "diffs.json"))
        app._guest_llm = model
        app.jev = build_jev(cfg)
        app.apify = build_apify(cfg)
        warm = getattr(memory, "ensure_index", None)
        if callable(warm):  # first Pinecone call is slow; do it before anyone waits
            threading.Thread(target=lambda: _quiet(warm), name="pinecone-warm",
                             daemon=True).start()
        # Owner uses a persisted choice; guests always stay on the env/default model.
        if llm is not None:
            saved = _read_json(cfg.data_dir / "settings.json").get("llm_model")
            if saved:
                llm.model = saved
            app._guest_llm = LLM(cfg.llm_api_url, cfg.llm_model, cfg.embed_model,
                                 cfg.llm_api_key, timeout=cfg.llm_timeout)
        try:
            register_bot_menu(messenger, cfg.owner_chat_id)
        except Exception:
            log.exception("failed to register Telegram command menu")
        return app

    def refresh_connectors(self) -> None:
        """Pick up Pinecone / TypeSafeAI / Apify connectors added after startup."""
        if self.jev is not None and self.apify is not None and self.memory.name == "pinecone":
            return
        cfg = with_discovered_connectors(self.cfg)
        if cfg == self.cfg:
            return
        self.cfg = cfg
        if self.jev is None:
            self.jev = build_jev(cfg)
        if self.apify is None:
            self.apify = build_apify(cfg)
        if self.memory.name != "pinecone":
            memory = build_memory(cfg)
            if memory.name == "pinecone":
                self.memory = memory
                self.agent.toolbox.memory = memory

    # --- status --------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        return {
            "on_sprite": sprite.on_sprite(),
            "llm": "mock" if self.cfg.mock_llm else self.current_model(),
            "model": self.current_model(),
            "memory": self.memory.name,
            "github": self.github_enabled,
            "telegram": bool(self.cfg.telegram_api_url),
            "repos": self.agent.toolbox.workspace.list_repos(),
            "provider_secrets_in_env": self.cfg.secrets_in_env(),
            "guest_mode": self.cfg.guest_mode,
            "stickers": self.sticker_policy.enabled,
            "jev": self.jev is not None,
            "apify": self.apify is not None,
        }

    def status_text(self) -> str:
        s = self.status()
        secrets = s["provider_secrets_in_env"]
        lines = [
            f"Running on a Sprite: {'yes' if s['on_sprite'] else 'no (local)'}",
            f"LLM: {s['model']}" + (" (mock)" if self.cfg.mock_llm else ""),
            f"Memory: {s['memory']}",
            f"GitHub connector: {'on' if s['github'] else 'off'}",
            f"Jev diff check (TypeSafe AI): {'on' if s['jev'] else 'off'}",
            f"Page reader (Apify): {'on' if s['apify'] else 'off'}",
            f"Repos on disk: {', '.join(s['repos']) or 'none'}",
            "Provider secrets in my environment: "
            + (", ".join(secrets) if secrets else "NONE — all calls go through Sprites connectors"),
            f"Stickers: {'on' if s['stickers'] else 'off'}",
        ]
        return "\n".join(lines)

    def stickers_enabled(self) -> bool:
        return self.sticker_policy.enabled

    def set_stickers_enabled(self, on: bool) -> str:
        data = _read_json(self._settings_path())
        data["stickers"] = on
        _write_json(self._settings_path(), data)
        self.sticker_policy.enabled = on
        return "Stickers are on. I'll react with Chit the Chick most of the time." if on else "Stickers are off."

    def _maybe_sticker(self, chat_id: int, moment: str | None) -> None:
        if not moment:
            return
        file_id = self.sticker_ids.get(moment)
        if not file_id or not self.sticker_policy.should_send(chat_id):
            return
        try:
            self.messenger.send_sticker(chat_id, file_id)
            self.sticker_policy.mark_sent(chat_id)
        except Exception:
            log.exception("send_sticker %s failed", moment)

    def _maybe_react(self, chat_id: int, message_id: int | None, text: str) -> None:
        if not self.sticker_policy.enabled or not message_id:
            return
        moment = classify_reaction(text)
        emoji = REACTION_EMOJI.get(moment) if moment else None
        if not emoji or not self.sticker_policy.should_send(chat_id):
            return
        try:
            self.messenger.set_message_reaction(chat_id, message_id, emoji)
        except Exception:
            log.exception("setMessageReaction failed")

    def _settings_path(self) -> Path:
        return self.cfg.data_dir / "settings.json"

    def current_model(self) -> str:
        saved = _read_json(self._settings_path()).get("llm_model")
        return saved or self.cfg.llm_model

    def available_models(self) -> list[tuple[str, str]]:
        """Curated models still listed on the NIM key (or the full list when mock/offline)."""
        curated = list(CURATED_CHAT_MODELS)
        llm = self._llm
        if self.cfg.mock_llm or not isinstance(llm, LLM):
            return curated
        try:
            ids = set(llm.list_models())
            found = [(mid, label) for mid, label in curated if mid in ids]
            return found or curated
        except Exception:
            log.exception("listing NIM models failed")
            return curated

    def set_model(self, model_id: str) -> str:
        model_id = model_id.strip()
        allowed = {mid: label for mid, label in self.available_models()}
        if model_id not in allowed:
            return (f"{model_id} isn't on the available list. "
                    f"Try: {', '.join(allowed)}")
        data = _read_json(self._settings_path())
        data["llm_model"] = model_id
        _write_json(self._settings_path(), data)
        if isinstance(self._llm, LLM):
            self._llm.model = model_id
        label = allowed[model_id]
        return f"Model set to {label} ({model_id}). It will stay selected after a restart."

    def _model_menu(self) -> tuple[str, list[tuple[str, str]]]:
        current = self.current_model()
        buttons = []
        for mid, label in self.available_models():
            mark = "✓ " if mid == current else ""
            buttons.append((f"{mark}{label}", f"{MODEL_CB}:{mid}"))
        text = (f"Current model: {current}\n\n"
                "Tap a model to switch, or send /model <id>. Guests always use the default.")
        return text, buttons

    # --- updates -------------------------------------------------------------
    def is_owner(self, chat_id: int) -> bool:
        if self.cfg.owner_chat_id is not None and chat_id == self.cfg.owner_chat_id:
            return True
        return chat_id in self.cfg.allowed_chat_ids

    def role(self, chat_id: int) -> str:
        """'owner', 'guest', or 'none' (rejected)."""
        if self.is_owner(chat_id):
            return "owner"
        if self.cfg.guest_mode:
            return "guest"
        if not self.cfg.owner_chat_id and not self.cfg.allowed_chat_ids:
            return "owner"  # open access, same as before guest mode existed
        return "none"

    def authorized(self, chat_id: int) -> bool:
        return self.role(chat_id) != "none"

    def _agent_for(self, chat_id: int) -> Agent:
        if self.role(chat_id) != "guest":
            self.agent.toolbox.chat_id = chat_id
            return self.agent
        if chat_id not in self._guests:
            cfg = self.cfg
            policy = GuestPolicy(cfg.guest_repo_url, cfg.guest_subdir, cfg.allow_file_urls)
            workspace = Workspace(cfg.workspace_dir / "guests" / str(chat_id),
                                  cfg.allow_file_urls, cfg.command_timeout,
                                  cfg.coauthor_name, cfg.coauthor_email)
            memory = LocalMemory(cfg.data_dir / "guests" / f"{chat_id}.json")
            box = Toolbox(workspace, memory, github=None, policy=policy, chat_id=chat_id)
            self._guests[chat_id] = Agent(self._guest_llm or self._llm or MockLLM(), box, cfg.max_agent_steps)
        return self._guests[chat_id]

    def _send_user_reply(self, chat_id: int, text: str) -> None:
        """Send a model reply, never raw tool-call markup."""
        clean = strip_tool_markup(text or "")
        if not clean:
            return
        if "<tool_call" in clean.lower() or "</tool_call>" in clean.lower():
            clean = strip_tool_markup(clean)
        if not clean:
            return
        self.messenger.send_message(chat_id, clean)

    def handle_update(self, update: dict) -> None:
        """Process one Telegram update (message or button press) synchronously."""
        update_id = update.get("update_id")
        if update_id is not None:
            if update_id in self._seen:
                return
            self._seen.add(update_id)
        if "callback_query" in update:
            self._handle_callback(update["callback_query"])
            return
        message = update.get("message") or {}
        chat_id = (message.get("chat") or {}).get("id")
        text = (message.get("text") or "").strip()
        message_id = message.get("message_id")
        if chat_id is None or not text:
            return
        if not self.authorized(chat_id):
            self.messenger.send_message(
                chat_id, f"Not authorized. This bot is private. Your chat id is {chat_id}.")
            return

        incoming = (message_id, text, time.monotonic())
        if self._is_code_request(text):
            old = self._cancel_chat_job(chat_id)
            if old is not None:
                old.finished.wait(timeout=5)
            self._run_protected_message(chat_id, text, message_id)
            return
        self._run_steerable_message(chat_id, incoming)

    def _is_code_request(self, text: str) -> bool:
        """Clear coding tasks are protected; slash commands and chat can be steered."""
        if not text or text.startswith("/"):
            return False
        return route(text).action == CODE

    def _discard_draft(self, job: ReplyJob) -> None:
        if not job.draft:
            return
        chat_id, message_id = job.draft
        job.draft = None
        delete = getattr(self.messenger, "delete_message", None)
        if delete:
            try:
                delete(chat_id, message_id)
                return
            except Exception:
                log.exception("could not delete a partial reply")
        edit = getattr(self.messenger, "edit_message", None)
        if edit:
            try:
                edit(chat_id, message_id, "…")
            except Exception:
                log.exception("could not clear a partial reply")

    def _cancel_chat_job(self, chat_id: int) -> ReplyJob | None:
        with self._steer_lock:
            job = self._chat_jobs.get(chat_id)
            if job is None or job.finished.is_set():
                return None
            job.cancel.set()
            if job.pulse is not None:
                job.pulse.stop()
            self._discard_draft(job)
            return job

    def _run_steerable_message(self, chat_id: int, incoming: tuple) -> None:
        message_id, _text, _t = incoming
        with self._steer_lock:
            current = self._chat_jobs.get(chat_id)
            old = None
            if current is not None and not current.finished.is_set():
                current.cancel.set()
                if current.pulse is not None:
                    current.pulse.stop()
                self._discard_draft(current)
                pending = list(current.pending)
                pending.append(incoming)
                old = current
            else:
                pending = [incoming]
            job = ReplyJob("chat", pending)
            self._chat_jobs[chat_id] = job

        if old is not None:
            old.finished.wait(timeout=min(8.0, self.chat_timeout))

        pulse = TypingPulse(self.messenger, chat_id)
        job.pulse = pulse
        try:
            with sprite.hold(f"chat-{chat_id}"):
                sprite.keep_awake()
                pulse.start()
                wait = self.steer_wait if len(job.pending) > 1 else 0.0
                gather_until = time.monotonic() + wait
                while time.monotonic() < gather_until:
                    if job.cancel.is_set():
                        return
                    time.sleep(min(0.05, max(0.0, gather_until - time.monotonic())))
                if job.cancel.is_set():
                    return
                text, extra = _steer_prompt(job.pending)
                latest_id = job.pending[-1][0]
                self.sticker_policy.begin_turn(chat_id)
                if len(job.pending) <= 1:
                    self._maybe_react(chat_id, latest_id, text)
                try:
                    reply, kind = self._respond(
                        chat_id, text, cancel=job.cancel, extra_context=extra,
                        deadline=time.monotonic() + self.chat_timeout)
                except ReplyCancelled:
                    return
                except ReplyTimeout:
                    reply, kind = TIMEOUT_REPLY, "error"
                if job.cancel.is_set():
                    return
                if reply:
                    self._send_user_reply(chat_id, reply)
                for mid, raw, _ in job.pending:
                    try:
                        self._maybe_automem(chat_id, mid, raw)
                    except Exception:
                        log.exception("automem failed after steered reply")
                self._send_new_cards(chat_id)
                self._maybe_sticker(chat_id, classify_reply(text, reply, kind))
                self.sticker_policy.end_turn(chat_id)
        except Exception:
            log.exception("steerable reply failed")
            if not job.cancel.is_set():
                try:
                    self.messenger.send_message(chat_id, "Something went wrong. Please try again.")
                except Exception:
                    log.exception("could not send error reply")
        finally:
            pulse.stop()
            job.finished.set()
            with self._steer_lock:
                if self._chat_jobs.get(chat_id) is job:
                    del self._chat_jobs[chat_id]

    def _run_protected_message(self, chat_id: int, text: str, message_id) -> None:
        lock = self._locks.setdefault(chat_id, threading.Lock())
        if not lock.acquire(blocking=False):
            try:
                self.messenger.send_message(chat_id, BUSY_CODE)
            except Exception:
                log.exception("could not send busy-code reply")
            return
        pulse = TypingPulse(self.messenger, chat_id)
        job = ReplyJob("code", [(message_id, text, time.monotonic())])
        job.pulse = pulse
        with self._steer_lock:
            self._protected[chat_id] = job
        try:
            try:
                with sprite.hold(f"code-{chat_id}"):
                    sprite.keep_awake()
                    pulse.start()
                    try:
                        self.messenger.send_message(chat_id, CODE_ACK)
                    except Exception:
                        log.exception("could not send code ack")
                    self.sticker_policy.begin_turn(chat_id)
                    self._maybe_react(chat_id, message_id, text)
                    try:
                        reply, kind = self._respond(
                            chat_id, text, deadline=time.monotonic() + self.code_timeout)
                    except ReplyTimeout:
                        reply, kind = TIMEOUT_REPLY, "error"
                    if reply:
                        self._send_user_reply(chat_id, reply)
                    self._maybe_automem(chat_id, message_id, text)
                    self._send_new_cards(chat_id)
                    self._maybe_sticker(chat_id, classify_reply(text, reply, kind))
                    self.sticker_policy.end_turn(chat_id)
            except Exception:
                log.exception("protected reply failed")
                try:
                    self.messenger.send_message(chat_id, "Something went wrong. Please try again.")
                except Exception:
                    log.exception("could not send error reply")
            finally:
                pulse.stop()
        finally:
            lock.release()
            job.finished.set()
            with self._steer_lock:
                if self._protected.get(chat_id) is job:
                    del self._protected[chat_id]

    def _send_new_cards(self, chat_id: int) -> None:
        toolbox = self._agent_for(chat_id).toolbox
        while toolbox.new_proposals:
            p = toolbox.new_proposals.pop(0)
            text = f"Review: {p.title}\nRepo: {p.repo}\n\n{p.stat}"
            patch = None
            if self.jev is not None:
                try:
                    patch = toolbox.workspace.patch(p.repo)
                except Exception:
                    log.exception("could not snapshot patch for %s", p.id)
                    patch = ""
                review = review_diff(self.jev, p.title, p.body, p.stat, patch)
                if review:
                    text += "\n\n" + review
            self._maybe_sticker(chat_id, classify_reply("", text, "card"))
            buttons: list[tuple] = [
                ("Approve", f"{APPROVE}:{p.id}"), ("Reject", f"{REJECT}:{p.id}"),
                ("Full diff", f"{DIFF}:{p.id}")]
            if self.cfg.public_url and self.diffs is not None:
                if patch is None:
                    try:
                        patch = toolbox.workspace.patch(p.repo)
                    except Exception:
                        log.exception("could not snapshot patch for %s", p.id)
                        patch = ""
                rec = self.diffs.put(
                    chat_id=chat_id, proposal_id=p.id, repo=p.repo, title=p.title,
                    body=p.body, stat=p.stat, diff=patch, simulate=p.simulate)
                buttons.append(("View changes", "web_app", self._diff_app_url(rec)))
            self.messenger.send_card(chat_id, text, buttons, per_row=3)

    def _handle_callback(self, query: dict) -> None:
        chat_id = ((query.get("message") or {}).get("chat") or {}).get("id")
        callback_id = query.get("id", "")
        action, _, proposal_id = (query.get("data") or "").partition(":")
        if chat_id is None or not self.authorized(chat_id):
            self.messenger.answer_callback(callback_id, "Not authorized.")
            return
        if action == MODEL_CB:
            if not self.is_owner(chat_id):
                self.messenger.answer_callback(callback_id, "Owner only.")
                self.messenger.send_message(chat_id, "That's an owner-only command.")
                return
            result = self.set_model(proposal_id)
            self.messenger.answer_callback(callback_id, "Model updated." if result.startswith("Model set") else "Unavailable.")
            self.sticker_policy.begin_turn(chat_id)
            self._maybe_sticker(chat_id, classify_reply("", result, "model"))
            self.messenger.send_message(chat_id, result)
            self.sticker_policy.end_turn(chat_id)
            return
        toolbox = self._agent_for(chat_id).toolbox
        proposal = toolbox.proposals.get(proposal_id)
        if proposal and proposal.chat_id and proposal.chat_id != chat_id:
            self.messenger.answer_callback(callback_id, "That card isn't yours.")
            return
        ack = {APPROVE: "Simulating PR..." if self.role(chat_id) == "guest" else "Opening PR...",
               REJECT: "Discarding...", DIFF: ""}.get(action)
        if ack is None:
            self.messenger.answer_callback(callback_id, "Unknown action.")
            return
        handlers = {APPROVE: toolbox.approve, REJECT: toolbox.reject, DIFF: toolbox.full_diff}
        handler = handlers[action]
        self.messenger.answer_callback(callback_id, ack)
        lock = self._locks.setdefault(chat_id, threading.Lock())
        if not lock.acquire(timeout=2):
            try:
                self.messenger.send_message(chat_id, BUSY_CODE)
            except Exception:
                log.exception("could not send busy callback reply")
            return
        pulse = TypingPulse(self.messenger, chat_id)
        try:
            with sprite.hold(f"callback-{chat_id}"):
                sprite.keep_awake()
                pulse.start()
                try:
                    result = handler(proposal_id)
                except Exception as exc:
                    log.exception("callback %s failed", action)
                    result = f"Failed: {exc}"
                kind = {APPROVE: "callback_approve", REJECT: "callback_reject", DIFF: "callback_diff"}[action]
                self.sticker_policy.begin_turn(chat_id)
                self.messenger.send_message(chat_id, result)
                self._maybe_sticker(chat_id, classify_reply("", result, kind))
                self.sticker_policy.end_turn(chat_id)
        finally:
            pulse.stop()
            lock.release()

    def _diff_app_url(self, rec) -> str:
        """Mini App link with a signed access token and a cache-busting version."""
        url = f"{self.cfg.public_url}/app/diff?id={rec.id}&v={MINIAPP_V}"
        try:
            token = make_diff_token(rec.id, rec.chat_id, rec.expires, *self.miniapp_secret())
        except InitDataError:
            return url
        return url + f"&t={token}"

    def _latest_diff_reply(self, chat_id: int) -> tuple[str, str]:

        """Open the user's most recent unexpired diff, or a friendly empty message."""
        rec = self.diffs.latest_for_chat(chat_id) if self.diffs is not None else None
        if rec is None:
            return ("You don't have a saved diff right now. When I propose a change, "
                    "I'll send a diff card — or ask me to fix something first.", "diff")
        text = f"Latest diff: {rec.title}\nRepo: {rec.repo}\n{rec.stat}"
        if self.cfg.public_url:
            self.messenger.send_card(chat_id, text, [("View changes", "web_app",
                                                      self._diff_app_url(rec))], per_row=1)
            return "", "diff"
        return text + "\n(The Mini App URL isn't configured.)", "diff"

    def _respond(self, chat_id: int, text: str, cancel: threading.Event | None = None,
                 extra_context: str = "", deadline: float | None = None) -> tuple[str, str]:
        if cancel is not None and cancel.is_set():
            raise ReplyCancelled()
        if deadline is not None and time.monotonic() >= deadline:
            raise ReplyTimeout()
        role = self.role(chat_id)
        agent = self._agent_for(chat_id)
        cmd = text.split()[0].split("@")[0].lower()
        if cmd in {"/start", "/help"}:
            help_text = OWNER_HELP if role == "owner" else GUEST_HELP
            if role == "guest" and self.limits:
                help_text += "\n" + self.limits.remaining_text(chat_id)
            kind = "start" if cmd == "/start" else "help"
            return help_text + f"\n\nYour chat id: {chat_id}", kind
        if cmd == "/status":
            if role == "guest":
                left = self.limits.remaining_text(chat_id) if self.limits else ""
                return ((f"Guest mode: you can try the {self.cfg.guest_subdir}/ folder "
                         f"of {self.cfg.guest_repo_url}.\n"
                         + (left + "\n" if left else "")
                         + "Approve shows a simulated PR — nothing is pushed."
                         " You can also search the web or paste a link."), "status")
            self.refresh_connectors()
            return self.status_text(), "status"
        if cmd == "/repos":
            if role == "guest":
                names = agent.toolbox.workspace.list_repos()
                return ("\n".join(names) or "The demo repo isn't cloned yet. Ask me to run the demo tests.", "repos")
            return ("\n".join(agent.toolbox.workspace.list_repos()) or "No repos cloned yet.", "repos")
        if cmd == "/reset":
            agent.reset(chat_id)
            return "Conversation cleared (project memory kept).", "reset"
        if cmd == "/stickers":
            if role != "owner":
                return "That's an owner-only command.", "stickers"
            arg = text.split(maxsplit=1)[1].strip().lower() if len(text.split()) > 1 else ""
            if arg in {"on", "yes", "enable"}:
                return self.set_stickers_enabled(True), "stickers"
            if arg in {"off", "no", "disable"}:
                return self.set_stickers_enabled(False), "stickers"
            meta = pack_meta()
            link = meta.get("link", "https://t.me/addstickers/chit_chick_by_chit_your_bot")
            state = "on" if self.sticker_policy.enabled else "off"
            return (f"Stickers are {state}. /stickers on or /stickers off.\nAdd the pack: {link}", "stickers")
        if cmd == "/diff":
            return self._latest_diff_reply(chat_id)
        if cmd == "/remember":
            return self._remember_cmd(chat_id, agent, text), "memory"
        if cmd == "/recall":
            return self._recall_cmd(chat_id, agent, text), "memory"
        if cmd == "/read":
            denied = self._take_guest_limit(chat_id, role, LIMIT_SEARCH, need_apify=True)
            if denied:
                return denied, "read"
            return self._read_cmd(text), "read"
        if cmd == "/search":
            denied = self._take_guest_limit(chat_id, role, LIMIT_SEARCH, need_apify=True)
            if denied:
                return denied, "search"
            return self._search_cmd(text), "search"
        if cmd == "/model":
            if role != "owner":
                return "That's an owner-only command. Guests always use the default model.", "model"
            arg = text.split(maxsplit=1)[1].strip() if len(text.split()) > 1 else ""
            if arg:
                return self.set_model(arg), "model"
            menu, buttons = self._model_menu()
            self.messenger.send_card(chat_id, menu, buttons, per_row=1)
            return "", "model"
        if cancel is not None and cancel.is_set():
            raise ReplyCancelled()
        intent = None
        if not text.startswith("/"):
            intent = route(text, self.jev)
            log.info("intent %s (%s %.2f)", intent.action, intent.source, intent.confidence)
            self.last_intent[chat_id] = intent.action
            routed = self._run_intent(chat_id, role, agent, intent, text)
            if routed is not None:
                return routed
        if cancel is not None and cancel.is_set():
            raise ReplyCancelled()
        if role == "guest" and self.limits:
            kind = LIMIT_CODE if (intent and intent.action == CODE) else LIMIT_CHAT
            reason = self.limits.deny_reason(chat_id, kind)
            if reason:
                return reason, "error"
            self.limits.consume(chat_id, kind)
        def on_tool(name: str) -> None:
            try:
                self.messenger.send_typing(chat_id)
            except Exception:
                pass

        extra = GUEST_SYSTEM if role == "guest" else ""
        if extra_context:
            extra = (extra + "\n\n" if extra else "") + extra_context
        plain = intent.action == CHAT if intent else is_plain_chat(text)
        if not plain and looks_like_demo_fix(text):
            brief = collect_demo_brief(
                agent.toolbox.workspace, self.cfg.guest_repo_url, self.cfg.guest_subdir)
            if brief:
                extra = (extra + "\n\n" if extra else "") + brief
                log.info("coding task: attached demo brief (%s chars)", len(brief))
        kwargs: dict = {"on_tool": on_tool, "extra_system": extra, "cancel": cancel,
                        "deadline": deadline}
        if plain:
            kwargs["tools"] = []
            kwargs["max_tokens"] = (EXPLAIN_MAX_TOKENS if _EXPLAIN.search(text)
                                    else PLAIN_CHAT_MAX_TOKENS)
            kwargs["max_steps"] = 1
            fast = self.cfg.fast_chat_model
            if (fast and not self.cfg.mock_llm and isinstance(self._llm, LLM)
                    and fast != self.current_model()):
                kwargs["model"] = fast
                log.info("plain chat: using fast model %s", fast)
        else:
            kwargs["max_steps"] = (
                DEMO_FIX_STEPS if looks_like_demo_fix(text)
                else min(CODE_MAX_STEPS, self.cfg.max_agent_steps)
            )
            if not self.cfg.mock_llm and isinstance(self._llm, LLM):
                code = self.cfg.code_chat_model
                if code and code != self.current_model():
                    kwargs["model"] = code
                    log.info("coding task: using %s", code)
        try:
            reply = agent.handle(chat_id, text, **kwargs)
            if not plain and looks_like_demo_fix(text):
                if finish_demo_fix(agent.toolbox, self.cfg.guest_subdir):
                    reply = "I fixed the failing demo tests and sent a diff card."
                elif reply == STEP_LIMIT_REPLY or "step limit" in (reply or "").lower():
                    reply = ("I couldn't finish the demo fix in this pass. "
                             "Send the same request again and I'll keep going.")
            elif reply == STEP_LIMIT_REPLY or "step limit" in (reply or "").lower():
                reply = STEP_LIMIT_REPLY
            return reply, "agent"
        except ReplyCancelled:
            raise
        except ReplyTimeout:
            raise
        except TimeoutError:
            log.exception("agent timed out waiting for the model")
            return "The model took too long. Please try again.", "error"
        except Exception as exc:
            log.exception("agent failed")
            return f"Something went wrong: {exc}", "error"

    # --- natural-language routing ------------------------------------------
    def _run_intent(self, chat_id: int, role: str, agent: Agent, intent, text: str):
        """Reply for a routed intent, or None to let the agent handle it."""
        a = intent.action
        if a == REMEMBER:
            return self._remember_natural(chat_id, agent, intent.arg or text), "memory"
        if a == RECALL:
            return self._recall_cmd(chat_id, agent, "/recall " + text), "memory"
        if a == STATUS:
            return self._respond(chat_id, "/status")
        if a == REPOS:
            return self._respond(chat_id, "/repos")
        if a == "diff":  # not the callback code DIFF ('df')
            return self._respond(chat_id, "/diff")
        if a == READ_URL:
            denied = self._take_guest_limit(chat_id, role, LIMIT_SEARCH, need_apify=True)
            if denied:
                return denied, "read"
            return self._read_cmd(text), "read"
        if a == SEARCH_WEB:
            denied = self._take_guest_limit(chat_id, role, LIMIT_SEARCH, need_apify=True)
            if denied:
                return denied, "search"
            return self._search_cmd(text), "search"
        return None  # CODE and CHAT go to the agent

    def _automem(self):
        llm = self._llm if isinstance(self._llm, LLM) else None
        if llm is None:
            return None
        if self._automem_obj is None:
            self._automem_obj = AutoMemory(llm, self.jev, model=self.cfg.fast_chat_model or None)
        self._automem_obj.jev = self.jev
        return self._automem_obj

    def _remember_natural(self, chat_id: int, agent: Agent, fact: str) -> str:
        """'remember that ...': clean the note (absolute dates) and save it now."""
        note = fact.strip()
        auto = self._automem()
        if auto is not None:
            try:
                note = auto.extract(fact) or note
            except Exception:
                log.exception("note extract failed; saving the raw text")
        try:
            agent.toolbox.memory.remember(personal_project(chat_id), note[:500])
        except Exception as exc:
            log.exception("remember failed")
            return f"I couldn't save that: {exc}"
        return f"Got it. I'll remember: {note}"

    def _maybe_automem(self, chat_id: int, message_id: int | None, text: str) -> None:
        """Background: save a durable fact from normal chat; react ✍ when saved."""
        if text.startswith("/") or self.last_intent.get(chat_id) not in {CHAT, CODE, None}:
            return
        if not worth_checking(text):
            return
        auto = self._automem()
        if auto is None:
            return
        memory = self._agent_for(chat_id).toolbox.memory

        def work() -> None:
            try:
                note = auto.process(memory, personal_project(chat_id), text)
                if note and message_id:
                    self.messenger.set_message_reaction(chat_id, message_id, "✍")
            except Exception:
                log.exception("automem failed")

        t = threading.Thread(target=work, name=f"automem-{chat_id}", daemon=True)
        self._bg.append(t)
        t.start()

    # --- personal memory (/remember, /recall) and the page reader (/read) ---
    @staticmethod
    def _arg(text: str) -> str:
        parts = text.split(maxsplit=1)
        return parts[1].strip() if len(parts) > 1 else ""

    def _take_guest_limit(self, chat_id: int, role: str, kind: str,
                           need_apify: bool = False) -> str | None:
        """Consume a guest allowance, or return a user-facing denial. Owners skip this."""
        if role != "guest" or not self.limits:
            return None
        if need_apify and self.apify is None:
            return None
        reason = self.limits.deny_reason(chat_id, kind)
        if reason:
            return reason
        self.limits.consume(chat_id, kind)
        return None

    def _remember_cmd(self, chat_id: int, agent: Agent, text: str) -> str:
        note = self._arg(text)
        if not note:
            return "Send /remember followed by the note, e.g. /remember I deploy on Fridays."
        try:
            agent.toolbox.memory.remember(personal_project(chat_id), note[:500])
        except Exception as exc:
            log.exception("remember failed")
            return f"Couldn't save that: {exc}"
        where = "Pinecone" if agent.toolbox.memory.name == "pinecone" else "the Sprite's disk"
        return f"Saved to {where}. Ask me later with /recall."

    def _recall_cmd(self, chat_id: int, agent: Agent, text: str) -> str:
        query = self._arg(text) or "notes about me"
        try:
            notes = agent.toolbox.memory.recall(personal_project(chat_id), query, 5)
        except Exception as exc:
            log.exception("recall failed")
            return f"Couldn't search memory: {exc}"
        if not notes:
            return "You haven't told me anything to remember yet."
        return "Here's what you told me:\n" + "\n".join(f"- {n}" for n in notes)

    def _read_cmd(self, text: str) -> str:
        url = find_url(text)
        if not url:
            return "Send /read followed by a link, e.g. /read https://fly.io/hacksgiving"
        if self.apify is None:
            return "The page reader is off: the Apify connector isn't set up (APIFY_API_URL)."
        llm = self._llm if isinstance(self._llm, LLM) else None
        fast = self.cfg.fast_chat_model or None
        try:
            question = " ".join(text.replace(url, " ").split())
            if question.split()[0:1] == ["/read"]:
                question = " ".join(question.split()[1:])
            return read_and_summarize(self.apify, llm, url, model=fast, question=question)
        except Exception as exc:
            log.exception("read failed")
            return f"Couldn't read that page: {exc}"

    def _search_cmd(self, text: str) -> str:
        from .reader import search_query
        query = search_query(text)
        if not query:
            return "Send /search followed by what to look up, e.g. /search Fly.io Sprites"
        if self.apify is None:
            return "Web search is off: the Apify connector isn't set up (APIFY_API_URL)."
        llm = self._llm if isinstance(self._llm, LLM) else None
        fast = self.cfg.fast_chat_model or None
        try:
            return search_and_summarize(self.apify, llm, query, model=fast)
        except Exception as exc:
            log.exception("search failed")
            return f"Couldn't search the web: {exc}"

    def miniapp_secret(self) -> tuple[str, str]:
        """(bot_token, webapp_secret_hex) used to validate initData."""
        return self.cfg.telegram_bot_token, self.cfg.telegram_webapp_secret

    def _authorize_diff(self, rec_id: str, init_data: str, access_token: str = ""):
        rec = self.diffs.get(rec_id) if self.diffs else None
        if rec is None:
            raise InitDataError("This diff is gone or isn't yours.")
        token_ok = valid_diff_token(
            access_token, rec.id, rec.chat_id, rec.expires, *self.miniapp_secret())
        if token_ok:
            log.info("diff %s authorized by per-diff token", rec.id)
            return rec
        user_id = validate_init_data(init_data, *self.miniapp_secret())["user_id"]
        if rec.chat_id != user_id:
            raise InitDataError("This diff is gone or isn't yours.")
        return rec

    def load_diff_for(self, rec_id: str, init_data: str, access_token: str = "") -> dict:
        return self._authorize_diff(rec_id, init_data, access_token).as_public()

    def handle_miniapp_action(self, rec_id: str, action: str, init_data: str,
                              access_token: str = "") -> str:
        rec = self._authorize_diff(rec_id, init_data, access_token)
        if rec.status != "open":
            return f"That proposal was already {rec.status}."
        if action not in {"approve", "discard"}:
            raise InitDataError("Unknown action.")
        chat_id = rec.chat_id
        toolbox = self._agent_for(chat_id).toolbox
        handler = toolbox.approve if action == "approve" else toolbox.reject
        lock = self._locks.setdefault(chat_id, threading.Lock())
        with lock, sprite.hold(f"chat-{chat_id}"):
            try:
                result = handler(rec.proposal_id)
            except Exception as exc:
                log.exception("miniapp %s failed", action)
                result = f"Failed: {exc}"
            status = "approved" if action == "approve" else "discarded"
            if not result.startswith("Failed:"):
                self.diffs.update_status(rec_id, status)
            kind = "callback_approve" if action == "approve" else "callback_reject"
            self.sticker_policy.begin_turn(chat_id)
            self._maybe_sticker(chat_id, classify_reply("", result, kind))
            self.messenger.send_message(chat_id, result)
            self.sticker_policy.end_turn(chat_id)
        return result

    def handle_update_async(self, update: dict) -> None:
        sprite.keep_awake()
        threading.Thread(target=self._safe_handle, args=(update,), daemon=True).start()

    def _safe_handle(self, update: dict) -> None:
        try:
            self.handle_update(update)
        except Exception:
            log.exception("failed to handle update %s", json.dumps(update)[:300])
            try:
                msg = update.get("message") or (update.get("callback_query") or {}).get("message") or {}
                chat_id = (msg.get("chat") or {}).get("id")
                if chat_id:
                    self.messenger.send_message(chat_id, "Something went wrong. Please try again.")
            except Exception:
                log.exception("could not send crash reply")
