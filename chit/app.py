"""Wires config into clients, memory, tools and the agent; handles Telegram updates."""

from __future__ import annotations

import json
from pathlib import Path
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

from . import sprite
from .agent import Agent, MockLLM
from .clients import LLM, GitHub, Pinecone, Telegram
from .config import Config
from .limits import GuestLimits
from .memory import LocalMemory, Memory, NoMemory, PineconeMemory
from .policy import GuestPolicy
from .tools import Toolbox
from .workspace import Workspace

log = logging.getLogger(__name__)

OWNER_HELP = """Chit: your coding agent on a Fly.io Sprite.

You have full access. Try:
- clone https://github.com/coderhema/chit and run the tests in demo/
- fix the failing test
- what do you remember about that repo?

When I change code you get a diff card: Approve opens a real PR, Reject throws it away.
Commands: /status /repos /reset /model /help"""

GUEST_HELP = """Chit: a coding agent on a Fly.io Sprite.

You're in guest mode, so we stay in the demo/ folder of coderhema/chit.
Say "run the demo tests and fix what's failing" — I'll run them, propose a fix,
and send you a diff card. Approve shows a simulated PR (nothing is pushed).

You get a few tries per day. Commands: /help /status /reset"""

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
    def send_card(self, chat_id: int, text: str, buttons: list[tuple[str, str]],
                  per_row: int | None = None) -> None: ...
    def answer_callback(self, callback_id: str, text: str = "") -> None: ...
    def send_typing(self, chat_id: int) -> None: ...


class ConsoleMessenger:
    """Prints replies instead of calling Telegram (local simulation)."""

    def __init__(self, quiet: bool = False) -> None:
        self.quiet = quiet
        self.sent: list[tuple[int, str]] = []
        self.cards: list[tuple[int, str, list[tuple[str, str]]]] = []

    def send_message(self, chat_id: int, text: str) -> None:
        self.sent.append((chat_id, text))
        if not self.quiet:
            print(f"\n[bot -> {chat_id}]\n{text}\n")

    def send_card(self, chat_id: int, text: str, buttons: list[tuple[str, str]],
                  per_row: int | None = None) -> None:
        self.sent.append((chat_id, text))
        self.cards.append((chat_id, text, buttons))
        labels = "  ".join(f"[{label} -> {data}]" for label, data in buttons)
        if not self.quiet:
            print(f"\n[bot card -> {chat_id}]\n{text}\n{labels}\n")

    def answer_callback(self, callback_id: str, text: str = "") -> None:
        pass

    def send_typing(self, chat_id: int) -> None:
        pass


def build_memory(cfg: Config, llm: LLM | None) -> Memory:
    if cfg.memory_backend == "pinecone" and cfg.pinecone_api_url and llm is not None:
        pc = Pinecone(cfg.pinecone_api_url, cfg.pinecone_index, cfg.pinecone_api_version,
                      cfg.pinecone_api_key)
        return PineconeMemory(pc, llm)
    if cfg.memory_backend == "off":
        return NoMemory()
    return LocalMemory(cfg.data_dir / "memory.json")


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
    _seen: set[int] = field(default_factory=set)
    _locks: dict[int, threading.Lock] = field(default_factory=dict)
    _guests: dict[int, Agent] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: Config, messenger: Messenger | None = None) -> "App":
        llm = None if cfg.mock_llm else LLM(cfg.llm_api_url, cfg.llm_model, cfg.embed_model,
                                            cfg.llm_api_key)
        memory = build_memory(cfg, llm)
        github = GitHub(cfg.github_api_url, cfg.github_token) if cfg.github_api_url else None
        workspace = Workspace(cfg.workspace_dir, cfg.allow_file_urls, cfg.command_timeout)
        model = llm or MockLLM()
        agent = Agent(model, Toolbox(workspace, memory, github), cfg.max_agent_steps)
        if messenger is None:
            messenger = Telegram(cfg.telegram_api_url) if cfg.telegram_api_url else ConsoleMessenger()
        limits = GuestLimits(cfg.data_dir / "guest_limits.json",
                             cfg.guest_daily_limit, cfg.guest_global_daily_limit)
        app = cls(cfg, agent, messenger, memory, github is not None, limits, model)
        app._guest_llm = model
        # Owner uses a persisted choice; guests always stay on the env/default model.
        if llm is not None:
            saved = _read_json(cfg.data_dir / "settings.json").get("llm_model")
            if saved:
                llm.model = saved
            app._guest_llm = LLM(cfg.llm_api_url, cfg.llm_model, cfg.embed_model, cfg.llm_api_key)
        return app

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
        }

    def status_text(self) -> str:
        s = self.status()
        secrets = s["provider_secrets_in_env"]
        lines = [
            f"Running on a Sprite: {'yes' if s['on_sprite'] else 'no (local)'}",
            f"LLM: {s['model']}" + (" (mock)" if self.cfg.mock_llm else ""),
            f"Memory: {s['memory']}",
            f"GitHub connector: {'on' if s['github'] else 'off'}",
            f"Repos on disk: {', '.join(s['repos']) or 'none'}",
            "Provider secrets in my environment: "
            + (", ".join(secrets) if secrets else "NONE — all calls go through Sprites connectors"),
        ]
        return "\n".join(lines)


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
                                  cfg.allow_file_urls, cfg.command_timeout)
            memory = LocalMemory(cfg.data_dir / "guests" / f"{chat_id}.json")
            box = Toolbox(workspace, memory, github=None, policy=policy, chat_id=chat_id)
            self._guests[chat_id] = Agent(self._guest_llm or self._llm or MockLLM(), box, cfg.max_agent_steps)
        return self._guests[chat_id]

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
        if chat_id is None or not text:
            return
        if not self.authorized(chat_id):
            self.messenger.send_message(
                chat_id, f"Not authorized. This bot is private. Your chat id is {chat_id}.")
            return

        lock = self._locks.setdefault(chat_id, threading.Lock())
        with lock, sprite.hold(f"chat-{chat_id}"):
            reply = self._respond(chat_id, text)
            if reply:
                self.messenger.send_message(chat_id, reply)
            self._send_new_cards(chat_id)

    def _send_new_cards(self, chat_id: int) -> None:
        toolbox = self._agent_for(chat_id).toolbox
        while toolbox.new_proposals:
            p = toolbox.new_proposals.pop(0)
            text = f"Review: {p.title}\nRepo: {p.repo}\n\n{p.stat}"
            self.messenger.send_card(chat_id, text, [
                ("Approve", f"{APPROVE}:{p.id}"), ("Reject", f"{REJECT}:{p.id}"),
                ("Full diff", f"{DIFF}:{p.id}")])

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
            self.messenger.send_message(chat_id, result)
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
        with lock, sprite.hold(f"chat-{chat_id}"):
            try:
                result = handler(proposal_id)
            except Exception as exc:
                log.exception("callback %s failed", action)
                result = f"Failed: {exc}"
            self.messenger.send_message(chat_id, result)

    def _respond(self, chat_id: int, text: str) -> str:
        role = self.role(chat_id)
        agent = self._agent_for(chat_id)
        cmd = text.split()[0].split("@")[0].lower()
        if cmd in {"/start", "/help"}:
            help_text = OWNER_HELP if role == "owner" else GUEST_HELP
            if role == "guest" and self.limits:
                left, _ = self.limits.remaining(chat_id)
                help_text += f"\nTries left today: {left}."
            return help_text + f"\n\nYour chat id: {chat_id}"
        if cmd == "/status":
            if role == "guest":
                left, _ = self.limits.remaining(chat_id) if self.limits else (0, 0)
                return (f"Guest mode: you can try the {self.cfg.guest_subdir}/ folder "
                        f"of {self.cfg.guest_repo_url}.\n"
                        f"Tries left today: {left}.\n"
                        "Approve shows a simulated PR — nothing is pushed.")
            return self.status_text()
        if cmd == "/repos":
            if role == "guest":
                names = agent.toolbox.workspace.list_repos()
                return "\n".join(names) or "The demo repo isn't cloned yet. Ask me to run the demo tests."
            return "\n".join(agent.toolbox.workspace.list_repos()) or "No repos cloned yet."
        if cmd == "/reset":
            agent.reset(chat_id)
            return "Conversation cleared (project memory kept)."
        if cmd == "/model":
            if role != "owner":
                return "That's an owner-only command. Guests always use the default model."
            arg = text.split(maxsplit=1)[1].strip() if len(text.split()) > 1 else ""
            if arg:
                return self.set_model(arg)
            menu, buttons = self._model_menu()
            self.messenger.send_card(chat_id, menu, buttons, per_row=1)
            return ""
        if role == "guest" and self.limits:
            reason = self.limits.deny_reason(chat_id)
            if reason:
                return reason
            self.limits.consume(chat_id)
        try:
            self.messenger.send_typing(chat_id)
        except Exception:  # typing indicator is best-effort
            pass

        def on_tool(name: str) -> None:
            try:
                self.messenger.send_typing(chat_id)
            except Exception:
                pass

        extra = GUEST_SYSTEM if role == "guest" else ""
        try:
            return agent.handle(chat_id, text, on_tool, extra_system=extra)
        except Exception as exc:
            log.exception("agent failed")
            return f"Something went wrong: {exc}"

    def handle_update_async(self, update: dict) -> None:
        threading.Thread(target=self._safe_handle, args=(update,), daemon=True).start()

    def _safe_handle(self, update: dict) -> None:
        try:
            self.handle_update(update)
        except Exception:
            log.exception("failed to handle update %s", json.dumps(update)[:300])
