"""Wires config into clients, memory, tools and the agent; handles Telegram updates."""

from __future__ import annotations

import json
import logging
import threading
from dataclasses import dataclass, field
from typing import Any, Protocol

from . import sprite
from .agent import Agent, MockLLM
from .clients import LLM, GitHub, Pinecone, Telegram
from .config import Config
from .memory import LocalMemory, Memory, NoMemory, PineconeMemory
from .tools import Toolbox
from .workspace import Workspace

log = logging.getLogger(__name__)

HELP = """Pocket Dev — your dev box in a Fly.io Sprite.

Just talk to me, e.g.:
• clone https://github.com/<you>/<repo> and run the tests
• where is the config loaded in <repo>?
• fix the failing test, show me the diff
• open a PR with that fix
• what do you remember about <repo>?

Commands: /status /repos /reset /help"""


class Messenger(Protocol):
    def send_message(self, chat_id: int, text: str) -> None: ...
    def send_typing(self, chat_id: int) -> None: ...


class ConsoleMessenger:
    """Prints replies instead of calling Telegram (local simulation)."""

    def __init__(self) -> None:
        self.sent: list[tuple[int, str]] = []

    def send_message(self, chat_id: int, text: str) -> None:
        self.sent.append((chat_id, text))
        print(f"\n[bot -> {chat_id}]\n{text}\n")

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
    _seen: set[int] = field(default_factory=set)
    _locks: dict[int, threading.Lock] = field(default_factory=dict)

    @classmethod
    def from_config(cls, cfg: Config, messenger: Messenger | None = None) -> "App":
        llm = None if cfg.mock_llm else LLM(cfg.llm_api_url, cfg.llm_model, cfg.embed_model,
                                            cfg.llm_api_key)
        memory = build_memory(cfg, llm)
        github = GitHub(cfg.github_api_url, cfg.github_token) if cfg.github_api_url else None
        workspace = Workspace(cfg.workspace_dir, cfg.allow_file_urls, cfg.command_timeout)
        agent = Agent(llm or MockLLM(), Toolbox(workspace, memory, github), cfg.max_agent_steps)
        if messenger is None:
            messenger = Telegram(cfg.telegram_api_url) if cfg.telegram_api_url else ConsoleMessenger()
        return cls(cfg, agent, messenger, memory, github is not None)

    # --- status --------------------------------------------------------------
    def status(self) -> dict[str, Any]:
        return {
            "on_sprite": sprite.on_sprite(),
            "llm": "mock" if self.cfg.mock_llm else self.cfg.llm_model,
            "memory": self.memory.name,
            "github": self.github_enabled,
            "telegram": bool(self.cfg.telegram_api_url),
            "repos": self.agent.toolbox.workspace.list_repos(),
            "provider_secrets_in_env": self.cfg.secrets_in_env(),
        }

    def status_text(self) -> str:
        s = self.status()
        secrets = s["provider_secrets_in_env"]
        lines = [
            f"Running on a Sprite: {'yes' if s['on_sprite'] else 'no (local)'}",
            f"LLM: {s['llm']}",
            f"Memory: {s['memory']}",
            f"GitHub connector: {'on' if s['github'] else 'off'}",
            f"Repos on disk: {', '.join(s['repos']) or 'none'}",
            "Provider secrets in my environment: "
            + (", ".join(secrets) if secrets else "NONE — all calls go through Sprites connectors"),
        ]
        return "\n".join(lines)

    # --- updates -------------------------------------------------------------
    def authorized(self, chat_id: int) -> bool:
        return not self.cfg.allowed_chat_ids or chat_id in self.cfg.allowed_chat_ids

    def handle_update(self, update: dict) -> None:
        """Process one Telegram update synchronously."""
        update_id = update.get("update_id")
        if update_id is not None:
            if update_id in self._seen:
                return
            self._seen.add(update_id)
        message = update.get("message") or {}
        chat_id = (message.get("chat") or {}).get("id")
        text = (message.get("text") or "").strip()
        if chat_id is None or not text:
            return
        if not self.authorized(chat_id):
            self.messenger.send_message(
                chat_id, f"Not authorized. Add {chat_id} to ALLOWED_CHAT_IDS to use this bot.")
            return

        lock = self._locks.setdefault(chat_id, threading.Lock())
        with lock, sprite.hold(f"chat-{chat_id}"):
            self.messenger.send_message(chat_id, self._respond(chat_id, text))

    def _respond(self, chat_id: int, text: str) -> str:
        cmd = text.split()[0].split("@")[0].lower()
        if cmd in {"/start", "/help"}:
            return HELP + f"\n\nYour chat id: {chat_id}"
        if cmd == "/status":
            return self.status_text()
        if cmd == "/repos":
            return "\n".join(self.agent.toolbox.workspace.list_repos()) or "No repos cloned yet."
        if cmd == "/reset":
            self.agent.reset(chat_id)
            return "Conversation cleared (project memory kept)."
        try:
            self.messenger.send_typing(chat_id)
        except Exception:  # typing indicator is best-effort
            pass

        def on_tool(name: str) -> None:
            try:
                self.messenger.send_typing(chat_id)
            except Exception:
                pass

        try:
            return self.agent.handle(chat_id, text, on_tool)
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
