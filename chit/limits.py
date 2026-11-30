"""Daily counters for guest chats, stored as JSON on the Sprite's persistent disk.

Chat, coding, and web-search (Apify) each have their own per-user and global caps
so guests can talk freely without burning their demo-fix or search allowance.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable


CHAT, CODE, SEARCH = "chat", "code", "search"
KINDS = (CHAT, CODE, SEARCH)

# Generous defaults so public users and judges can really try Chit,
# with a high ceiling so one noisy day cannot run the Sprite without bound.
DEFAULT_CHAT_PER_CHAT = 100
DEFAULT_CODE_PER_CHAT = 20
DEFAULT_SEARCH_PER_CHAT = 20
DEFAULT_CHAT_GLOBAL = 5000
DEFAULT_CODE_GLOBAL = 500
DEFAULT_SEARCH_GLOBAL = 300


@dataclass
class GuestLimits:
    path: Path
    chat_per_chat: int = DEFAULT_CHAT_PER_CHAT
    code_per_chat: int = DEFAULT_CODE_PER_CHAT
    search_per_chat: int = DEFAULT_SEARCH_PER_CHAT
    chat_global: int = DEFAULT_CHAT_GLOBAL
    code_global: int = DEFAULT_CODE_GLOBAL
    search_global: int = DEFAULT_SEARCH_GLOBAL
    today: Callable[[], str] = field(default_factory=lambda: (lambda: date.today().isoformat()))

    def _caps(self, kind: str) -> tuple[int, int]:
        return {
            CHAT: (self.chat_per_chat, self.chat_global),
            CODE: (self.code_per_chat, self.code_global),
            SEARCH: (self.search_per_chat, self.search_global),
        }[kind]

    def _empty(self) -> dict:
        return {"day": self.today(), **{k: {"global": 0, "chats": {}} for k in KINDS}}

    def _load(self) -> dict:
        if self.path.is_file():
            try:
                data = json.loads(self.path.read_text())
            except (json.JSONDecodeError, OSError):
                return self._empty()
            if data.get("day") == self.today() and isinstance(data.get(CHAT), dict):
                for kind in KINDS:
                    bucket = data.setdefault(kind, {"global": 0, "chats": {}})
                    bucket.setdefault("global", 0)
                    bucket.setdefault("chats", {})
                return data
        return self._empty()

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data))

    def remaining(self, chat_id: int, kind: str = CHAT) -> tuple[int, int]:
        data = self._load()
        per, glob = self._caps(kind)
        used = int(data[kind]["chats"].get(str(chat_id), 0))
        return max(0, per - used), max(0, glob - int(data[kind]["global"]))

    def remaining_text(self, chat_id: int) -> str:
        chat, _ = self.remaining(chat_id, CHAT)
        code, _ = self.remaining(chat_id, CODE)
        search, _ = self.remaining(chat_id, SEARCH)
        return (f"Left today: {chat} chat messages, "
                f"{code} demo fixes, {search} web searches.")

    def deny_reason(self, chat_id: int, kind: str = CHAT) -> str | None:
        left, gleft = self.remaining(chat_id, kind)
        per, _ = self._caps(kind)
        if left <= 0:
            if kind == CODE:
                return (f"That's your {per} demo coding "
                        f"{'try' if per == 1 else 'tries'} for today. "
                        "You can still chat. Please come back tomorrow for more fixes.")
            if kind == SEARCH:
                return (f"That's your {per} web "
                        f"{'search' if per == 1 else 'searches'} for today. "
                        "Please come back tomorrow.")
            return (f"That's your {per} guest chat "
                    f"{'message' if per == 1 else 'messages'} for today. "
                    "Please come back tomorrow.")
        if gleft <= 0:
            return "Guest demos are paused for today to save compute. Please try again tomorrow."
        return None

    def consume(self, chat_id: int, kind: str = CHAT) -> None:
        if kind not in KINDS:
            kind = CHAT
        data = self._load()
        key = str(chat_id)
        bucket = data[kind]
        bucket["chats"][key] = int(bucket["chats"].get(key, 0)) + 1
        bucket["global"] = int(bucket["global"]) + 1
        self._save(data)
