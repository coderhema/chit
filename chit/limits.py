"""Daily counters for guest chats, stored as JSON on the Sprite's persistent disk."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Callable


@dataclass
class GuestLimits:
    path: Path
    per_chat: int
    global_limit: int
    today: Callable[[], str] = lambda: date.today().isoformat()

    def _empty(self) -> dict:
        return {"day": self.today(), "global": 0, "chats": {}}

    def _load(self) -> dict:
        if self.path.is_file():
            data = json.loads(self.path.read_text())
            if data.get("day") == self.today():
                return data
        return self._empty()

    def _save(self, data: dict) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data))

    def remaining(self, chat_id: int) -> tuple[int, int]:
        data = self._load()
        used = int(data["chats"].get(str(chat_id), 0))
        return max(0, self.per_chat - used), max(0, self.global_limit - int(data["global"]))

    def deny_reason(self, chat_id: int) -> str | None:
        left, gleft = self.remaining(chat_id)
        if left <= 0:
            return (f"That's your {self.per_chat} guest "
                    f"{'try' if self.per_chat == 1 else 'tries'} for today. "
                    "Please come back tomorrow.")
        if gleft <= 0:
            return "Guest demos are paused for today to save compute. Please try again tomorrow."
        return None

    def consume(self, chat_id: int) -> None:
        data = self._load()
        key = str(chat_id)
        data["chats"][key] = int(data["chats"].get(key, 0)) + 1
        data["global"] = int(data["global"]) + 1
        self._save(data)
