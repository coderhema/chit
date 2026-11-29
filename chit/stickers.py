"""Chick sticker pack: moment classification and send-rate policy.

Stickers accompany a text reply (they never replace it). The owner can turn
them off with /stickers off. file_ids live in stickers/pack.json, not in code. Video stickers are preferred, with a static fallback.
"""

from __future__ import annotations

import json
import random
import re
import time
from pathlib import Path

# Telegram setMessageReaction only accepts this official emoji set (subset we use).
REACTION_EMOJI = {
    "hi": "🤗",
    "ok": "👍",
    "think": "🤔",
    "work": "👀",
    "yay": "🎉",
    "oops": "😢",
    "approve": "👌",
    "sleepy": "😴",
    "heart": "❤",
    "huh": "🤨",
}

DEFAULT_PACK = Path(__file__).resolve().parent.parent / "stickers" / "pack.json"
DEFAULT_CHANCE = 1.0
COOLDOWN_MESSAGES = 10
COOLDOWN_SECONDS = 15 * 60

_GREET = re.compile(r"^\s*(hi|hii+|hello|hey|yo|hiya|sup|good (morning|afternoon|evening|night))\b[!. ]*$", re.I)
_THANKS = re.compile(r"\b(thanks|thank you|thx|tysm|tyvm|appreciate it)\b", re.I)
_FAIL = re.compile(
    r"something went wrong|failed:|tests? fail|test failed|exit code: [1-9]|traceback|error:",
    re.I,
)
_WIN = re.compile(
    r"tests pass|all tests|pr #\d+|opened a pr|pull request|merged|fixed the",
    re.I,
)


def load_pack(path: Path | None = None) -> dict[str, str]:
    """Map moment name -> Telegram sticker file_id."""
    p = path or DEFAULT_PACK
    if not p.is_file():
        return {}
    data = json.loads(p.read_text())
    out: dict[str, str] = {}
    for key, meta in (data.get("stickers") or {}).items():
        if isinstance(meta, dict):
            fid = meta.get("file_id") or meta.get("file_id_static")
        else:
            fid = meta
        if fid:
            out[key] = fid
    return out


def pack_meta(path: Path | None = None) -> dict:
    p = path or DEFAULT_PACK
    if not p.is_file():
        return {}
    return json.loads(p.read_text())


def classify_user(text: str) -> str:
    """Moment for a reaction on the incoming user message."""
    raw = (text or "").strip()
    if not raw:
        return "ok"
    cmd = raw.split()[0].split("@")[0].lower()
    if cmd in {"/start", "/help"} or _GREET.match(raw):
        return "hi"
    if _THANKS.search(raw):
        return "heart"
    if cmd in {"/status", "/repos", "/reset", "/model", "/stickers", "/diff"}:
        return "ok"
    if raw.endswith("?") or "what do you mean" in raw.lower():
        return "huh"
    if not raw.startswith("/") and len(raw) > 12:
        return "work"
    return "ok"



_CODEY = re.compile(
    r"\b(repo|repos|clone|github|pull request|\bpr\b|commit|diff|branch|merge|"
    r"bug|fix|tests?|traceback|lint|build|deploy|function|files?|code|debug|error|"
    r"pytest|unittest|npm|python|docker|traceback|stacktrace)\b",
    re.I,
)


def is_plain_chat(text: str) -> bool:
    """True for greetings, thanks, and short small talk — no tools needed."""
    raw = (text or "").strip()
    if not raw or raw.startswith("/"):
        return False
    kind = classify_user(raw)
    if kind in {"hi", "heart"}:
        return True
    # classify_user("work") is also used for any message longer than 12 chars,
    # so don't treat that as coding on its own.
    if _CODEY.search(raw):
        return False
    return len(raw) <= 120


def classify_reaction(text: str) -> str | None:
    """Rare reaction on the incoming message: greetings and thanks only."""
    raw = (text or "").strip()
    if not raw:
        return None
    cmd = raw.split()[0].split("@")[0].lower()
    if cmd == "/start" or _GREET.match(raw):
        return "hi"
    if _THANKS.search(raw):
        return "heart"
    return None


def classify_reply(user_text: str, reply: str, kind: str) -> str | None:
    """Sticker moment for a reply, or None. Only greetings, thanks, and celebrations."""
    if kind in {"card", "callback_diff", "callback_reject", "error", "help",
                "memory", "read", "status", "repos", "reset", "model", "stickers",
                "work_ack"}:
        return None
    if kind == "start" or _GREET.match(user_text or ""):
        return "hi"
    if _THANKS.search(user_text or ""):
        return "heart"
    if kind == "callback_approve":
        return None if _FAIL.search(reply or "") else "yay"
    if kind == "error" or _FAIL.search(reply or ""):
        return None
    if _WIN.search(reply or ""):
        return "yay"
    return None


class StickerPolicy:
    """At most one sticker per turn, and only after a cooldown.

    After a send, no sticker or reaction goes out until 10 more messages have
    been handled in that chat, or 15 minutes have passed, whichever comes first.
    """

    def __init__(self, enabled: bool = True, chance: float = DEFAULT_CHANCE,
                 rng: random.Random | None = None,
                 cooldown_messages: int = COOLDOWN_MESSAGES,
                 cooldown_seconds: float = COOLDOWN_SECONDS,
                 clock=time.monotonic):
        self.enabled = enabled
        self.chance = chance
        self.rng = rng or random.Random()
        self.cooldown_messages = cooldown_messages
        self.cooldown_seconds = cooldown_seconds
        self.clock = clock
        self._messages_since: dict[int, int] = {}
        self._last_sent_at: dict[int, float] = {}
        self._sent: dict[int, bool] = {}

    def begin_turn(self, chat_id: int) -> None:
        self._messages_since[chat_id] = self._messages_since.get(chat_id, 0) + 1
        self._sent[chat_id] = False

    def _cooled_down(self, chat_id: int) -> bool:
        if chat_id not in self._last_sent_at:
            return True
        if self._messages_since.get(chat_id, 0) >= self.cooldown_messages:
            return True
        return (self.clock() - self._last_sent_at[chat_id]) >= self.cooldown_seconds

    def should_send(self, chat_id: int) -> bool:
        if not self.enabled or self._sent.get(chat_id, False):
            return False
        if not self._cooled_down(chat_id):
            return False
        if self.chance < 1.0 and self.rng.random() >= self.chance:
            return False
        return True

    def mark_sent(self, chat_id: int) -> None:
        self._sent[chat_id] = True
        self._last_sent_at[chat_id] = self.clock()
        self._messages_since[chat_id] = 0

    def end_turn(self, chat_id: int) -> None:
        self._sent.pop(chat_id, None)
