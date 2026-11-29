"""Server-side stored diffs for the Mini App, keyed by a random id and bound to a chat."""

from __future__ import annotations

import json
import re
import secrets
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

DEFAULT_TTL = 72 * 3600
MAX_DIFF_CHARS = 800_000
MAX_RECORDS = 200

_FILE = re.compile(r"^diff --git a/(.+) b/(.+)$")
_OLD = re.compile(r"^--- (?:a/)?(\S+)")
_NEW = re.compile(r"^\+\+\+ (?:b/)?(\S+)")
_HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@(.*)$")


@dataclass
class DiffRecord:
    id: str
    chat_id: int
    proposal_id: str
    repo: str
    title: str
    body: str
    stat: str
    diff: str
    simulate: bool = False
    status: str = "open"  # open | approved | discarded
    created: float = field(default_factory=time.time)
    expires: float = 0.0

    def as_public(self) -> dict[str, Any]:
        """JSON for the Mini App: no secrets, includes parsed files."""
        return {
            "id": self.id,
            "repo": self.repo,
            "title": self.title,
            "body": self.body,
            "stat": self.stat,
            "simulate": self.simulate,
            "status": self.status,
            "expires": int(self.expires),
            "files": parse_unified_diff(self.diff),
        }


def parse_unified_diff(text: str) -> list[dict[str, Any]]:
    """Split a unified diff into files → hunks → numbered lines."""
    if not (text or "").strip() or text.strip() == "No changes.":
        return []
    files: list[dict[str, Any]] = []
    current: dict[str, Any] | None = None
    hunk: dict[str, Any] | None = None
    old_no = new_no = 0
    for raw in text.splitlines():
        if raw.startswith("diff --git "):
            m = _FILE.match(raw)
            path = (m.group(2) if m else raw[11:]) or "unknown"
            current = {"path": path, "hunks": []}
            files.append(current)
            hunk = None
            continue
        if raw.startswith("+++ ") and current is not None:
            m = _NEW.match(raw)
            if m and m.group(1) not in {"/dev/null", "dev/null"}:
                current["path"] = m.group(1)
            continue
        if raw.startswith("--- "):
            continue
        if raw.startswith("@@"):
            if current is None:
                current = {"path": "unknown", "hunks": []}
                files.append(current)
            m = _HUNK.match(raw)
            old_no = int(m.group(1)) if m else 0
            new_no = int(m.group(3)) if m else 0
            hunk = {"header": raw, "lines": []}
            current["hunks"].append(hunk)
            continue
        if hunk is None:
            continue
        if raw.startswith("+"):
            hunk["lines"].append({"kind": "add", "old": None, "new": new_no, "text": raw[1:]})
            new_no += 1
        elif raw.startswith("-"):
            hunk["lines"].append({"kind": "del", "old": old_no, "new": None, "text": raw[1:]})
            old_no += 1
        elif raw.startswith("\\"):
            hunk["lines"].append({"kind": "meta", "old": None, "new": None, "text": raw})
        else:
            text_line = raw[1:] if raw.startswith(" ") else raw
            hunk["lines"].append({"kind": "ctx", "old": old_no, "new": new_no, "text": text_line})
            old_no += 1
            new_no += 1
    return files


class DiffStore:
    def __init__(self, path: Path, ttl: int = DEFAULT_TTL):
        self.path = path
        self.ttl = ttl

    def _load(self) -> dict[str, dict]:
        if self.path.is_file():
            try:
                return json.loads(self.path.read_text())
            except json.JSONDecodeError:
                return {}
        return {}

    def _save(self, data: dict[str, dict]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        tmp.write_text(json.dumps(data))
        tmp.replace(self.path)

    def _purge(self, data: dict[str, dict], now: float | None = None) -> dict[str, dict]:
        now = time.time() if now is None else now
        live = {k: v for k, v in data.items() if float(v.get("expires") or 0) > now}
        if len(live) > MAX_RECORDS:
            # drop the oldest
            ordered = sorted(live.items(), key=lambda kv: kv[1].get("created") or 0)
            live = dict(ordered[-MAX_RECORDS:])
        return live

    def put(self, *, chat_id: int, proposal_id: str, repo: str, title: str, body: str,
            stat: str, diff: str, simulate: bool = False, rec_id: str | None = None) -> DiffRecord:
        data = self._purge(self._load())
        rec = DiffRecord(
            id=rec_id or secrets.token_urlsafe(16),
            chat_id=int(chat_id),
            proposal_id=proposal_id,
            repo=repo,
            title=title,
            body=body,
            stat=stat,
            diff=(diff or "")[:MAX_DIFF_CHARS],
            simulate=simulate,
            created=time.time(),
            expires=time.time() + self.ttl,
        )
        data[rec.id] = asdict(rec)
        self._save(data)
        return rec

    def latest_for_chat(self, chat_id: int) -> DiffRecord | None:
        """Most recently created unexpired diff belonging to this chat, or None."""
        data = self._load()
        live = self._purge(data)
        if live != data:
            self._save(live)
        mine = [v for v in live.values() if int(v.get("chat_id") or 0) == int(chat_id)]
        if not mine:
            return None
        mine.sort(key=lambda v: float(v.get("created") or 0), reverse=True)
        raw = mine[0]
        return DiffRecord(**{k: raw[k] for k in DiffRecord.__dataclass_fields__ if k in raw})

    def get(self, rec_id: str) -> DiffRecord | None:
        data = self._load()
        raw = data.get(rec_id)
        if not raw:
            return None
        if float(raw.get("expires") or 0) <= time.time():
            data.pop(rec_id, None)
            self._save(data)
            return None
        return DiffRecord(**{k: raw[k] for k in DiffRecord.__dataclass_fields__ if k in raw})

    def update_status(self, rec_id: str, status: str) -> DiffRecord | None:
        data = self._purge(self._load())
        raw = data.get(rec_id)
        if not raw:
            return None
        raw["status"] = status
        data[rec_id] = raw
        self._save(data)
        return DiffRecord(**{k: raw[k] for k in DiffRecord.__dataclass_fields__ if k in raw})
