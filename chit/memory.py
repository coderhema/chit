"""Per-project notes that survive Sprite sleeps: Pinecone (semantic) or a local JSON file."""

from __future__ import annotations

import json
import logging
import re
import time
import uuid
from pathlib import Path
from typing import Protocol

from .clients import Pinecone

log = logging.getLogger(__name__)


def personal_project(chat_id: int) -> str:
    """Project name for one Telegram chat's personal notes (/remember, /recall)."""
    return f"chat-{chat_id}"


def namespace_for(project: str) -> str:
    slug = re.sub(r"[^a-z0-9._-]+", "-", project.lower()).strip("-")
    return slug or "default"


class Memory(Protocol):
    name: str

    def remember(self, project: str, note: str) -> str: ...
    def recall(self, project: str, query: str, top_k: int = 5) -> list[str]: ...


class NoMemory:
    name = "off"

    def remember(self, project: str, note: str) -> str:
        return "Memory is disabled (MEMORY_BACKEND=off)."

    def recall(self, project: str, query: str, top_k: int = 5) -> list[str]:
        return []


class LocalMemory:
    """Keyword-ranked notes in a JSON file on the Sprite's persistent disk."""

    name = "local"

    def __init__(self, path: Path):
        self.path = path

    def _load(self) -> dict[str, list[dict]]:
        if self.path.is_file():
            return json.loads(self.path.read_text())
        return {}

    def remember(self, project: str, note: str) -> str:
        data = self._load()
        data.setdefault(namespace_for(project), []).append({"note": note, "ts": time.time()})
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(data, indent=1))
        return f"Saved to local memory for {project}."

    def recall(self, project: str, query: str, top_k: int = 5) -> list[str]:
        notes = self._load().get(namespace_for(project), [])
        words = set(re.findall(r"\w+", query.lower()))

        def score(item: dict) -> tuple[int, float]:
            overlap = len(words & set(re.findall(r"\w+", item["note"].lower())))
            return overlap, item["ts"]

        return [n["note"] for n in sorted(notes, key=score, reverse=True)[:top_k]]

    def recall_scored(self, project: str, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        """Notes with a 0-1 word-overlap (Jaccard) score."""
        q = set(re.findall(r"\w+", query.lower()))
        out = []
        for item in self._load().get(namespace_for(project), []):
            w = set(re.findall(r"\w+", item["note"].lower()))
            out.append((item["note"], len(q & w) / len(q | w) if q | w else 0.0))
        return sorted(out, key=lambda t: t[1], reverse=True)[:top_k]


class PineconeMemory:
    """Embeds notes with Pinecone's hosted inference (multilingual-e5-large, 1024-d)
    and stores them in Pinecone,
    one namespace per project (or per chat for /remember). Creates the index on
    first use if it's missing, and falls back to local notes if Pinecone fails."""

    name = "pinecone"
    DIMENSION = 1024  # multilingual-e5-large

    def __init__(self, pinecone: Pinecone, fallback: "LocalMemory | None" = None,
                 embed_model: str = "multilingual-e5-large"):
        self.pinecone = pinecone
        self.fallback = fallback
        self.embed_model = embed_model
        self._index_ready = False

    def _embed(self, text: str, input_type: str) -> list[float]:
        return self.pinecone.embed(text, input_type, self.embed_model)

    def ensure_index(self) -> None:
        if self._index_ready:
            return
        listing = self.pinecone.request("GET", "indexes") or {}
        names = {i.get("name") for i in listing.get("indexes", [])}
        if self.pinecone.index not in names:
            self.pinecone.request("POST", "indexes", {
                "name": self.pinecone.index, "dimension": self.DIMENSION, "metric": "cosine",
                "spec": {"serverless": {"cloud": "aws", "region": "us-east-1"}}})
            for _ in range(30):  # a new serverless index is usually ready in seconds
                desc = self.pinecone.request("GET", f"indexes/{self.pinecone.index}") or {}
                if (desc.get("status") or {}).get("ready"):
                    break
                time.sleep(1)
        self._index_ready = True

    def remember(self, project: str, note: str) -> str:
        try:
            self.ensure_index()
            values = self._embed(note, "passage")
            self.pinecone.upsert(namespace_for(project), uuid.uuid4().hex, values,
                                 {"note": note, "project": project, "ts": int(time.time())})
        except Exception:
            if self.fallback is None:
                raise
            log.exception("pinecone upsert failed; saved locally instead")
            self.fallback.remember(project, note)
            return f"Saved to local memory for {project} (Pinecone was unavailable)."
        return f"Saved to Pinecone memory for {project}."

    def recall_scored(self, project: str, query: str, top_k: int = 5) -> list[tuple[str, float]]:
        self.ensure_index()
        values = self._embed(query, "query")
        matches = self.pinecone.query(namespace_for(project), values, top_k)
        return [(m["metadata"]["note"], float(m.get("score") or 0)) for m in matches
                if m.get("metadata", {}).get("note")]

    def recall(self, project: str, query: str, top_k: int = 5) -> list[str]:
        try:
            self.ensure_index()
            values = self._embed(query, "query")
            matches = self.pinecone.query(namespace_for(project), values, top_k)
        except Exception:
            if self.fallback is None:
                raise
            log.exception("pinecone query failed; using local notes")
            return self.fallback.recall(project, query, top_k)
        notes = [m["metadata"]["note"] for m in matches if m.get("metadata", {}).get("note")]
        if not notes and self.fallback is not None:
            notes = self.fallback.recall(project, query, top_k)  # notes saved before Pinecone
        return notes
