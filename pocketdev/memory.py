"""Per-project notes that survive Sprite sleeps: Pinecone (semantic) or a local JSON file."""

from __future__ import annotations

import json
import re
import time
import uuid
from pathlib import Path
from typing import Protocol

from .clients import LLM, Pinecone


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


class PineconeMemory:
    """Embeds notes with the NIM embedding model and stores them in Pinecone,
    one namespace per project."""

    name = "pinecone"

    def __init__(self, pinecone: Pinecone, llm: LLM):
        self.pinecone = pinecone
        self.llm = llm

    def remember(self, project: str, note: str) -> str:
        values = self.llm.embed(note, "passage")
        self.pinecone.upsert(namespace_for(project), uuid.uuid4().hex, values,
                             {"note": note, "project": project, "ts": int(time.time())})
        return f"Saved to Pinecone memory for {project}."

    def recall(self, project: str, query: str, top_k: int = 5) -> list[str]:
        values = self.llm.embed(query, "query")
        matches = self.pinecone.query(namespace_for(project), values, top_k)
        return [m["metadata"]["note"] for m in matches if m.get("metadata", {}).get("note")]
