"""The agent loop: chat with tool calls until the model answers in plain text."""

from __future__ import annotations

import json
import logging
from typing import Protocol

from .tools import Toolbox

log = logging.getLogger(__name__)

SYSTEM_PROMPT = """You are Pocket Dev, a personal coding agent running on a Fly.io Sprite \
(an isolated, persistent Linux computer). Your owner controls you from Telegram on a phone.

You can clone public GitHub repos onto the Sprite, read and search code, edit files, run \
commands and tests, show diffs, open GitHub issues and pull requests, and keep per-project \
notes that survive restarts. API credentials live in Sprites connectors, never on this machine.

Rules:
- Use tools to get facts; never invent file contents, test results or URLs.
- Before answering about a project, recall notes for it. After meaningful work (tests run, \
bug found, PR opened), remember a one-line note.
- Only open a PR or issue when the owner asks for it.
- Replies go to a phone: be brief, plain text, no markdown tables. Quote key output lines."""


class ChatModel(Protocol):
    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict: ...


class Agent:
    def __init__(self, llm: ChatModel, toolbox: Toolbox, max_steps: int = 10):
        self.llm = llm
        self.toolbox = toolbox
        self.max_steps = max_steps
        self.history: dict[int, list[dict]] = {}

    def handle(self, chat_id: int, text: str, on_tool=None) -> str:
        history = self.history.setdefault(chat_id, [])
        history.append({"role": "user", "content": text})
        messages = [{"role": "system", "content": SYSTEM_PROMPT}, *history[-12:]]
        tools = self.toolbox.specs()

        for _ in range(self.max_steps):
            msg = self.llm.chat(messages, tools)
            calls = msg.get("tool_calls") or []
            if not calls:
                reply = (msg.get("content") or "").strip() or "Done."
                history.append({"role": "assistant", "content": reply})
                return reply
            messages.append({"role": "assistant", "content": msg.get("content") or "",
                             "tool_calls": calls})
            for call in calls:
                fn = call["function"]
                if on_tool:
                    on_tool(fn["name"])
                log.info("tool %s %s", fn["name"], fn.get("arguments"))
                result = self.toolbox.call(fn["name"], fn.get("arguments") or "{}")
                messages.append({"role": "tool", "tool_call_id": call.get("id", fn["name"]),
                                 "content": result})
        reply = "I hit my step limit. Here is where I got to:\n" + messages[-1]["content"][:1500]
        history.append({"role": "assistant", "content": reply})
        return reply

    def reset(self, chat_id: int) -> None:
        self.history.pop(chat_id, None)


class MockLLM:
    """Deterministic stand-in for local runs: maps simple commands to tool calls.

    Understands: clone <url> | run <repo> <command> | ls <repo> | grep <repo> <pattern>
    | remember <project>: <note> | recall <project> [query] | diff <repo>."""

    def chat(self, messages: list[dict], tools: list[dict] | None = None) -> dict:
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
        if call is None:
            return {"role": "assistant", "content": f"[mock] You said: {text}"}
        return {"role": "assistant", "content": "", "tool_calls": [{
            "id": "call_1", "type": "function",
            "function": {"name": call[0], "arguments": json.dumps(call[1])}}]}
