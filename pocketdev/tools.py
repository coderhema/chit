"""Tools the agent can call, exposed in OpenAI function-calling format."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Callable

from .clients import GitHub
from .memory import Memory
from .workspace import Workspace, WorkspaceError


def _schema(name: str, description: str, props: dict[str, Any], required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
I = {"type": "integer"}


@dataclass
class Toolbox:
    workspace: Workspace
    memory: Memory
    github: GitHub | None

    def specs(self) -> list[dict]:
        specs = [
            _schema("clone_repo", "Clone (or update) a public GitHub repo onto the Sprite's disk.",
                    {"url": S}, ["url"]),
            _schema("list_repos", "List repos already cloned on the Sprite.", {}, []),
            _schema("list_files", "List files in a cloned repo (optionally under a sub-path).",
                    {"repo": S, "path": S}, ["repo"]),
            _schema("read_file", "Read a file from a cloned repo.", {"repo": S, "path": S},
                    ["repo", "path"]),
            _schema("search_code", "Regex search across a cloned repo.", {"repo": S, "pattern": S},
                    ["repo", "pattern"]),
            _schema("write_file", "Create or overwrite a file in a cloned repo.",
                    {"repo": S, "path": S, "content": S}, ["repo", "path", "content"]),
            _schema("run_command", "Run a shell command (tests, linters, scripts) inside a cloned "
                    "repo on the Sprite. Returns exit code and output.",
                    {"repo": S, "command": S, "timeout_seconds": I}, ["repo", "command"]),
            _schema("show_diff", "Show uncommitted changes in a cloned repo.", {"repo": S}, ["repo"]),
            _schema("remember", "Save a short note about a project for future sessions.",
                    {"project": S, "note": S}, ["project", "note"]),
            _schema("recall", "Retrieve saved notes about a project relevant to a query.",
                    {"project": S, "query": S}, ["project", "query"]),
        ]
        if self.github:
            specs += [
                _schema("open_pull_request", "Publish the repo's local changes as a new branch "
                        "and open a GitHub pull request.",
                        {"repo": S, "title": S, "body": S, "branch": S}, ["repo", "title", "body"]),
                _schema("create_issue", "Open a GitHub issue. repo_slug is owner/name.",
                        {"repo_slug": S, "title": S, "body": S}, ["repo_slug", "title", "body"]),
            ]
        return specs

    def _handlers(self) -> dict[str, Callable[..., str]]:
        ws, mem = self.workspace, self.memory
        return {
            "clone_repo": lambda url: ws.clone(url),
            "list_repos": lambda: "\n".join(ws.list_repos()) or "No repos cloned yet.",
            "list_files": lambda repo, path=".": ws.list_files(repo, path),
            "read_file": lambda repo, path: ws.read_file(repo, path),
            "search_code": lambda repo, pattern: ws.search(repo, pattern),
            "write_file": lambda repo, path, content: ws.write_file(repo, path, content),
            "run_command": lambda repo, command, timeout_seconds=None:
                ws.run(repo, command, timeout_seconds),
            "show_diff": lambda repo: ws.diff(repo),
            "remember": lambda project, note: mem.remember(project, note),
            "recall": lambda project, query:
                "\n".join(f"- {n}" for n in mem.recall(project, query)) or "No notes yet.",
            "open_pull_request": self._open_pr,
            "create_issue": self._create_issue,
        }

    def _open_pr(self, repo: str, title: str, body: str, branch: str = "") -> str:
        assert self.github
        branch = branch or "pocket-dev/" + re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")[:40] \
            + f"-{int(time.time()) % 100000}"
        result = self.workspace.open_pull_request(self.github, repo, branch, title, body)
        self.memory.remember(repo, f"Opened PR '{title}' on branch {branch}: {result}")
        return result

    def _create_issue(self, repo_slug: str, title: str, body: str) -> str:
        assert self.github
        issue = self.github.create_issue(repo_slug, title, body)
        return f"Opened issue #{issue.get('number')}: {issue.get('html_url')}"

    def call(self, name: str, arguments: str | dict) -> str:
        handler = self._handlers().get(name)
        if handler is None or (name in {"open_pull_request", "create_issue"} and not self.github):
            return f"Unknown or unavailable tool: {name}"
        try:
            args = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
            return handler(**args)
        except (WorkspaceError, TypeError, json.JSONDecodeError) as exc:
            return f"Error: {exc}"
        except Exception as exc:  # surface provider errors to the model instead of crashing
            return f"Error calling {name}: {exc}"
