"""Tools the agent can call, exposed in OpenAI function-calling format.

Pull requests are never opened by the model directly: `propose_changes` parks the
work as a Proposal, and the owner approves or rejects it from a Telegram card."""

from __future__ import annotations

import json
import re
import secrets
from dataclasses import dataclass, field
from typing import Any, Callable

from .clients import GitHub
from .memory import Memory
from .policy import GuestPolicy
from .coauthor import commit_message, pr_body
from .workspace import Workspace, WorkspaceError


def _schema(name: str, description: str, props: dict[str, Any], required: list[str]) -> dict:
    return {"type": "function", "function": {
        "name": name, "description": description,
        "parameters": {"type": "object", "properties": props, "required": required}}}


S = {"type": "string"}
I = {"type": "integer"}


@dataclass
class Proposal:
    id: str
    repo: str
    title: str
    body: str
    stat: str
    chat_id: int = 0
    simulate: bool = False


@dataclass
class Toolbox:
    workspace: Workspace
    memory: Memory
    github: GitHub | None
    policy: GuestPolicy | None = None
    chat_id: int = 0
    proposals: dict[str, Proposal] = field(default_factory=dict)
    new_proposals: list[Proposal] = field(default_factory=list)
    touched_repos: list[str] = field(default_factory=list)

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
                    "repo on the Sprite. Returns exit code and output. For the demo tests, "
                    "use command 'python3 -m unittest discover -s demo -q' from the repo root "
                    "(or command 'python3 -m unittest -q' with subdir 'demo').",
                    {"repo": S, "command": S, "timeout_seconds": I,
                     "subdir": {**S, "description": "Optional folder inside the repo to run in, e.g. demo"}},
                    ["repo", "command"]),
            _schema("show_diff", "Show uncommitted changes in a cloned repo.", {"repo": S}, ["repo"]),
            _schema("remember", "Save a short note about a project for future sessions.",
                    {"project": S, "note": S}, ["project", "note"]),
            _schema("recall", "Retrieve saved notes about a project relevant to a query.",
                    {"project": S, "query": S}, ["project", "query"]),
        ]
        specs.append(_schema(
            "propose_changes", "When edits are done and tested, send the owner a diff card. "
            "Approve opens a GitHub PR; Reject discards the changes. This is the only way to "
            "open a PR.", {"repo": S, "title": S, "body": S}, ["repo", "title", "body"]))
        if self.github and self.policy is None:
            specs.append(_schema("create_issue", "Open a GitHub issue (only when the owner asks). "
                                 "repo_slug is owner/name.",
                                 {"repo_slug": S, "title": S, "body": S},
                                 ["repo_slug", "title", "body"]))
        return specs

    def _handlers(self) -> dict[str, Callable[..., str]]:
        ws, mem = self.workspace, self.memory
        return {
            "clone_repo": lambda url: ws.clone(url),
            "list_repos": lambda: "\n".join(ws.list_repos()) or "No repos cloned yet.",
            "list_files": lambda repo, path=".": ws.list_files(repo, path),
            "read_file": lambda repo, path: ws.read_file(repo, path),
            "search_code": lambda repo, pattern, path=None, _subdir=None:
                ws.search(repo, pattern, subdir=_subdir),
            "write_file": lambda repo, path, content: ws.write_file(repo, path, content),
            "run_command": lambda repo, command, timeout_seconds=None, _subdir=None, subdir=None:
                ws.run(repo, command, timeout_seconds, subdir=subdir or _subdir),
            "show_diff": lambda repo: ws.diff(repo),
            "remember": lambda project, note: mem.remember(project, note),
            "recall": lambda project, query:
                "\n".join(f"- {n}" for n in mem.recall(project, query)) or "No notes yet.",
            "propose_changes": self._propose,
            "create_issue": self._create_issue,
        }

    def _propose(self, repo: str, title: str = "Code change", body: str = "Proposed by Chit.") -> str:
        stat = self.workspace.diff_stat(repo)
        if not stat:
            return "Error: there are no changes to propose."
        proposal = Proposal(secrets.token_hex(4), repo, title, body, stat,
                            chat_id=self.chat_id, simulate=self.policy is not None)
        self.proposals[proposal.id] = proposal
        self.new_proposals.append(proposal)
        if proposal.simulate:
            return ("Diff card sent. Approve will show a simulated PR — nothing is pushed. "
                    "Tell them briefly what changed.")
        return ("Diff card sent. Nothing is published until you tap Approve. "
                "Tell them briefly what changed.")

    def _create_issue(self, repo_slug: str, title: str, body: str) -> str:
        assert self.github
        issue = self.github.create_issue(repo_slug, title, body)
        return f"Opened issue #{issue.get('number')}: {issue.get('html_url')}"

    # --- owner decisions (called from Telegram buttons, not by the model) ---
    def approve(self, proposal_id: str) -> str:
        proposal = self.proposals.pop(proposal_id, None)
        if proposal is None:
            return "That proposal is gone (already handled or expired)."
        if proposal.simulate or self.policy is not None:
            diff = self.workspace.diff(proposal.repo)
            message = commit_message(proposal.title, self.workspace.coauthor_name,
                                     self.workspace.coauthor_email)
            body = pr_body(proposal.body)
            return (
                "Simulated PR (nothing was pushed or opened on GitHub).\n\n"
                f"{proposal.title}\n\n{body}\n"
                f"Commit message:\n{message}\n{diff}"
            )
        if not self.github:
            self.proposals[proposal_id] = proposal
            return "GitHub connector is not configured (set GITHUB_API_URL), so no PR was opened."
        slug = re.sub(r"[^a-z0-9]+", "-", proposal.title.lower()).strip("-")[:40]
        branch = f"chit/{slug}-{proposal.id}"
        result = self.workspace.open_pull_request(self.github, proposal.repo, branch,
                                                  proposal.title, proposal.body)
        self.memory.remember(proposal.repo, f"PR approved: '{proposal.title}' - {result}")
        return result

    def reject(self, proposal_id: str) -> str:
        proposal = self.proposals.pop(proposal_id, None)
        if proposal is None:
            return "That proposal is gone (already handled or expired)."
        result = self.workspace.discard(proposal.repo)
        self.memory.remember(proposal.repo, f"Owner rejected change '{proposal.title}'.")
        return result

    def full_diff(self, proposal_id: str) -> str:
        proposal = self.proposals.get(proposal_id)
        if proposal is None:
            return "That proposal is gone (already handled or expired)."
        return self.workspace.diff(proposal.repo)

    def call(self, name: str, arguments: str | dict) -> str:
        handler = self._handlers().get(name)
        if handler is None or (name == "create_issue" and (not self.github or self.policy)):
            return f"Unknown or unavailable tool: {name}"
        try:
            args = json.loads(arguments or "{}") if isinstance(arguments, str) else arguments
            if self.policy:
                err = self.policy.check_and_rewrite(name, args)
                if err:
                    return err
            repo = args.get("repo")
            if isinstance(repo, str) and repo not in self.touched_repos:
                self.touched_repos.append(repo)
            result = handler(**args)
            if name == "clone_repo":
                cloned = self.workspace.repo_name(args["url"])
                if cloned not in self.touched_repos:
                    self.touched_repos.append(cloned)
            return result
        except (WorkspaceError, TypeError, KeyError, json.JSONDecodeError) as exc:
            return f"Error: {exc}"
        except Exception as exc:  # surface provider errors to the model instead of crashing
            return f"Error calling {name}: {exc}"
