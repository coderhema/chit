"""Restrictions applied to guest tool calls: only the bundled demo/ of coderhema/chit,
and only a test command — no arbitrary shell, no other repos, no real PRs."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlparse


# A unittest invocation with no shell metacharacters. Optionally prefixed with `cd demo &&`.
# `discover -s demo` and `demo/test_....py` are allowed; GuestPolicy still rewrites to a
# safe `python3 -m unittest -q` run inside demo/.
TEST_CMD = re.compile(
    r"^(?:cd\s+demo(?:/)?\s*&&\s*)?python3?\s+-m\s+unittest\b"
    r"(?!.*[;&|`$()<>])"
    r"(?:\s+\S+)*\s*$",
    re.I,
)


def _norm_url(url: str) -> str:
    return url.strip().rstrip("/").removesuffix(".git")


@dataclass
class GuestPolicy:
    repo_url: str
    subdir: str = "demo"
    allow_file_urls: bool = False

    @property
    def repo_name(self) -> str:
        return Path(urlparse(_norm_url(self.repo_url)).path).name or "chit"

    def allowed_clone(self, url: str) -> bool:
        if _norm_url(url) == _norm_url(self.repo_url):
            return True
        if self.allow_file_urls and url.startswith("file://"):
            return Path(url[len("file://"):]).name.removesuffix(".git") == self.repo_name
        return False

    def confine(self, rel: str) -> str:
        """Map a path into the demo folder, rejecting escapes."""
        rel = (rel or ".").replace("\\", "/").lstrip("/")
        if rel in {".", "", self.subdir}:
            return self.subdir
        if rel == self.subdir or rel.startswith(self.subdir + "/"):
            rest = rel[len(self.subdir):].lstrip("/")
        else:
            rest = rel
        parts = [p for p in rest.split("/") if p and p != "."]
        if ".." in parts:
            raise ValueError("Path escapes the demo folder.")
        return "/".join([self.subdir, *parts]) if parts else self.subdir

    def check_and_rewrite(self, name: str, args: dict) -> str | None:
        """Return an error message, or None after rewriting args in place."""
        if name == "clone_repo":
            url = args.get("url") or ""
            if not self.allowed_clone(url):
                return (f"Guest mode can only clone {self.repo_url} "
                        f"and work in the {self.subdir}/ folder.")
            return None
        if name == "create_issue":
            return "Guest mode can't open GitHub issues."
        if name == "list_repos":
            return None
        repo = args.get("repo")
        if isinstance(repo, str) and repo != self.repo_name:
            return f"Guest mode can only use the {self.repo_name} repo ({self.subdir}/ folder)."
        if name in {"list_files", "read_file", "write_file", "search_code",
                    "show_diff", "propose_changes", "run_command"}:
            args["repo"] = self.repo_name
        if name in {"list_files", "read_file", "write_file", "search_code"}:
            try:
                args["path"] = self.confine(args.get("path") or (self.subdir if name == "list_files" else ""))
            except ValueError as exc:
                return f"Error: {exc}"
            if name == "search_code":
                args["_subdir"] = self.subdir
        if name == "run_command":
            command = (args.get("command") or "").strip()
            if not TEST_CMD.match(command):
                return ("Guest mode can only run the demo tests "
                        f"(python3 -m unittest) inside {self.subdir}/.")
            args["command"] = "python3 -m unittest -q"
            args["_subdir"] = self.subdir
        return None
