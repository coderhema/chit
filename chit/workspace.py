"""Sprite-disk operations: clone public repos, read/search/write files, run commands,
and turn local changes into a GitHub PR through the REST API (no git credentials)."""

from __future__ import annotations

import base64
import logging
import os
import re
import subprocess
from pathlib import Path

from .clients import GitHub
from .coauthor import (DEFAULT_EMAIL, DEFAULT_NAME, commit_message, pr_body,
                       resolve_github_coauthor)

GITHUB_URL = re.compile(r"^https://github\.com/([\w.-]+)/([\w.-]+?)(?:\.git)?/?$")
MAX_OUTPUT = 3500
SKIP_DIRS = {".git", "node_modules", ".venv", "venv", "__pycache__", "dist", "build"}
SECRET_ENV = re.compile(r"(TOKEN|SECRET|API_KEY|PASSWORD)", re.I)


log = logging.getLogger(__name__)

_UNITTEST = re.compile(r"^python3?\s+-m\s+unittest\b(?P<rest>.*)$", re.I)
_DEMO_PATH = re.compile(r"(^|\s)demo[/\\]")


def normalize_demo_unittest(command: str, subdir: str | None = None) -> tuple[str, str | None]:
    """If tests are invoked as demo/test_... from the repo root, use discover -s demo."""
    m = _UNITTEST.match((command or "").strip())
    if not m or subdir:
        return command, subdir
    rest = m.group("rest") or ""
    if re.search(r"\bdiscover\b", rest) and re.search(r"-s\s+demo\b", rest):
        return command, subdir
    if _DEMO_PATH.search(rest):
        return "python3 -m unittest discover -s demo -q", None
    return command, subdir




class WorkspaceError(ValueError):
    pass


def _tail(text: str, limit: int = MAX_OUTPUT) -> str:
    return text if len(text) <= limit else "...(truncated)...\n" + text[-limit:]


def _git(repo_dir: Path, *args: str) -> str:
    out = subprocess.run(["git", "-C", str(repo_dir), *args], capture_output=True,
                         text=True, timeout=120)
    if out.returncode != 0:
        raise WorkspaceError(f"git {' '.join(args)} failed: {out.stderr.strip()}")
    return out.stdout.strip()


class Workspace:
    def __init__(self, root: Path, allow_file_urls: bool = False, command_timeout: int = 180,
                 coauthor_name: str = DEFAULT_NAME, coauthor_email: str = DEFAULT_EMAIL):
        self.root = root
        self.allow_file_urls = allow_file_urls
        self.command_timeout = command_timeout
        self.coauthor_name = coauthor_name or DEFAULT_NAME
        self.coauthor_email = coauthor_email or DEFAULT_EMAIL
        self.coauthor_github = ""  # set by the app from CHIT_COAUTHOR_GITHUB
        self._coauthor_resolved = False
        root.mkdir(parents=True, exist_ok=True)

    # --- repos -------------------------------------------------------------
    def repo_name(self, url: str) -> str:
        m = GITHUB_URL.match(url.strip())
        if m:
            return m.group(2)
        if self.allow_file_urls and url.startswith("file://"):
            return Path(url[len("file://"):]).name.removesuffix(".git")
        raise WorkspaceError("Only public https://github.com/<owner>/<repo> URLs are allowed.")

    def repo_dir(self, name: str) -> Path:
        path = (self.root / name).resolve()
        if path.parent != self.root.resolve() or not (path / ".git").is_dir():
            raise WorkspaceError(f"No cloned repo named {name!r}. Use clone_repo first.")
        return path

    def list_repos(self) -> list[str]:
        return sorted(p.name for p in self.root.iterdir() if (p / ".git").is_dir())

    def clone(self, url: str) -> str:
        name = self.repo_name(url)
        dest = self.root / name
        if (dest / ".git").is_dir():
            _git(dest, "fetch", "--depth", "50", "origin")
            return f"{name} already cloned; fetched latest. Path: {dest}"
        out = subprocess.run(["git", "clone", "--depth", "50", url.strip(), str(dest)],
                             capture_output=True, text=True, timeout=300)
        if out.returncode != 0:
            raise WorkspaceError(f"clone failed: {out.stderr.strip()}")
        files = sum(1 for _ in self._walk(dest))
        return f"Cloned {name} ({files} files) to {dest}"

    # --- files -------------------------------------------------------------
    def _safe_path(self, repo: str, rel: str) -> Path:
        base = self.repo_dir(repo)
        path = (base / rel).resolve()
        if path != base and base not in path.parents:
            raise WorkspaceError("Path escapes the repository.")
        return path

    def _walk(self, base: Path):
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = [d for d in dirnames if d not in SKIP_DIRS]
            for f in filenames:
                yield Path(dirpath) / f

    def list_files(self, repo: str, path: str = ".", limit: int = 200) -> str:
        base = self.repo_dir(repo)
        target = self._safe_path(repo, path)
        files = sorted(str(p.relative_to(base)) for p in self._walk(target))
        more = f"\n... and {len(files) - limit} more" if len(files) > limit else ""
        return "\n".join(files[:limit]) + more or "(no files)"

    def read_file(self, repo: str, path: str, max_chars: int = 8000) -> str:
        target = self._safe_path(repo, path)
        if not target.is_file():
            raise WorkspaceError(f"{path} is not a file.")
        text = target.read_text(errors="replace")
        return text if len(text) <= max_chars else text[:max_chars] + "\n...(truncated)"

    def write_file(self, repo: str, path: str, content: str) -> str:
        target = self._safe_path(repo, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content)
        return f"Wrote {len(content)} chars to {path}"

    def search(self, repo: str, pattern: str, limit: int = 60, subdir: str | None = None) -> str:
        base = self.repo_dir(repo)
        start = self._safe_path(repo, subdir) if subdir else base
        try:
            rx = re.compile(pattern, re.I)
        except re.error:
            rx = re.compile(re.escape(pattern), re.I)
        hits: list[str] = []
        for f in self._walk(start):
            try:
                for i, line in enumerate(f.read_text(errors="ignore").splitlines(), 1):
                    if rx.search(line):
                        hits.append(f"{f.relative_to(base)}:{i}: {line.strip()[:200]}")
                        if len(hits) >= limit:
                            return "\n".join(hits) + "\n...(more matches)"
            except OSError:
                continue
        return "\n".join(hits) or "No matches."

    # --- commands ----------------------------------------------------------
    def run(self, repo: str, command: str, timeout: int | None = None,
            subdir: str | None = None) -> str:
        command, subdir = normalize_demo_unittest(command, subdir)
        cwd = self.repo_dir(repo)
        if subdir:
            cwd = self._safe_path(repo, subdir)
            if not cwd.is_dir():
                raise WorkspaceError(f"{subdir} is not a directory in {repo}.")
        env = {k: v for k, v in os.environ.items() if not SECRET_ENV.search(k)}
        try:
            out = subprocess.run(command, shell=True, cwd=cwd, env=env, capture_output=True,
                                 text=True, timeout=timeout or self.command_timeout)
        except subprocess.TimeoutExpired:
            return f"Timed out after {timeout or self.command_timeout}s: {command}"
        return _tail(f"$ {command}\nexit code: {out.returncode}\n{out.stdout}{out.stderr}")

    def diff(self, repo: str) -> str:
        cwd = self.repo_dir(repo)
        _git(cwd, "add", "-A")
        stat = _git(cwd, "diff", "--cached", "--stat")
        if not stat:
            return "No changes."
        return _tail(stat + "\n\n" + _git(cwd, "diff", "--cached"))

    def patch(self, repo: str) -> str:
        """Untruncated unified diff of staged+unstaged work versus origin (or the index)."""
        cwd = self.repo_dir(repo)
        _git(cwd, "add", "-A")
        try:
            base = f"origin/{self.default_branch(repo)}"
            patch = _git(cwd, "diff", "--cached", base)
        except WorkspaceError:
            patch = _git(cwd, "diff", "--cached")
        return patch

    def diff_stat(self, repo: str) -> str:
        cwd = self.repo_dir(repo)
        _git(cwd, "add", "-A")
        return _git(cwd, "diff", "--cached", "--stat", f"origin/{self.default_branch(repo)}")

    def discard(self, repo: str) -> str:
        """Throw away all local work and return to the remote default branch."""
        cwd = self.repo_dir(repo)
        base = self.default_branch(repo)
        _git(cwd, "reset", "-q", "--hard", f"origin/{base}")
        _git(cwd, "clean", "-qfd")
        return f"Discarded local changes in {repo}; back on origin/{base}."

    # --- GitHub ------------------------------------------------------------
    def github_slug(self, repo: str) -> str:
        url = _git(self.repo_dir(repo), "remote", "get-url", "origin")
        m = GITHUB_URL.match(url)
        if not m:
            raise WorkspaceError(f"origin is not a GitHub URL: {url}")
        return f"{m.group(1)}/{m.group(2)}"

    def default_branch(self, repo: str) -> str:
        cwd = self.repo_dir(repo)
        try:
            return _git(cwd, "symbolic-ref", "--short", "refs/remotes/origin/HEAD").split("/", 1)[1]
        except WorkspaceError:
            return _git(cwd, "rev-parse", "--abbrev-ref", "HEAD")

    def changed_files(self, repo: str, base_ref: str) -> list[tuple[str, str]]:
        """(status, path) for everything that differs from base_ref, including uncommitted work."""
        cwd = self.repo_dir(repo)
        _git(cwd, "add", "-A")
        out = _git(cwd, "diff", "--cached", "--name-status", "--no-renames", base_ref)
        return [tuple(line.split("\t", 1)) for line in out.splitlines() if line]  # type: ignore[misc]

    def open_pull_request(self, gh: GitHub, repo: str, branch: str, title: str, body: str) -> str:
        """Publish local changes as a new branch + PR using the Git Data API.

        The GitHub token stays in the Sprites connector, so `git push` is not used."""
        slug = self.github_slug(repo)
        base = self.default_branch(repo)
        cwd = self.repo_dir(repo)
        changes = self.changed_files(repo, f"origin/{base}")
        if not changes:
            raise WorkspaceError("No changes to put in a pull request.")

        parent = gh.get_ref_sha(slug, base)
        base_tree = gh.get_commit_tree(slug, parent)
        entries = []
        for status, path in changes:
            if status.startswith("D"):
                entries.append({"path": path, "mode": "100644", "type": "blob", "sha": None})
                continue
            file = cwd / path
            content = base64.b64encode(file.read_bytes()).decode()
            mode = "100755" if os.access(file, os.X_OK) else "100644"
            entries.append({"path": path, "mode": mode, "type": "blob",
                            "sha": gh.create_blob(slug, content)})
        tree = gh.create_tree(slug, base_tree, entries)
        if self.coauthor_github and not self._coauthor_resolved:
            try:
                self.coauthor_name, self.coauthor_email = resolve_github_coauthor(
                    gh, self.coauthor_github)
                self._coauthor_resolved = True
            except Exception as exc:  # keep the configured name/email
                log.warning("could not resolve co-author %s: %s", self.coauthor_github, exc)
        message = commit_message(title, self.coauthor_name, self.coauthor_email)
        commit = gh.create_commit(slug, message, tree, parent)
        gh.create_ref(slug, branch, commit)
        pr = gh.create_pull(slug, title, branch, base, pr_body(body))
        return f"Opened PR #{pr.get('number')}: {pr.get('html_url')} ({len(entries)} files)"
