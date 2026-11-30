"""Give the coding agent the failing demo tests and files up front.

The goal is a fix in one or two tool steps instead of spending the first
minutes listing directories and reading files.
"""

from __future__ import annotations

import logging
import re
from pathlib import Path

from .workspace import Workspace, WorkspaceError

log = logging.getLogger(__name__)

# "fix the failing test", "fix the failing test in demo",
# "run the demo tests and fix what's failing"
DEMO_FIX = re.compile(
    r"\bfix the failing tests?\b"
    r"|\b(fix|repair|correct)\b.{0,40}\b(failing|failed|broken)\b.{0,20}\btests?\b"
    r"|\b(run|check|fix)\b.{0,40}\bdemo\b.{0,40}\b(tests?|failing)\b"
    r"|\bdemo\b.{0,40}\b(failing|failed|broken)\b.{0,20}\btests?\b",
    re.I,
)

CODE_MAX_STEPS = 15
DEMO_FIX_STEPS = 15
TEST_TIMEOUT = 20
FILE_CHARS = 4000


def looks_like_demo_fix(text: str) -> bool:
    return bool(DEMO_FIX.search(text or ""))


def _demo_root(workspace: Workspace, repo: str, subdir: str) -> Path | None:
    root = workspace.repo_dir(repo)
    demo = root / subdir
    if demo.is_dir() and any(demo.glob("*.py")):
        return demo
    if (root / "test_calc.py").is_file() or (root / "calc.py").is_file():
        return root
    return None


def find_demo_repo(workspace: Workspace, subdir: str = "demo") -> str | None:
    for name in workspace.list_repos():
        try:
            if _demo_root(workspace, name, subdir) is not None:
                return name
        except WorkspaceError:
            continue
    return None


def collect_demo_brief(workspace: Workspace, repo_url: str = "",
                       subdir: str = "demo") -> str:
    """Return a system brief with current demo files and test output, or ''."""
    repo = find_demo_repo(workspace, subdir)
    if repo is None and repo_url:
        try:
            workspace.clone(repo_url)
            repo = workspace.repo_name(repo_url)
        except Exception as exc:
            log.warning("demo brief: clone failed: %s", exc)
            return ""
    if repo is None:
        return ""
    try:
        demo = _demo_root(workspace, repo, subdir)
    except WorkspaceError as exc:
        log.warning("demo brief: %s", exc)
        return ""
    if demo is None:
        return ""
    root = workspace.repo_dir(repo)
    rel = str(demo.relative_to(root)) if demo != root else None
    chunks: list[str] = []
    for path in sorted(demo.iterdir()):
        if not path.is_file() or path.suffix not in {".py", ".md"}:
            continue
        if path.name.startswith("."):
            continue
        text = path.read_text(errors="replace")
        if len(text) > FILE_CHARS:
            text = text[:FILE_CHARS] + "\n...(truncated)"
        chunks.append(f"### {path.relative_to(root)}\n```\n{text}\n```")
    try:
        output = workspace.run(
            repo,
            f"python3 -m unittest discover -s {rel} -q" if rel else "python3 -m unittest -q",
            timeout=TEST_TIMEOUT)
    except Exception as exc:
        output = f"(could not run tests: {exc})"
    return (
        f"The person wants the failing tests in {subdir}/ of the {repo} repo fixed.\n"
        "You already have the current files and the failing test output below. "
        "Do not list files, search the repo, or read the files again.\n"
        "1. Edit the buggy file now. The test output tells you exactly what is wrong.\n"
        "2. Re-run only the demo tests from the repo root with this exact command:\n"
        f"   python3 -m unittest discover -s {subdir} -q\n"
        "   You may also run `python3 -m unittest -q` with subdir set to "
        f"{subdir}. Do not run a bare `python3 -m unittest -q` from the repo "
        "root (that runs the whole suite). If the tests already passed, do not run them again.\n"
        f"3. You must call propose_changes for repo {repo} with a short title and body. "
        "Do this as soon as the tests pass. A text reply is not enough.\n\n"
        + "\n\n".join(chunks)
        + "\n\n### Test output\n```\n" + output[:3500] + "\n```"
    )


def finish_demo_fix(toolbox, subdir: str = "demo") -> bool:
    """If the agent fixed demo files but forgot propose_changes, send the card anyway."""
    if getattr(toolbox, "new_proposals", None):
        return False
    repo = find_demo_repo(toolbox.workspace, subdir)
    if not repo:
        return False
    try:
        diff = toolbox.workspace.diff(repo)
    except Exception as exc:
        log.warning("demo finish: diff failed: %s", exc)
        return False
    if not diff or diff.strip() == "No changes.":
        return False
    rel = subdir if (toolbox.workspace.repo_dir(repo) / subdir).is_dir() else None
    try:
        output = toolbox.workspace.run(
            repo, f"python3 -m unittest discover -s {subdir} -q" if rel else
            "python3 -m unittest -q", timeout=TEST_TIMEOUT)
    except Exception as exc:
        log.warning("demo finish: tests failed to run: %s", exc)
        return False
    if "exit code: 0" not in output:
        log.info("demo finish: tests not passing, not proposing")
        return False
    try:
        result = toolbox.call("propose_changes", {
            "repo": repo,
            "title": "Fix failing demo tests",
            "body": "Fixed the failing tests in demo/.",
        })
    except Exception as exc:
        log.warning("demo finish: propose failed: %s", exc)
        return False
    if "Diff card sent" in result:
        log.info("demo finish: auto-proposed changes in %s", repo)
        return True
    log.info("demo finish: propose returned %s", result[:200])
    return False
