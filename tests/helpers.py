from __future__ import annotations

import subprocess
from pathlib import Path


class FakeTransport:
    """Records requests and answers from a route table: (method, url-suffix) -> response."""

    def __init__(self, routes: dict[tuple[str, str], object] | None = None):
        self.routes = routes or {}
        self.calls: list[tuple[str, str, dict, object]] = []

    def __call__(self, method, url, headers, body, timeout):
        self.calls.append((method, url, headers, body))
        for (m, suffix), resp in self.routes.items():
            if m == method and url.endswith(suffix):
                return resp(body) if callable(resp) else resp
        return {}


def make_origin_repo(tmp: Path, name: str = "demo") -> Path:
    """A bare 'origin' repo with one commit on main, for file:// clones."""
    src = tmp / f"{name}-src"
    src.mkdir()
    run = lambda *a: subprocess.run(a, cwd=src, check=True, capture_output=True)
    run("git", "init", "-q", "-b", "main")
    run("git", "config", "user.email", "t@example.com")
    run("git", "config", "user.name", "t")
    (src / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (src / "test_calc.py").write_text(
        "import unittest\nfrom calc import add\n\n"
        "class T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 2), 4)\n")
    run("git", "add", "-A")
    run("git", "commit", "-qm", "init")
    bare = tmp / f"{name}.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(src), str(bare)], check=True)
    return bare
