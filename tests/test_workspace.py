import subprocess
import tempfile
import unittest
from pathlib import Path

from pocketdev.clients import GitHub
from pocketdev.workspace import Workspace, WorkspaceError

from .helpers import FakeTransport, make_origin_repo


class WorkspaceTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.origin = make_origin_repo(self.tmp)
        self.ws = Workspace(self.tmp / "ws", allow_file_urls=True, command_timeout=30)
        self.ws.clone(f"file://{self.origin}")

    def test_rejects_non_github_urls(self):
        ws = Workspace(self.tmp / "ws2")
        for url in ["https://gitlab.com/a/b", "file:///etc", "git@github.com:a/b.git",
                    "https://github.com/a/b; rm -rf /"]:
            with self.assertRaises(WorkspaceError):
                ws.repo_name(url)
        self.assertEqual(ws.repo_name("https://github.com/coderhema/pocket-dev.git"), "pocket-dev")

    def test_list_read_search(self):
        self.assertIn("calc.py", self.ws.list_files("demo"))
        self.assertIn("return a + b", self.ws.read_file("demo", "calc.py"))
        self.assertIn("calc.py:1:", self.ws.search("demo", r"def add"))

    def test_path_traversal_blocked(self):
        with self.assertRaises(WorkspaceError):
            self.ws.read_file("demo", "../../etc/passwd")
        with self.assertRaises(WorkspaceError):
            self.ws.repo_dir("..")

    def test_run_tests_and_secret_env_stripped(self):
        out = self.ws.run("demo", "python3 -m unittest -q")
        self.assertIn("exit code: 0", out)
        import os
        os.environ["FAKE_API_KEY"] = "shh"
        try:
            self.assertNotIn("shh", self.ws.run("demo", "env"))
        finally:
            del os.environ["FAKE_API_KEY"]

    def test_diff(self):
        self.assertEqual(self.ws.diff("demo"), "No changes.")
        self.ws.write_file("demo", "calc.py", "def add(a, b):\n    return b + a\n")
        self.assertIn("calc.py", self.ws.diff("demo"))

    def test_open_pull_request_uses_git_data_api(self):
        repo_dir = self.ws.repo_dir("demo")
        subprocess.run(["git", "-C", str(repo_dir), "remote", "set-url", "origin",
                        "https://github.com/coderhema/demo.git"], check=True)
        self.ws.write_file("demo", "calc.py", "def add(a, b):\n    return a + b  # fixed\n")
        self.ws.write_file("demo", "NEW.md", "hello\n")
        (repo_dir / "test_calc.py").unlink()
        fake = FakeTransport({
            ("GET", "/git/ref/heads/main"): {"object": {"sha": "parent"}},
            ("GET", "/git/commits/parent"): {"tree": {"sha": "basetree"}},
            ("POST", "/git/blobs"): {"sha": "blob"},
            ("POST", "/git/trees"): {"sha": "tree"},
            ("POST", "/git/commits"): {"sha": "commit"},
            ("POST", "/git/refs"): {},
            ("POST", "/pulls"): {"number": 7, "html_url": "https://github.com/coderhema/demo/pull/7"},
        })
        gh = GitHub("https://gw/github/conn", transport=fake)
        result = self.ws.open_pull_request(gh, "demo", "pocket-dev/fix", "Fix add", "body")
        self.assertIn("PR #7", result)
        tree_body = next(b for m, u, h, b in fake.calls if u.endswith("/git/trees"))
        paths = {e["path"]: e["sha"] for e in tree_body["tree"]}
        self.assertEqual(paths, {"calc.py": "blob", "NEW.md": "blob", "test_calc.py": None})
        pull = fake.calls[-1]
        self.assertEqual(pull[1], "https://gw/github/conn/repos/coderhema/demo/pulls")
        self.assertEqual(pull[3]["base"], "main")
        self.assertNotIn("Authorization", pull[2])  # gateway attaches the token

    def test_pull_request_requires_changes(self):
        subprocess.run(["git", "-C", str(self.ws.repo_dir("demo")), "remote", "set-url", "origin",
                        "https://github.com/coderhema/demo.git"], check=True)
        with self.assertRaises(WorkspaceError):
            self.ws.open_pull_request(GitHub("https://gw", transport=FakeTransport()),
                                      "demo", "b", "t", "b")


if __name__ == "__main__":
    unittest.main()
