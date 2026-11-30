"""Guest mode: demo-only workspace, simulated PRs, rate limits, owner unchanged."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from chit.app import App
from chit.clients import GitHub
from chit.config import Config
from chit.limits import GuestLimits
from chit.memory import LocalMemory
from chit.policy import GuestPolicy
from chit.tools import Toolbox
from chit.workspace import Workspace

from .helpers import FakeTransport, make_origin_repo
from .test_agent_app import ConsoleMessenger, make_app


def make_chit_origin(tmp: Path) -> Path:
    """A bare origin named chit, with the bundled demo/ layout and a file outside it."""
    src = tmp / "chit-src"
    src.mkdir()
    demo = src / "demo"
    demo.mkdir()
    (demo / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    (demo / "test_calc.py").write_text(
        "import unittest\nfrom calc import add\n\n"
        "class T(unittest.TestCase):\n    def test_add(self):\n        self.assertEqual(add(2, 3), 5)\n")
    (src / "OWNER_ONLY.md").write_text("owner secret note\n")
    run = lambda *a: subprocess.run(a, cwd=src, check=True, capture_output=True)
    run("git", "init", "-q", "-b", "main")
    run("git", "config", "user.email", "t@example.com")
    run("git", "config", "user.name", "t")
    run("git", "add", "-A")
    run("git", "commit", "-qm", "init")
    bare = tmp / "chit.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(src), str(bare)], check=True)
    return bare


def guest_app(tmp: Path, **overrides) -> App:
    origin = overrides.pop("origin", None) or make_chit_origin(tmp)
    env = {
        "GUEST_MODE": "on",
        "OWNER_CHAT_ID": "1",
        "GUEST_DAILY_LIMIT": "100",
        "GUEST_GLOBAL_DAILY_LIMIT": "5000",
        "GUEST_CODE_DAILY_LIMIT": "20",
        "GUEST_CODE_GLOBAL_DAILY_LIMIT": "500",
        "GUEST_SEARCH_DAILY_LIMIT": "20",
        "GUEST_SEARCH_GLOBAL_DAILY_LIMIT": "300",
        "GUEST_REPO_URL": f"file://{origin}",
        "ALLOW_FILE_URLS": "1",
        "MOCK_LLM": "1",
        "WORKSPACE_DIR": str(tmp / "ws"),
        "DATA_DIR": str(tmp / "data"),
        "TELEGRAM_WEBHOOK_SECRET": "s3cret",
        "STICKERS": "off",
        **overrides,
    }
    return App.from_config(Config.from_env(env), ConsoleMessenger(quiet=True)), origin


class GuestPolicyTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.origin = make_chit_origin(self.tmp)
        self.ws = Workspace(self.tmp / "ws", allow_file_urls=True)
        self.box = Toolbox(
            self.ws, LocalMemory(self.tmp / "m.json"),
            github=GitHub("https://gw/github/c", transport=FakeTransport({
                ("POST", "/pulls"): {"number": 9, "html_url": "https://example/pull/9"},
            })),
            policy=GuestPolicy(f"file://{self.origin}", allow_file_urls=True),
            chat_id=99,
        )
        self.assertIn("Cloned chit", self.box.call("clone_repo", {"url": f"file://{self.origin}"}))

    def test_rejects_other_repos_and_paths_outside_demo(self):
        self.assertIn("only clone", self.box.call("clone_repo",
                                                 {"url": "https://github.com/someone/else"}))
        self.assertIn("only use the chit repo", self.box.call("read_file",
                                                              {"repo": "other", "path": "demo/calc.py"}))
        # a path with .. is rewritten into demo/ and rejected before it can leave the repo
        self.assertIn("Error", self.box.call("read_file", {"repo": "chit", "path": "../OWNER_ONLY.md"}))
        self.assertNotIn("owner secret", self.box.call("read_file", {"repo": "chit", "path": "OWNER_ONLY.md"}))
        listing = self.box.call("list_files", {"repo": "chit"})
        self.assertIn("demo/calc.py", listing)
        self.assertNotIn("OWNER_ONLY.md", listing)

    def test_blocks_arbitrary_shell_allows_unittest(self):
        self.assertIn("only run the demo tests",
                      self.box.call("run_command", {"repo": "chit", "command": "rm -rf /"}))
        self.assertIn("only run the demo tests",
                      self.box.call("run_command", {"repo": "chit", "command": "env"}))
        out = self.box.call("run_command",
                            {"repo": "chit", "command": "cd demo && python3 -m unittest -q"})
        self.assertIn("FAILED", out)
        self.assertIn("exit code:", out)
        discover = self.box.call("run_command", {
            "repo": "chit",
            "command": "python3 -m unittest discover -s demo -q",
        })
        self.assertIn("exit code:", discover)
        self.assertNotIn("only run the demo tests", discover)
        root_path = self.box.call("run_command", {
            "repo": "chit",
            "command": "python3 -m unittest -q demo/test_calc.py",
        })
        self.assertIn("exit code:", root_path)
        self.assertNotIn("only run the demo tests", root_path)

    def test_approve_is_simulated_even_if_github_is_configured(self):
        self.box.call("write_file", {"repo": "chit", "path": "calc.py",
                                     "content": "def add(a, b):\n    return a + b\n"})
        msg = self.box.call("propose_changes",
                            {"repo": "chit", "title": "Fix add", "body": "fix"})
        self.assertIn("simulated", msg.lower())
        proposal_id = next(iter(self.box.proposals))
        result = self.box.approve(proposal_id)
        self.assertIn("Simulated PR", result)
        self.assertIn("return a + b", result)
        self.assertEqual(self.box.github.transport.calls, [])  # type: ignore[union-attr]
        self.assertIn("create_issue",
                      self.box.call("create_issue", {"repo_slug": "coderhema/chit",
                                                     "title": "x", "body": "y"}))


class GuestAppTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.app, self.origin = guest_app(self.tmp)
        self.uid = 0

    def say(self, text, chat_id=7):
        self.uid += 1
        self.app.handle_update({"update_id": self.uid,
                                "message": {"chat": {"id": chat_id}, "text": text}})
        return self.app.messenger.sent[-1][1]

    def press(self, data, chat_id=7):
        self.uid += 1
        self.app.handle_update({"update_id": self.uid, "callback_query": {
            "id": f"cb{self.uid}", "data": data, "message": {"chat": {"id": chat_id}}}})
        return self.app.messenger.sent[-1][1]

    def test_start_explains_guest_vs_owner(self):
        guest = self.say("/start", 7)
        self.assertIn("guest mode", guest.lower())
        self.assertIn("simulated PR", guest)
        self.assertIn("Your chat id: 7", guest)
        owner = self.say("/start", 1)
        self.assertIn("full access", owner.lower())
        self.assertIn("real PR", owner)

    def test_guest_cannot_open_a_pr(self):
        # attach a GitHub client to prove it is still not called
        fake = FakeTransport({
            ("POST", "/pulls"): {"number": 3, "html_url": "https://github.com/coderhema/chit/pull/3"},
        })
        self.app.agent.toolbox.github = GitHub("https://gw/github/c", transport=fake)
        self.app.github_enabled = True
        self.say(f"clone file://{self.origin}")
        self.say("write chit calc.py def add(a, b):\n    return a + b")
        self.say("propose chit Fix add")
        _, _, buttons = self.app.messenger.cards[-1]
        result = self.press(dict(buttons)["Approve"])
        self.assertIn("Simulated PR", result)
        self.assertIn("return a + b", result)
        self.assertEqual(fake.calls, [])

    def test_rate_limit_per_guest_and_global(self):
        self.app.limits = GuestLimits(
            self.tmp / "data" / "guest_limits.json",
            chat_per_chat=2, chat_global=3,
            code_per_chat=20, code_global=20,
            search_per_chat=20, search_global=20)
        self.say("/help", 7)  # must not consume a slot
        self.assertIn("2 chat messages", self.app.messenger.sent[-1][1])
        self.assertIsNone(self.app.limits.deny_reason(7, "chat"))
        self.say("hello", 7)
        self.say("hello again", 7)
        blocked = self.say("one more", 7)
        self.assertIn("2 guest chat messages for today", blocked)
        # another guest hits the global chat cap after one more run
        self.say("hello", 8)
        global_block = self.say("hello again", 8)
        self.assertIn("paused for today", global_block)
        # counters persist
        again = GuestLimits(
            self.tmp / "data" / "guest_limits.json",
            chat_per_chat=2, chat_global=3)
        self.assertIsNotNone(again.deny_reason(7, "chat"))
        # a new day resets
        again.today = lambda: "2099-01-01"
        self.assertIsNone(again.deny_reason(7, "chat"))

    def test_old_three_try_count_does_not_block_under_new_caps(self):
        """A guest who already used the old 3-try cap can keep chatting."""
        path = self.tmp / "data" / "legacy_limits.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"day": "2000-01-01", "global": 30, "chats": {"7": 3}}')
        # even if the file is "today", the old shape is ignored and buckets start fresh
        limits = GuestLimits(path, chat_per_chat=100, chat_global=5000)
        limits.today = lambda: "2000-01-01"
        self.assertIsNone(limits.deny_reason(7, "chat"))
        self.assertEqual(limits.remaining(7, "chat"), (100, 5000))

    def test_coding_limit_is_separate_from_chat(self):
        self.app.limits = GuestLimits(
            self.tmp / "data" / "split.json",
            chat_per_chat=1, chat_global=10,
            code_per_chat=1, code_global=10,
            search_per_chat=5, search_global=5)
        self.say("hello", 7)
        chat_block = self.say("hello again", 7)
        self.assertIn("guest chat message", chat_block)
        # a coding request still has its own allowance
        self.assertIsNone(self.app.limits.deny_reason(7, "code"))
        self.say("fix the failing test in demo", 7)
        code_block = self.say("fix the failing test in demo", 7)
        self.assertIn("demo coding", code_block)

    def test_guest_can_search_until_the_daily_cap(self):
        from chit.clients import Apify
        from .helpers import FakeTransport
        self.app.limits = GuestLimits(
            self.tmp / "data" / "search.json",
            chat_per_chat=10, chat_global=10,
            code_per_chat=10, code_global=10,
            search_per_chat=2, search_global=10)
        self.app.apify = Apify("https://gw/apify/c", transport=FakeTransport({
            ("POST", "/runs"): {"data": {"id": "r1", "status": "READY"}},
            ("GET", "/actor-runs/r1"): {"data": {"id": "r1", "status": "SUCCEEDED",
                                                 "defaultDatasetId": "d1"}},
            ("GET", "/datasets/d1/items"): [
                {"metadata": {"url": "https://fly.io/hacksgiving", "title": "Hacksgiving"},
                 "markdown": "Build an agent on a Sprite."}],
        }))
        first = self.say("/search Fly.io Hacksgiving", 7)
        self.assertIn("Hacksgiving", first)
        self.assertNotIn("owner-only", first.lower())
        self.say("search the web for Fly.io Sprites", 7)
        blocked = self.say("/search something else", 7)
        self.assertIn("2 web searches for today", blocked)
        # chat still works
        chat = self.say("hello", 7)
        self.assertNotIn("web searches", chat)

    def test_guest_memory_is_isolated(self):
        self.app.memory.remember("chit", "owner private plan")
        self.say(f"clone file://{self.origin}", 7)
        self.say("remember chit: guest saw the tests fail", 7)
        guest_mem = self.app._agent_for(7).toolbox.memory
        self.assertTrue(guest_mem.recall("chit", "tests"))
        self.assertFalse(any("private plan" in n for n in guest_mem.recall("chit", "plan")))
        self.assertFalse(any("guest saw" in n for n in self.app.memory.recall("chit", "guest")))

    def test_owner_is_unaffected(self):
        (self.tmp / "owner").mkdir()
        origin = make_origin_repo(self.tmp / "owner")
        # owner still uses the shared workspace and can clone a different repo
        self.say(f"clone file://{origin}", 1)
        self.assertIn("Cloned demo", self.app.messenger.sent[-1][1])
        # guest limits do not count owner messages
        self.app.limits = GuestLimits(
            self.tmp / "data" / "caps.json",
            chat_per_chat=1, chat_global=1)
        for _ in range(3):
            self.say("/status", 1)
        self.assertIsNone(self.app.limits.deny_reason(7, "chat"))
        # owner approval still opens a real PR (existing flow, tighter check here)
        repo_dir = self.app.agent.toolbox.workspace.repo_dir("demo")
        subprocess.run(["git", "-C", str(repo_dir), "remote", "set-url", "origin",
                        "https://github.com/coderhema/demo.git"], check=True)
        fake = FakeTransport({
            ("GET", "/git/ref/heads/main"): {"object": {"sha": "parent"}},
            ("GET", "/git/commits/parent"): {"tree": {"sha": "basetree"}},
            ("POST", "/git/blobs"): {"sha": "blob"},
            ("POST", "/git/trees"): {"sha": "tree"},
            ("POST", "/git/commits"): {"sha": "commit"},
            ("POST", "/git/refs"): {},
            ("POST", "/pulls"): {"number": 3, "html_url": "https://github.com/coderhema/demo/pull/3"},
        })
        self.app.agent.toolbox.github = GitHub("https://gw/github/c", transport=fake)
        self.say("write demo NOTES.md hello from owner", 1)
        self.say("propose demo Add notes", 1)
        buttons = dict(self.app.messenger.cards[-1][2])
        result = self.press(buttons["Approve"], chat_id=1)
        self.assertIn("PR #3", result)
        self.assertTrue(any(c[1].endswith("/pulls") for c in fake.calls))

    def test_guest_mode_off_rejects_strangers(self):
        app = make_app(self.tmp, OWNER_CHAT_ID="1", GUEST_MODE="off")
        app.handle_update({"update_id": 1, "message": {"chat": {"id": 7}, "text": "/start"}})
        self.assertIn("Not authorized", app.messenger.sent[-1][1])


if __name__ == "__main__":
    unittest.main()
