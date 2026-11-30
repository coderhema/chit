"""Demo fast path: attach failing tests and files so the agent can propose in a few steps."""

from __future__ import annotations

import json
import subprocess
import tempfile
import unittest
from pathlib import Path

from chit.clients import LLM
from chit.config import Config
from chit.demofix import (CODE_MAX_STEPS, DEMO_FIX_STEPS, collect_demo_brief,
                          looks_like_demo_fix)
from chit.workspace import Workspace

from .test_agent_app import make_app, tool_call


BUGGY_CALC = (
    "def add(a, b):\n"
    "    return a - b  # bug for the demo: Chit should find and fix this\n"
    "\n"
    "\n"
    "def mul(a, b):\n"
    "    return a * b\n"
)
FIXED_CALC = (
    "def add(a, b):\n"
    "    return a + b\n"
    "\n"
    "\n"
    "def mul(a, b):\n"
    "    return a * b\n"
)
TEST_CALC = (
    "import unittest\n"
    "\n"
    "from calc import add, mul\n"
    "\n"
    "\n"
    "class CalcTest(unittest.TestCase):\n"
    "    def test_add(self):\n"
    "        self.assertEqual(add(2, 3), 5)\n"
    "\n"
    "    def test_mul(self):\n"
    "        self.assertEqual(mul(2, 3), 6)\n"
)


def make_buggy_chit(tmp: Path) -> Path:
    src = tmp / "chit-src"
    src.mkdir()
    demo = src / "demo"
    demo.mkdir()
    (demo / "calc.py").write_text(BUGGY_CALC)
    (demo / "test_calc.py").write_text(TEST_CALC)
    run = lambda *a: subprocess.run(a, cwd=src, check=True, capture_output=True)
    run("git", "init", "-q", "-b", "main")
    run("git", "config", "user.email", "t@example.com")
    run("git", "config", "user.name", "t")
    run("git", "add", "-A")
    run("git", "commit", "-qm", "init")
    bare = tmp / "chit.git"
    subprocess.run(["git", "clone", "-q", "--bare", str(src), str(bare)], check=True)
    return bare


class LooksLikeDemoFixTest(unittest.TestCase):
    def test_demo_phrases_match(self):
        for text in (
            "fix the failing test in demo",
            "fix the failing test",
            "run the demo tests and fix what's failing",
            "please fix the failing tests in the demo folder",
        ):
            self.assertTrue(looks_like_demo_fix(text), text)

    def test_other_code_requests_do_not_match(self):
        for text in (
            "clone the repo and fix the tests",
            "what do you remember about that repo?",
            "hi there",
        ):
            self.assertFalse(looks_like_demo_fix(text), text)


class CollectBriefTest(unittest.TestCase):
    def test_brief_includes_bug_and_failing_output(self):
        tmp = Path(tempfile.mkdtemp())
        origin = make_buggy_chit(tmp)
        ws = Workspace(tmp / "ws", allow_file_urls=True)
        ws.clone(f"file://{origin}")
        brief = collect_demo_brief(ws, f"file://{origin}", "demo")
        self.assertIn("return a - b", brief)
        self.assertIn("test_add", brief)
        self.assertTrue("FAIL" in brief or "AssertionError" in brief or "FAILED" in brief)
        self.assertIn("propose_changes", brief)
        self.assertIn("repo chit", brief)


class DemoFixAppTest(unittest.TestCase):
    def test_agent_sees_brief_and_proposes_in_two_steps(self):
        tmp = Path(tempfile.mkdtemp())
        origin = make_buggy_chit(tmp)
        url = f"file://{origin}"
        app = make_app(tmp, OWNER_CHAT_ID="1", GUEST_MODE="on", STICKERS="off",
                       GUEST_REPO_URL=url)
        app.agent.toolbox.workspace.clone(url)

        class Capture:
            def __init__(self):
                self.systems = []
                self.max_steps = []
                self.n = 0

            def chat(self, messages, tools=None, max_tokens=None, model=None):
                self.systems.append(messages[0]["content"] if messages else "")
                self.n += 1
                if self.n == 1:
                    return tool_call("write_file", repo="chit", path="demo/calc.py",
                                     content=FIXED_CALC)
                if self.n == 2:
                    return tool_call("run_command", repo="chit",
                                     command="python3 -m unittest -q", subdir="demo")
                return tool_call("propose_changes", repo="chit",
                                 title="Fix add", body="add should add.")

        cap = Capture()
        # Wrap handle to record max_steps.
        orig = app.agent.handle

        def wrapped(*args, **kwargs):
            cap.max_steps.append(kwargs.get("max_steps"))
            return orig(*args, **kwargs)

        app.agent.handle = wrapped
        app.agent.llm = cap
        app._llm = cap
        reply, kind = app._respond(1, "fix the failing test in demo")
        self.assertEqual(cap.max_steps, [DEMO_FIX_STEPS])
        self.assertIn("return a - b", cap.systems[0])
        self.assertTrue("FAIL" in cap.systems[0] or "AssertionError" in cap.systems[0])
        self.assertTrue(app.agent.toolbox.new_proposals)
        self.assertEqual(app.agent.toolbox.new_proposals[0].repo, "chit")
        self.assertEqual(kind, "agent")
        self.assertTrue(reply)

    def test_ordinary_code_tasks_are_capped(self):
        tmp = Path(tempfile.mkdtemp())
        app = make_app(tmp, OWNER_CHAT_ID="1", STICKERS="off")
        seen = {}

        class Echo:
            def chat(self, messages, tools=None, max_tokens=None, model=None):
                return {"role": "assistant", "content": "ok"}

        orig = app.agent.handle

        def wrapped(*args, **kwargs):
            seen["max_steps"] = kwargs.get("max_steps")
            return orig(*args, **kwargs)

        app.agent.handle = wrapped
        app.agent.llm = Echo()
        app._llm = app.agent.llm
        app._respond(1, "clone https://github.com/coderhema/chit and list the files")
        self.assertEqual(seen["max_steps"], CODE_MAX_STEPS)


    def test_auto_proposes_when_model_forgets_the_card(self):
        tmp = Path(tempfile.mkdtemp())
        origin = make_buggy_chit(tmp)
        url = f"file://{origin}"
        app = make_app(tmp, OWNER_CHAT_ID="1", GUEST_MODE="on", STICKERS="off",
                       GUEST_REPO_URL=url)
        app.agent.toolbox.workspace.clone(url)

        class WriteOnly:
            def chat(self, messages, tools=None, max_tokens=None, model=None):
                last = messages[-1]
                if last.get("role") == "tool":
                    return {"role": "assistant", "content": "I hit my step limit. Last result: wrote file"}
                return tool_call("write_file", repo="chit", path="demo/calc.py",
                                 content=FIXED_CALC)

        app.agent.llm = WriteOnly()
        app._llm = app.agent.llm
        app.agent.max_steps = 1
        reply, kind = app._respond(1, "fix the failing test in demo")
        self.assertTrue(app.agent.toolbox.new_proposals)
        self.assertEqual(app.agent.toolbox.new_proposals[0].repo, "chit")
        self.assertIn("diff card", reply.lower())
        self.assertEqual(kind, "agent")


class TimeoutConfigTest(unittest.TestCase):

    def test_llm_default_timeout_is_sixty(self):
        cfg = Config.from_env({"LLM_API_URL": "https://example.invalid/v1",
                               "LLM_MODEL": "m"})
        self.assertEqual(cfg.llm_timeout, 60)
        client = LLM("https://example.invalid/v1", "m", "e")
        self.assertEqual(client.timeout, 60)
        client = LLM("https://example.invalid/v1", "m", "e", timeout=45)
        self.assertEqual(client.timeout, 45)
