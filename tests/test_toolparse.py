"""Text-format tool calls (GLM-style XML and JSON) are parsed and never shown raw."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from chit.agent import Agent
from chit.app import ConsoleMessenger
from chit.intent import CODE, CHAT, route
from chit.memory import LocalMemory
from chit.toolparse import extract_tool_calls, normalize_call, strip_tool_markup
from chit.tools import Toolbox
from chit.workspace import Workspace

from .test_agent_app import make_app


class ParseTest(unittest.TestCase):
    def test_glm_arg_key_value(self):
        text, calls = extract_tool_calls(
            "I'm here! Let me check if there's a demo folder."
            "<tool_call>list_directory<arg_key>path</arg_key>"
            "<arg_value>.</arg_value></tool_call>")
        self.assertEqual(text, "I'm here! Let me check if there's a demo folder.")
        self.assertEqual(len(calls), 1)
        fn = calls[0]["function"]
        self.assertEqual(fn["name"], "list_directory")
        self.assertEqual(json.loads(fn["arguments"]), {"path": "."})
        name, args = normalize_call(fn["name"], json.loads(fn["arguments"]), "chit")
        self.assertEqual(name, "list_files")
        self.assertEqual(args, {"path": ".", "repo": "chit"})

    def test_shell_alias_and_strip(self):
        raw = ("Let me try a different approach to check the directory."
               "<tool_call>shell<arg_key>command</arg_key>"
               "<arg_value>ls -la</arg_value></tool_call>")
        text, calls = extract_tool_calls(raw)
        self.assertEqual(text, "Let me try a different approach to check the directory.")
        name, args = normalize_call(calls[0]["function"]["name"],
                                    json.loads(calls[0]["function"]["arguments"]), "chit")
        self.assertEqual(name, "run_command")
        self.assertEqual(args["command"], "ls -la")
        self.assertEqual(args["repo"], "chit")
        self.assertNotIn("<tool_call", strip_tool_markup(raw))

    def test_json_inside_tool_call(self):
        text, calls = extract_tool_calls(
            'Go.<tool_call>{"name": "list_repos", "arguments": {}}</tool_call>')
        self.assertEqual(text, "Go.")
        self.assertEqual(calls[0]["function"]["name"], "list_repos")

    def test_markup_only_strips_to_empty(self):
        self.assertEqual(strip_tool_markup(
            "<tool_call>shell<arg_key>command</arg_key><arg_value>ls</arg_value></tool_call>"), "")


class RouteDemoTest(unittest.TestCase):
    def test_demo_folder_questions_are_code(self):
        for text in ("is there a demo folder?",
                     "check the demo folder",
                     "list the files in the workspace",
                     "look at the demo directory"):
            self.assertEqual(route(text).action, CODE, text)

    def test_greetings_stay_chat(self):
        self.assertEqual(route("hi").action, CHAT)
        self.assertEqual(route("how are you?").action, CHAT)


class TextToolLoopTest(unittest.TestCase):
    def test_agent_runs_text_tool_calls_and_strips_markup(self):
        tmp = Path(tempfile.mkdtemp())
        ws = Workspace(tmp / "ws", allow_file_urls=True)
        box = Toolbox(ws, LocalMemory(tmp / "m.json"), None)

        class Scripted:
            def __init__(self):
                self.n = 0

            def chat(self, messages, tools=None, max_tokens=None, model=None):
                self.n += 1
                if self.n == 1:
                    return {"role": "assistant", "content":
                            "I'll list the repos."
                            "<tool_call>list_directory<arg_key>path</arg_key>"
                            "<arg_value>.</arg_value></tool_call>"}
                tool_msgs = [m for m in messages if m.get("role") == "tool"]
                self.tool_result = tool_msgs[-1]["content"] if tool_msgs else ""
                return {"role": "assistant", "content": "There are no repos cloned yet."}

        llm = Scripted()
        reply = Agent(llm, box).handle(1, "is there a demo folder?")
        self.assertEqual(llm.n, 2)
        self.assertIn("no repos", reply.lower())
        self.assertNotIn("<tool_call", reply)
        self.assertIn("No repos cloned yet", llm.tool_result)

    def test_plain_chat_escalates_when_model_emits_markup(self):
        """Even with tools=[] and max_steps=1, a text tool call is run, not sent."""
        tmp = Path(tempfile.mkdtemp())
        ws = Workspace(tmp / "ws", allow_file_urls=True)
        box = Toolbox(ws, LocalMemory(tmp / "m.json"), None)

        class Scripted:
            def __init__(self):
                self.n = 0
                self.saw_tools = False

            def chat(self, messages, tools=None, max_tokens=None, model=None):
                self.n += 1
                if tools:
                    self.saw_tools = True
                if self.n == 1:
                    return {"role": "assistant", "content":
                            "I'm here! Let me check if there's a demo folder."
                            "<tool_call>list_directory<arg_key>path</arg_key>"
                            "<arg_value>.</arg_value></tool_call>"}
                return {"role": "assistant", "content": "The demo folder is there."}

        llm = Scripted()
        reply = Agent(llm, box, max_steps=10).handle(
            1, "is there a demo folder?", tools=[], max_steps=1)
        self.assertGreaterEqual(llm.n, 2)
        self.assertTrue(llm.saw_tools)
        self.assertEqual(reply, "The demo folder is there.")
        self.assertNotIn("<tool_call", reply)

    def test_app_does_not_send_raw_markup(self):
        tmp = Path(tempfile.mkdtemp())
        app = make_app(tmp, OWNER_CHAT_ID="1", GUEST_MODE="on", STICKERS="off")

        class Scripted:
            def __init__(self):
                self.n = 0

            def chat(self, messages, tools=None, max_tokens=None, model=None):
                self.n += 1
                if self.n == 1:
                    return {"role": "assistant", "content":
                            "I'm here! Let me check if there's a demo folder."
                            "<tool_call>list_directory<arg_key>path</arg_key>"
                            "<arg_value>.</arg_value></tool_call>"}
                return {"role": "assistant", "content": "There's a demo folder."}

        app.agent.llm = Scripted()
        app._llm = app.agent.llm
        app.handle_update({"update_id": 1, "message": {
            "message_id": 9, "chat": {"id": 1},
            "text": "is there a demo folder?"}})
        sent = [text for _, text in app.messenger.sent]
        self.assertTrue(sent)
        self.assertFalse(any("<tool_call" in text for text in sent))
        self.assertTrue(any("demo folder" in text.lower() or "On it" in text for text in sent))
