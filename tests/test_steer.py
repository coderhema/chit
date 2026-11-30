"""If a new chat message arrives while Chit is still writing, answer the latest one."""

from __future__ import annotations

import threading
import tempfile
import time
import unittest
from pathlib import Path

from tests.test_agent_app import make_app


class GatedLLM:
    """Blocks selected chat() calls until a test releases them."""

    def __init__(self):
        self.calls: list[dict] = []
        self.entered = threading.Event()
        self.release = threading.Event()
        self.gate_tools = False
        self.gate_substr = ""

    def chat(self, messages, tools=None, max_tokens=None, model=None):
        text = ""
        for msg in reversed(messages):
            if msg.get("role") == "user":
                text = msg.get("content") or ""
                break
        system = ""
        if messages and messages[0].get("role") == "system":
            system = messages[0].get("content") or ""
        rec = {"text": text, "system": system, "tools": tools}
        self.calls.append(rec)
        should_gate = False
        if self.gate_tools and tools:
            should_gate = True
        if self.gate_substr and self.gate_substr in text:
            should_gate = True
        if should_gate:
            self.entered.set()
            if not self.release.wait(timeout=5):
                return {"role": "assistant", "content": "gated-timeout"}
        if "2+2" in text:
            return {"role": "assistant", "content": "four"}
        if text.strip().lower() in {"hi", "hello", "hey"}:
            return {"role": "assistant", "content": "hey there"}
        return {"role": "assistant", "content": f"reply:{text[:60]}"}


class SteerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.app = make_app(self.tmp, OWNER_CHAT_ID="1", GUEST_MODE="on", STICKERS="off")
        self.app.steer_wait = 0
        self.llm = GatedLLM()
        self.app.agent.llm = self.llm
        self.app._llm = self.llm
        self.uid = 0

    def update(self, text, message_id, chat_id=1):
        self.uid += 1
        return {"update_id": self.uid, "message": {
            "message_id": message_id, "chat": {"id": chat_id}, "text": text}}

    def replies(self):
        return [text for _, text in self.app.messenger.sent]

    def test_fast_second_message_cancels_first_chat_reply(self):
        self.llm.gate_substr = "a long story"
        t1 = threading.Thread(
            target=self.app.handle_update,
            args=(self.update("tell me a long story", 11),),
            daemon=True)
        t1.start()
        self.assertTrue(self.llm.entered.wait(timeout=2), "first reply never reached the model")
        t2 = threading.Thread(
            target=self.app.handle_update,
            args=(self.update("what is 2+2", 12),),
            daemon=True)
        t2.start()
        # The second thread waits for the cancelled first job to leave the model.
        for _ in range(50):
            if any(job.cancel.is_set() for job in list(self.app._chat_jobs.values())):
                break
            time.sleep(0.02)
        self.llm.release.set()
        t1.join(timeout=3)
        t2.join(timeout=3)
        self.assertFalse(t1.is_alive())
        self.assertFalse(t2.is_alive())
        self.assertEqual(self.replies(), ["four"])
        self.assertNotIn("a long story", " ".join(self.replies()))
        self.assertNotIn((1, 12, "👀"), self.app.messenger.reactions)
        self.assertFalse(any(emoji == "👀" for _, _, emoji in self.app.messenger.reactions))
        # The latest message is the user turn; the first is only context.
        latest_calls = [c for c in self.llm.calls if "2+2" in c["text"]]
        self.assertTrue(latest_calls)
        self.assertEqual(latest_calls[-1]["text"], "what is 2+2")
        self.assertIn("tell me a long story", latest_calls[-1]["system"])
        hist = self.app.agent.history.get(1, [])
        self.assertFalse(any(m.get("content") == "tell me a long story" and m["role"] == "user"
                             for m in hist))
        self.assertTrue(any(m.get("content") == "what is 2+2" and m["role"] == "user" for m in hist))

    def test_coding_job_is_not_cancelled(self):
        self.llm.gate_tools = True
        t_code = threading.Thread(
            target=self.app.handle_update,
            args=(self.update("clone the repo and fix the tests", 21),),
            daemon=True)
        t_code.start()
        self.assertTrue(self.llm.entered.wait(timeout=2), "coding job never reached the model")
        # A plain chat message during the coding job should be answered without
        # cancelling the coding work.
        t_chat = threading.Thread(
            target=self.app.handle_update,
            args=(self.update("hi", 22),),
            daemon=True)
        t_chat.start()
        t_chat.join(timeout=3)
        self.assertFalse(t_chat.is_alive())
        self.assertIn("hey there", self.replies())
        self.assertTrue(self.app._protected)
        self.assertFalse(any(text == "hey there" and "clone" in text for text in self.replies()))
        # Coding job still running; no coding reply yet.
        self.assertFalse(any("clone the repo" in text or text.startswith("reply:")
                             for text in self.replies()))
        self.llm.release.set()
        t_code.join(timeout=3)
        self.assertFalse(t_code.is_alive())
        texts = self.replies()
        self.assertIn("hey there", texts)
        code_replies = [t for t in texts if "clone the repo" in t or t.startswith("reply:")]
        self.assertEqual(len(code_replies), 1)
        tool_calls = [c for c in self.llm.calls if c["tools"]]
        self.assertTrue(tool_calls)
        self.assertNotIn((1, 22, "👀"), self.app.messenger.reactions)

    def test_slash_command_still_works(self):
        self.app.handle_update(self.update("/status", 31))
        self.assertTrue(self.replies())
        self.assertIn("Running on a Sprite", self.replies()[-1])

    def test_second_code_request_gets_a_busy_reply(self):
        self.llm.gate_tools = True
        t_code = threading.Thread(
            target=self.app.handle_update,
            args=(self.update("clone the repo and fix the tests", 41),),
            daemon=True)
        t_code.start()
        self.assertTrue(self.llm.entered.wait(timeout=2), "coding job never reached the model")
        t2 = threading.Thread(
            target=self.app.handle_update,
            args=(self.update("fix the failing test in demo", 42),),
            daemon=True)
        t2.start()
        t2.join(timeout=2)
        self.assertFalse(t2.is_alive())
        self.assertTrue(any("still working on the last coding task" in t for t in self.replies()))
        self.assertTrue(self.app._protected)
        self.llm.release.set()
        t_code.join(timeout=3)
        self.assertFalse(t_code.is_alive())
        # The first job still finished and sent its own reply.
        self.assertTrue(any("clone the repo" in t or t.startswith("reply:") for t in self.replies()))

    def test_code_job_times_out_stops_typing_and_sends_an_error(self):
        class SlowLLM:
            def chat(self, messages, tools=None, max_tokens=None, model=None):
                time.sleep(0.3)
                return {"role": "assistant", "content": "should-not-send"}

        self.app.agent.llm = SlowLLM()
        self.app._llm = self.app.agent.llm
        self.app.code_timeout = 0.05
        typings_before = len(self.app.messenger.typings)
        t = threading.Thread(
            target=self.app.handle_update,
            args=(self.update("clone the repo and fix the tests", 51),),
            daemon=True)
        t.start()
        t.join(timeout=3)
        self.assertFalse(t.is_alive())
        self.assertTrue(any("took too long" in text for text in self.replies()))
        self.assertFalse(any(text == "should-not-send" for text in self.replies()))
        self.assertGreater(len(self.app.messenger.typings), typings_before)
        self.assertFalse(self.app._protected)
