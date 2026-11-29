"""Reply-path latency behaviour: typing first, stickers after text, plain chat skips tools."""
import random
import tempfile
import unittest
from pathlib import Path

from chit.agent import MockLLM
from chit.stickers import StickerPolicy, is_plain_chat
from tests.test_agent_app import make_app


class PlainChatTest(unittest.TestCase):
    def test_greetings_and_thanks_are_plain(self):
        for text in ("hi", "Hello!", "hey", "good morning", "thanks", "thank you!",
                     "Hey, just saying hi."):
            self.assertTrue(is_plain_chat(text), text)

    def test_commands_and_coding_are_not_plain(self):
        for text in ("/status", "/start", "clone the repo and fix the tests",
                     "open a PR for the typo", "run the demo tests"):
            self.assertFalse(is_plain_chat(text), text)

    def test_short_small_talk_is_plain(self):
        self.assertTrue(is_plain_chat("how are you?"))
        self.assertFalse(is_plain_chat("how do I fix the failing unittest in calc.py?"))


class ProbeLLM(MockLLM):
    def __init__(self):
        self.calls = []

    def chat(self, messages, tools=None, max_tokens=None, model=None):
        self.calls.append({"tools": tools, "max_tokens": max_tokens, "model": model})
        return super().chat(messages, tools, max_tokens=max_tokens, model=model)


class ReplyOrderTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.app = make_app(self.tmp, OWNER_CHAT_ID="1", GUEST_MODE="on", STICKERS="on")
        ids = {k: f"fid-{k}" for k in
               ("hi", "ok", "think", "work", "yay", "oops", "approve", "sleepy", "heart", "huh")}
        self.app.sticker_ids = ids
        self.app.sticker_policy = StickerPolicy(enabled=True, chance=1.0, rng=random.Random(0))
        self.uid = 0

    def say(self, text, chat_id=1, message_id=10):
        self.uid += 1
        self.app.handle_update({"update_id": self.uid, "message": {
            "message_id": message_id, "chat": {"id": chat_id}, "text": text}})
        return self.app.messenger.sent[-1][1] if self.app.messenger.sent else ""

    def test_typing_then_text_then_sticker(self):
        self.say("hello")
        events = self.app.messenger.events
        self.assertIn("typing", events)
        self.assertIn("message", events)
        self.assertLess(events.index("typing"), events.index("message"))
        if "sticker" in events:
            self.assertLess(events.index("message"), events.index("sticker"))
        self.assertEqual(self.app.messenger.typings[0], 1)

    def test_commands_also_get_a_typing_indicator(self):
        self.say("/status")
        self.assertTrue(self.app.messenger.typings)
        self.assertEqual(self.app.messenger.events[0], "typing")

    def test_plain_chat_skips_tools_and_caps_tokens(self):
        probe = ProbeLLM()
        self.app.agent.llm = probe
        self.app._llm = probe
        self.say("hi")
        self.assertTrue(probe.calls)
        last = probe.calls[-1]
        self.assertFalse(last["tools"])
        self.assertEqual(last["max_tokens"], 256)
        self.assertIsNone(last["model"])  # mock_llm: don't swap to Laguna

    def test_coding_request_still_gets_tools(self):
        probe = ProbeLLM()
        self.app.agent.llm = probe
        self.app._llm = probe
        # MockLLM won't actually call tools unless the text is a known verb, but
        # the agent still *offers* tools for a coding request.
        self.say("clone the repo and fix the tests")
        self.assertTrue(probe.calls)
        self.assertTrue(probe.calls[-1]["tools"])
        self.assertIsNone(probe.calls[-1]["max_tokens"])
