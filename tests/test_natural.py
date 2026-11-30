"""Natural-language use: intent routing, auto-memory, memory-aware replies, links, voice."""

from __future__ import annotations

import tempfile
import time
import unittest
from datetime import datetime
from pathlib import Path

from chit.agent import SYSTEM_PROMPT, needs_memory
from chit.automem import AutoMemory, calendar_hint, now_line, worth_checking
from chit.intent import (CHAT, CODE, DIFF, READ_URL, RECALL, REMEMBER, REPOS,
                         SEARCH_WEB, STATUS, route)
from chit.memory import LocalMemory, personal_project
from .test_agent_app import make_app

try:
    from zoneinfo import ZoneInfo
    LAGOS = ZoneInfo("Africa/Lagos")
except Exception:  # pragma: no cover
    from datetime import timedelta, timezone
    LAGOS = timezone(timedelta(hours=1))


class RouteTest(unittest.TestCase):
    CASES = [
        ("hi", CHAT),
        ("how are you?", CHAT),
        ("when is my exam?", CHAT),  # answered by chat with notes in context
        ("remember that my exam is Friday at 9", REMEMBER),
        ("don't forget I prefer tea", REMEMBER),
        ("what do you remember about me?", RECALL),
        ("what have I told you", RECALL),
        ("https://example.com", READ_URL),
        ("can you sum up this page https://fly.io/hacksgiving", READ_URL),
        ("search the web for Fly.io Hacksgiving", SEARCH_WEB),
        ("look up Fly.io Sprites", SEARCH_WEB),
        ("look up the demo folder", CODE),
        ("clone https://github.com/coderhema/chit and run the demo tests", CODE),
        ("fix the failing test in demo", CODE),
        ("are you online?", STATUS),
        ("what model are you on", STATUS),
        ("which repos do you have?", REPOS),
        ("show me the diff", DIFF),
        ("what changes did you make", DIFF),
        ("explain how to undo my last git commit", CHAT),
        ("what is a merge conflict?", CHAT),
        ("how do I fix the failing unittest in calc.py?", CODE),
        ("is there a demo folder?", CODE),
        ("check the demo folder", CODE),
    ]

    def test_cases(self):
        for text, want in self.CASES:
            self.assertEqual(route(text).action, want, text)

    def test_remember_strips_the_verb(self):
        self.assertEqual(route("Remember that my exam is Friday at 9").arg, "my exam is Friday at 9")

    def test_jev_breaks_ties_only_with_confidence(self):
        class Jev:
            def __init__(self, choice, conf):
                self.out = {"action": {"choice": choice, "confidence": conf}}
                self.calls = 0

            def ask(self, state, questions):
                self.calls += 1
                self.assertion = questions["action"]["type"]
                return self.out
        sure = Jev(RECALL, 0.9)
        self.assertEqual(route("anything saved from before?", sure).action, RECALL)
        self.assertEqual(route("anything saved from before?", sure).source, "jev")
        self.assertEqual(route("anything saved from before?", Jev(RECALL, 0.3)).action, CHAT)
        quiet = Jev(RECALL, 0.9)
        route("hi there", quiet)
        self.assertEqual(quiet.calls, 0)  # no cue words: Jev isn't asked


class AutoMemoryTest(unittest.TestCase):
    NOW = datetime(2026, 11, 29, 21, 0, tzinfo=LAGOS)

    def test_gate(self):
        for t in ("my exam is Friday at 9", "I prefer tea over coffee",
                  "we have a demo on Monday morning"):
            self.assertTrue(worth_checking(t), t)
        for t in ("hi", "lol that is funny", "when is my exam?", "/status"):
            self.assertFalse(worth_checking(t), t)

    def test_time_context(self):
        self.assertIn("Sunday 29 November 2026", now_line(now=self.NOW))
        self.assertIn("Fri 04 Dec 2026", calendar_hint(now=self.NOW))

    def _auto(self, reply, jev=None):
        class LLM:
            def __init__(self):
                self.seen = []

            def chat(self, messages, tools=None, max_tokens=None, model=None):
                self.seen.append(messages)
                return {"content": reply}
        return AutoMemory(LLM(), jev)

    def test_saves_clean_note_once(self):
        mem = LocalMemory(Path(tempfile.mkdtemp()) / "m.json")
        auto = self._auto('{"save": true, "note": "Their exam is on Friday 4 December 2026 at 09:00 WAT."}')
        note = auto.process(mem, "chat-1", "my exam is Friday at 9", now=self.NOW)
        self.assertIn("4 December 2026", note)
        self.assertIn("Fri 04 Dec 2026", auto.llm.seen[0][0]["content"])
        self.assertEqual(auto.process(mem, "chat-1", "my exam is Friday at 9", now=self.NOW), "")
        self.assertEqual(len(mem.recall("chat-1", "exam")), 1)

    def test_jev_no_skips_llm(self):
        class Jev:
            def ask(self, state, q):
                return {"durable_fact": {"noul": 0.1}}
        mem = LocalMemory(Path(tempfile.mkdtemp()) / "m.json")
        auto = self._auto('{"save": true, "note": "x"}', Jev())
        self.assertEqual(auto.process(mem, "chat-1", "my cat is funny lol", now=self.NOW), "")
        self.assertEqual(auto.llm.seen, [])

    def test_save_false(self):
        mem = LocalMemory(Path(tempfile.mkdtemp()) / "m.json")
        auto = self._auto('{"save": false}')
        self.assertEqual(auto.process(mem, "chat-1", "my day was ok", now=self.NOW), "")


class NaturalAppTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.app = make_app(self.tmp, ALLOWED_CHAT_IDS="1", GUEST_MODE="on")
        self.uid = 0

    def say(self, text, chat_id=1):
        self.uid += 1
        self.app.handle_update({"update_id": self.uid, "message": {
            "message_id": self.uid, "chat": {"id": chat_id}, "text": text}})
        return self.app.messenger.sent[-1][1]

    def test_remember_and_recall_without_slash(self):
        self.assertIn("I'll remember", self.say("remember that I deploy on Fridays"))
        self.assertIn("I deploy on Fridays", self.say("what do you remember about me?"))

    def test_status_without_slash(self):
        self.assertIn("Running on a Sprite", self.say("are you online?"))

    def test_link_for_guest_uses_the_page_reader(self):
        # Guests may read links; without Apify they get the same setup message as the owner.
        self.assertIn("page reader is off", self.say("https://example.com", chat_id=7).lower())

    def test_link_for_owner_without_apify(self):
        self.assertIn("page reader is off", self.say("look at https://example.com"))

    def test_background_automem_saves_and_reacts(self):
        class LLM:
            def chat(self, messages, tools=None, max_tokens=None, model=None):
                if "keep a short memory" in messages[0]["content"]:
                    return {"content": '{"save": true, "note": "Their exam is on Friday."}'}
                return {"content": "Good luck!"}
        from chit.automem import AutoMemory
        self.app._automem_obj = AutoMemory(LLM())
        self.app._llm = LLM()  # any LLM instance unlocks automem in tests
        import chit.app as appmod
        orig = appmod.LLM
        appmod.LLM = LLM
        try:
            self.say("my exam is Friday at 9")
            for t in self.app._bg:
                t.join(5)
        finally:
            appmod.LLM = orig
        mem = self.app.agent.toolbox.memory
        self.assertIn("Their exam is on Friday.", mem.recall(personal_project(1), "exam"))
        self.assertIn((1, self.uid, "✍"), self.app.messenger.reactions)

    def test_personal_notes_reach_the_prompt(self):
        self.app.agent.toolbox.memory.remember(personal_project(1), "Their exam is on Friday 4 December 2026 at 09:00 WAT.")
        seen = []
        llm = self.app.agent.llm
        orig = llm.chat

        def spy(messages, tools=None, max_tokens=None, model=None):
            seen.append(messages[0]["content"])
            return orig(messages, tools, max_tokens=max_tokens, model=model)
        llm.chat = spy
        self.say("when is my exam?")
        self.assertIn("4 December 2026", seen[-1])
        self.say("hi")
        self.assertNotIn("4 December 2026", seen[-1])  # greetings skip the lookup

    def test_slash_commands_still_work(self):
        self.assertIn("Saved", self.say("/remember tea"))


class VoiceTest(unittest.TestCase):
    def test_prompt_rules(self):
        for phrase in ("ASD-STE100", "one instruction per sentence", "20 words", "25 words",
                       "active voice", "imperative", "-ing", "Short, plain sentences"):
            self.assertIn(phrase.lower(), SYSTEM_PROMPT.lower(), phrase)

    def test_needs_memory(self):
        self.assertFalse(needs_memory("hi"))
        self.assertFalse(needs_memory("thanks chit!"))
        self.assertTrue(needs_memory("when is my exam?"))
        self.assertTrue(needs_memory("did I say anything about Friday"))


if __name__ == "__main__":
    unittest.main()
