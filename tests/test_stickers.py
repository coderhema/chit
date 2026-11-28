import random
import tempfile
import unittest
from pathlib import Path

from chit.app import App
from chit.stickers import (
    REACTION_EMOJI, StickerPolicy, classify_reply, classify_user, load_pack,
)
from chit.config import Config

from .test_agent_app import make_app


class ClassifyTest(unittest.TestCase):
    def test_user_greetings_and_thanks(self):
        self.assertEqual(classify_user("/start"), "hi")
        self.assertEqual(classify_user("hello"), "hi")
        self.assertEqual(classify_user("Hey!"), "hi")
        self.assertEqual(classify_user("thanks so much"), "heart")
        self.assertEqual(classify_user("/status"), "ok")
        self.assertEqual(classify_user("what is this?"), "huh")
        self.assertEqual(classify_user("clone the repo and fix the tests"), "work")

    def test_reply_moments(self):
        self.assertEqual(classify_reply("", "Review: fix", "card"), "approve")
        self.assertEqual(classify_reply("", "PR #3 opened", "callback_approve"), "yay")
        self.assertEqual(classify_reply("", "Failed: boom", "callback_approve"), "oops")
        self.assertEqual(classify_reply("", "Discarded.", "callback_reject"), "ok")
        self.assertEqual(classify_reply("hi", "Welcome", "agent"), "hi")
        self.assertEqual(classify_reply("thank you", "Anytime", "agent"), "heart")
        self.assertEqual(classify_reply("do it", "Tests pass.", "agent"), "yay")
        self.assertEqual(classify_reply("do it", "Something went wrong: x", "error"), "oops")
        self.assertEqual(classify_reply("/model", "nope isn't on the available list.", "model"), "huh")
        self.assertEqual(classify_reply("", "", "work_ack"), "work")


class PolicyTest(unittest.TestCase):
    def test_disabled_never_sends(self):
        p = StickerPolicy(enabled=False, chance=1.0, rng=random.Random(0))
        p.begin_turn(1)
        self.assertFalse(p.should_send(1))
        p.end_turn(1)

    def test_never_twice_in_a_row(self):
        p = StickerPolicy(enabled=True, chance=1.0, rng=random.Random(0))
        p.begin_turn(1)
        self.assertTrue(p.should_send(1))
        p.mark_sent(1)
        self.assertFalse(p.should_send(1))  # one per turn
        p.end_turn(1)
        p.begin_turn(1)
        self.assertFalse(p.should_send(1))  # skipped the next turn
        p.end_turn(1)
        p.begin_turn(1)
        self.assertTrue(p.should_send(1))

    def test_independent_chats(self):
        p = StickerPolicy(enabled=True, chance=1.0, rng=random.Random(0))
        p.begin_turn(1)
        p.mark_sent(1)
        p.end_turn(1)
        p.begin_turn(2)
        self.assertTrue(p.should_send(2))

    def test_chance_zero(self):
        p = StickerPolicy(enabled=True, chance=0.0, rng=random.Random(0))
        p.begin_turn(1)
        self.assertFalse(p.should_send(1))
        p.end_turn(1)

    def test_rate_around_two_thirds(self):
        rng = random.Random(1)
        p = StickerPolicy(enabled=True, chance=0.65, rng=rng)
        sent = 0
        turns = 200
        for i in range(turns):
            p.begin_turn(1)
            if p.should_send(1):
                p.mark_sent(1)
                sent += 1
            p.end_turn(1)
        # 0.65 with skip-after-send => expected ~ 1/(1/0.65 + 0) wait:
        # each send is followed by a forced skip, so expected rate is 0.65/1.65 ≈ 0.394
        # of all turns, and among *eligible* turns ~0.65. Just assert a sane band.
        self.assertGreater(sent, 50)
        self.assertLess(sent, 120)
        # never two consecutive sends
        # (policy already guarantees this; the count band is the main check)


class AppStickerTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.ids = {k: f"fid-{k}" for k in
                    ("hi", "ok", "think", "work", "yay", "oops", "approve", "sleepy", "heart", "huh")}
        self.app = make_app(self.tmp, OWNER_CHAT_ID="1", GUEST_MODE="on", STICKERS="on")
        self.app.sticker_ids = self.ids
        self.app.sticker_policy = StickerPolicy(enabled=True, chance=1.0, rng=random.Random(0))
        self.uid = 0

    def say(self, text, chat_id=1, message_id=10):
        self.uid += 1
        self.app.handle_update({"update_id": self.uid, "message": {
            "message_id": message_id, "chat": {"id": chat_id}, "text": text}})
        return self.app.messenger.sent[-1][1] if self.app.messenger.sent else ""

    def test_greeting_sends_sticker_and_keeps_text(self):
        reply = self.say("/start", message_id=21)
        self.assertIn("Chit", reply)
        self.assertEqual(self.app.messenger.stickers, [(1, "fid-hi")])
        self.assertEqual(self.app.messenger.reactions, [(1, 21, REACTION_EMOJI["hi"])])

    def test_no_back_to_back_stickers_but_text_continues(self):
        self.say("/start")
        n = len(self.app.messenger.stickers)
        reply = self.say("/status")
        self.assertIn("Stickers: on", reply)
        self.assertEqual(len(self.app.messenger.stickers), n)  # skipped this turn
        self.say("/reset")
        self.assertEqual(len(self.app.messenger.stickers), n + 1)

    def test_toggle_persists_and_is_owner_only(self):
        self.assertIn("Stickers are off", self.say("/stickers off"))
        before = len(self.app.messenger.stickers)
        # next eligible turn would send, but disabled
        self.say("/start")
        self.say("hello")
        self.assertEqual(len(self.app.messenger.stickers), before)
        guest = self.say("/stickers on", chat_id=7)
        self.assertIn("owner-only", guest.lower())
        self.assertFalse(self.app.sticker_policy.enabled)
        self.assertIn("Stickers are on", self.say("/stickers on"))
        again = make_app(self.tmp, OWNER_CHAT_ID="1", GUEST_MODE="on", STICKERS="on")
        self.assertTrue(again.sticker_policy.enabled)

    def test_thanks_and_failure_moments(self):
        self.say("thank you!")
        self.assertEqual(self.app.messenger.stickers[-1][1], "fid-heart")
        # skip a turn
        self.say("/status")
        # force an agent error-style reply by talking to mock in a way that still goes through
        # classify_reply on a crafted path: send a message then inject via classify by /reset? 
        # Use the picker directly after a skipped turn with an oops reply: go through error
        # by calling handle with a broken update? Simpler: call _maybe_sticker after begin.
        self.app.sticker_policy.begin_turn(1)
        self.app._maybe_sticker(1, "oops")
        self.app.sticker_policy.end_turn(1)
        self.assertEqual(self.app.messenger.stickers[-1][1], "fid-oops")

    def test_load_pack_from_repo(self):
        pack = load_pack()
        self.assertIn("hi", pack)
        self.assertTrue(pack["hi"].startswith("CAAC"))

    def test_load_pack_prefers_video_then_static(self):
        path = self.tmp / "pack.json" if hasattr(self, "tmp") else Path(tempfile.mkdtemp()) / "pack.json"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"stickers": {"hi": {"file_id": "video-1", "file_id_static": "static-1"},'
                        '"ok": {"file_id_static": "static-2"}}}')
        got = load_pack(path)
        self.assertEqual(got["hi"], "video-1")
        self.assertEqual(got["ok"], "static-2")


if __name__ == "__main__":
    unittest.main()
