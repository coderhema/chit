import random
import tempfile
import unittest
from pathlib import Path

from chit.app import App
from chit.stickers import (
    REACTION_EMOJI, StickerPolicy, classify_reaction, classify_reply, classify_user,
    load_pack,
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
        self.assertIsNone(classify_reply("", "Review: fix", "card"))
        self.assertEqual(classify_reply("", "PR #3 opened", "callback_approve"), "yay")
        self.assertIsNone(classify_reply("", "Failed: boom", "callback_approve"))
        self.assertIsNone(classify_reply("", "Discarded.", "callback_reject"))
        self.assertEqual(classify_reply("hi", "Welcome", "agent"), "hi")
        self.assertEqual(classify_reply("thank you", "Anytime", "agent"), "heart")
        self.assertEqual(classify_reply("do it", "Tests pass.", "agent"), "yay")
        self.assertEqual(classify_reply("do it", "Opened a PR", "agent"), "yay")
        self.assertIsNone(classify_reply("do it", "Something went wrong: x", "error"))
        self.assertIsNone(classify_reply("/model", "nope isn't on the available list.", "model"))
        self.assertIsNone(classify_reply("", "", "work_ack"))
        self.assertIsNone(classify_reply("how does git rebase work?", "A rebase moves commits.", "agent"))
        self.assertIsNone(classify_reply("remember that", "Got it. I'll remember: x", "memory"))
        self.assertIsNone(classify_reply("/help", "help text", "help"))

    def test_reactions_only_for_greetings_and_thanks(self):
        self.assertEqual(classify_reaction("/start"), "hi")
        self.assertEqual(classify_reaction("hello"), "hi")
        self.assertEqual(classify_reaction("thanks so much"), "heart")
        self.assertIsNone(classify_reaction("/status"))
        self.assertIsNone(classify_reaction("what is this?"))
        self.assertIsNone(classify_reaction("clone the repo and fix the tests"))
        self.assertIsNone(classify_reaction("/help"))


class PolicyTest(unittest.TestCase):
    def test_disabled_never_sends(self):
        p = StickerPolicy(enabled=False, chance=1.0, rng=random.Random(0))
        p.begin_turn(1)
        self.assertFalse(p.should_send(1))
        p.end_turn(1)

    def test_one_per_turn_and_cooldown_skips_the_next(self):
        p = StickerPolicy(enabled=True, chance=1.0, rng=random.Random(0))
        p.begin_turn(1)
        self.assertTrue(p.should_send(1))
        p.mark_sent(1)
        self.assertFalse(p.should_send(1))  # one per turn
        p.end_turn(1)
        p.begin_turn(1)
        self.assertFalse(p.should_send(1))  # still in the cooldown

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

    def test_cooldown_of_ten_messages_or_fifteen_minutes(self):
        clock = [0.0]
        p = StickerPolicy(enabled=True, chance=1.0, rng=random.Random(0),
                          clock=lambda: clock[0])
        p.begin_turn(1)
        self.assertTrue(p.should_send(1))
        p.mark_sent(1)
        p.end_turn(1)
        for i in range(9):
            p.begin_turn(1)
            self.assertFalse(p.should_send(1), f"blocked at message {i + 1} after a send")
            p.end_turn(1)
        p.begin_turn(1)
        self.assertTrue(p.should_send(1))  # 10th message since the send
        p.mark_sent(1)
        p.end_turn(1)

        # Time can also lift the cooldown, even after only one more message.
        p.begin_turn(1)
        self.assertFalse(p.should_send(1))
        clock[0] += 15 * 60
        self.assertTrue(p.should_send(1))
        p.mark_sent(1)
        p.end_turn(1)
        # A different chat is not affected by that cooldown.
        p.begin_turn(2)
        self.assertTrue(p.should_send(2))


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

    def test_ordinary_commands_do_not_get_stickers(self):
        self.say("/start")
        n = len(self.app.messenger.stickers)
        self.assertGreaterEqual(n, 1)
        reply = self.say("/status")
        self.assertIn("Stickers: on", reply)
        self.say("/reset")
        self.say("what is a merge conflict?")
        self.assertEqual(len(self.app.messenger.stickers), n)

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

    def test_thanks_sends_heart_and_errors_do_not(self):
        self.say("thank you!")
        self.assertEqual(self.app.messenger.stickers[-1][1], "fid-heart")
        # Fresh policy so the cooldown is not what blocks the error sticker.
        self.app.sticker_policy = StickerPolicy(enabled=True, chance=1.0, rng=random.Random(0))
        before = len(self.app.messenger.stickers)
        self.app.sticker_policy.begin_turn(1)
        self.app._maybe_sticker(1, classify_reply("do it", "Something went wrong: x", "error"))
        self.app._maybe_sticker(1, classify_reply("", "Review: fix typo", "card"))
        self.app._maybe_sticker(1, classify_reply("when is my exam?", "Friday at 9.", "agent"))
        self.app.sticker_policy.end_turn(1)
        self.assertEqual(len(self.app.messenger.stickers), before)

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
