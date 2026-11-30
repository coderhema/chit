"""Command menu, /diff, and Telegram setMyCommands."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import MagicMock

from chit.admin import main as admin_main
from chit.app import GUEST_HELP, OWNER_HELP, App
from chit.bot_menu import DEFAULT_COMMANDS, OWNER_COMMANDS, register_bot_menu
from chit.clients import Telegram
from chit.diffstore import DiffStore
from chit.limits import GuestLimits
from .helpers import FakeTransport
from .test_agent_app import make_app
from .test_miniapp import SAMPLE


class DiffStoreLatestTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.store = DiffStore(self.tmp / "diffs.json", ttl=60)

    def _put(self, chat_id, title, **kw):
        return self.store.put(chat_id=chat_id, proposal_id=title, repo="demo",
                              title=title, body="", stat="1 file", diff=SAMPLE, **kw)

    def test_returns_newest_unexpired_for_chat(self):
        self._put(1, "old")
        time.sleep(0.02)
        newer = self._put(1, "new")
        self._put(2, "other chat")
        rec = self.store.latest_for_chat(1)
        self.assertIsNotNone(rec)
        self.assertEqual(rec.id, newer.id)
        self.assertEqual(rec.title, "new")

    def test_ignores_expired_and_missing(self):
        self.assertIsNone(self.store.latest_for_chat(1))
        rec = self._put(1, "gone")
        data = json.loads((self.tmp / "diffs.json").read_text())
        data[rec.id]["expires"] = time.time() - 1
        (self.tmp / "diffs.json").write_text(json.dumps(data))
        self.assertIsNone(self.store.latest_for_chat(1))


class DiffCommandTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.app = make_app(self.tmp, PUBLIC_URL="https://chit.example",
                            TELEGRAM_BOT_TOKEN="test-bot-token-do-not-use",
                            OWNER_CHAT_ID="1", GUEST_MODE="on")

    def say(self, text, chat_id=1):
        self.app.handle_update({"update_id": chat_id * 1000 + len(self.app.messenger.sent) + 1,
                                "message": {"chat": {"id": chat_id}, "text": text}})
        return self.app.messenger.sent[-1][1] if self.app.messenger.sent else ""

    def test_help_lists_diff(self):
        self.assertIn("/diff", OWNER_HELP)
        self.assertIn("/diff", GUEST_HELP)
        text = self.say("/help", 1)
        self.assertIn("/diff", text)
        guest = self.say("/help", 7)
        self.assertIn("/diff", guest)

    def test_no_diff_is_friendly(self):
        text = self.say("/diff", 1)
        self.assertIn("don't have a saved diff", text)
        self.assertEqual(self.app.messenger.cards, [])

    def test_opens_latest_diff_web_app(self):
        rec = self.app.diffs.put(
            chat_id=1, proposal_id="p1", repo="demo", title="Fix subtract",
            body="use plus", stat="calc.py | 2 +-", diff=SAMPLE)
        older = self.app.diffs.put(
            chat_id=1, proposal_id="p0", repo="demo", title="Older",
            body="", stat="x", diff=SAMPLE)
        # force older created stamp
        data = json.loads((self.tmp / "data" / "diffs.json").read_text())
        data[older.id]["created"] = rec.created - 10
        (self.tmp / "data" / "diffs.json").write_text(json.dumps(data))
        self.say("/diff", 1)
        self.assertEqual(len(self.app.messenger.cards), 1)
        chat_id, text, buttons = self.app.messenger.cards[0]
        self.assertEqual(chat_id, 1)
        self.assertIn("Fix subtract", text)
        self.assertIn("demo", text)
        self.assertEqual(len(buttons), 1)
        self.assertEqual(buttons[0][0], "View changes")
        self.assertEqual(buttons[0][1], "web_app")
        url = buttons[0][2]
        self.assertIn(f"/app/diff?id={rec.id}", url)
        self.assertIn("&t=", url)
        self.assertIn("&v=", url)

    def test_other_chat_and_expired_are_hidden(self):
        rec = self.app.diffs.put(
            chat_id=1, proposal_id="p1", repo="demo", title="Owner fix",
            body="", stat="x", diff=SAMPLE)
        text = self.say("/diff", 7)
        self.assertIn("don't have a saved diff", text)
        data = json.loads((self.tmp / "data" / "diffs.json").read_text())
        data[rec.id]["expires"] = time.time() - 1
        (self.tmp / "data" / "diffs.json").write_text(json.dumps(data))
        self.app.messenger.sent.clear()
        text = self.say("/diff", 1)
        self.assertIn("don't have a saved diff", text)

    def test_guest_diff_does_not_consume_a_try(self):
        self.app.limits = GuestLimits(self.tmp / "data" / "guest_limits.json",
                                      chat_per_chat=1, chat_global=1)
        self.say("/diff", 7)
        self.assertIsNone(self.app.limits.deny_reason(7, "chat"))
        self.say("hello", 7)
        blocked = self.say("hello again", 7)
        self.assertIn("guest", blocked.lower())


class MenuRegistrationTest(unittest.TestCase):
    def test_default_commands_are_real_handlers(self):
        names = {c["command"] for c in DEFAULT_COMMANDS}
        self.assertEqual(names, {"help", "status", "repos", "diff", "remember",
                                 "recall", "reset"})
        owner = {c["command"] for c in OWNER_COMMANDS}
        self.assertEqual(owner, names | {"read", "model", "stickers"})
        for item in OWNER_COMMANDS:
            self.assertTrue(item["description"])
            self.assertLessEqual(len(item["description"]), 256)

    def test_register_bot_menu_sets_commands_and_button(self):
        messenger = MagicMock()
        register_bot_menu(messenger, owner_chat_id=42)
        self.assertEqual(messenger.set_my_commands.call_count, 2)
        messenger.set_my_commands.assert_any_call(DEFAULT_COMMANDS)
        messenger.set_my_commands.assert_any_call(
            OWNER_COMMANDS, scope={"type": "chat", "chat_id": 42})
        messenger.set_chat_menu_button.assert_called_once_with({"type": "commands"})

    def test_register_is_a_noop_on_console_messenger(self):
        app = make_app(Path(tempfile.mkdtemp()))
        # ConsoleMessenger has no set_my_commands; from_config must not raise.
        self.assertFalse(hasattr(app.messenger, "set_my_commands"))

    def test_telegram_client_posts_setMyCommands(self):
        fake = FakeTransport()
        tg = Telegram("https://api.telegram.org/botTEST", transport=fake)
        tg.set_my_commands(DEFAULT_COMMANDS)
        tg.set_chat_menu_button({"type": "commands"})
        methods = [url.rsplit("/", 1)[-1] for _, url, _, _ in fake.calls]
        self.assertEqual(methods, ["setMyCommands", "setChatMenuButton"])
        body = fake.calls[0][3]
        self.assertEqual(body["commands"], DEFAULT_COMMANDS)
        self.assertEqual(fake.calls[1][3]["menu_button"], {"type": "commands"})


class AdminCommandsTest(unittest.TestCase):
    def test_set_and_get_commands(self):
        fake = FakeTransport({
            ("POST", "setMyCommands"): {"ok": True},
            ("POST", "setChatMenuButton"): {"ok": True},
            ("POST", "getMyCommands"): DEFAULT_COMMANDS,
        })
        captured = []

        def factory(url):
            captured.append(url)
            return Telegram(url, transport=fake)

        import chit.admin as admin
        orig = admin.Telegram
        admin.Telegram = factory
        try:
            env = {"TELEGRAM_API_URL": "https://api.telegram.org/botTEST",
                   "OWNER_CHAT_ID": "42"}
            import os
            from unittest.mock import patch
            with patch.dict(os.environ, env, clear=False):
                import io
                from contextlib import redirect_stdout
                with redirect_stdout(io.StringIO()) as buf:
                    rc = admin_main(["set-commands"])
            self.assertEqual(rc, 0)
            self.assertIn("default", buf.getvalue())
        finally:
            admin.Telegram = orig
        methods = [url.rsplit("/", 1)[-1] for _, url, _, _ in fake.calls]
        self.assertIn("setMyCommands", methods)
        self.assertIn("setChatMenuButton", methods)
        self.assertIn("getMyCommands", methods)


if __name__ == "__main__":
    unittest.main()
