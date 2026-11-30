"""Telegram Mini App diff viewer: initData HMAC, access control, rendering."""

from __future__ import annotations

import json
import tempfile
import threading
import time
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from chit.app import App
from chit.config import Config
from chit.diffstore import DiffStore, parse_unified_diff
from chit.initdata import InitDataError, sign_init_data, validate_init_data, webapp_secret_from_token
from chit.server import make_handler

from .helpers import FakeTransport, make_origin_repo
from .test_agent_app import make_app

TOKEN = "test-bot-token-do-not-use"
SAMPLE = """diff --git a/demo/calc.py b/demo/calc.py
--- a/demo/calc.py
+++ b/demo/calc.py
@@ -1,3 +1,3 @@
 def add(a, b):
-    return a - b
+    return a + b
"""


class InitDataTest(unittest.TestCase):
    def test_round_trip_with_token(self):
        raw = sign_init_data(42, bot_token=TOKEN)
        parsed = validate_init_data(raw, bot_token=TOKEN)
        self.assertEqual(parsed["user_id"], 42)

    def test_round_trip_with_derived_secret(self):
        secret = webapp_secret_from_token(TOKEN)
        raw = sign_init_data(7, secret=secret)
        parsed = validate_init_data(raw, secret=secret.hex())
        self.assertEqual(parsed["user_id"], 7)

    def test_rejects_bad_hash_and_missing(self):
        raw = sign_init_data(1, bot_token=TOKEN)
        with self.assertRaises(InitDataError):
            validate_init_data(raw + "x", bot_token=TOKEN)
        with self.assertRaises(InitDataError):
            validate_init_data("", bot_token=TOKEN)
        with self.assertRaises(InitDataError):
            validate_init_data("auth_date=1&user=%7B%7D", bot_token=TOKEN)

    def test_rejects_expired(self):
        raw = sign_init_data(1, bot_token=TOKEN, auth_date=int(time.time()) - 90_000)
        with self.assertRaises(InitDataError):
            validate_init_data(raw, bot_token=TOKEN, max_age=86_400)

    def test_forged_user_fails(self):
        raw = sign_init_data(1, bot_token=TOKEN)
        # flip the user id in the query without updating the hash
        tampered = raw.replace("%22id%22%3A1", "%22id%22%3A99")
        if tampered == raw:
            tampered = raw.replace("1", "99", 1)
        with self.assertRaises(InitDataError):
            validate_init_data(tampered, bot_token=TOKEN)

    def test_real_format_init_data_includes_signature(self):
        """Current Android / Samsung clients send signature next to hash.

        Telegram computes hash over the other fields, then appends an Ed25519
        signature. A validator that folds signature into the HMAC rejects them.
        """
        import hashlib
        import hmac as hmac_mod
        from urllib.parse import quote
        from chit.initdata import webapp_secret_from_token

        auth_date = str(int(time.time()))
        user = json.dumps({
            "id": 42, "first_name": "Ada", "last_name": "Lovelace",
            "username": "ada", "language_code": "en", "is_premium": True,
            "allows_write_to_pm": True,
        }, separators=(",", ":"))
        fields = {
            "auth_date": auth_date,
            "chat_instance": "1234567890123456789",
            "chat_type": "sender",
            "query_id": "AAHdF6IQAAAAAN0XohDhrOrc",
            "user": user,
        }
        # Dummy Ed25519 signature in the base64url form Telegram sends.
        signature = "v1-n0tARealSig_butLooksLikeTelegramEd25519-Signature~ok"
        check = "\n".join(f"{k}={v}" for k, v in sorted(fields.items()))
        digest = hmac_mod.new(webapp_secret_from_token(TOKEN),
                              check.encode(), hashlib.sha256).hexdigest()
        raw = "&".join([
            f"{k}={quote(v, safe='')}" for k, v in fields.items()
        ] + [f"signature={quote(signature, safe='')}", f"hash={digest}"])
        self.assertIn("signature=", raw)
        parsed = validate_init_data(raw, bot_token=TOKEN)
        self.assertEqual(parsed["user_id"], 42)
        self.assertEqual(parsed["fields"]["signature"], signature)
        # The helper should produce the same shape and also validate.
        helper = sign_init_data(42, bot_token=TOKEN, first_name="Ada",
                                signature=signature, chat_type="sender")
        self.assertIn("signature=", helper)
        self.assertEqual(validate_init_data(helper, bot_token=TOKEN)["user_id"], 42)

    def test_hash_computed_with_signature_still_validates(self):
        """If a payload was signed the official 'exclude only hash' way, accept it."""
        import hashlib
        import hmac as hmac_mod
        from urllib.parse import quote
        from chit.initdata import webapp_secret_from_token

        fields = {
            "auth_date": str(int(time.time())),
            "signature": "official-style-signature",
            "user": json.dumps({"id": 7, "first_name": "Test"}, separators=(",", ":")),
        }
        check = "\n".join(f"{k}={v}" for k, v in sorted(fields.items()))
        digest = hmac_mod.new(webapp_secret_from_token(TOKEN),
                              check.encode(), hashlib.sha256).hexdigest()
        raw = "&".join([f"{k}={quote(v, safe='')}" for k, v in fields.items()]
                       + [f"hash={digest}"])
        self.assertEqual(validate_init_data(raw, bot_token=TOKEN)["user_id"], 7)


class ParseDiffTest(unittest.TestCase):
    def test_line_numbers_and_kinds(self):
        files = parse_unified_diff(SAMPLE)
        self.assertEqual(len(files), 1)
        self.assertEqual(files[0]["path"], "demo/calc.py")
        lines = files[0]["hunks"][0]["lines"]
        kinds = [ln["kind"] for ln in lines]
        self.assertEqual(kinds, ["ctx", "del", "add"])
        self.assertEqual(lines[1]["old"], 2)
        self.assertIsNone(lines[1]["new"])
        self.assertEqual(lines[2]["new"], 2)
        self.assertEqual(lines[2]["text"], "    return a + b")

    def test_empty(self):
        self.assertEqual(parse_unified_diff(""), [])
        self.assertEqual(parse_unified_diff("No changes."), [])


class StoreTest(unittest.TestCase):
    def test_expired_records_are_gone(self):
        path = Path(tempfile.mkdtemp()) / "d.json"
        store = DiffStore(path, ttl=60)
        rec = store.put(chat_id=1, proposal_id="ab", repo="demo", title="t",
                        body="", stat="1 file", diff=SAMPLE, simulate=False)
        data = json.loads(path.read_text())
        data[rec.id]["expires"] = 1
        path.write_text(json.dumps(data))
        self.assertIsNone(store.get(rec.id))


def _app_with_public(tmp: Path, **overrides) -> App:
    return make_app(tmp, PUBLIC_URL="https://chit.example", TELEGRAM_BOT_TOKEN=TOKEN,
                    OWNER_CHAT_ID="1", GUEST_MODE="on", **overrides)


class MiniAppHttpTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.app = _app_with_public(self.tmp)
        rec = self.app.diffs.put(
            chat_id=1, proposal_id="p1", repo="demo", title="Fix subtract",
            body="use plus", stat=" calc.py | 2 +-", diff=SAMPLE, simulate=False)
        self.rec_id = rec.id
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(self.app))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _open(self, path, init=None, data=None, method=None):
        headers = {}
        if init is not None:
            headers["X-Telegram-Init-Data"] = init
        if data is not None:
            headers["Content-Type"] = "application/json"
            req = urllib.request.Request(self.base + path, data=data, headers=headers, method=method or "POST")
        else:
            req = urllib.request.Request(self.base + path, headers=headers, method=method or "GET")
        return urllib.request.urlopen(req)

    def test_page_and_chick_and_api_render(self):
        with urllib.request.urlopen(self.base + f"/app/diff?id={self.rec_id}&theme=dark") as resp:
            html = resp.read().decode()
            self.assertEqual(resp.status, 200)
            self.assertIn("text/html", resp.headers.get("Content-Type", ""))
        self.assertIn("telegram-web-app.js", html)
        self.assertIn("Chit the Chick", html)
        with urllib.request.urlopen(self.base + "/app/chick.png") as resp:
            self.assertEqual(resp.status, 200)
            self.assertGreater(len(resp.read()), 1000)
        init = sign_init_data(1, bot_token=TOKEN)
        with self._open(f"/api/diff?id={self.rec_id}", init=init) as resp:
            payload = json.loads(resp.read())
        self.assertEqual(payload["title"], "Fix subtract")
        self.assertEqual(payload["files"][0]["path"], "demo/calc.py")
        kinds = [ln["kind"] for ln in payload["files"][0]["hunks"][0]["lines"]]
        self.assertIn("add", kinds)
        self.assertIn("del", kinds)
        # SSR boot when initData is on the page request
        with self._open(f"/app/diff?id={self.rec_id}&theme=light", init=init) as resp:
            page = resp.read().decode()
        self.assertIn("demo/calc.py", page)
        self.assertIn("id=\"boot\"", page)
        self.assertNotIn(TOKEN, page)

    def test_signed_token_opens_diff_without_init_data(self):
        from chit.initdata import make_diff_token
        rec = self.app.diffs.get(self.rec_id)
        token = make_diff_token(rec.id, rec.chat_id, rec.expires, bot_token=TOKEN)
        with self._open(f"/api/diff?id={self.rec_id}&t={token}") as resp:
            payload = json.loads(resp.read())
        self.assertEqual(payload["title"], "Fix subtract")
        # wrong token is rejected
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._open(f"/api/diff?id={self.rec_id}&t=deadbeef")
        self.assertEqual(ctx.exception.code, 403)
        ctx.exception.close()
        # page SSR-boots from the token so Telegram webview cache cannot block it
        with self._open(f"/app/diff?id={self.rec_id}&t={token}&v=3") as resp:
            page = resp.read().decode()
        self.assertIn("id=\"boot\"", page)
        self.assertIn("demo/calc.py", page)

    def test_access_control(self):
        owner = sign_init_data(1, bot_token=TOKEN)
        other = sign_init_data(99, bot_token=TOKEN)
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._open(f"/api/diff?id={self.rec_id}", init=other)
        self.assertEqual(ctx.exception.code, 403)
        ctx.exception.close()
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._open(f"/api/diff?id={self.rec_id}")
        self.assertEqual(ctx.exception.code, 403)
        ctx.exception.close()
        with self.assertRaises(urllib.error.HTTPError) as ctx:
            self._open("/api/diff?id=does-not-exist", init=owner)
        self.assertEqual(ctx.exception.code, 403)
        ctx.exception.close()


class MiniAppActionTest(unittest.TestCase):
    def test_open_diff_button_and_existing_buttons(self):
        tmp = Path(tempfile.mkdtemp())
        app = _app_with_public(tmp, ALLOW_FILE_URLS="1", MOCK_LLM="1")
        origin = make_origin_repo(tmp)
        uid = 0

        def say(text, chat_id=1):
            nonlocal uid
            uid += 1
            app.handle_update({"update_id": uid, "message": {"chat": {"id": chat_id}, "text": text}})

        say(f"clone file://{origin}")
        say("write demo NOTES.md hello from chit")
        say("propose demo Add notes")
        self.assertTrue(app.messenger.cards)
        _, text, buttons = app.messenger.cards[-1]
        labels = [b[0] for b in buttons]
        self.assertEqual(labels[:3], ["Approve", "Reject", "Full diff"])
        self.assertEqual(labels[3], "View changes")
        self.assertEqual(buttons[3][1], "web_app")
        self.assertIn("/app/diff?id=", buttons[3][2])
        self.assertIn("NOTES.md", text)

    def test_guest_approve_from_miniapp_is_simulated(self):
        tmp = Path(tempfile.mkdtemp())
        app = _app_with_public(tmp, ALLOW_FILE_URLS="1")
        # reuse guest origin helper
        from .test_guest import make_chit_origin
        origin = make_chit_origin(tmp)
        # point guest repo at the file origin
        app.cfg = Config.from_env({
            "MOCK_LLM": "1", "PUBLIC_URL": "https://chit.example", "TELEGRAM_BOT_TOKEN": TOKEN,
            "OWNER_CHAT_ID": "1", "GUEST_MODE": "on", "ALLOW_FILE_URLS": "1",
            "WORKSPACE_DIR": str(tmp / "ws"), "DATA_DIR": str(tmp / "data"),
            "GUEST_REPO_URL": f"file://{origin}", "STICKERS": "off",
            "TELEGRAM_WEBHOOK_SECRET": "s3cret",
        })
        # rebuild would be heavy; put a simulated record and a matching proposal
        from chit.tools import Proposal
        guest_app_box = app._agent_for(7).toolbox
        rec = app.diffs.put(chat_id=7, proposal_id="g1", repo="chit", title="Fix",
                            body="", stat="ok", diff=SAMPLE, simulate=True)
        guest_app_box.proposals["g1"] = Proposal("g1", "chit", "Fix", "", "ok", chat_id=7, simulate=True)
        # workspace may not have a repo; approve simulate still calls workspace.diff
        # so just assert handle_miniapp_action routes to simulate text when we stub
        guest_app_box.workspace.diff = lambda repo: SAMPLE  # type: ignore
        init = sign_init_data(7, bot_token=TOKEN)
        result = app.handle_miniapp_action(rec.id, "approve", init)
        self.assertIn("Simulated PR", result)
        self.assertEqual(app.diffs.get(rec.id).status, "approved")
        self.assertIn("Simulated PR", app.messenger.sent[-1][1])


class ViewChangesButtonTest(unittest.TestCase):
    def test_plain_chat_does_not_get_view_changes(self):
        tmp = Path(tempfile.mkdtemp())
        app = _app_with_public(tmp)
        app.diffs.put(chat_id=1, proposal_id="p1", repo="demo", title="Fix subtract",
                      body="", stat="ok", diff=SAMPLE, simulate=False)
        app.handle_update({"update_id": 1, "message": {"chat": {"id": 1}, "text": "how are you?"}})
        labels = [b[0] for _, _, buttons in app.messenger.cards for b in buttons]
        self.assertNotIn("View changes", labels)

    def test_what_changes_shows_button_only_when_a_diff_exists(self):
        tmp = Path(tempfile.mkdtemp())
        app = _app_with_public(tmp)
        app.handle_update({"update_id": 1, "message": {"chat": {"id": 1},
                                                      "text": "what changes did you make"}})
        self.assertFalse(app.messenger.cards)
        rec = app.diffs.put(chat_id=1, proposal_id="p1", repo="demo", title="Fix subtract",
                            body="", stat="ok", diff=SAMPLE, simulate=False)
        app.handle_update({"update_id": 2, "message": {"chat": {"id": 1},
                                                      "text": "what changes did you make"}})
        self.assertTrue(app.messenger.cards)
        _, _, buttons = app.messenger.cards[-1]
        self.assertEqual(buttons[0][0], "View changes")
        self.assertEqual(buttons[0][1], "web_app")
        self.assertIn(rec.id, buttons[0][2])
        self.assertIn("&t=", buttons[0][2])
