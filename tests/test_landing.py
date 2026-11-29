"""The public landing page is served at GET /; /health, /telegram and /app/diff are unchanged."""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

from chit.app import App, ConsoleMessenger
from chit.config import Config
from chit.server import SITE_DIR, make_handler, site_file


def make_app(tmp: Path) -> App:
    env = {
        "MOCK_LLM": "1",
        "WORKSPACE_DIR": str(tmp / "ws"),
        "DATA_DIR": str(tmp / "data"),
        "TELEGRAM_WEBHOOK_SECRET": "s3cret",
        "STICKERS": "off",
    }
    return App.from_config(Config.from_env(env), ConsoleMessenger(quiet=True))


class LandingPageTest(unittest.TestCase):
    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp())
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(make_app(self.tmp)))
        threading.Thread(target=self.server.serve_forever, daemon=True).start()
        self.base = f"http://127.0.0.1:{self.server.server_address[1]}"

    def tearDown(self):
        self.server.shutdown()
        self.server.server_close()

    def _get(self, path: str):
        return urllib.request.urlopen(self.base + path)

    def test_root_serves_html_landing(self):
        with self._get("/") as resp:
            body = resp.read().decode()
            ctype = resp.headers.get_content_type()
            self.assertEqual(resp.status, 200)
            self.assertEqual(ctype, "text/html")
            self.assertIn("charset=utf-8", (resp.headers.get("Content-Type") or "").lower())
        self.assertIn("A pocket dev agent", body)
        self.assertIn("Text it like a teammate.", body)
        self.assertIn("Get a", body)
        self.assertIn("pull request", body)
        self.assertIn("https://t.me/chit_your_bot", body)
        self.assertIn("https://github.com/coderhema/chit", body)
        self.assertIn("Chat on Telegram", body)
        self.assertIn("Co-authored with Chit", body)
        self.assertIn("Guest mode", body)
        self.assertIn("/styles.css", body)
        self.assertIn("/assets/duck-wink.jpg", body)

    def test_styles_and_assets(self):
        with self._get("/styles.css") as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get_content_type(), "text/css")
            css = resp.read().decode()
            self.assertIn("--ink", css)
        with self._get("/assets/duck-wink.jpg") as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get_content_type(), "image/jpeg")
            self.assertGreater(len(resp.read()), 1000)

    def test_health_still_json(self):
        with self._get("/health") as resp:
            self.assertEqual(resp.status, 200)
            self.assertEqual(resp.headers.get_content_type(), "application/json")
            health = json.loads(resp.read())
        self.assertTrue(health["ok"])

    def test_unknown_and_traversal_are_404(self):
        for path in ("/nope", "/assets/../../.env", "/../.env", "/.env", "/assets/.hidden"):
            with self.assertRaises(urllib.error.HTTPError) as ctx:
                self._get(path)
            self.assertEqual(ctx.exception.code, 404, path)
            ctx.exception.close()

    def test_site_file_stays_inside_site_dir(self):
        self.assertEqual(site_file("/"), SITE_DIR / "index.html")
        self.assertIsNone(site_file("/../.env"))
        self.assertIsNone(site_file("/assets/../../.env"))
        self.assertIsNone(site_file("/.git/config"))


if __name__ == "__main__":
    unittest.main()
