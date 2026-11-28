"""HTTP entry point: Telegram webhook at POST /telegram, health at GET /health.

Run as a Sprite service (see scripts/setup-sprite.sh) or locally:
    python3 -m pocketdev.server
"""

from __future__ import annotations

import hmac
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .app import App
from .config import Config, load_dotenv

log = logging.getLogger("pocketdev")


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "pocket-dev"

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802
            if self.path in {"/", "/health"}:
                self._send(200, {"ok": True, **app.status()})
            else:
                self._send(404, {"error": "not found"})

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/telegram":
                self._send(404, {"error": "not found"})
                return
            secret = self.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
            if not app.cfg.webhook_secret or not hmac.compare_digest(secret, app.cfg.webhook_secret):
                self._send(401, {"error": "bad secret"})
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > 1_000_000:
                self._send(413, {"error": "too large"})
                return
            try:
                update = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send(400, {"error": "bad json"})
                return
            # Ack immediately; the agent replies via sendMessage when it's done.
            app.handle_update_async(update)
            self._send(200, {"ok": True})

        def log_message(self, fmt: str, *args) -> None:
            log.info("%s %s", self.address_string(), fmt % args)

    return Handler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    load_dotenv(os.environ.get("POCKET_DEV_ENV", Path(__file__).resolve().parent.parent / ".env"))
    cfg = Config.from_env()
    app = App.from_config(cfg)
    if not cfg.webhook_secret:
        log.warning("TELEGRAM_WEBHOOK_SECRET is not set: all webhook calls will be rejected")
    server = ThreadingHTTPServer(("0.0.0.0", cfg.port), make_handler(app))
    log.info("pocket-dev listening on :%d (%s)", cfg.port, app.status_text().replace("\n", " | "))
    server.serve_forever()


if __name__ == "__main__":
    main()
