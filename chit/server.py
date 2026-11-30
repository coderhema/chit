"""HTTP entry point: landing page at GET /, health at GET /health,
Telegram webhook at POST /telegram, and the Mini App diff viewer under /app and /api.

Run as a Sprite service (see scripts/setup-sprite.sh) or locally:
    python3 -m chit.server
"""

from __future__ import annotations

import hmac
import json
import logging
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .app import App
from .config import Config, load_dotenv
from .initdata import InitDataError

log = logging.getLogger("chit")

ROOT = Path(__file__).resolve().parent.parent
SITE_DIR = ROOT / "site"
MINIAPP_HTML = Path(__file__).resolve().parent / "miniapp.html"
CHICK_PNG = ROOT / "stickers" / "png" / "hi.png"

_STATIC_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".webm": "video/webm",
    ".svg": "image/svg+xml",
    ".ico": "image/x-icon",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}


def site_file(url_path: str) -> Path | None:
    """Resolve a URL path to a file under SITE_DIR, or None if it is unsafe or missing."""
    rel = url_path.lstrip("/")
    if not rel:
        rel = "index.html"
    if rel.startswith(".") or "/." in rel:
        return None
    try:
        candidate = (SITE_DIR / rel).resolve()
        candidate.relative_to(SITE_DIR.resolve())
    except (OSError, ValueError):
        return None
    return candidate if candidate.is_file() else None


def make_handler(app: App):
    class Handler(BaseHTTPRequestHandler):
        server_version = "chit"

        def _send(self, status: int, payload: dict) -> None:
            body = json.dumps(payload).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _send_bytes(self, status: int, body: bytes, content_type: str,
                        extra: list[tuple[str, str]] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            for k, v in extra or []:
                self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _init_data(self, query: dict[str, list[str]] | None = None) -> str:
            return (self.headers.get("X-Telegram-Init-Data")
                    or (self.headers.get("Authorization") or "").removeprefix("tma ").strip()
                    or ((query or {}).get("init") or [""])[0])

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path, query = parsed.path, parse_qs(parsed.query)
            if path == "/health":
                self._send(200, {"ok": True, **app.status()})
            elif path in {"/app/chick.png", "/app/chick"}:
                if not CHICK_PNG.is_file():
                    self._send(404, {"error": "not found"})
                    return
                data = CHICK_PNG.read_bytes()
                self._send_bytes(200, data, "image/png", [("Cache-Control", "public, max-age=86400")])
            elif path == "/app/diff":
                self._serve_diff_page(query)
            elif path == "/api/diff":
                self._serve_diff_api(query)
            else:
                self._serve_site(path)

        def _serve_site(self, path: str) -> None:
            file = site_file(path)
            if file is None:
                self._send(404, {"error": "not found"})
                return
            data = file.read_bytes()
            ctype = _STATIC_TYPES.get(file.suffix.lower(), "application/octet-stream")
            cache = "no-store" if file.suffix.lower() in {".html", ""} else "public, max-age=86400"
            self._send_bytes(200, data, ctype, [("Cache-Control", cache)])

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path
            if path == "/telegram":
                self._telegram_webhook()
                return
            if path == "/api/diff/action":
                self._diff_action()
                return
            self._send(404, {"error": "not found"})

        def _serve_diff_page(self, query: dict[str, list[str]]) -> None:
            if not MINIAPP_HTML.is_file():
                self._send(500, {"error": "mini app missing"})
                return
            html = MINIAPP_HTML.read_text()
            rec_id = (query.get("id") or [""])[0]
            init = self._init_data(query)
            access = (query.get("t") or [""])[0]
            if rec_id and (init or access):
                try:
                    payload = app.load_diff_for(rec_id, init, access_token=access)
                    boot = json.dumps(payload)
                    html = html.replace(
                        "<div id=\"main\">",
                        f"<script type=\"application/json\" id=\"boot\">{boot}</script>\n  <div id=\"main\">",
                        1,
                    )
                except InitDataError:
                    pass  # page JS will fetch and show the error
            self._send_bytes(200, html.encode(), "text/html; charset=utf-8", [
                ("Cache-Control", "no-store, no-cache, must-revalidate"),
                ("Pragma", "no-cache"),
                ("Expires", "0"),
                ("Content-Security-Policy",
                 "default-src 'self'; img-src 'self' data:; "
                 "style-src 'self' 'unsafe-inline'; "
                 "script-src 'self' 'unsafe-inline' https://telegram.org; "
                 "connect-src 'self';"),
            ])

        def _serve_diff_api(self, query: dict[str, list[str]]) -> None:
            rec_id = (query.get("id") or [""])[0]
            try:
                payload = app.load_diff_for(
                    rec_id, self._init_data(query),
                    access_token=(query.get("t") or [""])[0])
            except InitDataError as exc:
                self._send(403, {"error": str(exc)})
                return
            self._send(200, payload)

        def _diff_action(self) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            if length > 100_000:
                self._send(413, {"error": "too large"})
                return
            try:
                body = json.loads(self.rfile.read(length) or b"{}")
            except json.JSONDecodeError:
                self._send(400, {"error": "bad json"})
                return
            rec_id = str(body.get("id") or "")
            action = str(body.get("action") or "")
            init = self._init_data() or str(body.get("initData") or "")
            access = str(body.get("t") or "")
            try:
                message = app.handle_miniapp_action(rec_id, action, init, access_token=access)
            except InitDataError as exc:
                self._send(403, {"error": str(exc)})
                return
            self._send(200, {"ok": True, "message": message})

        def _telegram_webhook(self) -> None:
            secret = self.headers.get("X-Telegram-Bot-Api-Secret-Token", "")
            if not app.cfg.webhook_secret or not hmac.compare_digest(secret, app.cfg.webhook_secret):
                self._send(403, {"error": "bad secret"})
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
            app.handle_update_async(update)
            self._send(200, {"ok": True})

        def log_message(self, fmt: str, *args) -> None:
            log.info("%s %s", self.address_string(), fmt % args)

    return Handler


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    load_dotenv(os.environ.get("CHIT_ENV", Path(__file__).resolve().parent.parent / ".env"))
    cfg = Config.from_env()
    app = App.from_config(cfg)
    if not cfg.webhook_secret:
        log.warning("TELEGRAM_WEBHOOK_SECRET is not set: all webhook calls will be rejected")
    if not (cfg.telegram_webapp_secret or cfg.telegram_bot_token):
        log.warning("TELEGRAM_WEBAPP_SECRET is not set: the Mini App cannot validate initData")
    server = ThreadingHTTPServer(("0.0.0.0", cfg.port), make_handler(app))
    log.info("chit listening on :%d (%s)", cfg.port, app.status_text().replace("\n", " | "))
    server.serve_forever()


if __name__ == "__main__":
    main()
