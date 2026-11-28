#!/usr/bin/env python3
"""Set PUBLIC_URL and TELEGRAM_WEBAPP_SECRET in a .env file without printing secrets.

The HMAC secret is derived from the bot token (HMAC-SHA256 with key 'WebAppData')
so the raw token never lands on the Sprite. Looks for the token in TELEGRAM_BOT_TOKEN
or /home/box/.chit-secrets/telegram_bot_token.
"""
from __future__ import annotations

import argparse
import hmac
import hashlib
import os
import re
from pathlib import Path

TOKEN_FILE = Path("/home/box/.chit-secrets/telegram_bot_token")
DEFAULT_URL = "https://chit-bqljk.sprites.app"


def set_key(text: str, key: str, value: str) -> str:
    line = f"{key}={value}"
    if re.search(rf"^{re.escape(key)}=", text, re.M):
        return re.sub(rf"^{re.escape(key)}=.*$", line, text, count=1, flags=re.M)
    return text.rstrip() + "\n" + line + "\n"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("env_path")
    parser.add_argument("--url", default="")
    args = parser.parse_args()
    path = Path(args.env_path)
    text = path.read_text() if path.is_file() else ""

    token = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not token and TOKEN_FILE.is_file():
        token = TOKEN_FILE.read_text().strip()
    if token:
        secret = hmac.new(b"WebAppData", token.encode(), hashlib.sha256).hexdigest()
        text = set_key(text, "TELEGRAM_WEBAPP_SECRET", secret)
        print("Mini App HMAC secret: set")
    else:
        print("Mini App HMAC secret: skipped (no bot token available)")

    url = (args.url or "").rstrip("/")
    if url:
        text = set_key(text, "PUBLIC_URL", url)
        print(f"PUBLIC_URL: {url}")
    elif not re.search(r"^PUBLIC_URL=\S", text, re.M):
        text = set_key(text, "PUBLIC_URL", DEFAULT_URL)
        print(f"PUBLIC_URL: {DEFAULT_URL}")

    path.write_text(text)


if __name__ == "__main__":
    main()
