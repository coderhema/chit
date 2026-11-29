"""One-off admin commands, run inside the Sprite.

    python3 -m chit.admin set-webhook https://<sprite>-<org>.sprites.app
    python3 -m chit.admin set-commands
    python3 -m chit.admin get-me
    python3 -m chit.admin get-commands
    python3 -m chit.admin gateway-list
"""

from __future__ import annotations

import json
import os
import sys
import urllib.request
from pathlib import Path

from .bot_menu import register_bot_menu
from .clients import Telegram
from .config import Config, load_dotenv

GATEWAY_LIST = "https://api.sprites.dev/v1/gateway/list"


def main(argv: list[str]) -> int:
    load_dotenv(os.environ.get("CHIT_ENV", Path(__file__).resolve().parent.parent / ".env"))
    cfg = Config.from_env()
    if not argv:
        print(__doc__)
        return 2
    cmd = argv[0]
    if cmd == "gateway-list":
        with urllib.request.urlopen(GATEWAY_LIST, timeout=30) as resp:
            print(json.dumps(json.loads(resp.read()), indent=2))
        return 0
    if not cfg.telegram_api_url:
        print("TELEGRAM_API_URL is not set", file=sys.stderr)
        return 1
    tg = Telegram(cfg.telegram_api_url)
    if cmd == "get-me":
        print(json.dumps(tg.get_me(), indent=2))
    elif cmd == "set-webhook" and len(argv) == 2:
        if not cfg.webhook_secret:
            print("TELEGRAM_WEBHOOK_SECRET is not set", file=sys.stderr)
            return 1
        url = argv[1].rstrip("/") + "/telegram"
        print(json.dumps(tg.set_webhook(url, cfg.webhook_secret), indent=2))
        register_bot_menu(tg, cfg.owner_chat_id)
        print(json.dumps({"commands": tg.get_my_commands()}, indent=2))
    elif cmd == "set-commands":
        register_bot_menu(tg, cfg.owner_chat_id)
        out = {"default": tg.get_my_commands()}
        if cfg.owner_chat_id:
            out["owner"] = tg.get_my_commands(
                scope={"type": "chat", "chat_id": cfg.owner_chat_id})
        print(json.dumps(out, indent=2))
    elif cmd == "get-commands":
        out = {"default": tg.get_my_commands()}
        if cfg.owner_chat_id:
            out["owner"] = tg.get_my_commands(
                scope={"type": "chat", "chat_id": cfg.owner_chat_id})
        print(json.dumps(out, indent=2))
    else:
        print(__doc__)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
