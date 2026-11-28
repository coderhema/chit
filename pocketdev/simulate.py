"""Local test mode: feed fake Telegram updates to the app and print replies.

    MOCK_LLM=1 python3 -m pocketdev.simulate "clone https://github.com/psf/requests"
    MOCK_LLM=1 python3 -m pocketdev.simulate          # interactive prompt

Uses the real LLM/GitHub/Pinecone if their env vars are set and MOCK_LLM is off.
"""

from __future__ import annotations

import logging
import os
import sys
import tempfile
from pathlib import Path

from .app import App, ConsoleMessenger
from .config import Config, load_dotenv

CHAT_ID = 1


def main(argv: list[str]) -> None:
    logging.basicConfig(level=logging.WARNING)
    load_dotenv(os.environ.get("POCKET_DEV_ENV", Path.cwd() / ".env"))
    env = dict(os.environ)
    env.setdefault("WORKSPACE_DIR", str(Path(tempfile.gettempdir()) / "pocket-dev-sim" / "repos"))
    env.setdefault("DATA_DIR", str(Path(tempfile.gettempdir()) / "pocket-dev-sim" / "data"))
    app = App.from_config(Config.from_env(env), ConsoleMessenger())

    def send(text: str, update_id: int) -> None:
        print(f"[you] {text}")
        app.handle_update({"update_id": update_id,
                           "message": {"chat": {"id": CHAT_ID}, "text": text}})

    if argv:
        for i, text in enumerate(argv, 1):
            send(text, i)
        return
    i = 0
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if text:
            i += 1
            send(text, i)


if __name__ == "__main__":
    main(sys.argv[1:])
