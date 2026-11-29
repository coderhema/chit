#!/usr/bin/env python3
"""Replace named video stickers in the live Telegram set.

Review the previews under preview/sticker-{hi,ok}-sheet.png and
preview/sticker-{hi,ok}.gif first. Then, when you want the live pack updated:

    python3 stickers/replace_in_set.py hi

Reads the bot token from TELEGRAM_BOT_TOKEN or
/home/box/.chit-secrets/telegram_bot_token (never printed).

Flow:
  1. getStickerSet — resolve old_sticker from the live set by emoji/position
     (pack.json file_ids go stale and will 400).
  2. uploadStickerFile — video WEBM.
  3. replaceStickerInSet — application/json with user_id (int), name,
     old_sticker, and sticker as an InputSticker *object* (format=video,
     emoji_list). Do not JSON-stringify the InputSticker inside a JSON body;
     that is what produced STICKERSET_INVALID.

Writes new file_ids back into stickers/pack.json.

This module does nothing unless you invoke it.
"""
from __future__ import annotations

import json
import os
import sys
import uuid
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

ROOT = Path(__file__).resolve().parent.parent
PACK_PATH = ROOT / "stickers" / "pack.json"
TOKEN_FILE = Path("/home/box/.chit-secrets/telegram_bot_token")


def _token() -> str:
    tok = os.environ.get("TELEGRAM_BOT_TOKEN", "").strip()
    if not tok and TOKEN_FILE.is_file():
        tok = TOKEN_FILE.read_text().strip()
    if not tok:
        raise SystemExit("No bot token (set TELEGRAM_BOT_TOKEN or place it in the secrets file).")
    return tok


def _mask(text: str, token: str) -> str:
    return text.replace(token, "***") if token else text


def _api_url(token: str, method: str) -> str:
    return f"https://api.telegram.org/bot{token}/{method}"


def _multipart(fields: dict[str, str], files: dict[str, tuple[str, bytes, str]]) -> tuple[bytes, str]:
    boundary = "----chit" + uuid.uuid4().hex
    body = bytearray()
    for name, value in fields.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode())
        body.extend(value.encode() + b"\r\n")
    for name, (filename, data, ctype) in files.items():
        body.extend(f"--{boundary}\r\n".encode())
        body.extend(
            f'Content-Disposition: form-data; name="{name}"; filename="{filename}"\r\n'.encode()
        )
        body.extend(f"Content-Type: {ctype}\r\n\r\n".encode())
        body.extend(data + b"\r\n")
    body.extend(f"--{boundary}--\r\n".encode())
    return bytes(body), f"multipart/form-data; boundary={boundary}"


def _post(token: str, method: str, fields: dict,
          files: dict[str, tuple[str, bytes, str]] | None = None) -> dict:
    if files:
        str_fields = {
            k: v if isinstance(v, str) else json.dumps(v, separators=(",", ":"))
            for k, v in fields.items()
        }
        raw, ctype = _multipart(str_fields, files)
        req = Request(_api_url(token, method), data=raw, headers={"Content-Type": ctype}, method="POST")
    else:
        raw = json.dumps(fields).encode()
        req = Request(
            _api_url(token, method), data=raw,
            headers={"Content-Type": "application/json"}, method="POST",
        )
    try:
        with urlopen(req, timeout=60) as resp:
            payload = json.loads(resp.read().decode())
    except HTTPError as exc:
        err = _mask(exc.read().decode(errors="replace"), token)[:500]
        raise SystemExit(f"Telegram {method} failed: HTTP {exc.code} {err}") from None
    if not payload.get("ok"):
        raise SystemExit(
            f"Telegram {method} failed: {_mask(str(payload.get('description', payload)), token)}"
        )
    return payload["result"]


def _owner_user_id() -> int:
    raw = os.environ.get("OWNER_CHAT_ID", "").strip()
    if not raw:
        env = ROOT / ".env"
        if env.is_file():
            for line in env.read_text().splitlines():
                if line.startswith("OWNER_CHAT_ID="):
                    raw = line.split("=", 1)[1].strip().strip('"').strip("'")
    if not raw or not raw.lstrip("-").isdigit():
        raise SystemExit("Set OWNER_CHAT_ID (Telegram user id of the set owner).")
    return int(raw)


def get_sticker_set(token: str, set_name: str) -> dict:
    return _post(token, "getStickerSet", {"name": set_name})


def _same_emoji(a: str | None, b: str | None) -> bool:
    if not a or not b:
        return False
    if a == b:
        return True
    hearts = {"❤", "❤️", "❤\ufe0f"}
    return a in hearts and b in hearts


def _live_sticker(live: dict, emoji: str, index: int | None = None) -> dict:
    stickers = live.get("stickers") or []
    if index is not None and 0 <= index < len(stickers):
        cand = stickers[index]
        if _same_emoji(cand.get("emoji"), emoji) or not emoji:
            return cand
    for s in stickers:
        if _same_emoji(s.get("emoji"), emoji):
            return s
    raise SystemExit(f"No sticker with emoji {emoji!r} in live set {live.get('name')}")


def replace_one(token: str, user_id: int, set_name: str, name: str, meta: dict,
                live: dict, index: int) -> tuple[str, dict]:
    path = ROOT / meta["file"]
    if not path.is_file():
        raise SystemExit(f"Missing {path}")
    emoji = meta.get("emoji") or "👋"
    current = _live_sticker(live, emoji, index)
    old = current["file_id"]

    uploaded = _post(
        token, "uploadStickerFile",
        {"user_id": str(user_id), "sticker_format": "video"},
        {"sticker": (path.name, path.read_bytes(), "video/webm")},
    )
    file_id = uploaded["file_id"]
    # Application/json: InputSticker must be a nested object, not a string.
    _post(token, "replaceStickerInSet", {
        "user_id": user_id,
        "name": set_name,
        "old_sticker": old,
        "sticker": {
            "sticker": file_id,
            "format": "video",
            "emoji_list": [emoji],
        },
    })
    after = get_sticker_set(token, set_name)
    new = _live_sticker(after, emoji, index)
    new_id = new["file_id"]
    print(
        f"replaced {name} in {set_name} at position {index} "
        f"(emoji {emoji}, new file_id length {len(new_id)}, "
        f"unique {new.get('file_unique_id')})"
    )
    return new_id, after


def main(argv: list[str]) -> int:
    names = argv or ["hi"]
    pack = json.loads(PACK_PATH.read_text())
    set_name = pack["set_name"]
    stickers = pack["stickers"]
    order = list(stickers.keys())
    for name in names:
        if name not in stickers:
            raise SystemExit(f"unknown sticker {name!r}")
    user_id = _owner_user_id()
    token = _token()

    live = get_sticker_set(token, set_name)
    live_before = [
        (s.get("emoji"), s.get("file_unique_id"), s.get("file_id"))
        for s in live.get("stickers") or []
    ]
    print(f"live set {set_name}: {len(live_before)} stickers, title={live.get('title')!r}")

    after = live
    for name in names:
        index = order.index(name)
        _new_id, after = replace_one(
            token, user_id, set_name, name, stickers[name], after, index
        )

    live_after = [
        (s.get("emoji"), s.get("file_unique_id"), s.get("file_id"))
        for s in after.get("stickers") or []
    ]
    if len(live_after) != len(live_before):
        raise SystemExit(f"sticker count changed: {len(live_before)} -> {len(live_after)}")
    for i, ((e0, u0, f0), (e1, u1, f1)) in enumerate(zip(live_before, live_after)):
        name_at = order[i] if i < len(order) else "?"
        if name_at in names:
            if not _same_emoji(e1, e0):
                raise SystemExit(f"{name_at}: emoji changed at position {i}: {e0!r} -> {e1!r}")
            if f1 == f0 and u1 == u0:
                raise SystemExit(f"{name_at}: file_id did not change at position {i}")
            print(f"verified {name_at}: position {i} kept, file_id updated")
        else:
            if (e1, u1) != (e0, u0):
                raise SystemExit(
                    f"slot {i} ({name_at}) changed unexpectedly: {(e0, u0)} -> {(e1, u1)}"
                )
    # Sync every slot's file_id to what getStickerSet now returns.
    for i, name in enumerate(order):
        if i < len(live_after):
            stickers[name]["file_id"] = live_after[i][2]
    PACK_PATH.write_text(json.dumps(pack, indent=2) + "\n")
    print("pack.json updated. Live set:", pack.get("link", set_name))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
