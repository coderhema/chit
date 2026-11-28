"""Telegram Mini App initData HMAC validation (https://core.telegram.org/bots/webapps#validating-data-received-via-the-mini-app)."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
from urllib.parse import parse_qsl


class InitDataError(ValueError):
    pass


def webapp_secret_from_token(bot_token: str) -> bytes:
    """secret_key = HMAC_SHA256(<bot_token>, key='WebAppData')."""
    return hmac.new(b"WebAppData", bot_token.encode(), hashlib.sha256).digest()


def _secret_bytes(bot_token: str = "", secret: bytes | str = b"") -> bytes:
    if bot_token:
        return webapp_secret_from_token(bot_token)
    if isinstance(secret, str) and secret:
        try:
            return bytes.fromhex(secret)
        except ValueError:
            return secret.encode()
    if isinstance(secret, (bytes, bytearray)) and secret:
        return bytes(secret)
    raise InitDataError("Mini App auth is not configured on this server.")


def sign_init_data(user_id: int, bot_token: str = "", secret: bytes | str = b"",
                   auth_date: int | None = None, **extra: str) -> str:
    """Build a valid initData query string (for tests and screenshots)."""
    user = json.dumps({"id": int(user_id), "first_name": extra.pop("first_name", "Test")},
                      separators=(",", ":"))
    fields = {"auth_date": str(auth_date if auth_date is not None else int(time.time())),
              "user": user, **{k: str(v) for k, v in extra.items()}}
    check = "\n".join(f"{k}={v}" for k, v in sorted(fields.items()))
    digest = hmac.new(_secret_bytes(bot_token, secret), check.encode(), hashlib.sha256).hexdigest()
    # Rebuild as a query string. json user must be percent-encoded.
    from urllib.parse import quote
    parts = [f"{k}={quote(v, safe='')}" for k, v in fields.items()]
    parts.append(f"hash={digest}")
    return "&".join(parts)


def validate_init_data(init_data: str, bot_token: str = "", secret: bytes | str = b"",
                       max_age: int = 86400) -> dict:
    """Return parsed fields including user_id. Raises InitDataError if invalid."""
    if not (init_data or "").strip():
        raise InitDataError("Missing initData.")
    pairs = parse_qsl(init_data.strip(), keep_blank_values=True)
    data = dict(pairs)
    received = data.pop("hash", "")
    if not received:
        raise InitDataError("Missing initData hash.")
    check = "\n".join(f"{k}={v}" for k, v in sorted(data.items()))
    expect = hmac.new(_secret_bytes(bot_token, secret), check.encode(), hashlib.sha256).hexdigest()
    if not hmac.compare_digest(expect, received):
        raise InitDataError("Invalid initData.")
    try:
        auth_date = int(data.get("auth_date") or 0)
    except ValueError:
        auth_date = 0
    if max_age and auth_date and (time.time() - auth_date) > max_age:
        raise InitDataError("initData has expired.")
    user: dict = {}
    if data.get("user"):
        try:
            user = json.loads(data["user"])
        except json.JSONDecodeError as exc:
            raise InitDataError("Invalid user payload.") from exc
    user_id = user.get("id")
    if user_id is not None:
        user_id = int(user_id)
    return {"user": user, "user_id": user_id, "auth_date": auth_date, "fields": data}
