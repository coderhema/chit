"""Telegram Mini App initData HMAC validation.

Spec: https://core.telegram.org/bots/webapps#validating-data-received-via-the-mini-app

The data-check-string is every received field except ``hash``, sorted
alphabetically as ``key=value`` and joined with newlines. Newer Telegram
clients (Bot API 8.0+) also send an Ed25519 ``signature`` field for
third-party checks. Telegram computes ``hash`` before that field is added,
so a validator that folds ``signature`` into the HMAC (as a literal reading
of "all received fields except hash" would) rejects genuine Samsung /
current-client payloads. We accept either variant: official (exclude only
``hash``) and the one clients actually sign (exclude ``hash`` and
``signature``).
"""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import time
from urllib.parse import parse_qsl, quote

log = logging.getLogger(__name__)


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


def _check_string(fields: dict[str, str], exclude: set[str]) -> str:
    return "\n".join(f"{k}={v}" for k, v in sorted(fields.items()) if k not in exclude)


def sign_init_data(user_id: int, bot_token: str = "", secret: bytes | str = b"",
                   auth_date: int | None = None, signature: str | None = None,
                   **extra: str) -> str:
    """Build a valid initData query string (for tests and screenshots).

    If ``signature`` is provided, it is appended as a real client would, and
    the HMAC is computed without it (the way Telegram signs ``hash``).
    """
    signature = extra.pop("signature", None) if signature is None else signature
    user = json.dumps({"id": int(user_id), "first_name": extra.pop("first_name", "Test")},
                      separators=(",", ":"))
    fields = {"auth_date": str(auth_date if auth_date is not None else int(time.time())),
              "user": user, **{k: str(v) for k, v in extra.items()}}
    # Telegram signs hash over these fields, then adds signature and hash.
    check = _check_string(fields, exclude=set())
    digest = hmac.new(_secret_bytes(bot_token, secret), check.encode(), hashlib.sha256).hexdigest()
    parts = [f"{k}={quote(v, safe='')}" for k, v in fields.items()]
    if signature:
        parts.append(f"signature={quote(str(signature), safe='')}")
    parts.append(f"hash={digest}")
    return "&".join(parts)


def _hash_matches(secret: bytes, fields: dict[str, str], received: str,
                  exclude: set[str]) -> bool:
    check = _check_string(fields, exclude)
    expect = hmac.new(secret, check.encode(), hashlib.sha256).hexdigest()
    return hmac.compare_digest(expect, received)


def validate_init_data(init_data: str, bot_token: str = "", secret: bytes | str = b"",
                       max_age: int = 86400) -> dict:
    """Return parsed fields including user_id. Raises InitDataError if invalid."""
    if not (init_data or "").strip():
        raise InitDataError("Missing initData.")
    pairs = parse_qsl(init_data.strip(), keep_blank_values=True)
    data = dict(pairs)
    received = data.get("hash", "")
    if not received:
        raise InitDataError("Missing initData hash.")
    key = _secret_bytes(bot_token, secret)
    # Official wording: exclude only hash. Real clients: also exclude signature.
    variants = [{"hash"}]
    if "signature" in data:
        variants.append({"hash", "signature"})
    if not any(_hash_matches(key, data, received, exclude) for exclude in variants):
        log.warning(
            "initData HMAC mismatch (has_signature=%s fields=%s)",
            "signature" in data, sorted(k for k in data if k not in {"hash", "user"}),
        )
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
    fields = {k: v for k, v in data.items() if k != "hash"}
    return {"user": user, "user_id": user_id, "auth_date": auth_date, "fields": fields}
