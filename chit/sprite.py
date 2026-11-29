"""Sprite runtime helpers: Tasks API holds so the Sprite stays awake while a job runs."""

from __future__ import annotations

import http.client
import json
import logging
import os
import socket
from contextlib import contextmanager
from typing import Iterator

SOCKET_PATH = "/.sprite/api.sock"
log = logging.getLogger(__name__)


class _UnixConnection(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float = 5):
        super().__init__("sprite", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._path)
        self.sock = sock


def on_sprite(path: str = SOCKET_PATH) -> bool:
    return os.path.exists(path)


def _call(method: str, url: str, body: dict | None = None, path: str = SOCKET_PATH) -> int:
    conn = _UnixConnection(path)
    try:
        payload = json.dumps(body) if body is not None else None
        conn.request(method, url, body=payload, headers={"Content-Type": "application/json"})
        return conn.getresponse().status
    finally:
        conn.close()


@contextmanager
def hold(name: str, expire: str = "15m", path: str = SOCKET_PATH) -> Iterator[None]:
    """Keep the Sprite active for the duration of the block. No-op off-Sprite."""
    active = on_sprite(path)
    if active:
        try:
            _call("PUT", f"/v1/tasks/{name}", {"expire": expire}, path)
        except OSError as exc:
            log.warning("could not create task hold: %s", exc)
            active = False
    try:
        yield
    finally:
        if active:
            try:
                _call("DELETE", f"/v1/tasks/{name}", path=path)
            except OSError as exc:
                log.warning("could not release task hold: %s", exc)


def keep_awake(name: str = "chit-warm", expire: str = "20m", path: str = SOCKET_PATH) -> None:
    """Refresh a Tasks API hold so the Sprite stays up between Telegram turns.

    Unlike hold(), this is not released at the end of the request. A later
    webhook extends it. No-op off-Sprite.
    """
    if not on_sprite(path):
        return
    try:
        _call("PUT", f"/v1/tasks/{name}", {"expire": expire}, path)
    except OSError as exc:
        log.warning("could not refresh keep-awake hold: %s", exc)



GATEWAY_LIST = "https://api.sprites.dev/v1/gateway/list"


def discover_connectors(providers: tuple[str, ...], timeout: float = 5) -> dict[str, str]:
    """Gateway base URL per provider for connectors this Sprite may use.

    Lets a newly added connector (Pinecone, TypeSafeAI, Apify) work without
    editing .env. Returns {} off a Sprite or on any error."""
    if not on_sprite():
        return {}
    import urllib.request
    try:
        with urllib.request.urlopen(GATEWAY_LIST, timeout=timeout) as resp:
            data = json.loads(resp.read())
    except Exception as exc:
        log.warning("gateway list failed: %s", exc)
        return {}
    found: dict[str, str] = {}
    for conn in data.get("connections") or []:
        prov, url = conn.get("provider"), conn.get("gateway_base_url")
        if prov in providers and url and prov not in found:
            found[prov] = url.rstrip("/")
    return found
