"""Tiny JSON-over-HTTP helper (stdlib only) with an injectable transport for tests."""

from __future__ import annotations

import json
import urllib.error
import urllib.request
from typing import Any, Callable, Protocol


class HttpError(RuntimeError):
    def __init__(self, status: int, url: str, body: str):
        super().__init__(f"HTTP {status} from {url}: {body[:500]}")
        self.status = status
        self.body = body


class Transport(Protocol):
    def __call__(self, method: str, url: str, headers: dict[str, str],
                 body: Any | None, timeout: float) -> Any: ...


def urllib_transport(method: str, url: str, headers: dict[str, str],
                     body: Any | None, timeout: float) -> Any:
    data = None
    hdrs = {"Accept": "application/json", **headers}
    if body is not None:
        data = json.dumps(body).encode()
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, method=method, headers=hdrs)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode() or "null"
    except urllib.error.HTTPError as exc:
        raise HttpError(exc.code, url, exc.read().decode(errors="replace")) from None
    return json.loads(raw)


class JsonClient:
    """Base client: joins paths onto a base URL and adds auth headers if configured."""

    def __init__(self, base_url: str, headers: dict[str, str] | None = None,
                 transport: Transport | Callable[..., Any] = urllib_transport,
                 timeout: float = 60):
        self.base_url = base_url.rstrip("/")
        self.headers = headers or {}
        self.transport = transport
        self.timeout = timeout

    def request(self, method: str, path: str, body: Any | None = None) -> Any:
        url = f"{self.base_url}/{path.lstrip('/')}"
        return self.transport(method, url, dict(self.headers), body, self.timeout)
