"""The TokenDance gateway client (OpenAI-compatible chat completions) with retry and backoff.

The key is read from a file and only ever placed in the Authorization header; it is never logged,
echoed in an error, or written to disk.
"""

from __future__ import annotations

import asyncio
import os
import random
import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

DEFAULT_BASE_URL = "https://tokendance.space/gateway/v1"
KEY_FILE_ENV = "TOKENDANCE_KEY_FILE"
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504} | set(range(520, 530))
FATAL_STATUS = {401, 402, 403, 404}


class KeyFileError(Exception):
    pass


def resolve_key_file(key_file: str | None) -> Path:
    path = key_file or os.environ.get(KEY_FILE_ENV)
    if not path:
        raise KeyFileError(f"no key file: pass --key-file or set {KEY_FILE_ENV}")
    return Path(path).expanduser()


def read_key(path: Path) -> str:
    try:
        key = path.read_text(encoding="utf-8").strip()
    except OSError as e:
        raise KeyFileError(f"cannot read the key file {path}: {e.strerror}") from None
    if not key or len(key.split()) != 1:
        raise KeyFileError(f"the key file {path} must hold exactly one token")
    return key


class GatewayFatal(Exception):
    """Authentication, billing or an unknown model: stop the whole run."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


class GatewayRejected(Exception):
    """The request itself was refused (4xx); retrying the same request will not help."""

    def __init__(self, status: int, message: str) -> None:
        super().__init__(f"HTTP {status}: {message}")
        self.status = status
        self.message = message


class GatewayUnavailable(Exception):
    """Retries exhausted on 429/5xx/timeouts; the call can be tried again on a later run."""


@dataclass
class ChatResult:
    data: dict[str, Any]
    latency_ms: int
    attempts: int


def _error_text(resp: httpx.Response) -> str:
    try:
        body = resp.json()
        err = body.get("error") if isinstance(body, dict) else None
        if isinstance(err, dict) and err.get("message"):
            return str(err["message"])[:300]
        return str(body)[:300]
    except ValueError:
        return resp.text[:300]


def _retry_after(resp: httpx.Response) -> float | None:
    value = resp.headers.get("retry-after")
    if not value:
        return None
    try:
        return max(0.0, float(value))
    except ValueError:
        return None


class Gateway:
    def __init__(
        self,
        key: str,
        base_url: str = DEFAULT_BASE_URL,
        timeout_s: float = 600.0,
        max_attempts: int = 8,
        max_backoff_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(timeout_s, connect=30.0),
            transport=transport,
        )
        self._max_attempts = max_attempts
        self._max_backoff = max_backoff_s
        self._sleep = sleep

    async def aclose(self) -> None:
        await self._client.aclose()

    async def chat(self, body: dict[str, Any]) -> ChatResult:
        last = "no attempt"
        for attempt in range(1, self._max_attempts + 1):
            wait: float | None = None
            t0 = time.monotonic()
            try:
                resp = await self._client.post("/chat/completions", json=body)
            except (httpx.TimeoutException, httpx.TransportError) as e:
                last = type(e).__name__
            else:
                if resp.status_code == 200:
                    try:
                        data = resp.json()
                    except ValueError:
                        last = "invalid JSON body"
                    else:
                        if isinstance(data, dict) and data.get("choices"):
                            return ChatResult(data, int((time.monotonic() - t0) * 1000), attempt)
                        last = "response without choices"
                elif resp.status_code in FATAL_STATUS:
                    raise GatewayFatal(resp.status_code, _error_text(resp))
                elif resp.status_code in RETRYABLE_STATUS:
                    last = f"HTTP {resp.status_code}"
                    wait = _retry_after(resp)
                else:
                    raise GatewayRejected(resp.status_code, _error_text(resp))
            if attempt == self._max_attempts:
                break
            backoff = min(self._max_backoff, 2 ** (attempt - 1)) * (0.5 + random.random() / 2)
            await self._sleep(min(self._max_backoff, wait) if wait is not None else backoff)
        raise GatewayUnavailable(f"gave up after {self._max_attempts} attempts: {last}")
