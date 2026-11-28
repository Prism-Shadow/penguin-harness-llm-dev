"""The TokenDance gateway client (OpenAI-compatible chat completions, streamed) with retry and backoff.

The key is read from a file and only ever placed in the Authorization header; it is never logged,
echoed in an error, or written to disk.
"""

from __future__ import annotations

import asyncio
import json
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


class StreamBroken(Exception):
    """A stream that ended early, stalled, or carried an error event."""


def _absorb(event: dict[str, Any], acc: dict[str, Any]) -> None:
    if event.get("error"):
        err = event["error"]
        raise StreamBroken(str(err.get("message") if isinstance(err, dict) else err)[:200])
    for key in ("id", "model", "created"):
        if event.get(key) is not None:
            acc.setdefault(key, event[key])
    if event.get("usage"):
        acc["usage"] = event["usage"]
    for choice in event.get("choices") or []:
        delta = choice.get("delta") or {}
        for field in ("content", "reasoning_content"):
            if delta.get(field):
                acc[field].append(delta[field])
        if choice.get("finish_reason"):
            acc["finish_reason"] = choice["finish_reason"]


async def read_stream(resp: httpx.Response) -> dict[str, Any]:
    """Assemble a chat-completions SSE stream into the shape of a non-streamed response."""
    acc: dict[str, Any] = {"content": [], "reasoning_content": [], "finish_reason": None}
    done = False
    async for line in resp.aiter_lines():
        line = line.strip()
        if not line.startswith("data:"):
            continue
        payload = line[5:].strip()
        if payload == "[DONE]":
            done = True
            break
        try:
            event = json.loads(payload)
        except ValueError:
            continue
        if isinstance(event, dict):
            _absorb(event, acc)
    if acc["finish_reason"] is None and not done:
        raise StreamBroken("stream ended without a finish reason")
    message: dict[str, Any] = {"role": "assistant", "content": "".join(acc["content"])}
    if acc["reasoning_content"]:
        message["reasoning_content"] = "".join(acc["reasoning_content"])
    data: dict[str, Any] = {k: acc[k] for k in ("id", "model", "created") if k in acc}
    data["choices"] = [{"index": 0, "message": message, "finish_reason": acc["finish_reason"]}]
    if "usage" in acc:
        data["usage"] = acc["usage"]
    data["streamed"] = True
    return data


class Gateway:
    """Chat completions over a stream, so a stalled request is noticed and retried.

    `stall_s` is the longest silence allowed between stream chunks (thinking tokens stream
    continuously); `total_s` caps one attempt.
    """

    def __init__(
        self,
        key: str,
        base_url: str = DEFAULT_BASE_URL,
        stall_s: float = 120.0,
        total_s: float = 900.0,
        max_attempts: int = 8,
        max_backoff_s: float = 60.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep: Callable[[float], Awaitable[None]] = asyncio.sleep,
        on_retry: Callable[[str, float], None] | None = None,
    ) -> None:
        self._client = httpx.AsyncClient(
            base_url=base_url.rstrip("/"),
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(stall_s, connect=30.0),
            transport=transport,
        )
        self._total = total_s
        self._max_attempts = max_attempts
        self._max_backoff = max_backoff_s
        self._sleep = sleep
        self._on_retry = on_retry

    async def aclose(self) -> None:
        await self._client.aclose()

    async def _attempt(self, body: dict[str, Any]) -> tuple[dict[str, Any] | None, str, float | None]:
        """One request: (data, "", None) on success, else (None, reason, retry-after)."""
        async with self._client.stream("POST", "/chat/completions", json=body) as resp:
            if resp.status_code != 200:
                await resp.aread()
                if resp.status_code in FATAL_STATUS:
                    raise GatewayFatal(resp.status_code, _error_text(resp))
                if resp.status_code in RETRYABLE_STATUS:
                    return None, f"HTTP {resp.status_code}", _retry_after(resp)
                raise GatewayRejected(resp.status_code, _error_text(resp))
            if "text/event-stream" in resp.headers.get("content-type", ""):
                data = await read_stream(resp)
            else:
                await resp.aread()
                try:
                    data = resp.json()
                except ValueError:
                    return None, "invalid JSON body", None
            if not isinstance(data, dict) or not data.get("choices"):
                return None, "response without choices", None
            return data, "", None

    async def chat(self, body: dict[str, Any]) -> ChatResult:
        body = {**body, "stream": True, "stream_options": {"include_usage": True}}
        last = "no attempt"
        for attempt in range(1, self._max_attempts + 1):
            wait: float | None = None
            t0 = time.monotonic()
            try:
                data, last, wait = await asyncio.wait_for(self._attempt(body), self._total)
            except (httpx.TimeoutException, httpx.TransportError, StreamBroken, asyncio.TimeoutError) as e:
                last = type(e).__name__ if not isinstance(e, StreamBroken) else f"stream: {e}"
                data = None
            if data is not None:
                return ChatResult(data, int((time.monotonic() - t0) * 1000), attempt)
            if attempt == self._max_attempts:
                break
            backoff = min(self._max_backoff, 2 ** (attempt - 1)) * (0.5 + random.random() / 2)
            delay = min(self._max_backoff, wait) if wait is not None else backoff
            if self._on_retry:
                self._on_retry(last, delay)
            await self._sleep(delay)
        raise GatewayUnavailable(f"gave up after {self._max_attempts} attempts: {last}")
