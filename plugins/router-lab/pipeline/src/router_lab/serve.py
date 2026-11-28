"""`serve`: an OpenAI-compatible gateway that routes each request to hy4-flash or hy4 by router score.

- `POST /v1/chat/completions` scores the last user message with the router model (a LlamaFactory
  OpenAI-compatible API, called at temperature 0 with max_tokens 8), sends the request to hy4 when
  `score > threshold` and to hy4-flash otherwise, and returns the upstream answer. The requested
  `model` is ignored. A non-streamed body gains `router: {score, model, threshold, cost_cny,
  cost_if_hy4_cny}`; every response carries the same facts as `x-router-*` headers (a stream has
  headers only, since its cost is known only at the end).
- If the router fails or returns no number, the request goes to hy4 (accuracy first) and
  `router.error` says why.
- `cost_if_hy4_cny` prices the same usage at hy4 rates.
- `GET /v1/router/stats` returns cumulative requests, spend, and what all-hy4 would have cost.
- `GET /v1/models` lists the gateway's model; `GET /healthz` reports liveness.
"""

from __future__ import annotations

import json
import re
import signal
import time
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from typing import Any

import httpx
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from .client import DEFAULT_BASE_URL
from .events import CommandError, Events
from .plan import FLASH, STRONG
from .prices import cost_cny
from .prompts import router_user_message

GATEWAY_MODEL = "router-lab"
_NUMBER = re.compile(r"[-+]?(?:\d+\.\d*|\.\d+|\d+)")


def chat_url(base: str) -> str:
    base = base.rstrip("/")
    if base.endswith("/chat/completions"):
        return base
    if base.endswith("/v1"):
        return base + "/chat/completions"
    return base + "/v1/chat/completions"


def last_user_text(messages: Any) -> str | None:
    if not isinstance(messages, list):
        return None
    for m in reversed(messages):
        if isinstance(m, dict) and m.get("role") == "user":
            content = m.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                parts = [p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
                return "\n".join(parts)
            return None
    return None


def parse_score(text: str | None) -> float | None:
    if not text:
        return None
    m = _NUMBER.search(text)
    if not m:
        return None
    try:
        value = float(m.group(0))
    except ValueError:
        return None
    return min(1.0, max(0.0, value))


class RouterGateway:
    def __init__(
        self,
        key: str,
        router_url: str,
        threshold: float,
        upstream_base: str = DEFAULT_BASE_URL,
        router_model: str = "router",
        events: Events | None = None,
        router_transport: httpx.AsyncBaseTransport | None = None,
        upstream_transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.threshold = threshold
        self.router_url = chat_url(router_url)
        self.router_model = router_model
        self.events = events
        self._router = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), trust_env=False, transport=router_transport)
        self._upstream = httpx.AsyncClient(
            base_url=upstream_base.rstrip("/"),
            headers={"Authorization": f"Bearer {key}"},
            timeout=httpx.Timeout(600.0, connect=30.0),
            transport=upstream_transport,
        )
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.requests = 0
        self.by_model = {FLASH: 0, STRONG: 0}
        self.router_errors = 0
        self.upstream_errors = 0
        self.spend = 0.0
        self.spend_if_hy4 = 0.0

    async def aclose(self) -> None:
        await self._router.aclose()
        await self._upstream.aclose()

    async def score(self, text: str) -> tuple[float | None, str | None, int]:
        body = {
            "model": self.router_model,
            "messages": [{"role": "user", "content": router_user_message(text)}],
            "temperature": 0,
            "max_tokens": 8,
        }
        t0 = time.monotonic()
        try:
            resp = await self._router.post(self.router_url, json=body)
        except httpx.HTTPError as e:
            return None, f"router unreachable: {type(e).__name__}", int((time.monotonic() - t0) * 1000)
        ms = int((time.monotonic() - t0) * 1000)
        if resp.status_code != 200:
            return None, f"router returned HTTP {resp.status_code}", ms
        try:
            content = resp.json()["choices"][0]["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            return None, "router returned no message", ms
        score = parse_score(content)
        if score is None:
            return None, "router reply had no number", ms
        return score, None, ms

    def stats(self) -> dict[str, Any]:
        saved = self.spend_if_hy4 - self.spend
        return {
            "started_at": self.started_at,
            "threshold": self.threshold,
            "requests": self.requests,
            "by_model": dict(self.by_model),
            "router_errors": self.router_errors,
            "upstream_errors": self.upstream_errors,
            "spend_cny": round(self.spend, 6),
            "spend_if_all_hy4_cny": round(self.spend_if_hy4, 6),
            "savings_cny": round(saved, 6),
            "savings_pct": round(100 * saved / self.spend_if_hy4, 2) if self.spend_if_hy4 else None,
        }

    def _account(self, model: str, usage: dict[str, Any] | None) -> tuple[float, float]:
        if not isinstance(usage, dict):
            return 0.0, 0.0
        prompt = int(usage.get("prompt_tokens") or 0)
        completion = int(usage.get("completion_tokens") or 0)
        cached = int((usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
        cost = cost_cny(model, prompt, completion, cached)
        if_hy4 = cost if model == STRONG else cost_cny(STRONG, prompt, completion, cached)
        self.spend += cost
        self.spend_if_hy4 += if_hy4
        return cost, if_hy4

    async def chat(self, request: Request) -> Response:
        try:
            body = await request.json()
        except ValueError:
            return _error(400, "the body must be JSON")
        if not isinstance(body, dict):
            return _error(400, "the body must be a JSON object")
        text = last_user_text(body.get("messages"))
        if text is None:
            return _error(400, "messages must contain a user message with text content")
        score, router_error, router_ms = await self.score(text)
        if router_error:
            self.router_errors += 1
        model = STRONG if score is None or score > self.threshold else FLASH
        self.requests += 1
        self.by_model[model] += 1
        upstream_body = {**body, "model": model}
        headers = {
            "x-router-score": "" if score is None else f"{score:.4f}",
            "x-router-model": model,
            "x-router-threshold": f"{self.threshold:g}",
            "x-router-latency-ms": str(router_ms),
        }
        if router_error:
            headers["x-router-error"] = router_error
        if body.get("stream"):
            return await self._stream(upstream_body, model, score, headers)
        t0 = time.monotonic()
        try:
            resp = await self._upstream.post("/chat/completions", json=upstream_body)
        except httpx.HTTPError as e:
            self.upstream_errors += 1
            return _error(502, f"upstream unreachable: {type(e).__name__}", headers)
        upstream_ms = int((time.monotonic() - t0) * 1000)
        try:
            data = resp.json()
        except ValueError:
            self.upstream_errors += 1
            return _error(502, f"upstream returned HTTP {resp.status_code} without JSON", headers)
        if resp.status_code != 200 or not isinstance(data, dict):
            self.upstream_errors += 1
            return JSONResponse(data, status_code=resp.status_code, headers=headers)
        cost, if_hy4 = self._account(model, data.get("usage"))
        headers["x-router-cost-cny"] = f"{cost:.8f}"
        headers["x-router-cost-if-hy4-cny"] = f"{if_hy4:.8f}"
        router = {"score": score, "model": model, "threshold": self.threshold, "cost_cny": round(cost, 8), "cost_if_hy4_cny": round(if_hy4, 8)}
        if router_error:
            router["error"] = router_error
        data["router"] = router
        if self.events:
            self.events.log(
                "request",
                model=model,
                score=score,
                cost_cny=round(cost, 8),
                cost_if_hy4_cny=round(if_hy4, 8),
                router_ms=router_ms,
                upstream_ms=upstream_ms,
            )
        return JSONResponse(data, headers=headers)

    async def _stream(self, body: dict[str, Any], model: str, score: float | None, headers: dict[str, str]) -> Response:
        body = {**body, "stream_options": {**(body.get("stream_options") or {}), "include_usage": True}}
        req = self._upstream.build_request("POST", "/chat/completions", json=body)
        try:
            resp = await self._upstream.send(req, stream=True)
        except httpx.HTTPError as e:
            self.upstream_errors += 1
            return _error(502, f"upstream unreachable: {type(e).__name__}", headers)
        if resp.status_code != 200:
            content = await resp.aread()
            await resp.aclose()
            self.upstream_errors += 1
            return Response(content, status_code=resp.status_code, headers=headers, media_type=resp.headers.get("content-type"))

        async def relay() -> Any:
            usage = None
            buffer = b""
            try:
                async for chunk in resp.aiter_bytes():
                    buffer += chunk
                    while b"\n" in buffer:
                        line, buffer = buffer.split(b"\n", 1)
                        if line.startswith(b"data:") and b'"usage"' in line:
                            try:
                                event = json.loads(line[5:].strip())
                                if event.get("usage"):
                                    usage = event["usage"]
                            except ValueError:
                                pass
                    yield chunk
            finally:
                await resp.aclose()
                cost, if_hy4 = self._account(model, usage)
                if self.events:
                    self.events.log("request", model=model, score=score, cost_cny=round(cost, 8), cost_if_hy4_cny=round(if_hy4, 8), stream=True)

        return StreamingResponse(relay(), headers=headers, media_type="text/event-stream")


def _error(status: int, message: str, headers: dict[str, str] | None = None) -> JSONResponse:
    return JSONResponse({"error": {"message": message, "type": "router_lab_error"}}, status_code=status, headers=headers)


def build_app(gateway: RouterGateway, on_startup: Any = None) -> Starlette:
    async def chat(request: Request) -> Response:
        return await gateway.chat(request)

    async def stats(request: Request) -> Response:
        return JSONResponse(gateway.stats())

    async def models(request: Request) -> Response:
        return JSONResponse({"object": "list", "data": [{"id": GATEWAY_MODEL, "object": "model", "owned_by": "router-lab"}]})

    async def healthz(request: Request) -> Response:
        return JSONResponse({"ok": True, "threshold": gateway.threshold, "router_url": gateway.router_url})

    @asynccontextmanager
    async def lifespan(app: Starlette) -> Any:
        if on_startup:
            on_startup()
        try:
            yield
        finally:
            await gateway.aclose()

    return Starlette(
        routes=[
            Route("/v1/chat/completions", chat, methods=["POST"]),
            Route("/v1/router/stats", stats, methods=["GET"]),
            Route("/v1/models", models, methods=["GET"]),
            Route("/healthz", healthz, methods=["GET"]),
        ],
        lifespan=lifespan,
    )


def serve(
    host: str,
    port: int,
    router_url: str,
    key: str,
    threshold: float,
    router_model: str,
    upstream_base: str,
    events: Events,
) -> dict[str, Any]:
    import uvicorn

    gateway = RouterGateway(key, router_url, threshold, upstream_base=upstream_base, router_model=router_model, events=events)

    def started() -> None:
        events.progress("listening", url=f"http://{host}:{port}/v1", port=port, threshold=threshold, router_url=gateway.router_url)

    app = build_app(gateway, on_startup=started)
    server = uvicorn.Server(uvicorn.Config(app, host=host, port=port, log_level="warning", access_log=False, lifespan="on"))
    # uvicorn shuts down gracefully on SIGTERM/SIGINT, restores the previous handlers, then re-raises
    # the signal; no-op handlers here let the command finish with its `done` event.
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: None)
    try:
        server.run()
    except SystemExit:
        server.started = False
    if not server.started:
        raise CommandError(f"could not listen on {host}:{port}")
    return gateway.stats()
