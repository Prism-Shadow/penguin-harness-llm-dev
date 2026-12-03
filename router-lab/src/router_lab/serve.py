"""`serve`: an OpenAI-compatible gateway that routes each request to the cheap or the strong tier.

- `POST /v1/chat/completions` scores the last user message with the router model (a LlamaFactory
  OpenAI-compatible API, called at temperature 0 with max_tokens 8), sends the request to the
  strong tier when `score > threshold` and to the cheap tier otherwise, and returns the upstream
  answer. A tier is a `[provider/]model[@effort]` spec that must match the labeled data (default
  `tokendance/hy4-flash@none`, thinking off, and `tokendance/hy4`, its default thinking mode): the
  requested `model` and any reasoning fields are replaced by the chosen tier's.
- A non-streamed body gains `router: {score, tier, model, mode, threshold, cost_cny,
  cost_if_strong_cny}`; every response carries the same facts as `x-router-*` headers (a stream has
  headers only, since its cost is known only at the end).
- If the router fails or returns no number, the request goes to the strong tier (accuracy first)
  and `router.error` says why.
- Each tier is priced from its own table (list prices). `cost_if_strong_cny` for a cheap-tier answer
  prices the same tokens at the strong tier's rates: a lower bound when the strong tier thinks and
  the cheap one does not. `--strong-cost-ratio` scales it, for tiers that share one price table.
- `GET /v1/router/stats` returns cumulative requests, spend, and what all-strong would have cost.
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

from .events import CommandError, Events
from .plan import CHEAP, DEFAULT_CHEAP_SPEC, DEFAULT_STRONG_SPEC, STRONG, ModelSpec, parse_spec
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


def _usage_tokens(usage: dict[str, Any]) -> tuple[int, int, int]:
    prompt = int(usage.get("prompt_tokens") or 0)
    completion = int(usage.get("completion_tokens") or 0)
    cached = (usage.get("prompt_tokens_details") or {}).get("cached_tokens")
    if cached is None:
        cached = usage.get("prompt_cache_hit_tokens")
    return prompt, completion, int(cached or 0)


class RouterGateway:
    def __init__(
        self,
        keys: dict[str, str],
        base_urls: dict[str, str],
        router_url: str,
        threshold: float,
        router_model: str = "router",
        events: Events | None = None,
        router_transport: httpx.AsyncBaseTransport | None = None,
        upstream_transport: httpx.AsyncBaseTransport | None = None,
        cheap: ModelSpec | None = None,
        strong: ModelSpec | None = None,
        strong_cost_ratio: float = 1.0,
    ) -> None:
        self.tiers = {CHEAP: cheap or parse_spec(DEFAULT_CHEAP_SPEC), STRONG: strong or parse_spec(DEFAULT_STRONG_SPEC)}
        self.threshold = threshold
        self.strong_cost_ratio = strong_cost_ratio
        self.router_url = chat_url(router_url)
        self.router_model = router_model
        self.events = events
        self._router = httpx.AsyncClient(timeout=httpx.Timeout(60.0, connect=10.0), trust_env=False, transport=router_transport)
        self._upstream = {
            p: httpx.AsyncClient(
                base_url=base_urls[p].rstrip("/"),
                headers={"Authorization": f"Bearer {keys[p]}"},
                timeout=httpx.Timeout(900.0, connect=30.0),
                transport=upstream_transport,
            )
            for p in {t.provider for t in self.tiers.values()}
        }
        self.started_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        self.requests = 0
        self.by_tier = {CHEAP: 0, STRONG: 0}
        self.router_errors = 0
        self.upstream_errors = 0
        self.spend = 0.0
        self.spend_if_strong = 0.0

    async def aclose(self) -> None:
        await self._router.aclose()
        for c in self._upstream.values():
            await c.aclose()

    def tier_specs(self) -> dict[str, str]:
        return {name: f"{t.provider}/{t.spec}" for name, t in self.tiers.items()}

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
        saved = self.spend_if_strong - self.spend
        return {
            "started_at": self.started_at,
            "threshold": self.threshold,
            "tiers": self.tier_specs(),
            "strong_cost_ratio": self.strong_cost_ratio,
            "requests": self.requests,
            "by_tier": dict(self.by_tier),
            "router_errors": self.router_errors,
            "upstream_errors": self.upstream_errors,
            "spend_cny": round(self.spend, 6),
            "spend_if_all_strong_cny": round(self.spend_if_strong, 6),
            "savings_cny": round(saved, 6),
            "savings_pct": round(100 * saved / self.spend_if_strong, 2) if self.spend_if_strong else None,
        }

    def _account(self, tier: str, usage: dict[str, Any] | None) -> tuple[float, float]:
        if not isinstance(usage, dict):
            return 0.0, 0.0
        spec = self.tiers[tier]
        tokens = _usage_tokens(usage)
        cost = cost_cny(spec.model, *tokens)
        if tier == STRONG:
            if_strong = cost
        else:
            if_strong = cost_cny(self.tiers[STRONG].model, *tokens) * self.strong_cost_ratio
        self.spend += cost
        self.spend_if_strong += if_strong
        return cost, if_strong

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
        tier = STRONG if score is None or score > self.threshold else CHEAP
        spec = self.tiers[tier]
        self.requests += 1
        self.by_tier[tier] += 1
        upstream_body = spec.apply(body)
        client = self._upstream[spec.provider]
        headers = {
            "x-router-score": "" if score is None else f"{score:.4f}",
            "x-router-tier": tier,
            "x-router-model": spec.model,
            "x-router-mode": spec.mode,
            "x-router-threshold": f"{self.threshold:g}",
            "x-router-latency-ms": str(router_ms),
        }
        if router_error:
            headers["x-router-error"] = router_error
        if body.get("stream"):
            return await self._stream(client, upstream_body, tier, score, headers)
        t0 = time.monotonic()
        try:
            resp = await client.post("/chat/completions", json=upstream_body)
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
        cost, if_strong = self._account(tier, data.get("usage"))
        headers["x-router-cost-cny"] = f"{cost:.8f}"
        headers["x-router-cost-if-strong-cny"] = f"{if_strong:.8f}"
        router: dict[str, Any] = {
            "score": score,
            "tier": tier,
            "model": spec.model,
            "mode": spec.mode,
            "threshold": self.threshold,
            "cost_cny": round(cost, 8),
            "cost_if_strong_cny": round(if_strong, 8),
        }
        if router_error:
            router["error"] = router_error
        data["router"] = router
        if self.events:
            self.events.log(
                "request",
                tier=tier,
                mode=spec.mode,
                score=score,
                cost_cny=round(cost, 8),
                cost_if_strong_cny=round(if_strong, 8),
                router_ms=router_ms,
                upstream_ms=upstream_ms,
            )
        return JSONResponse(data, headers=headers)

    async def _stream(
        self, client: httpx.AsyncClient, body: dict[str, Any], tier: str, score: float | None, headers: dict[str, str]
    ) -> Response:
        body = {**body, "stream_options": {**(body.get("stream_options") or {}), "include_usage": True}}
        req = client.build_request("POST", "/chat/completions", json=body)
        try:
            resp = await client.send(req, stream=True)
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
                cost, if_strong = self._account(tier, usage)
                if self.events:
                    self.events.log("request", tier=tier, score=score, cost_cny=round(cost, 8), cost_if_strong_cny=round(if_strong, 8), stream=True)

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
        return JSONResponse({"ok": True, "threshold": gateway.threshold, "router_url": gateway.router_url, "tiers": gateway.tier_specs()})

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


def serve(host: str, port: int, gateway: RouterGateway, events: Events) -> dict[str, Any]:
    import uvicorn

    def started() -> None:
        events.progress(
            "listening",
            url=f"http://{host}:{port}/v1",
            port=port,
            threshold=gateway.threshold,
            router_url=gateway.router_url,
            tiers=gateway.tier_specs(),
        )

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
