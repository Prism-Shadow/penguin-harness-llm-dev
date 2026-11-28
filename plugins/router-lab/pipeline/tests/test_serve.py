"""`serve` as a real process between a fake router model and a fake upstream gateway."""

from __future__ import annotations

import json
import signal
import socket
import subprocess
import sys
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import httpx
import pytest
from conftest import events_of

from router_lab.prices import cost_cny
from router_lab.prompts import ROUTER_INSTRUCTION

KEY = "sk-serve-test-key-abcdef0123456789"
USAGE = {"prompt_tokens": 100, "completion_tokens": 1000, "prompt_tokens_details": {"cached_tokens": 0}}


def router_reply(path: str, body: Any, headers: dict[str, str]) -> Any:
    text = body["messages"][-1]["content"]
    if "broken" in text:
        return 200, {"choices": [{"message": {"role": "assistant", "content": "n/a"}}]}, {}
    score = "0.9" if "hard" in text else "0.1"
    return 200, {"choices": [{"message": {"role": "assistant", "content": score}}]}, {}


def upstream_reply(path: str, body: Any, headers: dict[str, str]) -> Any:
    if body.get("stream"):
        chunks = [
            {"choices": [{"delta": {"content": "Answer: "}}]},
            {"choices": [{"delta": {"content": "42"}, "finish_reason": "stop"}]},
            {"choices": [], "usage": USAGE},
        ]
        sse = "".join(f"data: {json.dumps(c)}\n\n" for c in chunks) + "data: [DONE]\n\n"
        return 200, sse.encode(), {}
    return 200, {"id": "c1", "model": body["model"], "choices": [{"message": {"role": "assistant", "content": "Answer: 42"}, "finish_reason": "stop"}], "usage": USAGE}, {}


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@pytest.fixture
def gateway(fake_http: Any, tmp_path: Path) -> Iterator[dict[str, Any]]:
    router = fake_http(router_reply)
    upstream = fake_http(upstream_reply)
    key_file = tmp_path / "key"
    key_file.write_text(KEY)
    key_file.chmod(0o600)
    port = free_port()
    cmd = [sys.executable, "-m", "router_lab.cli", "serve", "--port", str(port), "--router-url", router.url + "/v1",
           "--key-file", str(key_file), "--base-url", upstream.url + "/v1", "--threshold", "0.5"]  # fmt: skip
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    client = httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=10)
    for _ in range(100):
        try:
            if client.get("/healthz").status_code == 200:
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    else:
        proc.kill()
        raise AssertionError("gateway did not start: " + proc.stderr.read())
    state = {"client": client, "router": router, "upstream": upstream, "proc": proc}
    yield state
    client.close()
    if proc.poll() is None:
        proc.kill()
        proc.communicate()


def stop(state: dict[str, Any]) -> tuple[int, str, str]:
    proc = state["proc"]
    proc.send_signal(signal.SIGTERM)
    out, err = proc.communicate(timeout=20)
    return proc.returncode, out, err


def ask(client: httpx.Client, question: str, **extra: Any) -> httpx.Response:
    return client.post("/v1/chat/completions", json={"model": "anything", "messages": [{"role": "user", "content": question}], **extra})


def test_routes_by_score_and_reports_cost(gateway: dict[str, Any]) -> None:
    c = gateway["client"]
    hard = ask(c, "a hard question", temperature=0.3)
    easy = ask(c, "an easy question")
    assert hard.status_code == easy.status_code == 200
    assert hard.json()["router"] == {
        "score": 0.9,
        "model": "hy4",
        "threshold": 0.5,
        "cost_cny": round(cost_cny("hy4", 100, 1000), 8),
        "cost_if_hy4_cny": round(cost_cny("hy4", 100, 1000), 8),
    }
    e = easy.json()["router"]
    assert (e["model"], e["score"]) == ("hy4-flash", 0.1)
    assert e["cost_cny"] == round(cost_cny("hy4-flash", 100, 1000), 8)
    assert e["cost_if_hy4_cny"] == round(cost_cny("hy4", 100, 1000), 8)
    assert easy.json()["choices"][0]["message"]["content"] == "Answer: 42"
    assert hard.headers["x-router-model"] == "hy4" and hard.headers["x-router-score"] == "0.9000"
    assert float(easy.headers["x-router-cost-if-hy4-cny"]) == pytest.approx(e["cost_if_hy4_cny"])

    to_router = gateway["router"].requests[0]["body"]
    assert to_router["temperature"] == 0 and to_router["max_tokens"] == 8
    assert to_router["messages"] == [{"role": "user", "content": ROUTER_INSTRUCTION + "\na hard question"}]
    assert "authorization" not in gateway["router"].requests[0]["headers"]
    sent = gateway["upstream"].requests
    assert [r["body"]["model"] for r in sent] == ["hy4", "hy4-flash"]
    assert sent[0]["body"]["temperature"] == 0.3
    assert all(r["headers"]["authorization"] == f"Bearer {KEY}" for r in sent)

    stats = c.get("/v1/router/stats").json()
    assert stats["requests"] == 2 and stats["by_model"] == {"hy4-flash": 1, "hy4": 1}
    assert stats["spend_cny"] == pytest.approx(cost_cny("hy4", 100, 1000) + cost_cny("hy4-flash", 100, 1000), abs=1e-6)
    assert stats["spend_if_all_hy4_cny"] == pytest.approx(2 * cost_cny("hy4", 100, 1000), abs=1e-6)
    assert stats["savings_cny"] > 0

    code, out, err = stop(gateway)
    events = events_of(out)
    assert code == 0 and events[0]["stage"] == "listening" and events[-1]["event"] == "done"
    assert events[-1]["requests"] == 2
    assert KEY not in out + err


def test_a_failing_router_sends_the_request_to_hy4(gateway: dict[str, Any]) -> None:
    r = ask(gateway["client"], "this is broken")
    assert r.status_code == 200
    body = r.json()["router"]
    assert body["model"] == "hy4" and body["score"] is None and "no number" in body["error"]
    assert gateway["client"].get("/v1/router/stats").json()["router_errors"] == 1


def test_streams_pass_through_and_still_count(gateway: dict[str, Any]) -> None:
    c = gateway["client"]
    with c.stream("POST", "/v1/chat/completions", json={"messages": [{"role": "user", "content": "easy one"}], "stream": True}) as r:
        assert r.status_code == 200 and r.headers["x-router-model"] == "hy4-flash"
        text = "".join(r.iter_text())
    assert '"42"' in text and "[DONE]" in text
    assert gateway["upstream"].requests[-1]["body"]["stream_options"] == {"include_usage": True}
    stats = c.get("/v1/router/stats").json()
    assert stats["requests"] == 1 and stats["spend_cny"] == pytest.approx(cost_cny("hy4-flash", 100, 1000), abs=1e-6)


def test_rejects_a_request_without_a_user_message(gateway: dict[str, Any]) -> None:
    r = gateway["client"].post("/v1/chat/completions", json={"messages": [{"role": "system", "content": "hi"}]})
    assert r.status_code == 400 and "user message" in r.json()["error"]["message"]
    assert gateway["upstream"].requests == []


def test_lists_its_model(gateway: dict[str, Any]) -> None:
    assert gateway["client"].get("/v1/models").json()["data"][0]["id"] == "router-lab"
