"""Replay test questions live through the deployed gateway and grade the answers.

Run inside the pipeline's environment (`uv run --project <pipeline> python tools/replay.py ...`): it
uses the pipeline's own prompt, answer extraction and graders, so a replayed answer is graded
exactly as the labeling answers were, and it sends the request the labeling sent (the run's
`answer.json` sampling settings when present). The gateway picks the tier and its model and
reasoning effort. It speaks the pipeline's event protocol: JSON lines on stdout (`progress`,
then one `done` or `error`), human text on stderr, exit 0 only on `done`.

It stops before the request whose worst case — priced at `--price-in` / `--price-out`, the strong
tier's list price — would cross `--budget-cny`, and reports what it spent, what the same requests
would have cost on the strong tier, the reasoning tokens spent, and the accuracy of the routed
answers next to the recorded accuracy of each tier on the same questions.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
import uuid
from pathlib import Path
from typing import Any

import httpx

from router_lab.events import Events
from router_lab.grade import extract_final_answer, grade
from router_lab.prompts import ANSWER_SYSTEM_PROMPT, render_question



# Longer than the gateway's own upstream timeout (900 s), so the gateway always answers first and
# says what happened upstream.
REQUEST_TIMEOUT_S = 960.0
MAX_FAILED = 3


def diagnose(status: int | None, body: Any, error: str | None = None) -> dict[str, Any]:
    """Who failed a request, from the gateway's answer: the upstream provider (the gateway says so,
    or passes the provider's own error status through) or the gateway itself."""
    if status is None:
        # The gateway did not answer within a minute past its own upstream timeout, or not at all.
        return {"gateway_status": None, "upstream_status": None, "fault": "gateway", "message": error or "no answer"}
    err = body.get("error") if isinstance(body, dict) else None
    message = err.get("message") if isinstance(err, dict) else None
    if isinstance(err, dict) and err.get("type") == "router_lab_error":
        text = str(message or "")
        if text.startswith("upstream unreachable: "):
            return {"gateway_status": status, "upstream_status": f"no response ({text.split(': ', 1)[1]})", "fault": "upstream", "message": text}
        if text.startswith("upstream returned HTTP "):
            code = text.split("HTTP ", 1)[1].split()[0]
            return {"gateway_status": status, "upstream_status": int(code) if code.isdigit() else code, "fault": "upstream", "message": text}
        return {"gateway_status": status, "upstream_status": None, "fault": "gateway", "message": text}
    # Anything else is the provider's own error, passed through with its status.
    found = {k: v for k, v in (err or {}).items() if k in ("code", "type", "request_id")} if isinstance(err, dict) else {}
    upstream_id = body.get("id") if isinstance(body, dict) else None
    return {
        "gateway_status": status,
        "upstream_status": status,
        "fault": "upstream",
        "message": message,
        **({"upstream_request_id": upstream_id} if upstream_id else {}),
        **found,
    }

def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def sampling(run: Path) -> tuple[float | None, int]:
    """The labeling's temperature and max_tokens, from the run's answer.json when it has one."""
    try:
        info = json.loads((run / "answer.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0.7, 16384
    temperature = info.get("temperature", 0.7)
    max_tokens = int(info.get("max_tokens", 16384))
    return (float(temperature) if temperature is not None else None), max_tokens


def tier_outcome(outcome: dict[str, Any], *names: str) -> dict[str, Any]:
    for name in names:
        if isinstance(outcome.get(name), dict):
            return outcome[name]
    return {}


def is_strong(router: dict[str, Any], strong_spec: str) -> bool:
    if router.get("tier") in ("strong", "cheap", "flash"):
        return router["tier"] == "strong"
    if router.get("spec") == strong_spec or router.get("model") == strong_spec:
        return True
    score, threshold = router.get("score"), router.get("threshold")
    if score is None:
        return True  # the gateway sends a question the router could not score to the strong tier
    return threshold is not None and score > threshold


def pick(run: Path, n: int, seed: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    candidates = {c["id"]: c for c in read_jsonl(run / "candidates.jsonl")}
    outcomes = [o for o in read_jsonl(run / "outcomes_test.jsonl") if o["id"] in candidates]
    random.Random(f"{seed}|replay").shuffle(outcomes)
    return [(candidates[o["id"]], o) for o in outcomes[:n]]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="replay")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--gateway", required=True, help="the gateway's base URL, e.g. http://127.0.0.1:18600")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget-cny", type=float, required=True)
    p.add_argument("--price-in", type=float, required=True, help="CNY per million input tokens, strong tier")
    p.add_argument("--price-out", type=float, required=True, help="CNY per million output tokens, strong tier")
    p.add_argument("--strong-spec", default="", help="the strong tier as model@effort")
    args = p.parse_args(argv)
    events = Events("replay")

    items = pick(args.run, args.n, args.seed)
    if not items:
        events.error("no test questions with their text: the run needs candidates.jsonl and outcomes_test.jsonl")
        return 1
    temperature, max_tokens = sampling(args.run)
    url = args.gateway.rstrip("/") + "/v1/chat/completions"
    spent = if_strong = 0.0
    correct = rec_strong = rec_cheap = done = to_strong = reasoning = 0
    failed: list[dict[str, Any]] = []
    stopped = None

    def totals() -> dict[str, Any]:
        return {"done": done, "failed": len(failed), "spent_cny": round(spent, 6), "if_strong_cny": round(if_strong, 6), "requests": done, "reasoning_tokens": reasoning}

    # A question the gateway does not answer (a hung or failed upstream call) is counted, logged
    # with its request id, the upstream status and whose fault it was, and skipped; the replay
    # gives up after MAX_FAILED of them.
    with httpx.Client(timeout=httpx.Timeout(REQUEST_TIMEOUT_S, connect=10.0), trust_env=False) as client:
        for i, (candidate, outcome) in enumerate(items):
            question = render_question(candidate)
            # A character is at least a token's worth of input, so this bounds the request from above.
            worst = ((len(question) + len(ANSWER_SYSTEM_PROMPT)) * args.price_in + max_tokens * args.price_out) / 1e6
            if spent + worst > args.budget_cny:
                stopped = "budget"
                events.log(f"stopping before question {i + 1}: its worst case would cross the budget")
                break
            body: dict[str, Any] = {
                "model": "router-lab",
                "messages": [
                    {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                "max_tokens": max_tokens,
            }
            if temperature is not None:
                body["temperature"] = temperature
            t0 = time.monotonic()
            request_id = f"replay-{uuid.uuid4().hex[:16]}"
            resp = None
            try:
                resp = client.post(url, json=body, headers={"x-request-id": request_id})
                problem = None if resp.status_code == 200 else f"the gateway answered HTTP {resp.status_code}"
            except httpx.HTTPError as e:
                problem = f"the gateway did not answer: {type(e).__name__}"
            if problem is not None:
                try:
                    answer = resp.json() if resp is not None else None
                except ValueError:
                    answer = None
                why = diagnose(resp.status_code if resp is not None else None, answer, problem)
                entry = {
                    "id": candidate["id"],
                    "request_id": request_id,
                    "error": problem,
                    "tier": resp.headers.get("x-router-tier") if resp is not None else None,
                    "elapsed_s": round(time.monotonic() - t0, 1),
                    **why,
                }
                failed.append(entry)
                events.log(
                    f"question {i + 1} ({candidate['id']}) skipped: request {request_id}, gateway status {why['gateway_status']}, "
                    f"upstream status {why['upstream_status']}, fault: {why['fault']} ({why.get('message')})"
                )
                if len(failed) >= MAX_FAILED:
                    stopped = "failures"
                    break
                continue
            data = resp.json()
            router = data.get("router") or {}
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
            ok = grade(candidate, extract_final_answer(content)).correct
            usage = data.get("usage") or {}
            done += 1
            correct += 1 if ok else 0
            rec_strong += 1 if tier_outcome(outcome, "strong", "high", "hy4").get("correct") else 0
            rec_cheap += 1 if tier_outcome(outcome, "cheap", "low", "flash").get("correct") else 0
            strong = is_strong(router, args.strong_spec)
            to_strong += 1 if strong else 0
            reasoning += int(((usage.get("completion_tokens_details") or {}).get("reasoning_tokens")) or 0)
            spent += float(router.get("cost_cny") or 0.0)
            if_strong += float(router.get("cost_if_strong_cny") or router.get("cost_if_hy4_cny") or 0.0)
            events.progress(
                "replay",
                total=len(items),
                correct=correct,
                accuracy=round(correct / done, 4),
                last={
                    "id": candidate["id"],
                    "request_id": request_id,
                    "upstream_id": data.get("id"),
                    "tier": "strong" if strong else "cheap",
                    "score": router.get("score"),
                    "correct": ok,
                    "latency_ms": int((time.monotonic() - t0) * 1000),
                },
                **totals(),
            )
    if done == 0:
        reason = failed[-1]["error"] if failed else "the live-test budget does not cover one request"
        events.error(reason, failures=failed, **totals())
        return 1
    saved = if_strong - spent
    events.done(
        n=done,
        requested=len(items),
        stopped=stopped,
        accuracy=round(correct / done, 4),
        recorded_strong_accuracy=round(rec_strong / done, 4),
        recorded_cheap_accuracy=round(rec_cheap / done, 4),
        strong_share=round(to_strong / done, 4),
        savings_cny=round(saved, 6),
        savings_pct=round(100 * saved / if_strong, 2) if if_strong else None,
        failures=failed,
        **totals(),
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
