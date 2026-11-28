"""Replay test questions live through the deployed gateway and grade the answers.

Run inside the pipeline's environment (`uv run --project <pipeline> python tools/replay.py ...`): it
uses the pipeline's own prompt, answer extraction and graders, so a replayed answer is graded
exactly as the labeling answers were. It speaks the pipeline's event protocol: JSON lines on
stdout (`progress`, then one `done` or `error`), human text on stderr, exit 0 only on `done`.

It stops before the request whose worst case would cross `--budget-cny`, and reports what it
spent, what the same requests would have cost on hy4, and the accuracy of the routed answers next
to the recorded all-hy4 and all-flash accuracy of the same questions.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path
from typing import Any

import httpx

from router_lab.events import Events
from router_lab.grade import extract_final_answer, grade
from router_lab.plan import STRONG
from router_lab.prices import worst_case_cny
from router_lab.prompts import ANSWER_SYSTEM_PROMPT, render_question

MAX_TOKENS = 4096


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    return rows


def pick(run: Path, n: int, seed: int) -> list[tuple[dict[str, Any], dict[str, Any]]]:
    candidates = {c["id"]: c for c in read_jsonl(run / "candidates.jsonl")}
    outcomes = [o for o in read_jsonl(run / "outcomes_test.jsonl") if o["id"] in candidates]
    rng = random.Random(f"{seed}|replay")
    rng.shuffle(outcomes)
    return [(candidates[o["id"]], o) for o in outcomes[:n]]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="replay")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--gateway", required=True, help="the gateway's base URL, e.g. http://127.0.0.1:18600")
    p.add_argument("--n", type=int, default=10)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--budget-cny", type=float, required=True)
    args = p.parse_args(argv)
    events = Events("replay")

    items = pick(args.run, args.n, args.seed)
    if not items:
        events.error("no test questions with their text: the run needs candidates.jsonl and outcomes_test.jsonl")
        return 1
    url = args.gateway.rstrip("/") + "/v1/chat/completions"
    spent = if_hy4 = 0.0
    correct = recorded_hy4 = recorded_flash = done = to_hy4 = 0
    stopped = None
    with httpx.Client(timeout=httpx.Timeout(600.0, connect=10.0), trust_env=False) as client:
        for i, (candidate, outcome) in enumerate(items):
            question = render_question(candidate)
            # The worst case of this request, priced on hy4: stop rather than cross the budget.
            worst = worst_case_cny(STRONG, len(question) + len(ANSWER_SYSTEM_PROMPT), MAX_TOKENS)
            if spent + worst > args.budget_cny:
                stopped = "budget"
                events.log(f"stopping before question {i + 1}: its worst case would cross the budget")
                break
            body = {
                "model": "router-lab",
                "messages": [
                    {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
                    {"role": "user", "content": question},
                ],
                "max_tokens": MAX_TOKENS,
                "temperature": 0.7,
            }
            t0 = time.monotonic()
            try:
                resp = client.post(url, json=body)
            except httpx.HTTPError as e:
                events.error(f"the gateway did not answer: {type(e).__name__}", done=done, spent_cny=round(spent, 6), if_hy4_cny=round(if_hy4, 6), requests=done)
                return 1
            if resp.status_code != 200:
                events.error(f"the gateway answered HTTP {resp.status_code}", done=done, spent_cny=round(spent, 6), if_hy4_cny=round(if_hy4, 6), requests=done)
                return 1
            data = resp.json()
            router = data.get("router") or {}
            content = ((data.get("choices") or [{}])[0].get("message") or {}).get("content")
            ok = grade(candidate, extract_final_answer(content)).correct
            done += 1
            correct += 1 if ok else 0
            recorded_hy4 += 1 if outcome["hy4"]["correct"] else 0
            recorded_flash += 1 if outcome["flash"]["correct"] else 0
            to_hy4 += 1 if router.get("model") == STRONG else 0
            spent += float(router.get("cost_cny") or 0.0)
            if_hy4 += float(router.get("cost_if_hy4_cny") or 0.0)
            events.progress(
                "replay",
                done=done,
                total=len(items),
                correct=correct,
                accuracy=round(correct / done, 4),
                spent_cny=round(spent, 6),
                if_hy4_cny=round(if_hy4, 6),
                requests=done,
                last={"id": candidate["id"], "model": router.get("model"), "score": router.get("score"), "correct": ok, "latency_ms": int((time.monotonic() - t0) * 1000)},
            )
    if done == 0:
        events.error("the live-test budget does not cover one request", spent_cny=0.0, if_hy4_cny=0.0, requests=0)
        return 1
    saved = if_hy4 - spent
    events.done(
        n=done,
        requested=len(items),
        stopped=stopped,
        accuracy=round(correct / done, 4),
        recorded_hy4_accuracy=round(recorded_hy4 / done, 4),
        recorded_flash_accuracy=round(recorded_flash / done, 4),
        hy4_share=round(to_hy4 / done, 4),
        spent_cny=round(spent, 6),
        if_hy4_cny=round(if_hy4, 6),
        savings_cny=round(saved, 6),
        savings_pct=round(100 * saved / if_hy4, 2) if if_hy4 else None,
        requests=done,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
