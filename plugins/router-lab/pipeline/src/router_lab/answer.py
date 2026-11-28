"""`answer`: ask every model in the plan about every candidate, record final answers, usage and cost.

- One line per call in `<run>/answers.jsonl`, appended as each call finishes; a rerun skips the
  (id, model, sample) triples already recorded, so the command resumes after any stop.
- The full response (reasoning included) goes to `<run>/raw/<model>/<id>.s<sample>.json`.
- Before each request the guard reserves its worst case (every prompt token uncached plus the full
  `max_tokens`); when that could cross `--budget-cny` nothing more is sent, the calls in flight
  finish, and the command ends with `error: budget`.
- Both models run in their default mode (thinking on): no reasoning switch is sent.
- `--redo-truncated` re-asks calls cut off at a smaller `max_tokens`; their old lines move to
  `answers.superseded.jsonl` and their spend still counts against the budget.
"""

from __future__ import annotations

import asyncio
import fcntl
import json
import re
import signal
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .budget import Budget
from .client import (
    DEFAULT_BASE_URL,
    Gateway,
    GatewayFatal,
    GatewayRejected,
    GatewayUnavailable,
    KeyFileError,
    read_key,
    resolve_key_file,
)
from .events import CommandError, Events
from .files import AppendLog, read_jsonl, write_json, write_jsonl
from .grade import extract_final_answer, grade
from .plan import parse_plan
from .prices import cost_cny, worst_case_cny
from .prompts import ANSWER_SYSTEM_PROMPT, render_question

TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 4096
MODE = "default (thinking on; no reasoning switch sent)"


@dataclass(frozen=True)
class Job:
    candidate: dict[str, Any]
    model: str
    sample: int


class RetryLog:
    """Counts gateway retries by reason and reports them at most every 30 seconds."""

    def __init__(self, events: Events, every_s: float = 30.0) -> None:
        self.events = events
        self.every_s = every_s
        self.pending: Counter[str] = Counter()
        self.total = 0
        self.last = time.monotonic()

    def record(self, reason: str, delay: float) -> None:
        self.pending[reason] += 1
        self.total += 1
        if time.monotonic() - self.last >= self.every_s:
            self.flush()

    def flush(self) -> None:
        if self.pending:
            self.events.log(f"gateway retries: {dict(self.pending)}", retries=dict(self.pending), retries_total=self.total)
            self.pending.clear()
        self.last = time.monotonic()


def raw_path(run: Path, model: str, cand_id: str, sample: int) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", cand_id)
    return run / "raw" / model / f"{safe}.s{sample}.json"


def estimate_prompt_tokens(messages: list[dict[str, str]]) -> int:
    """A deliberately high estimate (2 characters per token) for the budget reservation."""
    return sum(len(m["content"]) for m in messages) // 2 + 16 * len(messages)


def build_messages(candidate: dict[str, Any]) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": ANSWER_SYSTEM_PROMPT},
        {"role": "user", "content": render_question(candidate)},
    ]


def usage_of(data: dict[str, Any]) -> dict[str, int] | None:
    u = data.get("usage")
    if not isinstance(u, dict) or "prompt_tokens" not in u:
        return None
    prompt_details = u.get("prompt_tokens_details") or {}
    completion_details = u.get("completion_tokens_details") or {}
    return {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "cached_tokens": int(prompt_details.get("cached_tokens") or 0),
        "reasoning_tokens": int(completion_details.get("reasoning_tokens") or 0),
    }


@contextmanager
def run_lock(run: Path) -> Iterator[None]:
    lock_path = run / ".answer.lock"
    with lock_path.open("w") as f:
        try:
            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise CommandError("another answer process is running on this run directory") from None
        try:
            yield
        finally:
            fcntl.flock(f, fcntl.LOCK_UN)


def answer(
    run: Path,
    key_file: str | None,
    budget_cny: float,
    plan_text: str,
    concurrency: int,
    limit: int | None,
    events: Events,
    base_url: str = DEFAULT_BASE_URL,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    redo_truncated: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Any = None,
) -> dict[str, Any]:
    candidates_path = run / "candidates.jsonl"
    if not candidates_path.exists():
        raise CommandError("no candidates.jsonl in the run directory; run collect first", run=str(run))
    if concurrency < 1:
        raise CommandError("--concurrency must be >= 1")
    try:
        plan = parse_plan(plan_text)
    except ValueError as e:
        raise CommandError(str(e)) from None

    candidates = read_jsonl(candidates_path)
    if limit is not None:
        candidates = candidates[: max(0, limit)]
    answers_path = run / "answers.jsonl"

    with run_lock(run):
        recorded = read_jsonl(answers_path)
        if redo_truncated:
            recorded = _supersede_truncated(run, recorded, {c["id"] for c in candidates}, max_tokens, events)
        superseded = read_jsonl(superseded_path(run))
        done = {(r["id"], r["model"], r["sample"]) for r in recorded}
        budget = Budget(budget_cny, sum(r.get("cost_cny", 0.0) for r in [*recorded, *superseded]))
        jobs = [
            Job(c, e.model, s)
            for c in candidates
            for e in plan
            for s in range(e.samples)
            if (c["id"], e.model, s) not in done
        ]
        planned = len(candidates) * sum(e.samples for e in plan)
        write_json(
            run / "answer.json",
            {"plan": plan_text, "temperature": TEMPERATURE, "max_tokens": max_tokens, "mode": MODE, "base_url": base_url},
        )
        if not jobs:
            events.log("every planned call is already recorded")
            return _summary(planned, recorded, [], budget, candidates, plan, failed=0, rejected=0, superseded=len(superseded))
        try:
            key = read_key(resolve_key_file(key_file))
        except KeyFileError as e:
            raise CommandError(str(e)) from None
        retries = RetryLog(events)
        gateway = Gateway(key, base_url=base_url, transport=transport, on_retry=retries.record, **({"sleep": sleep} if sleep else {}))
        state = asyncio.run(
            _run_jobs(run, jobs, gateway, budget, concurrency, max_tokens, events, answers_path, planned, len(recorded))
        )
        retries.flush()
        recorded_now = read_jsonl(answers_path)
        summary = _summary(planned, recorded_now, state["new"], budget, candidates, plan, state["failed"], state["rejected"], len(superseded))
        if state["fatal"]:
            raise CommandError("gateway refused the run", status=state["fatal"].status, detail=state["fatal"].message, **summary)
        if state["budget_stop"]:
            raise CommandError("budget", **summary)
        if state["aborted"]:
            raise CommandError("aborted", **summary)
        if state["failed"]:
            raise CommandError("incomplete: some calls failed after retries; rerun to resume", **summary)
        return summary


def superseded_path(run: Path) -> Path:
    return run / "answers.superseded.jsonl"


def _supersede_truncated(
    run: Path, recorded: list[dict[str, Any]], in_scope: set[str], max_tokens: int, events: Events
) -> list[dict[str, Any]]:
    """Move calls cut off at a smaller max_tokens out of answers.jsonl so they are asked again.

    A call that stopped on its own would not change under a larger cap, so re-asking only the
    truncated ones gives the same data as a run at the larger cap. Their spend still counts.
    """

    def stale(r: dict[str, Any]) -> bool:
        return r.get("finish_reason") == "length" and r.get("max_tokens", DEFAULT_MAX_TOKENS) < max_tokens and r["id"] in in_scope

    moving = [r for r in recorded if stale(r)]
    if not moving:
        return recorded
    already = {json.dumps(r, sort_keys=True) for r in read_jsonl(superseded_path(run))}
    with AppendLog(superseded_path(run)) as log:
        for r in moving:
            if json.dumps(r, sort_keys=True) not in already:
                log.append(r)
    keep = [r for r in recorded if not stale(r)]
    write_jsonl(run / "answers.jsonl", keep)
    events.log(f"re-asking {len(moving)} calls truncated below max_tokens {max_tokens}", superseded=len(moving))
    return keep


def _summary(
    planned: int,
    recorded: list[dict[str, Any]],
    new: list[dict[str, Any]],
    budget: Budget,
    candidates: list[dict[str, Any]],
    plan: list[Any],
    failed: int,
    rejected: int,
    superseded: int = 0,
) -> dict[str, Any]:
    have: dict[str, int] = {}
    wanted = {(e.model, s) for e in plan for s in range(e.samples)}
    for r in recorded:
        if (r["model"], r["sample"]) in wanted:
            have[r["id"]] = have.get(r["id"], 0) + 1
    complete = sum(1 for c in candidates if have.get(c["id"], 0) == len(wanted))
    return {
        "calls_planned": planned,
        "calls_new": len(new),
        "calls_failed": failed,
        "calls_rejected": rejected,
        "items_complete": complete,
        "items_total": len(candidates),
        "spend_cny": round(budget.spent, 6),
        "spend_new_cny": round(sum(r["cost_cny"] for r in new), 6),
        "calls_superseded": superseded,
        "budget_cny": budget.limit,
    }


async def _run_jobs(
    run: Path,
    jobs: list[Job],
    gateway: Gateway,
    budget: Budget,
    concurrency: int,
    max_tokens: int,
    events: Events,
    answers_path: Path,
    planned: int,
    already: int,
) -> dict[str, Any]:
    state: dict[str, Any] = {"new": [], "failed": 0, "rejected": 0, "fatal": None, "budget_stop": False, "aborted": False}
    stop = asyncio.Event()
    loop = asyncio.get_running_loop()

    def on_signal() -> None:
        state["aborted"] = True
        stop.set()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            loop.add_signal_handler(sig, on_signal)
        except (NotImplementedError, RuntimeError, ValueError):
            pass

    sem = asyncio.Semaphore(concurrency)
    last_emit = [0.0]
    log = AppendLog(answers_path)

    def emit_progress(force: bool = False) -> None:
        now = time.monotonic()
        if force or now - last_emit[0] >= 5 or len(state["new"]) % 25 == 0:
            last_emit[0] = now
            events.progress(
                "answer",
                done=already + len(state["new"]),
                total=planned,
                spend_cny=round(budget.spent, 6),
                reserved_cny=round(budget.reserved, 6),
                budget_cny=budget.limit,
            )

    async def worker(job: Job, messages: list[dict[str, str]], reserved: float) -> None:
        body = {"model": job.model, "messages": messages, "temperature": TEMPERATURE, "max_tokens": max_tokens}
        try:
            try:
                result = await gateway.chat(body)
            except GatewayFatal as e:
                budget.release(reserved)
                state["fatal"] = e
                stop.set()
                return
            except GatewayUnavailable as e:
                budget.release(reserved)
                state["failed"] += 1
                events.log(f"call failed, will retry on the next run: {job.candidate['id']} {job.model}#{job.sample}: {e}")
                return
            except GatewayRejected as e:
                budget.release(reserved)
                state["rejected"] += 1
                row = {
                    "id": job.candidate["id"],
                    "model": job.model,
                    "sample": job.sample,
                    "final_answer": None,
                    "correct": False,
                    "usage": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0},
                    "cost_cny": 0.0,
                    "latency_ms": 0,
                    "finish_reason": "error",
                    "error": {"status": e.status, "message": e.message},
                }
                log.append(row)
                state["new"].append(row)
                return
            data = result.data
            usage = usage_of(data)
            if usage is None:
                cost = reserved
                usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0}
                events.log(f"response without usage; charged its worst case: {job.candidate['id']} {job.model}")
            else:
                cost = cost_cny(job.model, usage["prompt_tokens"], usage["completion_tokens"], usage["cached_tokens"])
            budget.settle(reserved, cost)
            choice = data["choices"][0]
            content = (choice.get("message") or {}).get("content")
            final = extract_final_answer(content)
            g = grade(job.candidate, final)
            path = raw_path(run, job.model, job.candidate["id"], job.sample)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, {"request": {k: v for k, v in body.items() if k != "messages"}, "response": data})
            row = {
                "id": job.candidate["id"],
                "model": job.model,
                "sample": job.sample,
                "final_answer": final,
                "correct": g.correct,
                "usage": usage,
                "cost_cny": round(cost, 8),
                "latency_ms": result.latency_ms,
                "finish_reason": choice.get("finish_reason"),
                "attempts": result.attempts,
                "max_tokens": max_tokens,
            }
            log.append(row)
            state["new"].append(row)
            emit_progress()
        finally:
            sem.release()

    tasks: list[asyncio.Task[None]] = []
    try:
        for job in jobs:
            await sem.acquire()
            if stop.is_set():
                sem.release()
                break
            messages = build_messages(job.candidate)
            worst = worst_case_cny(job.model, estimate_prompt_tokens(messages), max_tokens)
            if not budget.try_reserve(worst):
                sem.release()
                state["budget_stop"] = True
                events.log(
                    f"budget: stopping before a call that could cross CNY {budget.limit} "
                    f"(spent {budget.spent:.4f}, in flight {budget.reserved:.4f}, next worst case {worst:.4f})"
                )
                break
            tasks.append(asyncio.create_task(worker(job, messages, worst)))
        if tasks:
            await asyncio.gather(*tasks)
    finally:
        log.close()
        await gateway.aclose()
    emit_progress(force=True)
    return state
