"""`answer`: ask every tier in the plan about every candidate; record final answers, usage and cost.

- One line per call in `<run>/answers.jsonl`, appended as each call finishes; a rerun skips the
  (provider, model, mode, sample) keys already recorded, so the command resumes after any stop.
- A plan entry is `[provider/]model[@effort]:samples`, the cheap tier first: e.g.
  `hy4-flash@none:3,hy4:1`. Every row records `provider`, `model`, `mode`.
- Rows of a (provider, model, mode) the plan does not use move to `answers.archived.jsonl`: kept as
  evidence, never labeled. When a later plan uses that key again, archived rows that are still valid
  under the current `max_tokens` move back, marked `restored_from`.
- Each row records the `tariff` in force when the call was sent, `cost_paid_cny` at that tariff, and
  `cost_cny` at the list (peak) price. The budget counts paid spend of the plan's providers
  (archived and superseded calls included); reports use list prices.
- Before each request the guard reserves its worst case at the list price (no cache hits, the full
  `max_tokens`); when that could cross `--budget-cny` nothing more is sent, the calls in flight
  finish, and the command ends with `error: budget`.
- `--redo-truncated` re-asks calls cut off at a smaller `max_tokens`; their old lines move to
  `answers.superseded.jsonl` and their spend still counts.
- The full response (reasoning included) goes to `<run>/raw/<model>[@<mode>]/<id>.s<sample>.json`.
"""

from __future__ import annotations

import asyncio
import fcntl
import re
import signal
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from .budget import Budget
from .client import Gateway, GatewayFatal, GatewayRejected, GatewayUnavailable, KeyFileError, read_key
from .events import CommandError, Events
from .files import AppendLog, read_jsonl, write_json, write_jsonl
from .grade import extract_final_answer, grade
from .plan import DEFAULT_MODE, ModelSpec, PlanEntry, parse_plan, row_key, row_mode, row_provider
from .prices import cost_cny, tariff_at, worst_case_cny
from .prompts import ANSWER_SYSTEM_PROMPT, render_question
from .providers import base_url_for, key_file_for, per_provider

TEMPERATURE = 0.7
DEFAULT_MAX_TOKENS = 16384
LEGACY_MAX_TOKENS = 4096  # rows written before max_tokens was recorded
ZERO_USAGE = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0}
TIER_NAMES = ("cheap", "strong")


@dataclass(frozen=True)
class Job:
    candidate: dict[str, Any]
    spec: ModelSpec
    sample: int


def call_key(row: dict[str, Any]) -> tuple[Any, ...]:
    return (row["id"], *row_key(row), row["sample"])


def paid_cost(row: dict[str, Any]) -> float:
    """What a recorded call cost when it ran; rows from before tariffs were flat-priced."""
    return float(row.get("cost_paid_cny", row.get("cost_cny", 0.0)))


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


def raw_path(run: Path, spec: ModelSpec, cand_id: str, sample: int) -> Path:
    safe = re.sub(r"[^A-Za-z0-9._-]", "_", cand_id)
    folder = spec.model if spec.mode == DEFAULT_MODE else f"{spec.model}@{spec.mode}"
    return run / "raw" / folder / f"{safe}.s{sample}.json"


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
    cached = prompt_details.get("cached_tokens")
    if cached is None:
        cached = u.get("prompt_cache_hit_tokens")  # DeepSeek's own field
    return {
        "prompt_tokens": int(u.get("prompt_tokens") or 0),
        "completion_tokens": int(u.get("completion_tokens") or 0),
        "cached_tokens": int(cached or 0),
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


def superseded_path(run: Path) -> Path:
    return run / "answers.superseded.jsonl"


def archived_path(run: Path) -> Path:
    return run / "answers.archived.jsonl"


def answer_settings(plan: list[PlanEntry], max_tokens: int, base_urls: dict[str, str]) -> dict[str, Any]:
    names = [*TIER_NAMES, *(f"tier{i}" for i in range(len(TIER_NAMES), len(plan)))]
    return {
        "plan": ",".join(f"{e.spec.provider}/{e.spec.spec}:{e.samples}" for e in plan),
        "tiers": [
            {
                "tier": name,
                "provider": e.provider,
                "model": e.model,
                "mode": e.mode,
                "reasoning_effort": e.spec.reasoning_effort,
                "samples": e.samples,
                "base_url": base_urls[e.provider],
            }
            for name, e in zip(names, plan, strict=False)
        ],
        "temperature": TEMPERATURE,
        "max_tokens": max_tokens,
    }


def answer(
    run: Path,
    key_files: list[str] | None,
    budget_cny: float,
    plan_text: str,
    concurrency: int,
    limit: int | None,
    events: Events,
    base_urls: list[str] | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    redo_truncated: bool = False,
    transport: httpx.AsyncBaseTransport | None = None,
    sleep: Any = None,
    now: Any = None,
) -> dict[str, Any]:
    candidates_path = run / "candidates.jsonl"
    if not candidates_path.exists():
        raise CommandError("no candidates.jsonl in the run directory; run collect first", run=str(run))
    if concurrency < 1:
        raise CommandError("--concurrency must be >= 1")
    try:
        plan = parse_plan(plan_text)
        providers = {e.provider for e in plan}
        keys_given = per_provider(key_files, providers, "--key-file")
        urls_given = per_provider(base_urls, providers, "--base-url")
        urls = {p: base_url_for(p, urls_given) for p in providers}
    except ValueError as e:
        raise CommandError(str(e)) from None
    clock = now or (lambda: datetime.now(timezone.utc))

    candidates = read_jsonl(candidates_path)
    if limit is not None:
        candidates = candidates[: max(0, limit)]
    answers_path = run / "answers.jsonl"

    with run_lock(run):
        recorded = _archive_other_tiers(run, read_jsonl(answers_path), plan, events)
        recorded = _restore_archived(run, recorded, plan, max_tokens, events)
        if redo_truncated:
            recorded = _supersede_truncated(run, recorded, {c["id"] for c in candidates}, max_tokens, events)
        superseded = read_jsonl(superseded_path(run))
        extra = [*superseded, *read_jsonl(archived_path(run))]
        done = {call_key(r) for r in recorded}
        spent = sum(paid_cost(r) for r in [*recorded, *extra] if row_provider(r) in providers)
        budget = Budget(budget_cny, spent)
        jobs = [
            Job(c, e.spec, s)
            for c in candidates
            for e in plan
            for s in range(e.samples)
            if (c["id"], *e.spec.key, s) not in done
        ]
        planned = len(candidates) * sum(e.samples for e in plan)
        write_json(run / "answer.json", answer_settings(plan, max_tokens, urls))
        if not jobs:
            events.log("every planned call is already recorded")
            return _summary(planned, recorded, [], budget, candidates, plan, 0, 0, len(superseded))
        gateways: dict[str, Gateway] = {}
        retries = RetryLog(events)
        for p in sorted(providers):
            path = key_file_for(p, keys_given)
            if not path:
                raise CommandError(f"no key file for provider {p!r}: pass --key-file {p}=PATH or set its environment variable")
            try:
                key = read_key(Path(path).expanduser())
            except KeyFileError as e:
                raise CommandError(str(e)) from None
            gateways[p] = Gateway(key, base_url=urls[p], transport=transport, on_retry=retries.record, **({"sleep": sleep} if sleep else {}))
        state = asyncio.run(
            _run_jobs(run, jobs, gateways, budget, concurrency, max_tokens, events, answers_path, planned, len(recorded), clock)
        )
        retries.flush()
        summary = _summary(
            planned, read_jsonl(answers_path), state["new"], budget, candidates, plan, state["failed"], state["rejected"], len(superseded)
        )
        if state["fatal"]:
            raise CommandError("gateway refused the run", status=state["fatal"].status, detail=state["fatal"].message, **summary)
        if state["budget_stop"]:
            raise CommandError("budget", **summary)
        if state["aborted"]:
            raise CommandError("aborted", **summary)
        if state["failed"]:
            raise CommandError("incomplete: some calls failed after retries; rerun to resume", **summary)
        return summary


def _archive_other_tiers(run: Path, recorded: list[dict[str, Any]], plan: list[PlanEntry], events: Events) -> list[dict[str, Any]]:
    """Move rows of (provider, model, mode) keys the plan does not use out of answers.jsonl."""
    wanted = {e.spec.key for e in plan}
    moving = [r for r in recorded if row_key(r) not in wanted]
    if not moving:
        return recorded
    with AppendLog(archived_path(run)) as log:
        for r in moving:
            log.append({**r, "provider": row_provider(r), "mode": row_mode(r)})
    keep = [r for r in recorded if row_key(r) in wanted]
    write_jsonl(run / "answers.jsonl", keep)
    keys = sorted({"/".join(row_key(r)) for r in moving})
    events.log(f"archived {len(moving)} calls of {keys} to answers.archived.jsonl; the plan does not use them", archived=len(moving))
    return keep


def _restorable(row: dict[str, Any], max_tokens: int) -> bool:
    """Whether an archived call is what a call at `max_tokens` would have recorded."""
    if row.get("finish_reason") == "error":
        return False
    if row.get("finish_reason") == "length":
        return row.get("max_tokens", LEGACY_MAX_TOKENS) == max_tokens
    return int((row.get("usage") or {}).get("completion_tokens") or 0) <= max_tokens


def _restore_archived(
    run: Path, recorded: list[dict[str, Any]], plan: list[PlanEntry], max_tokens: int, events: Events
) -> list[dict[str, Any]]:
    """Move archived calls of the plan's tiers back into answers.jsonl, keeping their provenance."""
    archived = read_jsonl(archived_path(run))
    if not archived:
        return recorded
    wanted = {e.spec.key: e.samples for e in plan}
    have = {call_key(r) for r in recorded}
    back: list[dict[str, Any]] = []
    stay: list[dict[str, Any]] = []
    for r in archived:
        key = row_key(r)
        if key in wanted and r["sample"] < wanted[key] and call_key(r) not in have and _restorable(r, max_tokens):
            have.add(call_key(r))
            back.append({**r, "restored_from": "answers.archived.jsonl"})
        else:
            stay.append(r)
    if not back:
        return recorded
    with AppendLog(run / "answers.jsonl") as log:
        for r in back:
            log.append(r)
    write_jsonl(archived_path(run), stay)
    keys = sorted({"/".join(row_key(r)) for r in back})
    events.log(f"restored {len(back)} archived calls of {keys}; they match the plan and max_tokens {max_tokens}", restored=len(back))
    return [*recorded, *back]


def _supersede_truncated(
    run: Path, recorded: list[dict[str, Any]], in_scope: set[str], max_tokens: int, events: Events
) -> list[dict[str, Any]]:
    """Move calls cut off at a smaller max_tokens out of answers.jsonl so they are asked again.

    A call that stopped on its own would not change under a larger cap, so re-asking only the
    truncated ones gives the same data as a run at the larger cap. Their spend still counts.
    """

    def stale(r: dict[str, Any]) -> bool:
        return r.get("finish_reason") == "length" and r.get("max_tokens", LEGACY_MAX_TOKENS) < max_tokens and r["id"] in in_scope

    moving = [r for r in recorded if stale(r)]
    if not moving:
        return recorded
    with AppendLog(superseded_path(run)) as log:
        for r in moving:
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
    plan: list[PlanEntry],
    failed: int,
    rejected: int,
    superseded: int,
) -> dict[str, Any]:
    wanted = {(*e.spec.key, s) for e in plan for s in range(e.samples)}
    have: Counter[str] = Counter(r["id"] for r in recorded if (*row_key(r), r["sample"]) in wanted)
    return {
        "calls_planned": planned,
        "calls_new": len(new),
        "calls_failed": failed,
        "calls_rejected": rejected,
        "calls_superseded": superseded,
        "items_complete": sum(1 for c in candidates if have[c["id"]] == len(wanted)),
        "items_total": len(candidates),
        "spend_cny": round(budget.spent, 6),
        "spend_new_cny": round(sum(paid_cost(r) for r in new), 6),
        "spend_new_list_cny": round(sum(r["cost_cny"] for r in new), 6),
        "budget_cny": budget.limit,
    }


async def _run_jobs(
    run: Path,
    jobs: list[Job],
    gateways: dict[str, Gateway],
    budget: Budget,
    concurrency: int,
    max_tokens: int,
    events: Events,
    answers_path: Path,
    planned: int,
    already: int,
    clock: Any,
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

    def base_row(job: Job, tariff: str) -> dict[str, Any]:
        return {
            "id": job.candidate["id"],
            "provider": job.spec.provider,
            "model": job.spec.model,
            "mode": job.spec.mode,
            "sample": job.sample,
            "tariff": tariff,
        }

    async def worker(job: Job, messages: list[dict[str, str]], reserved: float) -> None:
        body = job.spec.apply({"messages": messages, "temperature": TEMPERATURE, "max_tokens": max_tokens})
        tariff = tariff_at(job.spec.model, clock())
        try:
            try:
                result = await gateways[job.spec.provider].chat(body)
            except GatewayFatal as e:
                budget.release(reserved)
                state["fatal"] = e
                stop.set()
                return
            except GatewayUnavailable as e:
                budget.release(reserved)
                state["failed"] += 1
                events.log(f"call failed, will retry on the next run: {job.candidate['id']} {job.spec.spec}#{job.sample}: {e}")
                return
            except GatewayRejected as e:
                budget.release(reserved)
                state["rejected"] += 1
                row = {
                    **base_row(job, tariff),
                    "final_answer": None,
                    "correct": False,
                    "usage": dict(ZERO_USAGE),
                    "cost_cny": 0.0,
                    "cost_paid_cny": 0.0,
                    "latency_ms": 0,
                    "finish_reason": "error",
                    "max_tokens": max_tokens,
                    "error": {"status": e.status, "message": e.message},
                }
                log.append(row)
                state["new"].append(row)
                return
            data = result.data
            usage = usage_of(data)
            if usage is None:
                cost = paid = reserved
                usage = dict(ZERO_USAGE)
                events.log(f"response without usage; charged its worst case: {job.candidate['id']} {job.spec.spec}")
            else:
                u = (usage["prompt_tokens"], usage["completion_tokens"], usage["cached_tokens"])
                cost = cost_cny(job.spec.model, *u)
                paid = cost_cny(job.spec.model, *u, tariff=tariff)
            budget.settle(reserved, paid)
            choice = data["choices"][0]
            content = (choice.get("message") or {}).get("content")
            final = extract_final_answer(content)
            g = grade(job.candidate, final)
            path = raw_path(run, job.spec, job.candidate["id"], job.sample)
            path.parent.mkdir(parents=True, exist_ok=True)
            write_json(path, {"request": {k: v for k, v in body.items() if k != "messages"}, "response": data})
            row = {
                **base_row(job, tariff),
                "final_answer": final,
                "correct": g.correct,
                "usage": usage,
                "cost_cny": round(cost, 8),
                "cost_paid_cny": round(paid, 8),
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
            worst = worst_case_cny(job.spec.model, estimate_prompt_tokens(messages), max_tokens)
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
        for g in gateways.values():
            await g.aclose()
    emit_progress(force=True)
    return state
