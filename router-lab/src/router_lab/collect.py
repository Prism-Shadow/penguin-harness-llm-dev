"""`collect`: sample a stratified, deterministic candidate set from the sources.

- The source mix sets each source's share of `size`; a source that runs short gives its remainder to
  the others in proportion to their weights.
- Inside a source, strata are (subject, difficulty bucket). Each stratum gets a share proportional
  to sqrt(stratum size) times its difficulty weight, so small subjects are covered and big ones do
  not swamp them. A difficulty weight of 0 drops that slice.
- Each stratum is shuffled with a seed that depends only on (seed, source, stratum), so changing the
  mix keeps the earlier picks as a prefix and their recorded answers stay useful.
- The output interleaves sources round-robin, so the first N lines spread evenly across sources.
"""

from __future__ import annotations

import math
import random
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from .events import CommandError, Events
from .files import read_json, write_json, write_jsonl
from .sources import SOURCES, Normalized, RowLoader, load_rows, normalize_rows, validate

# Bump when a change to normalizing, validating or sampling changes which items are selected, so a
# rerun with the same arguments re-collects instead of skipping.
SELECTION_VERSION = 2

DEFAULT_MIX: dict[str, Any] = {
    "supergpqa": {"weight": 0.30, "difficulty_weights": {"easy": 0.5}},
    "mmlu_pro": {"weight": 0.15, "difficulty_weights": {"ori_mmlu": 0.7}},
    "math500": {"weight": 0.10, "difficulty_weights": {"level 1": 0.3, "level 2": 0.6}},
    "aime2025": {"weight": 0.02},
    "bigmath": {"weight": 0.20, "difficulty_weights": {"0.6-0.8": 0.6, "0.8-1.0": 0.3}},
    "webinstruct": {"weight": 0.23, "difficulty_weights": {"Primary School": 0.3, "Junior High School": 0.6}},
}


def parse_mix(mix: dict[str, Any] | None) -> dict[str, dict[str, Any]]:
    raw = DEFAULT_MIX if mix is None else mix
    out: dict[str, dict[str, Any]] = {}
    for key, value in raw.items():
        if key not in SOURCES:
            raise CommandError(f"unknown source {key!r} in --mix", known=sorted(SOURCES))
        if isinstance(value, (int, float)):
            entry = {"weight": float(value), "difficulty_weights": {}}
        elif isinstance(value, dict):
            unknown = set(value) - {"weight", "difficulty_weights"}
            if unknown:
                raise CommandError(f"unknown keys {sorted(unknown)} for source {key!r} in --mix")
            entry = {"weight": float(value.get("weight", 0)), "difficulty_weights": dict(value.get("difficulty_weights") or {})}
        else:
            raise CommandError(f"mix entry for {key!r} must be a number or an object")
        if entry["weight"] < 0 or any(w < 0 for w in entry["difficulty_weights"].values()):
            raise CommandError(f"negative weight for source {key!r} in --mix")
        if entry["weight"] > 0:
            out[key] = entry
    if not out:
        raise CommandError("the mix selects no source")
    return out


def largest_remainder(total: int, weights: dict[str, float], caps: dict[str, int] | None = None) -> dict[str, int]:
    """Split `total` in proportion to `weights` (integer parts, then largest remainders), honouring caps."""
    caps = caps or {}
    alloc = {k: 0 for k in weights}
    remaining = total
    active = {k for k, w in weights.items() if w > 0 and caps.get(k, math.inf) > 0}
    while remaining > 0 and active:
        wsum = sum(weights[k] for k in active)
        shares = {k: remaining * weights[k] / wsum for k in active}
        step = {k: int(math.floor(shares[k])) for k in active}
        left = remaining - sum(step.values())
        for k in sorted(active, key=lambda k: (-(shares[k] - step[k]), k))[:left]:
            step[k] += 1
        progressed = 0
        for k in sorted(active):
            room = caps.get(k, math.inf) - alloc[k]
            add = int(min(step[k], room))
            alloc[k] += add
            progressed += add
        remaining -= progressed
        active = {k for k in active if caps.get(k, math.inf) - alloc[k] > 0}
        if progressed == 0:
            break
    return alloc


def _norm_text(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower()).strip()


class _SourcePool:
    """One source's cheap-filtered rows grouped by stratum, consumed lazily in seeded order."""

    def __init__(self, key: str, normalized: list[Normalized], seed: int, difficulty_weights: dict[str, float]) -> None:
        self.key = key
        self.dropped: Counter[str] = Counter()
        groups: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        for n in normalized:
            if n.candidate is None:
                self.dropped[n.drop or "dropped"] += 1
            else:
                groups[n.stratum].append(n.candidate)
        self.strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
        for stratum in sorted(groups):
            weight = difficulty_weights.get(stratum[1], 1.0)
            if weight <= 0:
                self.dropped["slice_excluded"] += len(groups[stratum])
                continue
            rows = sorted(groups[stratum], key=lambda c: c["id"])
            random.Random(f"{seed}|{key}|{stratum[0]}|{stratum[1]}").shuffle(rows)
            self.strata[stratum] = rows
        self.weights = {s: math.sqrt(len(rows)) * difficulty_weights.get(s[1], 1.0) for s, rows in self.strata.items()}
        self.cursor = {s: 0 for s in self.strata}
        self.taken: dict[tuple[str, str], list[dict[str, Any]]] = {s: [] for s in self.strata}
        self.exhausted: set[tuple[str, str]] = set()
        self.examined = 0

    def capacity(self) -> int:
        return sum(len(rows) - self.cursor[s] for s, rows in self.strata.items() if s not in self.exhausted)

    def take(self, target: int, seen: set[str]) -> int:
        """Take up to `target` more valid, unseen items across strata; returns how many were taken."""
        got = 0
        while got < target:
            open_strata = {s: w for s, w in self.weights.items() if s not in self.exhausted}
            if not open_strata:
                break
            caps = {s: len(self.strata[s]) - self.cursor[s] for s in open_strata}
            quota = largest_remainder(target - got, open_strata, caps)
            round_got = 0
            for s in sorted(quota):
                round_got += self._take_from(s, quota[s], seen)
            got += round_got
            if round_got == 0:
                break
        return got

    def _take_from(self, stratum: tuple[str, str], n: int, seen: set[str]) -> int:
        rows = self.strata[stratum]
        got = 0
        while got < n and self.cursor[stratum] < len(rows):
            cand = rows[self.cursor[stratum]]
            self.cursor[stratum] += 1
            self.examined += 1
            text = _norm_text(cand["question"])
            if text in seen:
                self.dropped["duplicate"] += 1
                continue
            reason = validate(cand)
            if reason:
                self.dropped[reason] += 1
                continue
            seen.add(text)
            self.taken[stratum].append(cand)
            got += 1
        if self.cursor[stratum] >= len(rows):
            self.exhausted.add(stratum)
        return got

    def ordered(self) -> list[dict[str, Any]]:
        """Systematic spread across strata, so any prefix is roughly stratified."""
        keyed = []
        for s, items in self.taken.items():
            for j, cand in enumerate(items):
                keyed.append(((j + 0.5) / len(items), s, cand))
        keyed.sort(key=lambda t: (t[0], t[1]))
        return [cand for _, _, cand in keyed]


def interleave(per_source: dict[str, list[dict[str, Any]]], order: list[str]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    queues = [per_source.get(k, []) for k in order]
    for i in range(max((len(q) for q in queues), default=0)):
        out.extend(q[i] for q in queues if i < len(q))
    return out


def collect(
    run: Path,
    size: int,
    seed: int,
    mix: dict[str, Any] | None,
    events: Events,
    loader: RowLoader = load_rows,
) -> dict[str, Any]:
    if size < 1:
        raise CommandError("--size must be >= 1")
    entries = parse_mix(mix)
    args = {
        "size": size,
        "seed": seed,
        "mix": entries,
        "revisions": {k: SOURCES[k].revision for k in entries},
        "selection_version": SELECTION_VERSION,
    }
    meta_path = run / "collect.json"
    out_path = run / "candidates.jsonl"
    if out_path.exists() and meta_path.exists():
        previous = read_json(meta_path)
        if previous.get("args") == args:
            events.log("candidates.jsonl already matches these arguments; nothing to do")
            return {**previous["summary"], "skipped": True}
        events.log("arguments changed; re-collecting (recorded answers stay cached by id)")

    order = [k for k in SOURCES if k in entries]
    pools: dict[str, _SourcePool] = {}
    for i, key in enumerate(order):
        source = SOURCES[key]
        events.progress("load", source=key, hf_id=source.hf_id, done=i, total=len(order))
        normalized = list(normalize_rows(source, loader(source)))
        pools[key] = _SourcePool(key, normalized, seed, entries[key]["difficulty_weights"])
    events.progress("load", done=len(order), total=len(order))

    weights = {k: entries[k]["weight"] for k in order}
    targets = largest_remainder(size, weights)
    seen: set[str] = set()
    got = {k: 0 for k in order}
    for k in order:
        got[k] += pools[k].take(targets[k], seen)
    # Redistribute what short sources could not supply.
    for _ in range(10):
        short = size - sum(got.values())
        open_sources = {k: weights[k] for k in order if pools[k].capacity() > 0}
        if short <= 0 or not open_sources:
            break
        extra = largest_remainder(short, open_sources, {k: pools[k].capacity() for k in open_sources})
        added = 0
        for k in order:
            if extra.get(k):
                n = pools[k].take(extra[k], seen)
                got[k] += n
                added += n
        if added == 0:
            break

    per_source = {k: pools[k].ordered() for k in order}
    candidates = interleave(per_source, order)
    write_jsonl(out_path, candidates)

    summary = {
        "candidates": len(candidates),
        "by_source": {k: len(per_source[k]) for k in order},
        "by_answer_type": dict(Counter(c["answer_type"] for c in candidates)),
        "examined": {k: pools[k].examined for k in order},
        "dropped": {k: dict(sorted(pools[k].dropped.items())) for k in order},
        "out": str(out_path),
    }
    if len(candidates) < size:
        events.log(f"only {len(candidates)} of {size} requested candidates are available")
    write_json(meta_path, {"args": args, "summary": summary})
    return summary
