"""`collect` with dataset rows shaped like the real sources, served by a fake Hub loader."""

from __future__ import annotations

import json
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

from router_lab.collect import collect
from router_lab.events import CommandError, Events
from router_lab.sources import Source

LETTERS = "ABCDEFGHIJ"


def supergpqa_rows() -> list[dict[str, Any]]:
    rows = []
    for d, discipline in enumerate(["Science", "Engineering", "History"]):
        for level in ("easy", "middle", "hard"):
            for i in range(30 if discipline != "History" else 6):
                opts = [f"opt{j}" for j in range(10)]
                rows.append({
                    "uuid": f"{discipline}-{level}-{i}", "question": f"{discipline} {level} question {i}?", "options": opts,
                    "answer": opts[i % 10], "answer_letter": LETTERS[i % 10], "discipline": discipline,
                    "field": "f", "subfield": "sf", "difficulty": level, "is_calculation": False,
                })  # fmt: skip
    rows.append({**rows[0], "uuid": "long", "question": "x " * 4000})
    rows.append({**rows[0], "uuid": "mismatch", "question": "mismatched?", "answer": "not an option"})
    return rows


def math_rows() -> list[dict[str, Any]]:
    rows = []
    for i in range(60):
        answer = str(i) if i % 6 else "\\text{Evelyn}"
        rows.append({"problem": f"Compute item {i}.", "solution": "...", "answer": answer, "subject": ["Algebra", "Geometry"][i % 2], "level": 1 + i % 5, "unique_id": f"test/x/{i}.json"})
    return rows


def web_rows() -> list[dict[str, Any]]:
    rows = []
    kinds = [("Float", "$12,672.96"), ("Integer", "16 km"), ("Boolean", "Yes"), ("String", "orbit of Earth"), ("Expression", "y = 3x + 1")]
    for i in range(100):
        kind, answer = kinds[i % len(kinds)]
        rows.append({"id": str(1000 + i), "question": f"Web question {i}?", "answer": answer, "answer_type": kind, "category": "Physics", "difficulty": "University"})
    rows.append({"id": "mc1", "question": "Which one?\n\na. first\nb. second\nc. third", "answer": "b", "answer_type": "Multiple Choice", "category": "Biology", "difficulty": "Senior High School"})
    return rows


ROWS = {"supergpqa": supergpqa_rows, "math500": math_rows, "webinstruct": web_rows}


def loader(source: Source) -> Iterator[tuple[str | None, dict[str, Any]]]:
    for row in ROWS[source.key]():
        yield None, row


def run_collect(run: Path, size: int, mix: dict[str, Any] | None = None, seed: int = 0) -> dict[str, Any]:
    mix = mix or {"supergpqa": 0.5, "math500": 0.25, "webinstruct": 0.25}
    return collect(run, size, seed, mix, Events("collect", out=_Null(), err=_Null()), loader=loader)


class _Null:
    def write(self, s: str) -> int:
        return len(s)

    def flush(self) -> None:
        pass


def candidates(run: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in (run / "candidates.jsonl").read_text().splitlines()]


def test_fills_the_mix_and_interleaves_sources(tmp_path: Path) -> None:
    summary = run_collect(tmp_path, 40)
    rows = candidates(tmp_path)
    assert summary["candidates"] == len(rows) == 40
    assert summary["by_source"] == {"supergpqa": 20, "math500": 10, "webinstruct": 10}
    assert [r["source"] for r in rows[:6]] == ["supergpqa", "math500", "webinstruct"] * 2
    assert len({r["id"] for r in rows}) == 40


def test_spreads_each_source_across_its_strata(tmp_path: Path) -> None:
    run_collect(tmp_path, 60)
    sg = [r for r in candidates(tmp_path) if r["source"] == "supergpqa"]
    strata = Counter((r["subject"], r["difficulty_hint"]) for r in sg)
    assert len(strata) == 9  # every discipline x difficulty, small History included
    assert all(1 <= n <= 6 for n in strata.values())


def test_a_zero_difficulty_weight_drops_that_slice(tmp_path: Path) -> None:
    mix = {"supergpqa": {"weight": 1, "difficulty_weights": {"easy": 0}}}
    summary = run_collect(tmp_path, 30, mix)
    assert all(r["difficulty_hint"] != "easy" for r in candidates(tmp_path))
    assert summary["dropped"]["supergpqa"]["slice_excluded"] == 66


def test_keeps_only_rule_gradable_items_and_counts_drops(tmp_path: Path) -> None:
    # Large enough that every WebInstruct and MATH row is examined; the rest goes to SuperGPQA.
    summary = run_collect(tmp_path, 250)
    rows = candidates(tmp_path)
    web = [r for r in rows if r["source"] == "webinstruct"]
    assert Counter(r["answer_type"] for r in web) == {"numeric": 40, "short": 20, "mc": 1}
    float_item = next(r for r in web if r["answer"] == "12672.96")
    physics_integer = next(r for r in web if r["answer"] == "16")
    assert float_item["rel_tol"] == physics_integer["rel_tol"] == 0.01
    assert next(r for r in web if r["answer_type"] == "mc")["answer"] == "B"
    assert all(r["answer"] != "\\text{Evelyn}" for r in rows)
    dropped = summary["dropped"]
    assert dropped["webinstruct"]["not_rule_gradable"] == 20
    assert dropped["webinstruct"]["gold_not_a_number"] == 20
    assert dropped["math500"]["gold_not_a_number"] == 10
    assert dropped["supergpqa"]["too_long"] == 1 and dropped["supergpqa"]["answer_mismatch"] == 1
    sg = next(r for r in rows if r["source"] == "supergpqa")
    assert len(sg["choices"]) == 10 and sg["answer"] in LETTERS and sg["license"] == "odc-by"


def test_a_short_source_hands_its_share_to_the_others(tmp_path: Path) -> None:
    summary = run_collect(tmp_path, 150, {"supergpqa": 0.2, "webinstruct": 0.8})
    assert summary["by_source"]["webinstruct"] == 61
    assert summary["by_source"]["supergpqa"] == 89


def test_same_arguments_give_the_same_file_and_skip_the_rerun(tmp_path: Path) -> None:
    run_collect(tmp_path / "a", 50)
    run_collect(tmp_path / "b", 50)
    assert (tmp_path / "a" / "candidates.jsonl").read_text() == (tmp_path / "b" / "candidates.jsonl").read_text()
    assert run_collect(tmp_path / "a", 50).get("skipped") is True
    assert run_collect(tmp_path / "a", 50, seed=1).get("skipped") is None


def test_growing_a_source_keeps_its_earlier_picks(tmp_path: Path) -> None:
    run_collect(tmp_path, 40)
    before = {r["id"] for r in candidates(tmp_path) if r["source"] == "supergpqa"}
    run_collect(tmp_path, 40, {"supergpqa": 0.75, "math500": 0.125, "webinstruct": 0.125})
    after = {r["id"] for r in candidates(tmp_path) if r["source"] == "supergpqa"}
    assert before <= after and len(after) == 30


def test_unknown_sources_are_rejected(tmp_path: Path) -> None:
    with pytest.raises(CommandError, match="unknown source"):
        run_collect(tmp_path, 10, {"gsm8k": 1})
