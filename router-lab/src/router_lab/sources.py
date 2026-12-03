"""The question sources: Hugging Face ids pinned to a revision, licences, and per-source normalizers.

Each normalizer maps one raw dataset row to a candidate, or to a drop reason. Cheap checks (answer
type, length, images) run here; the expensive check that a numeric gold answer parses runs lazily in
`collect` through `validate`, only on rows that sampling reaches.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from typing import Any

from .grade import gold_number, parse_number
from .prompts import LETTERS, render_question

MAX_PROMPT_CHARS = 6000  # about 1,500 tokens of English text


@dataclass(frozen=True)
class Source:
    key: str
    hf_id: str
    configs: tuple[str | None, ...]
    split: str
    revision: str
    license: str
    released: str
    kind: str  # knowledge | math | real


SOURCES: dict[str, Source] = {
    s.key: s
    for s in (
        Source("supergpqa", "m-a-p/SuperGPQA", (None,), "train", "4430d4458112c7d4497fdcf94d7cc223313d6acf", "odc-by", "2025-02", "knowledge"),
        Source("mmlu_pro", "TIGER-Lab/MMLU-Pro", (None,), "test", "b189ec765aa7ed75c8acfea42df31fdae71f97be", "mit", "2024-06", "knowledge"),
        Source("math500", "HuggingFaceH4/MATH-500", (None,), "test", "6e4ed1a2a79af7d8630a6b768ec859cb5af4d3be", "mit", "2024-02", "math"),
        Source("aime2025", "opencompass/AIME2025", ("AIME2025-I", "AIME2025-II"), "test", "a6ad95f611d72cf628a80b58bd0432ef6638f958", "mit", "2025-02", "math"),
        Source("bigmath", "open-r1/Big-Math-RL-Verified-Processed", ("all",), "train", "c79efbb6d3b75e3a2bcc27a5c569119918132345", "apache-2.0", "2025-02", "math"),
        Source("webinstruct", "TIGER-Lab/WebInstruct-verified", (None,), "train", "3e8a350b3a935d68fe70bdf379692500abc9ff51", "apache-2.0", "2025-05", "real"),
    )
}


@dataclass
class Normalized:
    candidate: dict[str, Any] | None
    stratum: tuple[str, str] = ("", "")  # (subject, difficulty bucket)
    drop: str | None = None


RowLoader = Callable[[Source], Iterable[tuple[str | None, dict[str, Any]]]]


def load_rows(source: Source) -> Iterator[tuple[str | None, dict[str, Any]]]:
    """Rows from the HF Hub (HF_HOME / HF_ENDPOINT from the environment), pinned to the revision."""
    from datasets import load_dataset

    for config in source.configs:
        ds = load_dataset(source.hf_id, config, revision=source.revision, split=source.split)
        for row in ds:
            yield config, row


def _drop(reason: str) -> Normalized:
    return Normalized(None, drop=reason)


def _finish(cand: dict[str, Any], stratum: tuple[str, str]) -> Normalized:
    if len(render_question(cand)) > MAX_PROMPT_CHARS:
        return _drop("too_long")
    if "<img" in cand["question"].lower():
        return _drop("needs_image")
    return Normalized(cand, stratum)


def _base(source: Source, local_id: str, subject: str, question: str, answer: str, answer_type: str) -> dict[str, Any]:
    return {
        "id": f"{source.key}:{local_id}",
        "source": source.key,
        "subject": subject,
        "question": question.strip(),
        "answer": answer,
        "answer_type": answer_type,
        "license": source.license,
    }


# --- per-source normalizers -------------------------------------------------------------------


def norm_supergpqa(source: Source, config: str | None, row: dict[str, Any], state: dict[str, Any]) -> Normalized:
    options = [str(o) for o in row["options"]]
    letter = str(row["answer_letter"]).strip().upper()
    if not options or len(options) > len(LETTERS) or letter not in LETTERS[: len(options)]:
        return _drop("bad_choices")
    if options[LETTERS.index(letter)].strip() != str(row["answer"]).strip():
        return _drop("answer_mismatch")
    cand = _base(source, row["uuid"], row["discipline"], row["question"], letter, "mc")
    cand["difficulty_hint"] = row["difficulty"]
    cand["choices"] = options
    return _finish(cand, (row["discipline"], row["difficulty"]))


def norm_mmlu_pro(source: Source, config: str | None, row: dict[str, Any], state: dict[str, Any]) -> Normalized:
    options = [str(o) for o in row["options"]]
    letter = str(row["answer"]).strip().upper()
    if len(options) < 2 or letter not in LETTERS[: len(options)] or LETTERS.index(letter) != int(row["answer_index"]):
        return _drop("bad_choices")
    family = str(row["src"]).split("-")[0]
    cand = _base(source, str(row["question_id"]), row["category"], row["question"], letter, "mc")
    cand["choices"] = options
    return _finish(cand, (row["category"], family))


def norm_math500(source: Source, config: str | None, row: dict[str, Any], state: dict[str, Any]) -> Normalized:
    cand = _base(source, row["unique_id"], row["subject"], row["problem"], str(row["answer"]).strip(), "numeric")
    cand["difficulty_hint"] = f"level {row['level']}"
    return _finish(cand, (row["subject"], f"level {row['level']}"))


def norm_aime2025(source: Source, config: str | None, row: dict[str, Any], state: dict[str, Any]) -> Normalized:
    # The rows carry no id; number them per paper (I-01 ... II-15) in file order.
    part = (config or "").split("-")[-1]
    idx = state.get(part, 0) + 1
    state[part] = idx
    answer = str(row["answer"]).strip()
    cand = _base(source, f"{part}-{idx:02d}", "competition math", row["question"], answer, "numeric")
    return _finish(cand, ("competition math", part))


def solve_rate_bucket(rate: float) -> str:
    lo = min(int(rate * 5), 4) * 0.2
    return f"{lo:.1f}-{lo + 0.2:.1f}"


def norm_bigmath(source: Source, config: str | None, row: dict[str, Any], state: dict[str, Any]) -> Normalized:
    domains = row.get("domain") or []
    parts = [p.strip() for p in (domains[0] if domains else "").split("->")]
    subject = parts[1] if len(parts) > 1 else (parts[0] or "Mathematics")
    rate = float(row["llama8b_solve_rate"])
    answer = str(row["solution"]).strip()
    if answer.startswith("$") and answer.endswith("$"):
        answer = answer.strip("$").strip()
    digest = hashlib.sha1(row["prompt"].encode("utf-8")).hexdigest()[:16]
    cand = _base(source, digest, subject, row["prompt"], answer, "numeric")
    cand["difficulty_hint"] = f"llama8b_solve_rate={rate:.3f}"
    return _finish(cand, (subject, solve_rate_bucket(rate)))


_WEB_NUMERIC_EXACT = {"Integer", "Fraction", "Expression"}
_WEB_NUMERIC_TOL = {"Float", "Percentage"}
WEB_REL_TOL = 0.01


def norm_webinstruct(source: Source, config: str | None, row: dict[str, Any], state: dict[str, Any]) -> Normalized:
    kind = row["answer_type"]
    answer = str(row["answer"]).strip()
    question = str(row["question"])
    base = (row["category"], row["difficulty"])
    if kind == "Multiple Choice":
        letter = answer.strip("() .").upper()
        if len(letter) != 1 or letter not in LETTERS[:10]:
            return _drop("bad_choices")
        markers = set(re.findall(r"(?:^|\n)\s*\(?([A-Ja-j])[.)]\s", question))
        if letter.lower() not in {m.lower() for m in markers} or len(markers) < 2:
            return _drop("bad_choices")
        cand = _base(source, str(row["id"]), row["category"], question, letter, "mc")
    elif kind == "Boolean":
        if answer.strip(". ").lower() not in {"yes", "no", "true", "false"}:
            return _drop("not_rule_gradable")
        cand = _base(source, str(row["id"]), row["category"], question, answer.strip(". "), "short")
    elif kind in _WEB_NUMERIC_EXACT or kind in _WEB_NUMERIC_TOL:
        plain = parse_number(answer)
        gold = plain.latex if plain is not None else answer.strip("$ ")
        cand = _base(source, str(row["id"]), row["category"], question, gold, "numeric")
        # Floats, percentages, and integers outside mathematics (mL, dollars, km) are rounded
        # quantities; mathematical integers (counts) stay exact.
        if kind in _WEB_NUMERIC_TOL or (kind == "Integer" and row["category"] != "Mathematics"):
            cand["rel_tol"] = WEB_REL_TOL
    else:
        return _drop("not_rule_gradable")
    cand["difficulty_hint"] = row["difficulty"]
    return _finish(cand, base)


Normalizer = Callable[[Source, str | None, dict[str, Any], dict[str, Any]], Normalized]

NORMALIZERS: dict[str, Normalizer] = {
    "supergpqa": norm_supergpqa,
    "mmlu_pro": norm_mmlu_pro,
    "math500": norm_math500,
    "aime2025": norm_aime2025,
    "bigmath": norm_bigmath,
    "webinstruct": norm_webinstruct,
}


def normalize_rows(source: Source, rows: Iterable[tuple[str | None, dict[str, Any]]]) -> Iterator[Normalized]:
    norm = NORMALIZERS[source.key]
    state: dict[str, Any] = {}
    for config, row in rows:
        yield norm(source, config, row, state)


def validate(cand: dict[str, Any]) -> str | None:
    """The expensive gradability check; returns a drop reason or None."""
    if cand["answer_type"] == "numeric" and gold_number(cand["answer"]) is None:
        return "gold_not_a_number"
    return None
