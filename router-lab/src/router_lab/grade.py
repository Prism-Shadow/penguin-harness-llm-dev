"""Rule graders: extract the `Answer:` line and check it against the gold answer, with no LLM judge.

- Multiple choice: a letter match.
- Numeric: `math-verify` equivalence of gold and answer; a plain number with units stripped also
  matches numerically, within `rel_tol` when the item sets one (rounded real-world quantities).
- Short: yes/no (true/false) or a normalized exact match, or `math-verify` when the gold is a number.
A missing `Answer:` line, or one that cannot be read as the item's answer type, is wrong; the status
says which, so format problems stay visible.
"""

from __future__ import annotations

import math
import re
import threading
from dataclasses import dataclass
from functools import lru_cache
from typing import Any

from math_verify import LatexExtractionConfig, parse, verify

from .prompts import LETTERS

OK = "ok"
MISSING = "missing"  # no Answer: line
UNPARSEABLE = "unparseable"  # an Answer: line that is not a valid answer of the item's type


@dataclass(frozen=True)
class Grade:
    correct: bool
    status: str


# --- the Answer: line -------------------------------------------------------------------------

_ANSWER_LINE = re.compile(
    r"^[\s>#*_`]*(?:final\s+)?answer\s*[*_`]*\s*[:：]\s*(.*)$",
    re.IGNORECASE,
)


def extract_final_answer(content: str | None) -> str | None:
    """The text after the last `Answer:` line, cleaned; None when there is no such line."""
    if not content:
        return None
    lines = content.splitlines()
    for i in range(len(lines) - 1, -1, -1):
        m = _ANSWER_LINE.match(lines[i])
        if not m:
            continue
        value = _clean(m.group(1))
        if not value:
            # "Answer:" with the value on the next non-empty line.
            for nxt in lines[i + 1 :]:
                value = _clean(nxt)
                if value:
                    break
        return value or None
    return None


def _clean(text: str) -> str:
    t = text.strip()
    for _ in range(3):
        before = t
        t = t.strip().strip("*_`").strip()
        t = _unwrap_boxed(t)
        if t.startswith("$$") and t.endswith("$$") and len(t) >= 4:
            t = t[2:-2]
        elif t.startswith("$") and t.endswith("$") and len(t) >= 2:
            t = t[1:-1]
        elif (t.startswith("\\(") and t.endswith("\\)")) or (t.startswith("\\[") and t.endswith("\\]")):
            t = t[2:-2]
        t = t.strip()
        if t.endswith("."):
            t = t[:-1].rstrip()
        if t == before:
            break
    return t.strip()


def _unwrap_boxed(t: str) -> str:
    m = re.match(r"^\\(?:boxed|fbox)\s*\{", t)
    if not m:
        return t
    depth = 0
    for j in range(m.end() - 1, len(t)):
        if t[j] == "{":
            depth += 1
        elif t[j] == "}":
            depth -= 1
            if depth == 0:
                if t[j + 1 :].strip() == "":
                    return t[m.end() : j].strip()
                return t
    return t


# --- multiple choice --------------------------------------------------------------------------

_LETTER = re.compile(r"^(?:option|choice)?\s*[\(\[]?\s*([A-Za-z])\s*[\)\]]?(?=$|[\s.,:;)\]])", re.IGNORECASE)


def extract_letter(text: str, n_choices: int | None = None) -> str | None:
    t = re.sub(r"^\\(?:text|mathrm|textbf)\{(.*)\}$", r"\1", text.strip()).strip()
    m = _LETTER.match(t)
    if not m:
        return None
    letter = m.group(1).upper()
    limit = n_choices if n_choices else 10
    if letter not in LETTERS[:limit]:
        return None
    return letter


# --- numbers ----------------------------------------------------------------------------------

_NUM = r"[-+−]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?|[-+−]?\.\d+"
_SCI = r"(?:\s*[eE]\s*([-+−]?\d+)|\s*(?:\\times|×|x|\*|\\cdot)\s*10\s*\^\s*\{?\s*([-+−]?\d+)\s*\}?)?"
_NUMBER_RE = re.compile(
    rf"^\s*(?:\\\$|\$|US\$|USD|€|£|¥|₹)?\s*({_NUM}){_SCI}\s*(\\%|%|percent)?\s*(.*?)\s*$",
    re.IGNORECASE,
)
_UNIT_STOPWORDS = {"and", "or", "to", "between", "minus", "plus", "times", "x", "and/or"}


@dataclass(frozen=True)
class PlainNumber:
    value: float
    latex: str  # an exact LaTeX spelling of the same number, for math-verify
    percent: bool


def parse_number(text: str) -> PlainNumber | None:
    """A plain number with optional currency, scientific notation, percent sign and unit."""
    t = text.strip().replace("\u2212", "-")
    t = re.sub(r"\\[,;:! ]|~", " ", t)
    t = re.sub(r"\\(?:text|mathrm|textrm|mbox)\s*\{([^{}]*)\}", r" \1 ", t)
    m = _NUMBER_RE.match(t)
    if not m:
        return None
    mantissa, exp1, exp2, pct, tail = m.groups()
    if not _is_unit(tail or ""):
        return None
    digits = mantissa.replace(",", "").replace("−", "-")
    exponent = exp1 or exp2
    try:
        value = float(digits) * (10 ** int(exponent.replace("−", "-")) if exponent else 1)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(value):
        return None
    latex = digits if not exponent else f"{digits}\\times 10^{{{exponent}}}"
    if pct:
        latex += "\\%"
    return PlainNumber(value=value, latex=latex, percent=bool(pct))


def _is_unit(tail: str) -> bool:
    if not tail:
        return True
    if len(tail) > 25 or "=" in tail or "," in tail:
        return False
    stripped = re.sub(r"\^\s*\{?\s*-?\d+\s*\}?", "", tail)
    if re.search(r"\d", stripped):
        return False
    if not re.fullmatch(r"[A-Za-zµμ°ΩÅ℃℉'’/·*.\-\s()\\^{}]*", stripped):
        return False
    words = {w.lower() for w in re.findall(r"[A-Za-z/]+", stripped)}
    return not (words & _UNIT_STOPWORDS)


_LATEX_ONLY = [LatexExtractionConfig()]


def _mv_parse(text: str) -> list[Any]:
    # math-verify's timeouts use SIGALRM, which only works on the main thread; elsewhere they are off.
    t = text.strip()
    if not t:
        return []
    t = re.sub(r"(?<!\\)%", r"\\%", t)
    try:
        if threading.current_thread() is threading.main_thread():
            return parse(f"${t}$", extraction_config=_LATEX_ONLY)
        return parse(f"${t}$", extraction_config=_LATEX_ONLY, parsing_timeout=None)
    except Exception:  # noqa: BLE001 - an unparseable answer is a wrong answer
        return []


def _mv_verify(gold: list[Any], pred: list[Any]) -> bool:
    if not gold or not pred:
        return False
    try:
        if threading.current_thread() is threading.main_thread():
            return bool(verify(gold, pred))
        return bool(verify(gold, pred, timeout_seconds=None))
    except Exception:  # noqa: BLE001
        return False


@lru_cache(maxsize=8192)
def _gold_parsed(gold: str) -> tuple[Any, ...]:
    return tuple(_mv_parse(gold))


def _real_value(parsed: tuple[Any, ...] | list[Any]) -> float | None:
    """The real value of a parsed expression that is one number (no symbols, tuples or sets)."""
    if not parsed:
        return None
    expr = parsed[0]
    if not getattr(expr, "is_number", False) or getattr(expr, "free_symbols", None):
        return None
    try:
        value = complex(expr.doit().evalf())
    except Exception:  # noqa: BLE001
        return None
    if value.imag != 0 or not math.isfinite(value.real):
        return None
    return value.real


def gold_number(gold: str) -> float | None:
    """The value of a numeric gold answer, or None when math-verify does not read it as one number."""
    return _real_value(_gold_parsed(gold))


def numeric_grade(gold: str, answer: str, rel_tol: float | None = None) -> Grade:
    pred = _mv_parse(answer)
    plain = parse_number(answer)
    if not pred and plain is None:
        return Grade(False, UNPARSEABLE)
    gold_parsed = list(_gold_parsed(gold))
    if _mv_verify(gold_parsed, pred):
        return Grade(True, OK)
    if plain is not None and _mv_verify(gold_parsed, _mv_parse(plain.latex)):
        return Grade(True, OK)
    g = gold_number(gold)
    if g is None:
        return Grade(False, OK)
    tol = rel_tol if rel_tol else 1e-9
    values: list[float] = []
    if plain is not None:
        # A percent gold (85.39\%) evaluates to 0.8539; "85.39" and "85.39%" both mean it.
        values.append(plain.value / 100 if plain.percent else plain.value)
        if "%" in gold and not plain.percent:
            values.append(plain.value / 100)
    elif rel_tol:
        # A rounded gold (7.08) against an exact answer (10^{17/20}): compare the value.
        v = _real_value(pred)
        if v is not None:
            values.append(v)
    if any(abs(v - g) <= tol * max(abs(g), 1e-12) for v in values):
        return Grade(True, OK)
    return Grade(False, OK)


# --- short answers ----------------------------------------------------------------------------

_BOOL = {"yes": "yes", "true": "yes", "no": "no", "false": "no"}


def normalize_text(text: str) -> str:
    t = re.sub(r"\\(?:text|mathrm|textbf)\s*\{([^{}]*)\}", r"\1", text)
    t = t.lower().strip()
    t = re.sub(r"[\s]+", " ", t)
    t = re.sub(r"^(?:the|a|an)\s+", "", t)
    return t.strip(" .,:;!\"'`*_()[]{}")


def short_grade(gold: str, answer: str) -> Grade:
    g = normalize_text(gold)
    a = normalize_text(answer)
    if not a:
        return Grade(False, UNPARSEABLE)
    if g in _BOOL:
        first = re.split(r"[\s,.;:!]+", a, maxsplit=1)[0]
        if first not in _BOOL:
            return Grade(False, UNPARSEABLE)
        return Grade(_BOOL[first] == _BOOL[g], OK)
    if a == g:
        return Grade(True, OK)
    if gold_number(gold) is not None:
        return numeric_grade(gold, answer)
    return Grade(False, OK)


# --- entry point ------------------------------------------------------------------------------


def grade(candidate: dict[str, Any], final_answer: str | None) -> Grade:
    if final_answer is None or not final_answer.strip():
        return Grade(False, MISSING)
    kind = candidate["answer_type"]
    gold = str(candidate["answer"])
    if kind == "mc":
        choices = candidate.get("choices")
        letter = extract_letter(final_answer, len(choices) if choices else None)
        if letter is None:
            return Grade(False, UNPARSEABLE)
        return Grade(letter == gold.strip().upper(), OK)
    if kind == "numeric":
        return numeric_grade(gold, final_answer, candidate.get("rel_tol"))
    if kind == "short":
        return short_grade(gold, final_answer)
    raise ValueError(f"unknown answer_type {kind!r}")
