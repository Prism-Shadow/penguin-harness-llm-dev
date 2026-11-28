"""The labeling call plan: which models answer each question, and how many samples each."""

from __future__ import annotations

from dataclasses import dataclass

from .prices import price_for

FLASH = "hy4-flash"
STRONG = "hy4"
DEFAULT_PLAN = f"{FLASH}:3,{STRONG}:1"


@dataclass(frozen=True)
class PlanEntry:
    model: str
    samples: int


def parse_plan(text: str) -> list[PlanEntry]:
    """Parse `"hy4-flash:3,hy4:1"` into entries; every model must have a price."""
    entries: list[PlanEntry] = []
    seen: set[str] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        model, sep, count = part.rpartition(":")
        if not sep or not model:
            raise ValueError(f"bad plan entry {part!r}; expected model:samples")
        try:
            samples = int(count)
        except ValueError:
            raise ValueError(f"bad sample count in {part!r}") from None
        if samples < 1:
            raise ValueError(f"sample count must be >= 1 in {part!r}")
        if model in seen:
            raise ValueError(f"model {model!r} listed twice in the plan")
        price_for(model)
        seen.add(model)
        entries.append(PlanEntry(model, samples))
    if not entries:
        raise ValueError("empty plan")
    return entries
