"""The labeling call plan: which tier (provider, model, reasoning mode) answers each question, how often.

A model spec is `[provider/]model[@effort]`. `deepseek-flash@low` sends `reasoning_effort: "low"`; a
spec without `@effort` sends no reasoning switch, so the model runs in its default mode. The mode
is `"default"` or the effort value. (provider, model, mode, sample) is the cache key of a call.

A plan lists the **cheap** tier first and the **strong** tier second. The default is
`tokendance/hy4-flash@none:3,tokendance/hy4:1`: hy4-flash with thinking off against hy4 in its
default (thinking) mode. Labels are the share of the cheap tier's 3 samples that are wrong.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .prices import price_for
from .providers import provider_of

DEFAULT_MODE = "default"
REASONING_EFFORTS = ("none", "minimal", "low", "medium", "high", "max")
DEFAULT_CHEAP_SPEC = "tokendance/hy4-flash@none"
DEFAULT_STRONG_SPEC = "tokendance/hy4"
DEFAULT_PLAN = f"{DEFAULT_CHEAP_SPEC}:3,{DEFAULT_STRONG_SPEC}:1"
CHEAP = "cheap"
STRONG = "strong"
CHEAP_SAMPLES = 3


@dataclass(frozen=True)
class ModelSpec:
    provider: str
    model: str
    reasoning_effort: str | None = None

    @property
    def mode(self) -> str:
        return self.reasoning_effort or DEFAULT_MODE

    @property
    def spec(self) -> str:
        return f"{self.model}@{self.reasoning_effort}" if self.reasoning_effort else self.model

    @property
    def key(self) -> tuple[str, str, str]:
        return (self.provider, self.model, self.mode)

    def request_fields(self) -> dict[str, Any]:
        """Body fields that select the mode; the default mode sends none."""
        return {"reasoning_effort": self.reasoning_effort} if self.reasoning_effort else {}

    def apply(self, body: dict[str, Any]) -> dict[str, Any]:
        """A request body forced onto this model and mode, whatever reasoning fields it carried."""
        out = {k: v for k, v in body.items() if k not in ("reasoning_effort", "thinking", "enable_thinking")}
        return {**out, "model": self.model, **self.request_fields()}


@dataclass(frozen=True)
class PlanEntry:
    spec: ModelSpec
    samples: int

    @property
    def model(self) -> str:
        return self.spec.model

    @property
    def mode(self) -> str:
        return self.spec.mode

    @property
    def provider(self) -> str:
        return self.spec.provider


def parse_spec(text: str) -> ModelSpec:
    t = text.strip()
    provider, slash, rest = t.partition("/")
    if not slash:
        provider, rest = "", t
    model, sep, effort = rest.partition("@")
    if not model:
        raise ValueError(f"bad model spec {text!r}; expected [provider/]model[@effort]")
    price_for(model)
    name = provider_of(model, provider or None)
    if not sep or effort in ("", DEFAULT_MODE):
        return ModelSpec(name, model)
    if effort not in REASONING_EFFORTS:
        raise ValueError(f"unknown reasoning effort {effort!r} in {text!r}; known: {list(REASONING_EFFORTS)} or 'default'")
    return ModelSpec(name, model, effort)


def parse_plan(text: str) -> list[PlanEntry]:
    """Parse `"hy4-flash@none:3,hy4:1"`; each (provider, model, mode) appears once."""
    entries: list[PlanEntry] = []
    seen: set[tuple[str, str, str]] = set()
    for part in text.split(","):
        part = part.strip()
        if not part:
            continue
        spec_text, sep, count = part.rpartition(":")
        if not sep or not spec_text:
            raise ValueError(f"bad plan entry {part!r}; expected [provider/]model[@effort]:samples")
        try:
            samples = int(count)
        except ValueError:
            raise ValueError(f"bad sample count in {part!r}") from None
        if samples < 1:
            raise ValueError(f"sample count must be >= 1 in {part!r}")
        spec = parse_spec(spec_text)
        if spec.key in seen:
            raise ValueError(f"{spec.spec!r} listed twice in the plan")
        seen.add(spec.key)
        entries.append(PlanEntry(spec, samples))
    if not entries:
        raise ValueError("empty plan")
    return entries


def row_mode(row: dict[str, Any]) -> str:
    """The mode of a recorded answer; rows written before modes existed ran in the default mode."""
    return row.get("mode") or DEFAULT_MODE


def row_provider(row: dict[str, Any]) -> str:
    """The provider of a recorded answer; rows written before providers existed name it by model."""
    return row.get("provider") or provider_of(row["model"])


def row_key(row: dict[str, Any]) -> tuple[str, str, str]:
    return (row_provider(row), row["model"], row_mode(row))


def roles(plan: list[PlanEntry]) -> tuple[PlanEntry, PlanEntry]:
    """The cheap (first) and strong (second) tiers that labels are defined over."""
    if len(plan) != 2:
        raise ValueError("a labeling plan has exactly two tiers: cheap first, strong second")
    cheap, strong = plan
    if cheap.samples != CHEAP_SAMPLES:
        raise ValueError(f"the cheap tier needs {CHEAP_SAMPLES} samples; the plan has {cheap.samples}")
    return cheap, strong
