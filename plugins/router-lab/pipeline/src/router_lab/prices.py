"""TokenDance billed prices and the cost of one call.

Source: https://tokendance.space/portal/api/models/<id>, field `pricing.items` (the billed rates, not
`pricing.reference`), read 2026-11-28. Unit: CNY per million tokens on the OpenAI chat-completions
protocol. `completion_tokens` includes reasoning tokens; `cached_tokens` are billed at the cached rate
and the rest of `prompt_tokens` at the input rate.
"""

from __future__ import annotations

from dataclasses import dataclass

PRICES_SOURCE = "https://tokendance.space/portal/api/models/<id> (pricing.items)"
PRICES_READ_ON = "2026-11-28"
CURRENCY = "CNY"


@dataclass(frozen=True)
class Price:
    input: float  # CNY per 1M uncached prompt tokens
    output: float  # CNY per 1M completion tokens (reasoning included)
    cached: float  # CNY per 1M cached prompt tokens


PRICES: dict[str, Price] = {
    "hy4": Price(input=3.0, output=9.0, cached=0.15),
    "hy4-flash": Price(input=0.25, output=1.0, cached=0.01),
}


def price_for(model: str) -> Price:
    try:
        return PRICES[model]
    except KeyError:
        raise ValueError(f"no price for model {model!r}; known: {sorted(PRICES)}") from None


def cost_cny(model: str, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0) -> float:
    """Cost of one call from its recorded usage."""
    p = price_for(model)
    cached = max(0, min(cached_tokens, prompt_tokens))
    uncached = prompt_tokens - cached
    return (uncached * p.input + cached * p.cached + completion_tokens * p.output) / 1_000_000


def worst_case_cny(model: str, prompt_tokens: int, max_tokens: int) -> float:
    """Upper bound for a request: every prompt token uncached and the full completion budget used."""
    p = price_for(model)
    return (prompt_tokens * p.input + max_tokens * p.output) / 1_000_000
