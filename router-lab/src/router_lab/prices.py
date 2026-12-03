"""Price tables, tariff schedules, and the cost of one call. CNY per million tokens.

- DeepSeek (official API), read 2026-11-28 from https://api-docs.deepseek.com/zh-cn/quick_start/pricing:
  peak 2 input (cache miss) / 0.04 cached / 8 output; off-peak half. Peak is Beijing time,
  Monday to Friday 9:00-12:00 and 14:00-18:00 except Chinese public holidays; everything else,
  weekends included, is off-peak.
- TokenDance, read 2026-11-28 from https://tokendance.space/portal/api/models/<id>, field
  `pricing.items` (billed rates, not `pricing.reference`): one flat tariff.

Every call records the tariff in force when it was sent and its cost at that tariff (what the
budget counts), and its cost at the **list** price, the peak tariff (what reports use, so numbers do
not depend on when a run happened). `completion_tokens` includes reasoning tokens; `cached_tokens`
are billed at the cached rate and the rest of `prompt_tokens` at the input rate.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, datetime, timedelta, timezone

CURRENCY = "CNY"
PEAK = "peak"
OFFPEAK = "offpeak"
FLAT = "flat"
BEIJING = timezone(timedelta(hours=8))

# Public holidays that fall on a weekday turn peak hours into off-peak. None remain in 2026 after the
# date the prices were read; until a date is listed here, a weekday counts as peak, which can only
# over-count spend.
CN_PUBLIC_HOLIDAYS: frozenset[date] = frozenset()


@dataclass(frozen=True)
class Tariff:
    input: float  # CNY per 1M uncached prompt tokens
    cached: float  # CNY per 1M cached prompt tokens
    output: float  # CNY per 1M completion tokens (reasoning included)


@dataclass(frozen=True)
class PriceTable:
    source: str
    read_on: str
    schedule: str  # "flat" | "cn_peak"
    tariffs: dict[str, Tariff]  # tariff name -> rates; "peak" (or "flat") is the list price

    @property
    def list_tariff(self) -> str:
        return FLAT if self.schedule == FLAT else PEAK


DEEPSEEK_PRICES = PriceTable(
    source="https://api-docs.deepseek.com/zh-cn/quick_start/pricing",
    read_on="2026-11-28",
    schedule="cn_peak",
    tariffs={PEAK: Tariff(input=2.0, cached=0.04, output=8.0), OFFPEAK: Tariff(input=1.0, cached=0.02, output=4.0)},
)
TOKENDANCE_SOURCE = "https://tokendance.space/portal/api/models/<id> (pricing.items)"

PRICES: dict[str, PriceTable] = {
    "deepseek-flash": DEEPSEEK_PRICES,
    "hy4": PriceTable(TOKENDANCE_SOURCE, "2026-11-28", FLAT, {FLAT: Tariff(input=3.0, cached=0.15, output=9.0)}),
    "hy4-flash": PriceTable(TOKENDANCE_SOURCE, "2026-11-28", FLAT, {FLAT: Tariff(input=0.25, cached=0.01, output=1.0)}),
}
# Kept for older imports and the dataset card.
PRICES_SOURCE = "; ".join(sorted({t.source for t in PRICES.values()}))
PRICES_READ_ON = "2026-11-28"


def price_for(model: str) -> PriceTable:
    try:
        return PRICES[model]
    except KeyError:
        raise ValueError(f"no price for model {model!r}; known: {sorted(PRICES)}") from None


def tariff_at(model: str, when: datetime) -> str:
    """The tariff in force for `model` at `when` (an aware datetime)."""
    table = price_for(model)
    if table.schedule == FLAT:
        return FLAT
    local = when.astimezone(BEIJING)
    if local.weekday() >= 5 or local.date() in CN_PUBLIC_HOLIDAYS:
        return OFFPEAK
    minutes = local.hour * 60 + local.minute
    if 9 * 60 <= minutes < 12 * 60 or 14 * 60 <= minutes < 18 * 60:
        return PEAK
    return OFFPEAK


def _cost(t: Tariff, prompt_tokens: int, completion_tokens: int, cached_tokens: int) -> float:
    cached = max(0, min(cached_tokens, prompt_tokens))
    return ((prompt_tokens - cached) * t.input + cached * t.cached + completion_tokens * t.output) / 1_000_000


def cost_cny(model: str, prompt_tokens: int, completion_tokens: int, cached_tokens: int = 0, tariff: str | None = None) -> float:
    """Cost of one call from its usage, at `tariff` (default: the list price)."""
    table = price_for(model)
    name = tariff or table.list_tariff
    try:
        rates = table.tariffs[name]
    except KeyError:
        raise ValueError(f"model {model!r} has no {name!r} tariff") from None
    return _cost(rates, prompt_tokens, completion_tokens, cached_tokens)


def worst_case_cny(model: str, prompt_tokens: int, max_tokens: int) -> float:
    """Upper bound for a request at the list price: no cache hits and the full completion budget."""
    rates = price_for(model).tariffs[price_for(model).list_tariff]
    return (prompt_tokens * rates.input + max_tokens * rates.output) / 1_000_000
