"""Model providers: the OpenAI-compatible endpoint each model is called at, and where its key lives.

A key file is resolved per provider from `--key-file PATH` (every provider in use) or
`--key-file PROVIDER=PATH` (repeatable), else the `<PROVIDER>_KEY_FILE` environment variable.
Base URLs can be overridden the same way with `--base-url`.
"""

from __future__ import annotations

import os
from dataclasses import dataclass

DEEPSEEK = "deepseek"
TOKENDANCE = "tokendance"


@dataclass(frozen=True)
class Provider:
    name: str
    base_url: str
    key_env: str


PROVIDERS: dict[str, Provider] = {
    DEEPSEEK: Provider(DEEPSEEK, "https://api.deepseek.com", "DEEPSEEK_KEY_FILE"),
    TOKENDANCE: Provider(TOKENDANCE, "https://tokendance.space/gateway/v1", "TOKENDANCE_KEY_FILE"),
}

MODEL_PROVIDER: dict[str, str] = {
    "deepseek-flash": DEEPSEEK,
    "hy4": TOKENDANCE,
    "hy4-flash": TOKENDANCE,
}


def provider_of(model: str, explicit: str | None = None) -> str:
    name = explicit or MODEL_PROVIDER.get(model)
    if name is None:
        raise ValueError(f"no provider for model {model!r}; known: {sorted(MODEL_PROVIDER)} (or write provider/model)")
    if name not in PROVIDERS:
        raise ValueError(f"unknown provider {name!r}; known: {sorted(PROVIDERS)}")
    return name


def per_provider(values: list[str] | None, providers: set[str], what: str) -> dict[str, str]:
    """Spread `--key-file`/`--base-url` values over providers: `PATH` for all, or `PROVIDER=PATH`."""
    out: dict[str, str] = {}
    for value in values or []:
        name, sep, rest = value.partition("=")
        if sep and name in PROVIDERS:
            out[name] = rest
        else:
            for p in providers:
                out.setdefault(p, value)
    unknown = set(out) - set(PROVIDERS)
    if unknown:
        raise ValueError(f"unknown provider in {what}: {sorted(unknown)}")
    return out


def key_file_for(provider: str, given: dict[str, str]) -> str | None:
    return given.get(provider) or os.environ.get(PROVIDERS[provider].key_env)


def base_url_for(provider: str, given: dict[str, str]) -> str:
    return given.get(provider) or PROVIDERS[provider].base_url
