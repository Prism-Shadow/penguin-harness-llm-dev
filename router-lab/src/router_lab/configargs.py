"""A configs/ YAML mapping as command-line flags, so the shell scripts take their settings from the
committed configs: `mix: {...}` becomes `--mix '{...}'`, `max_tokens: 16384` becomes
`--max-tokens 16384`, and a list repeats its flag."""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

import yaml


def config_args(path: Path) -> str:
    data: dict[str, Any] = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    out: list[str] = []
    for key, value in data.items():
        flag = "--" + key.replace("_", "-")
        if isinstance(value, bool):
            if value:
                out.append(flag)
        elif isinstance(value, list):
            for v in value:
                out += [flag, str(v)]
        elif isinstance(value, dict):
            out += [flag, json.dumps(value, separators=(",", ":"))]
        elif value is not None:
            out += [flag, str(value)]
    return " ".join(shlex.quote(x) for x in out)
