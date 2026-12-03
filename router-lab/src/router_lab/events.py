"""The command event stream: JSON lines on stdout, human-readable text on stderr.

Every command writes `{"event":"progress",...}` while working, `{"event":"log","message":...}` as
needed, and exactly one final `{"event":"done",...}` or `{"event":"error","message":...}`.
"""

from __future__ import annotations

import json
import sys
from typing import Any, TextIO


class Events:
    def __init__(self, command: str, out: TextIO | None = None, err: TextIO | None = None) -> None:
        self.command = command
        self._out = out if out is not None else sys.stdout
        self._err = err if err is not None else sys.stderr
        self.finished = False

    def _emit(self, event: str, fields: dict[str, Any]) -> None:
        record = {"event": event, "command": self.command, **fields}
        self._out.write(json.dumps(record, ensure_ascii=False, allow_nan=False) + "\n")
        self._out.flush()

    def progress(self, stage: str, **fields: Any) -> None:
        self._emit("progress", {"stage": stage, **fields})

    def log(self, message: str, **fields: Any) -> None:
        self._emit("log", {"message": message, **fields})
        self.human(message)

    def done(self, **fields: Any) -> None:
        self._final("done", fields)

    def error(self, message: str, **fields: Any) -> None:
        self._final("error", {"message": message, **fields})
        self.human(f"error: {message}")

    def human(self, text: str) -> None:
        self._err.write(text.rstrip("\n") + "\n")
        self._err.flush()

    def _final(self, event: str, fields: dict[str, Any]) -> None:
        if self.finished:
            raise RuntimeError("a command emits exactly one final event")
        self.finished = True
        self._emit(event, fields)


class CommandError(Exception):
    """A failure reported as the command's final `error` event."""

    def __init__(self, message: str, **fields: Any) -> None:
        super().__init__(message)
        self.message = message
        self.fields = fields
