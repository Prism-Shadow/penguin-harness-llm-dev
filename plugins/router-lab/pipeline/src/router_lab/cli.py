"""`router-lab <command>`: JSON-lines events on stdout, human text on stderr, exit 0 only on `done`."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, NoReturn

from .client import DEFAULT_BASE_URL, KeyFileError, read_key, resolve_key_file
from .events import CommandError, Events
from .plan import DEFAULT_PLAN


class _Parser(argparse.ArgumentParser):
    def error(self, message: str) -> NoReturn:
        Events(self.prog.split()[-1]).error(f"usage: {message}")
        self.print_usage(sys.stderr)
        raise SystemExit(2)


def _mix(value: str) -> dict[str, Any]:
    text = value.strip()
    if not text.startswith("{"):
        text = Path(value).read_text(encoding="utf-8")
    mix = json.loads(text)
    if not isinstance(mix, dict):
        raise argparse.ArgumentTypeError("--mix must be a JSON object")
    return mix


def build_parser() -> argparse.ArgumentParser:
    p = _Parser(prog="router-lab", description=__doc__)
    sub = p.add_subparsers(dest="command", required=True, parser_class=_Parser)

    c = sub.add_parser("collect", help="sample candidate questions from the sources")
    c.add_argument("--run", type=Path, required=True)
    c.add_argument("--size", type=int, default=1500)
    c.add_argument("--seed", type=int, default=0)
    c.add_argument("--mix", type=_mix, default=None, help="JSON object (or a path to one): source -> weight or {weight, difficulty_weights}")

    a = sub.add_parser("answer", help="ask the plan's models; record answers, usage and cost")
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--key-file", default=None, help="file holding the TokenDance key (or TOKENDANCE_KEY_FILE)")
    a.add_argument("--budget-cny", type=float, required=True)
    a.add_argument("--plan", default=DEFAULT_PLAN)
    a.add_argument("--concurrency", type=int, default=8, help="TokenDance allows 10 concurrent requests per user")
    a.add_argument("--limit", type=int, default=None, help="answer only the first N candidates (pilot)")
    a.add_argument("--max-tokens", type=int, default=4096)
    a.add_argument("--redo-truncated", action="store_true", help="re-ask calls cut off at a smaller --max-tokens")
    a.add_argument("--base-url", default=DEFAULT_BASE_URL)

    lb = sub.add_parser("label", help="labels, splits, LlamaFactory files, outcomes and stats")
    lb.add_argument("--run", type=Path, required=True)
    lb.add_argument("--val-frac", type=float, default=0.1)
    lb.add_argument("--test-size", type=int, default=300)
    lb.add_argument("--seed", type=int, default=0)

    e = sub.add_parser("evaluate", help="replay recorded outcomes under each routing policy")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--predictions", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    g = e.add_mutually_exclusive_group()
    g.add_argument("--threshold", type=float, default=0.5)
    g.add_argument("--tune-on", choices=["val"], default=None)
    e.add_argument("--val-predictions", type=Path, default=None, help="val scores, when not in --predictions")
    e.add_argument("--max-acc-drop", type=float, default=0.0, help="accuracy below all-hy4 that tuning may accept")
    e.add_argument("--seed", type=int, default=0)

    b = sub.add_parser("baseline", help="write trivial predictions (zero, one, labels) for val and test")
    b.add_argument("--run", type=Path, required=True)
    b.add_argument("--kind", choices=["zero", "one", "labels"], required=True)
    b.add_argument("--out", type=Path, required=True)

    rg = sub.add_parser("regrade", help="rewrite answers.jsonl correctness with the current graders")
    rg.add_argument("--run", type=Path, required=True)

    s = sub.add_parser("serve", help="OpenAI-compatible routing gateway")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--router-url", required=True, help="OpenAI-compatible base URL of the router model")
    s.add_argument("--router-model", default="router")
    s.add_argument("--key-file", default=None)
    s.add_argument("--threshold", type=float, default=0.5)
    s.add_argument("--base-url", default=DEFAULT_BASE_URL)
    return p


def run_command(args: argparse.Namespace, events: Events) -> dict[str, Any]:
    if args.command == "collect":
        from .collect import collect

        return collect(args.run, args.size, args.seed, args.mix, events)
    if args.command == "answer":
        from .answer import answer

        return answer(
            args.run, args.key_file, args.budget_cny, args.plan, args.concurrency, args.limit, events,
            args.base_url, args.max_tokens, args.redo_truncated,
        )  # fmt: skip
    if args.command == "label":
        from .label import label

        return label(args.run, args.val_frac, args.test_size, args.seed, events)
    if args.command == "evaluate":
        from .evaluate import evaluate

        tune = args.tune_on
        return evaluate(args.run, args.predictions, args.out, args.threshold, tune, args.max_acc_drop, args.val_predictions, args.seed, events)
    if args.command == "baseline":
        from .baselines import baseline

        return baseline(args.run, args.kind, args.out, events)
    if args.command == "regrade":
        from .regrade import regrade

        return regrade(args.run, events)
    if args.command == "serve":
        from .serve import serve

        try:
            key = read_key(resolve_key_file(args.key_file))
        except KeyFileError as e:
            raise CommandError(str(e)) from None
        return serve(args.host, args.port, args.router_url, key, args.threshold, args.router_model, args.base_url, events)
    raise CommandError(f"unknown command {args.command!r}")


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    events = Events(args.command)
    try:
        summary = run_command(args, events)
    except CommandError as e:
        events.error(e.message, **e.fields)
        return 1
    except KeyboardInterrupt:
        events.error("aborted")
        return 130
    except Exception as e:  # noqa: BLE001 - every failure ends as one error event
        traceback.print_exc(file=sys.stderr)
        events.error(f"{type(e).__name__}: {e}"[:500])
        return 1
    events.done(**summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
