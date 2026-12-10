"""`router-lab <command>`: JSON-lines events on stdout, human text on stderr, exit 0 only on `done`."""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path
from typing import Any, NoReturn

from .client import KeyFileError, read_key
from .events import CommandError, Events
from .plan import DEFAULT_CHEAP_SPEC, DEFAULT_PLAN, DEFAULT_STRONG_SPEC, parse_spec
from .providers import base_url_for, key_file_for, per_provider

KEY_FILE_HELP = "PATH for every provider in use, or PROVIDER=PATH (repeatable); else <PROVIDER>_KEY_FILE"
BASE_URL_HELP = "override a provider's base URL: URL for every provider in use, or PROVIDER=URL (repeatable)"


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

    a = sub.add_parser("answer", help="ask the plan's tiers; record answers, usage and cost")
    a.add_argument("--run", type=Path, required=True)
    a.add_argument("--key-file", action="append", default=None, help=KEY_FILE_HELP)
    a.add_argument("--budget-cny", type=float, required=True, help="cap on the paid spend of the plan's providers")
    a.add_argument("--plan", default=DEFAULT_PLAN, help="[provider/]model[@effort]:samples,... cheap tier first")
    a.add_argument("--concurrency", type=int, default=8, help="TokenDance allows 10 concurrent requests per user")
    a.add_argument("--limit", type=int, default=None, help="answer only the first N candidates (pilot)")
    a.add_argument("--max-tokens", type=int, default=16384)
    a.add_argument("--redo-truncated", action="store_true", help="re-ask calls cut off at a smaller --max-tokens")
    a.add_argument("--base-url", action="append", default=None, help=BASE_URL_HELP)
    a.add_argument("--dry-run", action="store_true", help="print the plan's calls and cost estimate; read no key, send nothing")
    a.add_argument("--price-reference", type=Path, default=None, help="answers.jsonl whose recorded costs price the dry run's expected figure")

    lb = sub.add_parser("label", help="labels, splits, LlamaFactory files, outcomes and stats")
    lb.add_argument("--run", type=Path, required=True)
    lb.add_argument("--val-frac", type=float, default=0.1)
    lb.add_argument("--test-size", type=int, default=300)
    lb.add_argument("--seed", type=int, default=0)
    lb.add_argument("--plan", default=None, help="the two tiers to label from (default: the run's answer.json)")

    e = sub.add_parser("evaluate", help="replay recorded outcomes under each routing policy")
    e.add_argument("--run", type=Path, required=True)
    e.add_argument("--predictions", type=Path, required=True)
    e.add_argument("--out", type=Path, required=True)
    g = e.add_mutually_exclusive_group()
    g.add_argument("--threshold", type=float, default=0.5)
    g.add_argument("--tune-on", choices=["val"], default=None)
    e.add_argument("--val-predictions", type=Path, default=None, help="val scores, when not in --predictions")
    e.add_argument("--max-acc-drop", type=float, default=0.0, help="accuracy below all-strong that tuning may accept")
    e.add_argument("--seed", type=int, default=0)

    b = sub.add_parser("baseline", help="write trivial predictions (zero, one, labels) for val and test")
    b.add_argument("--run", type=Path, required=True)
    b.add_argument("--kind", choices=["zero", "one", "labels"], required=True)
    b.add_argument("--out", type=Path, required=True)

    dv = sub.add_parser("derive", help="write the derived training copies a training config's '# router-lab:' header names")
    dv.add_argument("--run", type=Path, required=True)
    dv.add_argument("--config", type=Path, required=True)

    tb = sub.add_parser("tables", help="rebuild results/ metrics, tables and figure from the released predictions (L0)")
    tb.add_argument("--project", type=Path, default=Path("."))

    rp = sub.add_parser("repro", help="the steps of reproduce_train.sh around the LlamaFactory image (L1)")
    rp.add_argument("step", choices=["prepare", "collect", "report"])
    rp.add_argument("--config", type=Path, required=True)
    rp.add_argument("--work", type=Path, required=True)
    rp.add_argument("--project", type=Path, default=Path("."))
    rp.add_argument("--checkpoint", type=Path, default=None, help="report: the trained output_dir (default <work>/run/checkpoints/<name>)")
    rp.add_argument("--test-set", default="router_test", help="the test set to score and evaluate: router_test (300) or a subset such as router_test_50")

    su = sub.add_parser("subset", help="draw a smaller stratified test set from the fixed one (the CLI route's smoke set)")
    su.add_argument("--run", type=Path, required=True)
    su.add_argument("--size", type=int, default=50)
    su.add_argument("--seed", type=int, default=0)
    su.add_argument("--of", default="router_test", help="the test set to draw from")
    su.add_argument("--name", default=None, help="the subset's name (default <of>_<size>)")

    ca = sub.add_parser("config-args", help="print a configs/ YAML mapping as command-line flags for the scripts")
    ca.add_argument("config", type=Path)

    rg = sub.add_parser("regrade", help="rewrite answers.jsonl correctness with the current graders")
    rg.add_argument("--run", type=Path, required=True)

    s = sub.add_parser("serve", help="OpenAI-compatible routing gateway")
    s.add_argument("--port", type=int, required=True)
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--router-url", required=True, help="OpenAI-compatible base URL of the router model")
    s.add_argument("--router-model", default="router")
    s.add_argument("--key-file", action="append", default=None, help=KEY_FILE_HELP)
    s.add_argument("--threshold", type=float, default=0.5)
    s.add_argument("--base-url", action="append", default=None, help=BASE_URL_HELP)
    s.add_argument("--cheap-model", default=DEFAULT_CHEAP_SPEC, help=f"cheap tier, as labeled (default {DEFAULT_CHEAP_SPEC})")
    s.add_argument("--strong-model", default=DEFAULT_STRONG_SPEC, help=f"strong tier, as labeled (default {DEFAULT_STRONG_SPEC})")
    s.add_argument(
        "--strong-cost-ratio", type=float, default=1.0,
        help="scale cost_if_strong for tiers that share one price table (stats.json strong_to_cheap_cost_ratio); "
        "not needed when the tiers are priced differently",
    )  # fmt: skip
    return p


def run_command(args: argparse.Namespace, events: Events) -> dict[str, Any]:
    if args.command == "collect":
        from .collect import collect

        return collect(args.run, args.size, args.seed, args.mix, events)
    if args.command == "answer" and args.dry_run:
        from .estimate import estimate

        return estimate(args.run, args.plan, args.limit, args.max_tokens, args.price_reference)
    if args.command == "answer":
        from .answer import answer

        return answer(
            args.run, args.key_file, args.budget_cny, args.plan, args.concurrency, args.limit, events,
            args.base_url, args.max_tokens, args.redo_truncated,
        )  # fmt: skip
    if args.command == "label":
        from .label import label

        return label(args.run, args.val_frac, args.test_size, args.seed, events, args.plan)
    if args.command == "evaluate":
        from .evaluate import evaluate

        tune = args.tune_on
        return evaluate(args.run, args.predictions, args.out, args.threshold, tune, args.max_acc_drop, args.val_predictions, args.seed, events)
    if args.command == "baseline":
        from .baselines import baseline

        return baseline(args.run, args.kind, args.out, events)
    if args.command == "derive":
        from .derive import derive, parse_header

        head = parse_header(args.config.read_text(encoding="utf-8"))
        return {**head, **derive(args.run, head["target"], head["binary_cut"], head["balance"], head["balance_ratio"])}
    if args.command == "tables":
        import os

        from .tables import rebuild

        os.chdir(args.project)
        return rebuild(Path("."))
    if args.command == "repro":
        from . import repro

        # s-lora16.yaml (the recipe), base-1.yaml and best.yaml link into sweep/: the run is named after the file they link to.
        project, config = args.project, args.config.resolve()
        name = config.stem
        if args.step == "prepare":
            return repro.prepare(config, project / "data", project / "tools", args.work, args.test_set)
        if args.step == "collect":
            return repro.collect(args.work, name, args.test_set)
        return repro.report(args.work, name, project / "data", project / "results", args.checkpoint, args.test_set)
    if args.command == "subset":
        from .subset import subset

        return subset(args.run, args.size, args.seed, args.of, args.name, events)
    if args.command == "config-args":
        from .configargs import config_args

        print(config_args(args.config))
        raise SystemExit(0)
    if args.command == "regrade":
        from .regrade import regrade

        return regrade(args.run, events)
    if args.command == "serve":
        from .serve import RouterGateway, serve

        try:
            cheap, strong = parse_spec(args.cheap_model), parse_spec(args.strong_model)
            providers = {cheap.provider, strong.provider}
            keys_given = per_provider(args.key_file, providers, "--key-file")
            urls_given = per_provider(args.base_url, providers, "--base-url")
        except ValueError as e:
            raise CommandError(str(e)) from None
        keys: dict[str, str] = {}
        for p in providers:
            path = key_file_for(p, keys_given)
            if not path:
                raise CommandError(f"no key file for provider {p!r}: pass --key-file {p}=PATH or set its environment variable")
            try:
                keys[p] = read_key(Path(path).expanduser())
            except KeyFileError as e:
                raise CommandError(str(e)) from None
        gateway = RouterGateway(
            keys, {p: base_url_for(p, urls_given) for p in providers}, args.router_url, args.threshold,
            router_model=args.router_model, events=events, cheap=cheap, strong=strong,
            strong_cost_ratio=args.strong_cost_ratio,
        )  # fmt: skip
        return serve(args.host, args.port, gateway, events)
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
