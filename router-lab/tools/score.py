"""The router's score: the expected value over its labels, by teacher forcing.

For the label strings ("0.00", "0.33", "0.67", "1.00"), each is appended to the prompt as the
assistant's answer, up to and including its end-of-turn token, and the fine-tuned model's
log-probability of that whole sequence is summed. For single-token labels (the count target's
"0"-"3", the binary target's "0"/"1"), the first answer token's log-probabilities are read for
those tokens alone. Either way the probabilities, renormalised over the labels, weight the labels'
values:

    score = sum_k p(label_k | prompt) * value_k

The prompt and the answer are encoded by LlamaFactory's own template (qwen3_5, thinking off),
exactly as training encoded them, and the model is loaded by LlamaFactory's own loader (a LoRA
checkpoint on its base). It runs inside the llamafactory:router-lab image:

    python score.py predict --config score.json   scores dataset files into JSON lines
    python score.py serve --config score.json     an OpenAI-shaped scorer on a port
    python score.py select --config select.json   keeps a training run's best checkpoint by validation AUC

`serve` answers `POST /v1/chat/completions` with the score as the message content ("0.4213") and
the label probabilities in `router_probs`, and `GET /v1/models`. The pure functions at the top
need no torch, so they can be tested anywhere.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import shutil
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

LABELS = ["0.00", "0.33", "0.67", "1.00"]


def label_values(labels: list[str]) -> list[float]:
    """Each label's value: the number it spells."""
    return [float(label) for label in labels]


def expected_score(logprobs: list[float], values: list[float]) -> tuple[float, list[float]]:
    """The labels' sequence log-probabilities renormalised over the labels, and the expected value."""
    if not logprobs or len(logprobs) != len(values):
        raise ValueError("one log-probability per label")
    top = max(logprobs)
    weights = [math.exp(lp - top) for lp in logprobs]
    total = sum(weights)
    probs = [w / total for w in weights]
    score = sum(p * v for p, v in zip(probs, values))
    return min(1.0, max(0.0, score)), probs


def cut_at_end(ids: list[int], end_id: int) -> list[int]:
    """The answer's tokens up to and including its first end-of-turn token."""
    return ids[: ids.index(end_id) + 1] if end_id in ids else list(ids)


def single_tokens(labels: list[str], answers: list[list[int]], end_id: int) -> list[int]:
    """Each single-token label's token, checked: its answer must be that one token, then the end of turn."""
    tokens = []
    for label, answer in zip(labels, answers):
        if len(answer) != 2 or answer[1] != end_id:
            raise ValueError(f"label {label!r} is not one token: {answer}")
        tokens.append(answer[0])
    return tokens


def fit_prompt(prompt: list[int], answer_len: int, cutoff: int) -> list[int]:
    """The prompt cut as LlamaFactory cuts a training row: its head kept, room left for the answer."""
    room = max(1, cutoff - answer_len)
    return prompt[:room]


def auc(scores: list[float], positive: list[bool]) -> float | None:
    """Mann-Whitney AUC with average ranks for ties, as the pipeline's evaluation computes it."""
    pos = sum(positive)
    neg = len(positive) - pos
    if pos == 0 or neg == 0:
        return None
    order = sorted(range(len(scores)), key=lambda i: scores[i])
    ranks = [0.0] * len(scores)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and scores[order[j + 1]] == scores[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    rank_sum = sum(r for r, p in zip(ranks, positive) if p)
    return round((rank_sum - pos * (pos + 1) / 2) / (pos * neg), 4)


def cheap_wrong(outcome: dict[str, Any]) -> bool | None:
    """Whether the cheap tier's first sample was wrong: the positive class of the routing AUC."""
    for name in ("cheap", "low", "flash"):
        tier = outcome.get(name)
        if isinstance(tier, dict) and isinstance(tier.get("correct"), bool):
            return not tier["correct"]
    return None


def choose(candidates: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The checkpoint with the highest validation AUC; a tie goes to the lower validation loss, then the earlier step."""
    scored = [c for c in candidates if c.get("val_auc") is not None]
    if not scored:
        return None
    return min(scored, key=lambda c: (-c["val_auc"], c["eval_loss"] if c.get("eval_loss") is not None else math.inf, c["step"]))


def user_text(messages: list[dict[str, Any]]) -> str:
    """The last user message's text (a string, or the text parts of a list)."""
    for m in reversed(messages):
        if m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            return "\n".join(p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text")
    raise ValueError("no user message")


class Scorer:
    """The fine-tuned model and its template, scoring one prompt's labels per forward pass."""

    def __init__(self, config: dict[str, Any]) -> None:
        import torch
        if os.environ.get("ROUTER_LAB_BACKEND") == "npu":
            import torch_npu  # noqa: F401 — registers torch.npu
            if not torch.npu.is_available():
                raise RuntimeError("Ascend NPU runtime unavailable")
        from llamafactory.data import get_template_and_fix_tokenizer
        from llamafactory.hparams import get_infer_args
        from llamafactory.model import load_model, load_tokenizer

        self.torch = torch
        self.labels: list[str] = config.get("labels") or LABELS
        self.values: list[float] = config.get("values") or label_values(self.labels)
        self.first_token = bool(config.get("first_token"))
        self.cutoff = int(config.get("cutoff_len", 2048))
        args = {
            **config["model"],
            "template": config.get("template", "qwen3_5"),
            "enable_thinking": False,
            "infer_backend": "huggingface",
            "infer_dtype": "bfloat16",
            "trust_remote_code": False,
        }
        model_args, data_args, finetuning_args, _ = get_infer_args(args)
        module = load_tokenizer(model_args)
        self.tokenizer = module["tokenizer"]
        self.processor = module.get("processor")
        self.template = get_template_and_fix_tokenizer(self.tokenizer, data_args)
        self.model = load_model(self.tokenizer, model_args, finetuning_args, is_trainable=False)
        self.model.eval()
        if os.environ.get("ROUTER_LAB_BACKEND") == "npu":
            if next(self.model.parameters()).device.type != "npu":
                self.model.to("npu")
        elif next(self.model.parameters()).device.type == "cpu" and torch.cuda.is_available():
            self.model.to("cuda")
        self.device = next(self.model.parameters()).device
        self.end_id = self.tokenizer.convert_tokens_to_ids(self.template.stop_words[0]) if self.template.stop_words else self.tokenizer.eos_token_id
        self.lock = threading.Lock()

    def encode(self, text: str) -> tuple[list[int], list[list[int]]]:
        """The prompt's ids and each label's answer ids, as training encoded them."""
        answers: list[list[int]] = []
        prompt: list[int] = []
        for label in self.labels:
            messages = [{"role": "user", "content": text}, {"role": "assistant", "content": label}]
            messages = self.template.mm_plugin.process_messages(messages, [], [], [], self.processor)
            prompt, answer = self.template.encode_multiturn(self.tokenizer, messages)[0]
            answers.append(cut_at_end(answer, self.end_id))
        return fit_prompt(prompt, max(len(a) for a in answers), self.cutoff), answers

    def score(self, text: str) -> tuple[float, list[float], int]:
        """The expected value, the label probabilities and the prompt's length in tokens."""
        torch = self.torch
        prompt, answers = self.encode(text)
        if self.first_token:
            tokens = single_tokens(self.labels, answers, self.end_id)
            with self.lock, torch.inference_mode():
                out = self.model(input_ids=torch.tensor([prompt], device=self.device), logits_to_keep=1, use_cache=False)
                logp = torch.log_softmax(out.logits[0, -1, :].float(), dim=-1)
            score, probs = expected_score([float(logp[t]) for t in tokens], self.values)
            return score, probs, len(prompt)
        width = max(len(a) for a in answers)
        # Left-padded to one length, so every answer ends at the last position and only the last
        # width + 1 positions need logits (the vocabulary is 248k wide).
        rows = [prompt + a for a in answers]
        length = max(len(r) for r in rows)
        pad = self.tokenizer.pad_token_id if self.tokenizer.pad_token_id is not None else 0
        input_ids = torch.tensor([[pad] * (length - len(r)) + r for r in rows], device=self.device)
        mask = torch.tensor([[0] * (length - len(r)) + [1] * len(r) for r in rows], device=self.device)
        keep = width + 1
        with self.lock, torch.inference_mode():
            out = self.model(input_ids=input_ids, attention_mask=mask, logits_to_keep=keep, use_cache=False)
            logp = torch.log_softmax(out.logits[:, -keep:, :].float(), dim=-1)
        totals: list[float] = []
        for k, answer in enumerate(answers):
            n = len(answer)
            # The token at position length - n + i is predicted by the logits one position before.
            total = 0.0
            for i, token in enumerate(answer):
                total += float(logp[k, keep - n - 1 + i, token])
            totals.append(total)
        score, probs = expected_score(totals, self.values)
        return score, probs, len(prompt)


def row_text(row: dict[str, Any]) -> str:
    """An alpaca row's user turn, as LlamaFactory builds it: instruction, a newline, input."""
    instruction = str(row.get("instruction") or "")
    query = str(row.get("input") or "")
    return f"{instruction}\n{query}" if query else instruction


def predict(config: dict[str, Any]) -> None:
    scorer = Scorer(config)
    jobs = config["predict"]
    total = 0
    for job in jobs:
        with open(job["in"], encoding="utf-8") as f:
            total += len(json.load(f))
    done = 0
    t0 = time.monotonic()
    for job in jobs:
        with open(job["in"], encoding="utf-8") as f:
            rows = json.load(f)
        out_lines = []
        for i, row in enumerate(rows):
            score, probs, _ = scorer.score(row_text(row))
            out_lines.append(json.dumps({"index": i, "id": row.get("id"), "score": round(score, 6), "probs": [round(p, 6) for p in probs]}))
            done += 1
            if done % 50 == 0 or done == total:
                print(f"scored {done}/{total} in {time.monotonic() - t0:.0f}s", flush=True)
        os.makedirs(os.path.dirname(job["out"]), exist_ok=True)
        with open(job["out"], "w", encoding="utf-8") as f:
            f.write("\n".join(out_lines) + "\n")


def serve(config: dict[str, Any]) -> None:
    scorer = Scorer(config)
    labels = scorer.labels

    class Handler(BaseHTTPRequestHandler):
        def _send(self, status: int, body: dict[str, Any]) -> None:
            data = json.dumps(body).encode()
            self.send_response(status)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.rstrip("/") in ("/v1/models", "/health"):
                self._send(200, {"object": "list", "data": [{"id": "router", "object": "model", "owned_by": "router-lab"}]})
            else:
                self._send(404, {"error": {"message": "not found"}})

        def do_POST(self) -> None:  # noqa: N802
            if self.path.rstrip("/") != "/v1/chat/completions":
                self._send(404, {"error": {"message": "not found"}})
                return
            try:
                body = json.loads(self.rfile.read(int(self.headers.get("content-length") or 0)) or b"{}")
                score, probs, prompt_tokens = scorer.score(user_text(body.get("messages") or []))
            except (ValueError, KeyError, TypeError) as e:
                self._send(400, {"error": {"message": str(e)}})
                return
            self._send(
                200,
                {
                    "id": f"chatcmpl-{int(time.time() * 1000)}",
                    "object": "chat.completion",
                    "created": int(time.time()),
                    "model": body.get("model") or "router",
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": f"{score:.4f}"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": 0, "total_tokens": prompt_tokens},
                    "router_probs": dict(zip(labels, [round(p, 6) for p in probs])),
                },
            )

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            sys.stdout.write("%s %s\n" % (self.address_string(), format % args))
            sys.stdout.flush()

    port = int(config.get("port", 8000))
    print(f"router-lab scorer listening on 0.0.0.0:{port}", flush=True)
    ThreadingHTTPServer(("0.0.0.0", port), Handler).serve_forever()


def trainer_log(output_dir: str) -> tuple[dict[int, float], int | None]:
    """Each logged step's validation loss, and the last step, from LlamaFactory's trainer_log.jsonl."""
    losses: dict[int, float] = {}
    last: int | None = None
    try:
        with open(os.path.join(output_dir, "trainer_log.jsonl"), encoding="utf-8") as f:
            for line in f:
                row = json.loads(line) if line.strip() else {}
                step = row.get("current_steps")
                if not isinstance(step, int):
                    continue
                last = step if last is None else max(last, step)
                if isinstance(row.get("eval_loss"), (int, float)):
                    losses[step] = float(row["eval_loss"])
    except OSError:
        pass
    return losses, last


# The files of a checkpoint directory that are training state, not the model.
NOT_MODEL = re.compile(r"^(trainer_state\.json|training_args\.bin|rng_state.*|optimizer.*|scheduler.*)$")


def select(config: dict[str, Any]) -> None:
    """Scores every half-epoch checkpoint of a run on validation, keeps the best by validation AUC
    (ties by validation loss) as the run's model, and writes the comparison to selection.json."""
    import torch

    out_dir = config["output_dir"]
    record: dict[str, Any] = {"metric": "val_auc", "kept": None, "checkpoints": []}
    steps = sorted(
        (int(m.group(1)), name) for name in os.listdir(out_dir) if (m := re.fullmatch(r"checkpoint-(\d+)", name)) and os.path.isdir(os.path.join(out_dir, name))
    )
    outcomes = {}
    if os.path.exists(config["outcomes"]):
        with open(config["outcomes"], encoding="utf-8") as f:
            outcomes = {o["id"]: o for o in (json.loads(line) for line in f if line.strip())}
    with open(config["val"], encoding="utf-8") as f:
        rows = json.load(f)
    labelled = [(row, cheap_wrong(outcomes[row["id"]])) for row in rows if row.get("id") in outcomes]
    labelled = [(row, wrong) for row, wrong in labelled if wrong is not None]
    losses, last = trainer_log(out_dir)
    # The run's final model is in the output directory itself, a candidate like the others.
    candidates = [(step, os.path.join(out_dir, name)) for step, name in steps]
    if last is not None and last not in {step for step, _ in steps}:
        candidates.append((last, out_dir))
    if len(candidates) < 2 or not labelled:
        record["reason"] = "fewer than two checkpoints" if len(candidates) < 2 else "no validation outcomes"
        print(f"selection skipped: {record['reason']}; the last checkpoint is kept", flush=True)
    else:
        for step, path in candidates:
            model = {**config["model"], ("adapter_name_or_path" if config["model"].get("finetuning_type") == "lora" else "model_name_or_path"): path}
            scorer = Scorer({**config, "model": model})
            scores = [scorer.score(row_text(row))[0] for row, _ in labelled]
            value = auc(scores, [wrong for _, wrong in labelled])
            record["checkpoints"].append({"step": step, "val_auc": value, "eval_loss": losses.get(step)})
            print(f"checkpoint {step}: validation AUC {value}, validation loss {losses.get(step)}", flush=True)
            del scorer
            if os.environ.get("ROUTER_LAB_BACKEND") == "npu":
                torch.npu.empty_cache()
            else:
                torch.cuda.empty_cache()
        kept = choose(record["checkpoints"])
        if kept is not None:
            source = dict(candidates)[kept["step"]]
            if source != out_dir:
                for name in os.listdir(source):
                    if not NOT_MODEL.match(name) and os.path.isfile(os.path.join(source, name)):
                        shutil.copy2(os.path.join(source, name), os.path.join(out_dir, name))
            record["kept"] = kept
            print(f"kept checkpoint {kept['step']} (validation AUC {kept['val_auc']})", flush=True)
        for _, name in steps:
            shutil.rmtree(os.path.join(out_dir, name), ignore_errors=True)
    with open(os.path.join(out_dir, "selection.json"), "w", encoding="utf-8") as f:
        json.dump(record, f, indent=2)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["predict", "serve", "select"])
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    if args.command == "predict":
        predict(config)
    elif args.command == "select":
        select(config)
    else:
        serve(config)


if __name__ == "__main__":
    main()
