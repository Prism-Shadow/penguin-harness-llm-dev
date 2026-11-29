"""The router's score: the expected value over the label strings, by teacher forcing.

For a question, each label string ("0.00", "0.33", "0.67", "1.00") is appended to the prompt as
the assistant's answer, up to and including its end-of-turn token, and the fine-tuned model's
log-probability of that whole sequence is summed. The probabilities, renormalised over the labels,
weight the labels' values:

    score = sum_k p(label_k | prompt) * value_k

The prompt and the answer are encoded by LlamaFactory's own template (qwen3_5, thinking off),
exactly as training encoded them, and the model is loaded by LlamaFactory's own loader (a LoRA
checkpoint on its base). It runs inside the llamafactory:router-lab image:

    python score.py predict --config score.json   scores dataset files into JSON lines
    python score.py serve --config score.json     an OpenAI-shaped scorer on a port

`serve` answers `POST /v1/chat/completions` with the score as the message content ("0.4213") and
the label probabilities in `router_probs`, and `GET /v1/models`. The pure functions at the top
need no torch, so they can be tested anywhere.
"""

from __future__ import annotations

import argparse
import json
import math
import os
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


def fit_prompt(prompt: list[int], answer_len: int, cutoff: int) -> list[int]:
    """The prompt cut as LlamaFactory cuts a training row: its head kept, room left for the answer."""
    room = max(1, cutoff - answer_len)
    return prompt[:room]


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
        from llamafactory.data import get_template_and_fix_tokenizer
        from llamafactory.hparams import get_infer_args
        from llamafactory.model import load_model, load_tokenizer

        self.torch = torch
        self.labels: list[str] = config.get("labels") or LABELS
        self.values = label_values(self.labels)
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
        if next(self.model.parameters()).device.type == "cpu" and torch.cuda.is_available():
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=["predict", "serve"])
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    with open(args.config, encoding="utf-8") as f:
        config = json.load(f)
    if args.command == "predict":
        predict(config)
    else:
        serve(config)


if __name__ == "__main__":
    main()
