"""Prompt text: the answering system prompt, the rendered question, and the router's instruction.

The rendered question is what a user would send. Both answering models receive it under the same
system prompt, and the router is trained on exactly that text, so a served request scores the same
string it learned from.
"""

from __future__ import annotations

import string
from typing import Any

ANSWER_SYSTEM_PROMPT = (
    "Think the question through, then give your final answer on its own last line in the form "
    "`Answer: <answer>`.\n"
    "- Multiple choice: the answer is the letter of the correct option only.\n"
    "- Numeric: give just the number, without units or thousands separators; use an exact form "
    "such as a fraction or a radical when the question calls for one.\n"
    "- Yes/no and other short answers: give the shortest exact answer.\n"
    "Write nothing after the Answer line."
)

ROUTER_INSTRUCTION = (
    "Rate how likely a small fast model is to answer this question wrong. "
    "Reply with one number between 0 and 1."
)

LETTERS = string.ascii_uppercase


def render_question(candidate: dict[str, Any]) -> str:
    """The user message: the question, then its options as `A. ...` when it has a choice list."""
    question = candidate["question"].strip()
    choices = candidate.get("choices")
    if not choices:
        return question
    lines = [f"{LETTERS[i]}. {str(choice).strip()}" for i, choice in enumerate(choices)]
    return question + "\n\n" + "\n".join(lines)


def router_user_message(question_text: str) -> str:
    """The router's user turn, as LlamaFactory builds it from an alpaca row: instruction + "\\n" + input."""
    return ROUTER_INSTRUCTION + "\n" + question_text


def format_difficulty(value: float) -> str:
    return f"{value:.2f}"
