"""The router's scorer (tools/score.py), its arithmetic without a model.

- The score is the expected value over the labels' values, weighted by their sequence probabilities
  renormalised over the labels: continuous, and in [0, 1].
- An answer is scored up to and including its end-of-turn token; a single-token label is read from
  the first answer token and must be one token.
- A long prompt keeps its head; the last user message is what is scored.
- Checkpoint selection ranks by validation AUC, computed as the evaluation does, and breaks a tie
  by validation loss.
"""

from __future__ import annotations

import importlib.util
import math
import sys
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parents[1] / "tools"
_spec = importlib.util.spec_from_file_location("router_lab_score", TOOLS / "score.py")
assert _spec and _spec.loader
score = importlib.util.module_from_spec(_spec)
sys.modules["router_lab_score"] = score
_spec.loader.exec_module(score)

VALUES = [0.0, 0.33, 0.67, 1.0]


def test_the_score_weights_each_label_by_its_renormalised_probability() -> None:
    s, probs = score.expected_score([math.log(0.4), math.log(0.1), math.log(0.1), math.log(0.2)], VALUES)
    assert [round(p, 6) for p in probs] == [0.5, 0.125, 0.125, 0.25]
    assert s == pytest.approx(0.125 * 0.33 + 0.125 * 0.67 + 0.25)


def test_the_score_is_the_same_for_shifted_log_probabilities() -> None:
    a, _ = score.expected_score([-1, -2, -3, -4], VALUES)
    b, _ = score.expected_score([-1001, -1002, -1003, -1004], VALUES)
    assert b == pytest.approx(a, abs=1e-12)
    assert score.expected_score([0, -80, -80, -80], VALUES)[0] == pytest.approx(0, abs=1e-12)
    with pytest.raises(ValueError):
        score.expected_score([0, 0], VALUES)


def test_what_is_scored() -> None:
    assert score.label_values(["0.00", "0.33", "0.67", "1.00"]) == VALUES
    assert score.cut_at_end([15, 13, 15, 15, 99, 198], 99) == [15, 13, 15, 15, 99]
    assert score.single_tokens(["0", "1"], [[15, 99], [16, 99]], 99) == [15, 16]
    with pytest.raises(ValueError):
        score.single_tokens(["0.33"], [[15, 13, 18, 18, 99]], 99)
    assert score.fit_prompt([1, 2, 3, 4, 5, 6], 2, 5) == [1, 2, 3]
    assert score.user_text([{"role": "user", "content": "first"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "last"}]) == "last"
    assert score.user_text([{"role": "user", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]}]) == "a\nb"
    assert score.row_text({"instruction": "Rate it.", "input": "What is 2 + 2?"}) == "Rate it.\nWhat is 2 + 2?"


def test_choosing_a_checkpoint_by_validation_auc() -> None:
    assert score.auc([0.1, 0.4, 0.35, 0.8], [False, False, True, True]) == 0.75
    assert score.auc([0.2, 0.9], [True, True]) is None
    assert score.cheap_wrong({"cheap": {"correct": False}}) is True
    pick = score.choose(
        [{"step": 29, "val_auc": 0.66, "eval_loss": 0.21}, {"step": 58, "val_auc": 0.66, "eval_loss": 0.19}, {"step": 87, "val_auc": 0.6, "eval_loss": 0.1}]
    )
    assert pick["step"] == 58
