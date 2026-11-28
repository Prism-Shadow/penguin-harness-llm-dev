"""The rule graders on answer text shaped like real model output."""

from __future__ import annotations

import pytest

from router_lab.grade import MISSING, OK, UNPARSEABLE, extract_final_answer, grade

MC = {"answer_type": "mc", "answer": "C", "choices": ["w", "x", "y", "z"]}
MC_INLINE = {"answer_type": "mc", "answer": "D"}  # WebInstruct: options live in the question text


def num(gold: str, rel_tol: float | None = None) -> dict:
    c = {"answer_type": "numeric", "answer": gold}
    if rel_tol:
        c["rel_tol"] = rel_tol
    return c


class TestAnswerLine:
    def test_reads_the_last_answer_line(self) -> None:
        text = "First I thought Answer: 3 might work.\nAnswer: 4\n\nWait, recheck.\nAnswer: 5"
        assert extract_final_answer(text) == "5"

    def test_strips_markdown_boxes_and_math_delimiters(self) -> None:
        assert extract_final_answer("so\n**Answer:** $\\boxed{\\frac{14}{3}}$") == "\\frac{14}{3}"
        assert extract_final_answer("Final Answer: **C**.") == "C"

    def test_value_on_the_next_line(self) -> None:
        assert extract_final_answer("Reasoning...\nAnswer:\n\n72") == "72"

    def test_no_answer_line_is_missing(self) -> None:
        assert extract_final_answer("The answer is 72.") is None
        g = grade(num("72"), extract_final_answer("The answer is 72."))
        assert (g.correct, g.status) == (False, MISSING)


class TestMultipleChoice:
    @pytest.mark.parametrize("reply", ["Answer: C", "Answer: (C)", "Answer: C. y", "**Answer: c**", "Answer: \\boxed{C}"])
    def test_letter_forms_match(self, reply: str) -> None:
        g = grade(MC, extract_final_answer(reply))
        assert (g.correct, g.status) == (True, OK)

    def test_wrong_letter_is_wrong_not_a_format_miss(self) -> None:
        g = grade(MC, extract_final_answer("Answer: B"))
        assert (g.correct, g.status) == (False, OK)

    def test_option_text_instead_of_a_letter_is_unparseable(self) -> None:
        g = grade(MC, extract_final_answer("Answer: None of the above"))
        assert (g.correct, g.status) == (False, UNPARSEABLE)

    def test_letter_beyond_the_choice_list_is_unparseable(self) -> None:
        g = grade(MC, extract_final_answer("Answer: F"))
        assert (g.correct, g.status) == (False, UNPARSEABLE)

    def test_inline_options_accept_lowercase(self) -> None:
        assert grade(MC_INLINE, extract_final_answer("Answer: d")).correct


class TestNumeric:
    @pytest.mark.parametrize(
        ("gold", "reply"),
        [
            ("72", "Answer: 72"),
            ("72", "Answer: 72.0"),
            ("\\frac{14}{3}", "Answer: 14/3"),
            ("\\frac{14}{3}", "Answer: $\\dfrac{14}{3}$"),
            ("336^\\circ", "Answer: 336"),
            ("10\\%", "Answer: 10"),
            ("\\sqrt{51}", "Answer: $\\sqrt{51}$"),
            ("49π/30", "Answer: \\frac{49\\pi}{30}"),
            ("1250", "Answer: 1,250"),
            ("2.36\\times 10^{-5}", "Answer: 2.36e-5"),
        ],
    )
    def test_equivalent_forms_match(self, gold: str, reply: str) -> None:
        g = grade(num(gold), extract_final_answer(reply))
        assert (g.correct, g.status) == (True, OK)

    def test_scientific_notation_is_not_read_as_its_first_number(self) -> None:
        assert not grade(num("10"), extract_final_answer("Answer: 1.2 \\times 10^{5}")).correct
        assert grade(num("120000"), extract_final_answer("Answer: 1.2 \\times 10^{5}")).correct

    def test_exact_gold_rejects_a_rounded_decimal(self) -> None:
        assert not grade(num("\\frac{14}{3}"), extract_final_answer("Answer: 4.67")).correct

    def test_units_are_tolerated_on_the_answer_line(self) -> None:
        assert grade(num("65.38", 0.01), extract_final_answer("Answer: $65.38 dollars")).correct

    def test_rel_tol_accepts_rounding_but_not_a_different_value(self) -> None:
        assert grade(num("65.38", 0.01), extract_final_answer("Answer: 65.4")).correct
        assert not grade(num("65.38", 0.01), extract_final_answer("Answer: 70")).correct

    def test_rel_tol_compares_an_exact_form_by_value(self) -> None:
        assert grade(num("7.08", 0.01), extract_final_answer("Answer: 10^{17/20}")).correct
        assert not grade(num("7.08"), extract_final_answer("Answer: 10^{17/20}")).correct

    def test_percent_gold_accepts_both_spellings(self) -> None:
        gold = num("85.39\\%", 0.01)
        for reply in ("Answer: 85.39", "Answer: 85.4%", "Answer: 0.8539"):
            assert grade(gold, extract_final_answer(reply)).correct, reply
        assert not grade(gold, extract_final_answer("Answer: 8.5")).correct

    def test_prose_is_unparseable(self) -> None:
        g = grade(num("72"), extract_final_answer("Answer: it cannot be determined"))
        assert not g.correct


class TestShort:
    def test_yes_no_and_true_false_are_one_vocabulary(self) -> None:
        gold = {"answer_type": "short", "answer": "True"}
        assert grade(gold, extract_final_answer("Answer: Yes.")).correct
        assert not grade(gold, extract_final_answer("Answer: no")).correct

    def test_non_boolean_reply_to_a_boolean_gold_is_unparseable(self) -> None:
        g = grade({"answer_type": "short", "answer": "No"}, extract_final_answer("Answer: maybe"))
        assert (g.correct, g.status) == (False, UNPARSEABLE)
