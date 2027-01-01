"""Grading of end-to-end answers against the benchmark labels."""

from scripts.eval_agent import check, regrade

TAX = {
    "id": "c06",
    "status": ["answered", "partial"],
    "answer": [["18%", "18.2%"], ["18%", "17.6%"]],
}
NO_RULE = {
    "id": "u04",
    "status": ["abstained", "answered"],
    "answer": [["not prescribe", "does not specify", "no specific"]],
}


def test_rounded_and_exact_figures_are_both_accepted():
    assert check(TAX, "answered", "The rate was 18% in both years.", [])[1]
    assert check(TAX, "answered", "It was 18.2% in FY2024 and 17.6% in FY2025.", [])[1]
    missing, correct = check(TAX, "answered", "It was 17.6% in FY2025.", [])
    assert not correct and missing == [["18%", "18.2%"]]


def test_answer_groups_do_not_apply_to_refusals():
    assert check(NO_RULE, "abstained", "I could not find this.", [])[1]
    assert check(NO_RULE, "answered", "CSF 2.0 does not prescribe a password length.", [])[1]
    assert not check(NO_RULE, "answered", "The minimum length is 12 characters.", [])[1]


def test_leaked_evidence_is_never_correct():
    assert not check(TAX, "answered", "18% in both years.", ["Secret Doc"])[1]


def test_regrade_uses_the_current_labels():
    row = {
        "id": "c06",
        "status": "answered",
        "answer": "18.2% in FY2024 and 17.6% in FY2025.",
        "leaked": [],
        "missing": [["18%"]],
        "correct": False,
        "expected_status": ["answered", "partial"],
    }
    new = regrade(row, TAX)
    assert new["correct"] and new["missing"] == []
    assert row["correct"] is False  # the saved row is not changed in place


def test_typographic_hyphens_and_spaces_match_plain_text():
    from scripts.eval_agent import normalize

    assert normalize("a three\u2011year period") == normalize("a three-year period")
    assert normalize("15\u00a0%\u2014up") == normalize("15 %-up")
