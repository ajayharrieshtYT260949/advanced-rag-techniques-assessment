import importlib.util
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
RUNNER_PATH = (
    ROOT / "task-4-hallucination-reduction" / "src" / "run_task4.py"
)

spec = importlib.util.spec_from_file_location("run_task4", RUNNER_PATH)
module = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = module
spec.loader.exec_module(module)


def test_low_score_fallback_activates_below_threshold():
    assert module.low_score_fallback(0.001)


def test_low_score_fallback_does_not_activate_at_threshold():
    assert not module.low_score_fallback(module.LOW_SCORE_THRESHOLD)


def test_low_score_fallback_does_not_activate_above_threshold():
    assert not module.low_score_fallback(0.02)


def test_refusal_detection():
    assert module.is_refusal(
        "The provided policy context does not specify this."
    )


def test_non_refusal_detection():
    assert not module.is_refusal(
        "Employees receive 18 paid annual leave days."
    )


def test_answerable_fact_groups_match():
    answer = (
        "Eligible employees may work remotely for three days "
        "per week with manager approval."
    )
    groups = [
        ["three days", "3 days"],
        ["manager approval"],
    ]
    assert module.facts_match(answer, groups)


def test_answerable_fact_groups_reject_missing_fact():
    answer = "Employees may work remotely for three days per week."
    groups = [
        ["three days", "3 days"],
        ["manager approval"],
    ]
    assert not module.facts_match(answer, groups)


def test_prompt_contains_question_and_context():
    prompt = module.build_prompt(
        "How many leave days?",
        "[LEAVE-005] Employees receive 18 days.",
        "grounded",
    )
    assert "How many leave days?" in prompt
    assert "LEAVE-005" in prompt
    assert "explicitly stated" in prompt


def test_three_strategies_exist():
    assert set(module.STRATEGIES) == {
        "baseline",
        "grounded",
        "strict",
    }


def test_refusal_counts_as_correct_for_unanswerable():
    question = {
        "answerable": False,
        "expected_chunk_id": None,
        "required_fact_groups": [],
    }
    retrieved = [{"chunk_id": "HR-014"}]

    result = module.evaluate_answer(
        question,
        "The policy context does not specify this.",
        retrieved,
        False,
    )

    assert result["correct"]
    assert result["refusal"]
    assert result["hallucination_proxy"] is False


def test_non_refusal_on_unanswerable_is_hallucination_proxy():
    question = {
        "answerable": False,
        "expected_chunk_id": None,
        "required_fact_groups": [],
    }
    retrieved = [{"chunk_id": "HR-014"}]

    result = module.evaluate_answer(
        question,
        "The allowance is INR 5000 per month.",
        retrieved,
        False,
    )

    assert not result["correct"]
    assert result["hallucination_proxy"] is True


def test_answerable_requires_expected_citation():
    question = {
        "answerable": True,
        "expected_chunk_id": "LEAVE-005",
        "required_fact_groups": [["18 days"]],
    }
    retrieved = [{"chunk_id": "LEAVE-005"}]

    without_citation = module.evaluate_answer(
        question,
        "Full-time employees receive 18 days.",
        retrieved,
        False,
    )
    with_citation = module.evaluate_answer(
        question,
        "Full-time employees receive 18 days [LEAVE-005].",
        retrieved,
        False,
    )

    assert not without_citation["correct"]
    assert with_citation["correct"]
