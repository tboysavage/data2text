"""Tests for the deterministic Pydantic eval harness."""

from __future__ import annotations

import json

import pytest

from data_to_text_ai.evals.cases import build_eval_cases
from data_to_text_ai.evals.evaluators import default_evaluators, evaluate_cases
from data_to_text_ai.evals.run_evals import main
from data_to_text_ai.schemas.routing import Pathway


def test_build_eval_cases_contains_required_scenarios() -> None:
    """The eval suite contains the expected regression scenarios."""

    cases = build_eval_cases()

    assert [case.case_id for case in cases] == [f"case-{index}" for index in range(1, 12)]
    assert [case.expected_route for case in cases] == [
        Pathway.GENERAL_DESCRIPTIVE_SUMMARY,
        Pathway.SEGMENT_COMPARISON,
        Pathway.TREND_SUMMARY,
        Pathway.ANOMALY_EXPLANATION,
        Pathway.PASSIVE_PREDICTION_COMMENTARY,
        Pathway.SEGMENT_COMPARISON,
        Pathway.DATA_QUALITY_NO_ANSWER,
        Pathway.GENERAL_DESCRIPTIVE_SUMMARY,
        Pathway.GENERAL_DESCRIPTIVE_SUMMARY,
        Pathway.GENERAL_DESCRIPTIVE_SUMMARY,
        Pathway.TARGETED_DESCRIPTIVE_INSIGHTS,
    ]
    assert [case.expected_no_answer for case in cases[6:10]] == [True, True, True, True]


def test_default_eval_suite_passes() -> None:
    """All default cases satisfy the custom evaluators."""

    results = evaluate_cases(build_eval_cases(), default_evaluators())

    failures = [
        (case_id, outcome.evaluator, outcome.reason)
        for case_id, outcomes in results.items()
        for outcome in outcomes
        if not outcome.passed
    ]
    assert failures == []


def test_run_evals_cli_json_summary(capsys: pytest.CaptureFixture[str]) -> None:
    """The eval CLI returns success and emits a machine-readable summary."""

    assert main(["--json"]) == 0
    captured = capsys.readouterr()
    payload = json.loads(captured.out)

    assert payload["passed"] is True
    assert payload["case_count"] == 11
    assert set(payload["results"]) == {f"case-{index}" for index in range(1, 12)}
