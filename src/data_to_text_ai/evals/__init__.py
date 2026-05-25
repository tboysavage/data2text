"""Evaluation harnesses for measuring quality, grounding, and regression behavior."""

from data_to_text_ai.evals.cases import DataToTextEvalCase, build_eval_cases
from data_to_text_ai.evals.evaluators import (
    EvaluationOutcome,
    GroundedClaimRateAboveThreshold,
    NoAnswerWhenUnsupported,
    NoForbiddenCausalLanguage,
    NoUnsupportedClaims,
    RequiredCaveatsPresent,
    RouteMatchesExpected,
    default_evaluators,
    evaluate_cases,
)

__all__ = [
    "DataToTextEvalCase",
    "EvaluationOutcome",
    "GroundedClaimRateAboveThreshold",
    "NoAnswerWhenUnsupported",
    "NoForbiddenCausalLanguage",
    "NoUnsupportedClaims",
    "RequiredCaveatsPresent",
    "RouteMatchesExpected",
    "build_eval_cases",
    "default_evaluators",
    "evaluate_cases",
]
