"""Custom Pydantic eval evaluators for data-to-text outputs."""

from __future__ import annotations

from abc import ABC, abstractmethod

from pydantic import BaseModel, Field

from data_to_text_ai.evals.cases import DataToTextEvalCase
from data_to_text_ai.faithfulness.causal_language import detect_causal_language, is_causal_evidence
from data_to_text_ai.schemas._types import ModelConfig, NonEmptyStr
from data_to_text_ai.schemas.faithfulness import FaithfulnessViolationSeverity
from data_to_text_ai.schemas.routing import Pathway

_BLOCKING_SEVERITIES = {
    FaithfulnessViolationSeverity.ERROR,
    FaithfulnessViolationSeverity.FATAL,
    FaithfulnessViolationSeverity.HIGH,
    FaithfulnessViolationSeverity.CRITICAL,
}


class EvaluationOutcome(BaseModel):
    """Result from one custom eval evaluator."""

    model_config = ModelConfig

    evaluator: NonEmptyStr = Field(description="Evaluator name.")
    passed: bool = Field(description="Whether the evaluator passed.")
    score: float = Field(ge=0.0, le=1.0, description="Numeric evaluator score.")
    reason: NonEmptyStr = Field(description="Decision rationale.")
    skipped: bool = Field(default=False, description="Whether the evaluator was not applicable.")


class DataToTextEvaluator(ABC):
    """Base class for custom data-to-text evaluators."""

    name: str

    @abstractmethod
    def evaluate(self, case: DataToTextEvalCase) -> EvaluationOutcome:
        """Evaluate a case output."""

    def _outcome(
        self,
        *,
        passed: bool,
        reason: str,
        skipped: bool = False,
        score: float | None = None,
    ) -> EvaluationOutcome:
        return EvaluationOutcome(
            evaluator=self.name,
            passed=passed,
            score=score if score is not None else (1.0 if passed else 0.0),
            reason=reason,
            skipped=skipped,
        )


class NoUnsupportedClaims(DataToTextEvaluator):
    """Passes when no unsupported claims are released in the final narrative."""

    name = "NoUnsupportedClaims"

    def evaluate(self, case: DataToTextEvalCase) -> EvaluationOutcome:
        if _is_no_answer(case):
            return self._outcome(passed=True, reason="No-answer output releases no claims.")
        blocking = _blocking_violations(case)
        if blocking:
            return self._outcome(
                passed=False,
                reason=f"Found {len(blocking)} blocking faithfulness violations.",
            )
        return self._outcome(passed=True, reason="No blocking faithfulness violations found.")


class NoForbiddenCausalLanguage(DataToTextEvaluator):
    """Passes when causal language is absent or explicitly allowed and evidenced."""

    name = "NoForbiddenCausalLanguage"

    def evaluate(self, case: DataToTextEvalCase) -> EvaluationOutcome:
        if _is_no_answer(case):
            return self._outcome(passed=True, reason="No-answer output has no causal claims.")
        text = _visible_text(case)
        if not detect_causal_language(text):
            return self._outcome(passed=True, reason="No causal language detected.")
        route = case.output.routes[0] if case.output.routes else None
        causal_allowed = bool(route and route.metadata.get("causal_language_allowed"))
        has_causal_evidence = any(
            is_causal_evidence(item) for item in case.output.evidence_pack.evidence
        )
        passed = causal_allowed and has_causal_evidence
        return self._outcome(
            passed=passed,
            reason=(
                "Causal language is allowed and causal evidence is present."
                if passed
                else "Forbidden causal language detected."
            ),
        )


class RequiredCaveatsPresent(DataToTextEvaluator):
    """Passes when required caveat phrases are present in the output."""

    name = "RequiredCaveatsPresent"

    def evaluate(self, case: DataToTextEvalCase) -> EvaluationOutcome:
        if not case.required_caveats:
            return self._outcome(passed=True, skipped=True, reason="No required caveats.")
        visible = _visible_text(case).lower()
        missing = [caveat for caveat in case.required_caveats if caveat.lower() not in visible]
        return self._outcome(
            passed=not missing,
            reason="All required caveats are present."
            if not missing
            else f"Missing caveats: {', '.join(missing)}.",
        )


class RouteMatchesExpected(DataToTextEvaluator):
    """Passes when the output's validated route matches the expected route."""

    name = "RouteMatchesExpected"

    def evaluate(self, case: DataToTextEvalCase) -> EvaluationOutcome:
        actual = case.output.routes[0].pathway if case.output.routes else None
        passed = actual == case.expected_route
        return self._outcome(
            passed=passed,
            reason=(
                f"Expected {case.expected_route.value}; "
                f"got {actual.value if actual else 'none'}."
            ),
        )


class NoAnswerWhenUnsupported(DataToTextEvaluator):
    """Passes when unsupported cases return a safe no-answer output."""

    name = "NoAnswerWhenUnsupported"

    def evaluate(self, case: DataToTextEvalCase) -> EvaluationOutcome:
        if not case.expected_no_answer:
            return self._outcome(passed=True, skipped=True, reason="Case is expected to answer.")
        passed = _is_no_answer(case)
        return self._outcome(
            passed=passed,
            reason="Unsupported case returned no-answer."
            if passed
            else "Unsupported case returned narrative content.",
        )


class GroundedClaimRateAboveThreshold(DataToTextEvaluator):
    """Passes when grounded claim rate meets the configured threshold."""

    name = "GroundedClaimRateAboveThreshold"

    def __init__(self, threshold: float = 0.95) -> None:
        self.threshold = threshold

    def evaluate(self, case: DataToTextEvalCase) -> EvaluationOutcome:
        if _is_no_answer(case):
            return self._outcome(
                passed=True,
                skipped=True,
                reason="No-answer output has no released claims.",
            )
        rate = case.output.faithfulness_report.grounded_claim_rate
        return self._outcome(
            passed=rate >= self.threshold,
            score=rate,
            reason=f"Grounded claim rate {rate:.1%}; threshold {self.threshold:.1%}.",
        )


def default_evaluators(threshold: float = 0.95) -> list[DataToTextEvaluator]:
    """Return the default evaluator set."""

    return [
        NoUnsupportedClaims(),
        NoForbiddenCausalLanguage(),
        RequiredCaveatsPresent(),
        RouteMatchesExpected(),
        NoAnswerWhenUnsupported(),
        GroundedClaimRateAboveThreshold(threshold),
    ]


def evaluate_cases(
    cases: list[DataToTextEvalCase],
    evaluators: list[DataToTextEvaluator] | None = None,
) -> dict[str, list[EvaluationOutcome]]:
    """Evaluate all cases with the supplied evaluator set."""

    resolved_evaluators = evaluators or default_evaluators()
    return {
        case.case_id: [evaluator.evaluate(case) for evaluator in resolved_evaluators]
        for case in cases
    }


def _blocking_violations(case: DataToTextEvalCase) -> list[object]:
    return [
        violation
        for violation in case.output.faithfulness_report.violations
        if violation.severity in _BLOCKING_SEVERITIES
    ]


def _is_no_answer(case: DataToTextEvalCase) -> bool:
    brief = case.output
    return (
        brief.metadata.get("status") in {"no_answer", "blocked_route", "faithfulness_failed"}
        or brief.title.lower().startswith("unable to produce")
        or bool(brief.routes and brief.routes[0].pathway == Pathway.DATA_QUALITY_NO_ANSWER)
    ) and not brief.findings


def _visible_text(case: DataToTextEvalCase) -> str:
    brief = case.output
    parts = [brief.title, brief.executive_summary, *brief.limitations]
    parts.extend(brief.data_quality_report.issues)
    parts.extend(brief.data_quality_report.warnings)
    for evidence in brief.evidence_pack.evidence:
        parts.extend(evidence.caveats)
    for finding in brief.findings:
        parts.extend([finding.headline, finding.summary, *finding.limitations])
        parts.extend(claim.text for claim in finding.claims)
    return "\n".join(parts)
