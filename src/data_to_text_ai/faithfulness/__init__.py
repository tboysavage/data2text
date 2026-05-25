"""Faithfulness checks for grounding generated text in available tabular evidence."""

from data_to_text_ai.faithfulness.claim_parser import claims_from_findings, parse_claims_from_text
from data_to_text_ai.faithfulness.coverage import CoverageSettings, compute_grounded_claim_rate
from data_to_text_ai.faithfulness.release_gate import ReleaseGateResult, evaluate_release_gate
from data_to_text_ai.faithfulness.verifier import VerifierSettings, verify_claims

__all__ = [
    "CoverageSettings",
    "ReleaseGateResult",
    "VerifierSettings",
    "claims_from_findings",
    "compute_grounded_claim_rate",
    "evaluate_release_gate",
    "parse_claims_from_text",
    "verify_claims",
]
