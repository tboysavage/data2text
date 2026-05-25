"""Pydantic schema definitions for inputs, outputs, and intermediate contracts."""

from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.faithfulness import (
    FaithfulnessReport,
    FaithfulnessViolation,
    FaithfulnessViolationSeverity,
)
from data_to_text_ai.schemas.input import IntakeResult, UploadedDataset, UserRequest
from data_to_text_ai.schemas.narrative import (
    ClaimType,
    ExtractedClaim,
    Finding,
    NarrativePlan,
    NarrativeSectionPlan,
)
from data_to_text_ai.schemas.output import (
    DataQualityReport,
    FinalDataBrief,
    ReproducibilityMetadata,
)
from data_to_text_ai.schemas.profile import ColumnProfile, DataProfile
from data_to_text_ai.schemas.questions import QuestionSpec, QuestionType
from data_to_text_ai.schemas.routing import Pathway, PathwayRoute

__all__ = [
    "ClaimType",
    "ColumnProfile",
    "DataProfile",
    "DataQualityReport",
    "EvidenceKind",
    "EvidencePack",
    "EvidenceSlice",
    "ExtractedClaim",
    "FaithfulnessReport",
    "FaithfulnessViolation",
    "FaithfulnessViolationSeverity",
    "FinalDataBrief",
    "Finding",
    "IntakeResult",
    "NarrativePlan",
    "NarrativeSectionPlan",
    "Pathway",
    "PathwayRoute",
    "QuestionSpec",
    "QuestionType",
    "ReproducibilityMetadata",
    "UploadedDataset",
    "UserRequest",
]
