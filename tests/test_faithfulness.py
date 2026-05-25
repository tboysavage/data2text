"""Tests for deterministic faithfulness verification."""

from __future__ import annotations

from data_to_text_ai.faithfulness.coverage import CoverageSettings
from data_to_text_ai.faithfulness.release_gate import evaluate_release_gate
from data_to_text_ai.faithfulness.verifier import verify_claims
from data_to_text_ai.schemas.evidence import EvidenceKind, EvidencePack, EvidenceSlice
from data_to_text_ai.schemas.faithfulness import FaithfulnessReport, FaithfulnessViolationSeverity
from data_to_text_ai.schemas.narrative import ClaimType, ExtractedClaim
from data_to_text_ai.schemas.profile import ColumnProfile, DataProfile
from data_to_text_ai.schemas.routing import Pathway, PathwayRoute


def make_evidence(
    evidence_id: str,
    *,
    values: dict[str, str | int | float | bool | None],
    calculation: str = "deterministic test calculation",
    source_columns: list[str] | None = None,
    kind: EvidenceKind = EvidenceKind.AGGREGATE,
    row_filter: str | None = None,
) -> EvidenceSlice:
    """Build a valid test evidence slice."""

    columns = source_columns or ["revenue", "customer_segment"]
    return EvidenceSlice(
        evidence_id=evidence_id,
        kind=kind,
        dataset_id="dataset-1",
        title=f"Evidence {evidence_id}",
        columns=columns,
        source_columns=columns,
        row_count=10,
        calculation=calculation,
        caveats=["Test evidence."],
        row_filter=row_filter,
        values=values,
    )


def make_pack(evidence: list[EvidenceSlice]) -> EvidencePack:
    """Build a valid test evidence pack."""

    return EvidencePack(pack_id="pack-1", dataset_id="dataset-1", evidence=evidence)


def make_claim(text: str, evidence_ids: list[str]) -> ExtractedClaim:
    """Build a valid extracted claim."""

    return ExtractedClaim(
        claim_id="claim-1",
        text=text,
        claim_type=ClaimType.DESCRIPTIVE,
        evidence_ids=evidence_ids,
        confidence=0.9,
    )


def make_route(*, causal_language_allowed: bool = False) -> PathwayRoute:
    """Build a validated route for verifier tests."""

    return PathwayRoute(
        route_id="route-1",
        question_id="question-1",
        pathway=Pathway.GENERAL_DESCRIPTIVE_SUMMARY,
        rationale="Test route.",
        confidence=0.9,
        metadata={"causal_language_allowed": causal_language_allowed},
    )


def make_profile() -> DataProfile:
    """Build a profile that contains the expected columns and entity samples."""

    return DataProfile(
        dataset_id="dataset-1",
        row_count=10,
        column_count=2,
        missing_rate=0.0,
        columns=[
            ColumnProfile(
                column_name="customer_segment",
                semantic_type="categorical",
                row_count=10,
                non_null_count=10,
                null_count=0,
                distinct_count=2,
                missing_rate=0.0,
                sample_values=["Enterprise", "SMB"],
            ),
            ColumnProfile(
                column_name="revenue",
                semantic_type="numeric",
                row_count=10,
                non_null_count=10,
                null_count=0,
                distinct_count=10,
                missing_rate=0.0,
            ),
        ],
    )


def check_types(report: FaithfulnessReport) -> set[str]:
    """Return check_type metadata values from a faithfulness report-like object."""

    return {str(violation.metadata["check_type"]) for violation in report.violations}


def test_hallucinated_number_is_caught() -> None:
    """A number absent from linked evidence is reported as a numeric violation."""

    evidence = make_evidence("evidence-1", values={"mean": 111.44})
    claim = make_claim("Revenue was 999.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "numeric" in check_types(report)
    assert report.grounded_claim_rate == 0.0


def test_unsupported_entity_is_caught() -> None:
    """An entity absent from evidence and profile context is reported."""

    evidence = make_evidence("evidence-1", values={"mean": 111.44})
    claim = make_claim("Atlantis revenue was 111.44.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "entity" in check_types(report)


def test_sentence_opener_there_is_not_treated_as_entity() -> None:
    """Sentence openers like There do not create false entity violations."""

    evidence = make_evidence("evidence-1", values={"category_count": 3})
    claim = make_claim("There are 3 distinct customer segments.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "entity" not in check_types(report)
    assert report.violations == []


def test_transition_words_other_and_following_are_not_treated_as_entities() -> None:
    """Prose transition words do not create false entity violations."""

    evidence = make_evidence(
        "evidence-1",
        values={
            "top_1_category": "Holiday",
            "top_2_category": "Event",
            "top_3_category": "Transfer",
        },
        calculation="value_counts(type); top categories",
        source_columns=["type"],
    )
    claims = [
        make_claim("Following Holiday, Event is another frequent type.", ["evidence-1"]),
        make_claim("Other frequent types include Event and Transfer.", ["evidence-1"]),
    ]

    report = verify_claims(claims, make_pack([evidence]), make_route(), profile=make_profile())

    assert "entity" not in check_types(report)
    assert report.violations == []


def test_sentence_opener_among_is_not_treated_as_entity() -> None:
    """Among as prose does not create a false entity violation."""

    evidence = make_evidence(
        "evidence-1",
        values={
            "top_1_category": "Holiday",
            "top_1_count": 221,
        },
        calculation="value_counts(type); top categories",
        source_columns=["type"],
    )
    claim = make_claim("Among event types, Holiday appears most often.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "entity" not in check_types(report)
    assert report.violations == []


def test_sentence_openers_and_headings_are_not_treated_as_entities() -> None:
    """Common heading words do not create false entity violations."""

    evidence = make_evidence(
        "evidence-1",
        values={
            "dataset_missing_rate": 0.0,
            "top_1_category": "Holiday",
            "top_1_count": 221,
            "top_2_category": "Event",
            "top_2_count": 56,
        },
        calculation="profile missingness and value_counts(type)",
        source_columns=["type"],
    )
    claims = [
        make_claim("Missing values are absent from the dataset.", ["evidence-1"]),
        make_claim("Key event type is Holiday with 221 occurrences.", ["evidence-1"]),
        make_claim("Most entries are Holiday with 221 occurrences.", ["evidence-1"]),
        make_claim("Caveats include no numeric columns.", ["evidence-1"]),
        make_claim("When reviewed, the dataset missing rate is 0.0.", ["evidence-1"]),
        make_claim("Also, Event appears 56 times.", ["evidence-1"]),
        make_claim("Additionally, Individuals in this bin have 221 records.", ["evidence-1"]),
    ]

    report = verify_claims(claims, make_pack([evidence]), make_route(), profile=make_profile())

    assert "entity" not in check_types(report)
    assert report.violations == []


def test_quoted_other_is_still_checked_as_a_possible_entity() -> None:
    """A quoted Other category remains checkable rather than being treated as prose."""

    evidence = make_evidence("evidence-1", values={"top_1_category": "Holiday"})
    claim = make_claim("'Other' was the most common event type.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "entity" in check_types(report)


def test_rank_index_numbers_do_not_require_numeric_evidence_values() -> None:
    """Rank ordinals like top 2 are validated by ranking evidence, not numeric values."""

    evidence = make_evidence(
        "evidence-1",
        values={"top_1_category": "Holiday", "top_2_category": "Event"},
        calculation="value_counts(type); top categories",
        source_columns=["type"],
    )
    claim = make_claim("The top 2 event types are Holiday and Event.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "numeric" not in check_types(report)
    assert report.violations == []


def test_cardinality_numbers_are_still_checked() -> None:
    """Normal cardinality numbers still need linked evidence values."""

    evidence = make_evidence("evidence-1", values={"category_count": 5})
    claim = make_claim("There are 2 event types.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "numeric" in check_types(report)


def test_numeric_bin_bounds_are_supported_when_evidence_exposes_bounds() -> None:
    """Claims about numeric bin ranges can be grounded by explicit bound values."""

    evidence = make_evidence(
        "evidence-1",
        values={
            "bin_4_lower_bound": 57.0,
            "bin_4_upper_bound": 62.0,
            "bin_4_row_count": 176,
            "bin_4_positive_rate": 0.7215909090909091,
        },
        calculation="qcut(age); target-positive rate by quantile bin",
        source_columns=["age", "num"],
    )
    claim = make_claim(
        "The 57.0 to 62.0 age bin has 176 rows and a positive rate of 0.7215909090909091.",
        ["evidence-1"],
    )

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "numeric" not in check_types(report)
    assert report.violations == []


def test_target_definition_threshold_number_is_supported() -> None:
    """Claims using target definitions like num > 0 can cite explicit threshold evidence."""

    evidence = make_evidence(
        "evidence-1",
        values={
            "positive_definition": "num > 0",
            "positive_definition_number_1": 0.0,
            "positive_count": 509,
        },
        calculation="derive binary target when values support it",
        source_columns=["num"],
    )
    claim = make_claim("The positive target definition is num > 0.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "numeric" not in check_types(report)
    assert report.violations == []


def test_signed_standardized_difference_is_supported() -> None:
    """Signed standardized difference claims can cite explicit signed evidence values."""

    evidence = make_evidence(
        "evidence-1",
        values={
            "standardized_difference_positive_minus_negative": -0.863,
            "absolute_standardized_difference": 0.863,
        },
        calculation="group thalch by binary target definition num > 0; compare means",
        source_columns=["thalch", "num"],
    )
    claim = make_claim("The standardized difference is -0.863.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "numeric" not in check_types(report)
    assert report.violations == []


def test_full_date_claim_passes_with_date_range_evidence() -> None:
    """Month, day, and year mentions are grounded by date-range evidence."""

    evidence = make_evidence(
        "evidence-1",
        values={
            "min_date": "2012-03-02T00:00:00",
            "max_date": "2017-12-26T00:00:00",
            "min_year": 2012,
            "min_month": 3,
            "min_day": 2,
            "min_month_name": "March",
            "max_year": 2017,
            "max_month": 12,
            "max_day": 26,
            "max_month_name": "December",
        },
        calculation="to_datetime(date); min, max, year bounds",
        source_columns=["date"],
    )
    claim = make_claim(
        "The dataset covers dates from March 2, 2012 to December 26, 2017.",
        ["evidence-1"],
    )

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "numeric" not in check_types(report)
    assert "entity" not in check_types(report)
    assert report.violations == []


def test_unsupported_ranking_is_caught() -> None:
    """Ranking wording requires linked ranking evidence."""

    evidence = make_evidence("evidence-1", values={"mean": 111.44})
    claim = make_claim("Enterprise had the highest revenue.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "ranking" in check_types(report)


def test_highest_rate_group_evidence_supports_ranking_claims() -> None:
    """Target-rate evidence with explicit highest/lowest fields supports ranking wording."""

    evidence = make_evidence(
        "evidence-1",
        values={
            "highest_rate_group": "asymptomatic",
            "highest_positive_rate": 0.7903225806451613,
            "lowest_rate_group": "atypical angina",
            "lowest_positive_rate": 0.13793103448275862,
            "positive_rate_spread": 0.6523915461624026,
        },
        calculation="groupby(cp); count target-positive rows using num > 0",
        source_columns=["cp", "num"],
    )
    claim = make_claim(
        "The highest positive rate is for asymptomatic chest pain.",
        ["evidence-1"],
    )

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "ranking" not in check_types(report)
    assert report.violations == []


def test_group_one_issue_rate_evidence_supports_ranking_claims() -> None:
    """Sorted group issue-rate evidence supports highest issue-rate wording."""

    evidence = make_evidence(
        "evidence-1",
        values={
            "group_1_value": "Switzerland",
            "group_1_issue_rate": 1.0,
            "group_2_value": "Cleveland",
            "group_2_issue_rate": 0.0,
        },
        calculation="groupby(dataset); count missing and suspect-zero rates for chol",
        source_columns=["dataset", "chol"],
    )
    claim = make_claim("Switzerland has the highest issue rate at 1.0.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "ranking" not in check_types(report)
    assert report.violations == []


def test_causal_language_is_caught_without_permission_and_causal_evidence() -> None:
    """Causal wording is fatal unless route and evidence explicitly allow it."""

    evidence = make_evidence(
        "evidence-1",
        values={"total_change": 25.0},
        calculation="diff revenue by period",
    )
    claim = make_claim("The campaign caused revenue to increase.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert "causal_language" in check_types(report)
    assert any(
        violation.severity == FaithfulnessViolationSeverity.FATAL
        for violation in report.violations
    )


def test_valid_evidence_backed_claim_passes() -> None:
    """A claim with supported entity, ranking, and number has no violations."""

    evidence = make_evidence(
        "evidence-1",
        values={"top_group": "Enterprise", "top_group_sum": 270.75},
        calculation="groupby(customer_segment); top and bottom by sum",
    )
    claim = make_claim("Enterprise had the top revenue at 270.75.", ["evidence-1"])

    report = verify_claims([claim], make_pack([evidence]), make_route(), profile=make_profile())

    assert report.violations == []
    assert report.grounded_claim_rate == 1.0


def test_release_gate_blocks_error_violations_and_low_coverage() -> None:
    """The release gate returns a report for repair when coverage fails."""

    evidence = make_evidence("evidence-1", values={"mean": 111.44})
    bad_claim = make_claim("Revenue was 999.", ["evidence-1"])
    good_claim = ExtractedClaim(
        claim_id="claim-2",
        text="Revenue was 111.44.",
        claim_type=ClaimType.DESCRIPTIVE,
        evidence_ids=["evidence-1"],
        confidence=0.9,
    )
    report = verify_claims(
        [bad_claim, good_claim],
        make_pack([evidence]),
        make_route(),
        profile=make_profile(),
    )

    result = evaluate_release_gate(
        report,
        settings=CoverageSettings(minimum_grounded_claim_rate=0.75),
    )

    assert result.approved is False
    assert "coverage" in check_types(result.report)
    assert result.report.grounded_claim_rate == 0.5


def test_release_gate_blocks_empty_answer_when_claims_are_required() -> None:
    """Answerable routes cannot release drafts with no checkable claims."""

    report = verify_claims(
        [],
        make_pack([make_evidence("evidence-1", values={"mean": 111.44})]),
        make_route(),
    )

    result = evaluate_release_gate(report, require_claims=True)

    assert result.approved is False
    assert "empty_answer" in check_types(result.report)
