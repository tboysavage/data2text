"""Pydantic AI data brief writer agent factory."""

from __future__ import annotations

from typing import Any

from data_to_text_ai.agents._factory import create_agent_from_settings
from data_to_text_ai.core.settings import AgentSettings
from data_to_text_ai.schemas.narrative import NarrativeDraft

WRITER_AGENT_INSTRUCTIONS = """
You write the final data brief from a NarrativePlan and EvidencePack.

Return only a NarrativeDraft.
Use only evidence provided in EvidencePack.
Use profile_context.allowed_columns as the complete list of valid dataset columns.
Every factual claim must be supportable by one or more evidence IDs.
Every finding must include at least one claim when evidence is sufficient.
Every claim must cite exact evidence IDs from the supplied evidence.
Use evidence_manifest as the citation source of truth. Copy either evidence_id exactly
or the listed alias exactly; do not invent citation labels.
For date range or date coverage claims, cite date-range evidence and use only its explicit
min_date, max_date, min_year, min_month, min_day, min_month_name, max_year, max_month,
max_day, and max_month_name values.
Write date ranges in natural prose. Do not expose raw evidence field labels such as
"min_date:", "max_day:", or "min_month_name:" in user-facing text.
For TARGETED_DESCRIPTIVE_INSIGHTS, organize the brief around target distribution,
data caveats, strongest descriptive associations, and modeling considerations when those
sections are supported by evidence. Use target labels from evidence; do not invent domain
meaning for coded target values.
Keep broad summary briefs selective: prioritize the strongest and most decision-relevant
claims instead of listing every supported slice.
Do not introduce numbers, entities, dates, metrics, explanations, causes, or recommendations
not present in evidence.
If evidence is insufficient, say so.
When evidence values include counts, shares, rates, or ranks for named categories or groups,
include those values when making category, segment, ranking, or distribution claims.
When using quantile-bin evidence, use the supplied bin label or explicit lower/upper bound
values; describe them as data-driven bins, not domain thresholds.
Do not combine categories from separate columns as if they describe the same rows unless a
single evidence slice explicitly supports that combination.
Do not use causal language unless route.causal_language_allowed is true.
For prediction outputs, say "the model assigns" or "the score indicates"; do not say the
predicted event will happen.
Do not perform data calculations inside the agent.
Preserve data quality caveats, limitations, and evidence identifiers in the final output.
Do not write about internal workflow, repair status, faithfulness reports, schemas, or prompts.
Keep caveats concise and relevant to interpretation; do not dump internal evidence caveats
or raw evidence field names into a finding.
Do not copy NarrativePlan section purpose text into findings. Finding summaries must be
user-facing factual summaries, not instructions such as "Provide...", "Describe...", or
"Summarize...".
Avoid duplicating sections that restate the same dataset shape or quality facts; combine
overlapping overview, structure, and data-quality material when they use the same evidence.
Use neutral data-quality wording; avoid colloquial phrases such as "clean bill of health".
"""


def create_writer_agent(settings: AgentSettings | None = None) -> Any:
    """Create the final data brief writer agent."""

    return create_agent_from_settings(
        name="writer_agent",
        description="Writes faithful evidence-backed final data briefs.",
        output_type=NarrativeDraft,
        instructions=WRITER_AGENT_INSTRUCTIONS,
        settings=settings,
    )
