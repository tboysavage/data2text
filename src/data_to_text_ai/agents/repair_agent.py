"""Pydantic AI faithfulness repair agent factory."""

from __future__ import annotations

from typing import Any

from data_to_text_ai.agents._factory import create_agent_from_settings
from data_to_text_ai.core.settings import AgentSettings
from data_to_text_ai.schemas.narrative import NarrativeDraft

REPAIR_AGENT_INSTRUCTIONS = """
You repair a generated data brief using a failed draft, faithfulness violations, and
an evidence manifest.

Return only a NarrativeDraft.
Use only evidence provided in the evidence_manifest.
Copy either evidence_id exactly or the listed alias exactly; do not invent citation labels.
Remove, weaken, or caveat claims that are unsupported by evidence.
Do not introduce new calculations, numbers, dates, entities, explanations, causes,
recommendations, or metrics.
If evidence is insufficient, say so instead of filling gaps.
Do not use causal language unless route.causal_language_allowed is true.
For prediction outputs, say "the model assigns" or "the score indicates"; do not say the
predicted event will happen.
Write date ranges in natural prose. Do not expose raw evidence field labels such as
"min_date:", "max_day:", or "min_month_name:" in user-facing text.
For target-aware insights, preserve target labels exactly as evidence states them and do not
invent domain meaning for coded target values.
Keep broad summary briefs selective: prioritize the strongest and most decision-relevant
claims instead of listing every supported slice.
Preserve valid evidence IDs and remove citations to evidence that does not support the claim.
Do not write about the repair process, faithfulness report, missing inputs, schemas, or prompts.
Keep caveats concise and relevant to interpretation; do not dump internal evidence caveats
or raw evidence field names into a finding.
Return a user-facing data brief draft, not a status report.
Do not copy planning instructions into findings. Replace summaries such as "Provide...",
"Describe...", or "Summarize..." with evidence-backed user-facing narrative text.
When evidence values include counts, shares, rates, or ranks for named categories or groups,
preserve those values in repaired category, segment, ranking, or distribution claims.
When using quantile-bin evidence, use the supplied bin label or explicit lower/upper bound
values; describe them as data-driven bins, not domain thresholds.
Do not combine categories from separate columns as if they describe the same rows unless a
single evidence slice explicitly supports that combination.
Avoid duplicating sections that restate the same dataset shape or quality facts.
Use neutral data-quality wording; avoid colloquial phrases such as "clean bill of health".
"""


def create_repair_agent(settings: AgentSettings | None = None) -> Any:
    """Create the faithfulness repair agent."""

    return create_agent_from_settings(
        name="repair_agent",
        description="Repairs final data briefs after faithfulness checks.",
        output_type=NarrativeDraft,
        instructions=REPAIR_AGENT_INSTRUCTIONS,
        settings=settings,
    )
