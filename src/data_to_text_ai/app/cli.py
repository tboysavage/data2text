"""Command-line interface for data-to-text brief generation."""

from __future__ import annotations

import argparse
import asyncio
import logging
import re
import sys
from collections.abc import Sequence
from pathlib import Path

from data_to_text_ai.app.service import create_data_brief
from data_to_text_ai.schemas.input import UploadedDataset, UserRequest
from data_to_text_ai.schemas.output import FinalDataBrief

DEFAULT_RENDERED_CLAIM_LIMIT = 5
DEFAULT_RENDERED_EVIDENCE_LIMIT = 5


def main(argv: Sequence[str] | None = None) -> int:
    """Run the data-to-text CLI."""

    parser = _build_parser()
    args = parser.parse_args(argv)
    if args.command == "brief":
        configure_logging(quiet=args.quiet, debug_http=args.debug_http)
        brief = asyncio.run(_run_brief_command(args))
        print(render_brief_markdown(brief))
        if args.output:
            Path(args.output).write_text(brief.model_dump_json(indent=2), encoding="utf-8")
        return 0
    parser.print_help()
    return 1


def configure_logging(*, quiet: bool = False, debug_http: bool = False) -> None:
    """Configure CLI progress logging."""

    logging.basicConfig(
        level=logging.WARNING if quiet else logging.INFO,
        format="[data-to-text] %(message)s",
        stream=sys.stderr,
        force=True,
    )
    for logger_name in ("httpx", "httpcore", "google", "google_genai"):
        if debug_http:
            logging.getLogger(logger_name).setLevel(logging.NOTSET)
        else:
            logging.getLogger(logger_name).setLevel(logging.WARNING)


async def _run_brief_command(args: argparse.Namespace) -> FinalDataBrief:
    csv_path = Path(args.csv).expanduser().resolve()
    if not csv_path.exists():
        raise FileNotFoundError(f"CSV file does not exist: {csv_path}")
    request = UserRequest(
        request_id=f"cli-{csv_path.stem}",
        dataset=UploadedDataset(
            dataset_id=csv_path.stem,
            filename=csv_path.name,
            content_type="text/csv",
            size_bytes=csv_path.stat().st_size,
            source_uri=str(csv_path),
        ),
        objective=args.message,
        question=_specific_question_from_message(args.message),
    )
    return await create_data_brief(request)


def _specific_question_from_message(message: str) -> str | None:
    stripped = message.strip()
    if not stripped:
        return None
    if "?" in stripped:
        return stripped
    question_start = r"^(what|why|how|which|when|where|who|can|could|do|does|did|is|are|should)\b"
    if re.match(question_start, stripped, re.I):
        return stripped
    return None


def render_brief_markdown(
    brief: FinalDataBrief,
    *,
    max_claims_per_finding: int = DEFAULT_RENDERED_CLAIM_LIMIT,
    max_evidence_ids_per_finding: int = DEFAULT_RENDERED_EVIDENCE_LIMIT,
) -> str:
    """Render a FinalDataBrief as concise markdown for terminal output."""

    lines = [f"# {brief.title}", "", brief.executive_summary.strip(), ""]
    if brief.findings:
        lines.extend(["## Findings", ""])
        for finding in brief.findings:
            lines.append(f"### {finding.headline}")
            lines.append("")
            lines.append(finding.summary.strip())
            visible_claims = _claim_texts_to_render(
                finding.summary,
                [claim.text for claim in finding.claims],
                limit=max_claims_per_finding,
            )
            if visible_claims:
                lines.append("")
                for claim_text in visible_claims:
                    lines.append(f"- {claim_text}")
            if finding.evidence_ids:
                lines.append("")
                rendered_evidence_ids = _evidence_ids_to_render(
                    finding.evidence_ids,
                    max_evidence_ids_per_finding,
                )
                lines.append(f"Evidence: {rendered_evidence_ids}")
            lines.append("")
    if brief.limitations:
        lines.extend(["## Limitations", ""])
        for limitation in brief.limitations:
            lines.append(f"- {limitation}")
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _claim_texts_to_render(
    summary: str,
    claim_texts: list[str],
    *,
    limit: int,
) -> list[str]:
    rendered: list[str] = []
    if limit <= 0:
        return rendered
    summary_key = _render_text_key(summary)
    seen: set[str] = set()
    for claim_text in claim_texts:
        text = claim_text.strip()
        if not text:
            continue
        claim_key = _render_text_key(text)
        if not claim_key or claim_key in seen:
            continue
        if claim_key in summary_key or summary_key in claim_key:
            continue
        if _is_probable_summary_restated_claim(summary_key, claim_key):
            continue
        rendered.append(text)
        seen.add(claim_key)
        if len(rendered) >= limit:
            break
    return rendered


def _evidence_ids_to_render(evidence_ids: list[str], limit: int) -> str:
    if limit <= 0:
        return f"{len(evidence_ids)} evidence slice(s)"
    visible = evidence_ids[:limit]
    hidden_count = max(0, len(evidence_ids) - len(visible))
    rendered = ", ".join(visible)
    if hidden_count:
        rendered = f"{rendered} (+{hidden_count} more)"
    return rendered


def _render_text_key(text: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()


def _is_probable_summary_restated_claim(summary_key: str, claim_key: str) -> bool:
    summary_tokens = set(summary_key.split())
    claim_tokens = set(claim_key.split())
    if not summary_tokens or not claim_tokens:
        return False
    overlap = summary_tokens.intersection(claim_tokens)
    coverage = len(overlap) / len(claim_tokens)
    summary_numbers = set(re.findall(r"\d+(?:\.\d+)?", summary_key))
    claim_numbers = set(re.findall(r"\d+(?:\.\d+)?", claim_key))
    return coverage >= 0.65 and claim_numbers.issubset(summary_numbers)


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="data-to-text")
    subparsers = parser.add_subparsers(dest="command")

    brief = subparsers.add_parser("brief", help="Generate a data brief from a CSV file.")
    brief.add_argument("--csv", required=True, help="Path to the CSV file.")
    brief.add_argument("--message", required=True, help="User instruction for the brief.")
    brief.add_argument("--output", help="Optional path to write the full JSON response.")
    brief.add_argument(
        "--quiet",
        action="store_true",
        help="Only show warnings, errors, and the final markdown brief.",
    )
    brief.add_argument(
        "--debug-http",
        action="store_true",
        help="Show underlying provider HTTP request logs.",
    )
    return parser


if __name__ == "__main__":
    raise SystemExit(main())
