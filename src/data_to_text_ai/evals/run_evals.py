"""CLI runner for the data-to-text Pydantic eval suite."""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence

from data_to_text_ai.evals.cases import build_eval_cases
from data_to_text_ai.evals.evaluators import EvaluationOutcome, default_evaluators, evaluate_cases


def main(argv: Sequence[str] | None = None) -> int:
    """Run the default eval suite."""

    parser = argparse.ArgumentParser(prog="python -m data_to_text_ai.evals.run_evals")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.95,
        help="Minimum grounded claim rate for answer-producing cases.",
    )
    parser.add_argument("--json", action="store_true", help="Emit machine-readable JSON.")
    args = parser.parse_args(argv)

    cases = build_eval_cases()
    results = evaluate_cases(cases, default_evaluators(args.threshold))
    if args.json:
        print(_json_summary(results))
    else:
        print(_text_summary(results))
    return 0 if _all_passed(results) else 1


def _all_passed(results: dict[str, list[EvaluationOutcome]]) -> bool:
    return all(outcome.passed for outcomes in results.values() for outcome in outcomes)


def _json_summary(results: dict[str, list[EvaluationOutcome]]) -> str:
    payload = {
        "passed": _all_passed(results),
        "case_count": len(results),
        "results": {
            case_id: [outcome.model_dump(mode="json") for outcome in outcomes]
            for case_id, outcomes in results.items()
        },
    }
    return json.dumps(payload, indent=2, sort_keys=True)


def _text_summary(results: dict[str, list[EvaluationOutcome]]) -> str:
    lines = ["Data-to-text eval results", ""]
    total = 0
    passed = 0
    skipped = 0
    for case_id, outcomes in results.items():
        case_passed = all(outcome.passed for outcome in outcomes)
        lines.append(f"{case_id}: {'PASS' if case_passed else 'FAIL'}")
        for outcome in outcomes:
            total += 1
            passed += int(outcome.passed)
            skipped += int(outcome.skipped)
            marker = "SKIP" if outcome.skipped else ("PASS" if outcome.passed else "FAIL")
            lines.append(f"  - {outcome.evaluator}: {marker} - {outcome.reason}")
        lines.append("")
    lines.append(f"Summary: {passed}/{total} evaluator checks passed ({skipped} skipped).")
    return "\n".join(lines).rstrip()


if __name__ == "__main__":
    raise SystemExit(main())
