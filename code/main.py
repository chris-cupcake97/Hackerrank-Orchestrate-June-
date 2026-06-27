"""Run the Step 2 stubbed claim-review pipeline."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path
from typing import Any

from src.analyze import (
    STRATEGIES,
    AnalysisConfigurationError,
    analyze_claim,
    get_run_stats,
    reset_run_stats,
    validate_strategy_configuration,
)
from src.load import load_claim_contexts
from src.prechecks import run_prechecks
from src.rules import normalize_prediction
from src.validate import validate_output_file, validate_output_rows


OUTPUT_COLUMNS = [
    "user_id",
    "image_paths",
    "user_claim",
    "claim_object",
    "evidence_standard_met",
    "evidence_standard_met_reason",
    "risk_flags",
    "issue_type",
    "object_part",
    "claim_status",
    "claim_status_justification",
    "supporting_image_ids",
    "valid_image",
    "severity",
]
FINAL_EXPECTED_ROWS = 44
FINAL_STRATEGY = "vision_basic"


def build_output_row(
    claim: dict[str, Any], strategy: str = FINAL_STRATEGY
) -> dict[str, str]:
    """Run one claim through prechecks, the selected analyzer, and final rules."""
    prechecks = run_prechecks(claim["images"])

    try:
        proposed = analyze_claim(claim, prechecks, strategy)
    except AnalysisConfigurationError:
        raise
    except Exception as exc:  # Defensive boundary for the future model integration.
        proposed = {
            "evidence_standard_met": False,
            "evidence_standard_met_reason": "The analyzer failed, so evidence sufficiency could not be determined.",
            "risk_flags": ["manual_review_required"],
            "claim_status": "not_enough_information",
            "claim_status_justification": f"Automated analysis failed: {type(exc).__name__}.",
            "valid_image": False,
        }

    prediction = normalize_prediction(claim, proposed, prechecks)
    return {
        "user_id": claim["user_id"],
        "image_paths": claim["image_paths"],
        "user_claim": claim["user_claim"],
        "claim_object": claim["claim_object"],
        **prediction,
    }


def run(repo_root: Path, output_path: Path, strategy: str = FINAL_STRATEGY) -> int:
    """Process every input claim and write the official output schema."""
    validate_strategy_configuration(strategy)
    reset_run_stats()
    claims = load_claim_contexts(repo_root)
    rows = [build_output_row(claim, strategy) for claim in claims]
    validate_output_rows(rows, claims, OUTPUT_COLUMNS, FINAL_EXPECTED_ROWS)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = output_path.with_suffix(output_path.suffix + ".tmp")
    with temporary_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)
    try:
        validate_output_file(
            temporary_path, claims, OUTPUT_COLUMNS, FINAL_EXPECTED_ROWS
        )
        temporary_path.replace(output_path)
    except Exception:
        temporary_path.unlink(missing_ok=True)
        raise

    print(f"Wrote {len(rows)} rows to {output_path}")
    stats = get_run_stats()
    print(f"Analyzer strategy: {strategy}")
    print(
        "Model calls: {model_calls}; attempts: {model_attempts}; retries: {retries}; "
        "cache hits: {cache_hits}; failures: {failures}".format(
            **stats
        )
    )
    return len(rows)


def parse_args() -> argparse.Namespace:
    default_root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=default_root)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--strategy", choices=STRATEGIES, default=FINAL_STRATEGY)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    repo_root = args.repo_root.resolve()
    output_path = args.output.resolve() if args.output else repo_root / "output.csv"
    try:
        run(repo_root, output_path, args.strategy)
    except AnalysisConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
