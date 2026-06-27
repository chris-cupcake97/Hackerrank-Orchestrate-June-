"""Evaluate the current pipeline against the labeled sample claims."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any


CODE_ROOT = Path(__file__).resolve().parents[1]
REPO_ROOT = Path(__file__).resolve().parents[2]
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))

from main import OUTPUT_COLUMNS, build_output_row  # noqa: E402
from src.analyze import (  # noqa: E402
    STRATEGIES,
    AnalysisConfigurationError,
    V5_FEW_SHOT_ROW_INDICES,
    get_run_stats,
    reset_run_stats,
    validate_strategy_configuration,
)
from src.load import load_claim_contexts  # noqa: E402


PREDICTION_FIELDS = OUTPUT_COLUMNS[4:]
CLAIM_STATUS_LABELS = [
    "supported",
    "contradicted",
    "not_enough_information",
]
EVALUATION_ROOT = Path(__file__).resolve().parent
PREDICTIONS_PATH = EVALUATION_ROOT / "sample_predictions.csv"
ERRORS_ROOT = EVALUATION_ROOT / "errors"
ERRORS_PATH = ERRORS_ROOT / "misclassified_rows.jsonl"
REPORT_PATH = EVALUATION_ROOT / "evaluation_report.md"
V4_BASELINE_PATH = EVALUATION_ROOT / "baselines" / "vision_basic_v4_predictions.csv"


def _value_set(value: str) -> set[str]:
    values = {item.strip() for item in value.split(";") if item.strip()}
    values.discard("none")
    return values


def _accuracy(expected: list[dict[str, str]], predicted: list[dict[str, str]], field: str) -> float:
    if not expected:
        return 0.0
    correct = sum(
        expected_row[field] == predicted_row[field]
        for expected_row, predicted_row in zip(expected, predicted, strict=True)
    )
    return correct / len(expected)


def _field_accuracies(
    expected: list[dict[str, str]], predicted: list[dict[str, str]]
) -> dict[str, float]:
    return {
        field: _accuracy(expected, predicted, field)
        for field in PREDICTION_FIELDS
    }


def _confusion_matrix(
    expected: list[dict[str, str]], predicted: list[dict[str, str]]
) -> dict[str, dict[str, int]]:
    matrix = {
        expected_label: {predicted_label: 0 for predicted_label in CLAIM_STATUS_LABELS}
        for expected_label in CLAIM_STATUS_LABELS
    }
    for expected_row, predicted_row in zip(expected, predicted, strict=True):
        matrix[expected_row["claim_status"]][predicted_row["claim_status"]] += 1
    return matrix


def _risk_metrics(
    expected: list[dict[str, str]], predicted: list[dict[str, str]]
) -> dict[str, float | int]:
    true_positive = false_positive = false_negative = 0
    for expected_row, predicted_row in zip(expected, predicted, strict=True):
        expected_flags = _value_set(expected_row["risk_flags"])
        predicted_flags = _value_set(predicted_row["risk_flags"])
        true_positive += len(expected_flags & predicted_flags)
        false_positive += len(predicted_flags - expected_flags)
        false_negative += len(expected_flags - predicted_flags)

    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
    }


def _exact_match_rate(
    expected: list[dict[str, str]], predicted: list[dict[str, str]]
) -> float:
    if not expected:
        return 0.0
    exact = sum(
        all(expected_row[field] == predicted_row[field] for field in PREDICTION_FIELDS)
        for expected_row, predicted_row in zip(expected, predicted, strict=True)
    )
    return exact / len(expected)


def _write_predictions(rows: list[dict[str, str]]) -> None:
    with PREDICTIONS_PATH.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=OUTPUT_COLUMNS, extrasaction="raise")
        writer.writeheader()
        writer.writerows(rows)


def _write_errors(
    expected: list[dict[str, str]],
    predicted: list[dict[str, str]],
    row_indices: list[int] | None = None,
) -> tuple[int, Counter[str], Counter[str]]:
    ERRORS_ROOT.mkdir(parents=True, exist_ok=True)
    error_count = 0
    field_patterns: Counter[str] = Counter()
    status_patterns: Counter[str] = Counter()
    with ERRORS_PATH.open("w", encoding="utf-8", newline="\n") as handle:
        indexed_rows = zip(
            row_indices or list(range(1, len(expected) + 1)),
            expected,
            predicted,
            strict=True,
        )
        for row_index, expected_row, predicted_row in indexed_rows:
            mismatched_fields = [
                field
                for field in PREDICTION_FIELDS
                if expected_row[field] != predicted_row[field]
            ]
            if not mismatched_fields:
                continue
            error_count += 1
            field_patterns.update(mismatched_fields)
            if expected_row["claim_status"] != predicted_row["claim_status"]:
                status_patterns[
                    f"{expected_row['claim_status']} -> {predicted_row['claim_status']}"
                ] += 1
            record: dict[str, Any] = {
                "row_index": row_index,
                "user_id": expected_row["user_id"],
                "image_paths": expected_row["image_paths"],
                "user_claim": expected_row["user_claim"],
                "claim_object": expected_row["claim_object"],
                "expected": {
                    field: expected_row[field] for field in PREDICTION_FIELDS
                },
                "predicted": {
                    field: predicted_row[field] for field in PREDICTION_FIELDS
                },
                "mismatched_fields": mismatched_fields,
            }
            handle.write(json.dumps(record, ensure_ascii=False, sort_keys=True) + "\n")
    return error_count, field_patterns, status_patterns


def _matrix_markdown(matrix: dict[str, dict[str, int]]) -> str:
    header = "| Expected \\ Predicted | " + " | ".join(CLAIM_STATUS_LABELS) + " |"
    divider = "|---|" + "---:|" * len(CLAIM_STATUS_LABELS)
    rows = [
        f"| {expected_label} | "
        + " | ".join(str(matrix[expected_label][label]) for label in CLAIM_STATUS_LABELS)
        + " |"
        for expected_label in CLAIM_STATUS_LABELS
    ]
    return "\n".join([header, divider, *rows])


def _write_report(
    row_count: int,
    metrics: dict[str, float],
    risk_metrics: dict[str, float | int],
    matrix: dict[str, dict[str, int]],
    error_count: int,
    strategy: str,
    stats: dict[str, Any],
    field_patterns: Counter[str],
    status_patterns: Counter[str],
    excluded_row_indices: tuple[int, ...] = (),
    before_field_metrics: dict[str, float] | None = None,
    after_field_metrics: dict[str, float] | None = None,
    before_risk_metrics: dict[str, float | int] | None = None,
) -> None:
    mode_description = (
        "fixed local stub; accuracy is expected to be poor because no multimodal model is connected"
        if strategy == "stub"
        else "first measured real-model baseline; prompts have not been tuned"
    )
    field_pattern_lines = "\n".join(
        f"- `{field}`: {count} rows" for field, count in field_patterns.most_common(5)
    ) or "- No mismatches"
    status_pattern_lines = "\n".join(
        f"- `{pattern}`: {count} rows" for pattern, count in status_patterns.most_common(5)
    ) or "- No claim-status mismatches"
    retry_lines = "\n".join(
        "- `{user_id}` attempt {attempt}: HTTP {status_code}; waited {delay_seconds}s".format(
            **event
        )
        for event in stats.get("retry_events", [])
    ) or "- No retries"
    failure_lines = "\n".join(
        "- `{user_id}`: {category} ({error_type}, status={status_code})".format(
            **detail
        )
        for detail in stats.get("failure_details", [])
    ) or "- No final fallbacks"
    exclusion_line = (
        "- Few-shot sample rows excluded from model calls and metrics: "
        + ", ".join(str(index) for index in excluded_row_indices)
        if excluded_row_indices
        else "- Few-shot sample rows excluded: none"
    )
    comparison_section = ""
    if before_field_metrics and after_field_metrics and before_risk_metrics:
        comparison_rows = "\n".join(
            f"| `{field}` | {before_field_metrics[field]:.4f} | "
            f"{after_field_metrics[field]:.4f} | "
            f"{after_field_metrics[field] - before_field_metrics[field]:+.4f} |"
            for field in PREDICTION_FIELDS
        )
        comparison_section = f"""
## Before/after comparison on the same held-out rows

The before column is the frozen `vision_basic v4` prediction file. Both strategies are scored on exactly the same held-out rows. Per-field values use strict string equality; risk set precision/recall/F1 are reported separately below.

| Prediction field | vision_basic v4 | vision_v5 | Change |
|---|---:|---:|---:|
{comparison_rows}

| Risk metric | vision_basic v4 | vision_v5 | Change |
|---|---:|---:|---:|
| Precision | {before_risk_metrics['precision']:.4f} | {risk_metrics['precision']:.4f} | {risk_metrics['precision'] - before_risk_metrics['precision']:+.4f} |
| Recall | {before_risk_metrics['recall']:.4f} | {risk_metrics['recall']:.4f} | {risk_metrics['recall'] - before_risk_metrics['recall']:+.4f} |
| F1 | {before_risk_metrics['f1']:.4f} | {risk_metrics['f1']:.4f} | {risk_metrics['f1'] - before_risk_metrics['f1']:+.4f} |
"""
    report = f"""# Evaluation Report

## {strategy} evaluation

This report evaluates `{strategy}` against `dataset/sample_claims.csv`. This is the {mode_description}.

- Sample rows evaluated: {row_count}
- Analyzer strategy: `{strategy}`
- Resolved model: `{stats.get('model') or 'none'}`
- Model calls: {stats.get('model_calls', 0)}
- HTTP attempts: {stats.get('model_attempts', 0)}
- Retries: {stats.get('retries', 0)}
- Cache hits: {stats.get('cache_hits', 0)}
- Model failures: {stats.get('failures', 0)}
- Images sent: {stats.get('images_sent', 0)}
- Prompt tokens: {stats.get('prompt_tokens', 0)}
- Output tokens: {stats.get('output_tokens', 0)}
- Incorrect rows dumped: {error_count}
{exclusion_line}

{comparison_section}

## Metrics

| Metric | Score |
|---|---:|
| Claim-status accuracy | {metrics['claim_status']:.4f} |
| Evidence-standard accuracy | {metrics['evidence_standard_met']:.4f} |
| Valid-image accuracy | {metrics['valid_image']:.4f} |
| Issue-type accuracy | {metrics['issue_type']:.4f} |
| Object-part accuracy | {metrics['object_part']:.4f} |
| Severity accuracy | {metrics['severity']:.4f} |
| Risk-flags micro precision | {risk_metrics['precision']:.4f} |
| Risk-flags micro recall | {risk_metrics['recall']:.4f} |
| Risk-flags micro F1 | {risk_metrics['f1']:.4f} |
| Exact match across all ten predicted fields | {metrics['exact_match']:.4f} |

Risk flags are parsed as semicolon-separated sets with `none` treated as an empty set. Precision, recall, and F1 are micro-aggregated across all rows. Exact match is strict string equality across all ten prediction fields.

## Claim-status confusion matrix

Rows are expected labels and columns are predicted labels.

{_matrix_markdown(matrix)}

## Top error patterns

### Mismatched fields

{field_pattern_lines}

### Claim-status transitions

{status_pattern_lines}

## Reliability diagnostics

### Transient retries

{retry_lines}

### Final fallbacks

{failure_lines}

## Artifacts

- Predictions: `code/evaluation/sample_predictions.csv`
- Error details: `code/evaluation/errors/misclassified_rows.jsonl`

No prompt tuning is performed by this evaluation command.
"""
    REPORT_PATH.write_text(report, encoding="utf-8", newline="\n")


def _print_matrix(matrix: dict[str, dict[str, int]]) -> None:
    label_width = max(len(label) for label in CLAIM_STATUS_LABELS)
    print("Claim-status confusion matrix (rows=expected, columns=predicted)")
    print(" " * (label_width + 2) + "  ".join(f"{label:>{label_width}}" for label in CLAIM_STATUS_LABELS))
    for expected_label in CLAIM_STATUS_LABELS:
        values = "  ".join(
            f"{matrix[expected_label][label]:>{label_width}}"
            for label in CLAIM_STATUS_LABELS
        )
        print(f"{expected_label:>{label_width}}  {values}")


def _load_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _print_comparison(
    before_fields: dict[str, float],
    after_fields: dict[str, float],
    before_risk: dict[str, float | int],
    after_risk: dict[str, float | int],
) -> None:
    print("\nPer-field BEFORE/AFTER (same held-out rows; strict equality)")
    print(f"  {'field':<36} {'vision_basic v4':>15} {'vision_v5':>12} {'change':>10}")
    for field in PREDICTION_FIELDS:
        before = before_fields[field]
        after = after_fields[field]
        print(f"  {field:<36} {before:>15.4f} {after:>12.4f} {after - before:>+10.4f}")
    print("\nRisk-flags BEFORE/AFTER (set-based micro metrics)")
    for metric in ("precision", "recall", "f1"):
        before = float(before_risk[metric])
        after = float(after_risk[metric])
        print(f"  {metric:<36} {before:>15.4f} {after:>12.4f} {after - before:>+10.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--strategy", choices=STRATEGIES, default="stub")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    try:
        validate_strategy_configuration(args.strategy)
    except AnalysisConfigurationError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2
    reset_run_stats()
    expected_all = load_claim_contexts(REPO_ROOT, "sample_claims.csv")
    excluded_row_indices: tuple[int, ...] = ()
    row_indices = list(range(1, len(expected_all) + 1))
    if args.strategy == "vision_v5":
        excluded_row_indices = V5_FEW_SHOT_ROW_INDICES
        excluded = set(excluded_row_indices)
        selected = [
            (row_index, row)
            for row_index, row in zip(row_indices, expected_all, strict=True)
            if row_index not in excluded
        ]
        row_indices = [row_index for row_index, _ in selected]
        expected = [row for _, row in selected]
    else:
        expected = expected_all
    predicted = [build_output_row(claim, args.strategy) for claim in expected]
    _write_predictions(predicted)

    metrics = {
        field: _accuracy(expected, predicted, field)
        for field in (
            "claim_status",
            "evidence_standard_met",
            "valid_image",
            "issue_type",
            "object_part",
            "severity",
        )
    }
    metrics["exact_match"] = _exact_match_rate(expected, predicted)
    risk_metrics = _risk_metrics(expected, predicted)
    matrix = _confusion_matrix(expected, predicted)
    error_count, field_patterns, status_patterns = _write_errors(
        expected, predicted, row_indices
    )
    stats = get_run_stats()
    before_field_metrics: dict[str, float] | None = None
    after_field_metrics: dict[str, float] | None = None
    before_risk_metrics: dict[str, float | int] | None = None
    if args.strategy == "vision_v5":
        if not V4_BASELINE_PATH.exists():
            raise FileNotFoundError(
                f"Frozen v4 baseline is missing: {V4_BASELINE_PATH}"
            )
        baseline_all = _load_csv(V4_BASELINE_PATH)
        baseline = [
            row
            for row_index, row in enumerate(baseline_all, start=1)
            if row_index not in set(excluded_row_indices)
        ]
        if len(baseline) != len(expected):
            raise ValueError("Frozen v4 baseline does not align with held-out sample rows.")
        before_field_metrics = _field_accuracies(expected, baseline)
        after_field_metrics = _field_accuracies(expected, predicted)
        before_risk_metrics = _risk_metrics(expected, baseline)
    _write_report(
        len(expected),
        metrics,
        risk_metrics,
        matrix,
        error_count,
        args.strategy,
        stats,
        field_patterns,
        status_patterns,
        excluded_row_indices,
        before_field_metrics,
        after_field_metrics,
        before_risk_metrics,
    )

    _print_matrix(matrix)
    if before_field_metrics and after_field_metrics and before_risk_metrics:
        _print_comparison(
            before_field_metrics,
            after_field_metrics,
            before_risk_metrics,
            risk_metrics,
        )
    print("\nMetrics")
    for field in (
        "claim_status",
        "evidence_standard_met",
        "valid_image",
        "issue_type",
        "object_part",
        "severity",
        "exact_match",
    ):
        print(f"  {field}: {metrics[field]:.4f}")
    print(f"  risk_flags_precision: {risk_metrics['precision']:.4f}")
    print(f"  risk_flags_recall: {risk_metrics['recall']:.4f}")
    print(f"  risk_flags_f1: {risk_metrics['f1']:.4f}")
    print("\nTop mismatched fields")
    for field, count in field_patterns.most_common(5):
        print(f"  {field}: {count}")
    print("Top claim-status error transitions")
    for pattern, count in status_patterns.most_common(5):
        print(f"  {pattern}: {count}")
    print(f"\nEvaluated rows: {len(expected)}")
    print(f"Prediction file: {PREDICTIONS_PATH}")
    print(f"Error rows: {error_count}")
    print(f"Error file: {ERRORS_PATH}")
    print(f"Report: {REPORT_PATH}")
    print(f"Analyzer strategy: {args.strategy}")
    print(
        "Model: {model}; calls: {model_calls}; attempts: {model_attempts}; "
        "retries: {retries}; cache hits: {cache_hits}; failures: {failures}".format(
            **stats
        )
    )
    for event in stats.get("retry_events", []):
        print(
            "  retry: {user_id} attempt={attempt} status={status_code} wait={delay_seconds}s".format(
                **event
            )
        )
    for detail in stats.get("failure_details", []):
        print(
            "  fallback: {user_id} category={category} type={error_type} status={status_code}".format(
                **detail
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
