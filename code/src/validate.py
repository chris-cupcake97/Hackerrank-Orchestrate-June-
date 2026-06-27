"""Strict validation for the official final output file."""

from __future__ import annotations

import csv
from pathlib import Path, PurePosixPath
from typing import Any

from src.rules import (
    CLAIM_STATUSES,
    ISSUE_TYPES,
    OBJECT_PARTS,
    RISK_FLAGS,
    SEVERITIES,
)


BOOLEAN_VALUES = {"true", "false"}
MISMATCH_FLAGS = {
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
}


class OutputValidationError(ValueError):
    """Raised when generated output violates the official contract."""


def _tokens(value: str, allowed: set[str], field: str, row_number: int) -> list[str]:
    if value == "none":
        return []
    tokens = value.split(";")
    if not tokens or any(not token or token.strip() != token for token in tokens):
        raise OutputValidationError(
            f"Row {row_number}: {field} is not a canonical semicolon-separated string."
        )
    if "none" in tokens or any(token not in allowed for token in tokens):
        raise OutputValidationError(
            f"Row {row_number}: {field} contains an unsupported value."
        )
    if len(tokens) != len(set(tokens)):
        raise OutputValidationError(f"Row {row_number}: {field} contains duplicates.")
    return tokens


def validate_output_rows(
    rows: list[dict[str, str]],
    claims: list[dict[str, Any]],
    required_columns: list[str],
    expected_row_count: int = 44,
) -> None:
    """Validate row count, schema, enums, IDs, delimiters, and invariants."""
    if len(rows) != expected_row_count:
        raise OutputValidationError(
            f"Expected {expected_row_count} output rows, found {len(rows)}."
        )
    if len(claims) != expected_row_count:
        raise OutputValidationError(
            f"Expected {expected_row_count} source claims, found {len(claims)}."
        )

    for row_number, (row, claim) in enumerate(zip(rows, claims, strict=True), start=1):
        if list(row) != required_columns or len(row) != 14:
            raise OutputValidationError(
                f"Row {row_number}: output columns do not match the required 14-column order."
            )
        missing = [column for column in required_columns if not str(row.get(column, "")).strip()]
        if missing:
            raise OutputValidationError(
                f"Row {row_number}: missing required fields: {', '.join(missing)}."
            )

        for input_field in ("user_id", "image_paths", "user_claim", "claim_object"):
            if row[input_field] != claim[input_field]:
                raise OutputValidationError(
                    f"Row {row_number}: {input_field} does not match the source claim."
                )

        if row["evidence_standard_met"] not in BOOLEAN_VALUES:
            raise OutputValidationError(f"Row {row_number}: invalid evidence_standard_met.")
        if row["valid_image"] not in BOOLEAN_VALUES:
            raise OutputValidationError(f"Row {row_number}: invalid valid_image.")
        if row["claim_status"] not in CLAIM_STATUSES:
            raise OutputValidationError(f"Row {row_number}: invalid claim_status.")
        if row["issue_type"] not in ISSUE_TYPES:
            raise OutputValidationError(f"Row {row_number}: invalid issue_type.")
        if row["severity"] not in SEVERITIES:
            raise OutputValidationError(f"Row {row_number}: invalid severity.")

        object_parts = OBJECT_PARTS.get(row["claim_object"])
        if object_parts is None or row["object_part"] not in object_parts:
            raise OutputValidationError(
                f"Row {row_number}: object_part is invalid for {row['claim_object']}."
            )

        risk_flags = set(_tokens(row["risk_flags"], RISK_FLAGS, "risk_flags", row_number))
        image_ids = {
            PurePosixPath(path.strip()).stem
            for path in row["image_paths"].split(";")
            if path.strip()
        }
        supporting_ids = set(
            _tokens(
                row["supporting_image_ids"],
                image_ids | {"none"},
                "supporting_image_ids",
                row_number,
            )
        )
        if not supporting_ids.issubset(image_ids):
            raise OutputValidationError(
                f"Row {row_number}: supporting_image_ids contains an ID not supplied for the claim."
            )

        if row["claim_status"] == "supported":
            if not supporting_ids:
                raise OutputValidationError(
                    f"Row {row_number}: supported verdict has no supporting image ID."
                )
            if row["evidence_standard_met"] == "false":
                raise OutputValidationError(
                    f"Row {row_number}: supported verdict has insufficient evidence."
                )
            if risk_flags & MISMATCH_FLAGS:
                raise OutputValidationError(
                    f"Row {row_number}: supported verdict contains mismatch flags."
                )
        if row["claim_status"] == "not_enough_information" and supporting_ids:
            raise OutputValidationError(
                f"Row {row_number}: NEI verdict must use supporting_image_ids=none."
            )
        if row["issue_type"] == "none" and row["severity"] != "none":
            raise OutputValidationError(
                f"Row {row_number}: issue_type=none requires severity=none."
            )


def validate_output_file(
    path: Path,
    claims: list[dict[str, Any]],
    required_columns: list[str],
    expected_row_count: int = 44,
) -> None:
    """Read a generated CSV back from disk and validate the final artifact."""
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != required_columns or len(reader.fieldnames or []) != 14:
            raise OutputValidationError(
                "Output CSV does not have the exact required 14-column header order."
            )
        rows = list(reader)
    validate_output_rows(rows, claims, required_columns, expected_row_count)
