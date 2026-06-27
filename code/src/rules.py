"""Deterministic validation, history enrichment, and consistency rules."""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any


CLAIM_STATUSES = {"supported", "contradicted", "not_enough_information"}
ISSUE_TYPES = {
    "dent",
    "scratch",
    "crack",
    "glass_shatter",
    "broken_part",
    "missing_part",
    "torn_packaging",
    "crushed_packaging",
    "water_damage",
    "stain",
    "none",
    "unknown",
}
OBJECT_PARTS = {
    "car": {
        "front_bumper", "rear_bumper", "door", "hood", "windshield",
        "side_mirror", "headlight", "taillight", "fender", "quarter_panel",
        "body", "unknown",
    },
    "laptop": {
        "screen", "keyboard", "trackpad", "hinge", "lid", "corner", "port",
        "base", "body", "unknown",
    },
    "package": {
        "box", "package_corner", "package_side", "seal", "label", "contents",
        "item", "unknown",
    },
}
RISK_FLAG_ORDER = [
    "blurry_image",
    "cropped_or_obstructed",
    "low_light_or_glare",
    "wrong_angle",
    "wrong_object",
    "wrong_object_part",
    "damage_not_visible",
    "claim_mismatch",
    "possible_manipulation",
    "non_original_image",
    "text_instruction_present",
    "user_history_risk",
    "manual_review_required",
]
RISK_FLAGS = {"none", *RISK_FLAG_ORDER}
HISTORY_RISK_FLAGS = {"user_history_risk", "manual_review_required"}
SEVERITIES = {"none", "low", "medium", "high", "unknown"}


def _as_items(value: Any) -> list[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [item.strip() for item in value.split(";") if item.strip()]
    if isinstance(value, Iterable) and not isinstance(value, (bytes, Mapping)):
        return [str(item).strip() for item in value if str(item).strip()]
    return []


def _as_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().casefold()
        if normalized == "true":
            return True
        if normalized == "false":
            return False
    return default


def _enum(value: Any, allowed: set[str], default: str) -> str:
    normalized = str(value).strip() if value is not None else ""
    return normalized if normalized in allowed else default


def _text(value: Any, default: str) -> str:
    normalized = str(value).strip() if value is not None else ""
    return normalized or default


def _risk_string(*sources: Any) -> str:
    selected = {
        item for source in sources for item in _as_items(source) if item in RISK_FLAGS
    }
    selected.discard("none")
    ordered = [flag for flag in RISK_FLAG_ORDER if flag in selected]
    return ";".join(ordered) if ordered else "none"


def _valid_supporting_ids(value: Any, image_ids: list[str]) -> str:
    requested = set(_as_items(value))
    ordered = [image_id for image_id in image_ids if image_id in requested]
    return ";".join(ordered) if ordered else "none"


def normalize_prediction(
    claim: dict[str, Any], proposed: Any, prechecks: dict[str, Any]
) -> dict[str, str]:
    """Normalize a model/stub proposal into the official prediction schema."""
    prediction = proposed if isinstance(proposed, Mapping) else {}

    evidence_met = _as_bool(prediction.get("evidence_standard_met"), False)
    valid_image = _as_bool(prediction.get("valid_image"), False)
    claim_status = _enum(
        prediction.get("claim_status"), CLAIM_STATUSES, "not_enough_information"
    )
    issue_type = _enum(prediction.get("issue_type"), ISSUE_TYPES, "unknown")
    object_part = _enum(
        prediction.get("object_part"),
        OBJECT_PARTS.get(claim["claim_object"], {"unknown"}),
        "unknown",
    )
    severity = _enum(prediction.get("severity"), SEVERITIES, "unknown")

    # Availability is deterministic and takes precedence over analyzer claims.
    if not prechecks.get("any_image_usable", False):
        evidence_met = False
        valid_image = False
        claim_status = "not_enough_information"
    elif not valid_image:
        evidence_met = False
        claim_status = "not_enough_information"

    # A supported verdict is impossible when the evidence standard is not met.
    if not evidence_met and claim_status == "supported":
        claim_status = "not_enough_information"

    supporting_ids = _valid_supporting_ids(
        prediction.get("supporting_image_ids"), claim["image_ids"]
    )
    # A supported verdict must be grounded in at least one supplied image ID.
    if claim_status == "supported" and supporting_ids == "none":
        claim_status = "not_enough_information"
    if claim_status == "not_enough_information":
        supporting_ids = "none"

    # The absence of a visible issue has no damage severity.
    if issue_type == "none":
        severity = "none"

    # History is merged only after the verdict is finalized, and only as risk.
    history_flags = [
        flag
        for flag in _as_items(
            claim.get("user_history", {}).get("history_flags", "none")
        )
        if flag in HISTORY_RISK_FLAGS
    ]
    risk_flags = _risk_string(
        prediction.get("risk_flags"), prechecks.get("risk_flags"), history_flags
    )
    if not prechecks.get("any_image_usable", False):
        risk_flags = _risk_string(risk_flags, "manual_review_required")
    if any(
        flag in _as_items(risk_flags)
        for flag in ("possible_manipulation", "non_original_image")
    ):
        risk_flags = _risk_string(risk_flags, "manual_review_required")

    # Enforce only logically safe verdict constraints from analyzer observations.
    # History-only flags never participate in these verdict decisions.
    verdict_flags = set(_as_items(risk_flags))
    if claim_status == "supported":
        if "wrong_object" in verdict_flags or "wrong_object_part" in verdict_flags:
            claim_status = "not_enough_information"
            evidence_met = False
            supporting_ids = "none"
        elif (
            "claim_mismatch" in verdict_flags
            or "damage_not_visible" in verdict_flags
            or issue_type == "none"
        ):
            claim_status = "contradicted"

    return {
        "evidence_standard_met": str(evidence_met).lower(),
        "evidence_standard_met_reason": _text(
            prediction.get("evidence_standard_met_reason"),
            "Evidence sufficiency could not be determined.",
        ),
        "risk_flags": risk_flags,
        "issue_type": issue_type,
        "object_part": object_part,
        "claim_status": claim_status,
        "claim_status_justification": _text(
            prediction.get("claim_status_justification"),
            "The available evidence was insufficient for an automated decision.",
        ),
        "supporting_image_ids": supporting_ids,
        "valid_image": str(valid_image).lower(),
        "severity": severity,
    }
