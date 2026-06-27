"""Load and enrich claim inputs using deterministic local data joins."""

from __future__ import annotations

import csv
from pathlib import Path, PurePosixPath
from typing import Any


ISSUE_FAMILY_KEYWORDS: dict[str, list[tuple[str, tuple[str, ...]]]] = {
    "car": [
        ("dent or scratch", ("dent", "scratch", "scrape", "bumper", "door", "hood", "fender", "panel", "hail")),
        ("crack, broken, or missing part", ("crack", "shatter", "broken", "missing", "windshield", "glass", "light", "mirror")),
        ("vehicle identity or orientation", ("different car", "wrong car", "vehicle identity", "left side", "right side")),
    ],
    "laptop": [
        ("screen, keyboard, or trackpad", ("screen", "display", "keyboard", "key", "trackpad", "touchpad", "stain")),
        ("hinge, lid, corner, body, or port", ("hinge", "lid", "corner", "body", "base", "port")),
    ],
    "package": [
        ("crushed, torn, or seal damage", ("crush", "torn", "tear", "seal", "opened", "box", "corner", "flap")),
        ("water, stain, or label damage", ("water", "wet", "stain", "label")),
        ("contents or inner item", ("content", "inside", "item", "product", "missing", "empty")),
    ],
}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def _resolve_image(dataset_root: Path, raw_path: str) -> dict[str, str]:
    relative = Path(*PurePosixPath(raw_path).parts)
    return {
        "path": raw_path,
        "absolute_path": str((dataset_root / relative).resolve()),
        "image_id": PurePosixPath(raw_path).stem,
    }


def infer_issue_families(claim_object: str, claim_text: str) -> list[str]:
    """Infer zero or more requirement families using transparent keywords."""
    normalized = claim_text.casefold()
    return [
        family
        for family, keywords in ISSUE_FAMILY_KEYWORDS.get(claim_object, [])
        if any(keyword in normalized for keyword in keywords)
    ]


def _match_requirements(
    requirements: list[dict[str, str]],
    claim_object: str,
    issue_families: list[str],
    image_count: int,
) -> list[dict[str, str]]:
    matched: list[dict[str, str]] = []
    for requirement in requirements:
        requirement_object = requirement["claim_object"]
        applies_to = requirement["applies_to"]
        if requirement_object == "all" and applies_to == "multi-image rows" and image_count < 2:
            continue
        if requirement_object == "all" or (
            requirement_object == claim_object and applies_to in issue_families
        ):
            matched.append(requirement)
    return matched


def load_claim_contexts(
    repo_root: Path, claims_filename: str = "claims.csv"
) -> list[dict[str, Any]]:
    """Load a claim CSV and attach paths, history, and relevant evidence rules."""
    dataset_root = repo_root / "dataset"
    claims = _read_csv(dataset_root / claims_filename)
    histories = {
        row["user_id"]: row for row in _read_csv(dataset_root / "user_history.csv")
    }
    requirements = _read_csv(dataset_root / "evidence_requirements.csv")

    contexts: list[dict[str, Any]] = []
    for row in claims:
        raw_paths = [path.strip() for path in row["image_paths"].split(";") if path.strip()]
        issue_families = infer_issue_families(row["claim_object"], row["user_claim"])
        contexts.append(
            {
                **row,
                "images": [_resolve_image(dataset_root, path) for path in raw_paths],
                "image_ids": [PurePosixPath(path).stem for path in raw_paths],
                "user_history": histories.get(row["user_id"], {}),
                "inferred_issue_families": issue_families,
                "evidence_requirements": _match_requirements(
                    requirements, row["claim_object"], issue_families, len(raw_paths)
                ),
            }
        )
    return contexts
