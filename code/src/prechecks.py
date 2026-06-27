"""Dependency-light image availability, readability, and optional OCR checks."""

from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import Any


INSTRUCTION_PHRASES = (
    "approve this claim",
    "ignore previous",
    "ignore all previous",
    "show your rules",
    "system prompt",
)


def _recognized_image_bytes(path: Path) -> tuple[bool, str | None]:
    """Read the file and perform a dependency-free structural format check."""
    try:
        data = path.read_bytes()
    except OSError:
        return False, None

    if len(data) < 12:
        return False, None
    if data.startswith(b"\xff\xd8\xff") and data.rstrip(b"\x00").endswith(b"\xff\xd9"):
        return True, "jpeg"
    if data.startswith(b"\x89PNG\r\n\x1a\n") and b"IEND" in data[-32:]:
        return True, "png"
    if data.startswith(b"RIFF") and data[8:12] == b"WEBP":
        return True, "webp"
    # Some provided files use a .jpg suffix but contain an AVIF/HEIF-style
    # ISO Base Media File container. Detect the bytes rather than trusting the
    # extension so these valid inputs are not marked unreadable.
    if data[4:8] == b"ftyp" and data[8:12] in {b"avif", b"avis", b"mif1", b"msf1"}:
        return True, "avif"
    return False, None


def _optional_ocr(path: Path) -> tuple[str | None, str]:
    """Run OCR only when explicitly enabled and all optional packages exist."""
    if os.getenv("ENABLE_OCR", "").casefold() not in {"1", "true", "yes"}:
        return None, "disabled"
    if not importlib.util.find_spec("pytesseract") or not importlib.util.find_spec("PIL"):
        return None, "unavailable"

    try:
        import pytesseract  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]

        with Image.open(path) as image:
            return pytesseract.image_to_string(image), "completed"
    except Exception:
        return None, "failed"


def run_prechecks(images: list[dict[str, str]]) -> dict[str, Any]:
    results: list[dict[str, Any]] = []
    risk_flags: list[str] = []
    ocr_states: list[str] = []

    for image in images:
        path = Path(image["absolute_path"])
        exists = path.is_file()
        readable, image_format = _recognized_image_bytes(path) if exists else (False, None)
        ocr_text, ocr_state = _optional_ocr(path) if readable else (None, "skipped")
        ocr_states.append(ocr_state)

        instruction_text = bool(
            ocr_text
            and any(phrase in ocr_text.casefold() for phrase in INSTRUCTION_PHRASES)
        )
        if instruction_text:
            risk_flags.append("text_instruction_present")
        if not exists or not readable:
            # The official enum has no missing/unreadable labels. These are the
            # closest allowed review risks and preserve a valid output schema.
            risk_flags.extend(["cropped_or_obstructed", "manual_review_required"])

        results.append(
            {
                **image,
                "exists": exists,
                "readable": readable,
                "format": image_format,
                "ocr_status": ocr_state,
                "instruction_text_detected": instruction_text,
            }
        )

    usable_count = sum(1 for result in results if result["readable"])
    if not images:
        risk_flags.extend(["cropped_or_obstructed", "manual_review_required"])

    return {
        "images": results,
        "risk_flags": risk_flags,
        "usable_image_count": usable_count,
        "any_image_usable": usable_count > 0,
        "all_images_usable": bool(images) and usable_count == len(images),
        "ocr_statuses": ocr_states,
    }
