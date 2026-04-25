from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Dict, Iterable, List, Optional


ALLOWED_IMAGE_CONTENT_TYPES = {
    "image/jpeg",
    "image/jpg",
    "image/png",
    "image/tiff",
    "image/webp",
}

ALLOWED_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".tif", ".tiff", ".webp"}


class ReceiptPipelineError(Exception):
    """Base exception for predictable pipeline errors."""


class InputValidationError(ReceiptPipelineError):
    """Raised when the input upload is invalid."""


class OCRExecutionError(ReceiptPipelineError):
    """Raised when OCR execution fails."""


class OCREmptyError(ReceiptPipelineError):
    """Raised when OCR completes but returns no text."""


class STRRenderingError(ReceiptPipelineError):
    """Raised when STR rendering cannot produce meaningful text."""


class LLMExtractionError(ReceiptPipelineError):
    """Raised when the LLM response cannot be parsed or validated."""


def normalize_whitespace(value: str) -> str:
    return " ".join(value.split())


def normalize_for_match(value: Optional[str]) -> str:
    if value is None:
        return ""
    return re.sub(r"[^A-Z0-9]+", "", value.upper())


def validate_image_upload(
    image_bytes: bytes,
    filename: Optional[str],
    content_type: Optional[str],
    max_image_bytes: int,
) -> None:
    if not image_bytes:
        raise InputValidationError("Uploaded file is empty.")
    if len(image_bytes) > max_image_bytes:
        raise InputValidationError(
            "Uploaded file exceeds the configured maximum size."
        )
    if content_type and content_type.lower() not in ALLOWED_IMAGE_CONTENT_TYPES:
        raise InputValidationError(
            "Unsupported content type. Expected a common receipt image format."
        )
    if filename:
        suffix = Path(filename).suffix.lower()
        if suffix and suffix not in ALLOWED_IMAGE_EXTENSIONS:
            raise InputValidationError(
                "Unsupported file extension. Expected jpg, png, tiff, or webp."
            )


def strip_code_fences(text: str) -> str:
    cleaned = text.strip()
    if cleaned.startswith("```") and cleaned.endswith("```"):
        lines = cleaned.splitlines()
        if len(lines) >= 2:
            return "\n".join(lines[1:-1]).strip()
    return cleaned


def extract_first_json_object(text: str) -> str:
    in_string = False
    escaped = False
    depth = 0
    start_index = -1

    for index, character in enumerate(text):
        if character == "\\" and in_string:
            escaped = not escaped
            continue

        if character == '"' and not escaped:
            in_string = not in_string

        if not in_string:
            if character == "{":
                if depth == 0:
                    start_index = index
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0 and start_index >= 0:
                    return text[start_index : index + 1]

        if character != "\\":
            escaped = False

    raise ValueError("No complete JSON object found in the text.")


def load_jsonl(path: Path) -> List[Dict[str, object]]:
    rows: List[Dict[str, object]] = []
    with path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def mean(values: Iterable[float]) -> Optional[float]:
    values_list = list(values)
    if not values_list:
        return None
    return sum(values_list) / float(len(values_list))

