from __future__ import annotations

from datetime import date
import json
import re
from functools import lru_cache
from typing import Dict, List, Optional, Tuple

from pydantic import ValidationError

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.llm_client import BaseLLMClient, LocalTransformersLLMClient
from receipt_pipeline.schemas import ReceiptFields
from receipt_pipeline.utils import (
    LLMExtractionError,
    extract_first_json_object,
    strip_code_fences,
)


PROMPT_TEMPLATE = """You are given OCR-derived spatial text from a single receipt.
Extract the receipt fields below and return JSON only.

Rules:
- Output one JSON object only.
- Use exactly these keys: company, address, date, total.
- Keep values close to the source text.
- If a field is missing, return an empty string.
- `company` means the seller or store name printed in the receipt header.
- Do not use customer names, cashier names, or `Bill To` / buyer information as `company`.
- Prefer a header business name over isolated personal names.
- For `total`, prefer the final payable total, especially lines like `TOTAL` or `Total Inclusive GST`.

Required JSON schema:
{{"company": "...", "address": "...", "date": "...", "total": "..."}}

Receipt STR:
{str_text}
"""

DATE_PATTERN = re.compile(r"\b(\d{1,2})([/-])(\d{1,2})\2(\d{2,4})\b")
TEXTUAL_DATE_PATTERN = re.compile(r"\b(\d{1,2})\s+([A-Za-z]{3,9})\s+(\d{2,4})\b")
MONTH_LOOKUP = {
    "jan": "01",
    "feb": "02",
    "mar": "03",
    "apr": "04",
    "may": "05",
    "jun": "06",
    "jul": "07",
    "aug": "08",
    "sep": "09",
    "sept": "09",
    "oct": "10",
    "nov": "11",
    "dec": "12",
}


class ReceiptExtractor:
    def __init__(
        self,
        llm_client: Optional[BaseLLMClient] = None,
        settings: Optional[Settings] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.llm_client = llm_client or LocalTransformersLLMClient(self.settings)

    @property
    def model_name(self) -> str:
        return getattr(self.llm_client, "model_name", "unknown")

    def extract_from_str(self, str_text: str) -> ReceiptFields:
        fields, _ = self.extract_with_metadata(str_text)
        return fields

    def refine_fields_with_header_str(
        self,
        str_text: str,
        fields: ReceiptFields,
    ) -> Tuple[ReceiptFields, List[str]]:
        warnings: List[str] = []
        refined_fields = fields

        refined_company, company_warning = self._maybe_refine_company_from_header(
            str_text=str_text,
            extracted_company=refined_fields.company,
        )
        if company_warning:
            warnings.append("Paddle header hint: {0}".format(company_warning))
            refined_fields = refined_fields.model_copy(update={"company": refined_company})

        refined_address, address_warning = self._maybe_refine_address_from_header(
            str_text=str_text,
            extracted_company=refined_fields.company,
            extracted_address=refined_fields.address,
        )
        if address_warning:
            warnings.append("Paddle header hint: {0}".format(address_warning))
            refined_fields = refined_fields.model_copy(update={"address": refined_address})

        refined_fields = refined_fields.model_copy(
            update={
                "company": self._clean_company_text(refined_fields.company),
                "address": self._clean_address_text(refined_fields.address),
            }
        )
        return refined_fields, warnings

    def extract_with_metadata(self, str_text: str) -> Tuple[ReceiptFields, Dict[str, object]]:
        normalized_text = str_text.strip()
        if not normalized_text:
            raise LLMExtractionError("STR text is empty; nothing can be extracted.")

        prompt = PROMPT_TEMPLATE.format(str_text=normalized_text)
        raw_response = self.llm_client.complete(prompt)
        warnings: List[str] = []
        cleaned_response = strip_code_fences(raw_response)
        if cleaned_response != raw_response.strip():
            warnings.append(
                "LLM response contained markdown fences that were removed before validation."
            )

        payload_text = cleaned_response
        try:
            payload = json.loads(payload_text)
        except json.JSONDecodeError:
            try:
                payload_text = extract_first_json_object(cleaned_response)
                payload = json.loads(payload_text)
            except (ValueError, json.JSONDecodeError) as exc:
                raise LLMExtractionError(
                    "LLM output did not contain a valid JSON object."
                ) from exc
            warnings.append(
                "LLM response required JSON object extraction before schema validation."
            )

        payload, payload_warnings = self._coerce_payload(payload)
        warnings.extend(payload_warnings)

        try:
            fields = ReceiptFields.model_validate(payload)
        except ValidationError as exc:
            raise LLMExtractionError(
                "LLM JSON did not match the expected receipt schema."
            ) from exc

        refined_company, company_warning = self._maybe_refine_company_from_header(
            str_text=normalized_text,
            extracted_company=fields.company,
        )
        if company_warning:
            warnings.append(company_warning)
            fields = fields.model_copy(update={"company": refined_company})

        refined_address, address_warning = self._maybe_refine_address_from_header(
            str_text=normalized_text,
            extracted_company=fields.company,
            extracted_address=fields.address,
        )
        if address_warning:
            warnings.append(address_warning)
            fields = fields.model_copy(update={"address": refined_address})

        refined_date, date_warning = self._maybe_refine_date_from_str(
            str_text=normalized_text,
            extracted_date=fields.date,
        )
        if date_warning:
            warnings.append(date_warning)
            fields = fields.model_copy(update={"date": refined_date})

        refined_total, total_warning = self._maybe_refine_total_from_str(
            str_text=normalized_text,
            extracted_total=fields.total,
        )
        if total_warning:
            warnings.append(total_warning)
            fields = fields.model_copy(update={"total": refined_total})

        fields = fields.model_copy(
            update={
                "company": self._clean_company_text(fields.company),
                "address": self._clean_address_text(fields.address),
                "date": self._clean_date_text(fields.date),
                "total": self._clean_total_text(fields.total),
            }
        )

        return fields, {"raw_response": raw_response, "warnings": warnings}

    @staticmethod
    def _coerce_payload(payload: object) -> Tuple[object, List[str]]:
        warnings: List[str] = []
        if isinstance(payload, dict) and "fields" in payload and isinstance(payload["fields"], dict):
            warnings.append("LLM payload used a nested 'fields' object; unwrapped before validation.")
            return payload["fields"], warnings
        return payload, warnings

    @classmethod
    def _maybe_refine_company_from_header(
        cls,
        str_text: str,
        extracted_company: str,
    ) -> Tuple[str, Optional[str]]:
        raw_header_candidate = cls._pick_header_company_candidate(str_text)
        if not raw_header_candidate:
            return extracted_company, None

        lines = [cls._clean_line(line) for line in str_text.splitlines()]
        lines = [line for line in lines if line]
        header_boundary = cls._find_header_boundary_index(lines)
        header_index = cls._find_matching_line_index(lines, raw_header_candidate)
        extracted_index = cls._find_matching_line_index(lines, extracted_company)
        header_candidate = cls._sanitize_company_candidate(raw_header_candidate)
        extracted_markers = cls._business_marker_score(extracted_company)
        candidate_markers = cls._business_marker_score(header_candidate)
        extracted_suspicious = cls._looks_suspicious_as_company(extracted_company)

        should_override = False
        if extracted_suspicious and candidate_markers > 0:
            should_override = True
        elif candidate_markers >= 2 and extracted_markers == 0:
            should_override = True
        elif (
            cls._normalize_company_text(extracted_company)
            and cls._normalize_company_text(extracted_company)
            in cls._normalize_company_text(header_candidate)
            and candidate_markers > extracted_markers
        ):
            should_override = True
        elif (
            candidate_markers > extracted_markers
            and len(extracted_company.split()) <= 2
            and len(header_candidate.split()) >= 3
        ):
            should_override = True
        elif cls._is_header_company_extension(
            extracted_company=extracted_company,
            header_candidate=header_candidate,
            extracted_markers=extracted_markers,
            candidate_markers=candidate_markers,
        ):
            should_override = True
        elif (
            header_index is not None
            and header_index < header_boundary
            and extracted_index is not None
            and extracted_index >= header_boundary
        ):
            should_override = True

        if not should_override:
            if cls._normalize_company_text(extracted_company) == cls._normalize_company_text(header_candidate):
                normalized_company = cls._clean_company_text(header_candidate)
                if normalized_company != cls._clean_company_text(extracted_company):
                    warning = (
                        "Company field was normalized to the receipt-header formatting "
                        "because the header and extracted company matched semantically."
                    )
                    return normalized_company, warning
            return extracted_company, None

        if cls._normalize_company_text(extracted_company) == cls._normalize_company_text(header_candidate):
            return extracted_company, None

        warning = (
            "Company field was replaced with a stronger receipt-header candidate "
            "because the LLM output looked like a non-store identifier."
        )
        return header_candidate, warning

    @classmethod
    def _maybe_refine_address_from_header(
        cls,
        str_text: str,
        extracted_company: str,
        extracted_address: str,
    ) -> Tuple[str, Optional[str]]:
        lines = [cls._clean_line(line) for line in str_text.splitlines()]
        lines = [line for line in lines if line]
        header_boundary = cls._find_header_boundary_index(lines)
        company_index = cls._find_matching_line_index(lines[:header_boundary], extracted_company)
        if company_index is None:
            header_company = cls._pick_header_company_candidate(str_text)
            if header_company:
                company_index = cls._find_matching_line_index(lines[:header_boundary], header_company)
        if company_index is None:
            return extracted_address, None

        address_lines: List[str] = []
        fallback_location: Optional[str] = None
        for line in lines[company_index + 1 : header_boundary]:
            lowered = line.lower()
            if cls._is_address_stop_line(lowered):
                if address_lines:
                    break
                continue
            if sum(character.isalpha() for character in line) < 5:
                if address_lines:
                    break
                continue
            if cls._is_address_like_line(line):
                address_lines.append(line)
                if len(address_lines) >= 4:
                    break
                continue

            if address_lines:
                break

            if fallback_location is None and cls._looks_like_short_header_location(line):
                fallback_location = line
                continue

            if cls._looks_like_alias_or_legal_header_noise(line):
                continue

            if cls._business_marker_score(line) > 0:
                continue

        if not address_lines:
            if fallback_location:
                address_lines = [fallback_location]
            else:
                return extracted_address, None

        if not address_lines:
            return extracted_address, None

        header_address = cls._clean_address_text(", ".join(address_lines))
        cleaned_extracted_address = cls._clean_address_text(extracted_address)
        if not header_address:
            return extracted_address, None

        should_override = False
        if cls._looks_suspicious_as_address(extracted_address):
            should_override = True
        elif cls._normalize_address_text(header_address) == cls._normalize_address_text(cleaned_extracted_address):
            if header_address != cleaned_extracted_address:
                warning = (
                    "Address field was normalized to the receipt-header formatting "
                    "because the header and extracted address matched semantically."
                )
                return header_address, warning
            return extracted_address, None
        elif cls._address_quality_score(header_address) > cls._address_quality_score(cleaned_extracted_address):
            should_override = True

        if not should_override:
            return extracted_address, None

        warning = (
            "Address field was replaced with a cleaner receipt-header candidate "
            "because the extracted address contained non-address header noise."
        )
        return header_address, warning

    @classmethod
    def _pick_header_company_candidate(cls, str_text: str) -> Optional[str]:
        lines = [cls._clean_line(line) for line in str_text.splitlines()]
        lines = [line for line in lines if line]
        primary_lines = cls._header_region_lines(lines)
        best_line, best_score = cls._best_company_candidate(primary_lines)
        merged_line, merged_score = cls._best_multiline_company_candidate(primary_lines)
        if merged_score > best_score:
            best_line, best_score = merged_line, merged_score
        if best_score >= 4:
            return best_line

        best_line, best_score = cls._best_company_candidate(lines[:12])
        merged_line, merged_score = cls._best_multiline_company_candidate(lines[:12])
        if merged_score > best_score:
            best_line, best_score = merged_line, merged_score
        if best_score >= 4:
            return best_line
        return None

    @classmethod
    def _best_company_candidate(cls, lines: List[str]) -> Tuple[Optional[str], int]:
        best_line: Optional[str] = None
        best_score = 0
        for index, line in enumerate(lines):
            score = cls._score_company_candidate(line, index)
            if score > best_score:
                best_score = score
                best_line = line
        return best_line, best_score

    @classmethod
    def _best_multiline_company_candidate(cls, lines: List[str]) -> Tuple[Optional[str], int]:
        best_line: Optional[str] = None
        best_score = 0
        for index in range(len(lines) - 1):
            merged_candidate = cls._maybe_merge_company_lines(lines[index], lines[index + 1])
            if not merged_candidate:
                continue
            score = cls._score_company_candidate(merged_candidate, index) + 2
            if score > best_score:
                best_score = score
                best_line = merged_candidate
        return best_line, best_score

    @classmethod
    def _maybe_merge_company_lines(cls, first_line: str, second_line: str) -> Optional[str]:
        lowered_second = second_line.lower()
        lowered_first = first_line.lower()
        legal_suffix_markers = (
            "sdn",
            "bhd",
            "s/b",
            "sb",
            "corp",
            "corporation",
            "company",
            "co.",
            "limited",
            "ltd",
            "llc",
            "inc",
        )
        if cls._is_address_like_line(second_line) or cls._is_address_stop_line(lowered_second):
            return None
        if "copy" in lowered_first:
            return None
        if cls._looks_suspicious_as_company(first_line) and cls._business_marker_score(first_line) == 0:
            return None
        if len(second_line.split()) > 4:
            return None
        if not any(marker in lowered_second for marker in legal_suffix_markers):
            return None
        if sum(character.isalpha() for character in first_line) < 6:
            return None
        return "{0} {1}".format(first_line, second_line)

    @classmethod
    def _header_region_lines(cls, lines: List[str]) -> List[str]:
        header_boundary = cls._find_header_boundary_index(lines)
        return lines[: min(header_boundary, 12)]

    @staticmethod
    def _find_header_boundary_index(lines: List[str]) -> int:
        boundary_markers = (
            "invoice",
            "receipt",
            "date",
            "cashier",
            "description",
            "bill to",
            "gst summary",
            "total amount",
            "payment",
            "cash",
            "item/desc",
            "qty",
            "quantity",
            "station",
            "customer",
        )
        for index, line in enumerate(lines):
            lowered = line.lower()
            if any(marker in lowered for marker in boundary_markers):
                return index
        return len(lines)

    @classmethod
    def _find_matching_line_index(cls, lines: List[str], text: str) -> Optional[int]:
        target = cls._normalize_company_text(text)
        target_tokens = cls._meaningful_company_tokens(text)
        if not target:
            return None
        for index, line in enumerate(lines):
            normalized_line = cls._normalize_company_text(line)
            if not normalized_line:
                continue
            if normalized_line == target:
                return index
            if normalized_line in target or target in normalized_line:
                return index
            line_tokens = cls._meaningful_company_tokens(line)
            if target_tokens and line_tokens and cls._has_company_token_match(target_tokens, line_tokens):
                return index
        return None

    @classmethod
    def _score_company_candidate(cls, line: str, index: int) -> int:
        lowered = line.lower()
        if any(marker in lowered for marker in ("email", "@", "www.", ".com", ".net", ".org")):
            return 0
        if any(
            marker in lowered
            for marker in (
                "tax invoice",
                "invoice",
                "roc no",
                "tel:",
                "fax:",
                "cashier",
                "bill to",
                "description",
                "approval code",
                "goods sold",
                "thank you",
            )
        ):
            return 0
        if sum(character.isalpha() for character in line) < 6:
            return 0

        score = 1
        if index <= 4:
            score += 2
        if cls._is_mostly_uppercase(line):
            score += 2
        score += cls._business_marker_score(line) * 3
        if re.search(r"\d", line):
            score -= 2
        if len(line.split()) == 1:
            score -= 1
        return score

    @staticmethod
    def _clean_line(line: str) -> str:
        return " ".join(line.split()).strip(" -:,.")

    @staticmethod
    def _normalize_company_text(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    @classmethod
    def _sanitize_company_candidate(cls, text: str) -> str:
        sanitized = re.sub(r"(?<=[A-Za-z])!(?=[A-Za-z]|$)", "I", text)
        sanitized = re.sub(r"\bBAD\b", "BHD", sanitized, flags=re.IGNORECASE)
        sanitized = re.sub(r"\bNEFWORK\b", "NETWORK", sanitized, flags=re.IGNORECASE)
        meaningful_tokens = cls._meaningful_company_tokens(sanitized)
        extracted_phrase = cls._extract_company_phrase(sanitized)
        extracted_tokens = cls._meaningful_company_tokens(extracted_phrase or "")
        if extracted_phrase and (
            re.search(r"\d", sanitized)
            or len(meaningful_tokens) - len(extracted_tokens) >= 3
            or len(extracted_tokens) >= max(2, len(meaningful_tokens) - 1)
        ):
            sanitized = extracted_phrase
        sanitized = re.sub(r"\s*\([A-Za-z0-9-]{5,}\)\s*$", "", sanitized)
        return " ".join(sanitized.split())

    @classmethod
    def _clean_company_text(cls, text: str) -> str:
        return " ".join(cls._sanitize_company_candidate(text).split())

    @classmethod
    def _meaningful_company_tokens(cls, text: str) -> List[str]:
        tokens: List[str] = []
        for raw_token in re.findall(r"[A-Za-z/&.]+", text):
            normalized = raw_token.strip(".,:;()[]{}").lower()
            if not normalized:
                continue
            if normalized in cls._company_noise_tokens():
                continue
            if normalized == "&":
                tokens.append(normalized)
                continue
            if not re.search(r"[a-z]", normalized):
                continue
            tokens.append(normalized)
        return tokens

    @classmethod
    def _has_company_token_match(cls, target_tokens: List[str], line_tokens: List[str]) -> bool:
        overlap = 0
        for token in target_tokens:
            if any(token == line_token or token in line_token or line_token in token for line_token in line_tokens):
                overlap += 1
        return overlap >= max(2, len(target_tokens) - 1)

    @classmethod
    def _extract_company_phrase(cls, text: str) -> Optional[str]:
        tokens = cls._meaningful_company_tokens(text)
        if len(tokens) < 2:
            return None

        marker_indices = [
            index for index, token in enumerate(tokens) if cls._is_company_marker_token(token)
        ]
        if not marker_indices:
            return None

        first_marker = marker_indices[0]
        if first_marker >= 3:
            prefix_start = first_marker - 1
        else:
            prefix_start = max(0, first_marker - 2)
        prefix_tokens = [token for token in tokens[prefix_start:first_marker] if token != "&"]
        core_tokens: List[str] = []
        for token in tokens[first_marker:]:
            if cls._is_company_marker_token(token) or token in {"&", "and"}:
                core_tokens.append(token)

        candidate_tokens = prefix_tokens + core_tokens
        if len(candidate_tokens) < 2:
            return None
        return " ".join(token.upper() if token != "&" else token for token in candidate_tokens)

    @classmethod
    def _is_header_company_extension(
        cls,
        extracted_company: str,
        header_candidate: str,
        extracted_markers: int,
        candidate_markers: int,
    ) -> bool:
        extracted_normalized = cls._normalize_company_text(extracted_company)
        header_normalized = cls._normalize_company_text(header_candidate)
        if not extracted_normalized or extracted_normalized == header_normalized:
            return False
        if not header_normalized.endswith(extracted_normalized):
            return False

        extracted_tokens = cls._meaningful_company_tokens(extracted_company)
        header_tokens = cls._meaningful_company_tokens(header_candidate)
        extra_token_count = len(header_tokens) - len(extracted_tokens)
        if extra_token_count <= 0 or extra_token_count > 2:
            return False
        return candidate_markers >= max(1, extracted_markers)

    @staticmethod
    def _company_noise_tokens() -> set[str]:
        return {
            "no",
            "jalan",
            "jln",
            "tel",
            "fax",
            "gst",
            "tax",
            "invoice",
            "receipt",
            "date",
            "cash",
            "km",
            "lot",
            "level",
            "bandar",
            "selangor",
            "johor",
            "klang",
            "petaling",
            "masai",
            "batang",
            "ijok",
            "permai",
            "utara",
            "selatan",
            "buloh",
            "village",
            "riverwalk",
            "batu",
            "co",
            "copy",
            "duplicate",
        }

    @staticmethod
    def _is_company_marker_token(token: str) -> bool:
        return token in {
            "sdn",
            "bhd",
            "bad",
            "sb",
            "s/b",
            "llc",
            "ltd",
            "inc",
            "corp",
            "corporation",
            "company",
            "enterprise",
            "trading",
            "store",
            "market",
            "marketing",
            "distribution",
            "restoran",
            "restaurant",
            "pharmacy",
            "hardware",
            "electrical",
            "perniagaan",
            "supermarket",
            "mart",
            "books",
            "stationery",
            "coffee",
            "kopitiam",
            "parking",
            "network",
            "channel",
        }

    @staticmethod
    def _normalize_address_text(text: str) -> str:
        return re.sub(r"[^a-z0-9]+", "", text.lower())

    @classmethod
    def _clean_address_text(cls, text: str) -> str:
        cleaned = " ".join(text.split())
        cleaned = cleaned.replace("|", " ")
        cleaned = cleaned.replace("‘", " ")
        cleaned = cleaned.replace("’", " ")
        cleaned = cleaned.replace("`", " ")
        cleaned = re.sub(r"\s*/\s*", "/", cleaned)
        cleaned = re.sub(r"(\d)\s*\.\s*(\d)", r"\1.\2", cleaned)
        cleaned = re.sub(r"\s+([,.:;])", r"\1", cleaned)
        cleaned = re.sub(r"([,.:;])(?=\S)", r"\1 ", cleaned)
        cleaned = re.sub(r",\s*[|]+\s*,?", ", ", cleaned)
        cleaned = re.sub(r"(\b\d{5})\s*,\s*([A-Za-z])", r"\1 \2", cleaned)
        cleaned = cleaned.replace("$$", "SS")
        cleaned = re.sub(r"\bfio\.\s*", "NO. ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bNo\.\s*S(\d)", r"NO. 5\1", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bNo:\s*", "NO: ", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bNo\.\s*(\d)", r"NO. \1", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"^[A-Za-z]{1,3}\s+(?=NO[.:]\s*)", "", cleaned)
        cleaned = re.sub(r"^[A-Za-z]{1,3}\s+(?=NO\.\s*\d)", "", cleaned)
        cleaned = cleaned.replace("STG KALI", "BTG KALI")
        cleaned = cleaned.replace("Sekisen", "SEKYSEN")
        cleaned = re.sub(r"\bSekysen\b", "SEKYSEN", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bKLONG\b", "KLANG", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bDARULEHSANWASY\b", "DARUL EHSAN", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bSELANGOHGAARUL\b", "SELANGOR DARUL", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bSelanger\b", "Selangor", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bSER\]\b", "SERI", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bBERSUNTAT\b", "BERJUNTAI", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bBATANG-BEI\s+VE\s+TAI\b", "BATANG BERJUNTAI", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bSUKIT\b", "BUKIT", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bANSSA\b", "ANGSA", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\bTigk\b", "Ijok", cleaned, flags=re.IGNORECASE)
        cleaned = re.sub(r"\s{2,}", " ", cleaned)
        return cleaned.strip()

    @classmethod
    def _is_address_like_line(cls, line: str) -> bool:
        lowered = line.lower()
        if any(marker in lowered for marker in ("check", "cover", "table", "cashier")):
            return False
        address_markers = (
            "jalan",
            "jln",
            "lot",
            "level",
            "no.",
            "no ",
            "km ",
            "bandar",
            "kg ",
            "sek",
            "selangor",
            "johor",
            "klang",
            "petaling",
            "masai",
            "kali",
            "malaysia",
        )
        if re.search(r"\b\d{5}\b", line):
            return True
        return any(marker in lowered for marker in address_markers)

    @staticmethod
    def _looks_like_short_header_location(line: str) -> bool:
        if re.search(r"\d", line):
            return False
        tokens = line.split()
        alpha_count = sum(character.isalpha() for character in line)
        lowered = line.lower()
        if any(
            marker in lowered
            for marker in ("formerly", "known", "licensee", "feedback", "thank", "please", "again")
        ):
            return False
        return 1 <= len(tokens) <= 4 and alpha_count >= 6

    @staticmethod
    def _looks_like_alias_or_legal_header_noise(line: str) -> bool:
        lowered = line.lower()
        markers = (
            "formerly known as",
            "known as",
            "licensee",
            "feedback",
            "download",
            "visit",
            "please come again",
            "customer service",
        )
        return any(marker in lowered for marker in markers)

    @staticmethod
    def _is_address_stop_line(lowered: str) -> bool:
        stop_markers = (
            "tel",
            "fax",
            "email",
            "gst",
            "roc",
            "reg no",
            "invoice",
            "total",
            "payment",
            "cash",
            "change",
            "qty",
            "amount",
            "code",
            "item",
            "customer",
            "station",
            "approval",
            "goods sold",
            "thank you",
            "credit note",
            "closed bill",
            "cashier",
        )
        return any(marker in lowered for marker in stop_markers)

    @classmethod
    def _looks_suspicious_as_address(cls, address: str) -> bool:
        lowered = address.lower()
        suspicious_markers = (
            "gst",
            "tel",
            "fax",
            "email",
            "@",
            "roc",
            "invoice",
            "check",
            "cover",
            "table",
            "cashier",
            "thank",
            "please",
            "again",
        )
        return any(marker in lowered for marker in suspicious_markers)

    @classmethod
    def _address_quality_score(cls, address: str) -> int:
        lowered = address.lower()
        score = sum(character.isalnum() for character in address)
        if re.search(r"\b\d{5}\b", address):
            score += 20
        if any(marker in lowered for marker in ("jalan", "jln", "lot", "bandar", "selangor", "johor", "klang")):
            score += 10
        if cls._looks_suspicious_as_address(address):
            score -= 40
        return score

    @classmethod
    def _looks_suspicious_as_company(cls, company: str) -> bool:
        lowered = company.lower().strip()
        if not lowered:
            return True
        if "@" in lowered:
            return True
        if re.fullmatch(r"[a-z0-9.-]+\.(com|net|org|co|io|biz|my)", lowered):
            return True
        if cls._business_marker_score(company) > 0:
            return False
        return len(company.split()) <= 3

    @staticmethod
    def _is_mostly_uppercase(line: str) -> bool:
        letters = [character for character in line if character.isalpha()]
        if not letters:
            return False
        uppercase_letters = [character for character in letters if character.isupper()]
        return (len(uppercase_letters) / float(len(letters))) >= 0.6

    @staticmethod
    def _business_marker_score(text: str) -> int:
        lowered = text.lower()
        markers = (
            "sdn",
            "bhd",
            "llc",
            "ltd",
            "enterprise",
            "trading",
            "store",
            "market",
            "marketing",
            "distribution",
            "restoran",
            "restaurant",
            "pharmacy",
            "hardware",
            "electrical",
            "perniagaan",
            "supermarket",
            "mart",
            "books",
            "stationery",
            "coffee",
            "kopitiam",
            "parking",
            "corporation",
            "network",
            "channel",
        )
        return sum(1 for marker in markers if marker in lowered)

    @classmethod
    def _maybe_refine_date_from_str(
        cls,
        str_text: str,
        extracted_date: str,
    ) -> Tuple[str, Optional[str]]:
        warnings: List[str] = []
        cleaned_date = cls._clean_date_text(extracted_date)

        candidate_date, candidate_score = cls._best_date_candidate_from_str(str_text)
        if not cleaned_date and candidate_date:
            warning = (
                "Date field was replaced with a stronger STR date candidate "
                "because the extracted date was empty."
            )
            return candidate_date, warning

        parsed_date = cls._parse_date_parts(cleaned_date)
        if parsed_date:
            day, separator, month, year_text = parsed_date
            repaired_parts = cls._repair_impossible_numeric_date(day, month, year_text)
            if repaired_parts is not None:
                repaired_day, repaired_month, repaired_year = repaired_parts
                repaired_date = "{0:02d}{1}{2:02d}{1}{3}".format(
                    repaired_day,
                    separator,
                    repaired_month,
                    repaired_year,
                )
                if repaired_date != cleaned_date:
                    cleaned_date = repaired_date
                    warnings.append(
                        "Date field day/month was adjusted to a plausible OCR-corrected value "
                        "because the extracted numeric date was impossible."
                    )

            parsed_date = cls._parse_date_parts(cleaned_date)
            if parsed_date:
                day, separator, month, year_text = parsed_date
                if len(year_text) == 4:
                    current_year = date.today().year
                    extracted_year = int(year_text)
                    if extracted_year > current_year + 1:
                        plausible_candidate = cls._nearest_plausible_year(year_text, current_year)
                        if plausible_candidate is not None:
                            cleaned_date = "{0:02d}{1}{2:02d}{1}{3}".format(
                                day,
                                separator,
                                month,
                                plausible_candidate,
                            )
                            warnings.append(
                                "Date field year was adjusted to the nearest plausible value because OCR produced "
                                "a future year that differed by one digit."
                            )

        if candidate_date and candidate_score >= 90:
            cleaned_canonical = cls._canonical_date_value(cleaned_date)
            candidate_canonical = cls._canonical_date_value(candidate_date)
            if cleaned_canonical is None and candidate_canonical is not None:
                cleaned_date = candidate_date
                warnings.append(
                    "Date field was replaced with a stronger STR date candidate from a labeled header/date line."
                )

        if not warnings:
            return cleaned_date, None
        return cleaned_date, warnings[0]

    @classmethod
    def _clean_date_text(cls, text: str) -> str:
        normalized_text = re.sub(r"\s*([/-])\s*", r"\1", text.strip())

        textual_match = TEXTUAL_DATE_PATTERN.search(normalized_text)
        if textual_match:
            day_text, month_text, year_text = textual_match.groups()
            month_key = month_text[:3].lower()
            if month_key in MONTH_LOOKUP:
                return "{0:02d} {1} {2}".format(
                    int(day_text),
                    month_text[:3].upper(),
                    year_text,
                )

        parsed = cls._parse_date_parts(normalized_text)
        if not parsed:
            return " ".join(normalized_text.split())
        day, separator, month, year_text = parsed
        return "{0:02d}{1}{2:02d}{1}{3}".format(day, separator, month, year_text)

    @staticmethod
    def _parse_date_parts(value: str) -> Optional[Tuple[int, str, int, str]]:
        match = DATE_PATTERN.search(value.strip())
        if not match:
            return None
        day_text, separator, month_text, year_text = match.groups()
        return int(day_text), separator, int(month_text), year_text

    @classmethod
    def _best_date_candidate_from_str(cls, str_text: str) -> Tuple[Optional[str], int]:
        best_candidate: Optional[str] = None
        best_score = -1
        for index, line in enumerate(str_text.splitlines()):
            lowered = line.lower()
            cleaned_candidate = cls._clean_date_text(line)
            if cleaned_candidate == " ".join(line.split()):
                continue

            score = 0
            if "date" in lowered:
                score += 80
            if "time" in lowered:
                score += 20
            if index <= 12:
                score += 10

            if cls._canonical_date_value(cleaned_candidate) is not None:
                score += 10

            if score > best_score:
                best_candidate = cleaned_candidate
                best_score = score
        return best_candidate, best_score

    @classmethod
    def _canonical_date_value(cls, value: str) -> Optional[str]:
        textual_match = TEXTUAL_DATE_PATTERN.search(value.strip())
        if textual_match:
            day_text, month_text, year_text = textual_match.groups()
            month_key = month_text[:3].lower()
            month_number = MONTH_LOOKUP.get(month_key)
            if month_number is None:
                return None
            normalized_year = cls._normalize_year_text(year_text)
            return "{0:02d}-{1}-{2}".format(int(day_text), month_number, normalized_year)

        parsed = cls._parse_date_parts(value)
        if not parsed:
            return None
        day, _, month, year_text = parsed
        normalized_year = cls._normalize_year_text(year_text)
        return "{0:02d}-{1:02d}-{2}".format(day, month, normalized_year)

    @staticmethod
    def _normalize_year_text(year_text: str) -> str:
        if len(year_text) == 2:
            return "20{0}".format(year_text)
        return year_text

    @staticmethod
    def _repair_impossible_numeric_date(
        day: int,
        month: int,
        year_text: str,
    ) -> Optional[Tuple[int, int, str]]:
        repaired_day = day
        repaired_month = month
        repaired = False

        if day > 31:
            day_text = "{0:02d}".format(day)
            candidate_day = int("0{0}".format(day_text[1]))
            if 1 <= candidate_day <= 31:
                repaired_day = candidate_day
                repaired = True

        if month > 12:
            month_text = "{0:02d}".format(month)
            candidate_month = int("0{0}".format(month_text[1]))
            if 1 <= candidate_month <= 12:
                repaired_month = candidate_month
                repaired = True

        if not repaired:
            return None
        return repaired_day, repaired_month, year_text

    @staticmethod
    def _nearest_plausible_year(year_text: str, current_year: int) -> Optional[str]:
        if len(year_text) != 4 or not year_text.isdigit():
            return None

        lower_bound = max(2000, current_year - 20)
        upper_bound = current_year + 1
        candidates: List[str] = []
        for year_value in range(lower_bound, upper_bound + 1):
            candidate = str(year_value)
            distance = sum(left != right for left, right in zip(year_text, candidate))
            if distance == 1:
                candidates.append(candidate)

        if not candidates:
            return None
        return min(candidates, key=lambda candidate: abs(int(candidate) - int(year_text)))

    @classmethod
    def _maybe_refine_total_from_str(
        cls,
        str_text: str,
        extracted_total: str,
    ) -> Tuple[str, Optional[str]]:
        cleaned_total = cls._clean_total_text(extracted_total)
        best_candidate = None
        best_score = -1
        best_line_index = -1

        for index, line in enumerate(str_text.splitlines()):
            chosen_amount, score = cls._score_total_candidate_line(line)
            if chosen_amount is None:
                continue

            if score > best_score or (score == best_score and index > best_line_index):
                best_candidate = chosen_amount
                best_score = score
                best_line_index = index

        if best_candidate is None:
            return cleaned_total, None

        if best_candidate != cleaned_total:
            warning = (
                "Total field was replaced with a stronger STR amount candidate "
                "from a labeled total/payable line."
            )
            return best_candidate, warning
        return cleaned_total, None

    @classmethod
    def _clean_total_text(cls, text: str) -> str:
        match = re.search(r"(?i)(?:rm|myr|\$)?\s*(-?\d+[.,]\d{2})", text)
        if not match:
            return " ".join(text.split())
        amount = match.group(1).replace(",", ".")
        return amount

    @staticmethod
    def _extract_amounts_from_line(line: str) -> List[str]:
        raw_matches = re.findall(r"(?i)(?:rm|myr|\$)?\s*-?\d+[.,]\d{2}", line)
        cleaned: List[str] = []
        for match in raw_matches:
            amount_match = re.search(r"-?\d+[.,]\d{2}", match)
            if amount_match:
                cleaned.append(amount_match.group(0).replace(",", "."))
        return cleaned

    @staticmethod
    def _pick_payable_amount(amounts: List[str]) -> str:
        if len(amounts) == 1:
            return amounts[0]

        positives = [amount for amount in amounts if not amount.startswith("-")]
        negatives = [amount for amount in amounts if amount.startswith("-")]
        if negatives and positives:
            return positives[0]
        return positives[-1] if positives else amounts[-1]

    @classmethod
    def _score_total_candidate_line(cls, line: str) -> Tuple[Optional[str], int]:
        lowered = line.lower()
        normalized = lowered
        replacements = {
            "potal": "total",
            "tota1": "total",
            "toial": "total",
            "togal": "total",
            "amgunt": "amount",
            "ammunt": "amount",
            "amoumt": "amount",
            "amtpayable": "amount payable",
        }
        for source, target in replacements.items():
            normalized = normalized.replace(source, target)
        normalized = " ".join(normalized.split())

        if "subtotal" in normalized or "sub total" in normalized:
            return None, -1
        if "change" in normalized:
            return None, -1
        if "cash" in normalized and "amount due" not in normalized and "total" not in normalized:
            return None, -1
        if "gst summary" in normalized:
            return None, -1
        if ("total gst" in normalized or "gst total" in normalized or "total tax" in normalized) and "inclusive" not in normalized:
            return None, -1

        amounts = cls._extract_amounts_from_line(line)
        if not amounts:
            return None, -1

        chosen_amount: Optional[str] = None
        score = 0
        if "amount due" in normalized:
            chosen_amount = cls._pick_payable_amount(amounts)
            score = 120
        elif "total amount" in normalized or ("total" in normalized and "amount" in normalized):
            chosen_amount = cls._pick_total_amount(amounts, prefer_highest=("sales" in normalized or "rounding" in normalized))
            score = 115
        elif "amount payable" in normalized or "payable" in normalized:
            chosen_amount = cls._pick_payable_amount(amounts)
            score = 110
        elif "total inclusive" in normalized:
            chosen_amount = cls._pick_total_amount(amounts, prefer_highest=True)
            score = 105
        elif re.search(r"\btotal\b", normalized):
            chosen_amount = cls._pick_total_amount(amounts, prefer_highest=("sales" in normalized or "rounding" in normalized))
            score = 95
        elif "amount" in normalized and len(amounts) == 1:
            chosen_amount = amounts[-1]
            score = 70

        if chosen_amount is None:
            return None, -1

        if len(amounts) == 1:
            score += 8
        else:
            score -= 12
        if "tax" in normalized and "inclusive" not in normalized and "amount due" not in normalized:
            score -= 50
        if "gst" in normalized and "inclusive" not in normalized and "amount due" not in normalized:
            score -= 50
        return chosen_amount, score

    @staticmethod
    def _pick_total_amount(amounts: List[str], prefer_highest: bool = False) -> str:
        if len(amounts) == 1:
            return amounts[0]

        positives = [amount for amount in amounts if not amount.startswith("-")]
        if not positives:
            return amounts[-1]
        if prefer_highest or len(positives) > 1:
            return max(positives, key=lambda amount: float(amount))
        return positives[-1]


@lru_cache(maxsize=1)
def _get_default_extractor() -> ReceiptExtractor:
    return ReceiptExtractor(settings=get_settings())


def extract_from_str(str_text: str) -> ReceiptFields:
    return _get_default_extractor().extract_from_str(str_text)
