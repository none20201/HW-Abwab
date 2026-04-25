from __future__ import annotations

import time
from typing import Optional

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.extractor import ReceiptExtractor
from receipt_pipeline.schemas import ExtractionResponse


class ExtractionStage:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        extractor: Optional[ReceiptExtractor] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.extractor = extractor or ReceiptExtractor(settings=self.settings)

    @property
    def model_name(self) -> str:
        return self.extractor.model_name

    def extract(
        self,
        str_text: str,
        header_hint_text: Optional[str] = None,
    ) -> ExtractionResponse:
        started = time.perf_counter()
        fields, extraction_metadata = self.extractor.extract_with_metadata(str_text)
        warnings = list(extraction_metadata.get("warnings", []))

        if header_hint_text:
            fields, header_warnings = self.extractor.refine_fields_with_header_str(
                header_hint_text,
                fields,
            )
            warnings.extend(header_warnings)

        timings_ms = {
            "llm": round((time.perf_counter() - started) * 1000.0, 2),
        }
        return ExtractionResponse(
            **fields.model_dump(),
            llm_model=self.model_name,
            warnings=warnings,
            timings_ms=timings_ms,
        )

    def health(self) -> dict:
        return {"llm_model": self.model_name}
