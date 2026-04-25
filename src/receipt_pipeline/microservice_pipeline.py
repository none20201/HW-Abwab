from __future__ import annotations

import logging
import time
from typing import Optional

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.logging_utils import configure_logging
from receipt_pipeline.schemas import HealthResponse, ParseMetadata, ParseReceiptResponse
from receipt_pipeline.service_clients import ExtractionServiceClient, OCRSTRServiceClient
from receipt_pipeline.utils import validate_image_upload

LOGGER = logging.getLogger(__name__)


class MicroserviceReceiptParsingPipeline:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        ocr_client: Optional[OCRSTRServiceClient] = None,
        extraction_client: Optional[ExtractionServiceClient] = None,
    ) -> None:
        self.settings = settings or get_settings()
        configure_logging(self.settings.log_level)
        self.ocr_client = ocr_client or OCRSTRServiceClient(
            base_url=self.settings.ocr_service_url,
            timeout_seconds=self.settings.service_timeout_seconds,
        )
        self.extraction_client = extraction_client or ExtractionServiceClient(
            base_url=self.settings.extraction_service_url,
            timeout_seconds=self.settings.service_timeout_seconds,
        )

    def parse_receipt(
        self,
        image_bytes: bytes,
        filename: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> ParseReceiptResponse:
        LOGGER.info("Received file for remote parsing: filename=%s content_type=%s", filename, content_type)
        validate_image_upload(
            image_bytes=image_bytes,
            filename=filename,
            content_type=content_type,
            max_image_bytes=self.settings.max_image_bytes,
        )

        total_started = time.perf_counter()
        ocr_payload = self.ocr_client.process_image(
            image_bytes=image_bytes,
            filename=filename,
            content_type=content_type,
        )
        extraction_payload = self.extraction_client.extract(
            str_text=ocr_payload.str_text,
            header_hint_text=ocr_payload.header_hint_text,
        )

        timings_ms = dict(ocr_payload.timings_ms)
        timings_ms.update(extraction_payload.timings_ms)
        timings_ms["total"] = round((time.perf_counter() - total_started) * 1000.0, 2)

        metadata = ParseMetadata(
            ocr_engine=ocr_payload.ocr_engine,
            llm_model=extraction_payload.llm_model,
            warnings=list(ocr_payload.warnings) + list(extraction_payload.warnings),
            raw_str=ocr_payload.str_text,
            ocr_confidence=ocr_payload.ocr_confidence,
            timings_ms=timings_ms,
        )
        return ParseReceiptResponse(**extraction_payload.model_dump(exclude={"llm_model", "warnings", "timings_ms"}), metadata=metadata)

    def health(self) -> HealthResponse:
        ocr_health = self.ocr_client.health()
        extraction_health = self.extraction_client.health()
        return HealthResponse(
            status="ok",
            ocr_engine=ocr_health.ocr_engine or "unknown",
            llm_model=extraction_health.llm_model or "unknown",
        )
