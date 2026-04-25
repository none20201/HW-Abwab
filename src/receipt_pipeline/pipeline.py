from __future__ import annotations

import logging
import time
from functools import lru_cache
from typing import Optional

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.extraction_stage import ExtractionStage
from receipt_pipeline.logging_utils import configure_logging
from receipt_pipeline.ocr import OCRBackend
from receipt_pipeline.ocr_stage import OCRSTRStage
from receipt_pipeline.schemas import HealthResponse, ParseMetadata, ParseReceiptResponse
from receipt_pipeline.str_renderer import SpatialTextRenderer

LOGGER = logging.getLogger(__name__)


class ReceiptParsingPipeline:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        ocr_engine: Optional[OCRBackend] = None,
        renderer: Optional[SpatialTextRenderer] = None,
        extractor_stage: Optional[ExtractionStage] = None,
    ) -> None:
        self.settings = settings or get_settings()
        configure_logging(self.settings.log_level)
        self.ocr_stage = OCRSTRStage(
            settings=self.settings,
            ocr_engine=ocr_engine,
            renderer=renderer or SpatialTextRenderer(self.settings),
        )
        self.extraction_stage = extractor_stage or ExtractionStage(settings=self.settings)
        self.ocr_engine = self.ocr_stage.ocr_engine
        self.extractor = self.extraction_stage.extractor

    def parse_receipt(
        self,
        image_bytes: bytes,
        filename: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> ParseReceiptResponse:
        LOGGER.info("Received file for parsing: filename=%s content_type=%s", filename, content_type)
        total_started = time.perf_counter()
        ocr_payload = self.ocr_stage.process_image(
            image_bytes=image_bytes,
            filename=filename,
            content_type=content_type,
        )
        extraction_payload = self.extraction_stage.extract(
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
        LOGGER.info("Pipeline finished successfully")
        return ParseReceiptResponse(
            **extraction_payload.model_dump(exclude={"llm_model", "warnings", "timings_ms"}),
            metadata=metadata,
        )

    def health(self) -> HealthResponse:
        return HealthResponse(
            status="ok",
            ocr_engine=self.ocr_engine.engine_name,
            llm_model=self.extractor.model_name,
        )


@lru_cache(maxsize=1)
def get_default_pipeline() -> ReceiptParsingPipeline:
    return ReceiptParsingPipeline(settings=get_settings())


def parse_receipt(
    image_bytes: bytes,
    filename: Optional[str] = None,
    content_type: Optional[str] = None,
) -> ParseReceiptResponse:
    return get_default_pipeline().parse_receipt(
        image_bytes=image_bytes,
        filename=filename,
        content_type=content_type,
    )
