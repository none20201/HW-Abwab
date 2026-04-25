from __future__ import annotations

import logging
import time
from typing import Optional

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.ocr import OCRBackend, PaddleOCREngine, build_ocr_engine
from receipt_pipeline.schemas import OCRSTRResponse
from receipt_pipeline.str_renderer import SpatialTextRenderer
from receipt_pipeline.utils import validate_image_upload

LOGGER = logging.getLogger(__name__)


class OCRSTRStage:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        ocr_engine: Optional[OCRBackend] = None,
        renderer: Optional[SpatialTextRenderer] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.ocr_engine = ocr_engine or build_ocr_engine(self.settings)
        self.renderer = renderer or SpatialTextRenderer(self.settings)
        self._paddle_header_engine: Optional[PaddleOCREngine] = None

    def process_image(
        self,
        image_bytes: bytes,
        filename: Optional[str] = None,
        content_type: Optional[str] = None,
    ) -> OCRSTRResponse:
        validate_image_upload(
            image_bytes=image_bytes,
            filename=filename,
            content_type=content_type,
            max_image_bytes=self.settings.max_image_bytes,
        )

        timings_ms = {}
        warnings = []

        ocr_started = time.perf_counter()
        ocr_result = self.ocr_engine.extract(image_bytes)
        timings_ms["ocr"] = round((time.perf_counter() - ocr_started) * 1000.0, 2)

        if ocr_result.average_confidence is not None and ocr_result.average_confidence < 55.0:
            warnings.append("Low average OCR confidence detected; extracted fields may be unreliable.")

        str_started = time.perf_counter()
        str_result = self.renderer.render(ocr_result)
        timings_ms["str"] = round((time.perf_counter() - str_started) * 1000.0, 2)

        header_hint_text = None
        if self.settings.enable_paddle_header_hints and self.ocr_engine.engine_name != "paddleocr":
            hint_started = time.perf_counter()
            try:
                # Keep Tesseract on the full page and use Paddle only as a cleaner header probe.
                hint_result = self._get_paddle_header_engine().extract(image_bytes)
                header_hint_text = self.renderer.render(hint_result).text
                timings_ms["paddle_header_hints"] = round(
                    (time.perf_counter() - hint_started) * 1000.0,
                    2,
                )
            except Exception as exc:  # pragma: no cover - optional enhancement path
                warnings.append(
                    "Paddle header hints were skipped because the auxiliary OCR path failed: {0}".format(
                        exc
                    )
                )

        return OCRSTRResponse(
            str_text=str_result.text,
            ocr_engine=self.ocr_engine.engine_name,
            ocr_confidence=ocr_result.average_confidence,
            warnings=warnings,
            timings_ms=timings_ms,
            header_hint_text=header_hint_text,
        )

    def health(self) -> dict:
        return {"ocr_engine": self.ocr_engine.engine_name}

    def _get_paddle_header_engine(self) -> PaddleOCREngine:
        if self._paddle_header_engine is None:
            self._paddle_header_engine = PaddleOCREngine(self.settings)
        return self._paddle_header_engine
