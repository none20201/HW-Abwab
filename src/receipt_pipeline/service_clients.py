from __future__ import annotations

from typing import Optional

import requests

from receipt_pipeline.schemas import (
    ExtractionRequest,
    ExtractionResponse,
    OCRSTRResponse,
    ServiceHealthResponse,
)
from receipt_pipeline.utils import LLMExtractionError, OCRExecutionError


class OCRSTRServiceClient:
    def __init__(self, base_url: str, timeout_seconds: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def health(self) -> ServiceHealthResponse:
        return self._get_json("/health")

    def process_image(
        self,
        image_bytes: bytes,
        filename: Optional[str],
        content_type: Optional[str],
    ) -> OCRSTRResponse:
        try:
            response = requests.post(
                self.base_url + "/v1/ocr-str",
                files={"file": (filename or "receipt.jpg", image_bytes, content_type or "image/jpeg")},
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise OCRExecutionError(
                "OCR/STR service request failed: {0}".format(exc)
            ) from exc
        return OCRSTRResponse.model_validate(response.json())

    def _get_json(self, path: str) -> ServiceHealthResponse:
        try:
            response = requests.get(self.base_url + path, timeout=self.timeout_seconds)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise OCRExecutionError(
                "OCR/STR service health check failed: {0}".format(exc)
            ) from exc
        return ServiceHealthResponse.model_validate(response.json())


class ExtractionServiceClient:
    def __init__(self, base_url: str, timeout_seconds: float = 120.0) -> None:
        self.base_url = base_url.rstrip("/")
        self.timeout_seconds = timeout_seconds

    def health(self) -> ServiceHealthResponse:
        return self._get_json("/health")

    def extract(
        self,
        str_text: str,
        header_hint_text: Optional[str] = None,
    ) -> ExtractionResponse:
        payload = ExtractionRequest(str_text=str_text, header_hint_text=header_hint_text)
        try:
            response = requests.post(
                self.base_url + "/v1/extract",
                json=payload.model_dump(),
                timeout=self.timeout_seconds,
            )
            response.raise_for_status()
        except requests.RequestException as exc:
            raise LLMExtractionError(
                "Extraction service request failed: {0}".format(exc)
            ) from exc
        return ExtractionResponse.model_validate(response.json())

    def _get_json(self, path: str) -> ServiceHealthResponse:
        try:
            response = requests.get(self.base_url + path, timeout=self.timeout_seconds)
            response.raise_for_status()
        except requests.RequestException as exc:
            raise LLMExtractionError(
                "Extraction service health check failed: {0}".format(exc)
            ) from exc
        return ServiceHealthResponse.model_validate(response.json())
