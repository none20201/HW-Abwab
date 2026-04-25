from typing import Optional

from receipt_pipeline.microservice_pipeline import MicroserviceReceiptParsingPipeline
from receipt_pipeline.schemas import (
    ExtractionResponse,
    OCRSTRResponse,
    ServiceHealthResponse,
)


class FakeOCRClient:
    def health(self) -> ServiceHealthResponse:
        return ServiceHealthResponse(service="ocr-str", ocr_engine="fake-ocr")

    def process_image(self, image_bytes: bytes, filename: str, content_type: str) -> OCRSTRResponse:
        return OCRSTRResponse(
            str_text="ACME   TOTAL 12.50",
            ocr_engine="fake-ocr",
            ocr_confidence=91.0,
            warnings=["ocr-warning"],
            timings_ms={"ocr": 12.0, "str": 3.0},
            header_hint_text="ACME SDN BHD",
        )


class FakeExtractionClient:
    def health(self) -> ServiceHealthResponse:
        return ServiceHealthResponse(service="extraction", llm_model="fake-model")

    def extract(self, str_text: str, header_hint_text: Optional[str] = None) -> ExtractionResponse:
        assert "TOTAL" in str_text
        assert header_hint_text == "ACME SDN BHD"
        return ExtractionResponse(
            company="ACME",
            address="Main Street",
            date="2024-01-01",
            total="12.50",
            llm_model="fake-model",
            warnings=["llm-warning"],
            timings_ms={"llm": 44.0},
        )


def test_microservice_pipeline_aggregates_stage_outputs() -> None:
    pipeline = MicroserviceReceiptParsingPipeline(
        ocr_client=FakeOCRClient(),
        extraction_client=FakeExtractionClient(),
    )

    response = pipeline.parse_receipt(
        image_bytes=b"fake-image",
        filename="receipt.jpg",
        content_type="image/jpeg",
    )

    assert response.company == "ACME"
    assert response.metadata.ocr_engine == "fake-ocr"
    assert response.metadata.llm_model == "fake-model"
    assert response.metadata.warnings == ["ocr-warning", "llm-warning"]
    assert response.metadata.timings_ms["ocr"] == 12.0
    assert response.metadata.timings_ms["llm"] == 44.0
    assert "total" in response.metadata.timings_ms


def test_microservice_pipeline_health_uses_remote_services() -> None:
    pipeline = MicroserviceReceiptParsingPipeline(
        ocr_client=FakeOCRClient(),
        extraction_client=FakeExtractionClient(),
    )

    health = pipeline.health()

    assert health.status == "ok"
    assert health.ocr_engine == "fake-ocr"
    assert health.llm_model == "fake-model"
