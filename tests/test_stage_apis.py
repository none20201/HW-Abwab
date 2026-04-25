from typing import Optional

from fastapi.testclient import TestClient

from receipt_pipeline.extraction_api import create_extraction_app
from receipt_pipeline.ocr_api import create_ocr_app
from receipt_pipeline.schemas import ExtractionResponse, OCRSTRResponse
from receipt_pipeline.utils import InputValidationError


class FakeOCRStage:
    class Engine:
        engine_name = "fake-ocr"

    ocr_engine = Engine()

    def process_image(self, image_bytes: bytes, filename: str, content_type: str) -> OCRSTRResponse:
        if content_type == "text/plain":
            raise InputValidationError("Unsupported content type.")
        return OCRSTRResponse(
            str_text="ACME   12.50",
            ocr_engine="fake-ocr",
            ocr_confidence=88.0,
        )


class FakeExtractionStage:
    model_name = "fake-model"

    def extract(self, str_text: str, header_hint_text: Optional[str] = None) -> ExtractionResponse:
        assert header_hint_text in {None, "ACME SDN BHD"}
        return ExtractionResponse(
            company="ACME",
            address="Main Street",
            date="2024-01-01",
            total="12.50",
            llm_model="fake-model",
        )


def test_ocr_stage_api_smoke() -> None:
    client = TestClient(create_ocr_app(stage=FakeOCRStage()))

    health_response = client.get("/health")
    parse_response = client.post(
        "/v1/ocr-str",
        files={"file": ("receipt.jpg", b"fake-image", "image/jpeg")},
    )

    assert health_response.status_code == 200
    assert health_response.json()["service"] == "ocr-str"
    assert parse_response.status_code == 200
    assert parse_response.json()["ocr_engine"] == "fake-ocr"


def test_extraction_stage_api_smoke() -> None:
    client = TestClient(create_extraction_app(stage=FakeExtractionStage()))

    health_response = client.get("/health")
    parse_response = client.post(
        "/v1/extract",
        json={"str_text": "ACME   TOTAL 12.50", "header_hint_text": "ACME SDN BHD"},
    )

    assert health_response.status_code == 200
    assert health_response.json()["service"] == "extraction"
    assert parse_response.status_code == 200
    assert parse_response.json()["llm_model"] == "fake-model"
