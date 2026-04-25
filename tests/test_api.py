from fastapi.testclient import TestClient

from receipt_pipeline.api import create_app
from receipt_pipeline.schemas import ParseMetadata, ParseReceiptResponse
from receipt_pipeline.utils import InputValidationError, LLMExtractionError


class DummyExtractor:
    model_name = "fake-model"


class DummyOCR:
    engine_name = "fake-ocr"


class FakePipeline:
    extractor = DummyExtractor()
    ocr_engine = DummyOCR()

    def parse_receipt(self, image_bytes: bytes, filename: str, content_type: str) -> ParseReceiptResponse:
        if content_type == "text/plain":
            raise InputValidationError("Unsupported content type.")
        return ParseReceiptResponse(
            company="ACME",
            address="Main St",
            date="2024-01-01",
            total="12.50",
            metadata=ParseMetadata(
                llm_model="fake-model",
                raw_str="ACME      12.50",
                ocr_confidence=95.0,
            ),
        )


class ErrorPipeline:
    extractor = DummyExtractor()
    ocr_engine = DummyOCR()

    def parse_receipt(self, image_bytes: bytes, filename: str, content_type: str) -> ParseReceiptResponse:
        raise LLMExtractionError("LLM output did not contain a valid JSON object.")


def test_health_endpoint() -> None:
    client = TestClient(create_app(pipeline=FakePipeline()))

    response = client.get("/health")

    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert response.json()["llm_model"] == "fake-model"
    assert response.json()["ocr_engine"] == "fake-ocr"


def test_parse_endpoint_success() -> None:
    client = TestClient(create_app(pipeline=FakePipeline()))

    response = client.post(
        "/v1/parse-receipt",
        files={"file": ("receipt.jpg", b"fake-image", "image/jpeg")},
    )

    assert response.status_code == 200
    assert response.json()["company"] == "ACME"
    assert response.json()["metadata"]["ocr_engine"] == "tesseract"


def test_parse_endpoint_maps_errors() -> None:
    validation_client = TestClient(create_app(pipeline=FakePipeline()))
    llm_client = TestClient(create_app(pipeline=ErrorPipeline()))

    validation_response = validation_client.post(
        "/v1/parse-receipt",
        files={"file": ("receipt.txt", b"not-an-image", "text/plain")},
    )
    llm_response = llm_client.post(
        "/v1/parse-receipt",
        files={"file": ("receipt.jpg", b"fake-image", "image/jpeg")},
    )

    assert validation_response.status_code == 400
    assert llm_response.status_code == 502
