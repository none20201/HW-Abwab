from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.microservice_pipeline import MicroserviceReceiptParsingPipeline
from receipt_pipeline.pipeline import ReceiptParsingPipeline
from receipt_pipeline.schemas import HealthResponse, ParseReceiptResponse
from receipt_pipeline.utils import (
    InputValidationError,
    LLMExtractionError,
    OCRExecutionError,
    OCREmptyError,
    STRRenderingError,
)


def build_parsing_backend(settings: Settings):
    if settings.use_microservices:
        return MicroserviceReceiptParsingPipeline(settings=settings)
    return ReceiptParsingPipeline(settings=settings)


def resolve_health(pipeline) -> HealthResponse:
    if hasattr(pipeline, "health"):
        return pipeline.health()
    llm_model = getattr(getattr(pipeline, "extractor", None), "model_name", "unknown")
    ocr_engine = getattr(getattr(pipeline, "ocr_engine", None), "engine_name", "unknown")
    return HealthResponse(llm_model=llm_model, ocr_engine=ocr_engine)


def create_app(
    pipeline: Optional[ReceiptParsingPipeline] = None,
    settings: Optional[Settings] = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app = FastAPI(
        title="Receipt Parsing API",
        version="0.1.0",
        description="OCR -> STR -> LLM receipt parsing pipeline.",
    )
    app.state.pipeline = pipeline or build_parsing_backend(app_settings)
    app.state.settings = app_settings

    @app.get("/health", response_model=HealthResponse)
    def health() -> HealthResponse:
        return resolve_health(app.state.pipeline)

    @app.post("/v1/parse-receipt", response_model=ParseReceiptResponse)
    async def parse_receipt_endpoint(file: UploadFile = File(...)) -> ParseReceiptResponse:
        contents = await file.read()
        try:
            return app.state.pipeline.parse_receipt(
                image_bytes=contents,
                filename=file.filename,
                content_type=file.content_type,
            )
        except InputValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except OCREmptyError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except STRRenderingError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        except OCRExecutionError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        except LLMExtractionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_app()
