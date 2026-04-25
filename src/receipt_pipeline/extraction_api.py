from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, HTTPException

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.extraction_stage import ExtractionStage
from receipt_pipeline.schemas import ExtractionRequest, ExtractionResponse, ServiceHealthResponse
from receipt_pipeline.utils import LLMExtractionError


def create_extraction_app(
    stage: Optional[ExtractionStage] = None,
    settings: Optional[Settings] = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app = FastAPI(
        title="Receipt Extraction Service",
        version="0.1.0",
        description="LLM extraction stage for receipt parsing.",
    )
    app.state.stage = stage or ExtractionStage(settings=app_settings)
    app.state.settings = app_settings

    @app.get("/health", response_model=ServiceHealthResponse)
    def health() -> ServiceHealthResponse:
        return ServiceHealthResponse(
            service="extraction",
            llm_model=app.state.stage.model_name,
        )

    @app.post("/v1/extract", response_model=ExtractionResponse)
    def extract_endpoint(request: ExtractionRequest) -> ExtractionResponse:
        try:
            return app.state.stage.extract(
                str_text=request.str_text,
                header_hint_text=request.header_hint_text,
            )
        except LLMExtractionError as exc:
            raise HTTPException(status_code=502, detail=str(exc)) from exc

    return app


app = create_extraction_app()
