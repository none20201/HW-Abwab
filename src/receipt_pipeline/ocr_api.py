from __future__ import annotations

from typing import Optional

from fastapi import FastAPI, File, HTTPException, UploadFile

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.ocr_stage import OCRSTRStage
from receipt_pipeline.schemas import OCRSTRResponse, ServiceHealthResponse
from receipt_pipeline.utils import InputValidationError, OCRExecutionError, OCREmptyError, STRRenderingError


def create_ocr_app(
    stage: Optional[OCRSTRStage] = None,
    settings: Optional[Settings] = None,
) -> FastAPI:
    app_settings = settings or get_settings()
    app = FastAPI(
        title="Receipt OCR/STR Service",
        version="0.1.0",
        description="OCR + spatial text rendering stage for receipt parsing.",
    )
    app.state.stage = stage or OCRSTRStage(settings=app_settings)
    app.state.settings = app_settings

    @app.get("/health", response_model=ServiceHealthResponse)
    def health() -> ServiceHealthResponse:
        return ServiceHealthResponse(
            service="ocr-str",
            ocr_engine=app.state.stage.ocr_engine.engine_name,
        )

    @app.post("/v1/ocr-str", response_model=OCRSTRResponse)
    async def ocr_str_endpoint(file: UploadFile = File(...)) -> OCRSTRResponse:
        contents = await file.read()
        try:
            return app.state.stage.process_image(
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

    return app


app = create_ocr_app()
