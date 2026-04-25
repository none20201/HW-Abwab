# Architecture

The implementation is intentionally small and explicit:

1. `ocr.py`
   Runs Tesseract with `image_to_data`, producing word-level tokens with bounding boxes and confidence.
2. `str_renderer.py`
   Groups tokens into lines using vertical overlap and center-distance heuristics, then renders them onto a character grid to preserve left/right spacing.
3. `extractor.py`
   Builds a JSON-only extraction prompt and validates the model response against a strict schema.
4. `ocr_stage.py`
   Wraps OCR + STR into a reusable stage that returns STR text, OCR confidence, timings, and optional Paddle-based header hints.
5. `extraction_stage.py`
   Wraps the LLM extractor into a reusable stage that returns validated fields, warnings, and timings.
6. `pipeline.py`
   Orchestrates OCR -> STR -> LLM in a single process, collects timings, and returns a stable response shape.
7. `microservice_pipeline.py`
   Orchestrates the same stages over HTTP by calling the OCR/STR and extraction services.
8. `api.py`, `ocr_api.py`, `extraction_api.py`
   Expose the gateway, OCR/STR stage, and extraction stage through small FastAPI surfaces.

Why this shape:

- STR is visible and testable as a first-class component.
- OCR and LLM are isolated behind narrow interfaces.
- The same stage code is reused in local mode and in microservice mode.
- The pipeline can be exercised from API, scripts, tests, and Docker Compose without branching business logic.
- Most failure modes map cleanly to a single stage.
