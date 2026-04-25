# Receipt Parsing Pipeline

Minimal, reviewable receipt parsing submission for the Abwab.ai homework. The pipeline follows:

`receipt image -> OCR -> Spatial Text Rendering (STR) -> local LLM extraction -> structured JSON -> FastAPI`

The goal is clarity and debuggability, not a flashy architecture. OCR output stays visible, STR is a real intermediate artifact, the extraction layer is isolated, and evaluation is scriptable on SROIE.

The repository now supports two runtime shapes:

- single-process mode for the simplest local run
- a lightweight microservice split with separate OCR/STR, extraction, and gateway APIs

Default OCR is `Tesseract`. The repository also supports:

- full `PaddleOCR` as an optional backend
- `PaddleOCR` header hints on top of `Tesseract` for better `company` / `address` recovery without changing `date` / `total`

## Project Structure

```text
.
├── Dockerfile
├── docker-compose.yml
├── README.md
├── docs/
├── scripts/
├── src/receipt_pipeline/
└── tests/
```

Key modules:

- `ocr.py`: OCR backends for `Tesseract`, full `PaddleOCR`, and backend selection
- `str_renderer.py`: line grouping and grid-based spatial text rendering
- `llm_client.py`: local `transformers` client for Qwen text models with optional `device_map` and quantization support
- `extractor.py`: JSON-only prompt, cleanup, schema validation, and header-based field refinement
- `ocr_stage.py`: OCR + STR stage reused by both local and microservice deployments
- `extraction_stage.py`: extraction stage reused by both local and microservice deployments
- `pipeline.py`: single-process orchestration plus optional `PaddleOCR` header hints
- `microservice_pipeline.py`: gateway orchestration over HTTP stage services
- `ocr_api.py`: OCR/STR FastAPI service
- `extraction_api.py`: extraction FastAPI service
- `api.py`: gateway FastAPI service with `/health` and `/v1/parse-receipt`

## Requirements

- Python `3.11+` is the main target for the submission Docker path
- Local code is kept compatible with Python `3.9+` where practical
- Tesseract must be installed locally for OCR if you are not using Docker
- First live LLM run downloads the selected Hugging Face model

## Local Setup

1. Create a virtual environment and install the project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
```

If you want the strongest verified local mode, install the optional OCR extras too:

```bash
python -m pip install paddlepaddle==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
python -m pip install -e '.[dev,ocr]'
```

2. Install Tesseract locally.

Ubuntu/Debian:

```bash
sudo apt-get update
sudo apt-get install -y tesseract-ocr
```

macOS:

```bash
brew install tesseract
```

3. Copy the environment template if needed:

```bash
cp .env.example .env
```

4. If your machine does not have system `tesseract`, you can prepare a user-local runtime:

```bash
./scripts/prepare_local_runtime.sh
```

This is the path I used successfully in the current environment.

The optional `PaddleOCR` install above follows the official CPU inference path.

## Environment Variables

Main knobs:

- `RECEIPT_OCR_ENGINE=tesseract`
- `RECEIPT_LLM_MODEL=Qwen/Qwen2.5-3B-Instruct`
- `RECEIPT_DEVICE=auto`
- `RECEIPT_LLM_DEVICE_MAP=auto`
- `RECEIPT_LLM_QUANTIZATION=4bit` or `8bit` (optional)
- `RECEIPT_MAX_NEW_TOKENS=256`
- `RECEIPT_STR_GRID_WIDTH=120`
- `RECEIPT_DATA_DIR=data/sroie`
- `RECEIPT_LOG_LEVEL=INFO`
- `RECEIPT_TESSERACT_CMD=/path/to/tesseract` (optional)
- `RECEIPT_ENABLE_PADDLE_HEADER_HINTS=true` (optional best-quality OCR mode)
- `RECEIPT_PADDLEOCR_DEVICE=cpu` (optional)
- `RECEIPT_PADDLEOCR_LANG=en` (optional)
- `RECEIPT_PADDLEOCR_BASE_DIR=/path/to/paddle/models` (optional)
- `RECEIPT_HF_TOKEN=...` (optional, only if your model access requires it)
- `RECEIPT_LLM_ATTN_IMPLEMENTATION=flash_attention_2` (optional, only if your environment supports it)
- `RECEIPT_USE_MICROSERVICES=true` (optional)
- `RECEIPT_OCR_SERVICE_URL=http://127.0.0.1:8001` (optional)
- `RECEIPT_EXTRACTION_SERVICE_URL=http://127.0.0.1:8002` (optional)
- `RECEIPT_SERVICE_TIMEOUT_SECONDS=120` (optional)

## Quality Modes

The repository now supports a few practical OCR/LLM combinations:

- Default submission mode:
  `Tesseract + Qwen/Qwen2.5-3B-Instruct`
- Best verified quality mode in this environment:
  `Tesseract + PaddleOCR header hints + Qwen/Qwen2.5-3B-Instruct`
- Experimental full alternate OCR:
  `PaddleOCR + Qwen/Qwen2.5-3B-Instruct`
- Larger text-only models are still supported:
  `Qwen/Qwen2.5-7B-Instruct` and `Qwen/Qwen2.5-14B-Instruct` with `4bit`

Examples:

Fast default:

```bash
RECEIPT_OCR_ENGINE=tesseract \
RECEIPT_LLM_MODEL=Qwen/Qwen2.5-3B-Instruct \
RECEIPT_LLM_DEVICE_MAP=auto \
./scripts/run_live_local.sh eval --split test --limit 20
```

Best verified quality mode:

```bash
python -m pip install paddlepaddle==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
python -m pip install -e '.[ocr]'
RECEIPT_OCR_ENGINE=tesseract \
RECEIPT_ENABLE_PADDLE_HEADER_HINTS=true \
RECEIPT_PADDLEOCR_DEVICE=cpu \
RECEIPT_LLM_MODEL=Qwen/Qwen2.5-3B-Instruct \
RECEIPT_LLM_DEVICE_MAP=auto \
./scripts/run_live_local.sh eval --split test --limit 20
```

Full PaddleOCR backend:

```bash
python -m pip install paddlepaddle==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/
python -m pip install -e '.[ocr]'
RECEIPT_OCR_ENGINE=paddleocr \
RECEIPT_PADDLEOCR_DEVICE=cpu \
RECEIPT_LLM_MODEL=Qwen/Qwen2.5-3B-Instruct \
RECEIPT_LLM_DEVICE_MAP=auto \
./scripts/run_live_local.sh eval --split test --limit 20
```

Large-model workaround for a memory-constrained GPU:

```bash
python -m pip install -e '.[gpu]'
RECEIPT_LLM_MODEL=Qwen/Qwen2.5-14B-Instruct \
RECEIPT_LLM_DEVICE_MAP=auto \
RECEIPT_LLM_QUANTIZATION=4bit \
./scripts/run_live_local.sh sample data/sroie/test/images/X00016469670.jpg
```

Notes:

- `Tesseract + PaddleOCR header hints` gave the best verified balance in this repo: it preserved `date` / `total` from the Tesseract path and improved `normalized company` matching on the 20-sample evaluation.
- Full `PaddleOCR` improved some header/address cases but hurt `total` exact match on the same 20-sample evaluation, so I do not recommend it as the default.
- `device_map=auto` is the key workaround that avoids trying to place the full model on `cuda:0`.
- `4bit` quantization is the key workaround when the environment exposes only a single small MIG slice.
- Bigger models are not automatically better for this pipeline because OCR and header noise are still the main bottlenecks.

## Run The API

Single-process local API:

```bash
uvicorn receipt_pipeline.api:app --host 0.0.0.0 --port 8000
```

Microservice local API:

Terminal 1:

```bash
./scripts/run_live_local.sh ocr-service
```

Terminal 2:

```bash
./scripts/run_live_local.sh extraction-service
```

Terminal 3:

```bash
./scripts/run_live_local.sh gateway-api
```

Health check:

```bash
curl http://127.0.0.1:8000/health
```

Parse a receipt:

```bash
curl -X POST http://127.0.0.1:8000/v1/parse-receipt \
  -F "file=@/absolute/path/to/receipt.jpg"
```

## One-Command Live Local Runs

If you want the live local path without manually exporting OCR/runtime variables, use:

```bash
./scripts/run_live_local.sh health
./scripts/run_live_local.sh download --split test --limit 3
./scripts/run_live_local.sh sample data/sroie/test/images/X00016469670.jpg
./scripts/run_live_local.sh eval --split test --limit 3
./scripts/run_live_local.sh api
./scripts/run_live_local.sh ocr-service
./scripts/run_live_local.sh extraction-service
./scripts/run_live_local.sh gateway-api
```

The wrapper:

- ensures `.venv` exists
- prepares a local Tesseract runtime under `.runtime/` when needed
- exports `RECEIPT_TESSERACT_CMD`, `LD_LIBRARY_PATH`, `TESSDATA_PREFIX`, and `HF_HOME`
- runs the project with the same live configuration used for my verification

## Docker

Build:

```bash
docker build -t receipt-pipeline .
```

Run:

```bash
docker run --rm -p 8000:8000 receipt-pipeline
```

The image installs both `Tesseract` and the optional `PaddleOCR` dependencies.
It defaults to the best verified review mode in this repo:

- `RECEIPT_OCR_ENGINE=tesseract`
- `RECEIPT_ENABLE_PADDLE_HEADER_HINTS=true`
- `RECEIPT_PADDLEOCR_DEVICE=cpu`

To run the microservice topology with standard Docker Compose:

```bash
docker compose up --build
```

That starts:

- `ocr-service` on the internal network
- `extraction-service` on the internal network
- `api` on `localhost:8000`

The gateway container is configured with:

- `RECEIPT_USE_MICROSERVICES=true`
- `RECEIPT_OCR_SERVICE_URL=http://ocr-service:8001`
- `RECEIPT_EXTRACTION_SERVICE_URL=http://extraction-service:8002`

If you are using `podman`, the same commands work with `podman build` / `podman run`.

### Rootless Podman / HPC Workaround

On clusters where rootless `podman build` has only a single UID/GID mapping, the standard Dockerfile build can fail during image unpack or `RUN` steps.

For that environment, use the verified workaround script:

```bash
./scripts/build_container_workaround.sh receipt-pipeline:manual
podman run --rm -p 8000:8000 receipt-pipeline:manual
```

In the current environment, I also verified a real API request through this workaround path:

```bash
podman run --rm -p 8000:8000 \
  -e RECEIPT_DEVICE=cpu \
  -e RECEIPT_MAX_NEW_TOKENS=128 \
  -v "$PWD/.runtime/hf-cache:/app/.hf_cache" \
  receipt-pipeline:manual
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/v1/parse-receipt \
  -F "file=@data/sroie/test/images/X00016469670.jpg;type=image/jpeg"
```

What the workaround does:

- starts from `python:3.11-slim` with `overlay.ignore_chown_errors=true`
- uses `apt-get -o APT::Sandbox::User=root ...` so Debian package operations do not try to switch to `_apt`
- installs Python deps with the CPU-only PyTorch wheel index to avoid pulling large CUDA runtimes into the image
- assembles the final image via `podman run` + `podman exec` + `podman commit`

This is not meant to replace a normal Docker build on a standard workstation. It exists specifically for constrained rootless environments like the one used for this submission.

## Sample Run

Generate STR and JSON artifacts for one image:

```bash
python scripts/run_sample.py /absolute/path/to/receipt.jpg
```

or

```bash
./scripts/run_live_local.sh sample /absolute/path/to/receipt.jpg
```

This writes:

- `examples/str_outputs/<image_stem>.txt`
- `examples/json_outputs/<image_stem>.json`

## SROIE Download And Evaluation

Download a subset:

```bash
python scripts/download_or_prepare_data.py --split test --limit 5
```

Run evaluation on that subset:

```bash
python scripts/evaluate_sroie.py --split test --limit 5
```

or with the live-local wrapper:

```bash
./scripts/run_live_local.sh download --split test --limit 5
./scripts/run_live_local.sh eval --split test --limit 5
```

Evaluation outputs are written under `reports/`.

## Verified Snapshot

The current repository was verified with a live local run path using:

- `Qwen/Qwen2.5-3B-Instruct` on GPU
- a user-local unpacked Tesseract runtime under `.runtime/`
- real SROIE `test` receipts

Committed verification artifacts:

- sample STR/JSON:
  - [examples/str_outputs/X00016469670.txt](examples/str_outputs/X00016469670.txt)
  - [examples/json_outputs/X00016469670.json](examples/json_outputs/X00016469670.json)

Latest verified metrics on a 20-sample SROIE subset:

- Tesseract baseline:
  - exact: `company=0.5`, `address=0.2`, `date=0.8`, `total=0.9`
  - normalized: `company=0.6`, `address=0.5`, `date=0.8`, `total=0.9`
- Full PaddleOCR backend:
  - exact: `company=0.45`, `address=0.05`, `date=0.8`, `total=0.7`
  - normalized: `company=0.7`, `address=0.55`, `date=0.8`, `total=0.7`
- Best verified quality mode, `Tesseract + PaddleOCR header hints`:
  - exact: `company=0.5`, `address=0.2`, `date=0.8`, `total=0.9`
  - normalized: `company=0.75`, `address=0.5`, `date=0.8`, `total=0.9`

This is intentionally presented as a small, honest subset result rather than a benchmark claim.

Model/OCR comparison takeaway from the same setup:

- `3B` remained the best overall default for this repo's current OCR + STR pipeline
- `7B` was supported and ran successfully, but its 20-sample report was worse overall than `3B`
- `14B + 4bit` ran successfully after the quantization workaround and improved some semantic cases, but with a much slower cold start and without a clear enough win to replace the default
- Full `PaddleOCR` improved some header normalization cases but hurt `total`
- `Tesseract + PaddleOCR header hints` gave the strongest overall reviewer-facing balance in this repo

Containerized verification in this environment used the rootless workaround path above rather than plain `podman build`.

Latest verified container parse on `X00016469670.jpg` returned:

- `company=OJE GROUP SDN BHD`
- `address=NO 2 & 4, JALAN BAYU 4, BANDAR SERI ALAM, 81750 MASAI, JOHOR`
- `date=15/01/2019`
- `total=193.00`

## Testing

Run the deterministic test suite:

```bash
pytest
```

The tests avoid live OCR binaries and live LLM downloads by using synthetic OCR tokens and fake LLM clients.

## API Output Shape

```json
{
  "company": "...",
  "address": "...",
  "date": "...",
  "total": "...",
  "metadata": {
    "ocr_engine": "tesseract",
    "llm_model": "Qwen/Qwen2.5-3B-Instruct",
    "warnings": [],
    "raw_str": "...",
    "ocr_confidence": 88.3,
    "timings_ms": {
      "ocr": 10.4,
      "str": 0.6,
      "llm": 850.9,
      "total": 862.3
    }
  }
}
```

## Limitations

- OCR quality is the main bottleneck on blurry, skewed, or low-contrast receipts.
- STR uses practical heuristics, not a full layout model, so dense multi-column structures can still collapse.
- The local LLM improves structure extraction but can still pick the wrong amount or date if OCR is noisy.
- Docker is the reproducible path; local execution depends on system Tesseract and local model/runtime availability.

Supporting notes live in:

- [docs/architecture.md](docs/architecture.md)
- [docs/limitations.md](docs/limitations.md)
- [docs/evaluation.md](docs/evaluation.md)
- [docs/discussion_points.md](docs/discussion_points.md)
- [docs/submission_checklist.md](docs/submission_checklist.md)
