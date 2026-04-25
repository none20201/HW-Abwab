#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VENV_PYTHON="$ROOT_DIR/.venv/bin/python"
TESS_ROOT="$ROOT_DIR/.runtime/tesseract-root"

if [[ ! -x "$VENV_PYTHON" ]]; then
  echo "Expected virtual environment at $ROOT_DIR/.venv. Create it and install the project first." >&2
  exit 1
fi

"$ROOT_DIR/scripts/prepare_local_runtime.sh" >/dev/null

export HF_HOME="$ROOT_DIR/.runtime/hf-cache"
export RECEIPT_DEVICE="${RECEIPT_DEVICE:-cuda}"
export RECEIPT_TESSERACT_CMD="$TESS_ROOT/usr/bin/tesseract"
export LD_LIBRARY_PATH="$TESS_ROOT/usr/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export TESSDATA_PREFIX="$TESS_ROOT/usr/share/tesseract/tessdata"

usage() {
  cat <<'EOF'
Usage:
  scripts/run_live_local.sh download [args...]
  scripts/run_live_local.sh sample <image_path> [args...]
  scripts/run_live_local.sh eval [args...]
  scripts/run_live_local.sh api
  scripts/run_live_local.sh gateway-api
  scripts/run_live_local.sh ocr-service
  scripts/run_live_local.sh extraction-service
  scripts/run_live_local.sh health
  scripts/run_live_local.sh parse <image_path>
EOF
}

command_name="${1:-}"
if [[ -z "$command_name" ]]; then
  usage
  exit 1
fi
shift || true

cd "$ROOT_DIR"

case "$command_name" in
  download)
    exec "$VENV_PYTHON" scripts/download_or_prepare_data.py "$@"
    ;;
  sample)
    exec "$VENV_PYTHON" scripts/run_sample.py "$@"
    ;;
  eval)
    exec "$VENV_PYTHON" scripts/evaluate_sroie.py "$@"
    ;;
  api)
    exec "$ROOT_DIR/.venv/bin/uvicorn" receipt_pipeline.api:app --host 0.0.0.0 --port 8000
    ;;
  gateway-api)
    export RECEIPT_USE_MICROSERVICES=true
    exec "$ROOT_DIR/.venv/bin/uvicorn" receipt_pipeline.api:app --host 0.0.0.0 --port 8000
    ;;
  ocr-service)
    exec "$ROOT_DIR/.venv/bin/uvicorn" receipt_pipeline.ocr_api:app --host 0.0.0.0 --port 8001
    ;;
  extraction-service)
    exec "$ROOT_DIR/.venv/bin/uvicorn" receipt_pipeline.extraction_api:app --host 0.0.0.0 --port 8002
    ;;
  health)
    exec "$VENV_PYTHON" - <<'PY'
from fastapi.testclient import TestClient
from receipt_pipeline.api import create_app
from receipt_pipeline.pipeline import ReceiptParsingPipeline
client = TestClient(create_app(pipeline=ReceiptParsingPipeline()))
response = client.get("/health")
print(response.status_code)
print(response.json())
PY
    ;;
  parse)
    image_path="${1:-}"
    if [[ -z "$image_path" ]]; then
      echo "parse requires an image path." >&2
      exit 1
    fi
    exec "$VENV_PYTHON" scripts/run_sample.py "$image_path"
    ;;
  *)
    usage
    exit 1
    ;;
esac
