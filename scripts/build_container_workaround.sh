#!/usr/bin/env bash

set -euo pipefail

ROOT_DIR=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
RUNTIME="${CONTAINER_RUNTIME:-podman}"
IMAGE_TAG="${1:-receipt-pipeline:manual}"
BASE_IMAGE="${BASE_IMAGE:-python:3.11-slim}"
PYTORCH_CPU_INDEX="${PYTORCH_CPU_INDEX:-https://download.pytorch.org/whl/cpu}"
PYPI_EXTRA_INDEX="${PYPI_EXTRA_INDEX:-https://pypi.org/simple}"
PADDLE_CPU_INDEX="${PADDLE_CPU_INDEX:-https://www.paddlepaddle.org.cn/packages/stable/cpu/}"

if ! command -v "$RUNTIME" >/dev/null 2>&1; then
    echo "Container runtime '$RUNTIME' was not found in PATH." >&2
    exit 1
fi

CONTAINER_NAME="receipt-pipeline-build-$RANDOM"
CONTAINER_ID=""

cleanup() {
    if [[ -n "$CONTAINER_ID" ]]; then
        "$RUNTIME" rm -f "$CONTAINER_ID" >/dev/null 2>&1 || true
    fi
}

trap cleanup EXIT

echo "Starting single-UID compatible build container with $RUNTIME..."
CONTAINER_ID=$(
    "$RUNTIME" \
        --storage-opt overlay.ignore_chown_errors=true \
        run -d \
        --name "$CONTAINER_NAME" \
        -v "$ROOT_DIR:/workspace:ro" \
        "$BASE_IMAGE" \
        sleep infinity
)

echo "Installing system dependencies inside the build container..."
"$RUNTIME" exec "$CONTAINER_ID" sh -lc '
    apt-get -o APT::Sandbox::User=root update &&
    DEBIAN_FRONTEND=noninteractive apt-get -o APT::Sandbox::User=root install -y --no-install-recommends tesseract-ocr libgl1 &&
    rm -rf /var/lib/apt/lists/*
'

echo "Copying project files into the image filesystem..."
"$RUNTIME" exec "$CONTAINER_ID" sh -lc '
    mkdir -p /app &&
    cp -a /workspace/pyproject.toml /workspace/README.md /workspace/.env.example /app/ &&
    cp -a /workspace/src /workspace/scripts /workspace/docs /app/
'

echo "Installing Python dependencies with CPU-only PyTorch wheels and PaddleOCR support..."
"$RUNTIME" exec "$CONTAINER_ID" sh -lc "
    python -m pip install --upgrade pip &&
    python -m pip install paddlepaddle==3.0.0 -i '$PADDLE_CPU_INDEX' &&
    PIP_INDEX_URL='$PYTORCH_CPU_INDEX' PIP_EXTRA_INDEX_URL='$PYPI_EXTRA_INDEX' python -m pip install '/app[ocr]'
"

echo "Committing the assembled filesystem to image '$IMAGE_TAG'..."
"$RUNTIME" commit \
    --change 'ENV PYTHONDONTWRITEBYTECODE=1' \
    --change 'ENV PYTHONUNBUFFERED=1' \
    --change 'ENV PIP_NO_CACHE_DIR=1' \
    --change 'ENV HF_HOME=/app/.hf_cache' \
    --change 'ENV PYTHONPATH=/app/src' \
    --change 'ENV RECEIPT_ENABLE_PADDLE_HEADER_HINTS=true' \
    --change 'ENV RECEIPT_PADDLEOCR_DEVICE=cpu' \
    --change 'WORKDIR /app' \
    --change 'EXPOSE 8000' \
    --change 'CMD ["uvicorn", "receipt_pipeline.api:app", "--host", "0.0.0.0", "--port", "8000"]' \
    "$CONTAINER_ID" \
    "$IMAGE_TAG" \
    >/dev/null

echo "Built image: $IMAGE_TAG"
echo "Run it with:"
echo "  $RUNTIME run --rm -p 8000:8000 $IMAGE_TAG"
