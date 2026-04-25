FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HF_HOME=/app/.hf_cache \
    PYTHONPATH=/app/src \
    RECEIPT_ENABLE_PADDLE_HEADER_HINTS=true \
    RECEIPT_PADDLEOCR_DEVICE=cpu

RUN apt-get -o APT::Sandbox::User=root update && \
    DEBIAN_FRONTEND=noninteractive apt-get -o APT::Sandbox::User=root install -y --no-install-recommends tesseract-ocr libgl1 && \
    rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY pyproject.toml README.md .env.example ./
COPY src ./src
COPY scripts ./scripts
COPY docs ./docs

RUN pip install --upgrade pip && \
    pip install paddlepaddle==3.0.0 -i https://www.paddlepaddle.org.cn/packages/stable/cpu/ && \
    PIP_INDEX_URL=https://download.pytorch.org/whl/cpu PIP_EXTRA_INDEX_URL=https://pypi.org/simple pip install '.[ocr]'

EXPOSE 8000

CMD ["uvicorn", "receipt_pipeline.api:app", "--host", "0.0.0.0", "--port", "8000"]
