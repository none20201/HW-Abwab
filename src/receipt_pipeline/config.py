from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Optional

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_prefix="RECEIPT_",
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    ocr_engine: str = "tesseract"
    llm_model: str = "Qwen/Qwen2.5-3B-Instruct"
    device: str = "auto"
    llm_device_map: Optional[str] = None
    llm_attn_implementation: Optional[str] = None
    llm_quantization: Optional[str] = None
    max_new_tokens: int = 256
    str_grid_width: int = 120
    data_dir: str = "data/sroie"
    log_level: str = "INFO"
    tesseract_cmd: Optional[str] = None
    paddleocr_lang: str = "en"
    paddleocr_device: str = "cpu"
    paddleocr_base_dir: Optional[str] = None
    paddleocr_disable_model_source_check: bool = True
    enable_paddle_header_hints: bool = False
    hf_token: Optional[str] = None
    max_image_bytes: int = Field(default=10_000_000, ge=1)
    use_microservices: bool = False
    ocr_service_url: str = "http://127.0.0.1:8001"
    extraction_service_url: str = "http://127.0.0.1:8002"
    service_timeout_seconds: float = Field(default=120.0, gt=0.0)

    @property
    def data_path(self) -> Path:
        return Path(self.data_dir)


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    return Settings()
