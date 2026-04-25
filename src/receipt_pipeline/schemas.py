from __future__ import annotations

from typing import Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field, field_validator


class ReceiptFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    company: str
    address: str
    date: str
    total: str

    @field_validator("company", "address", "date", "total", mode="before")
    @classmethod
    def stringify_field(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value).strip()


class ParseMetadata(BaseModel):
    model_config = ConfigDict(extra="forbid")

    ocr_engine: str = "tesseract"
    llm_model: str
    warnings: List[str] = Field(default_factory=list)
    raw_str: Optional[str] = None
    ocr_confidence: Optional[float] = None
    timings_ms: Dict[str, float] = Field(default_factory=dict)


class ParseReceiptResponse(ReceiptFields):
    metadata: ParseMetadata


class OCRToken(BaseModel):
    text: str
    left: int
    top: int
    width: int
    height: int
    confidence: Optional[float] = None
    page_num: int = 1
    block_num: int = 0
    line_num: int = 0
    word_num: int = 0

    @property
    def right(self) -> int:
        return self.left + self.width

    @property
    def bottom(self) -> int:
        return self.top + self.height

    @property
    def center_y(self) -> float:
        return self.top + (self.height / 2.0)


class OCRResult(BaseModel):
    tokens: List[OCRToken]
    image_width: int
    image_height: int
    average_confidence: Optional[float] = None


class STRLine(BaseModel):
    index: int
    y_center: float
    text: str
    tokens: List[str]
    left_positions: List[int]


class STRResult(BaseModel):
    text: str
    lines: List[STRLine]
    grid_width: int


class HealthResponse(BaseModel):
    status: str = "ok"
    ocr_engine: str = "tesseract"
    llm_model: str


class ServiceHealthResponse(BaseModel):
    status: str = "ok"
    service: str
    ocr_engine: Optional[str] = None
    llm_model: Optional[str] = None


class OCRSTRResponse(BaseModel):
    str_text: str
    ocr_engine: str
    ocr_confidence: Optional[float] = None
    warnings: List[str] = Field(default_factory=list)
    timings_ms: Dict[str, float] = Field(default_factory=dict)
    header_hint_text: Optional[str] = None


class ExtractionRequest(BaseModel):
    str_text: str
    header_hint_text: Optional[str] = None

    @field_validator("str_text", mode="before")
    @classmethod
    def stringify_text(cls, value: object) -> str:
        if value is None:
            return ""
        return str(value)


class ExtractionResponse(ReceiptFields):
    llm_model: str
    warnings: List[str] = Field(default_factory=list)
    timings_ms: Dict[str, float] = Field(default_factory=dict)
