import io

import numpy as np
import pytest
from PIL import Image

from receipt_pipeline.config import Settings
from receipt_pipeline.ocr import PaddleOCREngine, TesseractOCR, build_ocr_engine
from receipt_pipeline.utils import OCRExecutionError


def _make_image_bytes() -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", (160, 90), "white").save(buffer, format="PNG")
    return buffer.getvalue()


def test_build_ocr_engine_selects_tesseract_by_default() -> None:
    engine = build_ocr_engine(Settings())

    assert isinstance(engine, TesseractOCR)


def test_build_ocr_engine_rejects_unknown_backend() -> None:
    with pytest.raises(OCRExecutionError):
        build_ocr_engine(Settings(ocr_engine="mystery"))


def test_paddleocr_engine_maps_word_boxes_to_tokens(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyPaddleClient:
        def predict(self, image_array):
            assert image_array.shape[:2] == (90, 160)
            return [
                {
                    "rec_texts": ["ACME STORE", "TOTAL 12.50"],
                    "rec_scores": [0.99, 0.85],
                    "text_word": [["ACME", " ", "STORE"], ["TOTAL", " ", "12.50"]],
                    "text_word_boxes": [
                        [
                            np.array([[10, 10], [50, 10], [50, 30], [10, 30]]),
                            np.array([[52, 10], [58, 10], [58, 30], [52, 30]]),
                            np.array([[60, 10], [110, 10], [110, 30], [60, 30]]),
                        ],
                        [
                            np.array([[10, 40], [60, 40], [60, 62], [10, 62]]),
                            np.array([[62, 40], [68, 40], [68, 62], [62, 62]]),
                            np.array([[70, 40], [120, 40], [120, 62], [70, 62]]),
                        ],
                    ],
                    "rec_boxes": np.array(
                        [
                            [10, 10, 110, 30],
                            [10, 40, 120, 62],
                        ]
                    ),
                }
            ]

    engine = PaddleOCREngine(Settings(ocr_engine="paddleocr"))
    monkeypatch.setattr(engine, "_get_client", lambda: DummyPaddleClient())

    result = engine.extract(_make_image_bytes())

    assert [token.text for token in result.tokens] == ["ACME", "STORE", "TOTAL", "12.50"]
    assert result.average_confidence == 92.0
    assert result.tokens[0].left == 10
    assert result.tokens[0].line_num == 1
    assert result.tokens[-1].line_num == 2
