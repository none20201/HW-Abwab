from __future__ import annotations

import io
import logging
import os
import re
from typing import List, Optional, Protocol, Sequence, Tuple

from PIL import Image, UnidentifiedImageError
import pytesseract
from pytesseract import Output

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.schemas import OCRResult, OCRToken
from receipt_pipeline.utils import InputValidationError, OCRExecutionError, OCREmptyError

LOGGER = logging.getLogger(__name__)


class OCRBackend(Protocol):
    engine_name: str

    def extract(self, image_bytes: bytes) -> OCRResult:
        raise NotImplementedError


def load_image(image_bytes: bytes) -> Image.Image:
    try:
        return Image.open(io.BytesIO(image_bytes)).convert("RGB")
    except UnidentifiedImageError as exc:
        raise InputValidationError("Unsupported or corrupt image file.") from exc


class TesseractOCR:
    engine_name = "tesseract"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()

    def extract(self, image_bytes: bytes) -> OCRResult:
        if self.settings.tesseract_cmd:
            pytesseract.pytesseract.tesseract_cmd = self.settings.tesseract_cmd

        image = load_image(image_bytes)
        LOGGER.info("OCR started")

        try:
            data = pytesseract.image_to_data(
                image,
                output_type=Output.DICT,
                config="--oem 3 --psm 6",
            )
        except pytesseract.TesseractNotFoundError as exc:
            raise OCRExecutionError(
                "Tesseract was not found. Install the binary locally or use Docker."
            ) from exc
        except pytesseract.TesseractError as exc:
            raise OCRExecutionError(f"Tesseract failed: {exc}") from exc

        tokens: List[OCRToken] = []
        confidences: List[float] = []

        for index, raw_text in enumerate(data.get("text", [])):
            text = (raw_text or "").strip()
            if not text:
                continue

            confidence = self._parse_confidence(data, index)
            if confidence is not None:
                confidences.append(confidence)

            tokens.append(
                OCRToken(
                    text=text,
                    left=int(data["left"][index]),
                    top=int(data["top"][index]),
                    width=int(data["width"][index]),
                    height=int(data["height"][index]),
                    confidence=confidence,
                    page_num=int(data["page_num"][index]),
                    block_num=int(data["block_num"][index]),
                    line_num=int(data["line_num"][index]),
                    word_num=int(data["word_num"][index]),
                )
            )

        if not tokens:
            raise OCREmptyError("OCR returned no text tokens for the uploaded image.")

        average_confidence = None
        if confidences:
            average_confidence = round(sum(confidences) / float(len(confidences)), 2)

        LOGGER.info("OCR finished with %s tokens", len(tokens))
        return OCRResult(
            tokens=tokens,
            image_width=image.width,
            image_height=image.height,
            average_confidence=average_confidence,
        )

    @staticmethod
    def _parse_confidence(data: dict, index: int) -> Optional[float]:
        try:
            value = float(data["conf"][index])
        except (TypeError, ValueError, KeyError):
            return None
        if value < 0:
            return None
        return value


class PaddleOCREngine:
    engine_name = "paddleocr"

    def __init__(self, settings: Optional[Settings] = None) -> None:
        self.settings = settings or get_settings()
        self._client = None

    def extract(self, image_bytes: bytes) -> OCRResult:
        image = load_image(image_bytes)
        LOGGER.info("OCR started")

        try:
            import numpy as np
        except ImportError as exc:
            raise OCRExecutionError(
                "PaddleOCR requires numpy, paddlepaddle, and paddleocr to be installed."
            ) from exc

        try:
            prediction_iter = self._get_client().predict(np.array(image))
            predictions = list(prediction_iter)
        except Exception as exc:
            raise OCRExecutionError(f"PaddleOCR failed: {exc}") from exc

        if not predictions:
            raise OCREmptyError("PaddleOCR returned no prediction objects for the uploaded image.")

        tokens, confidences = self._prediction_to_tokens(predictions[0])
        if not tokens:
            raise OCREmptyError("PaddleOCR returned no text tokens for the uploaded image.")

        average_confidence = None
        if confidences:
            average_confidence = round(sum(confidences) / float(len(confidences)), 2)

        LOGGER.info("OCR finished with %s tokens", len(tokens))
        return OCRResult(
            tokens=tokens,
            image_width=image.width,
            image_height=image.height,
            average_confidence=average_confidence,
        )

    def _get_client(self):
        if self._client is not None:
            return self._client

        if self.settings.paddleocr_base_dir:
            os.environ["PADDLE_OCR_BASE_DIR"] = self.settings.paddleocr_base_dir
        if self.settings.paddleocr_disable_model_source_check:
            os.environ["PADDLE_PDX_DISABLE_MODEL_SOURCE_CHECK"] = "True"
        os.environ["OMP_NUM_THREADS"] = "1"

        try:
            from paddleocr import PaddleOCR
        except ImportError as exc:
            raise OCRExecutionError(
                "PaddleOCR backend requested but optional dependencies are missing. "
                "Install paddlepaddle first, then install paddleocr."
            ) from exc

        self._client = PaddleOCR(
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
            return_word_box=True,
            lang=self.settings.paddleocr_lang,
            device=self.settings.paddleocr_device,
        )
        return self._client

    def _prediction_to_tokens(self, prediction: object) -> Tuple[List[OCRToken], List[float]]:
        if hasattr(prediction, "items"):
            payload = dict(prediction.items())
        elif isinstance(prediction, dict):
            payload = prediction
        else:
            payload = {}

        texts = self._sequence_or_empty(payload.get("rec_texts"))
        scores = self._sequence_or_empty(payload.get("rec_scores"))
        line_boxes = self._sequence_or_empty(payload.get("rec_boxes"))
        grouped_words = self._sequence_or_empty(payload.get("text_word"))
        grouped_word_boxes = self._sequence_or_empty(payload.get("text_word_boxes"))

        tokens: List[OCRToken] = []
        confidences: List[float] = []

        for line_index, line_text in enumerate(texts):
            line_confidence = self._scaled_confidence(scores, line_index)
            # Prefer word-level boxes when PaddleOCR provides them; STR benefits from
            # preserving the original intra-line gaps instead of re-splitting whole lines.
            if line_index < len(grouped_words) and line_index < len(grouped_word_boxes):
                line_tokens = self._tokens_from_word_boxes(
                    words=grouped_words[line_index],
                    word_boxes=grouped_word_boxes[line_index],
                    line_index=line_index,
                    confidence=line_confidence,
                )
            else:
                line_box = line_boxes[line_index] if line_index < len(line_boxes) else None
                line_tokens = self._tokens_from_line_box(
                    line_text=str(line_text or ""),
                    line_box=line_box,
                    line_index=line_index,
                    confidence=line_confidence,
                )

            tokens.extend(line_tokens)
            if line_confidence is not None:
                confidences.extend([line_confidence] * len(line_tokens))

        return tokens, confidences

    @staticmethod
    def _sequence_or_empty(value: object) -> List[object]:
        if value is None:
            return []
        return list(value)

    @classmethod
    def _tokens_from_word_boxes(
        cls,
        words: Sequence[object],
        word_boxes: Sequence[object],
        line_index: int,
        confidence: Optional[float],
    ) -> List[OCRToken]:
        if len(words) != len(word_boxes):
            return []

        tokens: List[OCRToken] = []
        word_number = 0
        for raw_word, raw_box in zip(words, word_boxes):
            text = str(raw_word or "").strip()
            if not text:
                continue
            left, top, right, bottom = cls._box_to_rect(raw_box)
            word_number += 1
            tokens.append(
                OCRToken(
                    text=text,
                    left=left,
                    top=top,
                    width=max(1, right - left),
                    height=max(1, bottom - top),
                    confidence=confidence,
                    page_num=1,
                    block_num=1,
                    line_num=line_index + 1,
                    word_num=word_number,
                )
            )
        return tokens

    @classmethod
    def _tokens_from_line_box(
        cls,
        line_text: str,
        line_box: object,
        line_index: int,
        confidence: Optional[float],
    ) -> List[OCRToken]:
        if not line_text.strip() or line_box is None:
            return []

        left, top, right, bottom = cls._box_to_rect(line_box)
        char_width = max((right - left) / float(max(len(line_text), 1)), 1.0)
        tokens: List[OCRToken] = []
        for word_number, match in enumerate(re.finditer(r"\S+", line_text), start=1):
            word_left = left + int(round(match.start() * char_width))
            word_right = left + int(round(match.end() * char_width))
            tokens.append(
                OCRToken(
                    text=match.group(0),
                    left=word_left,
                    top=top,
                    width=max(1, word_right - word_left),
                    height=max(1, bottom - top),
                    confidence=confidence,
                    page_num=1,
                    block_num=1,
                    line_num=line_index + 1,
                    word_num=word_number,
                )
            )
        return tokens

    @staticmethod
    def _scaled_confidence(scores: Sequence[object], index: int) -> Optional[float]:
        if index >= len(scores):
            return None
        try:
            value = float(scores[index]) * 100.0
        except (TypeError, ValueError):
            return None
        return round(value, 2)

    @staticmethod
    def _box_to_rect(raw_box: object) -> Tuple[int, int, int, int]:
        try:
            import numpy as np
        except ImportError as exc:
            raise OCRExecutionError("numpy is required to parse PaddleOCR boxes.") from exc

        box = np.asarray(raw_box)
        if box.ndim == 1 and box.size >= 4:
            left, top, right, bottom = [int(value) for value in box[:4]]
            return left, top, right, bottom

        xs = box[..., 0]
        ys = box[..., 1]
        return int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())


def build_ocr_engine(settings: Optional[Settings] = None) -> OCRBackend:
    resolved_settings = settings or get_settings()
    engine_name = (resolved_settings.ocr_engine or "tesseract").strip().lower()
    if engine_name == "tesseract":
        return TesseractOCR(resolved_settings)
    if engine_name == "paddleocr":
        return PaddleOCREngine(resolved_settings)
    raise OCRExecutionError(
        "Unsupported OCR engine '{0}'. Use one of: tesseract, paddleocr.".format(
            resolved_settings.ocr_engine
        )
    )
