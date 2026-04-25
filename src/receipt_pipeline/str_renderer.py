from __future__ import annotations

import logging
import statistics
from typing import List, Optional

from receipt_pipeline.config import Settings, get_settings
from receipt_pipeline.schemas import OCRResult, OCRToken, STRLine, STRResult
from receipt_pipeline.utils import STRRenderingError, normalize_whitespace

LOGGER = logging.getLogger(__name__)


class SpatialTextRenderer:
    def __init__(
        self,
        settings: Optional[Settings] = None,
        grid_width: Optional[int] = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.grid_width = grid_width or self.settings.str_grid_width

    def render(self, ocr_result: OCRResult) -> STRResult:
        if not ocr_result.tokens:
            raise STRRenderingError("Cannot render STR without OCR tokens.")

        ordered_tokens = sorted(ocr_result.tokens, key=lambda token: (token.center_y, token.left))
        grouped_tokens = self._group_lines(ordered_tokens)
        char_unit = self._estimate_char_unit(ordered_tokens, ocr_result.image_width)
        rendered_lines: List[STRLine] = []

        for line_index, line_tokens in enumerate(grouped_tokens):
            tokens_in_line = sorted(line_tokens, key=lambda token: token.left)
            line_origin = min(token.left for token in tokens_in_line)
            rendered_text = self._render_line(tokens_in_line, char_unit, line_origin)
            rendered_lines.append(
                STRLine(
                    index=line_index,
                    y_center=round(
                        sum(token.center_y for token in tokens_in_line)
                        / float(len(tokens_in_line)),
                        2,
                    ),
                    text=rendered_text,
                    tokens=[token.text for token in tokens_in_line],
                    left_positions=[token.left for token in tokens_in_line],
                )
            )

        text = "\n".join(line.text for line in rendered_lines).strip()
        if not text:
            raise STRRenderingError("STR rendering produced an empty output.")

        LOGGER.info("STR rendered %s lines", len(rendered_lines))
        return STRResult(text=text, lines=rendered_lines, grid_width=self.grid_width)

    def _group_lines(self, tokens: List[OCRToken]) -> List[List[OCRToken]]:
        lines: List[List[OCRToken]] = []
        for token in tokens:
            target_line = self._find_matching_line(lines, token)
            if target_line is None:
                lines.append([token])
            else:
                target_line.append(token)

        return sorted(lines, key=lambda line: sum(item.top for item in line) / float(len(line)))

    def _find_matching_line(
        self,
        existing_lines: List[List[OCRToken]],
        token: OCRToken,
    ) -> Optional[List[OCRToken]]:
        candidates = existing_lines[-3:]
        best_line: Optional[List[OCRToken]] = None
        best_score: Optional[float] = None

        for line in candidates:
            line_center = sum(item.center_y for item in line) / float(len(line))
            median_height = statistics.median(item.height for item in line)
            line_top = min(item.top for item in line)
            line_bottom = max(item.bottom for item in line)
            overlap = max(0, min(token.bottom, line_bottom) - max(token.top, line_top))
            smallest_height = max(1, min(token.height, int(median_height)))
            overlap_ratio = overlap / float(smallest_height)
            center_distance = abs(token.center_y - line_center)
            threshold = max(6.0, median_height * 0.75)

            if overlap_ratio >= 0.2 or center_distance <= threshold:
                score = center_distance - (overlap_ratio * 10.0)
                if best_score is None or score < best_score:
                    best_score = score
                    best_line = line

        return best_line

    def _estimate_char_unit(self, tokens: List[OCRToken], image_width: int) -> float:
        per_character_widths: List[float] = []
        for token in tokens:
            cleaned_text = normalize_whitespace(token.text)
            if cleaned_text:
                per_character_widths.append(token.width / float(max(len(cleaned_text), 1)))

        median_character_width = statistics.median(per_character_widths) if per_character_widths else 8.0
        grid_based_width = max(1.0, image_width / float(max(self.grid_width, 1)))
        return max(grid_based_width, median_character_width * 0.8)

    @staticmethod
    def _render_line(tokens: List[OCRToken], char_unit: float, line_origin: int) -> str:
        parts: List[str] = []
        current_column = 0

        for token in tokens:
            text = normalize_whitespace(token.text)
            if not text:
                continue

            proposed_column = int(round((token.left - line_origin) / char_unit))
            if parts:
                start_column = max(proposed_column, current_column + 1)
            else:
                start_column = max(0, proposed_column)

            gap_width = max(0, start_column - current_column)
            parts.append((" " * gap_width) + text)
            current_column = start_column + len(text)

        return "".join(parts).rstrip()
