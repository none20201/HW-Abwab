from receipt_pipeline.schemas import OCRResult, OCRToken
from receipt_pipeline.str_renderer import SpatialTextRenderer


def test_str_renderer_preserves_line_grouping_and_spacing() -> None:
    renderer = SpatialTextRenderer(grid_width=80)
    ocr_result = OCRResult(
        tokens=[
            OCRToken(text="ACME", left=10, top=10, width=40, height=12),
            OCRToken(text="2024-01-01", left=220, top=12, width=80, height=12),
            OCRToken(text="TOTAL", left=10, top=40, width=48, height=12),
            OCRToken(text="12.50", left=240, top=41, width=44, height=12),
        ],
        image_width=400,
        image_height=120,
        average_confidence=91.0,
    )

    result = renderer.render(ocr_result)

    assert len(result.lines) == 2
    assert result.lines[0].text.startswith("ACME")
    assert "2024-01-01" in result.lines[0].text
    assert "TOTAL" in result.lines[1].text
    assert "12.50" in result.lines[1].text
    assert "  " in result.lines[0].text
    assert result.text.count("\n") == 1


def test_str_renderer_orders_tokens_left_to_right_within_line() -> None:
    renderer = SpatialTextRenderer(grid_width=60)
    ocr_result = OCRResult(
        tokens=[
            OCRToken(text="19.99", left=180, top=10, width=40, height=12),
            OCRToken(text="TOTAL", left=12, top=11, width=44, height=12),
        ],
        image_width=240,
        image_height=80,
    )

    result = renderer.render(ocr_result)

    assert result.lines[0].tokens == ["TOTAL", "19.99"]
    assert result.lines[0].text.index("TOTAL") < result.lines[0].text.index("19.99")
