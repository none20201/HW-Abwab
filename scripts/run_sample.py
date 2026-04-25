from __future__ import annotations

import argparse
import json
import mimetypes
from pathlib import Path

from receipt_pipeline.pipeline import ReceiptParsingPipeline


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run the receipt parsing pipeline on one image.")
    parser.add_argument("image_path", help="Path to a local receipt image.")
    parser.add_argument("--output-dir", default="examples")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    image_path = Path(args.image_path)
    output_dir = Path(args.output_dir)
    str_dir = output_dir / "str_outputs"
    json_dir = output_dir / "json_outputs"
    str_dir.mkdir(parents=True, exist_ok=True)
    json_dir.mkdir(parents=True, exist_ok=True)

    pipeline = ReceiptParsingPipeline()
    image_bytes = image_path.read_bytes()
    content_type = mimetypes.guess_type(str(image_path))[0] or "application/octet-stream"
    response = pipeline.parse_receipt(
        image_bytes=image_bytes,
        filename=image_path.name,
        content_type=content_type,
    )

    str_path = str_dir / "{0}.txt".format(image_path.stem)
    json_path = json_dir / "{0}.json".format(image_path.stem)

    str_path.write_text(response.metadata.raw_str or "", encoding="utf-8")
    json_path.write_text(
        json.dumps(response.model_dump(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    print("Saved STR to {0}".format(str_path))
    print("Saved JSON to {0}".format(json_path))
    print(json.dumps(response.model_dump(), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
