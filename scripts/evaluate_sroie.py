from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from typing import Dict, List

from receipt_pipeline.config import get_settings
from receipt_pipeline.pipeline import ReceiptParsingPipeline
from receipt_pipeline.utils import normalize_for_match

FIELDS = ["company", "address", "date", "total"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate the pipeline on a subset of SROIE.")
    parser.add_argument("--split", default="test", choices=["train", "test", "val"])
    parser.add_argument("--data-dir", default=None)
    parser.add_argument("--limit", type=int, default=5)
    parser.add_argument("--report-dir", default="reports")
    return parser.parse_args()


def load_records(metadata_path: Path, limit: int) -> List[Dict[str, object]]:
    rows = []
    with metadata_path.open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if len(rows) >= limit:
                break
    return rows


def main() -> None:
    args = parse_args()
    settings = get_settings()
    base_data_dir = Path(args.data_dir or settings.data_dir)
    split_dir = base_data_dir / args.split
    metadata_path = split_dir / "metadata.jsonl"
    images_dir = split_dir / "images"

    if not metadata_path.exists():
        raise SystemExit(
            "Metadata file not found at {0}. Run scripts/download_or_prepare_data.py first.".format(
                metadata_path
            )
        )

    records = load_records(metadata_path, args.limit)
    pipeline = ReceiptParsingPipeline()
    timestamp = datetime.utcnow().strftime("%Y%m%d_%H%M%S")
    report_dir = Path(args.report_dir) / "{0}_{1}".format(args.split, timestamp)
    report_dir.mkdir(parents=True, exist_ok=True)

    summary = {
        "samples": len(records),
        "ocr_engine": pipeline.ocr_engine.engine_name,
        "llm_model": pipeline.extractor.model_name,
        "exact_match": {field: 0 for field in FIELDS},
        "normalized_match": {field: 0 for field in FIELDS},
        "errors": 0,
    }
    rows_for_csv = []

    for record in records:
        file_name = record["file_name"]
        ground_truth = json.loads(record["ground_truth"])["gt_parse"]
        image_path = images_dir / file_name

        if not image_path.exists():
            summary["errors"] += 1
            rows_for_csv.append(
                {
                    "file_name": file_name,
                    "status": "missing_image",
                    "error": "Image file not downloaded",
                }
            )
            continue

        try:
            response = pipeline.parse_receipt(
                image_bytes=image_path.read_bytes(),
                filename=image_path.name,
                content_type="image/jpeg",
            )
            predicted = response.model_dump()
            status = "ok"
            error_message = ""
        except Exception as exc:  # pragma: no cover - kept for evaluation robustness
            summary["errors"] += 1
            predicted = {field: "" for field in FIELDS}
            status = "error"
            error_message = str(exc)

        row = {"file_name": file_name, "status": status, "error": error_message}
        for field in FIELDS:
            predicted_value = predicted.get(field, "")
            expected_value = ground_truth.get(field, "")
            exact = predicted_value == expected_value
            normalized = normalize_for_match(predicted_value) == normalize_for_match(expected_value)
            if exact:
                summary["exact_match"][field] += 1
            if normalized:
                summary["normalized_match"][field] += 1

            row["pred_{0}".format(field)] = predicted_value
            row["gt_{0}".format(field)] = expected_value
            row["exact_{0}".format(field)] = exact
            row["normalized_{0}".format(field)] = normalized

        rows_for_csv.append(row)

    sample_count = max(1, len(records))
    summary["exact_match_rate"] = {
        field: round(summary["exact_match"][field] / float(sample_count), 3) for field in FIELDS
    }
    summary["normalized_match_rate"] = {
        field: round(summary["normalized_match"][field] / float(sample_count), 3) for field in FIELDS
    }

    (report_dir / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    with (report_dir / "per_sample.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows_for_csv[0].keys()) if rows_for_csv else ["file_name"])
        writer.writeheader()
        writer.writerows(rows_for_csv)

    print(json.dumps(summary, ensure_ascii=False, indent=2))
    print("Detailed report written to {0}".format(report_dir))


if __name__ == "__main__":
    main()
