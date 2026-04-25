from __future__ import annotations

import argparse
import json
from pathlib import Path

import requests

from receipt_pipeline.config import get_settings


DATASET_BASE_URL = "https://huggingface.co/datasets/abwabai/sroie-donut/resolve/main"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download a subset of the SROIE dataset.")
    parser.add_argument("--split", default="test", choices=["train", "test", "val"])
    parser.add_argument("--limit", type=int, default=10)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--force", action="store_true")
    return parser.parse_args()


def download_file(url: str, destination: Path, force: bool = False) -> None:
    if destination.exists() and not force:
        return
    destination.parent.mkdir(parents=True, exist_ok=True)
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with destination.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)


def main() -> None:
    args = parse_args()
    settings = get_settings()
    root_dir = Path(args.output_dir or settings.data_dir)
    split_dir = root_dir / args.split
    images_dir = split_dir / "images"
    metadata_path = split_dir / "metadata.jsonl"

    metadata_url = "{0}/{1}/metadata.jsonl".format(DATASET_BASE_URL, args.split)
    download_file(metadata_url, metadata_path, force=args.force)

    lines = metadata_path.read_text(encoding="utf-8").splitlines()
    selected_lines = [line for line in lines if line.strip()][: args.limit]

    for line in selected_lines:
        record = json.loads(line)
        filename = record["file_name"]
        image_url = "{0}/{1}/{2}".format(DATASET_BASE_URL, args.split, filename)
        download_file(image_url, images_dir / filename, force=args.force)

    print(
        "Downloaded split={0} metadata to {1} and {2} images to {3}".format(
            args.split,
            metadata_path,
            len(selected_lines),
            images_dir,
        )
    )


if __name__ == "__main__":
    main()
