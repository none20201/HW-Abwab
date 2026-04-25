# Evaluation

The evaluation workflow is intentionally lightweight:

1. Download a subset from `abwabai/sroie-donut`.
2. Run the same end-to-end pipeline used by the API.
3. Compare predicted `company`, `address`, `date`, and `total` against ground truth.
4. Report both exact and normalized string match.

Commands:

```bash
python scripts/download_or_prepare_data.py --split test --limit 5
python scripts/evaluate_sroie.py --split test --limit 5
```

Live-local wrapper commands:

```bash
./scripts/run_live_local.sh download --split test --limit 10
./scripts/run_live_local.sh eval --split test --limit 10
```

Outputs:

- `reports/<split>_<timestamp>/summary.json`
- `reports/<split>_<timestamp>/per_sample.csv`

What to look at during review:

- Which fields fail most often
- Whether failures originate in OCR, STR, or LLM extraction
- Cases where STR is readable but the model still selects the wrong amount
- Cases where OCR confidence is low and the entire downstream parse degrades

Current verified snapshots in this environment:

- Tesseract baseline with the latest address heuristics:
  - exact: `company=0.5`, `address=0.2`, `date=0.8`, `total=0.9`
  - normalized: `company=0.6`, `address=0.5`, `date=0.8`, `total=0.9`
- Full PaddleOCR backend:
  - exact: `company=0.45`, `address=0.05`, `date=0.8`, `total=0.7`
  - normalized: `company=0.7`, `address=0.55`, `date=0.8`, `total=0.7`
- Best verified quality mode:
  `Tesseract + PaddleOCR header hints`
  - exact: `company=0.5`, `address=0.2`, `date=0.8`, `total=0.9`
  - normalized: `company=0.75`, `address=0.5`, `date=0.8`, `total=0.9`

These values come from the local verification reports generated during development.
The `reports/` directory is intentionally treated as runtime output rather than committed source, so the metrics are summarized here instead of linking to machine-local files.

Interpretation:

- `total` is the strongest field after adding labeled-total heuristics.
- `company` benefits from stronger header OCR, but full OCR replacement can still hurt downstream amount selection.
- `address` is still the weakest field because OCR often corrupts street numbers and locality fragments before the LLM sees them.
- `PaddleOCR` is valuable in this repo as a header-quality enhancer, not as a blanket replacement for the entire OCR path.

Operational note:

- Live-local execution is the most direct verified path for evaluation.
- Containerized execution is also possible in this environment, but it uses the dedicated `scripts/build_container_workaround.sh` flow instead of plain `podman build`.
