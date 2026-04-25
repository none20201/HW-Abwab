# Limitations

- Tesseract is the first failure point on blurred, low-resolution, skewed, or heavily shadowed receipts.
- The STR renderer uses practical heuristics instead of a learned layout model, so dense receipt tables can still collapse into ambiguous text.
- The LLM can confuse subtotals, taxes, and grand totals when OCR drops currency symbols or decimal separators.
- Address extraction is brittle when the receipt header is split into many short OCR fragments.
- Even after header heuristics, address exact-match quality remains clearly below company/date/total on the tested SROIE subset.
- Full `PaddleOCR` replacement improves some header normalization cases, but in my measured runs it reduced `total` exact match, so it is kept as an optional experiment instead of the default.
- The best verified OCR enhancement in this repo is `PaddleOCR` header hints on top of `Tesseract`; this improves some company/address cases but adds a second OCR pass and extra runtime.
- The default local LLM path is heavier than an API-backed extractor and may be slow on CPU-only machines.
- The microservice deployment adds network hops and duplicate process startup costs; it improves separation and deployability, not raw extraction quality.
- Evaluation scripts use a subset workflow by default; they are designed for clear analysis rather than benchmark chasing.
- In this environment, standard rootless `podman build` still fails on `RUN` steps because the server exposes only a single UID/GID mapping. The verified container path is the documented `scripts/build_container_workaround.sh` flow.
