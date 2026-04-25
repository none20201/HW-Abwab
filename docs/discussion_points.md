# Discussion Points

## What works well

- The code path is short and explicit.
- STR is inspectable, not hidden behind the LLM.
- The API, scripts, and tests all exercise the same pipeline abstraction.
- Two execution paths are now verified in this environment:
  - live-local with a user-local Tesseract runtime
  - containerized serving through the rootless Podman workaround

## Main failure modes

- OCR misses or fragments the header, which hurts company and address extraction.
- Similar numeric candidates make `total` hard when the receipt shows subtotal, tax, rounding, and final amount.
- Dense layouts can collapse if token grouping merges nearby rows.

## Where the pipeline breaks first

Usually OCR. Once the wrong text is produced, STR can only preserve that noisy structure, and the LLM has limited room to recover.

## What to improve next

- Add optional OCR preprocessing for skew, contrast, and denoising.
- Add simple post-extraction heuristics for amount/date candidate ranking.
- Save richer STR debug artifacts that overlay OCR boxes.
- Add a second extractor backend for comparison.

## Production scaling direction

- Separate model loading from request workers
- Cache model/tokenizer state per process
- Add request-level timeouts and tracing
- Batch evaluation and regression tracking for dataset slices
