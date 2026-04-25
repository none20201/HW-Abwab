#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
RUNTIME_DIR="$ROOT_DIR/.runtime"
RPM_DIR="$RUNTIME_DIR/rpms"
TESS_ROOT="$RUNTIME_DIR/tesseract-root"
TESS_BIN="$TESS_ROOT/usr/bin/tesseract"

if [[ -x "$TESS_BIN" ]]; then
  echo "Local Tesseract runtime already prepared at $TESS_ROOT"
  exit 0
fi

mkdir -p "$RPM_DIR" "$TESS_ROOT" "$RUNTIME_DIR/hf-cache"

command -v dnf >/dev/null 2>&1 || {
  echo "dnf is required to prepare the local Tesseract runtime." >&2
  exit 1
}
command -v rpm2cpio >/dev/null 2>&1 || {
  echo "rpm2cpio is required to unpack the local Tesseract runtime." >&2
  exit 1
}
command -v cpio >/dev/null 2>&1 || {
  echo "cpio is required to unpack the local Tesseract runtime." >&2
  exit 1
}

echo "Downloading local Tesseract runtime packages..."
dnf download \
  --resolve \
  --destdir "$RPM_DIR" \
  --forcearch=x86_64 \
  --arch x86_64 \
  --arch noarch \
  tesseract.x86_64 \
  tesseract-langpack-eng.noarch

echo "Unpacking local Tesseract runtime..."
find "$RPM_DIR" -maxdepth 1 -type f -name '*.rpm' -print0 | while IFS= read -r -d '' rpm_file; do
  rpm2cpio "$rpm_file" | (cd "$TESS_ROOT" && cpio -idm --quiet)
done

if [[ ! -x "$TESS_BIN" ]]; then
  echo "Failed to prepare local Tesseract runtime at $TESS_ROOT" >&2
  exit 1
fi

echo "Prepared local Tesseract runtime at $TESS_ROOT"
