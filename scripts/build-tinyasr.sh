#!/usr/bin/env bash
# Build the pinned dkaraush/tinyasr static library (C API) for Blood Hex.
# Outputs include/ + lib/ into --out (default: .build/tinyasr), and with
# --install copies them into libs/hex_host/vendor/tinyasr (gitignored, like
# vendor/transcribe). Requires a Rust toolchain (cargo) on PATH.
#
# Usage:
#   ./scripts/build-tinyasr.sh [--install] [--src DIR] [--ref REV] [--out DIR]
#
# Models are not built here: a tinyasr model is a ".tzf" file plus
# "silero_vad.onnx" next to it (see libs/hex_host/asr_tinyasr.blood).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
DEFAULT_REF="c2e03f26442ab2e4b9e14c3919a85eede2f86d84"
REPO_URL="${TINYASR_REPO_URL:-https://github.com/dkaraush/tinyasr.git}"

SRC_DIR=""
OUT_DIR="$ROOT/.build/tinyasr"
REF="$DEFAULT_REF"
DO_INSTALL=0

usage() {
  sed -n '2,13p' "$0" | sed 's/^# \{0,1\}//' >&2
  exit 2
}

while [ $# -gt 0 ]; do
  case "$1" in
    --install) DO_INSTALL=1; shift ;;
    --src) [ $# -ge 2 ] || usage; SRC_DIR="$2"; shift 2 ;;
    --ref) [ $# -ge 2 ] || usage; REF="$2"; shift 2 ;;
    --out) [ $# -ge 2 ] || usage; OUT_DIR="$2"; shift 2 ;;
    *) echo "build-tinyasr.sh: unknown argument: $1" >&2; usage ;;
  esac
done

command -v cargo >/dev/null 2>&1 || {
  echo "build-tinyasr.sh: cargo is required (install Rust via https://rustup.rs)" >&2
  exit 1
}

if [ -z "$SRC_DIR" ]; then
  SRC_DIR="$ROOT/.build/tinyasr-src"
  if [ ! -d "$SRC_DIR/.git" ]; then
    echo "build-tinyasr.sh: cloning $REPO_URL (ref $REF, sparse: src + include only)..."
    # The upstream repo also carries ~2 GB of model files; never fetch them.
    git clone --filter=blob:none --sparse "$REPO_URL" "$SRC_DIR"
    git -C "$SRC_DIR" sparse-checkout set src include
  fi
  git -C "$SRC_DIR" fetch --depth 1 origin "$REF"
  git -C "$SRC_DIR" checkout --detach FETCH_HEAD
fi

echo "build-tinyasr.sh: cargo build --release --features c-api ($SRC_DIR)"
cargo build --release --features c-api --manifest-path "$SRC_DIR/Cargo.toml"

LIB_NAME="libtinyasr.a"
[ -f "$SRC_DIR/target/release/$LIB_NAME" ] || LIB_NAME="tinyasr.lib"
[ -f "$SRC_DIR/target/release/$LIB_NAME" ] || {
  echo "build-tinyasr.sh: no static library under $SRC_DIR/target/release" >&2
  exit 1
}

mkdir -p "$OUT_DIR/include" "$OUT_DIR/lib"
cp "$SRC_DIR/include/tinyasr.h" "$SRC_DIR/include/tinylid.h" "$OUT_DIR/include/"
cp "$SRC_DIR/target/release/$LIB_NAME" "$OUT_DIR/lib/"
echo "build-tinyasr.sh: wrote $OUT_DIR/{include,lib}/$LIB_NAME"

if [ "$DO_INSTALL" = 1 ]; then
  VENDOR="$ROOT/libs/hex_host/vendor/tinyasr"
  mkdir -p "$VENDOR/include" "$VENDOR/lib"
  cp "$OUT_DIR/include/tinyasr.h" "$OUT_DIR/include/tinylid.h" "$VENDOR/include/"
  cp "$OUT_DIR/lib/$LIB_NAME" "$VENDOR/lib/"
  echo "build-tinyasr.sh: installed into $VENDOR"
fi
