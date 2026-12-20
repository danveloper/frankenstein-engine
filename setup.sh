#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODELS_DIR="${FRANKENSTEIN_MODELS_DIR:-$ROOT/models}"
MODEL_ARG=""
SKIP_BUILD=0

cyan()   { printf "\033[1;36m%s\033[0m\n" "$*"; }
green()  { printf "\033[1;32m%s\033[0m\n" "$*"; }
yellow() { printf "\033[1;33m%s\033[0m\n" "$*"; }
red()    { printf "\033[1;31m%s\033[0m\n" "$*" >&2; }

usage() {
    cat <<EOF
Usage: ./setup.sh [options]

One-command setup for Frankenstein Engine on Apple Silicon.

Options:
  --model muse|nemotron|qwen4|all|none  Which model weights to download (interactive if omitted)
  --models-dir PATH             Directory for downloaded weights (default: ./models)
  --skip-build                  Skip compiling engines and HUD
  -h, --help                    Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model|-m)      MODEL_ARG="${2:?missing value for --model}"; shift 2 ;;
        --models-dir|-d) MODELS_DIR="${2:?missing value for --models-dir}"; shift 2 ;;
        --skip-build)    SKIP_BUILD=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        *)               red "Unknown option: $1"; usage; exit 1 ;;
    esac
done

cyan "============================================================"
cyan "  FRANKENSTEIN ENGINE // APPLE SILICON SETUP"
cyan "============================================================"

# 1. Verify platform & hardware
if [[ "$(uname -s)" != "Darwin" || "$(uname -m)" != "arm64" ]]; then
    red "Error: Frankenstein Engine requires macOS on Apple Silicon (arm64)."
    exit 1
fi

CHIP="$(sysctl -n machdep.cpu.brand_string 2>/dev/null || echo 'Apple Silicon')"
RAM_BYTES="$(sysctl -n hw.memsize 2>/dev/null || echo 0)"
RAM_GB=$(( RAM_BYTES / 1073741824 ))
printf "Detected: \033[1m%s\033[0m (%s GB Unified Memory)\n" "$CHIP" "$RAM_GB"
if [[ "$RAM_GB" -lt 36 ]]; then
    yellow "Note: 48 GB+ unified memory is recommended (Muse INT4 needs ~21 GB; Qwen4 needs ~25 GB + KV cache)."
    yellow "      Use './run.sh --ctx 128k' or lower to conserve KV memory on 32-36 GB machines."
fi

# 2. Verify toolchain
for tool in clang++ swiftc python3 xcrun; do
    if ! command -v "$tool" >/dev/null 2>&1; then
        red "Error: '$tool' not found. Install Xcode Command Line Tools: xcode-select --install"
        exit 1
    fi
done

if ! xcrun -sdk macosx --find metal >/dev/null 2>&1; then
    red "Error: Apple Metal compiler not found via xcrun."
    red "Install Xcode (or run 'xcodebuild -downloadComponent MetalToolchain')."
    exit 1
fi

# 3. Python virtualenv for tokenizer + vision bridges + HF downloader
cyan "\n[Step 1/3] Setting up Python virtual environment (.venv)..."
if [[ ! -x "$ROOT/.venv/bin/python3" ]]; then
    python3 -m venv "$ROOT/.venv"
fi
"$ROOT/.venv/bin/python3" -m pip install --upgrade --quiet pip
"$ROOT/.venv/bin/python3" -m pip install --quiet -r "$ROOT/requirements.txt"
green "  ✓ Python dependencies installed in .venv"

# 4. Build Metal kernels, C++ engines, and SwiftUI HUD
if [[ "$SKIP_BUILD" -eq 0 ]]; then
    cyan "\n[Step 2/3] Compiling Metal kernels, native engines, and FrankensteinHUD.app..."
    "$ROOT/scripts/build.sh" all
else
    yellow "\n[Step 2/3] Skipping build (--skip-build)."
fi

# 5. Download model weights
cyan "\n[Step 3/3] Model weights..."
if [[ -z "$MODEL_ARG" ]]; then
    if [[ -t 0 ]]; then
        echo "Which model weights would you like to download to '$MODELS_DIR'?"
        echo "  1) Nemotron-Labs Cascade-3-30B-A3B oQ4e           (~18.9 GB) [Recommended]"
        echo "  2) Muse Glimmer 1.5 30B INT4 + Vision + DFlash-2  (~18.5 GB)"
        echo "  3) Qwen4-35B-A3B MXFP4xFP8 + MTP + SSD PLE        (~61 GB)"
        echo "  4) All three models                               (~98 GB)"
        echo "  5) Skip for now (supply --models-dir later)"
        printf "Select [1-5] (default 1): "
        read -r choice
        case "${choice:-1}" in
            1) MODEL_ARG="nemotron" ;;
            2) MODEL_ARG="muse" ;;
            3) MODEL_ARG="qwen4" ;;
            4) MODEL_ARG="all" ;;
            5) MODEL_ARG="none" ;;
            *) red "Invalid choice"; exit 1 ;;
        esac
    else
        MODEL_ARG="muse"
    fi
fi

if [[ "$MODEL_ARG" != "none" ]]; then
    "$ROOT/scripts/download_models.sh" --model "$MODEL_ARG" --models-dir "$MODELS_DIR"
else
    yellow "  Skipped model download. Run './scripts/download_models.sh --model muse' whenever ready."
fi

echo ""
green "============================================================"
green "  Setup complete! Launch Frankenstein HUD + OpenAI server:"
green "============================================================"
if [[ "$MODELS_DIR" != "$ROOT/models" ]]; then
    echo "  ./run.sh --models-dir \"$MODELS_DIR\""
else
    echo "  ./run.sh"
fi
echo ""
echo "  OpenAI endpoint:  http://127.0.0.1:8420/v1"
echo "  Pi agent config:  configs/pi-models.example.json"
