#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MODELS_DIR="${FRANKENSTEIN_MODELS_DIR:-$ROOT/models}"
MODEL="muse"

usage() {
    cat <<EOF
Usage: $(basename "$0") [--model muse|qwen4|nemotron|all] [--models-dir PATH]

Downloads quantized model weights from Hugging Face:
  muse      Muse Glimmer 1.5 30B INT4 + DFlash-2 assistant (~18.5 GB) [default]
  nemotron  Nemotron-Labs Cascade-3-30B-A3B oQ4e (~18.9 GB)
  qwen4     Qwen4-35B-A3B MXFP4xFP8 + MTP + SSD PLE table (~61 GB)
  all       All three models (~98 GB)
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model|-m)      MODEL="${2:?missing value for --model}"; shift 2 ;;
        --models-dir|-d) MODELS_DIR="${2:?missing value for --models-dir}"; shift 2 ;;
        --help|-h)       usage; exit 0 ;;
        *)               echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

PYTHON_BIN="${FRANKENSTEIN_PYTHON:-$ROOT/.venv/bin/python3}"
if [[ ! -x "$PYTHON_BIN" ]]; then
    PYTHON_BIN="$(command -v python3)"
fi

mkdir -p "$MODELS_DIR"

free_gb() {
    df -k "$MODELS_DIR" | awk 'NR==2 {printf "%.0f", $4 / 1048576}'
}

check_space() {
    local need_gb="$1"
    local avail_gb
    avail_gb="$(free_gb)"
    if [[ "$avail_gb" -lt "$need_gb" ]]; then
        printf "\033[1;33mWarning:\033[0m Only ~%s GB free on target volume (recommended >= %s GB).\n" "$avail_gb" "$need_gb"
    fi
}

hf_download() {
    local repo_id="$1"
    local local_dir="$2"
    printf "\033[1;36mDownloading %s -> %s\033[0m\n" "$repo_id" "$local_dir"
    "$PYTHON_BIN" - "$repo_id" "$local_dir" <<'PY'
import sys
from huggingface_hub import snapshot_download

repo_id, local_dir = sys.argv[1], sys.argv[2]
try:
    snapshot_download(
        repo_id=repo_id,
        local_dir=local_dir,
        resume_download=True,
    )
except Exception as e:
    print(f"\nDownload failed for {repo_id}: {e}", file=sys.stderr)
    print("If the repo requires authentication, run 'huggingface-cli login' or export HF_TOKEN=...", file=sys.stderr)
    sys.exit(1)
PY
}

download_muse() {
    check_space 22
    hf_download "meta-models/Muse-Glimmer-1.5-30B-INT4" \
                "$MODELS_DIR/Muse-Glimmer-1.5-30B-INT4"
    hf_download "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant" \
                "$MODELS_DIR/Muse-Glimmer-1.5-30B-INT4-assistant"
}

download_qwen4() {
    check_space 65
    hf_download "RedHatAI/Qwen4-35B-A3B-MXFP4xFP8" \
                "$MODELS_DIR/Qwen4-35B-A3B-MXFP4xFP8"
}

download_nemotron() {
    check_space 22
    hf_download "dsif2012/Nemotron-Labs-Cascade-3-30B-A3B-oQ4e" \
                "$MODELS_DIR/Nemotron-Labs-Cascade-3-30B-A3B-oQ4e"
    hf_download "chankhavu/Nemotron-Cascade2-30B-A3B-Eagle3-Long-Context" \
                "$MODELS_DIR/eagle3"
}

case "$MODEL" in
    muse)     download_muse ;;
    qwen4)    download_qwen4 ;;
    nemotron) download_nemotron ;;
    all)      download_muse; download_nemotron; download_qwen4 ;;
    none)     echo "Skipping model download." ;;
    *)        echo "Invalid --model '$MODEL' (expected muse, qwen4, nemotron, all, or none)" >&2; exit 1 ;;
esac

printf "\033[1;32m✓ Model download complete (%s)\033[0m\n" "$MODELS_DIR"
