#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BUILD_DIR="${FRANKENSTEIN_BUILD_DIR:-$ROOT/build}"
MODELS_DIR="${FRANKENSTEIN_MODELS_DIR:-$ROOT/models}"
MODEL="${FRANKENSTEIN_MODEL:-}"
CTX="${FRANKENSTEIN_MAX_CTX:-}"
PORT="${FRANKENSTEIN_PORT:-8420}"
HEADLESS=0
BACKGROUND=0
CALIBRATE=""
QUICK=0
EXTRA_ARGS=()

usage() {
    cat <<EOF
Usage: ./run.sh [options] [-- engine-cli-args...]

Launches FrankensteinHUD (always-on-top telemetry HUD + OpenAI API server)
or runs a native engine binary directly in --headless CLI mode.

Options:
  --model muse|nemotron|qwen4  Initial model to load (default: auto-detect installed)
  --ctx 128k|256k|1m     Max context length preset (default: 256k)
  --port PORT            OpenAI HTTP server port (default: 8420)
  --models-dir PATH      Directory containing model folders (default: ./models)
  --bg                   Launch HUD in background (logs to /tmp/frankenstein-hud.log)
  --headless             Run native engine CLI directly instead of HUD
  --calibrate            Sweep the hardware-profile knobs on this Mac and save the fastest
                         settings as a local calibrated profile (model: --model muse|qwen4|all,
                         default muse). Extra options after -- go to scripts/calibrate.py.
  --quick                With --calibrate: quick sweep (~10-15 min per model)
  --calibrate-reset      Delete the local calibrated profile (back to built-in profiles)
  -h, --help             Show this help message
EOF
}

while [[ $# -gt 0 ]]; do
    case "$1" in
        --model|-m)      MODEL="${2:?missing value for --model}"; shift 2 ;;
        --ctx|-c)        CTX="${2:?missing value for --ctx}"; shift 2 ;;
        --port|-p)       PORT="${2:?missing value for --port}"; shift 2 ;;
        --models-dir|-d) MODELS_DIR="${2:?missing value for --models-dir}"; shift 2 ;;
        --headless)      HEADLESS=1; shift ;;
        --bg)            BACKGROUND=1; shift ;;
        --calibrate)     CALIBRATE=run; shift ;;
        --calibrate-reset) CALIBRATE=reset; shift ;;
        --quick)         QUICK=1; shift ;;
        -h|--help)       usage; exit 0 ;;
        --)              shift; EXTRA_ARGS+=("$@"); break ;;
        *)               echo "Unknown option: $1" >&2; usage; exit 1 ;;
    esac
done

# Auto-build if binaries haven't been compiled yet
if [[ ! -x "$BUILD_DIR/FrankensteinHUD.app/Contents/MacOS/FrankensteinHUD" ]]; then
    echo "Binaries not found in $BUILD_DIR — building first..."
    "$ROOT/scripts/build.sh" all
fi

export FRANKENSTEIN_ROOT="$ROOT"
export FRANKENSTEIN_BUILD_DIR="$BUILD_DIR"
export FRANKENSTEIN_MODELS_DIR="$MODELS_DIR"
export FRANKENSTEIN_PORT="$PORT"
[[ -n "$MODEL" ]] && export FRANKENSTEIN_MODEL="$MODEL"
[[ -n "$CTX" ]]   && export FRANKENSTEIN_MAX_CTX="$CTX"
if [[ -x "$ROOT/.venv/bin/python3" ]]; then
    export FRANKENSTEIN_PYTHON="$ROOT/.venv/bin/python3"
fi

if [[ -n "$CALIBRATE" ]]; then
    PY="${FRANKENSTEIN_PYTHON:-python3}"
    CAL_ARGS=()
    if [[ "$CALIBRATE" == reset ]]; then
        CAL_ARGS+=(--reset)
    else
        CAL_ARGS+=(--model "${MODEL:-muse}")
        [[ "$QUICK" -eq 1 ]] && CAL_ARGS+=(--quick)
    fi
    exec "$PY" "$ROOT/scripts/calibrate.py" "${CAL_ARGS[@]}" ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"}
fi

if [[ "$HEADLESS" -eq 1 ]]; then
    chosen="${MODEL:-muse}"
    case "$chosen" in
        muse*)
            exec "$BUILD_DIR/muse_engine" \
                --model-dir "${MUSE_MODEL_DIR:-$MODELS_DIR/Muse-Glimmer-1.5-30B-INT4}" \
                --draft-dir "${MUSE_DRAFT_DIR:-$MODELS_DIR/Muse-Glimmer-1.5-30B-INT4-assistant}" \
                --metallib "$BUILD_DIR/muse_kernels.metallib" \
                --frankenstein \
                "${EXTRA_ARGS[@]}"
            ;;
        qwen*)
            exec "$BUILD_DIR/qwen4_engine" \
                --weights "${QWEN4_WEIGHTS:-$MODELS_DIR/Qwen4-35B-A3B-MXFP4xFP8}" \
                --metallib "$BUILD_DIR/qwen4_kernels.metallib" \
                --fast-q4 --frankenstein \
                "${EXTRA_ARGS[@]}"
            ;;
        nemotron*|cascade*)
            exec "$BUILD_DIR/nemotron_engine" \
                --weights "${NEMOTRON_WEIGHTS:-$MODELS_DIR/Nemotron-Labs-Cascade-3-30B-A3B-oQ4e}" \
                --metallib "$BUILD_DIR/nemotron_kernels.metallib" \
                --frankenstein \
                "${EXTRA_ARGS[@]}"
            ;;
        *)
            echo "Invalid --model '$chosen' for --headless (use muse, nemotron, or qwen4)" >&2
            exit 1
            ;;
    esac
fi

HUD_BIN="$BUILD_DIR/FrankensteinHUD.app/Contents/MacOS/FrankensteinHUD"
printf "\033[1;36mLaunching FrankensteinHUD on http://127.0.0.1:%s/v1\033[0m\n" "$PORT"
printf "  Models dir: %s\n" "$MODELS_DIR"

if [[ "$BACKGROUND" -eq 1 ]]; then
    nohup "$HUD_BIN" >/tmp/frankenstein-hud.log 2>&1 &
    printf "  PID %s (log: /tmp/frankenstein-hud.log)\n" "$!"
else
    exec "$HUD_BIN"
fi
