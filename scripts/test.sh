#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
build="${FRANKENSTEIN_BUILD_DIR:-$ROOT/build}"
python="${FRANKENSTEIN_PYTHON:-python3}"
if [[ -z "${FRANKENSTEIN_PYTHON:-}" && -x "$ROOT/.venv/bin/python3" ]]; then
    python="$ROOT/.venv/bin/python3"
fi

case "${1:-}" in
    ""|--qwen4-cli|--muse-restart) ;;
    --shared-prefix)
        case "${2:-}" in
            qwen4|muse|nemotron) ;;
            *) echo "Usage: $0 --shared-prefix qwen4|muse|nemotron" >&2; exit 2 ;;
        esac
        ;;
    *) echo "Usage: $0 [--qwen4-cli|--muse-restart|--shared-prefix MODEL]" >&2; exit 2 ;;
esac

tmp="$(mktemp -d "${TMPDIR:-/tmp}/frankenstein-tests.XXXXXX")"
trap 'rm -rf "$tmp"' EXIT
swiftc hud/Sources/ResponsesAPI.swift tests/ResponsesAPITests.swift -o "$tmp/responses-tests"
"$tmp/responses-tests"
"$python" tests/test_launcher.py --bash /bin/bash
if [[ -n "${FRANKENSTEIN_TEST_BASH:-}" && "$FRANKENSTEIN_TEST_BASH" != /bin/bash ]]; then
    "$python" tests/test_launcher.py --bash "$FRANKENSTEIN_TEST_BASH"
fi

case "${1:-}" in
    --qwen4-cli) FRANKENSTEIN_BUILD_DIR="$build" "$python" tests/test_qwen4_cli.py ;;
    --muse-restart) "$python" tests/test_muse_restart.py --build-dir "$build" ;;
    --shared-prefix) "$python" tests/test_shared_prefix.py --model "$2" --build-dir "$build" ;;
esac
