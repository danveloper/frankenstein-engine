#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${FRANKENSTEIN_BUILD_DIR:-$ROOT/build}"
TARGET="${1:-all}"

mkdir -p "$BUILD_DIR"

cyan()  { printf "\033[1;36m%s\033[0m\n" "$*"; }
green() { printf "\033[1;32m%s\033[0m\n" "$*"; }
yellow() { printf "\033[1;33m%s\033[0m\n" "$*"; }
red()   { printf "\033[1;31m%s\033[0m\n" "$*" >&2; }

check_metal() {
    if ! xcrun -sdk macosx --find metal >/dev/null 2>&1; then
        red "Error: Apple Metal compiler not found."
        red "Install Xcode (or Xcode Command Line Tools + Metal Toolchain: 'xcodebuild -downloadComponent MetalToolchain')."
        exit 1
    fi
}

build_muse() {
    cyan "[1/4] Compiling Muse Glimmer 1.5 Metal shaders + C++20/ObjC++ engine..."
    check_metal
    xcrun -sdk macosx metal -O3 -c "$ROOT/engines/muse/muse_kernels.metal" -o "$BUILD_DIR/muse_kernels.air"
    # Metal 4 tensor-op GEMMs (used on M5+ when the hardware profile enables them).
    # Optional: older toolchains without -std=metal4.0 / MetalPerformancePrimitives skip them.
    local airs=("$BUILD_DIR/muse_kernels.air")
    if xcrun -sdk macosx metal -std=metal4.0 -O3 -c "$ROOT/engines/muse/muse_tensor_kernels.metal" \
            -o "$BUILD_DIR/muse_tensor_kernels.air" 2>"$BUILD_DIR/muse_tensor_kernels.log"; then
        airs+=("$BUILD_DIR/muse_tensor_kernels.air")
        rm -f "$BUILD_DIR/muse_tensor_kernels.log"
    else
        yellow "  ! Metal 4 tensor-op kernels skipped (see $BUILD_DIR/muse_tensor_kernels.log)"
    fi
    xcrun -sdk macosx metallib "${airs[@]}" -o "$BUILD_DIR/muse_kernels.metallib"
    rm -f "${airs[@]}"

    clang++ -std=c++20 -O3 -fobjc-arc \
        "$ROOT/engines/muse/muse_engine.mm" \
        -o "$BUILD_DIR/muse_engine" \
        -framework Foundation -framework Metal -framework IOSurface -framework Accelerate -framework IOKit

    green "  ✓ Built $BUILD_DIR/muse_engine + muse_kernels.metallib"
}

build_qwen4() {
    cyan "[2/4] Compiling Qwen4-35B-A3B Metal shaders + C++20/ObjC++ engine..."
    local src_dir build_real
    src_dir="$(cd "$ROOT/engines/qwen4" && pwd -P)"
    build_real="$(cd "$BUILD_DIR" && pwd -P)"
    local metal_log="$BUILD_DIR/qwen4_kernels.log"
    if xcrun -sdk macosx metal -O3 -c "$ROOT/engines/qwen4/qwen4_kernels.metal" -o "$BUILD_DIR/qwen4_kernels.air" 2>"$metal_log" && \
       xcrun -sdk macosx metallib "$BUILD_DIR/qwen4_kernels.air" -o "$BUILD_DIR/qwen4_kernels.metallib" 2>>"$metal_log"; then
        rm -f "$BUILD_DIR/qwen4_kernels.air" "$metal_log"
        if [[ "$build_real" != "$src_dir" ]]; then
            rm -f "$BUILD_DIR/qwen4_kernels.metal"
        fi
    else
        rm -f "$BUILD_DIR/qwen4_kernels.air" "$BUILD_DIR/qwen4_kernels.metallib"
        echo "  ! Offline MetalToolchain unavailable (see $metal_log) — copying qwen4_kernels.metal for runtime Metal compilation"
        if [[ "$build_real" != "$src_dir" ]]; then
            cp "$ROOT/engines/qwen4/qwen4_kernels.metal" "$BUILD_DIR/qwen4_kernels.metal"
        fi
    fi

    clang++ -std=c++20 -O3 -fobjc-arc \
        "$ROOT/engines/qwen4/qwen4_engine.mm" \
        -o "$BUILD_DIR/qwen4_engine" \
        -framework Metal -framework Foundation -framework Accelerate -framework IOSurface -framework CoreML -framework IOKit

    green "  ✓ Built $BUILD_DIR/qwen4_engine + qwen4_kernels"
}

build_nemotron() {
    cyan "[3/4] Compiling Nemotron-Labs Cascade-3-30B-A3B Metal shaders + C++20/ObjC++ engine..."
    check_metal
    xcrun -sdk macosx metal -O3 -std=metal3.1 -c "$ROOT/engines/nemotron/nemotron_kernels.metal" -o "$BUILD_DIR/nemotron_kernels.air"
    xcrun -sdk macosx metallib "$BUILD_DIR/nemotron_kernels.air" -o "$BUILD_DIR/nemotron_kernels.metallib"
    rm -f "$BUILD_DIR/nemotron_kernels.air"

    clang++ -std=c++20 -O3 -DACCELERATE_NEW_LAPACK -fobjc-arc \
        "$ROOT/engines/nemotron/nemotron_engine.mm" \
        -o "$BUILD_DIR/nemotron_engine" \
        -framework Foundation -framework Metal -framework IOSurface -framework Accelerate -framework IOKit

    green "  ✓ Built $BUILD_DIR/nemotron_engine + nemotron_kernels.metallib"
}

build_hud() {
    cyan "[4/4] Compiling FrankensteinHUD.app (SwiftUI HUD + OpenAI HTTP server)..."
    local app="$BUILD_DIR/FrankensteinHUD.app"
    rm -rf "$app"
    mkdir -p "$app/Contents/MacOS" "$app/Contents/Resources"
    cp "$ROOT/hud/Info.plist" "$app/Contents/Info.plist"

    swiftc -O -parse-as-library \
        "$ROOT"/hud/Sources/*.swift \
        -o "$app/Contents/MacOS/FrankensteinHUD" \
        -framework SwiftUI -framework AppKit -framework Network -framework Foundation

    codesign --force --deep --sign - "$app" >/dev/null 2>&1 || true
    green "  ✓ Built $app"
}

case "$TARGET" in
    all)
        build_muse
        build_qwen4
        build_nemotron
        build_hud
        ;;
    muse)     build_muse ;;
    qwen4)    build_qwen4 ;;
    nemotron) build_nemotron ;;
    hud)      build_hud ;;
    *)
        red "Usage: $0 [all|muse|qwen4|nemotron|hud]"
        exit 1
        ;;
esac

green "Build complete -> $BUILD_DIR"
