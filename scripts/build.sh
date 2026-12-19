#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${FRANKENSTEIN_BUILD_DIR:-$ROOT/build}"
TARGET="${1:-all}"

mkdir -p "$BUILD_DIR"

cyan()  { printf "\033[1;36m%s\033[0m\n" "$*"; }
green() { printf "\033[1;32m%s\033[0m\n" "$*"; }
red()   { printf "\033[1;31m%s\033[0m\n" "$*" >&2; }

check_metal() {
    if ! xcrun -sdk macosx --find metal >/dev/null 2>&1; then
        red "Error: Apple Metal compiler not found."
        red "Install Xcode (or Xcode Command Line Tools + Metal Toolchain: 'xcodebuild -downloadComponent MetalToolchain')."
        exit 1
    fi
}

build_muse() {
    cyan "[1/3] Compiling Muse Glimmer 1.5 Metal shaders + C++20/ObjC++ engine..."
    check_metal
    xcrun -sdk macosx metal -O3 -c "$ROOT/engines/muse/muse_kernels.metal" -o "$BUILD_DIR/muse_kernels.air"
    xcrun -sdk macosx metallib "$BUILD_DIR/muse_kernels.air" -o "$BUILD_DIR/muse_kernels.metallib"
    rm -f "$BUILD_DIR/muse_kernels.air"

    clang++ -std=c++20 -O3 -fobjc-arc \
        "$ROOT/engines/muse/muse_engine.mm" \
        -o "$BUILD_DIR/muse_engine" \
        -framework Foundation -framework Metal -framework IOSurface -framework Accelerate

    green "  ✓ Built $BUILD_DIR/muse_engine + muse_kernels.metallib"
}

build_qwen4() {
    cyan "[2/3] Compiling Qwen4-35B-A3B Metal shaders + C++20/ObjC++ engine..."
    check_metal
    xcrun -sdk macosx metal -O3 -c "$ROOT/engines/qwen4/qwen4_kernels.metal" -o "$BUILD_DIR/qwen4_kernels.air"
    xcrun -sdk macosx metallib "$BUILD_DIR/qwen4_kernels.air" -o "$BUILD_DIR/qwen4_kernels.metallib"
    rm -f "$BUILD_DIR/qwen4_kernels.air"

    clang++ -std=c++20 -O3 -fobjc-arc \
        "$ROOT/engines/qwen4/qwen4_engine.mm" \
        -o "$BUILD_DIR/qwen4_engine" \
        -framework Metal -framework Foundation -framework Accelerate -framework IOSurface -framework CoreML

    green "  ✓ Built $BUILD_DIR/qwen4_engine + qwen4_kernels.metallib"
}

build_hud() {
    cyan "[3/3] Compiling FrankensteinHUD.app (SwiftUI HUD + OpenAI HTTP server)..."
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
        build_hud
        ;;
    muse)  build_muse ;;
    qwen4) build_qwen4 ;;
    hud)   build_hud ;;
    *)
        red "Usage: $0 [all|muse|qwen4|hud]"
        exit 1
        ;;
esac

green "Build complete -> $BUILD_DIR"
