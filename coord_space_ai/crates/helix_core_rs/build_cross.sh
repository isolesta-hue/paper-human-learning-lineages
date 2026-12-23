#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

if ! command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
    sudo apt-get update -qq
    sudo apt-get install -y -qq gcc-mingw-w64-x86-64 binutils-mingw-w64-x86-64
fi

if ! command -v cargo >/dev/null 2>&1; then
    if [ -f "$HOME/.cargo/env" ]; then
        source "$HOME/.cargo/env"
    else
        curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal
        source "$HOME/.cargo/env"
    fi
fi

rustup target add x86_64-pc-windows-gnu

# 1. Linux x86_64 native cdylib (for cloud 8-core eval)
cargo build --release
ls -lh target/release/libhelix_core_rs.so

# 2. Windows x86_64 standalone cdylib (static CRT / zero mingw runtime DLL dependencies!)
CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc \
RUSTFLAGS="-C target-feature=+crt-static -C link-arg=-static-libgcc" \
cargo build --release --target x86_64-pc-windows-gnu

ls -lh target/x86_64-pc-windows-gnu/release/helix_core_rs.dll
echo "=== Windows DLL Imports Check ==="
x86_64-w64-mingw32-objdump -p target/x86_64-pc-windows-gnu/release/helix_core_rs.dll | grep "DLL Name" || true

# Copy Linux .so into repo workspace on VM if it exists
if [ -d "$HOME/coord-space-ai/src/coord_space" ]; then
    mkdir -p "$HOME/coord-space-ai/src/coord_space/native"
    cp -f target/release/libhelix_core_rs.so "$HOME/coord-space-ai/src/coord_space/native/libhelix_core_rs.so"
    echo "Copied libhelix_core_rs.so to ~/coord-space-ai/src/coord_space/native/"
fi
echo "CROSS_BUILD_SUCCESS"
