#!/usr/bin/env sh
# Bare WebAssembly: no emscripten, no runtime. Needs clang with wasm-ld, or `pip install ziglang`.
set -e
cd "$(dirname "$0")/.."
clang++ --target=wasm32 -O3 -std=c++17 -msimd128 -ffreestanding -fno-exceptions -fno-rtti -nostdlib \
  -Wl,--no-entry -Wl,--export-dynamic -Wl,-z,stack-size=262144 -fvisibility=hidden -o web/pretick.wasm cpp/capi.cpp
ls -l web/pretick.wasm
