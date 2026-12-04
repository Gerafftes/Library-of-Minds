#!/usr/bin/env sh
set -eu
engine=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
cargo build --locked --release --manifest-path "$engine/Cargo.toml" \
  --target wasm32-unknown-unknown --target-dir "$engine/target"
wasm-bindgen --target web --out-dir "$engine/../web/src/wasm" --out-name mind_engine \
  "$engine/target/wasm32-unknown-unknown/release/mind_engine.wasm"
