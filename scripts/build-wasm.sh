#!/usr/bin/env sh
set -eu
repo=$(CDPATH= cd -- "$(dirname -- "$0")/.." && pwd)
engine="$repo/crates/mind-engine"
cargo build --locked --release --manifest-path "$engine/Cargo.toml" \
  --target wasm32-unknown-unknown --target-dir "$engine/target"
wasm-bindgen --target web --out-dir "$repo/web/src/wasm" --out-name mind_engine \
  "$engine/target/wasm32-unknown-unknown/release/mind_engine.wasm"
