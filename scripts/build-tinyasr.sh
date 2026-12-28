#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")/.."
crate="$PWD/native/tinyasr-runner"
source="$crate/upstream"
revision=39021c5372df3d311c9968583c60331e03ab097b

if [ ! -e "$source/.git" ]; then
    git init -q "$source"
    git -C "$source" remote add origin https://github.com/dkaraush/tinyasr.git
    git -C "$source" sparse-checkout set src
fi
if [ "$(git -C "$source" rev-parse --verify HEAD 2>/dev/null || true)" != "$revision" ]; then
    git -C "$source" fetch --depth=1 --filter=blob:none origin "$revision"
    git -C "$source" checkout --detach "$revision"
fi

export MACOSX_DEPLOYMENT_TARGET="${MACOSX_DEPLOYMENT_TARGET:-14.0}"
"${CARGO:-cargo}" build --release --locked --manifest-path "$crate/Cargo.toml" --target-dir "$PWD/build/tinyasr"
