#!/usr/bin/env bash
# Fetch small_gicp at the exact commit used for the paper build (MIT license).
# Only registration_helper.cpp is compiled; Radar prior-map registration is OFF in all paper runs.
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
mkdir -p "$ROOT/third_party"
if [ ! -d "$ROOT/third_party/small_gicp/.git" ]; then
  git clone https://github.com/koide3/small_gicp.git "$ROOT/third_party/small_gicp"
fi
git -C "$ROOT/third_party/small_gicp" checkout fa0cfc983417c044b6036f71dfa448038bb9c820
