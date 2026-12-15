#!/usr/bin/env bash
set -eo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/humble/setup.bash
cmake -S "$TASK_ROOT/cpp_localization" -B "$TASK_ROOT/cpp_localization/build" \
  -DCMAKE_BUILD_TYPE=Release
cmake --build "$TASK_ROOT/cpp_localization/build" -j "${BUILD_JOBS:-2}"
