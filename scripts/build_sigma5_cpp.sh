#!/usr/bin/env bash
set -eo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
source /opt/ros/humble/setup.bash
bash "$TASK_ROOT/scripts/fetch_third_party.sh"
cmake -S "$TASK_ROOT/cpp_localization" -B "$TASK_ROOT/cpp_localization/build" \
  -DCMAKE_BUILD_TYPE=Release -DPython3_EXECUTABLE=/usr/bin/python3
cmake --build "$TASK_ROOT/cpp_localization/build" -j "${BUILD_JOBS:-2}"
