#!/usr/bin/env bash
set -eo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$TASK_ROOT"
export OPENBLAS_NUM_THREADS=1
exec python3 scripts/run_7e_paper_suite.py "${1:-outputs/7e_paper_suite_v1/protocol_v1.json}"
