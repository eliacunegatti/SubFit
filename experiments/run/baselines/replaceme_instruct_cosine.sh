#!/usr/bin/env bash
set -euo pipefail

source "$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/_common.sh"

"${PYTHON_BIN}" scripts/run_experiment.py experiments/config/replaceme/instruct.json --run cosine "$@"
