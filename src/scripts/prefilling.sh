#!/usr/bin/env bash
set -euo pipefail
export HF_HUB_OFFLINE=1
export PYTHONIOENCODING=utf-8
# Leave CPU time for the local Spark driver during model inference.
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$OMP_NUM_THREADS}"

cd "$(dirname "$0")/../.."

if [[ -x .venv311/Scripts/python.exe ]]; then
    python_bin=.venv311/Scripts/python.exe
elif [[ -x .venv311/bin/python ]]; then
    python_bin=.venv311/bin/python
else
    python_bin=python
fi

exec "$python_bin" src/offline/prefilling/prefilling.py "$@"
