#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
BASE_PYTHON="/opt/homebrew/bin/python3.14"
# A dedicated environment prevents accidental use of a Python 3.9 venv
# from a different project. Existing MLX and tokenizer packages are inherited.
if [[ -n "${PYTHON:-}" ]]; then
  PY="$PYTHON"
else
  if [[ ! -x .venv-mlx/bin/python ]]; then
    "$BASE_PYTHON" -m venv --system-site-packages .venv-mlx
  fi
  PY="$PWD/.venv-mlx/bin/python"
fi
echo "Using $PY"
"$PY" -u train.py --probe
if [[ ! -f data/data.json ]]; then
  if ! "$PY" -c 'import numpy as np; assert int(np.__version__.split(".")[0]) >= 2; import pyarrow.parquet' >/dev/null 2>&1; then
    echo "Installing compatible NumPy 2.x and PyArrow into the project environment..."
    "$PY" -m pip install --disable-pip-version-check --upgrade 'numpy>=2,<3' pyarrow
  fi
  "$PY" -c 'import numpy, pyarrow, pyarrow.parquet; print("Validated dependencies: NumPy", numpy.__version__, "| PyArrow", pyarrow.__version__)'
  "$PY" -u prepare_data.py
fi
mkdir -p run
"$PY" -u train.py "$@" 2>&1 | tee -a run/console.log
