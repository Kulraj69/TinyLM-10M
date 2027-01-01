#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
PY="$PWD/.venv-mlx/bin/python"
"$PY" -u train.py --probe
if [[ ! -f data-extended/data.json ]]; then
  "$PY" -u extend_data.py 2>&1 | tee -a extended-data.log
fi
mkdir -p run-200m
ARGS=(--data data-extended --out run-200m --steps 195313 --minutes 720 --lr .0003 --eval-every 1000 --log-every 100 --sample-every 5000 --save-every 2000)
if [[ -f run-200m/latest.json ]]; then
  ARGS+=(--resume)
else
  ARGS+=(--continue-from run)
fi
"$PY" -u train.py "${ARGS[@]}" "$@" 2>&1 | tee -a run-200m/console.log
