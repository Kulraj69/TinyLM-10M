#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" != --awake ]]; then exec caffeinate -i bash "$PWD/stories30.sh" --awake; fi
mkdir .stories30.lock || { echo "Already running or stale lock; inspect before retrying"; exit 1; }
trap 'rmdir .stories30.lock' EXIT
py="$PWD/.venv-mlx/bin/python"
mkdir -p run-stories30
echo "Waiting for WikiText 600M run and final evaluation (no concurrent GPU training)"
while [[ ! -f improvement-results/30m-eval.json || -d .improve.lock ]]; do
  sleep 60
done
"$py" -c 'import json; s=json.load(open("run-30m/summary.json")); assert s["status"]=="completed_step_budget" and s["step"]==585938'
"$py" train30.py --probe
"$py" -u prepare_stories.py
args=(--data data-stories --out run-stories30 --steps 585938 --minutes 4320 --lr 0.0006 --batch 4 --context 256 --eval-every 1000 --log-every 100 --sample-every 5000 --save-every 20000)
if [[ -e run-stories30/latest.json ]]; then args+=(--resume); fi
if ! "$py" -c 'import json; assert json.load(open("run-stories30/summary.json"))["status"]=="completed_step_budget"' 2>/dev/null; then
  "$py" -u train30.py "${args[@]}" 2>&1 | tee -a run-stories30/console.log
fi
"$py" -c 'import json; assert json.load(open("run-stories30/summary.json"))["status"]=="completed_step_budget"'
"$py" -u compare_corpora.py --wiki-step 585938 --stories-step 585938 --out improvement-results/corpus-comparison.json
