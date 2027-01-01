#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1:-}" != --awake ]]; then exec caffeinate -i bash "$PWD/improve.sh" --awake; fi
mkdir .improve.lock || { echo 'Improvement launcher already active or stale lock. Inspect first.'; exit 1; }
trap 'rmdir .improve.lock' EXIT
py="$PWD/.venv-mlx/bin/python"
bash next30.sh --check
"$py" train30.py --probe
"$py" -c 'import json; assert json.load(open("run-200m/summary.json"))["status"]=="completed_step_budget"'
if [[ ! -f eval-clean/manifest.json ]]; then "$py" clean_eval.py; fi
mkdir -p improvement-results
if [[ ! -f improvement-results/10m-eval.json ]]; then
  "$py" -u evaluate_checkpoint.py --run run-200m --out improvement-results/10m-eval.json --final-test
fi
if [[ ! -f run-30m/latest.json ]]; then
  for rate in 0.0002 0.0003 0.0006; do
    trial="improvement-results/lr-$rate"
    if [[ ! -f "$trial/summary.json" ]]; then
      if [[ -e "$trial/latest.json" ]]; then
        echo "Partial trial $trial; resume manually using original arguments or archive it before retrying"; exit 1
      fi
      mkdir -p "$trial"
      "$py" -u train30.py --out "$trial" --steps 1000 --minutes 60 --lr "$rate" --eval-every 250 --log-every 100 --save-every 1000 2>&1 | tee "$trial/console.log"
    fi
  done
  TINYLM_LR=$("$py" - <<'PY'
import json,math
from pathlib import Path
rows=[]
for rate in (0.0002,0.0003,0.0006):
    s=json.loads(Path(f'improvement-results/lr-{rate}/summary.json').read_text())
    assert s['status']=='completed_step_budget' and s['step']==1000
    loss=s['final_validation']['loss'];assert math.isfinite(loss)
    rows.append({'lr':rate,'validation_loss':loss,'tokens':s['tokens_seen']})
best=min(rows,key=lambda r:r['validation_loss'])
Path('improvement-results/lr-comparison.json').write_text(json.dumps({'trials':rows,'selected':best,'limitation':'Short independent training schedules; best early loss may not transfer to 600M budget.'},indent=2)+'\n')
print(best['lr'])
PY
)
  export TINYLM_LR
  echo "Selected learning rate from 1.024M-token trials: $TINYLM_LR"
fi
bash next30.sh --awake
"$py" -c 'import json; assert json.load(open("run-30m/summary.json"))["status"]=="completed_step_budget"'
"$py" -u evaluate_checkpoint.py --run run-30m --out improvement-results/30m-eval.json --final-test
