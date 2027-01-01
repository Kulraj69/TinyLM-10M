#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
py="$PWD/.venv-mlx/bin/python"
if [[ "${1:-}" == --check ]]; then
  "$py" - <<'PY'
import json,hashlib, pathlib,shutil
from tokenizers import Tokenizer
d=pathlib.Path('data-extended')
m=json.loads((d/'data.json').read_text())
assert not m.get('fixture') and Tokenizer.from_file(str(d/'tokenizer.json')).get_vocab_size()==4096
for f,h in [('tokenizer.json',m['tokenizer_sha256'])]+[(s+'.bin',m['splits'][s]['bin_sha256']) for s in ['train','valid','test']]:
    x=hashlib.sha256()
    with (d/f).open('rb') as stream:
        for b in iter(lambda:stream.read(1<<20),b''):x.update(b)
    assert x.hexdigest()==h,f
assert shutil.disk_usage('.').free>36*2**30,'Need 36 GiB free including remaining pilot checkpoints'
assert (4096+256)*512+9*(12*512**2+2*512)+512==30549504
print("Data hashes, tokenizer, parameter arithmetic and disk space verified")
PY
  exit
fi
if [[ "${1:-}" != --awake ]]; then exec caffeinate -i /bin/bash "$PWD/next30.sh" --awake; fi
mkdir .queue30.lock || { echo "Already queued, or stale lock. Check running processes."; exit 1; }
trap 'rmdir .queue30.lock' EXIT
/bin/bash next30.sh --check
"$py" train30.py --probe
echo "Waiting for completed 200M summary. Keep this Terminal open."
"$py" -u - <<'PY'
from pathlib import Path
import json,time
p=Path('run-200m/summary.json')
while not p.exists():
    if time.time()-Path('run-200m/metrics.csv').stat().st_mtime>1800:raise SystemExit('10M metrics stalled for 30 minutes. Inspect before requeueing.')
    time.sleep(30)
s=json.loads(p.read_text())
assert s['status']=='completed_step_budget' and s['tokens_seen']==200000512 and s['parameters']==9999040,'10M did not finish successfully'
PY
mkdir -p run-30m
lr="${TINYLM_LR:-0.0003}"
if [[ -f run-30m/latest.json ]]; then
  lr=$("$py" -c 'import json; print(json.load(open("run-30m/config.json"))["learning_rate"])')
fi
args=(--steps 585938 --minutes 4320 --lr "$lr" --eval-every 1000 --log-every 100 --sample-every 5000 --save-every 20000)
if [[ -f run-30m/latest.json ]]; then
  "$py" -c 'import json,sys; sys.exit(0 if json.load(open("run-30m/latest.json"))["step"]>=585938 else 1)' && { echo "Already complete"; exit 0; }
  args+=(--resume)
else
  scratch=$(mktemp -d "$PWD/probe30.XXXXXX")
  "$py" -u train30.py --out "$scratch" --steps 100 --minutes 10 --lr "$lr" --log-every 25 --eval-every 100 --save-every 100 | tee "$scratch/bench.log"
  "$py" - "$scratch" <<'PY'
import json,sys,pathlib,math
s=json.loads((pathlib.Path(sys.argv[1])/'summary.json').read_text())
assert s['step']==100 and math.isfinite(s['final_validation']['loss'])
print('Compute-only estimate in hours:',round(600000512/s['average_train_tokens_per_second']/3600,2))
PY
fi
"$py" -u train30.py "${args[@]}" 2>&1 | tee -a run-30m/console.log
