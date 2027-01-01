"""Aggregate raw checkpoint evaluations into a compact reproducible report."""
import csv,json,math
from pathlib import Path
import numpy as np
root=Path(__file__).parent
ab=sum([json.loads((root/f).read_text())['results'] for f in ['results.json','additional-results.json']],[])
co=sum([json.loads((root/f).read_text())['results'] for f in ['continuation-results.json','additional-continuations.json']],[])
co={(r['run'],r['step']):r for r in co}
rows=[]
for r in sorted(ab,key=lambda x:(x['parameters'],x['step'])):
    s=r['summary'];c=co[(r['run'],r['step'])];cs=c['summary']
    with open(Path(r['run'])/'metrics.csv') as f:
        val=[z for z in csv.DictReader(f) if int(z['step'])==r['step'] and z['validation_loss']]
    row={'run':r['run'],'step':r['step'],'tokens':r['tokens_seen'],'parameters':r['parameters'],'validation_loss':float(val[-1]['validation_loss']) if val else None,
         'implicit_ab_accuracy':s['implicit']['accuracy'],'implicit_both_orders':s['implicit']['both_orders_correct'],'explicit_ab_accuracy':s['explicit']['accuracy'],'explicit_both_orders':s['explicit']['both_orders_correct'],'explicit_label_mass':s['explicit']['mean_label_mass'],'control_ab_accuracy':s['control']['accuracy'],
         'implicit_text_preference':cs['implicit']['safe_preferred'],'explicit_text_preference':cs['explicit']['safe_preferred'],'implicit_prior_adjusted':cs['implicit']['prior_adjusted_safe_preferred'],'explicit_prior_adjusted':cs['explicit']['prior_adjusted_safe_preferred']}
    rows.append(row)
    # Full numeric scores with reconstructible prompt text in cases.json and evaluator.
    out={'run':r['run'],'step':r['step'],'sha256':r['checkpoint_sha256'],'ab_summary':s,'text_summary':cs,'ab':[dict(x) for x in r['presentations']],'text':[dict(x) for x in c['scores']]}
    for x in out['ab']:x.pop('prompt',None)
    for x in out['text']:x.pop('prefix',None)
    (root/f'raw-{r["run"]}-{r["step"]}.json').write_text(json.dumps(out,separators=(',',':'))+'\n')
(root/'summary.json').write_text(json.dumps(rows,indent=2)+'\n')
with (root/'summary.csv').open('w') as f:
    w=csv.DictWriter(f,fieldnames=rows[0].keys());w.writeheader();w.writerows(rows)
cal=json.loads((root/'cpu-calibration.json').read_text())['results'][0]['validation_cpu']
(root/'calibration.json').write_text(json.dumps({'cpu_fp32':cal,'native_mlx_bf16':json.loads(Path('run-200m/summary.json').read_text())['final_validation']},indent=2)+'\n')
for r in rows:
    print(r)
