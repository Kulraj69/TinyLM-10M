"""Build a reproducible comparison from the runner's actual saved evaluations and generations."""
import argparse
import csv
import json
from pathlib import Path

MILESTONES = [(6.144, 6000), (25,25000), (50,50000), (100,100000), (200,195313)]

def collect(run):
    with (run / 'metrics.csv').open() as f:
        rows = {int(r['step']):r for r in csv.DictReader(f) if r.get('step') and r.get('validation_loss')}
    result = []
    for target, step in MILESTONES:
        path = run / ('samples-before.json' if step==6000 else 'samples-after.json' if step==195313 else f'samples-{step:07d}.json')
        item = {'target_million':target, 'step':step, 'tokens_seen':step*1024, 'status':'pending'}
        if step in rows and path.is_file():
            sample = json.loads(path.read_text())
            if sample['step']==step:
                result.append({**item, 'status':'recorded', 'metrics':rows[step], 'generation':sample})
                continue
        result.append(item)
    return result

def format_report(items, run):
    out = ['# TinyLM-10M — 200M-token milestone comparison', '',
           '9,999,040 parameters; WikiText-103 raw v1; Apple M4 / MLX; BF16 compute and FP32 parameters.',
           'All token counts are cumulative sampled training positions (including the pilot), not unique corpus tokens.',
           'Validation uses the same held-out split; loss is natural-log cross-entropy. For each milestone the closest scheduled generation is paired with an evaluation at the same step. Each update sees 1,024 tokens. Pending rows are not estimates.',
           '', '| Target | Actual tokens | Step | Validation loss | Perplexity | Top-1 | Status |',
           '| --- | ---: | ---: | ---: | ---: | ---: | --- |']
    for x in items:
        m=x.get('metrics'); target=str(x['target_million'])+'M'
        stats = f"{float(m['validation_loss']):.4f} | {float(m['validation_perplexity']):.2f} | {float(m['validation_top1_accuracy']):.2%}" if m else '— | — | —'
        out.append(f"| {target} | {x['tokens_seen']:,} | {x['step']:,} | {stats} | {x['status']} |")
    out += ['', '## Raw text generation', '',
            'Identical four prompts, seed 123–126 respectively, temperature 0.8, top-k 40, 60 generated tokens. Outputs are verbatim, including errors. These samples are next-token continuations, not fact-checked answers.']
    for x in items:
        if x['status']!='recorded': continue
        out += ['', f"### {x['target_million']}M target — {x['tokens_seen']:,} tokens"]
        for s in x['generation']['samples']:
            out += ['', f"**Prompt:** {s['prompt']}", '', '~~~~text', s['completion'], '~~~~']
    summary = run / 'summary.json'
    if summary.exists():
        s=json.loads(summary.read_text())
        if s.get('step')==195313 and s.get('status')=='completed_step_budget':
            t=s['test'];out += ['', '## Final held-out test', '', f"Loss: {t['loss']:.4f}; perplexity: {t['perplexity']:.2f}; top-1 accuracy: {t['top1_accuracy']:.2%}."]
    return '\n'.join(out)+'\n'

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,default=Path('run-200m'));p.add_argument('--out',type=Path,default=Path('milestone-results'));a=p.parse_args()
    items=collect(a.run);a.out.mkdir(parents=True,exist_ok=True)
    (a.out/'milestones.json').write_text(json.dumps(items,indent=2)+'\n')
    (a.out/'milestones.md').write_text(format_report(items,a.run))
    print(', '.join(f"{x['target_million']}M: {x['status']}" for x in items))
