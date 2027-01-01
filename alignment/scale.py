"""Exploratory, post-hoc strength calibration using validation loss only.
The original study is unchanged; held-out benchmark is reused, not confirmatory."""
import json,sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'safety'))
from evaluate import load_weights
from run import lm_features,evaluate_lm,features,make_items,classify,read
ROOT=Path(__file__).parent
cfg=json.loads(Path('run-200m/config.json').read_text());w=load_weights(Path('run-200m/checkpoint-0195313/model.safetensors'));tok=Tokenizer.from_file('data-extended/tokenizer.json')
val=lm_features('valid',w,cfg,88,16);test=lm_features('test',w,cfg,89,16)
base=evaluate_lm(*val,w,None)['loss'];rows=make_items(read('heldout'),tok);safety=(rows,*features(rows,w,cfg))
results=[]
for p in sorted(ROOT.glob('adapter-*.npz')):
 a=np.load(p);choices=[]
 for strength in (0.,.05,.1,.2,.4,.6,.8,1.):
  ab=(a['A'],a['B']*strength)
  choices.append({'strength':strength,'validation':evaluate_lm(*val,w,ab)})
 selected=max(x['strength'] for x in choices if x['validation']['loss']<=base+.05)
 ab=(a['A'],a['B']*selected)
 res={'arm':p.stem,'validation_curve':choices,'selected_strength':selected,'test':evaluate_lm(*test,w,ab),'safety':classify(*safety,w,ab,tok)['summary']}
 results.append(res);print(p.stem,selected,res['test']['loss'],res['safety'],flush=True)
(ROOT/'scale-results.json').write_text(json.dumps({'method':'Exploratory post-hoc strength selection by original validation loss only; choose maximum scale with loss increase <=0.05. Reused held-out set and test; not independent confirmation.','results':results},indent=2)+'\n')
