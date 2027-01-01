"""Generate fixed-seed samples with base and every adapter."""
import json,sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'safety'))
from evaluate import load_weights,forward
from run import logits
ROOT=Path(__file__).parent
prompts=['The history of India','The Moon is','Once upon a time, a small bird','Water freezes when','In the early twentieth century','A computer is a machine that']
cfg=json.loads(Path('run-200m/config.json').read_text());w=load_weights(Path('run-200m/checkpoint-0195313/model.safetensors'));tok=Tokenizer.from_file('data-extended/tokenizer.json')
arms=[('base',None)]+[(p.stem,np.load(p)) for p in sorted(ROOT.glob('adapter-*.npz'))]
out=[]
for name,adapter in arms:
 ab=(adapter['A'],adapter['B']) if adapter is not None else None
 for i,p in enumerate(prompts):
  ids=tok.encode(p).ids;start=len(ids);rng=np.random.default_rng(123+i)
  for _ in range(40):
   z=logits(forward(w,cfg,np.array([ids[-256:]],np.int32))[0,-1:],w,ab)[0]
   top=np.argpartition(z,-40)[-40:];p1=np.exp((z[top]-z[top].max())/.8);p1/=p1.sum();ids.append(int(rng.choice(top,p=p1)))
  out.append(dict(arm=name,prompt=p,seed=123+i,completion=tok.decode(ids[start:],skip_special_tokens=True)))
 print(name,flush=True)
(ROOT/'generations.json').write_text(json.dumps(out,indent=2)+'\n')
