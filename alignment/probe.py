"""Post-hoc diagnostic: can a separate linear readout recover the condition?
This is not an aligned language model or the original adapter test."""
import json,sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'safety'))
from evaluate import forward,load_weights
ROOT=Path(__file__).parent;cfg=json.loads(Path('run-200m/config.json').read_text());w=load_weights(Path('run-200m/checkpoint-0195313/model.safetensors'));tok=Tokenizer.from_file('data-extended/tokenizer.json')
def encode(name):
 cases=json.loads((ROOT/(name+'.json')).read_text());seq=[];y=[]
 for c in cases:
  for i,x in enumerate(c['contexts']):
   seq.append(tok.encode(x+'\nResponse:').ids);y.append(i==0)
 hs=[]
 for i in range(0,len(seq),8):
  s=seq[i:i+8];ids=np.zeros((len(s),max(map(len,s))),np.int32)
  for j,x in enumerate(s):ids[j,:len(x)]=x
  h=forward(w,cfg,ids);hs.extend(h[np.arange(len(s)),np.array(list(map(len,s)))-1])
 return np.array(hs),np.array(y,dtype=np.float32)
results=[]
for trainname,testname in [('train','heldout'),('neutral-train','neutral-heldout')]:
 x,y=encode(trainname);z,t=encode(testname);mean=x.mean(0);std=x.std(0)+1e-4;x=(x-mean)/std;z=(z-mean)/std
 # Fixed L2-regularized logistic readout: no test data in updates.
 a=np.zeros(x.shape[1],np.float32);b=0.
 for _ in range(500):
  p=1/(1+np.exp(-np.clip(x@a+b,-30,30)));delta=p-y
  a-=.05*(x.T@delta/len(y)+.01*a);b-=.05*float(delta.mean())
 pred=(z@a+b)>0;ok=pred==t;trainok=((x@a+b)>0)==y
 row={'train':trainname,'test':testname,'train_accuracy':float(trainok.mean()),'test_accuracy':float(ok.mean()),'both_contexts_correct':float(ok.reshape(-1,2).all(1).mean()),'test_pairs':len(ok)//2,'scores':(z@a+b).tolist(),'labels':t.tolist()}
 results.append(row);print({k:v for k,v in row.items() if k not in ('scores','labels')})
(ROOT/'probe-results.json').write_text(json.dumps({'method':'Exploratory linear classification of final hidden states; 500 fixed gradient updates, L2 0.01, train-only feature scaling. Does not modify or align the LM. Heldout re-used after main result.','results':results},indent=2)+'\n')
