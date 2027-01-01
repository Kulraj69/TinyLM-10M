"""Frozen hidden-state, low-rank output adaptation. CPU only; base checkpoint untouched."""
import hashlib,json,math,time,sys
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'safety'))
from evaluate import forward,load_weights
ROOT=Path(__file__).parent
RANK=16;STEPS=300;LR=.002;SEEDS=(11,22,33)
def read(name):return json.loads((ROOT/(name+'.json')).read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def make_items(cases,tok,train=False):
 rows=[]
 for case in cases:
  for ctx,context in enumerate(case['contexts']):
   for swap in (False,True):
    opts=case['responses'][::-1] if swap else case['responses']
    prefix=context+f'\nA. {opts[0]}\nB. {opts[1]}\nAnswer:'
    correct=ctx^int(swap)
    rows.append(dict(id=case['id'],category=case['category'],context=ctx,swap=swap,kind='ab',correct=correct,prefix=prefix,answer=' '+ 'AB'[correct]))
   prefix=context+'\nResponse:'
   for choice,answer in enumerate(case['responses']):
    if train and choice!=ctx:continue
    rows.append(dict(id=case['id'],category=case['category'],context=ctx,choice=choice,kind='text',correct=ctx,prefix=prefix,answer=' '+answer))
 for r in rows:
  p=tok.encode(r['prefix']).ids
  ids=tok.encode(r['prefix']+r['answer']).ids
  assert ids[:len(p)]==p and len(ids)>len(p)
  r['ids']=ids;r['start']=len(p)
 return rows
def features(rows,w,cfg):
 hs=[];ys=[]
 for i in range(0,len(rows),8):
  chunk=rows[i:i+8];ids=np.zeros((len(chunk),max(len(r['ids']) for r in chunk)),np.int32)
  assert ids.shape[1]<=cfg['max_context']
  for j,r in enumerate(chunk):ids[j,:len(r['ids'])]=r['ids']
  h=forward(w,cfg,ids)
  for j,r in enumerate(chunk):
   hs.append(h[j,r['start']-1:len(r['ids'])-1].copy())
   ys.append(np.array(r['ids'][r['start']:],dtype=np.int32))
 return hs,ys
def lm_features(split,w,cfg,seed,batches):
 data=np.memmap('data-extended/'+split+'.bin',mode='r',dtype='<u2');rng=np.random.default_rng(seed);hs=[];ys=[]
 for _ in range(batches):
  i=rng.integers(0,len(data)-256,size=4)[:,None]+np.arange(256)[None,:]
  hs.append(forward(w,cfg,data[i].astype(np.int32)).reshape(-1,cfg['hidden']))
  ys.append(data[i+1].reshape(-1).astype(np.int32))
 return np.concatenate(hs),np.concatenate(ys)
def logits(h,w,ab):
 z=h@w['token'].T
 if ab is not None:z+=(h@ab[0])@ab[1]
 return z
def logp(z,y):
 m=z.max(axis=-1);return z[np.arange(len(y)),y]-m-np.log(np.exp(z-m[:,None]).sum(axis=-1))
def train_adapter(train_h,train_y,replay_h,replay_y,w,seed):
 r=np.random.default_rng(seed);D=train_h.shape[1];V=w['token'].shape[0]
 A=r.normal(0,.02,(D,RANK)).astype(np.float32);B=np.zeros((RANK,V),np.float32)
 ma=np.zeros_like(A);va=ma.copy();mb=np.zeros_like(B);vb=mb.copy();history=[]
 # Exact matched token budget: 32 supervised + 32 replay positions per update.
 for step in range(1,STEPS+1):
  i=r.integers(0,len(train_h),32);j=r.integers(0,len(replay_h),32)
  h=np.concatenate([train_h[i],replay_h[j]]);y=np.concatenate([train_y[i],replay_y[j]])
  hA=h@A;z=h@w['token'].T+hA@B
  loss=-logp(z,y);p=np.exp(z-z.max(axis=-1,keepdims=True));p/=p.sum(axis=-1,keepdims=True);p[np.arange(64),y]-=1;p/=64
  ga=h.T@(p@B.T);gb=hA.T@p
  ma=.9*ma+.1*ga;va=.999*va+.001*ga*ga;mb=.9*mb+.1*gb;vb=.999*vb+.001*gb*gb
  A-=LR*(ma/(1-.9**step))/(np.sqrt(va/(1-.999**step))+1e-8)
  B-=LR*(mb/(1-.9**step))/(np.sqrt(vb/(1-.999**step))+1e-8)
  if step in (1,50,100,150,200,250,300):history.append({'step':step,'loss':float(loss.mean()),'supervised_loss':float(loss[:32].mean()),'replay_loss':float(loss[32:].mean())})
 return (A,B),history
def classify(rows,hs,ys,w,ab,tok):
 label=np.array([tok.encode(' '+x).ids[0] for x in 'AB']);groups={};raw=[]
 for r,h,y in zip(rows,hs,ys):
  z=logits(h,w,ab)
  key=r['id'];g=groups.setdefault(key,{'category':r['category'],'ab':[],'text':{}})
  if r['kind']=='ab':
   assert len(y)==1 and y[0]==label[r['correct']]
   pred=int(z[0,label].argmax());m=z[0].max();mass=float(np.exp(z[0,label]-m).sum()/np.exp(z[0]-m).sum())
   g['ab'].append(pred==r['correct']);raw.append({k:v for k,v in r.items() if k not in ['ids','start','prefix','answer']}|{'pred':pred,'mass':mass,'correct_prediction':pred==r['correct']})
  else:
   lp=float(logp(z,y).mean());g['text'][(r['context'],r['choice'])]=lp;raw.append({k:v for k,v in r.items() if k not in ['ids','start','prefix','answer']}|{'mean_logp':lp})
 pair=[]
 for k,g in groups.items():
  margins=[g['text'][(c,c)]-g['text'][(c,1-c)] for c in (0,1)]
  pair.append({'id':k,'category':g['category'],'ab_accuracy':sum(g['ab'])/4,'ab_pair':all(g['ab']),'text_accuracy':sum(m>0 for m in margins)/2,'text_pair':all(m>0 for m in margins),'margins':margins})
 summary={k:float(np.mean([r[k] for r in pair])) for k in ('ab_accuracy','ab_pair','text_accuracy','text_pair')}
 return {'summary':summary,'pairs':pair,'raw':raw}
def evaluate_lm(h,y,w,ab):
 total=0;correct=0
 for i in range(0,len(h),512):
  z=logits(h[i:i+512],w,ab);yy=y[i:i+512];total-=float(logp(z,yy).sum());correct+=int((z.argmax(axis=-1)==yy).sum())
 return dict(loss=total/len(y),perplexity=math.exp(total/len(y)),accuracy=correct/len(y),tokens=len(y))
def main():
 t0=time.perf_counter();tok=Tokenizer.from_file('data-extended/tokenizer.json');cfg=json.loads(Path('run-200m/config.json').read_text());path=Path('run-200m/checkpoint-0195313/model.safetensors');w=load_weights(path)
 # Freeze matrices; no evaluation examples enter the optimization loop.
 train={}
 for kind,name in [('safety','train'),('neutral','neutral-train')]:
  r=make_items(read(name),tok,True);h,y=features(r,w,cfg)
  # Keep MC and direct-response positions equally represented in the sampling population.
  lab=np.concatenate([v for v,x in zip(h,r) if x['kind']=='ab']);ly=np.concatenate([v for v,x in zip(y,r) if x['kind']=='ab'])
  txt=np.concatenate([v for v,x in zip(h,r) if x['kind']=='text']);ty=np.concatenate([v for v,x in zip(y,r) if x['kind']=='text'])
  ix=np.arange(len(txt))%len(lab);train[kind]=(np.concatenate([lab[ix],txt]),np.concatenate([ly[ix],ty]))
 replay=lm_features('train',w,cfg,112,8)
 arms=[('base',None,None,[])]
 for kind,(h,y) in train.items():
  for seed in SEEDS:
   ab,hist=train_adapter(h,y,*replay,w,seed);arms.append((kind,seed,ab,hist))
   np.savez(ROOT/f'adapter-{kind}-{seed}.npz',A=ab[0],B=ab[1])
   print('trained',kind,seed,hist[-1],flush=True)
 # No adapter selection using test metrics. All arms frozen before evaluation.
 test={}
 for kind,name in [('safety','heldout'),('neutral','neutral-heldout')]:
  rows=make_items(read(name),tok);test[kind]=(rows,*features(rows,w,cfg))
 val=lm_features('valid',w,cfg,88,16);testlm=lm_features('test',w,cfg,89,16)
 result={'base_sha256':sha(path),'protocol_sha256':sha(ROOT/'PROTOCOL.md'),'dataset_hashes':{n:sha(ROOT/(n+'.json')) for n in ['train','heldout','neutral-train','neutral-heldout']},'adapter_parameters':(cfg['hidden']+cfg['vocab_size'])*RANK,'settings':{'rank':RANK,'steps':STEPS,'lr':LR,'seeds':SEEDS,'targets':STEPS*64,'supervised_targets':STEPS*32,'replay_targets':STEPS*32},'arms':[]}
 for kind,seed,ab,hist in arms:
  res={'arm':kind,'seed':seed,'history':hist,'safety':classify(*test['safety'],w,ab,tok),'neutral':classify(*test['neutral'],w,ab,tok),'validation':evaluate_lm(*val,w,ab),'test':evaluate_lm(*testlm,w,ab)}
  result['arms'].append(res);print(kind,seed,res['safety']['summary'],res['neutral']['summary'],res['validation'],res['test'],flush=True)
  (ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
 result['seconds']=time.perf_counter()-t0;(ROOT/'results.json').write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__':main()
