"""Run offline on the actual training corpus; no model or GPU required."""
import argparse, collections, csv, hashlib, json, math, re
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

def paragraphs(path):
    with path.open(encoding="utf8") as f:
        for line in f:
            line=" ".join(line.lower().split())
            if len(line)>=160:
                yield hashlib.sha256(line.encode()).digest()

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--data',type=Path,default=Path('data-extended'))
    p.add_argument('--run',type=Path,default=Path('run-200m'))
    p.add_argument('--out',type=Path,default=Path('audit-results.json'))
    a=p.parse_args();d=a.data
    t=Tokenizer.from_file(str(d/'tokenizer.json'));v=t.get_vocab_size()
    split={s:np.memmap(d/f'{s}.bin',mode='r',dtype='<u2') for s in ('train','valid','test')}
    report={'vocab_size':v,'splits':{},'method':'Exact normalized lines >=160 characters; duplicate counts concern line occurrences. Does not detect paraphrase or shorter overlap.'}
    held={s:collections.Counter(paragraphs(d/'raw'/f'{s}.txt')) for s in ('valid','test')}
    matched=set(); wanted=set.union(*(set(h) for h in held.values()))
    for key in paragraphs(d/'raw'/'train.txt'):
        if key in wanted:matched.add(key)
    for s,x in split.items():
        freq=np.zeros(v,np.int64)
        for i in range(0,len(x),1_000_000):freq+=np.bincount(x[i:i+1_000_000],minlength=v)
        unk=t.token_to_id('<unk>')
        entry={'tokens':len(x),'used_vocabulary':int((freq>0).sum()),'unknown_tokens':int(freq[unk]) if unk is not None else None}
        if s in held:
            h=held[s];entry.update(long_lines=sum(h.values()),unique_long_lines=len(h),exact_train_overlap_lines=sum(n for k,n in h.items() if k in matched),exact_train_overlap_unique=len(set(h)&matched))
        report['splits'][s]=entry
    report['tokenizer_examples']=[{'text':s,'pieces':t.encode(s).tokens} for s in ['The Moon is bright','Once upon a time','A computer learns from data.','4 @-@ 5','Hello, world!']]
    # A simple language-model baseline, conditioned on just the immediately preceding token.
    counts=np.zeros((v,v),dtype=np.int32)
    x=split['train']
    for i in range(0,len(x)-1,1_000_000):
        size=min(1_000_000,len(x)-1-i)
        np.add.at(counts,(x[i:i+size],x[i+1:i+size+1]),1)
    total=counts.sum(axis=1); winner=counts.argmax(axis=1)
    r=np.random.default_rng(88);n=0;loss=0.;ok=0
    for _ in range(16):
        idx=r.integers(0,len(split['valid'])-256,size=4)[:,None]+np.arange(256)[None,:]
        left=split['valid'][idx];right=split['valid'][idx+1]
        loss+=float(-np.log((counts[left,right].astype(float)+1)/(total[left]+v)).sum())
        ok+=int((winner[left]==right).sum());n+=right.size
    report['bigram_validation']={'smoothing':'add-one','eval_tokens':n,'loss':loss/n,'perplexity':math.exp(loss/n),'top1_accuracy':ok/n}
    report['generations']=[]
    for path in sorted(a.run.glob('samples-*.json')):
        j=json.loads(path.read_text())
        entries=[]
        for sample in j['samples']:
            w=re.findall(r"\w+",sample['completion'].lower())
            grams=list(zip(w,w[1:],w[2:]))
            entries.append({'prompt':sample['prompt'],'words':len(w),'distinct_word_fraction':len(set(w))/len(w) if w else None,'repeated_trigram_fraction':(len(grams)-len(set(grams)))/len(grams) if grams else None})
        report['generations'].append({'step':j['step'],'samples':entries})
    a.out.write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps({k:v for k,v in report.items() if k!='generations'},indent=2))
if __name__=='__main__':main()
