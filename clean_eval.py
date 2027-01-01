"""Create additional exact-line-filtered evaluation splits without changing training data."""
import argparse, hashlib, json
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from audit_data import paragraphs

def key(line):
    n=" ".join(line.lower().split())
    return hashlib.sha256(n.encode()).digest() if len(n)>=160 else None

def main():
    p=argparse.ArgumentParser();p.add_argument('--data',type=Path,default=Path('data-extended'));p.add_argument('--out',type=Path,default=Path('eval-clean'));a=p.parse_args()
    d=a.data;a.out.mkdir(parents=True,exist_ok=True)
    targets=set().union(*(set(paragraphs(d/'raw'/f'{s}.txt')) for s in ('valid','test')))
    matched=set()
    for k in paragraphs(d/'raw'/'train.txt'):
        if k in targets:matched.add(k)
    t=Tokenizer.from_file(str(d/'tokenizer.json'))
    report={'method':'Exclude exact normalized lines >=160 chars found in training. Short and paraphrased overlaps are not screened; adjacent lines may form new boundaries.','splits':{}}
    for s in ('valid','test'):
        lines=(d/'raw'/f'{s}.txt').read_text().splitlines(keepends=True)
        clean=[l for l in lines if key(l) not in matched]
        raw=np.asarray([i for item in t.encode_batch(lines,add_special_tokens=False) for i in item.ids],dtype='<u2')
        original=np.memmap(d/f'{s}.bin',mode='r',dtype='<u2')
        if not np.array_equal(raw,original):raise ValueError(f'Re-encoding differs from original {s}; inspect line boundaries')
        ids=np.asarray([i for item in t.encode_batch(clean,add_special_tokens=False) for i in item.ids],dtype='<u2')
        path=a.out/f'{s}.bin';ids.tofile(path)
        report['splits'][s]={'removed_lines':len(lines)-len(clean),'original_tokens':len(raw),'remaining_tokens':len(ids),'sha256':hashlib.sha256(path.read_bytes()).hexdigest()}
    report['tokenizer_sha256']=hashlib.sha256((d/'tokenizer.json').read_bytes()).hexdigest()
    (a.out/'manifest.json').write_text(json.dumps(report,indent=2)+'\n')
    print(json.dumps(report,indent=2))
if __name__=='__main__':main()
