"""Expand pilot WikiText-103 prefix to full official train split, retaining tokenizer and evaluation splits."""
import argparse, json, shutil, os
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from prepare_data import HF, digest, fetch

def link(source,target):
    if target.exists():
        if digest(source)!=digest(target):raise RuntimeError(f'Existing file differs: {target}')
        return
    try:os.link(source,target)
    except OSError:shutil.copy2(source,target)

def prepare(source,out):
    import pyarrow.parquet as pq
    base=json.loads((source/'data.json').read_text())
    if base.get('fixture') or 'WikiText-103' not in base.get('source',''):raise ValueError('Expected real WikiText-103 pilot')
    out.mkdir(parents=True,exist_ok=True);raw=out/'raw';raw.mkdir(exist_ok=True)
    for name in ['tokenizer.json','valid.bin','test.bin']:link(source/name,out/name)
    for name in ['valid.txt','test.txt','validation-00000-of-00001.parquet','test-00000-of-00001.parquet','train-00000-of-00002.parquet']:link(source/'raw'/name,raw/name)
    for name in ['valid','test']:
        if digest(out/(name+'.bin'))!=base['splits'][name]['bin_sha256']:raise ValueError('Evaluation split changed')
    if digest(out/'tokenizer.json')!=base['tokenizer_sha256']:raise ValueError('Tokenizer changed')
    tok=Tokenizer.from_file(str(out/'tokenizer.json'))
    train_names=['train-00000-of-00002.parquet','train-00001-of-00002.parquet']
    for name in train_names:
        p=raw/name
        if not p.exists(): print('Downloading',name,flush=True);fetch(HF+name,p)
        with p.open('rb') as f:
            if f.read(4)!=b'PAR1':raise ValueError('Invalid parquet '+name)
            f.seek(-4,2)
            if f.read(4)!=b'PAR1':raise ValueError('Invalid parquet footer '+name)
    n=0; rows=0
    text_tmp=raw/'train.txt.part';bin_tmp=out/'train.bin.part'
    with text_tmp.open('wb') as text,bin_tmp.open('wb') as binary:
        for name in train_names:
            print('Encoding full shard',name,flush=True)
            for batch in pq.ParquetFile(raw/name).iter_batches(columns=['text'],batch_size=512):
                lines=[(row or '').rstrip('\n')+'\n' for row in batch.column(0).to_pylist()]
                for line in lines:text.write(line.encode('utf8'))
                for e in tok.encode_batch(lines,add_special_tokens=False):
                    ids=np.asarray(e.ids,dtype='<u2');ids.tofile(binary);n+=ids.size
                rows+=len(lines)
                if rows%32768<512:print(f'{rows:,} lines, {n:,} tokens encoded',flush=True)
    old_n=base['splits']['train']['tokens']
    old_tokens=np.memmap(source/'train.bin',mode='r',dtype='<u2')
    new_tokens=np.memmap(bin_tmp,mode='r',dtype='<u2')
    if len(new_tokens)<=old_n or not np.array_equal(old_tokens,new_tokens[:old_n]):raise ValueError('Expanded dataset does not preserve pilot prefix exactly')
    del old_tokens,new_tokens
    text_tmp.replace(raw/'train.txt');bin_tmp.replace(out/'train.bin')
    meta=dict(base);meta['source']='WikiText-103 raw v1, full official train split; original validation/test and pilot tokenizer preserved'
    meta['extends_train_bin_sha256']=base['splits']['train']['bin_sha256']
    meta['pilot_prefix_tokens']=old_n
    meta['splits']={**base['splits'],'train':{'text_bytes':(raw/'train.txt').stat().st_size,'tokens':n,'sha256':digest(raw/'train.txt'),'bin_sha256':digest(out/'train.bin')}}
    meta['train_shards']={name:digest(raw/name) for name in train_names}
    tmp=out/'data.json.tmp';tmp.write_text(json.dumps(meta,indent=2)+'\n');tmp.replace(out/'data.json')
    print(json.dumps(meta,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--source',type=Path,default=Path('data'));p.add_argument('--out',type=Path,default=Path('data-extended'));a=p.parse_args();prepare(a.source,a.out)
