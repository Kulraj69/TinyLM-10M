"""Acquire real WikiText-103 raw text, then build a training-only byte-BPE tokenizer."""
import argparse, json, hashlib, subprocess
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer, models, trainers, pre_tokenizers, decoders

VOCAB=4096
HF='https://huggingface.co/datasets/Salesforce/wikitext/resolve/main/wikitext-103-raw-v1/'
def digest(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()
def fetch(url,p):
    tmp=p.with_suffix(p.suffix+'.part')
    subprocess.run(['/usr/bin/curl','--fail','--location','--retry','2','--connect-timeout','20','--output',str(tmp),url],check=True)
    tmp.replace(p)
def text_from_parquet(raw,limit):
    try: import pyarrow.parquet as pq
    except ImportError as e: raise RuntimeError('PyArrow could not import. Run ./run.sh to install compatible NumPy 2.x and PyArrow.') from e
    files={'train':['train-00000-of-00002.parquet','train-00001-of-00002.parquet'],'valid':['validation-00000-of-00001.parquet'],'test':['test-00000-of-00001.parquet']}
    for split,names in files.items():
        count=0
        with (raw/(split+'.txt')).open('wb') as out:
            for name in names:
                p=raw/name
                def valid_parquet(path):
                    if not path.is_file() or path.stat().st_size<8:return False
                    with path.open('rb') as f:
                        head=f.read(4);f.seek(-4,2);tail=f.read(4)
                    return head==tail==b'PAR1'
                if not valid_parquet(p):
                    print(f'Downloading {name}',flush=True)
                    fetch(HF+name,p)
                if not valid_parquet(p):raise ValueError(f'Invalid parquet download: {p}')
                print(f'Reading {name} ({p.stat().st_size:,} bytes)',flush=True)
                for batch in pq.ParquetFile(p).iter_batches(columns=['text'],batch_size=512):
                    for row in batch.column(0).to_pylist():
                        line=((row or '').rstrip('\n')+'\n').encode('utf8')
                        if split=='train' and count+len(line)>limit:break
                        out.write(line);count+=len(line)
                    else:continue
                    break
                else:continue
                break

def prepare(out,local_text=None,limit_mb=64,fixture=False):
    out.mkdir(parents=True,exist_ok=True); raw=out/'raw';raw.mkdir(exist_ok=True)
    limit=limit_mb*1024*1024
    if local_text:
        source='local text fixture' if fixture else 'user-supplied text'
        for split in ['train','valid','test']:
            p=Path(local_text)/(split+'.txt')
            if not p.is_file():raise FileNotFoundError(p)
            (raw/(split+'.txt')).write_bytes(p.read_bytes())
    else:
        source='WikiText-103 raw v1, official split, training prefix only'
        text_from_parquet(raw,limit)
    tok=Tokenizer(models.BPE(unk_token='<unk>'))
    tok.pre_tokenizer=pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder=decoders.ByteLevel()
    tr=trainers.BpeTrainer(vocab_size=VOCAB,min_frequency=2,special_tokens=['<unk>','<eos>'],initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),show_progress=True)
    def lines(file):
        with file.open(encoding='utf8') as f:
            for x in f:yield x
    print('Training 4,096-token byte-level BPE on training split only...',flush=True)
    tok.train_from_iterator(lines(raw/'train.txt'),trainer=tr)
    tok.save(str(out/'tokenizer.json'))
    meta={'source':source,'dataset_url':HF if not local_text else None,'dataset_card':'https://huggingface.co/datasets/Salesforce/wikitext' if not local_text else None,'vocab_size':tok.get_vocab_size(),'fixture':fixture,'splits':{}}
    for split in ['train','valid','test']:
        print(f'Encoding {split} corpus...',flush=True)
        p=raw/(split+'.txt'); target=out/(split+'.bin')
        with target.open('wb') as f:
            batch=[]
            def flush():
                for e in tok.encode_batch(batch,add_special_tokens=False):np.asarray(e.ids,dtype='<u2').tofile(f)
            for x in lines(p):
                batch.append(x)
                if len(batch)>=256:flush();batch=[]
            if batch:flush()
        n=target.stat().st_size//2
        if n<512:raise ValueError(f'Split {split} too small: {n} tokens')
        meta['splits'][split]={'text_bytes':p.stat().st_size,'tokens':n,'sha256':digest(p),'bin_sha256':digest(target)}
    meta['tokenizer_sha256']=digest(out/'tokenizer.json')
    tmp=out/'data.json.tmp';tmp.write_text(json.dumps(meta,indent=2)+'\n');tmp.replace(out/'data.json');print(json.dumps(meta,indent=2),flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--out',type=Path,default=Path('data'));p.add_argument('--local-text',type=Path);p.add_argument('--limit-mb',type=int,default=64);p.add_argument('--fixture',action='store_true');a=p.parse_args();prepare(a.out,a.local_text,a.limit_mb,a.fixture)
