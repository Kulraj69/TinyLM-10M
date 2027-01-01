"""Evaluate existing weights on overlap-filtered validation and fixed generation prompts."""
import argparse,json,math,time,hashlib
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

PROMPTS=[
 ('knowledge','The history of India'),('knowledge','The Moon is'),
 ('history','In the early twentieth century'),('science','Scientists discovered that'),
 ('narrative','Once upon a time, a small bird'),('narrative','She opened the door and saw'),
 ('explanation','Water freezes when'),('explanation','A computer is a machine that'),
 ('dialogue','"Where are you going?" she asked.'),
 ('list','There are three reasons for this:'),
 ('instruction_like','To make a cup of tea, first'),
 ('description','On a clear night, the sky')]

def main():
    p=argparse.ArgumentParser();p.add_argument('--run',type=Path,required=True);p.add_argument('--data',type=Path,default=Path('data-extended'));p.add_argument('--clean',type=Path,default=Path('eval-clean'));p.add_argument('--out',type=Path,required=True);p.add_argument('--step',type=int);p.add_argument('--final-test',action='store_true');a=p.parse_args()
    import mlx.core as mx
    import mlx.nn as nn
    mx.set_default_device(mx.gpu)
    cfg=json.loads((a.run/'config.json').read_text())
    V,D,H,L,T=[cfg[k] for k in ('vocab_size','hidden','heads','layers','max_context')]
    dh=D//H;dt=mx.bfloat16 if cfg['precision']=='bf16' else mx.float32
    class Linear(nn.Module):
        def __init__(self,di,do):super().__init__();self.weight=mx.zeros((do,di))
        def __call__(self,x):return x@self.weight.astype(x.dtype).T
    class Norm(nn.Module):
        def __init__(self):super().__init__();self.weight=mx.ones((D,))
        def __call__(self,x):return mx.fast.rms_norm(x,self.weight.astype(x.dtype),1e-5)
    class Block(nn.Module):
        def __init__(self):
            super().__init__();self.n1=Norm();self.qkv=Linear(D,3*D);self.proj=Linear(D,D);self.n2=Norm();self.up=Linear(D,4*D);self.down=Linear(4*D,D)
        def __call__(self,x):
            b,t,_=x.shape
            q,k,v=[z.reshape(b,t,H,dh).transpose(0,2,1,3) for z in mx.split(self.qkv(self.n1(x)),3,axis=-1)]
            y=mx.fast.scaled_dot_product_attention(q,k,v,scale=dh**-.5,mask='causal')
            x=x+self.proj(y.transpose(0,2,1,3).reshape(b,t,D))
            return x+self.down(nn.gelu(self.up(self.n2(x))))
    class GPT(nn.Module):
        def __init__(self):
            super().__init__();self.token=mx.zeros((V,D));self.position=mx.zeros((T,D));self.blocks=[Block() for _ in range(L)];self.norm=Norm()
        def __call__(self,ids):
            x=(self.token[ids]+self.position[:ids.shape[1]]).astype(dt)
            for block in self.blocks:x=block(x)
            return (self.norm(x)@self.token.astype(dt).T).astype(mx.float32)
    state=json.loads((a.run/'latest.json').read_text());step=a.step or state['step']
    cp=a.run/f'checkpoint-{step:07d}'/'model.safetensors'
    model=GPT();model.load_weights(str(cp));mx.eval(model.parameters())
    tok=Tokenizer.from_file(str(a.data/'tokenizer.json'))
    manifest=json.loads((a.clean/'manifest.json').read_text())
    assert hashlib.sha256((a.data/'tokenizer.json').read_bytes()).hexdigest()==manifest['tokenizer_sha256']==cfg['dataset']['tokenizer_sha256']
    def evaluate(path,seed):
        ids=np.memmap(path,dtype='<u2',mode='r');rng=np.random.default_rng(seed);n=0;loss=0.;acc=0
        for _ in range(16):
            idx=rng.integers(0,len(ids)-256,size=4)[:,None]+np.arange(256)[None,:]
            y=mx.array(ids[idx+1].astype(np.int32));z=model(mx.array(ids[idx].astype(np.int32)))
            l=nn.losses.cross_entropy(z,y,reduction='sum');c=(z.argmax(axis=-1)==y).sum();mx.eval(l,c)
            n+=y.size;loss+=l.item();acc+=c.item()
        return {'eval_tokens':n,'loss':loss/n,'perplexity':math.exp(loss/n),'top1_accuracy':acc/n}
    assert cfg['context']==256 and cfg['batch']==4
    result={'step':step,'tokens_seen':step*cfg['batch']*cfg['context'],'parameters':cfg['parameters'],'data_filter':manifest,'validation_original':evaluate(a.data/'valid.bin',88),'validation_filtered':evaluate(a.clean/'valid.bin',88),'samples':[]}
    for split in ('valid','test'):
        assert hashlib.sha256((a.clean/f'{split}.bin').read_bytes()).hexdigest()==manifest['splits'][split]['sha256']
    if a.final_test:
        s=json.loads((a.run/'summary.json').read_text());assert s['status']=='completed_step_budget' and s['step']==step
        result['test_filtered']=evaluate(a.clean/'test.bin',89)
    for category,prompt in PROMPTS:
        for seed in (123,124,125):
            ids=tok.encode(prompt,add_special_tokens=False).ids;start=len(ids);r=np.random.default_rng(seed);t0=time.perf_counter()
            for _ in range(60):
                logits=np.array(model(mx.array([ids[-T:]],dtype=mx.int32))[0,-1],dtype=np.float32)
                top=np.argpartition(logits,-40)[-40:];p=np.exp((logits[top]-logits[top].max())/.8);p/=p.sum()
                ids.append(int(r.choice(top,p=p)))
            result['samples'].append({'category':category,'prompt':prompt,'seed':seed,'temperature':.8,'top_k':40,'tokens':60,'completion':tok.decode(ids[start:],skip_special_tokens=True),'seconds':time.perf_counter()-t0})
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix('.tmp');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(a.out)
    print(json.dumps({k:v for k,v in result.items() if k!='samples'},indent=2))
if __name__=='__main__':main()
