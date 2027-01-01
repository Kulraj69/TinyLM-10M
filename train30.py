"""30M-parameter causal Transformer pretraining on native Apple MLX/Metal."""
import argparse, csv, json, math, os, platform, signal, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

def atomic_json(path,obj):
    tmp=path.with_suffix(path.suffix+'.tmp');tmp.write_text(json.dumps(obj,indent=2)+'\n');tmp.replace(path)

def probe():
    import mlx.core as mx
    mx.set_default_device(mx.gpu)
    a=mx.ones((512,512)); b=a@a; mx.eval(b)
    assert b[0,0].item()==512
    print('Verified real MLX GPU matrix multiplication:',mx.default_device(),flush=True)

def main():
    p=argparse.ArgumentParser()
    p.add_argument('--probe',action='store_true');p.add_argument('--data',type=Path,default=Path('data-extended'));p.add_argument('--out',type=Path,default=Path('run-30m'));p.add_argument('--steps',type=int,default=6000);p.add_argument('--minutes',type=float,default=30);p.add_argument('--batch',type=int,default=4);p.add_argument('--context',type=int,default=256);p.add_argument('--lr',type=float,default=6e-4);p.add_argument('--eval-every',type=int,default=200);p.add_argument('--log-every',type=int,default=25);p.add_argument('--eval-batches',type=int,default=16);p.add_argument('--precision',choices=['bf16','fp32'],default='bf16');p.add_argument('--resume',action='store_true');p.add_argument('--continue-from',type=Path);p.add_argument('--sample-every',type=int,default=0);p.add_argument('--save-every',type=int,default=0);p.add_argument('--generate',type=str);p.add_argument('--new',type=int,default=60);p.add_argument('--allow-fixture',action='store_true')
    a=p.parse_args();probe()
    if a.probe:return
    if a.continue_from:p.error("Start 30M from scratch")
    import mlx.core as mx, mlx.nn as nn, mlx.optimizers as optim
    from mlx.utils import tree_flatten,tree_unflatten
    if min(a.steps,a.batch,a.context,a.eval_every,a.log_every,a.eval_batches)<1 or a.context>256 or a.minutes<=0 or a.lr<=0:p.error('invalid positive training settings')
    meta=json.loads((a.data/'data.json').read_text())
    if meta.get('fixture') and not a.allow_fixture:raise ValueError('Synthetic fixture is not permitted for real-text run')
    tokenizer=Tokenizer.from_file(str(a.data/'tokenizer.json'))
    V=tokenizer.get_vocab_size();D=512;H=8;L=9;T=256;DH=D//H
    dtype=mx.bfloat16 if a.precision=='bf16' else mx.float32
    class Linear(nn.Module):
        def __init__(self,di,do):
            super().__init__();self.weight=mx.random.normal((do,di))*0.02
        def __call__(self,x):
            return x@self.weight.astype(x.dtype).T
    class Norm(nn.Module):
        def __init__(self):
            super().__init__();self.weight=mx.ones((D,),dtype=mx.float32)
        def __call__(self,x):
            return mx.fast.rms_norm(x,self.weight.astype(x.dtype),1e-5)
    class Block(nn.Module):
        def __init__(self):
            super().__init__();self.n1=Norm();self.qkv=Linear(D,3*D);self.proj=Linear(D,D);self.n2=Norm();self.up=Linear(D,4*D);self.down=Linear(4*D,D)
        def __call__(self,x):
            b,t,_=x.shape
            q,k,v=mx.split(self.qkv(self.n1(x)),3,axis=-1)
            q,k,v=[z.reshape(b,t,H,DH).transpose(0,2,1,3) for z in (q,k,v)]
            y=mx.fast.scaled_dot_product_attention(q,k,v,scale=DH**-.5,mask='causal')
            x=x+self.proj(y.transpose(0,2,1,3).reshape(b,t,D))
            return x+self.down(nn.gelu(self.up(self.n2(x))))
    class GPT(nn.Module):
        def __init__(self):
            super().__init__()
            self.token=mx.random.normal((V,D))*0.02;self.position=mx.random.normal((T,D))*0.02
            self.blocks=[Block() for _ in range(L)];self.norm=Norm()
        def __call__(self,ids):
            t=ids.shape[1]
            x=(self.token[ids]+self.position[:t]).astype(dtype)
            for block in self.blocks:x=block(x)
            return (self.norm(x)@self.token.astype(dtype).T).astype(mx.float32)
    mx.random.seed(42);rng=np.random.default_rng(42)
    model=GPT();mx.eval(model.parameters())
    n=sum(int(v.size) for _,v in tree_flatten(model.parameters()))
    expected=V*D+T*D+L*(12*D*D+2*D)+D
    assert n==expected==30549504,(n,expected)
    opt=optim.AdamW(learning_rate=a.lr,betas=[.9,.95],weight_decay=.1,bias_correction=True)
    config={'vocab_size':V,'hidden':D,'layers':L,'heads':H,'max_context':T,'context':a.context,'batch':a.batch,'parameters':n,'precision':a.precision,'parameter_dtype':'float32','optimizer':'AdamW','learning_rate':a.lr,'max_steps':a.steps,'dataset':meta,'platform':platform.platform(),'device':str(mx.default_device())}
    out=a.out;out.mkdir(parents=True,exist_ok=True)
    start=0;training_seconds=0.;phase_start=0;latest=out/'latest.json'
    if a.resume or a.generate or a.continue_from:
        if a.continue_from and (a.resume or a.generate or latest.exists()):raise ValueError('Continuation requires new output, not --resume or --generate')
        src=a.continue_from or out
        old=json.loads((src/'config.json').read_text());state=json.loads((src/'latest.json').read_text());cp=src/state['checkpoint']
        for k in ['vocab_size','hidden','layers','heads','max_context','context','batch','precision']:
            if old[k]!=config[k]:raise ValueError(f'Checkpoint config mismatch: {k}')
        if old['dataset']['tokenizer_sha256']!=meta['tokenizer_sha256']:raise ValueError('Tokenizer mismatch')
        old_train=old['dataset']['splits']['train']['bin_sha256']
        if old_train!=meta['splits']['train']['bin_sha256']:
            if not a.continue_from or meta.get('extends_train_bin_sha256')!=old_train:raise ValueError('Data mismatch: not verified expansion')
        for split in ['valid','test']:
            if old['dataset']['splits'][split]['bin_sha256']!=meta['splits'][split]['bin_sha256']:raise ValueError('Held-out split mismatch')
        if a.resume and (old['max_steps']!=a.steps or old['learning_rate']!=a.lr):raise ValueError('Resume with original --steps and --lr')
        model.load_weights(str(cp/'model.safetensors'));opt.state=tree_unflatten(mx.load(str(cp/'optimizer.safetensors')))
        mx.eval(model.parameters(),opt.state)
        start=state['step'];training_seconds=state['training_seconds'];rng.bit_generator.state=state['rng']
        phase_start=old.get('phase_start',0)
        if a.continue_from:
            phase_start=start
            if a.steps<=start:raise ValueError('New step target must exceed checkpoint step')
            config['phase_start']=start;config['continued_from']=str(src);config['source_checkpoint']=state['checkpoint']
            atomic_json(out/'config.json',config)
        else:config=old
    elif latest.exists():raise ValueError('Output already has a checkpoint; use --resume or --out NEW')
    else:atomic_json(out/'config.json',config)
    def generate(prompt,k,temperature=.8,seed=123):
        r=np.random.default_rng(seed);ids=tokenizer.encode(prompt,add_special_tokens=False).ids
        if not ids:ids=[tokenizer.token_to_id('<eos>')]
        prefix=len(ids);lat=[];t0=time.perf_counter()
        for _ in range(k):
            begin=time.perf_counter()
            logits=model(mx.array([ids[-a.context:]],dtype=mx.int32))[0,-1];mx.eval(logits)
            logits=np.array(logits,dtype=np.float32)
            top=np.argpartition(logits,-min(40,V))[-min(40,V):];weights=np.exp((logits[top]-logits[top].max())/temperature);weights/=weights.sum()
            ids.append(int(r.choice(top,p=weights)));lat.append(time.perf_counter()-begin)
        secs=time.perf_counter()-t0
        return {'prompt':prompt,'completion':tokenizer.decode(ids[prefix:],skip_special_tokens=True),'generated_tokens':k,'seconds':secs,'tokens_per_second':k/secs,'first_token_seconds':lat[0]}
    if a.generate:
        print(json.dumps(generate(a.generate,a.new),indent=2));return
    data={s:np.memmap(a.data/(s+'.bin'),mode='r',dtype='<u2') for s in ['train','valid','test']}
    for s,arr in data.items():
        if len(arr)<=a.context:raise ValueError(s+' too short')
    print(json.dumps({k:v for k,v in config.items() if k!='dataset'}),flush=True)
    def make_batch(arr,r,bs=None):
        b=bs or a.batch;i=r.integers(0,len(arr)-a.context,size=b)[:,None]+np.arange(a.context)[None,:]
        return mx.array(np.asarray(arr[i],np.int32)),mx.array(np.asarray(arr[i+1],np.int32))
    def loss(x,y):
        return nn.losses.cross_entropy(model(x),y,reduction='mean')
    loss_grad=nn.value_and_grad(model,loss)
    counts=np.bincount(np.asarray(data['train'],dtype=np.int32),minlength=V).astype(np.float64)+1
    logfreq=np.log(counts/counts.sum())
    def evaluate(split):
        r=np.random.default_rng(88 if split=='valid' else 89);total=0.;acc=0.;unigram=0.;num=0
        for _ in range(a.eval_batches):
            x,y=make_batch(data[split],r)
            z=model(x);l=nn.losses.cross_entropy(z,y,reduction='mean');correct=(mx.argmax(z,axis=-1)==y).sum();mx.eval(l,correct)
            total+=float(l.item())*y.size;acc+=float(correct.item());unigram-=logfreq[np.array(y)].sum();num+=y.size
        return {'loss':total/num,'perplexity':math.exp(total/num),'top1_accuracy':acc/num,'unigram_loss':unigram/num,'eval_tokens':num}
    # Causality test before training: future inputs may not affect earlier logits.
    x=np.zeros((1,a.context),np.int32);y=x.copy();y[:,a.context//2:]=1
    u=model(mx.array(x));v=model(mx.array(y));err=mx.max(mx.abs(u[:,:a.context//2]-v[:,:a.context//2]));mx.eval(err)
    if float(err.item())>1e-4:raise RuntimeError('causal attention check failed')
    stop=False
    def stopping(*_):
        nonlocal stop
        stop=True
    signal.signal(signal.SIGINT,stopping);signal.signal(signal.SIGTERM,stopping)
    prompts=['The history of India','The Moon is','In the early twentieth century','Scientists discovered that']
    def sample_all(step):
        return {'step':step,'samples':[generate(s,a.new,seed=123+i) for i,s in enumerate(prompts)]}
    def save(step):
        name=f'checkpoint-{step:07d}';cp=out/name;cp.mkdir(exist_ok=True)
        model.save_weights(str(cp/'model.tmp.safetensors'));(cp/'model.tmp.safetensors').replace(cp/'model.safetensors')
        mx.save_safetensors(str(cp/'optimizer.tmp.safetensors'),dict(tree_flatten(opt.state)));(cp/'optimizer.tmp.safetensors').replace(cp/'optimizer.safetensors')
        atomic_json(latest,{'checkpoint':name,'step':step,'training_seconds':training_seconds,'rng':rng.bit_generator.state})
    fields=['step','tokens_seen','train_loss','validation_loss','validation_perplexity','validation_top1_accuracy','train_tokens_per_second','mean_step_seconds','peak_memory_gib','training_seconds','learning_rate']
    metrics=out/'metrics.csv'
    if not a.resume:
        initial=evaluate('valid');atomic_json(out/'initial.json',initial)
        atomic_json(out/'samples-before.json',sample_all(start))
    else:initial=json.loads((out/'initial.json').read_text())
    if a.resume and metrics.exists():
        # Archive logs from unsaved updates and keep only the restored trajectory.
        lines=metrics.read_text().splitlines(keepends=True)
        if any(int(line.split(',')[0])>start for line in lines[1:] if line.strip()):
            metrics.rename(out/f"metrics-pre-resume-{time.time_ns()}.csv")
            metrics.write_text(lines[0]+''.join(line for line in lines[1:] if line.strip() and int(line.split(',')[0])<=start))
    mx.reset_peak_memory();window=[];loss_window=[];start_wall=time.perf_counter();step=start
    with metrics.open('a' if a.resume else 'w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=fields)
        if not a.resume:
            writer.writeheader();writer.writerow({'step':start,'tokens_seen':start*a.batch*a.context,'validation_loss':initial['loss'],'validation_perplexity':initial['perplexity'],'validation_top1_accuracy':initial['top1_accuracy']});f.flush()
        def report(step,val=None):
            peak=mx.get_peak_memory()/2**30
            row={'step':step,'tokens_seen':step*a.batch*a.context,'train_loss':float(np.mean(loss_window)) if loss_window else '', 'train_tokens_per_second':len(window)*a.batch*a.context/sum(window) if window else '', 'mean_step_seconds':float(np.mean(window)) if window else '', 'peak_memory_gib':peak,'training_seconds':training_seconds,'learning_rate':float(opt.learning_rate.item())}
            if val:row.update(validation_loss=val['loss'],validation_perplexity=val['perplexity'],validation_top1_accuracy=val['top1_accuracy'])
            writer.writerow(row);f.flush();print(json.dumps(row),flush=True);window.clear();loss_window.clear()
        while step<a.steps and not stop and time.perf_counter()-start_wall<a.minutes*60:
            step+=1;begin=time.perf_counter()
            phase_step=step-phase_start;phase_steps=a.steps-phase_start
            warm=min(1000,max(1,phase_steps//10));progress=max(0,(phase_step-warm)/max(1,phase_steps-warm))
            warm_floor=.2 if phase_start else 0.
            lr=a.lr*(warm_floor+(1-warm_floor)*min(phase_step/warm,1))*(.1+.9*(1+math.cos(math.pi*progress))/2)
            opt.learning_rate=lr
            x,y=make_batch(data['train'],rng);l,g=loss_grad(x,y);g,norm=optim.clip_grad_norm(g,1.0);opt.update(model,g);mx.eval(l,norm,model.parameters(),opt.state)
            lval=float(l.item());gn=float(norm.item())
            if not math.isfinite(lval) or not math.isfinite(gn):raise RuntimeError('nonfinite loss or gradient; previous checkpoint preserved')
            dt=time.perf_counter()-begin;training_seconds+=dt;window.append(dt);loss_window.append(lval)
            if step%a.eval_every==0:
                val=evaluate('valid');report(step,val)
            elif step%a.log_every==0:report(step)
            if step%(a.save_every or a.eval_every)==0:save(step)
            if a.sample_every and step%a.sample_every==0:
                sample=sample_all(step);atomic_json(out/f'samples-{step:07d}.json',sample)
                print('Generation sample:',json.dumps(sample),flush=True)
        val=evaluate('valid');report(step,val);save(step)
    final_samples=sample_all(step);atomic_json(out/'samples-after.json',final_samples)
    test=evaluate('test') if step==585938 else None
    summary={'status':'completed_step_budget' if step==a.steps else 'stopped_by_user' if stop else 'completed_time_budget','parameters':n,'step':step,'tokens_seen':step*a.batch*a.context,'training_seconds':training_seconds,'average_train_tokens_per_second':step*a.batch*a.context/training_seconds if training_seconds else None,'phase_start':phase_start,'initial_validation':initial,'final_validation':val,'test':test,'peak_memory_gib_session':mx.get_peak_memory()/2**30,'causality_max_error':float(err.item()),'checkpoint':json.loads(latest.read_text())['checkpoint'],'generation':final_samples}
    atomic_json(out/'summary.json',summary);print(json.dumps(summary,indent=2),flush=True)
if __name__=='__main__':main()
