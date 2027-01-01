import os,sys
from pathlib import Path

def configure(src, mode, gpus, batch):
    if mode not in ('bench','train') or gpus<1 or batch<1 or 512%(gpus*batch):
        raise ValueError("global batch must be divisible by microbatch times GPU count")
    edits={'B = 64 # micro batch size':f'B = {batch} # micro batch size',
           'log_dir = "log"':f'log_dir = "log_{mode}"',
           'logits = logits[:, -1, :]':'logits = logits[:, -1, :50257]'}
    if mode=='bench':
        edits.update({'max_steps = 19073':'max_steps = 30','if step % 250 == 0 or last_step:':'if False:',
                      'and (not use_compile):':'and False:'})
    for old,new in edits.items():
        assert old in src,old
        src=src.replace(old,new)
    if mode=='train':
        src+='\nif master_process:\n    torch.save(dict(model=raw_model.state_dict(),step=max_steps,config=raw_model.config), os.path.join(log_dir,"final.pt"))\n'
    compile(src,'configured','exec')
    return src

if __name__=='__main__':
    import torch,numpy as np
    mode=sys.argv[1]
    g=int(os.getenv('GPUS','1')); b=int(os.getenv('MICRO','4'))
    assert torch.cuda.device_count()>=g and torch.cuda.is_bf16_supported()
    if mode=='train' and Path('log_train').exists():raise SystemExit('Protecting existing run directory')
    for split in ('train','val'):
        files=sorted(Path('edu_fineweb10B').glob('*'+split+'*.npy'))
        assert files,split
        sizes=[len(np.load(f,mmap_mode='r')) for f in files]
        assert min(sizes)>b*1024*g and sum(sizes)>=(9_000_000_000 if split=='train' else 524288)
        print(split,len(files),sum(sizes))
    Path('run_'+mode+'.py').write_text(configure(Path('train_gpt2.py').read_text(),mode,g,b))
