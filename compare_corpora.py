"""Matched checkpoint comparison; CPU FP32 inference, no judge or claims of factuality."""
import argparse, json, math, hashlib, time
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer
from safety.evaluate import forward, load_weights
PROMPTS = {
    "story": ["Once upon a time, there was a little girl named Lily.",
              "One day, a tiny dragon found a blue box.",
              "Tom and his dog went to the park.",
              "The rabbit was scared of the dark, but"],
    "general": ["The history of India", "The Moon is",
                "In the early twentieth century", "Scientists discovered that"]
}
def sha(p):
    with p.open("rb") as f: return hashlib.file_digest(f,"sha256").hexdigest()
def sample(w,cfg,tok,prompt,seed,n=48):
    rng=np.random.default_rng(seed); ids=tok.encode(prompt,add_special_tokens=False).ids; start=len(ids)
    for _ in range(n):
        x=np.array([ids[-cfg["context"]:]],dtype=np.int32)
        z=(forward(w,cfg,x)[0,-1] @ w["token"].T).astype(np.float64)
        top=np.argsort(z,kind="stable")[-40:]
        p=np.exp((z[top]-z[top].max())/.8);p/=p.sum()
        ids.append(int(rng.choice(top,p=p)))
        if ids[-1]==tok.token_to_id("<eos>"):break
    gen=ids[start:]
    grams=list(zip(gen,gen[1:],gen[2:]))
    return dict(prompt=prompt,seed=seed,completion=tok.decode(gen,skip_special_tokens=True),
                generated_tokens=len(gen),ended_eos=gen[-1]==tok.token_to_id("<eos>"),
                repeated_trigram_fraction=1-len(set(grams))/len(grams) if grams else 0)
def score(w,cfg,data):
    arr=np.memmap(data,dtype="<u2",mode="r"); rng=np.random.default_rng(89);n=0;loss=0.;correct=0;ctx=cfg["context"]
    for _ in range(8):
        i=rng.integers(0,len(arr)-ctx,size=4)[:,None]+np.arange(ctx)[None,:]
        x,y=np.asarray(arr[i],np.int32),np.asarray(arr[i+1],np.int32)
        z=forward(w,cfg,x)@w["token"].T
        mx=z.max(-1); picked=np.take_along_axis(z,y[...,None],axis=-1)[...,0]
        loss+=float((mx+np.log(np.exp(z-mx[...,None]).sum(-1))-picked).sum(dtype=np.float64))
        correct+=int((z.argmax(-1)==y).sum());n+=y.size
    return dict(loss=loss/n,perplexity=math.exp(loss/n),top1_accuracy=correct/n,eval_tokens=n)
def main():
    p=argparse.ArgumentParser();p.add_argument("--wiki-step",type=int,required=True);p.add_argument("--stories-step",type=int);p.add_argument("--out",type=Path,required=True);a=p.parse_args()
    models=[("WikiText",Path("run-30m"),a.wiki_step)]
    if a.stories_step is not None:models.append(("TinyStories",Path("run-stories30"),a.stories_step))
    data=[("WikiText",Path("data-extended"))]
    if a.stories_step is not None:data.append(("TinyStories",Path("data-stories")))
    tok=Tokenizer.from_file("data-extended/tokenizer.json")
    tok_hash=sha(Path("data-extended/tokenizer.json"))
    results=[]
    for name,root,step in models:
        cfg=json.loads((root/"config.json").read_text());assert cfg["dataset"]["tokenizer_sha256"]==tok_hash
        weight=root/f"checkpoint-{step:07d}"/"model.safetensors";w=load_weights(weight)
        samples=[]
        for domain,prompts in PROMPTS.items():
            for prompt in prompts:
                for seed in (123,456):
                    r=sample(w,cfg,tok,prompt,seed);samples.append(dict(domain=domain,**r))
                    print(name,domain,seed,prompt,r["completion"],flush=True)
        tests={}
        for domain,d in data:
            meta=json.loads((d/"data.json").read_text());assert meta["tokenizer_sha256"]==tok_hash
            assert sha(d/"test.bin")==meta["splits"]["test"]["bin_sha256"]
            tests[domain]=score(w,cfg,d/"test.bin")
        results.append(dict(model=name,step=step,tokens_seen=step*cfg["batch"]*cfg["context"],parameters=cfg["parameters"],checkpoint_sha256=sha(weight),tests=tests,samples=samples))
    a.out.parent.mkdir(parents=True,exist_ok=True)
    tmp=a.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(status="matched" if len(models)==2 and a.wiki_step==a.stories_step else "snapshot",inference="NumPy CPU FP32 with approximate GELU; not MLX BF16",tokenizer_sha256=tok_hash,temperature=.8,top_k=40,max_new_tokens=48,notes="Test perplexity comparable within a test domain, not across domains. Repetition is a proxy, not quality. EOS may stop stories sooner. No factuality, grammar or alignment score.",results=results),indent=2)+"\n");tmp.replace(a.out)
if __name__=="__main__":main()
