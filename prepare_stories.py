"""Pinned TinyStories text; fixed WikiText tokenizer and train-token pool."""
import argparse, hashlib, json, shutil, subprocess
from pathlib import Path
import numpy as np
from tokenizers import Tokenizer

REV = "5485261731eaac25dd8e5ebbc3839d0a9870b185"
BASE = f"https://huggingface.co/datasets/roneneldan/TinyStories/resolve/{REV}/"
FILES = {"train": "c5cf5e22ff13614e830afbe61a99fbcbe8bcb7dd72252b989fa1117a368d401f",
         "valid": "94e431816c4cce81ff71e4408ff8d3bda9a42e8d2663986697c3954288cb38b4"}
def sha(path):
    with path.open("rb") as f: return hashlib.file_digest(f, "sha256").hexdigest()
def stories(path):
    buf = []
    with path.open(encoding="utf8") as f:
        for line in f:
            parts = line.split("<|endoftext|>")
            buf.append(parts[0])
            for part in parts[1:]:
                s = "".join(buf).strip()
                if s: yield s
                buf = [part]
    s = "".join(buf).strip()
    if s: yield s
def digest(s):
    return hashlib.sha256(" ".join(s.split()).casefold().encode()).digest()
def fetch(raw, split):
    name = f"TinyStories-{split}.txt"
    dest = raw / name
    if not dest.exists():
        tmp = dest.with_suffix(".part")
        subprocess.run(["curl","--fail","--location","--retry","3","--continue-at","-","--output",str(tmp),BASE+name],check=True)
        if sha(tmp) != FILES[split]: raise RuntimeError(f"Checksum mismatch: {tmp}; inspect/remove partial download")
        tmp.replace(dest)
    if sha(dest) != FILES[split]: raise RuntimeError(f"Checksum mismatch: {dest}")
    return dest
def encode_pool(source, tok, out, cap, blocked):
    eos = tok.token_to_id("<eos>")
    assert eos is not None
    counts = dict(tokens=0, stories=0, skipped_heldout_duplicates=0, text_bytes=0)
    seen = set()
    with out.open("wb") as f:
        batch = []
        def flush():
            for s, enc in zip(batch, tok.encode_batch(batch, add_special_tokens=False)):
                ids = enc.ids + [eos]
                remaining = cap-counts["tokens"]
                if remaining <= 0: break
                arr = np.asarray(ids[:remaining], dtype="<u2")
                arr.tofile(f)
                counts["tokens"] += len(arr)
                counts["stories"] += 1
                counts["text_bytes"] += len(s.encode())
            batch.clear()
        for s in source:
            if counts["tokens"] >= cap: break
            h = digest(s)
            if h in blocked:
                counts["skipped_heldout_duplicates"] += 1
                continue
            if h in seen: continue
            seen.add(h)
            batch.append(s)
            if len(batch) == 512: flush()
        if batch: flush()
    counts["bin_sha256"] = sha(out)
    return counts
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out",type=Path,default=Path("data-stories"))
    p.add_argument("--wiki",type=Path,default=Path("data-extended"))
    a = p.parse_args()
    out = a.out; out.mkdir(exist_ok=True)
    wiki = json.loads((a.wiki/"data.json").read_text())
    cap = wiki["splits"]["train"]["tokens"]
    tok_path = a.wiki/"tokenizer.json"
    assert sha(tok_path) == wiki["tokenizer_sha256"]
    if (out/"data.json").exists():
        m = json.loads((out/"data.json").read_text())
        assert m["revision"] == REV and m["tokenizer_sha256"] == sha(tok_path)
        assert sha(out/"tokenizer.json") == m["tokenizer_sha256"]
        assert m["splits"]["train"]["tokens"] == cap
        for s in ("train","valid","test"): assert sha(out/(s+".bin")) == m["splits"][s]["bin_sha256"]
        print("Verified existing TinyStories corpus"); return
    raw = out/"raw"; raw.mkdir(exist_ok=True)
    valid, train = fetch(raw,"valid"), fetch(raw,"train")
    tok = Tokenizer.from_file(str(tok_path))
    shutil.copyfile(tok_path,out/"tokenizer.json")
    held = {"valid":[], "test":[]}; hashes = set()
    for s in stories(valid):
        h = digest(s)
        if h in hashes: continue
        hashes.add(h); held["valid" if h[0]%2==0 else "test"].append(s)
    assert len(hashes)>1000, "Story separator not recognized"
    stats = {}
    for split in ("valid","test","train"):
        tmp = out/(split+".tmp")
        stats[split] = encode_pool(stories(train) if split=="train" else held[split],tok,tmp,cap if split=="train" else 2**63-1,hashes if split=="train" else set())
        assert stats[split]["tokens"]>256 and stats[split]["stories"]>100
        if split=="train": assert stats[split]["tokens"]==cap
        tmp.replace(out/(split+".bin"))
        print(split,stats[split],flush=True)
    meta = dict(source="TinyStories synthetic text, first matched-size token pool, train deduplicated against heldout and itself",revision=REV,dataset_url=BASE,dataset_card="https://huggingface.co/datasets/roneneldan/TinyStories",fixture=False,vocab_size=4096,tokenizer_sha256=sha(tok_path),raw_sha256=FILES,splits=stats,heldout_split="official validation stories assigned by normalized SHA256 first byte parity; exact dedup only")
    tmp=out/"data.tmp"; tmp.write_text(json.dumps(meta,indent=2)+"\n"); tmp.replace(out/"data.json")
if __name__=="__main__": main()
