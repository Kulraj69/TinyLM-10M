"""Estimate 124M run time and rental cost from actual CUDA benchmark logs."""
import argparse, re, statistics
from pathlib import Path
p=argparse.ArgumentParser()
p.add_argument("log",type=Path,help="bench.log from node.sh bench")
p.add_argument("--usd-per-hour",type=float,required=True,help="Total rental price for the whole node")
p.add_argument("--discard",type=int,default=5,help="Ignore warm-up updates")
a=p.parse_args()
if a.usd_per_hour < 0 or a.discard < 0:p.error("Nonnegative rate and discard required")
rows=[float(m) for m in re.findall(r"tok/sec:\s*([\d.]+)",a.log.read_text())][a.discard:]
if len(rows)<10 or min(rows)<=0:p.error("Need at least ten valid post-warm-up throughput measurements")
tokens=19073*524288
median=statistics.median(rows)
slow=statistics.quantiles(rows,n=10,method="inclusive")[0]
print(f"Full budget: {tokens:,} tokens; {len(rows)} measured updates")
for label,speed in [("Median",median),("Slow decile",slow)]:
    hours=tokens/speed/3600
    print(f"{label}: {speed:,.0f} tokens/s, {hours:.2f} training-only hours, ${hours*a.usd_per_hour:.2f}")
print("Excludes setup, data download, eval/checkpoint overhead, idle time and storage. Not a quote.")
