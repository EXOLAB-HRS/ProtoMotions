"""Footprint of main-size gv2t processes from the sampler tables of gv2t_job.sh (MODE=smoke, FOOTPRINT=1).
Per process (label): peak VRAM (its own CUDA contexts, nvidia-smi compute-apps), peak RSS (process tree), start-up time to the first
epoch, epochs/h and env-steps/s over the epochs seen after the first one (env steps per epoch = envs x 32). Per table: peak GPU
memory used (whole card) and mean GPU utilisation while training. Usage: footprint.py TABLE.tsv [...] --envs 2048 [--json OUT]."""
import argparse
import csv
import json
from collections import defaultdict

p = argparse.ArgumentParser()
p.add_argument("tables", nargs="+")
p.add_argument("--envs", type=int, default=2048)
p.add_argument("--json")
a = p.parse_args()
out = {}
for tab in a.tables:
    try:
        rows = list(csv.DictReader(open(tab), delimiter="\t"))
    except FileNotFoundError:
        print(f"{tab}: missing"); continue
    by = defaultdict(list)
    for r in rows:
        by[r["label"]].append(r)
    res = {}
    t0 = min(float(r["t"]) for r in rows) if rows else 0.0
    for lab, rs in by.items():
        t = [float(r["t"]) for r in rs]; ep = [int(r["epochs"] or 0) for r in rs]
        first = next((i for i, e in enumerate(ep) if e >= 1), None)
        rate = None
        if first is not None and ep[-1] > ep[first]:
            rate = (ep[-1] - ep[first]) / (t[-1] - t[first]) * 3600.0
        res[lab] = dict(peak_vram_gb=max(int(r["vram_mib"] or 0) for r in rs) / 1024, peak_rss_gb=max(int(r["rss_kb"] or 0) for r in rs) / 1024 ** 2,
                        startup_s=(t[first] - t0) if first is not None else None, epochs_seen=ep[-1], epochs_per_h=rate,
                        env_steps_per_s=rate / 3600.0 * a.envs * 32 if rate else None)
    train = [r for r in rows if int(r["epochs"] or 0) >= 1]
    util = [float(r["gpu_util"]) for r in train if r["gpu_util"] not in ("", "[N/A]")]
    res["_gpu"] = dict(peak_used_gb=max((int(r["gpu_used_mib"] or 0) for r in rows), default=0) / 1024,
                       mean_util_pct_training=sum(util) / len(util) if util else None, processes=len(by))
    out[tab] = res
    print(f"== {tab}")
    for lab, v in res.items():
        print(f"  {lab}: " + ", ".join(f"{k} {x:.2f}" if isinstance(x, float) else f"{k} {x}" for k, x in v.items()))
if a.json:
    json.dump(out, open(a.json, "w"), indent=1)
