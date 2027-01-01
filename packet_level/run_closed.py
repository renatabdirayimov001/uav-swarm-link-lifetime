"""Closed-loop packet-level evaluation, step 2.

    python packet_level/run_closed.py tune      # parameter study on the VALIDATION episodes 14-16 (30 UAVs)
    python packet_level/run_closed.py test      # test episodes with the default and the selected parameters
    QUICK=1 python packet_level/run_closed.py tune|test

tune: PAR with LET, GBT, StaticGNN and the oracle for
        lcsp  delta in {2, 5, 10} s x penalty in {1, 2, 4} hops   (threshold rule of the paper: 5 s, 2 hops)
        inv   link cost 1 + beta / lifetime, beta in {2, 5, 10, 20} s   (uses the whole prediction)
        wsp   widest path
      The parameters of every predictor are selected separately (highest delivery ratio relative to the mean of the
      episode), so the LET gets the same tuning effort as the learned predictors.
test: OLSR, PAR without lifetime, and every predictor with (a) the parameters of the paper and (b) its own selected ones.
      30 UAVs, then 50 UAVs, episode by episode, so a run that stops early stays balanced.
Finished runs are kept in results/closed_results.csv; start again to continue. MAX_HOURS limits the run time.
"""
import os, sys, glob, csv, time, subprocess, json
from concurrent.futures import ThreadPoolExecutor
import pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
TR, MOD, BIN = f"{HERE}/traces_cl", f"{HERE}/models_cl", f"{HERE}/fanet_pkt"
OUT = os.environ.get("OUT", f"{HERE}/results/closed_results.csv")
SEL = os.path.join(os.path.dirname(OUT), "closed_selected.json")
JOBS = int(os.environ.get("JOBS", str(os.cpu_count() or 2)))
T_START = float(os.environ.get("T_START", time.time()))
MAX_HOURS = float(os.environ.get("MAX_HOURS", "1e9"))
QUICK = os.environ.get("QUICK", "0") == "1"
PREDS = ["LET", "GBT", "StaticGNN", "Oracle"]
LAT = {"None": 0.0, "LET": 0.05, "GBT": 1.82, "StaticGNN": 2.03, "Oracle": 0.0}
DEF = ("lcsp", 5, 2, 5)                                        # metric, delta, penalty, beta
GRID = [("lcsp", d, p, 5) for d in (2, 5, 10) for p in (1, 2, 4)] + [("inv", 5, 2, b) for b in (2, 5, 10, 20)] + [("wsp", 5, 2, 5)]
if QUICK: GRID = [DEF, ("inv", 5, 2, 5)]
COL = ["trace", "proto", "pred", "metric", "delta", "penalty", "beta"]


def traces(n, eps):
    f = lambda m, e: f"{TR}/main{'' if n == 30 else '-N%d' % n}_{m}_ep{e}"
    return [f(m, e) for e in eps for m in ("rpgm", "gm", "rwp") if os.path.isfile(f(m, e) + "/meta.txt")]


def key(tr, proto, pred, cfg):
    return (os.path.basename(tr), proto, pred, *([str(x) for x in cfg] if proto == "pred" else ["-"] * 4))


def finished():
    if not os.path.exists(OUT): return set()
    return {(r["trace"], r["proto"], r["pred"], *([r[c] for c in COL[3:]] if r["proto"] == "pred" else ["-"] * 4))
            for r in csv.DictReader(open(OUT))}


def run(j):
    if time.time() - T_START > MAX_HOURS * 3600: return None
    tr, proto, pred, cfg = j
    part = f"{OUT}.part_" + "_".join(key(*j)) + ".csv"
    if os.path.exists(part): os.remove(part)
    cmd = [BIN, f"--trace={tr}", f"--proto={proto}", "--seed=1", f"--out={part}"]
    if proto == "pred":
        cmd += [f"--pred={pred}", "--closed=1", f"--models={MOD}", f"--latency_ms={LAT[pred]}", f"--metric={cfg[0]}",
                f"--delta={cfg[1]}", f"--penalty={cfg[2]}", f"--beta={cfg[3]}"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    return part if r.returncode == 0 else f"FAILED {' '.join(cmd)}\n{r.stderr[-1500:]}"


def execute(todo, name):
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    fin = finished(); seen = set(); jobs = []
    for j in todo:
        k = key(*j)
        if k not in fin and k not in seen: seen.add(k); jobs.append(j)
    print(f"{name}: {len(jobs)} runs to do, {len(todo) - len(jobs)} finished or repeated, {JOBS} in parallel", flush=True)
    t0, skip = time.time(), 0
    with ThreadPoolExecutor(JOBS) as ex:
        for k, (j, p) in enumerate(zip(jobs, ex.map(run, jobs)), 1):
            if p is None: skip += 1; continue
            if p.startswith("FAILED"): print(p, flush=True); continue
            rows = open(p).read().splitlines(); new = not os.path.exists(OUT)
            with open(OUT, "a") as f: f.write("\n".join(rows if new else rows[1:]) + "\n")
            os.remove(p)
            if k % 10 == 0 or k == len(jobs):
                el = (time.time() - t0) / 60
                print(f"  [{k}/{len(jobs)}] {el:.0f} min, about {el / k * (len(jobs) - k):.0f} min left", flush=True)
    if skip: print(f"  time limit: {skip} runs not started")


def select():
    d = pd.read_csv(OUT, keep_default_na=False)
    val = d[(d.proto == "pred") & d.pred.isin(PREDS) & d.trace.str.contains(r"_ep(?:14|15|16)$")].copy()
    val["rel"] = val.delivery_ratio_conn / val.groupby("trace").delivery_ratio_conn.transform("mean")
    t = val.groupby(COL[2:])["rel"].agg(["mean", "std", "size"]).reset_index()
    t = t[t["size"] == t["size"].max()]
    t.to_csv(os.path.join(os.path.dirname(OUT), "closed_tuning.csv"), index=False)
    sel = {p: [r.metric, int(r.delta), int(r.penalty), int(r.beta)] for p, r in
           ((p, g.loc[g["mean"].idxmax()]) for p, g in t.groupby("pred"))}
    json.dump(sel, open(SEL, "w"), indent=1)
    print("selected on the validation episodes:", sel, flush=True)
    return sel


if __name__ == "__main__":
    mode = sys.argv[1]
    if mode == "tune":
        tr = traces(30, [14] if QUICK else [14, 15, 16])[:1 if QUICK else None]
        execute([(t, "pred", p, c) for t in tr for c in GRID for p in PREDS], "tune"); select()
    else:
        sel = select()
        for n, eps in ((30, range(18, 47)), (50, range(18, 33))):
            tr = traces(n, eps)[:1 if QUICK else None]
            jobs = []
            for t in tr:
                jobs += [(t, "olsr", "-", DEF), (t, "pred", "None", DEF)] + [(t, "pred", p, DEF) for p in PREDS] \
                        + [(t, "pred", p, tuple(sel[p])) for p in PREDS]
            execute(jobs, f"test N={n}")
    print("done:", OUT)
