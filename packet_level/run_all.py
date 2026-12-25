"""
Packet-level evaluation, step 2: run every routing variant on every exported episode.

    python packet_level/run_all.py                    # all folders in packet_level/traces, seed 1
    SEEDS=1-5 python packet_level/run_all.py
    QUICK=1 python packet_level/run_all.py            # one episode, one seed (smoke test, about 2 min)

Variants (one ns-3 run each, per episode and seed):
    olsr                    standard OLSR (Hello 0.5 s, TC 2 s)
    aodv                    standard AODV (Hello 0.5 s, allowed Hello loss 2)
    pred:None               predictor-aware routing (PAR) with a constant lifetime = hop-count control:
                            isolates the effect of the prediction from that of the PAR mechanism
    pred:LET, pred:KF-LET   analytical predictors
    pred:GBT, pred:StaticGNN learned predictors (paper checkpoints)
    pred:Oracle             true residual lifetime (upper bound)
Inference latency of each predictor (measured in the paper, two-core CPU, median per slot) delays the route update.
Hello extension: 28 B (position, velocity, timestamp) for every predictor; StaticGNN additionally sends its
node embedding (2*d bytes, float16). Overhead counted as piggybacked on the OLSR Hello (EXT_MODE=frame sends a
separate broadcast frame instead: worst case).
Results are appended to packet_level/results/pkt_results.csv; finished runs are skipped, so the script can be
stopped and started again.
"""
import os, sys, glob, subprocess, itertools, time, csv
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
TR = os.environ.get("TRACES", f"{HERE}/traces")
OUT = os.environ.get("OUT", f"{HERE}/results/pkt_results.csv")
BIN = f"{HERE}/fanet_pkt"
a, b = os.environ.get("SEEDS", "1-1").split("-")
SEEDS = list(range(int(a), int(b) + 1))
QUICK = os.environ.get("QUICK", "0") == "1"
EXT_MODE = os.environ.get("EXT_MODE", "piggyback")
FLOWS = os.environ.get("FLOWS", "10")
RATE = os.environ.get("RATE", "4")
MAX_HOURS = float(os.environ.get("MAX_HOURS", "1e9"))   # no new run is started after this time
T_START = time.time()
JOBS = int(os.environ.get("JOBS", str(os.cpu_count() or 2)))

# median inference latency per slot [ms] (timing_cpu_v4.csv of the paper; LET / KF-LET: closed form)
LATENCY = {"None": 0.0, "LET": 0.05, "KF-LET": 0.2, "GBT": 1.82, "StaticGNN": 2.03, "Oracle": 0.0}
PREDS = ["None", "LET", "KF-LET", "GBT", "StaticGNN", "Oracle"]


def meta(trace, key, default=None):
    for line in open(f"{trace}/meta.txt"):
        k, *v = line.split()
        if k == key: return v[0]
    return default


def jobs():
    traces = [d for d in glob.glob(f"{TR}/*") if os.path.isfile(f"{d}/meta.txt")]
    # scenario by scenario (30 UAVs first), then episode by episode, so that a partial run stays balanced over mobility models
    traces.sort(key=lambda d: (int(meta(d, "N", 30)), os.path.basename(d).split("_")[0],
                               int(d.rsplit("_ep", 1)[1]), os.path.basename(d)))
    seeds = SEEDS
    if QUICK: traces, seeds = traces[:1], [1]
    for tr, sd in itertools.product(traces, seeds):
        yield tr, sd, ["--proto=olsr"], ("olsr", "-")
        yield tr, sd, ["--proto=aodv"], ("aodv", "-")
        for p in PREDS:
            ext = 0 if p == "None" else 28 + (2 * int(meta(tr, "gnn_d", 64)) if p == "StaticGNN" else 0)
            yield tr, sd, [f"--proto=pred", f"--pred={p}", f"--latency_ms={LATENCY[p]}", f"--ext_bytes={ext}",
                           f"--ext_mode={EXT_MODE}"], ("pred", p)


def finished():
    done = set()
    if os.path.exists(OUT):
        for r in csv.DictReader(open(OUT)):
            done.add((r["trace"], r["proto"], r["pred"], r["seed"]))
    return done


def run(job):
    if time.time() - T_START > MAX_HOURS * 3600: return None
    tr, sd, args, (proto, pred) = job
    part = f"{OUT}.part_{os.path.basename(tr)}_{proto}_{pred}_{sd}.csv"
    cmd = [BIN, f"--trace={tr}", f"--seed={sd}", f"--flows={FLOWS}", f"--rate={RATE}", f"--out={part}"] + args
    t0 = time.time()
    r = subprocess.run(cmd, capture_output=True, text=True)
    if r.returncode != 0:
        return f"FAILED {' '.join(cmd)}\n{r.stderr[-2000:]}"
    return part, f"{os.path.basename(tr)} {proto}:{pred} seed {sd}  ({time.time() - t0:.0f} s)"


def main():
    assert os.path.exists(BIN), "build first: bash packet_level/build.sh"
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    done = finished()
    todo = [j for j in jobs() if (os.path.basename(j[0]), j[3][0], j[3][1], str(j[1])) not in done]
    print(f"{len(todo)} runs to do ({len(done)} already finished), {JOBS} in parallel", flush=True)
    t0, skipped = time.time(), 0
    with ThreadPoolExecutor(JOBS) as ex:
        for k, res in enumerate(ex.map(run, todo), 1):
            if res is None: skipped += 1; continue
            if isinstance(res, str):
                print(res, flush=True); continue
            part, msg = res
            rows = open(part).read().splitlines()
            new = not os.path.exists(OUT)
            with open(OUT, "a") as f:
                f.write("\n".join(rows if new else rows[1:]) + "\n")
            os.remove(part)
            el = time.time() - t0
            print(f"[{k}/{len(todo)}] {msg}   elapsed {el / 60:.1f} min, "
                  f"remaining ~{el / k * (len(todo) - k) / 60:.0f} min", flush=True)
    if skipped: print(f"time limit reached: {skipped} runs not started (run again to continue)")
    print("done:", OUT)


if __name__ == "__main__":
    main()
