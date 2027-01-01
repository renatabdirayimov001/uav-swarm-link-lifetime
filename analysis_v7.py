"""Analyses of the fourth revision that need no training (CPU):
  * signed error (bias) of the LET and the KF-LET for both link models (Table 4)
  * event-level and route-level metrics for all three training seeds (Table 12)
Usage: python analysis_v7.py bias | seeds       Output: results_v7/*.csv"""
import os, sys, io, zipfile, pickle, itertools, tempfile
import numpy as np, pandas as pd, torch
MODE = sys.argv[1]
SUF = os.environ.get("SUF", "")
os.environ.setdefault("OUT", tempfile.mkdtemp())
sys.argv = [sys.argv[0], "none"]
import run_v6 as R, analysis_v5 as A
from data_torch import EpisodeBank
R.W = 8
TEST, TRAIN = list(range(17, 23)), list(range(0, 14))
os.makedirs("results_v7", exist_ok=True)
V5 = pd.read_csv("results_v5/results_v5_all_runs.csv", low_memory=False)      # KF-LET parameters of the paper (extended grid)


def kf_par(setting, mob):
    r = V5[(V5.setting == setting) & V5.file.str.contains(f"_{mob}_", regex=False) & (V5.method == "KF-LET")].iloc[0]
    return float(r.tau), float(r.q)


def bias():
    rows = []
    for (setting, ch), mob in itertools.product([("disk", "disk"), ("main", "a2a")], ["rpgm", "gm", "rwp"]):
        te = EpisodeBank(mob, TEST, channel=ch, device="cpu")
        P = {"LET": te.let, "KF-LET": R.kf_pred(te, *kf_par(setting, mob))}
        if ch == "a2a": P["LET-cal"] = R.let_cal(EpisodeBank(mob, TRAIN, channel=ch, device="cpu"), te)[0]
        life, cens, up = te.life.numpy(), te.cens.numpy(), te.up.numpy()
        for nm, p in P.items():
            for k, e in enumerate(TEST):
                m = up[k, 7:] & ~cens[k, 7:]
                d = p[k, 7:][m] - life[k, 7:][m]
                rows.append(dict(link=ch, mobility=mob, method=nm, episode=e, bias=d.mean(), median_err=np.median(d), MAE=np.abs(d).mean()))
    d = pd.DataFrame(rows); d.to_csv("results_v7/bias.csv", index=False)
    print(d.groupby(["link", "mobility", "method"], sort=False)[["bias", "median_err", "MAE"]].agg(["mean", "std"]).round(2).to_string())


def seeds():
    ev, rt = [], []
    z = zipfile.ZipFile("checkpoints_v4.zip")
    for mob in os.environ.get("MOB", "rpgm,gm,rwp").split(","):
        te = EpisodeBank(mob, TEST, device="cpu")
        base = {"_up": te.up.numpy(), "_cens": te.cens.numpy(), "_iu": te.iu.numpy(), "_ju": te.ju.numpy(), "Oracle": te.life.numpy()}
        for s in (0, 1, 2):
            P = {"LET": te.let.astype(np.float32)} if s == 0 else {}
            P["GBT"] = R.gbt_pred(pickle.loads(z.read(f"ck/main_{mob}_GBT_s{s}.pkl")), te)
            for nm in ["MLP", "LSTM", "StaticGNN", "StaticGNN-noagg", "STGNN"]:
                m = R.build(nm, te)
                sd = torch.load(io.BytesIO(z.read(f"ck/main_{mob}_{nm}_s{s}.pt")), map_location="cpu")
                m.load_state_dict({k: v for k, v in sd.items() if k not in ("iu", "ju")}, strict=False)
                P[nm.replace("STGNN", "ST-GNN")] = R.predict(m, te, bs=32)
            P.update(base)
            ev += [dict(r, seed=s) for r in A.event_metrics(P, mob)]
            keep = [k for k in P if k != "Oracle" or s == 0]
            r = A.route_metrics({**P}, mob)
            rt += [dict(x, seed=s) for x in r if s == 0 or x["method"] not in ("Oracle", "MinHop")]
            pd.DataFrame(ev).to_csv(f"results_v7/event_metrics_seeds{SUF}.csv", index=False)
            pd.DataFrame(rt).to_csv(f"results_v7/route_metrics_seeds{SUF}.csv", index=False)
    print("SEEDS DONE")


{"bias": bias, "seeds": seeds}[MODE]()
