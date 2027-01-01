"""Predictors on the trajectories of real 30-UAV swarm flights, without retraining.

Trajectories: Vasarhelyi et al., "Optimized flocking of autonomous drones in confined environments", Science Robotics 2018;
flight logs, Dryad, doi:10.5061/dryad.mq85r61 (CC0). Four flights, 30 quadcopters, GNSS log at 5 Hz.
The radio channel is NOT measured: it is the A2A model of the paper applied to the real motion.

  python real_traj.py prepare <folder with the four GPX folders>   -> real_traj/<flight>.npz
  python real_traj.py run                                          -> results_v7/real_trajectories.csv

Choices fixed before any predictor was evaluated:
  * airborne part of each flight: longest interval in which all 30 UAVs are more than 10 m above the take-off point; the
    last 60 s serve only as follow-up of the labels
  * transmit power 0 dBm instead of 10 dBm (nominal range 99 m instead of 283 m), because the arena is only 150-300 m wide;
    sensitivity: -5 dBm (59 m) and 5 dBm (168 m). All other channel parameters, GNSS errors and k = 2 as in the paper.
  * constant shift of the coordinates (arena centre to the centre of the simulated area, +75 m altitude); it changes no
    relative position
  * five channel / GNSS-noise realisations per flight; the four flights are the independent units
"""
import os, sys, io, re, glob, zipfile, pickle, tempfile, itertools
from datetime import datetime
import numpy as np, pandas as pd
FL = ["4mps_diagonal", "6mps_circular", "6mps_obstacles", "8mps_circular"]
MODE = sys.argv[1]


def prepare(root):
    pat = re.compile(r'lat="([-\d.]+)" lon="([-\d.]+)">\s*<ele>([-\d.]+)</ele>\s*<time>([^<]+)Z</time>')
    ts = lambda s: datetime.strptime(s if "." in s else s + ".0", "%Y-%m-%dT%H:%M:%S.%f").timestamp()
    os.makedirs("real_traj", exist_ok=True)
    for fl in FL:
        X = [np.array([(float(a), float(b), float(c), ts(t)) for a, b, c, t in pat.findall(open(f).read())])
             for f in sorted(glob.glob(f"{root}/{fl}/*.gpx"))]
        assert len(X) == 30
        t0, t1 = max(a[0, 3] for a in X), min(a[-1, 3] for a in X)
        la, lo = np.mean([a[:, 0].mean() for a in X]), np.mean([a[:, 1].mean() for a in X])
        kx, ky = 111320 * np.cos(np.radians(la)), 111132
        g = np.arange(t0 + 0.2, t1 - 0.2, 0.5)
        at = lambda q: np.stack([np.stack([np.interp(q, a[:, 3], (a[:, 1] - lo) * kx), np.interp(q, a[:, 3], (a[:, 0] - la) * ky),
                                           np.interp(q, a[:, 3], a[:, 2] - np.median(a[:25, 2]))], 1) for a in X], 1)
        P, V = at(g), (at(g + 0.2) - at(g - 0.2)) / 0.4
        air = (P[..., 2] > 10).all(1); e = np.flatnonzero(np.diff(np.r_[0, air.astype(int), 0])).reshape(-1, 2)
        a, b = e[np.argmax(e[:, 1] - e[:, 0])]
        P, V = P[a:b], V[a:b]
        c = (P[..., :2].reshape(-1, 2).min(0) + P[..., :2].reshape(-1, 2).max(0)) / 2
        P[..., :2] += 750 - c; P[..., 2] += 75
        np.savez_compressed(f"real_traj/{fl}.npz", P=P.astype("f4"), V=V.astype("f4"))
        sp = np.linalg.norm(V, axis=2)
        print(f"{fl}: airborne {len(P) * 0.5:.0f} s, speed mean {sp.mean():.2f} p99 {np.quantile(sp, .99):.1f} max {sp.max():.1f} m/s, "
              f"extent {np.ptp(P[..., 0]):.0f} x {np.ptp(P[..., 1]):.0f} m")


def run():
    os.environ["OUT"] = tempfile.mkdtemp(); sys.argv = [sys.argv[0], "none"]
    import torch, run_v6 as R, analysis_v5 as A, uav_swarm_sim as sim, data_torch as dt, extra_v6 as x6
    from sklearn.ensemble import HistGradientBoostingRegressor
    R.W = 8; torch.set_num_threads(int(os.environ.get("THREADS", "2"))); SUF = os.environ.get("SUF", "")
    ONLY = os.environ.get("JOBS", "").split(",") if os.environ.get("JOBS") else None      # e.g. link:0:6mps_circular
    cur = {}
    z4, z5 = zipfile.ZipFile("checkpoints_v4.zip"), zipfile.ZipFile("checkpoints_logs_v5_spatial.zip")
    z6 = zipfile.ZipFile("results_v6/checkpoints_v6.zip")
    v5 = pd.read_csv("results_v5/results_v5_all_runs.csv", low_memory=False)

    def episode(mobility, seed, **over):
        """generate_episode with the recorded positions instead of a mobility model (same channel, link and label code)."""
        P, V = cur["P"].astype(float), cur["V"].astype(float)
        cfg = {**sim.DEFAULT_CFG, "mobility": "real", "seed": seed, "T": len(P) * 0.5, **over}
        rng = np.random.default_rng(seed)
        dist, ls, me, iu, ju = sim.simulate_channel(P, cfg, rng)
        raw = ls >= cfg["snr_th_db"]; up = sim.debounce(raw, cfg["break_steps"])
        life, cens = sim.residual_lifetime(up, cfg)
        Po, Vo = P + rng.normal(0, cfg["obs_pos_std"], P.shape), V + rng.normal(0, cfg["obs_vel_std"], V.shape)
        let = sim.link_expiration_time(Po, Vo, iu, ju, sim.comm_range(cfg), cfg)
        n = len(P) - int(cfg["horizon"] / cfg["dt"]) - 1; c = lambda x: x[:n]
        return dict(cfg=cfg, pos=c(P), vel=c(V), pos_obs=c(Po), vel_obs=c(Vo), dist=c(dist), snr_ls=c(ls), snr_meas=c(me), up=c(up),
                    hello=c(raw), life=c(life), censored=c(cens), let=c(let), iu=iu, ju=ju)
    dt.generate_episode = episode

    def bank(fl, pt, shadow):
        cur.update(np.load(f"real_traj/{fl}.npz"))
        return dt.EpisodeBank("real", range(5), device="cpu", seed0=70_000, pt_dbm=pt, shadow_model=shadow)

    rows, ev, info = [], [], []

    def lofo(shadow, pt):
        """Reference: GBT trained on the other three flights (200,000 samples each), no absolute positions."""
        cols, XY = x6.columns("noAbsPos"), {}
        rng = np.random.default_rng(0)
        for fl in FL:
            b = bank(fl, pt, shadow); X, y = [], []
            for k in range(5):
                F = R.gbt_xy(b, k)[7:]; i = np.argwhere(b.up[k, 7:].numpy()); i = i[rng.choice(len(i), min(40_000, len(i)), replace=False)]
                X.append(F[i[:, 0], i[:, 1]][:, cols]); y.append(b.life[k, 7:].numpy()[i[:, 0], i[:, 1]])
            XY[fl] = np.concatenate(X), np.concatenate(y)
        for fl in FL:
            X, y = (np.concatenate([XY[f][q] for f in FL if f != fl]) for q in (0, 1))
            g = HistGradientBoostingRegressor(loss="absolute_error", random_state=0, **R.GBT_DEFAULT).fit(X, y)
            b = bank(fl, pt, shadow); q = np.zeros_like(b.let, dtype="f4"); life, cens, up = b.life.numpy(), b.cens.numpy(), b.up.numpy()
            for k in range(5):
                F = R.gbt_xy(b, k)[7:]; u = up[k, 7:]; q[k, 7:][u] = np.clip(g.predict(F[u][:, cols]), 0, 60)
            r = R.score(q, b, "GBT-LOFO", shadow, 0, dict(trained="flights", flight=fl, pt=pt))
            for k, x in enumerate(r):
                m = up[k, 7:] & ~cens[k, 7:]; x["bias"] = float((q[k, 7:][m] - life[k, 7:][m]).mean())
            rows.extend(r); print("lofo", shadow, fl, "done", flush=True)
            pd.DataFrame(rows).to_csv("results_v7/real_trajectories" + SUF + ".csv", index=False)

    for shadow, pt in [("link", 0.0), ("spatial", 0.0), ("link", -5.0), ("link", 5.0)]:
        tag = "main" if shadow == "link" else "spatial"
        if ONLY and ONLY != ["lofo"] and not any(o.startswith(f"{shadow}:{pt:g}:") for o in ONLY): continue
        if ONLY == ["lofo"]:
            if pt == 0: lofo(shadow, pt)
            continue
        for fl in FL:
            if ONLY and f"{shadow}:{pt:g}:{fl}" not in ONLY: continue
            b = bank(fl, pt, shadow)
            up, cens, life = b.up.numpy(), b.cens.numpy(), b.life.numpy()
            info.append(dict(shadow=shadow, pt=pt, flight=fl, T=b.T * .5, R=sim.comm_range(b.cfg), degree=2 * up.sum(2).mean() / 30,
                             cens=cens[up].mean(), pos5=((life <= 5) & up & ~cens).sum() / up.sum(), breaks=(up[:, :-1] & ~up[:, 1:]).sum() / 5))
            for mob in (("rpgm", "gm", "rwp") if (pt, shadow) == (0, "link") else ("rpgm",)):
                kp = v5[(v5.setting == tag) & v5.file.str.contains(f"_{mob}_") & (v5.method == "KF-LET")].iloc[0]
                cal = v5[(v5.setting == tag) & v5.file.str.contains(f"_{mob}_") & (v5.method == "LET-cal")].iloc[0]
                P = {("KF-LET", 0): R.kf_pred(b, float(kp.tau), float(kp.q)),
                     ("LET-cal", 0): np.clip(cal.cal_a + cal.cal_b * b.let, 0, 60).astype("f4")}
                if mob == "rpgm":
                    P[("LET", 0)] = b.let.astype("f4"); P[("LET-SNR", 0)] = R.letsnr_bank(b)
                for s in ((0, 1, 2) if mob == "rpgm" and pt == 0 else (0,)):      # other training sets, sensitivity: seed 0
                    g = z4.read(f"ck/main_{mob}_GBT_s{s}.pkl") if tag == "main" else z6.read(f"ckpt/ref-spatial_{mob}_GBT_s{s}.pkl")
                    P[("GBT", s)] = R.gbt_pred(pickle.loads(g), b)
                    for nm in (["MLP", "LSTM", "StaticGNN", "StaticGNN-noagg", "STGNN"] if tag == "main" and pt == 0 else ["LSTM", "StaticGNN"] + (["StaticGNN-noagg"] if pt == 0 else [])):
                        m = R.build(nm, b); f = f"{tag}_{mob}_{nm}_s{s}.pt"
                        z = z4 if tag == "main" else z5
                        sd = torch.load(io.BytesIO(z.read([x for x in z.namelist() if x.endswith("/" + f) or x == f][0])), map_location="cpu")
                        m.load_state_dict({k: v for k, v in sd.items() if k not in ("iu", "ju")}, strict=False)
                        P[(nm.replace("STGNN", "ST-GNN"), s)] = R.predict(m, b, bs=32)
                for (nm, s), p in P.items():
                    r = R.score(p, b, nm, shadow, s, dict(trained=mob, flight=fl, pt=pt))
                    for k, x in enumerate(r):
                        m = up[k, 7:] & ~cens[k, 7:]; x["bias"] = float((p[k, 7:][m] - life[k, 7:][m]).mean())
                    rows += r
                if (pt, shadow, mob) != (0, "link", "rpgm"): continue
                e = A.event_metrics({**{f"{n}|{s}": p for (n, s), p in P.items()}, "_up": up, "_cens": cens, "Oracle": life}, fl)
                ev += [dict(x, trained=mob, shadow=shadow, pt=pt) for x in e]
            print(shadow, pt, fl, "done", flush=True)
            pd.DataFrame(rows).to_csv("results_v7/real_trajectories" + SUF + ".csv", index=False)
            pd.DataFrame(ev).to_csv("results_v7/real_trajectories_events" + SUF + ".csv", index=False)
            pd.DataFrame(info).to_csv("results_v7/real_trajectories_info" + SUF + ".csv", index=False)


prepare(sys.argv[2]) if MODE == "prepare" else run()
