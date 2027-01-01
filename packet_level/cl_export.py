"""Closed-loop packet-level evaluation, step 1: export episodes and models for ns-3.

    python packet_level/cl_export.py                             # 30 UAVs, validation 14-16 and test 18-46
    N_UAV=50 EPISODES=18-32 python packet_level/cl_export.py

Writes traces_cl/<main|main-N50>_<mobility>_ep<k>/ (true positions, large-scale loss, GNSS readings, true lifetime for the
oracle) and models_cl/gbt_<mobility>.bin, gnn_<mobility>.bin: the published v6 checkpoints trained with realistic Hello
reception (hello_model="fading", seed 0), because in ns-3 a Hello is also lost by fading. Nothing is retrained.
"""
import os, sys, io, zipfile, pickle, time
import numpy as np, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT); os.chdir(ROOT)
import uav_swarm_sim as sim
N_UAV = int(os.environ.get("N_UAV", "30"))
EPS = []
for part in os.environ.get("EPISODES", "14-16,18-46").split(","):
    a, b = (part.split("-") * 2)[:2]; EPS += list(range(int(a), int(b) + 1))
MOB = os.environ.get("MOBILITY", "gm,rpgm,rwp").split(",")
OUT, MOD = f"{HERE}/traces_cl", f"{HERE}/models_cl"


def export_models():
    os.makedirs(MOD, exist_ok=True)
    z = zipfile.ZipFile("results_v6/checkpoints_v6.zip")
    nt = np.dtype([("thr", "<f4"), ("val", "<f4"), ("feat", "<i4"), ("left", "<i4"), ("right", "<i4"), ("leaf", "<i4")])
    for mob in MOB:
        g = pickle.loads(z.read(f"ckpt/fading_{mob}_GBT_s0.pkl"))
        roots, nodes, k = [], [], 0
        for it in g._predictors:
            n = it[0].nodes; a = np.zeros(len(n), nt)
            t32 = n["num_threshold"].astype(np.float32)                                    # x <= t for float32 x:
            a["thr"] = np.where(t32.astype(np.float64) > n["num_threshold"], np.nextafter(t32, np.float32(-np.inf)), t32)   # round down
            a["val"], a["feat"], a["left"], a["right"], a["leaf"] = n["value"], n["feature_idx"], n["left"], n["right"], n["is_leaf"]
            roots.append(k); nodes.append(a); k += len(n)
        with open(f"{MOD}/gbt_{mob}.bin", "wb") as f:
            f.write(np.float32(np.ravel(g._baseline_prediction)[0]).tobytes())
            f.write(np.array([len(roots), k], "<i4").tobytes() + np.array(roots, "<i4").tobytes() + np.concatenate(nodes).tobytes())
        sd = torch.load(io.BytesIO(z.read(f"ckpt/fading_{mob}_StaticGNN_s0.pt")), map_location="cpu")
        sd = {n: v for n, v in sd.items() if n not in ("iu", "ju")}
        layers = 1 + max(int(n.split(".")[1]) for n in sd if n.startswith("gat."))
        with open(f"{MOD}/gnn_{mob}.bin", "wb") as f:
            f.write(np.array([sd["enc.weight"].shape[0], layers, len(sd)], "<i4").tobytes())
            for n, v in sd.items():
                w = v.numpy().astype("<f4"); w = w if w.ndim == 2 else w.reshape(-1, 1)
                f.write(np.array([len(n)], "<i4").tobytes() + n.encode() + np.array(w.shape, "<i4").tobytes() + w.tobytes())


def main():
    export_models()
    tag = "main" if N_UAV == 30 else f"main-N{N_UAV}"
    for mob in MOB:
        t0 = time.time()
        for e in EPS:
            ep = sim.generate_episode(mobility=mob, seed=10_000 + e, n_uav=N_UAV); cfg = ep["cfg"]
            d = f"{OUT}/{tag}_{mob}_ep{e}"; os.makedirs(d, exist_ok=True)
            for n, x in dict(pos=ep["pos"], loss=cfg["pt_dbm"] - ep["snr_ls"] - sim.noise_dbm(cfg), pos_obs=ep["pos_obs"],
                             vel_obs=ep["vel_obs"], pred_Oracle=np.where(ep["up"], ep["life"], 0)).items():
                x.astype("<f4").tofile(f"{d}/{n}.bin")
            T, N, _ = ep["pos"].shape
            with open(f"{d}/meta.txt", "w") as f:
                f.write(f"N {N}\nM {len(ep['iu'])}\nT {T}\ndt {cfg['dt']}\npt_dbm {cfg['pt_dbm']}\nnoise_dbm {sim.noise_dbm(cfg)}\n"
                        f"snr_th_db {cfg['snr_th_db']}\nrician_k_db {cfg['rician_k_db']}\n")
                f.write("pairs " + " ".join(f"{i},{j}" for i, j in zip(ep["iu"], ep["ju"])) + "\n")
        print(f"{tag}/{mob}: {len(EPS)} episodes in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
