"""
Packet-level evaluation, step 1: export episodes and predictions for ns-3.

For every (mobility, test episode) this script writes a folder
    traces/<setting>_<mobility>_ep<k>/
with little-endian float32 binary files that the ns-3 scenario (fanet_pkt.cc) reads:
    meta.txt          N, M, T, dt, iu/ju pair list, channel parameters
    pos.bin           (T, N, 3)  true UAV positions [m]
    loss.bin          (T, M)     large-scale loss  PL + shadowing [dB]  (SNR = Pt - loss - noise)
    pred_<P>.bin      (T, M)     predicted residual lifetime [s] of predictor P (0 if the link is not active)
Predictors: LET, KF-LET, GBT, StaticGNN, Oracle (true residual lifetime).

The episodes, features and checkpoints are exactly those of the paper (same seeds, code v6).
Run from the repository root:
    python packet_level/pkt_export.py                 # main setting, 3 mobility models, test episodes 18-46
    EPISODES=18-20 python packet_level/pkt_export.py  # fewer episodes
    N_UAV=50 python packet_level/pkt_export.py        # denser swarm, 50 UAVs
"""
import os, sys, zipfile, pickle, io, time
import numpy as np, pandas as pd, torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
os.chdir(ROOT)
import uav_swarm_sim as sim, baselines as bl, data_torch as dt, extra as ex
from data_torch import EpisodeBank, FN, FE
from models import STGNN

SETTING = os.environ.get("SETTING", "main")            # main | spatial
MOBILITY = os.environ.get("MOBILITY", "gm,rpgm,rwp").split(",")
a, b = os.environ.get("EPISODES", "18-46").split("-")
EPISODES = list(range(int(a), int(b) + 1))
OUT = os.environ.get("TRACES", "packet_level/traces")
W, H, SEED = 8, 60.0, 0
OVER = dict({"main": {}, "spatial": dict(shadow_model="spatial")}[SETTING])
N_UAV = int(os.environ.get("N_UAV", "30"))     # 30 = paper; 50 = denser swarm (predictors used without retraining)
if N_UAV != 30: OVER["n_uav"] = N_UAV
TAG = SETTING if N_UAV == 30 else f"{SETTING}-N{N_UAV}"
torch.set_num_threads(max(1, os.cpu_count() or 1))

CK = "results_v6/checkpoints_v6.zip"
best = pd.read_csv("results_v6/results_v6_best_configs.csv")
kft = pd.read_csv("results_v6/results_v6_kf_tuning.csv")


def load_ckpt(name):
    with zipfile.ZipFile(CK) as z:
        return z.read("ckpt/" + name)


def kf_params(mob):
    t = kft[kft.file == f"ref-{SETTING}_{mob}_kf_tuning.csv"]
    r = t.loc[t.val_MAE.idxmin()]
    return float(r.tau), float(r.q)


def gnn_model(bank, mob):
    r = best[(best.setting == SETTING) & (best.mobility == mob) & (best.method == "StaticGNN")].iloc[0]
    m = STGNN(FN, FE, H, bank.N, bank.iu, bank.ju, d=int(r.d), layers=int(r.layers), temporal=False)
    sd = torch.load(io.BytesIO(load_ckpt(f"final-{SETTING}_{mob}_StaticGNN_s{SEED}.pt")), map_location="cpu")
    m.load_state_dict({k: v for k, v in sd.items() if k not in ("iu", "ju")}, strict=False)
    return m.eval()


def predict_nn(model, bank, bs=64):
    idx = bank.index(W)
    pred = np.zeros((len(bank.episodes), bank.T, bank.M), np.float32)
    with torch.no_grad():
        for k in range(0, len(idx), bs):
            bb = idx[k:k + bs]
            node, edge, up, hel, *_ = bank.batch(bb, W)
            pred[bb[:, 0], bb[:, 1]] = model(node, edge, up, hel, bank.iu, bank.ju).float().numpy()
    return pred


def gbt_pred(g, bank):
    out = np.zeros((len(bank.episodes), bank.T, bank.M), np.float32)
    for k in range(len(bank.episodes)):
        nf = bank.node[k].numpy(); ef = bank.edge[k].float().numpy()
        F = ex.gbt_features(nf, ef, bank.iu.numpy(), bank.ju.numpy(), W, bank.raw[bank.episodes[k]]["miss"])
        u = bank.up[k].numpy().copy(); u[:W - 1] = False
        out[k][u] = np.clip(g.predict(F[u]), 0, H)
    return out


def kf_pred(bank, tau, q):
    out = []
    for e in bank.episodes:
        raw = bank.raw[e]
        kf = bl.kf_let(raw["pos_obs"], raw["vel_obs"], bank.iu.numpy(), bank.ju.numpy(),
                       sim.comm_range(raw["cfg"]), raw["cfg"], tau, q)
        miss = raw["miss"]
        out.append(np.maximum(dt.hold_prev(kf, miss) - dt.miss_age(miss) * raw["cfg"]["dt"], 0))
    return np.stack(out).astype(np.float32)


def main():
    for mob in MOBILITY:
        t0 = time.time()
        bank = EpisodeBank(mob, EPISODES, device="cpu", **OVER)
        up = bank.up.numpy()
        preds = {"LET": bank.let.astype(np.float32),
                 "KF-LET": kf_pred(bank, *kf_params(mob)),
                 "GBT": gbt_pred(pickle.loads(load_ckpt(f"ref-{SETTING}_{mob}_GBT_s{SEED}.pkl")), bank),
                 "StaticGNN": predict_nn(gnn_model(bank, mob), bank),
                 "Oracle": bank.life.numpy().astype(np.float32)}
        for k, e in enumerate(EPISODES):
            ep = sim.generate_episode(mobility=mob, seed=10_000 + e, **OVER)   # same episode as in the bank
            cfg = ep["cfg"]
            assert np.array_equal(ep["up"], up[k]), "episode mismatch"
            loss = cfg["pt_dbm"] - ep["snr_ls"] - sim.noise_dbm(cfg)          # PL + shadowing [dB]
            d = f"{OUT}/{TAG}_{mob}_ep{e}"
            os.makedirs(d, exist_ok=True)
            ep["pos"].astype("<f4").tofile(f"{d}/pos.bin")
            loss.astype("<f4").tofile(f"{d}/loss.bin")
            for name, p in preds.items():
                q = np.where(up[k], np.clip(p[k], 0, H), 0).astype("<f4")
                q[:W - 1] = np.where(up[k][:W - 1], preds["LET"][k][:W - 1], 0)   # warm-up: LET
                q.tofile(f"{d}/pred_{name}.bin")
            T, N, _ = ep["pos"].shape
            with open(f"{d}/meta.txt", "w") as f:
                f.write(f"N {N}\nM {len(ep['iu'])}\nT {T}\ndt {cfg['dt']}\n")
                f.write(f"pt_dbm {cfg['pt_dbm']}\nnoise_dbm {sim.noise_dbm(cfg)}\nsnr_th_db {cfg['snr_th_db']}\n")
                f.write(f"rician_k_db {cfg['rician_k_db']}\nfc {cfg['fc']}\nbw {cfg['bw']}\nnf_db {cfg['nf_db']}\n")
                r = best[(best.setting == SETTING) & (best.mobility == mob) & (best.method == "StaticGNN")].iloc[0]
                f.write(f"gnn_d {int(r.d)}\ngnn_layers {int(r.layers)}\n")
                f.write("pairs " + " ".join(f"{i},{j}" for i, j in zip(ep["iu"], ep["ju"])) + "\n")
        print(f"{TAG}/{mob}: {len(EPISODES)} episodes exported in {time.time() - t0:.0f} s", flush=True)


if __name__ == "__main__":
    main()
