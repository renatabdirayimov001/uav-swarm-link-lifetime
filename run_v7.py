"""
Experiments of the fourth revision (code v7, GPU).

  python run_v7.py check      # smoke test, 2-5 min
  python run_v7.py spatial    # spatial shadowing: MLP, ST-GNN (missing in v5), and the three new baselines
  python run_v7.py main       # main configuration: the three new baselines
  python run_v7.py std4       # shadowing std 4 dB: every predictor RETRAINED, all three mobility models
  python run_v7.py pack       # zip the results
  python run_v7.py all        # spatial, main, std4, pack

New baselines
  DeepHit    discrete-time survival model (Lee et al., AAAI 2018): the inputs and hidden layers of the MLP, a softmax over
             the 120 slots of the horizon plus "survives the horizon", likelihood + ranking loss. Censored links enter
             the likelihood through the survival probability. Point prediction: median lifetime.
  KF-LSTM    Kalman-filter LET corrected by an LSTM that learns its residual (adapted from the prediction stage of
             Huang et al., Vehicular Communications 2026, to the target of this paper)
  LSTM-LET   LSTM on the kinematic Hello data trained on the geometric LET (adapted from the prediction stage of
             LPMD-GPSR, Dong and Tang, Computer Communications 2026); evaluated against the true lifetime
The last two are adaptations written for this benchmark, not the authors' code.

Data, episodes, optimiser, early stopping and test episodes are those of run_v6.py. Every finished run is a CSV file in
OUT/runs, so the script can be stopped and started again. MAX_HOURS: no new run is started after this time.
"""
import os, sys, time, itertools, copy, zipfile, glob, pickle
MODE = sys.argv[1] if len(sys.argv) > 1 else "check"
os.environ.setdefault("OUT", "out_v7_quick" if MODE == "check" else "out_v7")
sys.argv = [sys.argv[0], "check" if MODE == "check" else "v7"]
import numpy as np, pandas as pd, torch
import torch.nn as nn, torch.nn.functional as F
import run_v6 as R, data_torch as dt, uav_swarm_sim as sim
from models import mlp, held_pair_feats, plain_huber
from data_torch import FN, FE, EpisodeBank

OUT, DEV, H, W, SEEDS = R.OUT, R.DEV, R.H, 8, R.SEEDS
MOBILITY = R.MOBILITY
MAX_HOURS = float(os.environ.get("MAX_HOURS", "1e9"))
T0 = float(os.environ.get("T_START", time.time()))                # shared by the processes of one session
STD4 = dict(shadow_std=4.0)
OVER = {"main": {}, "spatial": dict(shadow_model="spatial"), "std4": STD4}
NEW = ["DeepHit", "KF-LSTM", "LSTM-LET"]
K = 120                                       # slots in the horizon (0.5 s)


# ------------------------------------------------------------------ banks with the extra inputs of the new baselines
_true = {}
_gen = sim.generate_episode


def _gen_keep(**kw):
    """generate_episode that also keeps the noise-free LET (training target of LSTM-LET)."""
    ep = _gen(**kw)
    _true[kw["seed"]] = sim.link_expiration_time(ep["pos"], ep["vel"], ep["iu"], ep["ju"], sim.comm_range(ep["cfg"]),
                                                 ep["cfg"]).astype(np.float32)
    return ep


dt.generate_episode = _gen_keep


def make_banks(setting, mob):
    t0, b = time.time(), {}
    for k, eps in (("tr", R.TRAIN), ("va", R.VAL), ("te", R.TEST)):
        _true.clear()
        b[k] = EpisodeBank(mob, eps, device=DEV, **OVER[setting])
        b[k].true_let = torch.as_tensor(np.stack([_true[10_000 + e] for e in eps]), device=DEV)
    R.log(f"  episodes {setting}/{mob} generated in {time.time() - t0:.0f} s")
    return b


def add_kf(setting, mob, b):
    """KF-LET with (tau, q) tuned on the validation episodes; stored for KF-LSTM and scored as a predictor."""
    f = f"{OUT}/runs/{setting}_{mob}_kf_tuning.csv"
    if os.path.exists(f):
        kt = pd.read_csv(f); r = kt.loc[kt.val_MAE.idxmin()]; tau, q = float(r.tau), float(r.q)
    else:
        tau, q, kt = R.tune_kf(b["va"]); kt.to_csv(f, index=False)
    for x in b.values():
        x.kf = torch.as_tensor(R.kf_pred(x, tau, q), device=DEV)
    return tau, q


# ------------------------------------------------------------------ new models
class DeepHit(nn.Module):
    def __init__(self, d=128, layers=3):
        super().__init__()
        self.net = mlp(FE + 2 * FN, d, K + 1, depth=layers)

    def logits(self, node, edge, up, hel, iu, ju):
        pn = held_pair_feats(node[:, -2:], up[:, -1:], hel[:, -1:], iu, ju)[:, -1]
        return self.net(torch.cat([edge[:, -1], pn], -1))                     # (B, M, K+1)

    def forward(self, node, edge, up, hel, iu, ju, extra=None):
        cdf = torch.softmax(self.logits(node, edge, up, hel, iu, ju).float(), -1)[..., :K].cumsum(-1)
        k = (cdf < 0.5).sum(-1)                                               # first slot with CDF >= 0.5
        kk = k.clamp(max=K - 1)
        c1 = cdf.gather(-1, kk[..., None])[..., 0]
        c0 = torch.where(kk > 0, cdf.gather(-1, (kk - 1).clamp(min=0)[..., None])[..., 0], torch.zeros_like(c1))
        med = 0.5 * (kk + (0.5 - c0) / (c1 - c0).clamp(min=1e-6))             # linear inside the slot
        return torch.where(k >= K, torch.full_like(med, H), med.clamp(0, H))


def deephit_loss(logit, y, c, mask, alpha=0.2, sigma=0.1, n_rank=2048):
    lg, y, c = logit[mask].float(), y[mask], c[mask]
    if len(y) == 0: return logit.sum() * 0
    lp = F.log_softmax(lg, -1)
    slot = torch.where(c, torch.full_like(y, K), torch.round(y / 0.5) - 1).long().clamp(0, K)     # 0.5 s -> slot 0
    nll = -lp.gather(-1, slot[:, None]).mean()                                # censored at H: P(survive the horizon)
    i = torch.randint(len(y), (min(n_rank, len(y)),), device=y.device)
    cdf = lp[i].exp()[:, :K].cumsum(-1); s, ev = slot[i], ~c[i]
    Fi = cdf[:, s.clamp(max=K - 1)]                                           # F_a(slot_b), (a, b)
    own = torch.diagonal(Fi)
    comp = (ev[None, :] & (s[None, :] < s[:, None])).float()                  # b breaks before a
    rank = (comp * torch.exp((Fi - own[None, :]) / sigma)).sum() / comp.sum().clamp(min=1)
    return nll + alpha * rank


class LinkLSTM(nn.Module):
    """Two-layer LSTM per link. kind = 'kf': residual of the KF-LET (all Hello inputs + KF-LET);
    kind = 'let': kinematic Hello inputs only, target = geometric LET."""

    def __init__(self, kind, d=64):
        super().__init__()
        self.kind = kind
        fin = (FE + 1 if kind == "kf" else len(self.KIN)) + 2 * FN
        self.lstm = nn.LSTM(fin, d, num_layers=2, batch_first=True, dropout=0.1)
        self.head = mlp(d, d, 1)

    KIN = [0, 1, 2, 7, 8]                                                     # distance, radial / relative speed, flags

    def forward(self, node, edge, up, hel, iu, ju, extra=None):
        B, Wn, M, _ = edge.shape
        pn = held_pair_feats(node, up, hel, iu, ju)
        x = [edge, extra.unsqueeze(-1) / H, pn] if self.kind == "kf" else [edge[..., self.KIN], pn]
        x = torch.cat(x, -1).permute(0, 2, 1, 3).reshape(B * M, Wn, -1)
        h = self.lstm(x)[1][0][-1]
        o = self.head(h).view(B, M)
        return (extra[:, -1] + H * torch.tanh(o)).clamp(0, H) if self.kind == "kf" else H * torch.sigmoid(o)


def new_model(name):
    return DeepHit() if name == "DeepHit" else LinkLSTM("kf" if name == "KF-LSTM" else "let")


def kf_window(bank, idx):
    e = torch.as_tensor(idx[:, 0], device=DEV); t = torch.as_tensor(idx[:, 1], device=DEV)
    ts = t[:, None] - torch.arange(W - 1, -1, -1, device=DEV)[None]
    return bank.kf[e[:, None].expand_as(ts), ts]


@torch.no_grad()
def predict_new(model, bank, bs=64):
    model.eval()
    idx = bank.index(W); pred = np.zeros((len(bank.episodes), bank.T, bank.M), np.float32)
    for k in range(0, len(idx), bs):
        b = idx[k:k + bs]; node, edge, up, hel, *_ = bank.batch(b, W)
        pred[b[:, 0], b[:, 1]] = model(node, edge, up, hel, bank.iu, bank.ju, kf_window(bank, b)).float().cpu().numpy()
    return pred


def val_target_mae(pred, bank, name):
    """Model selection: uncensored-link MAE for the true lifetime (as for all models); LSTM-LET is selected on its own
    training target, because the original method never sees the true lifetime."""
    if name != "LSTM-LET": return R.val_mae(pred, bank)
    up = bank.up.cpu().numpy()[:, W - 1:]; y = bank.true_let.cpu().numpy()[:, W - 1:]
    return float(np.abs(pred[:, W - 1:][up] - y[up]).mean())


def train_new(name, seed, tr, va, tag):
    torch.manual_seed(seed); np.random.seed(seed)
    model = new_model(name).to(DEV)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=1)
    idx = tr.index(W); best, state, bad, hist = np.inf, None, 0, []
    for epoch in range(R.EPOCHS):
        model.train(); t0, tot, nb = time.time(), 0.0, 0
        perm = np.random.permutation(len(idx))
        for k in range(0, len(perm), R.BATCH):
            b = idx[perm[k:k + R.BATCH]]
            node, edge, up, hel, y, c, m = tr.batch(b, W)
            if name == "DeepHit":
                loss = deephit_loss(model.logits(node, edge, up, hel, tr.iu, tr.ju), y, c, m)
            else:
                if name == "LSTM-LET": y = tr.true_let[torch.as_tensor(b[:, 0], device=DEV), torch.as_tensor(b[:, 1], device=DEV)]
                loss = plain_huber(model(node, edge, up, hel, tr.iu, tr.ju, kf_window(tr, b)), y, c, m, H)
            if not torch.isfinite(loss): continue
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0); opt.step()
            tot += loss.item(); nb += 1
        v = val_target_mae(predict_new(model, va), va, name); sched.step(v)
        hist.append(dict(epoch=epoch, train_loss=tot / max(1, nb), val_MAE=v, sec=time.time() - t0))
        print(f"    {tag} ep{epoch:02d} loss {tot / max(1, nb):.3f} val {v:.3f} ({time.time() - t0:.0f}s)", flush=True)
        if v < best - 1e-3: best, state, bad = v, copy.deepcopy(model.state_dict()), 0
        else:
            bad += 1
            if bad >= R.PATIENCE: break
    pd.DataFrame(hist).to_csv(f"{OUT}/logs/{tag}.csv", index=False)
    if state is not None: model.load_state_dict(state)
    return model, best, len(hist)


# ------------------------------------------------------------------ one setting
def late(): return time.time() - T0 > MAX_HOURS * 3600


def run(setting, old, new, reference=False):
    """old: models of run_v6 (trained with its code), new: the baselines above, reference: LET, KF-LET, calibrated LET,
    SNR trend, SNR-corrected LET and GBT."""
    for mob in MOBILITY:
        f = lambda nm, s: f"{OUT}/runs/{setting}_{mob}_{nm}_s{s}.csv"
        todo = [(n, s) for s in SEEDS for n in list(old) + list(new) if not os.path.exists(f(n, s))]
        ref_todo = reference and not all(os.path.exists(x) for x in
                                         [f"{OUT}/runs/{setting}_{mob}_analytical.csv", f"{OUT}/runs/{setting}_{mob}_LET-SNR.csv"]
                                         + [f("GBT", s) for s in SEEDS])
        if (not todo and not ref_todo) or late(): continue
        R.log(f"=== {setting} / {mob}: {len(todo)} neural runs{' + references' if ref_todo else ''} ===")
        b = make_banks(setting, mob)
        if ref_todo:
            R.analytical_and_gbt(setting, b)
            g = f"{OUT}/runs/{setting}_{mob}_LET-SNR.csv"
            if not os.path.exists(g):
                pd.DataFrame(R.score(R.letsnr_bank(b["te"]), b["te"], "LET-SNR", setting, 0)).to_csv(g, index=False)
        if any(n in new for n, _ in todo): add_kf(setting, mob, b)
        for name, seed in todo:
            if late(): break
            if name in old:
                R.neural_runs(setting, b, [name], [seed]); continue
            t0, tag = time.time(), f"{setting}_{mob}_{name}_s{seed}"
            model, best, ep = train_new(name, seed, b["tr"], b["va"], tag)
            torch.save(model.state_dict(), f"{OUT}/ckpt/{tag}.pt")
            pd.DataFrame(R.score(predict_new(model, b["te"]), b["te"], name, setting, seed,
                                 dict(train_min=(time.time() - t0) / 60, val_MAE_best=best, epochs=ep))).to_csv(f(name, seed), index=False)
            R.log(f"  {tag} done in {(time.time() - t0) / 60:.1f} min (val {best:.3f})")
            del model; R.free_gpu()
        del b; R.free_gpu()


def pack():
    fs = [x for d in ("runs", "logs", "ckpt") for x in glob.glob(f"{OUT}/{d}/*")] + [f"{OUT}/progress.log"]
    with zipfile.ZipFile("results_v7_gpu.zip", "w", zipfile.ZIP_DEFLATED) as z:
        for x in fs: z.write(x)
    R.log(f"packed results_v7_gpu.zip ({os.path.getsize('results_v7_gpu.zip') / 2**20:.1f} MB)")


OLD5 = ["StaticGNN", "StaticGNN-noagg", "MLP", "STGNN", "LSTM"]
if __name__ == "__main__":
    R.log(f"run_v7 {MODE} | device {DEV} | out {OUT}")
    if MODE == "check":
        run("spatial", ["MLP"], NEW)
        run("std4", ["MLP"], ["DeepHit"], reference=True)
        d = pd.concat([pd.read_csv(x) for x in glob.glob(f"{OUT}/runs/*_s0.csv") + glob.glob(f"{OUT}/runs/*analytical.csv")])
        print(d.groupby(["setting", "method"])[["MAE", "MAE_all", "Cindex", "AUPRC_5"]].mean().round(3))
        R.log("CHECK PASSED")
    if MODE in ("spatial", "all"): run("spatial", ["MLP", "STGNN"], NEW)
    if MODE in ("main", "all"):    run("main", [], NEW)
    if MODE in ("std4", "all"):    run("std4", OLD5, ["DeepHit"], reference=True)
    if MODE in ("pack", "all"):    pack()
