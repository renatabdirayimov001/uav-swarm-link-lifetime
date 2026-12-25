"""
Packet-level evaluation, step 3: summary tables.

    python packet_level/aggregate.py   ->  packet_level/results/summary.csv, paired.csv (and printed)

summary.csv: mean and 95% CI over (episode, seed) of every metric, per scenario (setting/N), mobility and variant.
paired.csv : paired differences over (episode, seed) of every variant with respect to OLSR, PAR-None and PAR-LET
             (mean, 95% CI, two-sided Wilcoxon signed-rank p-value).
"""
import os, sys
import numpy as np, pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
IN = os.environ.get("IN", f"{HERE}/results/pkt_results.csv")
OUTD = os.path.dirname(IN)
METRICS = ["delivery_ratio_conn", "delivery_ratio", "rx", "delay_ms", "hops", "overhead_kbps", "ctrl_kbps", "ext_kbps",
           "mac_final_fail", "stale_route_frac", "route_changes"]

d = pd.read_csv(IN, keep_default_na=False)
d["variant"] = np.where(d.proto == "pred", "PAR-" + d.pred, d.proto.str.upper())
d["scenario"] = d.trace.str.split("_").str[0]
d["mobility"] = d.trace.str.split("_").str[1]
d["unit"] = d.trace + "_s" + d.seed.astype(str)
order = ["OLSR", "AODV", "PAR-None", "PAR-LET", "PAR-KF-LET", "PAR-GBT", "PAR-StaticGNN", "PAR-Oracle"]


def ci(x):
    x = np.asarray(x, float)
    if len(x) < 2: return np.nan
    return stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))


rows = []
for (sc, mob, v), g in d.groupby(["scenario", "mobility", "variant"]):
    r = dict(scenario=sc, mobility=mob, variant=v, n=len(g))
    for m in METRICS:
        r[m] = g[m].mean(); r[m + "_ci"] = ci(g[m])
    rows.append(r)
S = pd.DataFrame(rows)
S["variant"] = pd.Categorical(S.variant, order)
S = S.sort_values(["scenario", "mobility", "variant"])
S.to_csv(f"{OUTD}/summary.csv", index=False)

prow = []
for (sc, mob), g in d.groupby(["scenario", "mobility"]):
    P = g.pivot_table(index="unit", columns="variant", values=METRICS)
    for ref in ("OLSR", "PAR-None", "PAR-LET"):
        for v in order:
            if v == ref or ("delivery_ratio_conn", v) not in P.columns or ("delivery_ratio_conn", ref) not in P.columns:
                continue
            r = dict(scenario=sc, mobility=mob, variant=v, reference=ref)
            for m in ["delivery_ratio_conn", "rx", "delay_ms", "overhead_kbps", "mac_final_fail"]:
                x = (P[(m, v)] - P[(m, ref)]).dropna()
                r[m + "_diff"] = x.mean(); r[m + "_ci"] = ci(x)
                r[m + "_rel_%"] = 100 * x.mean() / P[(m, ref)].mean() if P[(m, ref)].mean() else np.nan
                try:
                    r[m + "_p"] = stats.wilcoxon(x).pvalue if len(x) >= 6 and np.any(x != 0) else np.nan
                except ValueError:
                    r[m + "_p"] = np.nan
            r["n"] = len(x)
            prow.append(r)
Pd = pd.DataFrame(prow)
Pd.to_csv(f"{OUTD}/paired.csv", index=False)

pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(S[["scenario", "mobility", "variant", "n", "delivery_ratio_conn", "delivery_ratio_conn_ci", "delay_ms",
         "overhead_kbps", "mac_final_fail", "stale_route_frac"]].round(3).to_string(index=False))
print()
if len(Pd):
    print(Pd[["scenario", "mobility", "variant", "reference", "n", "delivery_ratio_conn_rel_%", "delivery_ratio_conn_p",
              "delay_ms_diff", "overhead_kbps_diff"]].round(3).to_string(index=False))
print(f"\nwritten: {OUTD}/summary.csv, {OUTD}/paired.csv")
