# Packet-level evaluation in ns-3 (code v7)

Evaluates the residual link lifetime predictors of the paper inside a packet-level FANET routing protocol,
with real Hello/TC control traffic, IEEE 802.11 contention and collisions, inference latency and the
communication overhead of the predictor inputs.

## Method

* **Trace-driven, same episodes as the paper.** `pkt_export.py` regenerates the test episodes (same seeds,
  simulator v6) and writes, per episode, the UAV trajectories, the large-scale A2A loss (path loss + shadowing)
  of every pair and the predictions of LET, KF-LET, GBT, StaticGNN (published checkpoints) and the oracle.
* **PHY/MAC (ns-3.44).** IEEE 802.11g ad hoc at 12 Mb/s, 10 dBm, noise figure 7 dB. Large-scale loss updated
  every 0.5 s from the trace (`MatrixPropagationLossModel`); per-frame Nakagami-m fading with m matched to the
  Rician K-factor of the paper (K = 7.6 dB, m = 3.65). Receiver sensitivity = noise + 10 dB, so a frame can be
  received only when the instantaneous SNR reaches the link threshold of the paper.
* **Routing variants.**
  * `OLSR` (Hello 0.5 s, TC 2 s) and `AODV` (Hello 0.5 s, allowed Hello loss 2): standard ns-3 implementations.
  * `PAR-<predictor>`: predictor-aware routing on the OLSR control plane. Every 0.1 s each node recomputes,
    from its own OLSR link, two-hop and topology sets, a lifetime-constrained shortest path to every flow
    destination: cost = hops + 2 for every link predicted to break within 5 s; ties are broken by the larger
    bottleneck lifetime; the incumbent next hop is kept unless another neighbour is strictly better.
    One-hop links use the current prediction, links learnt from Hello/TC messages use the prediction at the
    reception time minus the elapsed time. Routes are installed as host routes with priority over OLSR
    (OLSR remains the fallback). The prediction used at time t is the one available at t - latency.
  * `PAR-None`: the same mechanism with a constant lifetime (pure hop count). It separates the effect of the
    prediction from the effect of the PAR mechanism.
* **Inference latency.** Median per-slot latency measured in the paper on a two-core CPU
  (GBT 1.82 ms, StaticGNN 2.03 ms; LET, KF-LET closed form).
* **Communication overhead.** OLSR/AODV control traffic is measured. The predictor inputs are a 28-byte Hello
  extension (position, velocity, timestamp); StaticGNN additionally sends its node embedding (2d bytes,
  float16, d from the selected configuration). By default the extension is counted as piggybacked on the
  OLSR Hello; `EXT_MODE=frame` transmits it as a separate broadcast frame (worst case).
* **Traffic.** 10 CBR flows (4 packets/s, 512 B) between random node pairs, identical for every variant
  for a given seed, from t = 20 s to the end of the 600-s episode.
* **Metrics.** Delivery ratio over the packets generated while source and destination are connected in the
  large-scale graph (`delivery_ratio_conn`, the main metric), delivered packets, end-to-end delay, hop count,
  routing overhead (kb/s), MAC retry-limit failures, fraction of route decisions whose next-hop link is
  actually down, number of route changes.

## Known simplifications

* Episode 17 was used to develop and debug the PAR mechanism. It is therefore excluded from the evaluation,
  which uses episodes 18-46 only.
* The predictions are computed from the Hello receptions of the paper's simulator, not from the Hellos received
  in ns-3; Hellos lost to collisions in ns-3 affect the OLSR sets but not the predictor inputs.
* PAR needs the predicted lifetime of remote links. One byte per advertised neighbour in Hello and TC messages is
  counted (upper bound: a quarter of the OLSR control bytes).
* In the default piggyback mode the additional bytes are added to the reported overhead but do not occupy air time;
  `EXT_MODE=frame` transmits the predictor inputs as real frames.
* 802.11 acknowledgements, ARP and MAC overhead are simulated but not included in the reported routing overhead.

## Running

```
pip install ns3==3.44.post0
bash packet_level/build.sh
python packet_level/pkt_export.py                       # 30 UAVs: 3 mobility models x episodes 18-46
N_UAV=50 EPISODES=18-32 python packet_level/pkt_export.py   # 50 UAVs (predictors not retrained)
MAX_HOURS=9 python packet_level/run_all.py              # all variants, resumable
python packet_level/aggregate.py                        # results/summary.csv, results/paired.csv
```
`packet_level_kaggle.ipynb` runs all steps on Kaggle (CPU). One run takes about 10-50 s with 30 UAVs and
60-220 s with 50 UAVs on one CPU core, depending on the mobility model.
