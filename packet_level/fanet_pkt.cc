/*
 * Packet-level evaluation of residual link lifetime predictors in a FANET (ns-3.44).
 *
 * Trace-driven: UAV trajectories and the large-scale A2A loss (path loss + shadowing) of every pair are
 * read from the paper's simulator (pkt_export.py), so the episodes are identical to those of the paper.
 * Small-scale fading is applied per frame by ns-3 (Nakagami-m matched to the Rician K-factor).
 * PHY/MAC: IEEE 802.11g ad hoc, 12 Mb/s, receiver sensitivity = noise + SNR threshold, so a frame can be
 * received only when the instantaneous SNR reaches the link threshold of the paper.
 *
 * Routing variants (--proto):
 *   olsr   standard OLSR (RFC 3626), Hello 0.5 s, TC 2 s
 *   aodv   standard AODV, Hello 0.5 s, allowed Hello loss 2
 *   pred   predictor-aware routing (PAR): OLSR control plane (same Hello/TC exchange) + a lifetime-aware
 *          route selection that each node recomputes every slot from ITS OWN OLSR link and topology sets:
 *          widest path w.r.t. the predicted residual lifetime (ties: fewer hops). One-hop links use the
 *          current prediction; a remote link advertised in a TC message received at t_rx uses
 *          pred(t_rx) - (now - t_rx). Routes are installed as host routes in a static routing table with
 *          priority over OLSR, after a delay equal to the inference latency of the predictor (--latency_ms).
 *          The predictor inputs (position, velocity, optionally GNN embeddings) are carried by a Hello
 *          extension broadcast of --ext_bytes per node and Hello interval, sent as a separate frame
 *          (conservative: piggybacking on the OLSR Hello would cost less).
 *
 * Output: one CSV row per run appended to --out.
 */
#include "ns3/core-module.h"
#include "ns3/network-module.h"
#include "ns3/internet-module.h"
#include "ns3/mobility-module.h"
#include "ns3/wifi-module.h"
#include "ns3/propagation-module.h"
#include "ns3/applications-module.h"
#include "ns3/olsr-module.h"
#include "ns3/aodv-module.h"
#include "ns3/flow-monitor-module.h"

#include <chrono>
#include <functional>
#include <cmath>
#include <fstream>
#include <map>
#include <queue>
#include <random>
#include <tuple>
#include <set>
#include <sstream>

using namespace ns3;

// ------------------------------------------------------------------ trace data
static int N = 0, M = 0, T = 0;
static double DT = 0.5, PT_DBM = 10, NOISE_DBM = -94, SNR_TH = 10, K_DB = 7.6;
static std::vector<float> g_pos, g_loss, g_pred;
static std::vector<int> g_pi, g_pj;
static std::vector<std::vector<int>> g_pidx; // pair index of (i, j)

static std::vector<float> ReadBin(const std::string& f, size_t n)
{
    std::vector<float> v(n);
    std::ifstream in(f, std::ios::binary);
    NS_ABORT_MSG_IF(!in, "cannot open " << f);
    in.read(reinterpret_cast<char*>(v.data()), n * sizeof(float));
    NS_ABORT_MSG_IF((size_t)in.gcount() != n * sizeof(float), "short file " << f);
    return v;
}

static void ReadTrace(const std::string& dir, const std::string& pred)
{
    std::ifstream in(dir + "/meta.txt");
    NS_ABORT_MSG_IF(!in, "cannot open meta.txt in " << dir);
    std::string key;
    while (in >> key)
    {
        if (key == "N") in >> N;
        else if (key == "M") in >> M;
        else if (key == "T") in >> T;
        else if (key == "dt") in >> DT;
        else if (key == "pt_dbm") in >> PT_DBM;
        else if (key == "noise_dbm") in >> NOISE_DBM;
        else if (key == "snr_th_db") in >> SNR_TH;
        else if (key == "rician_k_db") in >> K_DB;
        else if (key == "pairs")
        {
            for (int m = 0; m < M; m++)
            {
                std::string s;
                in >> s;
                auto c = s.find(',');
                g_pi.push_back(std::stoi(s.substr(0, c)));
                g_pj.push_back(std::stoi(s.substr(c + 1)));
            }
        }
        else { std::string rest; std::getline(in, rest); }
    }
    g_pidx.assign(N, std::vector<int>(N, -1));
    for (int m = 0; m < M; m++) { g_pidx[g_pi[m]][g_pj[m]] = m; g_pidx[g_pj[m]][g_pi[m]] = m; }
    g_pos = ReadBin(dir + "/pos.bin", (size_t)T * N * 3);
    g_loss = ReadBin(dir + "/loss.bin", (size_t)T * M);
    if (pred == "None") g_pred.assign((size_t)T * M, 60.0f);   // lifetime-agnostic control: PAR = hop count
    else if (!pred.empty()) g_pred = ReadBin(dir + "/pred_" + pred + ".bin", (size_t)T * M);
}

static inline int Slot(double t) { return std::min(T - 1, std::max(0, (int)std::floor(t / DT + 1e-9))); }
static inline float Pred(int slot, int i, int j) { return g_pred[(size_t)slot * M + g_pidx[i][j]]; }
static inline bool LinkUpLS(int slot, int i, int j)  // large-scale SNR above threshold
{
    return PT_DBM - g_loss[(size_t)slot * M + g_pidx[i][j]] - NOISE_DBM >= SNR_TH;
}

#include "closed_loop.h"
// ------------------------------------------------------------------ globals
static NodeContainer g_nodes;
static Ptr<MatrixPropagationLossModel> g_matrix;
static std::map<uint32_t, int> g_ip2id; // IPv4 (host order) -> node index
static std::vector<Ipv4Address> g_addr;
static double g_latency = 0.0;          // inference latency [s]
static double g_tcHold = 6.0;           // OLSR TOP_HOLD_TIME = 3 x TC interval
static double g_nbHold = 1.5;           // OLSR NEIGHB_HOLD_TIME = 3 x Hello interval
static double g_update = 0.1;           // route recomputation period [s]
static uint64_t g_routeChanges = 0, g_staleRouteSlots = 0, g_routedSlots = 0, g_macFinalFail = 0;
static uint64_t g_ctrlPkts = 0, g_ctrlBytes = 0, g_extPkts = 0, g_extBytes = 0;
static std::vector<std::map<int, int>> g_nextHop; // current next hop per (node, destination)
static std::set<int> g_dests;                     // flow destinations (routes are installed for these)
static std::vector<std::pair<int, int>> g_flows;   // (source, destination)
static std::string g_metric = "lcsp";
static double g_delta = 5.0, g_penalty = 2.0, g_beta = 5.0;
static ClosedLoop g_cl;
static std::map<uint32_t, int> g_mac2id;

// per-slot update of the large-scale loss matrix
static void UpdateChannel(int slot)
{
    for (int m = 0; m < M; m++)
    {
        g_matrix->SetLoss(g_nodes.Get(g_pi[m])->GetObject<MobilityModel>(),
                          g_nodes.Get(g_pj[m])->GetObject<MobilityModel>(),
                          g_loss[(size_t)slot * M + m], true);
    }
    if (slot + 1 < T) Simulator::Schedule(Seconds(DT), &UpdateChannel, slot + 1);
}

static Ptr<olsr::RoutingProtocol> GetOlsr(Ptr<Node> n)
{
    Ptr<Ipv4> ipv4 = n->GetObject<Ipv4>();
    Ptr<Ipv4RoutingProtocol> rp = ipv4->GetRoutingProtocol();
    Ptr<Ipv4ListRouting> list = DynamicCast<Ipv4ListRouting>(rp);
    if (!list) return DynamicCast<olsr::RoutingProtocol>(rp);
    for (uint32_t k = 0; k < list->GetNRoutingProtocols(); k++)
    {
        int16_t prio;
        Ptr<olsr::RoutingProtocol> o = DynamicCast<olsr::RoutingProtocol>(list->GetRoutingProtocol(k, prio));
        if (o) return o;
    }
    return nullptr;
}

static Ptr<Ipv4StaticRouting> GetStatic(Ptr<Node> n)
{
    Ipv4StaticRoutingHelper h;
    return h.GetStaticRouting(n->GetObject<Ipv4>());
}

// predictor-aware route computation at node i (widest path on predicted residual lifetime, ties: hops)
static void ComputeRoutes(int i, double now, int slot)
{
    Ptr<olsr::RoutingProtocol> o = GetOlsr(g_nodes.Get(i));
    const olsr::OlsrState& st = o->GetOlsrState();
    std::vector<std::vector<std::pair<int, double>>> adj(N);
    auto addEdge = [&](int u, int v, double w) {
        if (u == v || u < 0 || v < 0) return;
        adj[u].push_back({v, w});
    };
    // one-hop symmetric links: current prediction
    for (const auto& lt : st.GetLinks())
    {
        if (lt.symTime < Simulator::Now()) continue;
        auto it = g_ip2id.find(lt.neighborIfaceAddr.Get());
        if (it == g_ip2id.end()) continue;
        int j = it->second;
        double w = g_cl.on ? g_cl.Own(i, j, now) : std::max(0.05, (double)Pred(slot, i, j));
        addEdge(i, j, w);
    }
    // two-hop links from the Hello messages: prediction at the reception time of the Hello, aged
    for (const auto& th : st.GetTwoHopNeighbors())
    {
        auto a = g_ip2id.find(th.neighborMainAddr.Get()), b = g_ip2id.find(th.twoHopNeighborAddr.Get());
        if (a == g_ip2id.end() || b == g_ip2id.end() || b->second == i) continue;
        double trx = std::max(0.0, th.expirationTime.GetSeconds() - g_nbHold);
        double w = g_cl.on ? g_cl.Adv(a->second, b->second, trx, now)
                           : std::max(0.05, Pred(Slot(trx), a->second, b->second) - (now - trx));
        addEdge(a->second, b->second, w);
        addEdge(b->second, a->second, w);
    }
    // remote links from the topology set: prediction at the reception time of the TC, aged
    for (const auto& tt : st.GetTopologySet())
    {
        auto a = g_ip2id.find(tt.lastAddr.Get()), b = g_ip2id.find(tt.destAddr.Get());
        if (a == g_ip2id.end() || b == g_ip2id.end()) continue;
        double trx = std::max(0.0, tt.expirationTime.GetSeconds() - g_tcHold);
        double w = g_cl.on ? g_cl.Adv(a->second, b->second, trx, now) : Pred(Slot(trx), a->second, b->second) - (now - trx);
        w = std::max(0.05, w);
        addEdge(a->second, b->second, w);
        addEdge(b->second, a->second, w);
    }
    // route selection, per destination d: labels (cost, bottleneck) of every node towards d are computed
    // by a Dijkstra search rooted at d on the node's own view; the next hop is the neighbour with the best
    // label. The incumbent next hop is kept unless another neighbour is strictly better (hysteresis).
    //  lcsp (default): lifetime-constrained shortest path. Cost = hops + PENALTY for every link whose
    //        predicted residual lifetime is below DELTA (an imminent break); ties -> larger bottleneck.
    //  wsp:  widest path (maximum bottleneck lifetime, quantised to 0.5 s), ties -> fewer hops.
    const bool wsp = (g_metric == "wsp");
    auto q = [](double b) { return std::floor(b / 0.5) * 0.5; };
    auto key = [&](double c, double bwv) {   // smaller is better
        return wsp ? std::make_pair(-q(bwv), c) : std::make_pair(c, -bwv);
    };
    //  inv:  every link costs 1 + BETA / lifetime (lifetime limited to >= 0.5 s), so the whole range of the
    //        prediction is used instead of one threshold; ties -> larger bottleneck.
    const bool inv = (g_metric == "inv");
    auto linkCost = [&](double w) {
        if (inv) return 1.0 + g_beta / std::max(0.5, w);
        return 1.0 + (!wsp && w < g_delta ? g_penalty : 0.0);
    };
    Ptr<Ipv4StaticRouting> sr = GetStatic(g_nodes.Get(i));
    for (int d : g_dests)
    {
        if (d == i) continue;
        std::vector<double> cost(N, 1e18), bwl(N, -1.0);
        std::vector<bool> done(N, false);
        using E = std::tuple<double, double, int>;
        std::priority_queue<E, std::vector<E>, std::greater<E>> pq;
        cost[d] = 0; bwl[d] = 1e9;
        pq.push({0.0, 0.0, d});
        while (!pq.empty())
        {
            auto [k1, k2, u] = pq.top();
            pq.pop();
            if (done[u]) continue;
            done[u] = true;
            if (u == i) continue;                       // do not route through the deciding node itself
            for (auto [v, w] : adj[u])
            {
                if (done[v]) continue;
                double c2 = cost[u] + linkCost(w), b2 = std::min(bwl[u], w);
                if (key(c2, b2) < key(cost[v], bwl[v]))
                {
                    cost[v] = c2; bwl[v] = b2;
                    auto kk = key(c2, b2);
                    pq.push({kk.first, kk.second, v});
                }
            }
        }
        // choose the next hop among the one-hop neighbours of i
        auto it = g_nextHop[i].find(d);
        int old = (it == g_nextHop[i].end()) ? -1 : it->second;
        int nh = -1;
        std::pair<double, double> bestK{1e18, 1e18}, oldK{1e18, 1e18};
        for (auto [j, w] : adj[i])
        {
            if (cost[j] >= 1e17) continue;
            auto kk = key(cost[j] + linkCost(w), std::min(bwl[j], w));
            if (j == old) oldK = kk;
            if (kk < bestK) { bestK = kk; nh = j; }
        }
        if (old >= 0 && oldK.first < 1e17 && !(bestK < oldK)) nh = old;     // keep the incumbent on ties
        if (nh == old && nh >= 0) { g_routedSlots++; if (!LinkUpLS(slot, i, nh)) g_staleRouteSlots++; continue; }
        // update the host route of d
        for (uint32_t r = 0; r < sr->GetNRoutes(); r++)
        {
            Ipv4RoutingTableEntry e = sr->GetRoute(r);
            if (e.IsHost() && e.GetDest() == g_addr[d]) { sr->RemoveRoute(r); break; }
        }
        if (nh >= 0)
        {
            sr->AddHostRouteTo(g_addr[d], g_addr[nh], 1);
            g_routedSlots++;
            if (!LinkUpLS(slot, i, nh)) g_staleRouteSlots++;
            if (old >= 0) g_routeChanges++;
            g_nextHop[i][d] = nh;
        }
        else
        {
            g_nextHop[i].erase(d); // no route in the own view: OLSR fallback
        }
    }
}

// route recomputation every g_update seconds; the prediction used is the one available at (now - latency)
static void RouteUpdate()
{
    double now = Simulator::Now().GetSeconds();
    int slot = Slot(now - g_latency);
    for (int i = 0; i < N; i++) ComputeRoutes(i, now, slot);
    if (now + g_update < T * DT) Simulator::Schedule(Seconds(g_update), &RouteUpdate);
}

// overhead accounting (all IPv4 transmissions, classified by UDP destination port)
static void Ipv4Tx(Ptr<const Packet> p, Ptr<Ipv4> ipv4, uint32_t iface)
{
    Ptr<Packet> c = p->Copy();
    Ipv4Header ih;
    c->RemoveHeader(ih);
    if (ih.GetProtocol() != 17) return;
    UdpHeader uh;
    c->PeekHeader(uh);
    uint16_t dp = uh.GetDestinationPort();
    if (g_cl.on && dp == 698)
    {   // link entries of the TC messages sent by this node: one lifetime byte each, sent with its next extension frame
        c->RemoveHeader(uh);
        olsr::PacketHeader ph; c->RemoveHeader(ph);
        uint32_t left = ph.GetPacketLength() - ph.GetSerializedSize();
        while (left > 0)
        {
            olsr::MessageHeader mh; uint32_t n = c->RemoveHeader(mh);
            if (n == 0 || n > left) break;
            left -= n;
            if (mh.GetMessageType() == olsr::MessageHeader::TC_MESSAGE)
                g_cl.u[ipv4->GetObject<Node>()->GetId()].tcEntries += mh.GetTc().neighborAddresses.size();
        }
    }
    if (dp == 698 || dp == 654) { g_ctrlPkts++; g_ctrlBytes += p->GetSize(); }
    else if (dp == 9999) { g_extPkts++; g_extBytes += p->GetSize(); }
}

static void MacFinalFail(std::string, Mac48Address) { g_macFinalFail++; }
static uint64_t g_dropTtl = 0, g_dropNoRoute = 0, g_dropOther = 0, g_arpDrop = 0, g_macQDrop = 0;
static void ArpDrop(Ptr<const Packet>) { g_arpDrop++; }
static void MacQDrop(Ptr<const Packet>) { g_macQDrop++; }
static std::map<int, uint64_t> g_mpduDrop;
static void MpduDrop(WifiMacDropReason r, Ptr<const WifiMpdu>) { g_mpduDrop[(int)r]++; }
static void Ipv4Drop(const Ipv4Header& h, Ptr<const Packet>, Ipv4L3Protocol::DropReason r, Ptr<Ipv4>, uint32_t)
{
    if (h.GetProtocol() != 17) return;
    if (r == Ipv4L3Protocol::DROP_TTL_EXPIRED) g_dropTtl++;
    else if (r == Ipv4L3Protocol::DROP_NO_ROUTE) g_dropNoRoute++;
    else g_dropOther++;
}

// Hello extension broadcast (predictor inputs), one frame per node and Hello interval
static void SendExt(Ptr<Socket> s, uint32_t bytes, double interval, double stop)
{
    s->Send(Create<Packet>(bytes));
    if (Simulator::Now().GetSeconds() + interval < stop)
        Simulator::Schedule(Seconds(interval), &SendExt, s, bytes, interval, stop);
}

// ---- closed loop: extension frames that are really sent and received
class ExtTag : public Tag
{
  public:
    static TypeId GetTypeId() { static TypeId t = TypeId("ExtTag").SetParent<Tag>().AddConstructor<ExtTag>(); return t; }
    TypeId GetInstanceTypeId() const override { return GetTypeId(); }
    uint32_t GetSerializedSize() const override { return 8; }
    void Serialize(TagBuffer b) const override { b.WriteU32(id); b.WriteU32(slot); }
    void Deserialize(TagBuffer b) override { id = b.ReadU32(); slot = b.ReadU32(); }
    void Print(std::ostream& o) const override { o << id << ":" << slot; }
    uint32_t id = 0, slot = 0;
};
static std::vector<ClosedLoop::Msg> g_onAir;      // content of the frame last sent by each UAV
static Ptr<UniformRandomVariable> g_jit;

static void ClSend(int i, Ptr<Socket> s, int slot)
{
    g_onAir[i] = g_cl.Make(i, slot);
    Ptr<Packet> p = Create<Packet>(g_cl.Bytes(i));
    ExtTag t; t.id = i; t.slot = slot; p->AddPacketTag(t);
    s->Send(p); g_cl.txCount++;
}
static void ClSniff(int i, Ptr<const Packet> p, uint16_t, WifiTxVector, MpduInfo, SignalNoiseDbm sn, uint16_t)
{
    ExtTag t;
    if (!p->PeekPacketTag(t) || (int)t.id == i) return;
    if (g_onAir[t.id].slot != (int)t.slot || (int)t.slot != Slot(Simulator::Now().GetSeconds())) return;
    g_cl.Receive(i, t.id, g_onAir[t.id], (double)sn.signal - NOISE_DBM);
}
static void ClStep(int slot)
{
    double now = Simulator::Now().GetSeconds();
    auto truth = [&](int i, int j) { return (double)Pred(slot, i, j); };
    for (int i = 0; i < N; i++) g_cl.Step(i, slot, now, truth);
}
static void ClSlot(int slot, std::vector<Ptr<Socket>> socks)
{
    // slots are aligned by GNSS time; frames are spread over the first 100 ms, prediction starts at 120 ms
    for (int i = 0; i < N; i++) Simulator::Schedule(Seconds(g_jit->GetValue(0.0, 0.1)), &ClSend, i, socks[i], slot);
    Simulator::Schedule(Seconds(0.12 + g_latency), &ClStep, slot);
    if (slot + 1 < T) Simulator::Schedule(Seconds(DT), &ClSlot, slot + 1, socks);
}

int main(int argc, char* argv[])
{
    std::string trace, proto = "olsr", pred = "", out = "pkt_results.csv";
    int flows = 10, seed = 1;
    double rate = 4.0, latencyMs = 0.0, warm = 20.0, helloInt = 0.5, tcInt = 2.0;
    uint32_t size = 512, extBytes = 0;
    std::string extMode = "piggyback";
    CommandLine cmd;
    cmd.AddValue("trace", "episode folder written by pkt_export.py", trace);
    cmd.AddValue("proto", "olsr | aodv | pred", proto);
    cmd.AddValue("pred", "predictor for proto=pred: LET, KF-LET, GBT, StaticGNN, Oracle", pred);
    cmd.AddValue("flows", "number of CBR flows", flows);
    cmd.AddValue("rate", "packets per second per flow", rate);
    cmd.AddValue("size", "payload bytes per packet", size);
    cmd.AddValue("seed", "seed of the flow selection and of ns-3 randomness", seed);
    cmd.AddValue("latency_ms", "inference latency of the predictor [ms]", latencyMs);
    cmd.AddValue("ext_bytes", "Hello extension payload per node and Hello interval [bytes] (0 = none)", extBytes);
    cmd.AddValue("ext_mode", "piggyback (bytes added to the OLSR Hello, counted) | frame (separate broadcast frame)", extMode);
    cmd.AddValue("metric", "lcsp (lifetime-constrained shortest path) | wsp (widest path)", g_metric);
    cmd.AddValue("delta", "imminent-break threshold of lcsp [s]", g_delta);
    cmd.AddValue("penalty", "extra cost of a link predicted to break within delta [hops]", g_penalty);
    cmd.AddValue("update", "PAR route recomputation period [s]", g_update);
    cmd.AddValue("hello", "Hello interval [s]", helloInt);
    cmd.AddValue("tc", "OLSR TC interval [s]", tcInt);
    bool closed = false; std::string models, dumpF;
    cmd.AddValue("beta", "inv metric: link cost = 1 + beta / lifetime [s]", g_beta);
    cmd.AddValue("closed", "closed loop: predict from the Hello extension frames received in ns-3", closed);
    cmd.AddValue("models", "folder with gbt_<mobility>.bin / gnn_<mobility>.bin (closed loop), prefix up to _", models);
    cmd.AddValue("dump", "write a sample of GBT inputs and outputs (test)", dumpF);
    cmd.AddValue("out", "CSV file (a row is appended)", out);
    cmd.Parse(argc, argv);
    NS_ABORT_MSG_IF(trace.empty(), "--trace is required");
    NS_ABORT_MSG_IF(proto == "pred" && pred.empty(), "--pred is required for proto=pred");
    auto wall0 = std::chrono::steady_clock::now();

    RngSeedManager::SetSeed(12345);
    RngSeedManager::SetRun(seed);
    ReadTrace(trace, proto == "pred" ? (closed ? "Oracle" : pred) : "");
    g_latency = latencyMs / 1000.0;
    if (proto == "pred" && closed)
    {
        g_cl.on = true; g_cl.N = N; g_cl.dt = DT; g_cl.kind = pred; g_cl.snrTh = SNR_TH; g_cl.u.resize(N);
        g_onAir.resize(N);
        double pl0 = 20 * std::log10(4 * M_PI * 2.4e9 / 3e8);
        g_cl.range = std::pow(10.0, (PT_DBM - NOISE_DBM - SNR_TH - pl0) / 22.0);
        g_cl.posObs = ReadBin(trace + "/pos_obs.bin", (size_t)T * N * 3);
        g_cl.velObs = ReadBin(trace + "/vel_obs.bin", (size_t)T * N * 3);
        std::string mobn = trace.substr(0, trace.rfind("_ep")); mobn = mobn.substr(mobn.rfind('_') + 1);
        if (pred == "GBT") g_cl.gbt.Load(models + "/gbt_" + mobn + ".bin");
        if (pred == "StaticGNN") g_cl.gnn.Load(models + "/gnn_" + mobn + ".bin");
        if (!dumpF.empty()) { g_cl.dump.open(dumpF); g_cl.dump.precision(9); }
        extBytes = 0;
    }
    g_tcHold = 3.0 * tcInt;
    g_nbHold = 3.0 * helloInt;
    double stop = T * DT;

    g_nodes.Create(N);

    // mobility: waypoints at every slot (linear interpolation in between)
    MobilityHelper mob;
    mob.SetMobilityModel("ns3::WaypointMobilityModel");
    mob.Install(g_nodes);
    for (int i = 0; i < N; i++)
    {
        Ptr<WaypointMobilityModel> w = g_nodes.Get(i)->GetObject<WaypointMobilityModel>();
        for (int t = 0; t < T; t++)
        {
            size_t k = ((size_t)t * N + i) * 3;
            w->AddWaypoint(Waypoint(Seconds(t * DT), Vector(g_pos[k], g_pos[k + 1], g_pos[k + 2])));
        }
    }

    // channel: trace-driven large-scale loss + per-frame Nakagami-m fading matched to the Rician K-factor
    double K = std::pow(10.0, K_DB / 10.0), mNak = (K + 1) * (K + 1) / (2 * K + 1);
    g_matrix = CreateObject<MatrixPropagationLossModel>();
    g_matrix->SetDefaultLoss(400.0);
    Ptr<NakagamiPropagationLossModel> nak = CreateObject<NakagamiPropagationLossModel>();
    nak->SetAttribute("Distance1", DoubleValue(1e6));
    nak->SetAttribute("Distance2", DoubleValue(2e6));
    nak->SetAttribute("m0", DoubleValue(mNak));
    nak->SetAttribute("m1", DoubleValue(mNak));
    nak->SetAttribute("m2", DoubleValue(mNak));
    g_matrix->SetNext(nak);
    Ptr<YansWifiChannel> chan = CreateObject<YansWifiChannel>();
    chan->SetPropagationLossModel(g_matrix);
    chan->SetPropagationDelayModel(CreateObject<ConstantSpeedPropagationDelayModel>());

    YansWifiPhyHelper phy;
    phy.SetChannel(chan);
    phy.Set("ChannelSettings", StringValue("{1, 20, BAND_2_4GHZ, 0}"));
    phy.Set("TxPowerStart", DoubleValue(PT_DBM));
    phy.Set("TxPowerEnd", DoubleValue(PT_DBM));
    phy.Set("RxNoiseFigure", DoubleValue(7.0));
    phy.Set("RxSensitivity", DoubleValue(NOISE_DBM + SNR_TH));
    WifiHelper wifi;
    wifi.SetStandard(WIFI_STANDARD_80211g);
    wifi.SetRemoteStationManager("ns3::ConstantRateWifiManager", "DataMode", StringValue("ErpOfdmRate12Mbps"),
                                 "ControlMode", StringValue("ErpOfdmRate6Mbps"),
                                 "NonUnicastMode", StringValue("ErpOfdmRate12Mbps"));
    WifiMacHelper mac;
    mac.SetType("ns3::AdhocWifiMac");
    NetDeviceContainer devs = wifi.Install(phy, mac, g_nodes);

    // routing
    InternetStackHelper stack;
    OlsrHelper olsr;
    olsr.Set("HelloInterval", TimeValue(Seconds(helloInt)));
    olsr.Set("TcInterval", TimeValue(Seconds(tcInt)));
    AodvHelper aodv;
    aodv.Set("HelloInterval", TimeValue(Seconds(helloInt)));
    aodv.Set("AllowedHelloLoss", UintegerValue(2));
    if (proto == "olsr") stack.SetRoutingHelper(olsr);
    else if (proto == "aodv") stack.SetRoutingHelper(aodv);
    else
    {
        Ipv4StaticRoutingHelper sh;
        Ipv4ListRoutingHelper list;
        list.Add(sh, 10);
        list.Add(olsr, 0);
        stack.SetRoutingHelper(list);
    }
    stack.Install(g_nodes);
    Ipv4AddressHelper addr;
    addr.SetBase("10.1.0.0", "255.255.0.0");
    Ipv4InterfaceContainer ifs = addr.Assign(devs);
    for (int i = 0; i < N; i++) { g_addr.push_back(ifs.GetAddress(i)); g_ip2id[ifs.GetAddress(i).Get()] = i; }
    g_nextHop.assign(N, {});
    if (proto == "pred")
    {
        // the static table must hold only the host routes chosen by PAR: drop the on-link network route,
        // otherwise every 10.1/16 destination would be treated as a direct neighbour
        for (int i = 0; i < N; i++)
        {
            Ptr<Ipv4StaticRouting> sr = GetStatic(g_nodes.Get(i));
            for (int r = (int)sr->GetNRoutes() - 1; r >= 0; r--)
            {
                Ipv4RoutingTableEntry e = sr->GetRoute(r);
                if (e.IsNetwork() && e.GetDestNetwork() == Ipv4Address("10.1.0.0")) sr->RemoveRoute(r);
            }
        }
    }

    // traffic: CBR flows between random distinct pairs (same pairs for every protocol, given the seed)
    std::mt19937 rng(1000 + seed);
    std::uniform_int_distribution<int> U(0, N - 1);
    std::set<std::pair<int, int>> used;
    ApplicationContainer apps;
    for (int f = 0; f < flows; f++)
    {
        int s, d;
        do { s = U(rng); d = U(rng); } while (s == d || used.count({s, d}));
        used.insert({s, d});
        g_flows.push_back({s, d});
        if (getenv("PRINT_FLOWS")) std::cout << "flow " << s << " " << d << std::endl;
        g_dests.insert(d);
        uint16_t port = 5000 + f;
        UdpServerHelper srv(port);
        ApplicationContainer sa = srv.Install(g_nodes.Get(d));
        sa.Start(Seconds(1.0)); sa.Stop(Seconds(stop));
        UdpClientHelper cli(g_addr[d], port);
        cli.SetAttribute("MaxPackets", UintegerValue(1u << 30));
        cli.SetAttribute("Interval", TimeValue(Seconds(1.0 / rate)));
        cli.SetAttribute("PacketSize", UintegerValue(size));
        ApplicationContainer ca = cli.Install(g_nodes.Get(s));
        ca.Start(Seconds(warm + 0.01 * f)); ca.Stop(Seconds(stop - 2.0));
    }

    // Hello extension (predictor inputs)
    if (proto == "pred" && extBytes > 0 && extMode == "frame")
    {
        for (int i = 0; i < N; i++)
        {
            Ptr<Socket> s = Socket::CreateSocket(g_nodes.Get(i), UdpSocketFactory::GetTypeId());
            s->SetAllowBroadcast(true);
            s->Connect(InetSocketAddress(Ipv4Address::GetBroadcast(), 9999));
            Simulator::Schedule(Seconds(0.1 + 0.4 * i / N), &SendExt, s, extBytes, helloInt, stop);
        }
    }

    if (g_cl.on)
    {
        g_jit = CreateObject<UniformRandomVariable>();
        std::vector<Ptr<Socket>> socks;
        for (int i = 0; i < N; i++)
        {
            Ptr<Socket> s = Socket::CreateSocket(g_nodes.Get(i), UdpSocketFactory::GetTypeId());
            s->SetAllowBroadcast(true);
            s->Bind();
            s->BindToNetDevice(devs.Get(i));
            s->Connect(InetSocketAddress(Ipv4Address::GetBroadcast(), 9999));
            socks.push_back(s);
            DynamicCast<WifiNetDevice>(devs.Get(i))->GetPhy()->TraceConnectWithoutContext("MonitorSnifferRx", MakeBoundCallback(&ClSniff, i));
        }
        if (pred != "None") Simulator::Schedule(Seconds(1e-4), &ClSlot, 0, socks);
        else for (int i = 0; i < N; i++) g_cl.on = false;             // hop-count control: no extension, constant lifetime
        if (pred == "None") g_pred.assign((size_t)T * M, 60.0f);
    }

    // channel and route updates
    Simulator::Schedule(Seconds(0.0), &UpdateChannel, 0);
    if (proto == "pred") Simulator::Schedule(Seconds(g_latency + 1e-6), &RouteUpdate);

    Config::ConnectWithoutContext("/NodeList/*/$ns3::Ipv4L3Protocol/Tx", MakeCallback(&Ipv4Tx));
    Config::ConnectWithoutContext("/NodeList/*/$ns3::Ipv4L3Protocol/Drop", MakeCallback(&Ipv4Drop));
    Config::ConnectWithoutContext("/NodeList/*/$ns3::ArpL3Protocol/Drop", MakeCallback(&ArpDrop));
    Config::ConnectWithoutContext("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/Mac/DroppedMpdu", MakeCallback(&MpduDrop));
    Config::ConnectWithoutContext("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/Mac/MacTxDrop", MakeCallback(&MacQDrop));
    Config::Connect("/NodeList/*/DeviceList/*/$ns3::WifiNetDevice/RemoteStationManager/MacTxFinalDataFailed",
                    MakeCallback(&MacFinalFail));

    FlowMonitorHelper fmh;
    Ptr<FlowMonitor> fm = fmh.InstallAll();
    Simulator::Stop(Seconds(stop));
    Simulator::Run();

    // flow statistics (data flows only: destination ports 5000+)
    fm->CheckForLostPackets();
    Ptr<Ipv4FlowClassifier> cls = DynamicCast<Ipv4FlowClassifier>(fmh.GetClassifier());
    uint64_t tx = 0, rx = 0, rxBytes = 0;
    double delaySum = 0, hopsSum = 0;
    for (auto& kv : fm->GetFlowStats())
    {
        Ipv4FlowClassifier::FiveTuple ft = cls->FindFlow(kv.first);
        if (ft.destinationPort < 5000 || ft.destinationPort >= 5000 + flows) continue;
        tx += kv.second.txPackets;
        rx += kv.second.rxPackets;
        rxBytes += kv.second.rxBytes;
        delaySum += kv.second.delaySum.GetSeconds();
        hopsSum += kv.second.timesForwarded;
    }
    Simulator::Destroy();

    // offered load: packets generated by the sources (including those that found no route at the source),
    // and the subset generated while source and destination were connected in the large-scale graph
    std::vector<int> comp((size_t)T * N);
    for (int t = 0; t < T; t++)
    {
        std::vector<int> par(N);
        for (int k = 0; k < N; k++) par[k] = k;
        std::function<int(int)> fnd = [&](int x) { return par[x] == x ? x : par[x] = fnd(par[x]); };
        for (int m = 0; m < M; m++)
            if (PT_DBM - g_loss[(size_t)t * M + m] - NOISE_DBM >= SNR_TH) par[fnd(g_pi[m])] = fnd(g_pj[m]);
        for (int k = 0; k < N; k++) comp[(size_t)t * N + k] = fnd(k);
    }
    uint64_t offered = 0, offeredConn = 0;
    for (int f = 0; f < flows; f++)
    {
        double t0 = warm + 0.01 * f, t1 = stop - 2.0;
        for (double t = t0; t < t1; t += 1.0 / rate)
        {
            offered++;
            int sl = Slot(t);
            if (comp[(size_t)sl * N + g_flows[f].first] == comp[(size_t)sl * N + g_flows[f].second]) offeredConn++;
        }
    }
    double wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - wall0).count();
    double dur = stop - warm;

    bool header = !std::ifstream(out).good();
    std::ofstream o(out, std::ios::app);
    if (header)
        o << "trace,proto,pred,seed,flows,rate,size,latency_ms,ext_bytes,offered,offered_conn,tx,rx,"
             "delivery_ratio,delivery_ratio_conn,PDR_ip,delay_ms,hops,throughput_kbps,"
             "ctrl_pkts,ctrl_kbps,ext_pkts,ext_kbps,overhead_kbps,norm_overhead,mac_final_fail,route_changes,"
             "stale_route_frac,metric,ext_mode,wall_s,closed,delta,penalty,beta,ext_rx,cl_mae,cl_bias\n";
    std::string tname = trace.substr(trace.find_last_of('/') + 1);
    if (proto == "pred" && extBytes > 0 && extMode == "piggyback")
    {
        // one extension per node and Hello interval, carried inside the OLSR Hello (no extra frame)
        g_extPkts = 0;
        g_extBytes = (uint64_t)std::llround(N * (stop / helloInt)) * extBytes;
    }
    // advertised lifetimes: PAR needs one quantised byte per 4-byte neighbour address in Hello and TC messages;
    // a quarter of the control bytes is an upper bound (counted, not transmitted)
    if (proto == "pred" && pred != "None" && !g_cl.on) g_extBytes += g_ctrlBytes / 4;
    double ovh = (g_ctrlBytes + g_extBytes) * 8.0 / 1000.0 / stop;
    o << tname << "," << proto << "," << (proto == "pred" ? pred : "-") << "," << seed << "," << flows << ","
      << rate << "," << size << "," << latencyMs << "," << extBytes << "," << offered << "," << offeredConn << ","
      << tx << "," << rx << "," << (double)rx / offered << "," << (offeredConn ? (double)rx / offeredConn : 0) << ","
      << (tx ? (double)rx / tx : 0) << "," << (rx ? 1000.0 * delaySum / rx : 0) << ","
      << (rx ? 1.0 + hopsSum / rx : 0) << "," << rxBytes * 8.0 / 1000.0 / dur << "," << g_ctrlPkts << ","
      << g_ctrlBytes * 8.0 / 1000.0 / stop << "," << g_extPkts << "," << g_extBytes * 8.0 / 1000.0 / stop << ","
      << ovh << "," << (rx ? (double)(g_ctrlPkts + g_extPkts) / rx : 0) << "," << g_macFinalFail << ","
      << g_routeChanges << "," << (g_routedSlots ? (double)g_staleRouteSlots / g_routedSlots : 0) << ","
      << (proto == "pred" ? g_metric : "-") << "," << (proto == "pred" ? extMode : "-") << "," << wall << ","
      << closed << "," << g_delta << "," << g_penalty << "," << g_beta << "," << g_cl.rxCount << ","
      << (g_cl.nErr ? g_cl.absErr / g_cl.nErr : 0) << "," << (g_cl.nErr ? g_cl.bias / g_cl.nErr : 0) << "\n";
    std::cout << tname << " " << proto << " " << pred << " DR_conn=" << (offeredConn ? (double)rx / offeredConn : 0)
              << " PDR_ip=" << (tx ? (double)rx / tx : 0)
              << " delay_ms=" << (rx ? 1000.0 * delaySum / rx : 0) << " overhead_kbps=" << ovh
              << " wall=" << wall << "s ttl=" << g_dropTtl << " noroute=" << g_dropNoRoute << " other=" << g_dropOther
              << " macfail=" << g_macFinalFail << " arp=" << g_arpDrop << " macq=" << g_macQDrop;
    for (auto& kv : g_mpduDrop) std::cout << " mpdu" << kv.first << "=" << kv.second;
    std::cout << " tx=" << tx << " rx=" << rx << std::endl;
    return 0;
}
