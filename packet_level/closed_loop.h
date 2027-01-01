// Closed-loop predictor (fourth revision): every UAV predicts the residual lifetime of its own links from the Hello
// extension frames that it has actually received in ns-3.
//   * once per slot each UAV broadcasts one extension frame: position, velocity, time stamp (28 B), degree (1 B), the
//     predicted lifetime of each active neighbour (4 B address + 1 B), one byte for every link entry of the TC messages
//     it sent since the last frame, and, for the StaticGNN, its node embeddings (2 B per value). The frame has the real
//     size, occupies the channel, collides and is lost like any other broadcast frame.
//   * the SNR of a link is measured by the receiver on that frame (WifiPhy::MonitorSnifferRx).
//   * link state: broken after k = 2 slots without a frame, as in the training data with hello_model="fading".
//   * StaticGNN: layer l of a node uses the layer l-1 embeddings that its neighbours sent in this slot, i.e. those they
//     computed in the previous slot; no central node and no information that was not received.
#pragma once
#include <array>
#include <cmath>
#include <deque>
#include <fstream>
#include <map>
#include <string>
#include <vector>

struct Mat { int r = 0, c = 0; std::vector<float> a; };          // row-major (out, in)

struct GbtModel
{
    struct Node { float thr, val; int32_t feat, left, right, leaf; };
    float base = 0; std::vector<int32_t> root; std::vector<Node> nodes;
    void Load(const std::string& f)
    {
        std::ifstream in(f, std::ios::binary); NS_ABORT_MSG_IF(!in, "cannot open " << f);
        int32_t nt, nn; in.read((char*)&base, 4); in.read((char*)&nt, 4); in.read((char*)&nn, 4);
        root.resize(nt); nodes.resize(nn);
        in.read((char*)root.data(), 4L * nt); in.read((char*)nodes.data(), (long)sizeof(Node) * nn);
    }
    float Eval(const std::vector<float>& x) const
    {
        double s = base;
        for (int r : root) { int k = r; while (!nodes[k].leaf) k = r + (x[nodes[k].feat] <= nodes[k].thr ? nodes[k].left : nodes[k].right); s += nodes[k].val; }
        return s;
    }
};

struct GnnModel
{
    int d = 0, layers = 0, heads = 4; std::map<std::string, Mat> p;
    void Load(const std::string& f)
    {
        std::ifstream in(f, std::ios::binary); NS_ABORT_MSG_IF(!in, "cannot open " << f);
        int32_t n; in.read((char*)&d, 4); in.read((char*)&layers, 4); in.read((char*)&n, 4);
        for (int k = 0; k < n; k++)
        {
            int32_t len, r, c; in.read((char*)&len, 4); std::string s(len, ' '); in.read(&s[0], len);
            in.read((char*)&r, 4); in.read((char*)&c, 4); Mat m; m.r = r; m.c = c; m.a.resize((size_t)r * c);
            in.read((char*)m.a.data(), 4L * r * c); p[s] = m;
        }
    }
    using V = std::vector<float>;
    V Lin(const std::string& n, const V& x) const
    {
        const Mat& w = p.at(n + ".weight"); auto b = p.find(n + ".bias"); V y(w.r, 0.f);
        NS_ABORT_MSG_IF((int)x.size() != w.c, "size of " << n);
        for (int i = 0; i < w.r; i++) { double s = b == p.end() ? 0.0 : b->second.a[i]; for (int j = 0; j < w.c; j++) s += w.a[(size_t)i * w.c + j] * x[j]; y[i] = s; }
        return y;
    }
    // one attention layer at one node: own embedding h, messages (embedding, edge features) of the neighbours
    V Layer(int l, const V& h, const std::vector<std::pair<const V*, const V*>>& nb) const
    {
        std::string g = "gat." + std::to_string(l); int dk = d / heads;
        V Wh = Lin(g + ".W", h), out = Lin(g + ".self_lin", h);
        const V &ad = p.at(g + ".a_dst").a, &as = p.at(g + ".a_src").a, &ae = p.at(g + ".a_e").a;
        std::vector<V> Wj, Ue; for (auto& m : nb) { Wj.push_back(Lin(g + ".W", *m.first)); Ue.push_back(Lin(g + ".U", *m.second)); }
        for (int q = 0; q < heads && !nb.empty(); q++)
        {
            std::vector<double> sc; double mx = -1e30, z = 0;
            for (size_t j = 0; j < nb.size(); j++)
            {
                double s = 0; for (int k = q * dk; k < (q + 1) * dk; k++) s += Wh[k] * ad[k] + Wj[j][k] * as[k] + Ue[j][k] * ae[k];
                s = s > 0 ? s : 0.2 * s; sc.push_back(s); mx = std::max(mx, s);
            }
            for (auto& s : sc) { s = std::exp(s - mx); z += s; }
            for (size_t j = 0; j < nb.size(); j++) for (int k = q * dk; k < (q + 1) * dk; k++) out[k] += sc[j] / z * (Wj[j][k] + Ue[j][k]);
        }
        for (int k = 0; k < d; k++) out[k] = (out[k] > 0 ? out[k] : std::expm1(out[k])) + h[k];        // ELU + residual
        double m = 0, v = 0; for (float x : out) m += x; m /= d; for (float x : out) v += (x - m) * (x - m); v /= d;
        const V &w = p.at(g + ".norm.weight").a, &b = p.at(g + ".norm.bias").a;
        for (int k = 0; k < d; k++) out[k] = (out[k] - m) / std::sqrt(v + 1e-5) * w[k] + b[k];
        return out;
    }
    static void Relu(V& x) { for (auto& v : x) v = std::max(0.f, v); }
    float Head(const V& zi, const V& zj, const V& e) const
    {
        V g = Lin("edge_mlp.0", e); Relu(g); g = Lin("edge_mlp.3", g);
        V x; for (int k = 0; k < d; k++) x.push_back(zi[k] + zj[k]); for (int k = 0; k < d; k++) x.push_back(std::fabs(zi[k] - zj[k]));
        x.insert(x.end(), g.begin(), g.end()); x.insert(x.end(), e.begin(), e.end());
        x = Lin("head.0", x); Relu(x); x = Lin("head.3", x); Relu(x);
        return 60.0 / (1.0 + std::exp(-(double)Lin("head.6", x)[0]));
    }
};

struct ClosedLoop
{
    static constexpr int FN = 7, FE = 9, LAG = 7;
    using V = std::vector<float>;
    int N = 0; double dt = 0.5, H = 60, range = 0, snrTh = 10; bool on = false;
    std::string kind;                                           // LET | GBT | StaticGNN | None | Oracle
    std::vector<float> posObs, velObs;                          // own GNSS readings (T, N, 3)
    GbtModel gbt; GnnModel gnn;
    struct Msg { int slot = -9; std::array<double, 3> p{}, v{}; int deg = 0; std::vector<V> h; std::map<int, double> life; };
    struct Link { int lastRx = -9; double lastSnr = 0; bool up = false; V e, pair; std::array<V, LAG + 1> hist; V zj; double pred = 0, let = 0, tPred = -1; };
    struct UAV { Msg out; V z, zPrev; std::map<int, Link> L; std::map<int, std::pair<double, Msg>> rx; int deg = 0; uint64_t tcEntries = 0;
                 std::deque<std::pair<double, std::map<int, double>>> adv; };
    std::vector<UAV> u;
    uint64_t rxCount = 0, txCount = 0, nPred = 0; double absErr = 0, bias = 0; uint64_t nErr = 0;
    std::ofstream dump;

    std::array<double, 3> Obs(const std::vector<float>& a, int s, int i) const { size_t k = ((size_t)s * N + i) * 3; return {a[k], a[k + 1], a[k + 2]}; }
    V NodeFeat(const std::array<double, 3>& p, const std::array<double, 3>& v, int deg) const
    {
        return {(float)(p[0] / 1500), (float)(p[1] / 1500), (float)((p[2] - 50) / 100), (float)(v[0] / 35), (float)(v[1] / 35), (float)(v[2] / 35), (float)deg / N};
    }
    // message of UAV i for slot s (own state now, embeddings and lifetimes from the previous slot) and its size
    Msg Make(int i, int s) { Msg m = u[i].out; m.slot = s; m.p = Obs(posObs, s, i); m.v = Obs(velObs, s, i); m.deg = u[i].deg; return m; }
    uint32_t Bytes(int i)
    {
        uint32_t b = 28; if (kind == "GBT" || kind == "StaticGNN") b += 1;
        b += 5 * u[i].out.life.size() + u[i].tcEntries; u[i].tcEntries = 0;
        if (kind == "StaticGNN") b += 2 * gnn.d * gnn.layers;
        return b;
    }
    void Receive(int i, int j, const Msg& m, double snr)
    {
        u[i].rx[j] = {snr, m}; rxCount++;
    }
    double Let(const std::array<double, 3>& a, const std::array<double, 3>& va, const std::array<double, 3>& b, const std::array<double, 3>& vb) const
    {
        double A = 0, B = 0, C = -range * range;
        for (int k = 0; k < 3; k++) { double p = a[k] - b[k], v = va[k] - vb[k]; A += v * v; B += 2 * p * v; C += p * p; }
        if (C > 0) return 0; if (A < 1e-9) return H;
        return std::min(H, std::max(0.0, (-B + std::sqrt(std::max(0.0, B * B - 4 * A * C))) / (2 * A)));
    }
    // end of the reception window of slot s: update link states and features, predict (available after the latency)
    void Step(int i, int s, double now, const std::function<double(int, int)>& truth)
    {
        UAV& U = u[i];
        auto pi = Obs(posObs, s, i), vi = Obs(velObs, s, i);
        for (auto& r : U.rx) U.L[r.first];                                       // new neighbours
        int deg = 0;
        for (auto& [j, L] : U.L) { bool got = U.rx.count(j); L.up = got || (L.up && s - L.lastRx < 2); deg += L.up; }
        U.deg = deg;
        V nfi = NodeFeat(pi, vi, deg);
        for (auto& [j, L] : U.L)
        {
            for (int k = LAG; k > 0; k--) L.hist[k] = L.hist[k - 1];
            auto r = U.rx.find(j);
            if (r != U.rx.end())
            {
                const Msg& m = r->second.second; double snr = r->second.first, d2 = 0, dv = 0, v2 = 0;
                for (int k = 0; k < 3; k++) { double p = pi[k] - m.p[k], v = vi[k] - m.v[k]; d2 += p * p; dv += p * v; v2 += v * v; }
                double d = std::sqrt(d2), dsnr = (s - L.lastRx <= 2) ? snr - L.lastSnr : 0.0;
                L.let = Let(pi, vi, m.p, m.v);
                L.e = {(float)(d / range), (float)(dv / std::max(d, 1.0) / 35), (float)(std::sqrt(v2) / 35), (float)(snr / 30), (float)(dsnr / 10),
                       (float)(std::log2(1 + std::pow(10, std::min(60.0, std::max(-20.0, snr)) / 10)) / 10), (float)(L.let / H), 1.f, 0.f};
                V nfj = NodeFeat(m.p, m.v, m.deg); L.pair.clear();
                for (int k = 0; k < FN; k++) L.pair.push_back(nfi[k] + nfj[k]);
                for (int k = 0; k < FN; k++) L.pair.push_back(std::fabs(nfi[k] - nfj[k]));
                L.lastRx = s; L.lastSnr = snr;
            }
            else if (L.up) { L.let = std::max(0.0, L.let - dt); L.e[6] = L.let / H; L.e[8] = 1.f; }     // missed Hello: hold and age
            L.hist[0] = L.up ? L.e : V(FE, 0.f);
        }
        if (kind == "StaticGNN")
        {
            U.zPrev = U.z; U.out.h.clear();
            V h = gnn.Lin("enc", nfi); std::vector<V> enc; std::vector<const Msg*> ms; std::vector<const V*> ed;
            for (auto& r : U.rx) { ms.push_back(&r.second.second); ed.push_back(&U.L[r.first].e); enc.push_back(gnn.Lin("enc", NodeFeat(r.second.second.p, r.second.second.v, r.second.second.deg))); }
            for (int l = 0; l < gnn.layers; l++)
            {
                std::vector<std::pair<const V*, const V*>> nb;
                for (size_t k = 0; k < ms.size(); k++)
                {
                    const V* hj = l == 0 ? &enc[k] : ((int)ms[k]->h.size() >= l ? &ms[k]->h[l - 1] : nullptr);
                    if (hj) nb.push_back({hj, ed[k]});
                }
                h = gnn.Layer(l, h, nb); U.out.h.push_back(h);
            }
            U.z = h;
            for (auto& r : U.rx) if ((int)r.second.second.h.size() == gnn.layers) U.L[r.first].zj = r.second.second.h.back();
        }
        std::map<int, double> life;
        for (auto& [j, L] : U.L)
        {
            if (!L.up) { L.pred = 0; L.tPred = now; continue; }
            double y = L.let; bool warm = s < LAG || L.hist[0].empty();
            if (kind == "GBT" && !warm)
            {
                V x = L.e; x.insert(x.end(), L.pair.begin(), L.pair.end());
                for (int lag : {3, LAG}) { V z = L.hist[lag].empty() ? V(FE, 0.f) : L.hist[lag]; x.insert(x.end(), z.begin(), z.end()); }
                y = gbt.Eval(x);
                if (dump.is_open() && nPred % 997 == 0) { for (float v : x) dump << v << ","; dump << y << "\n"; }
            }
            else if (kind == "StaticGNN" && !warm && !L.zj.empty())
                y = gnn.Head((L.lastRx == s || U.zPrev.empty()) ? U.z : U.zPrev, L.zj, L.e);
            else if (kind == "Oracle") y = truth(i, j);
            else if (kind == "None") y = H;
            L.pred = std::min(H, std::max(0.0, y)); L.tPred = now; life[j] = L.pred; nPred++;
            double t = truth(i, j); if (t > 0 && t < H) { absErr += std::fabs(L.pred - t); bias += L.pred - t; nErr++; }
        }
        U.out.life = life; U.adv.push_back({now, life}); if (U.adv.size() > 30) U.adv.pop_front();
        U.rx.clear();
    }
    // remaining lifetime of the own link (i, j) at time now
    double Own(int i, int j, double now) const { auto it = u[i].L.find(j); return it == u[i].L.end() || it->second.tPred < 0 ? 0.05 : std::max(0.05, it->second.pred - (now - it->second.tPred)); }
    // value for link (a, b) that a had advertised by time t, aged to now
    double Adv(int a, int b, double t, double now) const
    {
        for (auto it = u[a].adv.rbegin(); it != u[a].adv.rend(); ++it)
            if (it->first <= t) { auto f = it->second.find(b); return f == it->second.end() ? 0.05 : std::max(0.05, f->second - (now - it->first)); }
        return 0.05;
    }
};
