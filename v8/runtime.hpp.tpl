// V8 runtime: INT8 network inference + guards. Shared by export.py (player_v8.cpp)
// and the PPO rollout sampler. This file is inlined/`#include`d by both.
// Requires: v8::Extractor (features.hpp), namespace v8net constants.
// ---------------------------------------------------------------- inference
namespace v8net {
struct Net {
    std::vector<int> dimIn, dimOut;
    std::string raw;             // decoded blob (owns memory)
    const char* wq = nullptr;    // INT8 weights, layer by layer
    const float* bias = nullptr; // FP32 biases
    const float* scaleF = nullptr;
    std::vector<float> scaleStore;
    int nLayers = 0;

    void unpack(const char* packed, size_t nbytes) {
        // decode 19-bit-per-codepoint blob
        raw.clear();
        raw.reserve(nbytes * 3);
        const char* p = packed; const char* end = packed + nbytes;
        uint64_t buf = 0; int nbits = 0;
        while (p < end) {
            unsigned cp = 0;
            unsigned char c0 = (unsigned char)p[0];
            if (c0 < 0x80) { cp = c0; p += 1; }
            else if ((c0 & 0xE0) == 0xC0) { cp = (c0 & 0x1F) << 6 | ((unsigned char)p[1] & 0x3F); p += 2; }
            else if ((c0 & 0xF0) == 0xE0) { cp = (c0 & 0x0F) << 12 | ((unsigned char)p[1] & 0x3F) << 6 | ((unsigned char)p[2] & 0x3F); p += 3; }
            else { cp = (c0 & 0x07) << 18 | ((unsigned char)p[1] & 0x3F) << 12 | ((unsigned char)p[2] & 0x3F) << 6 | ((unsigned char)p[3] & 0x3F); p += 4; }
            buf |= (cp - 0x10000) << nbits; nbits += 19;
            while (nbits >= 8) { raw.push_back(char(buf & 0xFF)); buf >>= 8; nbits -= 8; }
        }
        parseBlob();
    }
    void loadRawFile(const std::string& path) {
        std::ifstream in(path, std::ios::binary);
        raw.assign((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        parseBlob();
    }
    void parseBlob() {
        size_t pos = 0;
        if (raw.size() < 9) return;
        pos = 4;  // magic
        nLayers = (unsigned char)raw[pos]; pos += 1;
        dimIn.resize(nLayers); dimOut.resize(nLayers);
        for (int i = 0; i < nLayers; ++i) {
            uint32_t a, b;
            std::memcpy(&a, raw.data() + pos, 4); pos += 4;
            std::memcpy(&b, raw.data() + pos, 4); pos += 4;
            dimIn[i] = int(a); dimOut[i] = int(b);
        }
        size_t wbytes = 0, bbytes = 0, sbytes = 0;
        for (int i = 0; i < nLayers; ++i) { wbytes += size_t(dimIn[i]) * dimOut[i]; bbytes += 4 * dimOut[i]; sbytes += 2 * dimOut[i]; }
        wq = raw.data() + pos; pos += wbytes;
        bias = (const float*)(raw.data() + pos); pos += bbytes;
        const uint16_t* s16 = (const uint16_t*)(raw.data() + pos); pos += sbytes;
        scaleStore.resize(sbytes / 2);
        for (size_t i = 0; i < scaleStore.size(); ++i) {
            uint16_t h = s16[i];
            float f;
            uint32_t hs = (uint32_t(h & 0x8000) << 16) | (uint32_t(h & 0x7FFF) << 13) + 0x38000000;
            std::memcpy(&f, &hs, 4);
            if ((h & 0x7FFF) == 0) f = 0.0f;
            if ((h & 0x7C00) == 0x7C00) f = (h & 0x03FF) ? NAN : INFINITY;
            scaleStore[i] = f;
        }
        scaleF = scaleStore.data();
    }
    void forward(const float* in, float* out, float* scratch) const {
        const float* src = in;
        const char* w = wq;
        size_t woff = 0, boff = 0, soff = 0;
        for (int L = 0; L < nLayers; ++L) {
            int din = dimIn[L], dout = dimOut[L];
            const int8_t* W = (const int8_t*)(w + woff); woff += size_t(din) * dout;
            const float* B = bias + boff; boff += dout;
            const float* S = scaleF + soff; soff += dout;
            bool last = (L == nLayers - 1);
            float* dst = last ? out : scratch;
            for (int j = 0; j < dout; ++j) {
                float acc = B[j];
                const int8_t* row = W + size_t(j) * din;
                for (int i = 0; i < din; ++i) acc += float(row[i]) * src[i];
                dst[j] = acc * S[j];
            }
            if (!last) {
                for (int j = 0; j < dout; ++j) {
                    float v = scratch[j];
                    scratch[j] = v / (1.0f + std::exp(-v));
                }
                src = scratch;
            }
        }
    }
};
}

// ---------------------------------------------------------------- bot
struct V8Bot {
    v8::Extractor ex;
    v8net::Net net;
    std::vector<float> scratch;
    std::array<float, v8net::OUT_DIM> logits{};
    std::array<float, v8net::FEAT_DIM> feats{};
    const dart::GameInfo* gi = nullptr;
    std::string weightPath;
    void init(const dart::GameInfo& game) {
        gi = &game;
        ex.init(game);
#ifdef V8_ROLLOUT
        net.loadRawFile(weightPath);
#else
        net.unpack(WEIGHTS, WEIGHTS_LEN);
#endif
        scratch.resize(2048);
    }
    void globalMove(const dart::Obs& o, int bin, i64& mx, i64& my) const {
        mx = my = 0;
        if (bin <= 0) return;
        const auto& me = o.me();
        const auto& e = o.p[1 - o.seat];
        double dx = me.x - e.x, dy = me.y - e.y;
        double r = std::max(1.0, std::sqrt(dx * dx + dy * dy));
        double ux = dx / r, uy = dy / r;
        double ang = (bin - 1) * 2.0 * 3.14159265358979323846 / 16.0;
        double lx = std::cos(ang), ly = std::sin(ang);
        mx = (i64)std::llround((lx * ux - ly * uy) * 1000.0);
        my = (i64)std::llround((lx * uy + ly * ux) * 1000.0);
    }
    void decode(const std::array<float, v8net::OUT_DIM>& lg, dart::Action& a, int moveRanks[18]) const {
        int best = 0;
        float bv = lg[0];
        for (int k = 1; k < v8net::N_MOVE; ++k) if (lg[k] > bv) { bv = lg[k]; best = k; }
        a.mx = a.my = 0;
        if (best > 0) {
            double ang = (best - 1) * 2.0 * 3.14159265358979323846 / 16.0;
            a.mx = (i64)std::llround(std::cos(ang) * 1000.0);
            a.my = (i64)std::llround(std::sin(ang) * 1000.0);
        }
        std::vector<std::pair<float,int>> mv;
        for (int k = 0; k < v8net::N_MOVE; ++k) mv.push_back({lg[k], k});
        std::sort(mv.begin(), mv.end(), [](auto& p, auto& q){ return p.first > q.first; });
        for (int k = 0; k < 18; ++k) moveRanks[k] = k < (int)mv.size() ? mv[k].second : 0;
        int ai = v8net::N_MOVE;
        int actBest = 0; float ab = lg[ai];
        for (int k = 1; k < v8net::N_ACT; ++k) if (lg[ai + k] > ab) { ab = lg[ai + k]; actBest = k; }
        a.act = actBest;
        a.ax = a.ay = 0;
        if (actBest == dart::A_THROW) {
            int off = v8net::N_MOVE + v8net::N_ACT;
            int tBest = 0; float tb = lg[off];
            for (int k = 1; k < v8net::N_THROW; ++k) if (lg[off + k] > tb) { tb = lg[off + k]; tBest = k; }
            double ang = v8::THROW_DEG[tBest] * 3.14159265358979323846 / 180.0;
            a.ax = (i64)std::llround(std::cos(ang) * 1000.0);
            a.ay = (i64)std::llround(std::sin(ang) * 1000.0);
        } else if (actBest == dart::A_MELEE || actBest == dart::A_DASH) {
            int off = v8net::N_MOVE + v8net::N_ACT + v8net::N_THROW + (actBest == dart::A_MELEE ? 0 : v8net::N_AIM);
            int tBest = 0; float tb = lg[off];
            for (int k = 1; k < v8net::N_AIM; ++k) if (lg[off + k] > tb) { tb = lg[off + k]; tBest = k; }
            double ang = tBest * 2.0 * 3.14159265358979323846 / 16.0;
            a.ax = (i64)std::llround(std::cos(ang) * 1000.0);
            a.ay = (i64)std::llround(std::sin(ang) * 1000.0);
        }
    }
    dart::Action rotateLocal(const dart::Obs& o, const dart::Action& a) const {
        const auto& me = o.me();
        const auto& e = o.p[1 - o.seat];
        double dx = me.x - e.x, dy = me.y - e.y;
        double r = std::max(1.0, std::sqrt(dx * dx + dy * dy));
        double ux = dx / r, uy = dy / r;
        dart::Action g = a;
        if (a.mx || a.my) {
            double lx = a.mx / 1000.0, ly = a.my / 1000.0;
            g.mx = (i64)std::llround((lx * ux - ly * uy) * 1000.0);
            g.my = (i64)std::llround((lx * uy + ly * ux) * 1000.0);
        }
        if (a.ax || a.ay) {
            double lx = a.ax / 1000.0, ly = a.ay / 1000.0;
            g.ax = (i64)std::llround((lx * ux - ly * uy) * 1000.0);
            g.ay = (i64)std::llround((lx * uy + ly * ux) * 1000.0);
        }
        return g;
    }
    bool pitRisk(const dart::Obs& o, const dart::Action& a) const {
        dart::Game sim(*gi, o);
        sim.p[o.seat].unknown = 0;
        sim.p[1 - o.seat].unknown = 1;
        sim.d[1 - o.seat].st = dart::D_HAND;
        for (int k = 0; k < 12 && !sim.over; ++k) {
            dart::Action acts[2];
            acts[o.seat] = (k == 0) ? a : dart::Action{};
            acts[1 - o.seat] = dart::Action{};
            sim.step(acts);
            if (!sim.p[o.seat].alive) {
                return sim.p[o.seat].cause == dart::K_FALL;
            }
        }
        return false;
    }
    dart::Action decide(const dart::Obs& o) {
        dart::Action out;
        const dart::Player& me = o.me();
        if (!me.alive) return out;
        ex.extract(*gi, o, feats.data());
        net.forward(feats.data(), logits.data(), scratch.data());
        int moveRanks[18];
        decode(logits, out, moveRanks);
        // ---------- legality + guards ----------
        const dart::Dart& md = o.my_dart();
        const dart::Config& c = gi->cfg;
        bool canAct = (me.st == dart::S_FREE || me.st == dart::S_RECALL);
        if (!canAct) out.act = dart::A_NONE;
        if (out.act == dart::A_THROW && md.st != dart::D_HAND) out.act = dart::A_NONE;
        if (out.act == dart::A_RECALL && !(md.st == dart::D_GROUND || md.st == dart::D_RISE)) out.act = dart::A_NONE;
        if (out.act == dart::A_DASH && me.cd > 0) out.act = dart::A_NONE;
        if (out.act == dart::A_MELEE && (me.st != dart::S_FREE && !(me.st == dart::S_DASH && c.dash_slash))) out.act = dart::A_NONE;
        dart::Action cand = rotateLocal(o, out);
        if (pitRisk(o, cand)) {
            bool fixed = false;
            for (int k = 0; k < 18 && !fixed; ++k) {
                dart::Action alt = cand;
                globalMove(o, moveRanks[k], alt.mx, alt.my);
                if (!pitRisk(o, alt)) { cand = alt; fixed = true; }
            }
            if (!fixed) { cand.mx = cand.my = 0; cand.act = dart::A_NONE; cand.ax = cand.ay = 0; }
        }
        return cand;
    }
};
