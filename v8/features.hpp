// V8 feature extractor: 256-dim physics features in the local (enemy->me) frame.
// Used by the data collector, the PPO vecenv and the final player_v8.cpp.
// Written from scratch for this project (concepts informed by public forum posts;
// no code reused from other entrants).
#pragma once
#include "dart.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <memory>
#include <queue>
#include <vector>

namespace v8 {

using namespace dart;

constexpr int FEAT_DIM = 256;
constexpr int N_MOVE = 17;    // 0=stop, 1..16 = compass steps of 22.5 deg
constexpr int N_ACT = 5;      // NONE THROW MELEE DASH RECALL
constexpr int N_THROW = 32;   // non-uniform 360 aim, front-dense
constexpr int N_AIM = 16;     // melee/dash aim compass
constexpr int N_OPP = 5;      // opponent act prediction head
constexpr int N_VALUE = 1;    // value head (RL)
constexpr int OUT_DIM = N_MOVE + N_ACT + N_THROW + N_AIM + N_AIM + N_OPP + N_VALUE;
// 17+5+32+16+16+5+1 = 92
static_assert(OUT_DIM == 92, "out dim");

constexpr double PI = 3.14159265358979323846;

// front-dense throw aim table (degrees, in local frame: 0 = toward enemy)
static constexpr double THROW_DEG[N_THROW] = {
    0.0, 1.5, 3.2, 5.5, 8.5, 12.0, 16.5, 22.0, 29.0, 38.0, 50.0, 65.0, 85.0, 108.0, 132.0, 156.0,
    180.0, -156.0, -132.0, -108.0, -85.0, -65.0, -50.0, -38.0, -29.0, -22.0, -16.5, -12.0, -8.5, -5.5, -3.2, -1.5};

inline int nearest_compass16(double ang_deg) {  // 16 bins
    double a = std::fmod(ang_deg, 360.0);
    if (a < 0) a += 360.0;
    return int(std::llround(a / 22.5)) & 15;
}
inline int nearest_throw(double ang_deg) {
    while (ang_deg <= -180.0) ang_deg += 360.0;
    while (ang_deg > 180.0) ang_deg -= 360.0;
    int best = 0; double bd = 1e9;
    for (int i = 0; i < N_THROW; ++i) {
        double d = std::fabs(ang_deg - THROW_DEG[i]);
        if (d > 180.0) d = 360.0 - d;
        if (d < bd) { bd = d; best = i; }
    }
    return best;
}

struct Body {
    i64 x = 0, y = 0, vx = 0, vy = 0, ax = 0, ay = 0;
    int st = S_FREE, timer = 0, cd = 0;
    Body() = default;
    explicit Body(const Player& p)
        : x(p.x), y(p.y), vx(p.vx), vy(p.vy), ax(p.ax), ay(p.ay), st(int(p.st)), timer(int(p.timer)), cd(int(p.cd)) {}
};

// Per collapse phase: usability mask, wall distances, BFS dist tables, escape deadlines.
struct PhaseMap {
    std::shared_ptr<Map> mapPtr;
    int nx = 0, ny = 0, N = 0;
    std::vector<uint8_t> usable;
    std::vector<float> room;             // distance to nearest wall/pit (mm)
    std::vector<int> latestWalk;         // last step this cell can be left on foot (NEVER=100000)
    std::vector<int> latestDash;         // same with dash available
    std::vector<uint8_t> apDist;         // APSP in cell steps (255=unreachable)
    static constexpr int NEVER = 100000;

    const Map& m() const { return *mapPtr; }
    int clampIdx(i64 x, i64 y) const {
        int gx = std::clamp(int(cell_index(x)), 0, nx - 1);
        int gy = std::clamp(int(cell_index(y)), 0, ny - 1);
        return gy * nx + gx;
    }
    int nearestUsable(i64 x, i64 y) const {
        int gx = std::clamp(int(cell_index(x)), 0, nx - 1);
        int gy = std::clamp(int(cell_index(y)), 0, ny - 1);
        int id = gy * nx + gx;
        if (usable[size_t(id)]) return id;
        for (int r = 1; r <= 3; ++r) {
            for (int dy = -r; dy <= r; ++dy) {
                for (int dx = -r; dx <= r; ++dx) {
                    if (std::abs(dx) != r && std::abs(dy) != r) continue;
                    int x = gx + dx, y = gy + dy;
                    if (x < 0 || x >= nx || y < 0 || y >= ny) continue;
                    int v = y * nx + x;
                    if (usable[size_t(v)]) return v;
                }
            }
        }
        return id;
    }
    double sample(const std::vector<float>& f, i64 px, i64 py) const {
        double gx = std::clamp(double(px) / CELL - 0.5, 0.0, double(nx - 1));
        double gy = std::clamp(double(py) / CELL - 0.5, 0.0, double(ny - 1));
        int x0 = int(gx), y0 = int(gy);
        int x1 = std::min(x0 + 1, nx - 1), y1 = std::min(y0 + 1, ny - 1);
        double fx = gx - x0, fy = gy - y0;
        return (1.0 - fy) * ((1.0 - fx) * f[y0 * nx + x0] + fx * f[y0 * nx + x1]) +
               fy * ((1.0 - fx) * f[y1 * nx + x0] + fx * f[y1 * nx + x1]);
    }
    int sampleLatest(const std::vector<int>& arr, i64 px, i64 py) const {
        return arr[size_t(nearestUsable(px, py))];
    }
    int bfsSteps(i64 ax, i64 ay, i64 bx, i64 by) const {  // cell steps, 255 = unreachable
        int u = nearestUsable(ax, ay), v = nearestUsable(bx, by);
        if (u == v) return 0;
        return apDist[size_t(u) * size_t(N) + size_t(v)];
    }
    double bfsMm(i64 ax, i64 ay, i64 bx, i64 by) const {
        int d = bfsSteps(ax, ay, bx, by);
        if (d >= 254) return 25000.0;
        return double(d) * double(CELL);
    }
};

// Full terrain context for one game: all phases precomputed.
struct Terrain {
    std::vector<PhaseMap> phases;
    int nx = 0, ny = 0;
    int phaseOf(i64 t, const Config& c) const {
        if (t < c.col_start) return 0;
        int f = int((t - c.col_start) / c.col_every) + 1;
        return std::min(f, int(phases.size()) - 1);
    }
    const PhaseMap& at(int f) const { return phases[size_t(f)]; }
};

inline void build_phase(const Config& c, const Map& base, int f, PhaseMap& z) {
    i64 t = f ? c.col_start + (f - 1) * c.col_every : 0;
    z.mapPtr = std::make_shared<Map>(f ? live_map(c, base, t) : base);
    const Map& m = z.m();
    z.nx = m.nx; z.ny = m.ny; z.N = z.nx * z.ny;
    z.usable.resize(z.N); z.room.resize(z.N);
    z.latestWalk.assign(z.N, PhaseMap::NEVER);
    z.latestDash.assign(z.N, PhaseMap::NEVER);
    // usable + room
    for (int y = 0; y < z.ny; ++y) for (int x = 0; x < z.nx; ++x) {
        int j = y * z.nx + x;
        int cell = m.at(x, y);
        z.usable[j] = uint8_t(cell == C_GRASS || cell == C_FLOOR);
        double minSq = 3500.0 * 3500.0;
        for (int dy = -5; dy <= 5; ++dy) for (int dx = -5; dx <= 5; ++dx) {
            int cc = m.at(x + dx, y + dy);
            if (cc != C_PIT && cc != C_WALL) continue;
            double a = std::max(0.0, std::abs(dx) * double(CELL) - CELL * 0.5);
            double b = std::max(0.0, std::abs(dy) * double(CELL) - CELL * 0.5);
            minSq = std::min(minSq, a * a + b * b);
        }
        z.room[j] = float(std::sqrt(minSq));
    }
    // escape deadlines: cell j with collapse wave w can be occupied until
    // col_start + f*col_every - 1 where f = last phase (0..w-1) in which j still
    // connects to a never-collapsing cell.
    {
        std::vector<int> waveOf(z.N, int(base.nwave) + 1);
        std::vector<int8_t> neverCol(z.N, 0);
        for (int y = 0; y < z.ny; ++y) for (int x = 0; x < z.nx; ++x) {
            int j = y * z.nx + x;
            int w = base.wave(x, y);
            if (w < 0 || w >= base.nwave) { waveOf[j] = int(base.nwave) + 1; neverCol[j] = 1; }
            else waveOf[j] = w;
        }
        std::vector<uint8_t> reach(z.N, 0);
        std::vector<int> q(z.N);
        std::vector<std::vector<uint8_t>> reachPerPhase;
        // flood each phase from neverColl cells
        int nPhase = int(base.nwave) + 1;
        for (int f = 0; f < nPhase; ++f) {
            // usable at phase f: collapse waves <= f are gone
            std::fill(reach.begin(), reach.end(), uint8_t(0));
            int head = 0, tail = 0;
            for (int j = 0; j < z.N; ++j) {
                if (!neverCol[j]) continue;
                if (waveOf[j] <= f) continue;   // even neverCol cells may be... neverCol means wave>nwave, so fine
                reach[j] = 1; q[tail++] = j;
            }
            while (head < tail) {
                int u = q[head++];
                int ux = u % z.nx, uy = u / z.nx;
                for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                    if (!dx && !dy) continue;
                    int x = ux + dx, y = uy + dy;
                    if (x < 0 || x >= z.nx || y < 0 || y >= z.ny) continue;
                    int v = y * z.nx + x;
                    if (reach[v] || waveOf[v] <= f) continue;   // collapsed at phase f -> blocked
                    reach[v] = 1; q[tail++] = v;
                }
            }
            reachPerPhase.push_back(reach);
        }
        for (int j = 0; j < z.N; ++j) {
            int w = waveOf[j];
            if (neverCol[j] || w > int(base.nwave)) { z.latestWalk[j] = PhaseMap::NEVER; z.latestDash[j] = PhaseMap::NEVER; continue; }
            int lastF = -1;
            for (int f = 0; f < w; ++f) {
                if (reachPerPhase[size_t(f)][size_t(j)]) lastF = f;
            }
            if (lastF < 0) { z.latestWalk[j] = 0; z.latestDash[j] = 0; }
            else {
                i64 lim = c.col_start + (i64(lastF)) * c.col_every - 1;
                z.latestWalk[j] = int(std::max<i64>(0, lim));
                z.latestDash[j] = int(std::max<i64>(0, lim));
            }
        }
    }
    // APSP BFS over usable cells (8-dir adjacency)
    z.apDist.assign(size_t(z.N) * size_t(z.N), 255);
    std::vector<uint8_t> dist(z.N);
    std::vector<int> q(z.N);
    for (int s = 0; s < z.N; ++s) {
        if (!z.usable[size_t(s)]) continue;
        std::fill(dist.begin(), dist.end(), uint8_t(255));
        int head = 0, tail = 0;
        q[tail++] = s; dist[size_t(s)] = 0;
        uint8_t* row = z.apDist.data() + size_t(s) * size_t(z.N);
        while (head < tail) {
            int u = q[head++];
            int ux = u % z.nx, uy = u / z.nx;
            uint8_t du = dist[size_t(u)];
            row[u] = du;
            if (du == 255) continue;
            for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
                if (!dx && !dy) continue;
                int x = ux + dx, y = uy + dy;
                if (x < 0 || x >= z.nx || y < 0 || y >= z.ny) continue;
                int v = y * z.nx + x;
                if (!z.usable[size_t(v)] || dist[size_t(v)] != 255) continue;
                dist[size_t(v)] = uint8_t(du + 1);
                q[tail++] = v;
            }
        }
    }
}

inline void build_terrain(const Config& c, const Map& base, Terrain& t) {
    t.nx = base.nx; t.ny = base.ny;
    t.phases.resize(size_t(base.nwave) + 1);
    for (int f = 0; f <= base.nwave; ++f) build_phase(c, base, f, t.phases[size_t(f)]);
}

// Per-game running stats (opponent behaviour tracking).
struct Stats {
    // opponent visible counters
    double throwCount = 0, meleeCount = 0, dashCount = 0, recallCount = 0, blockCount = 0;
    double stepsSeen = 0, stepsFree = 0, stepsDash = 0, stepsRecall = 0, stepsHand = 0;
    double throwAimErr = 0;   // mean |aim - direction to me| when enemy throws
    double recallWhileHidden = 0;
    double myThrowBlocked = 0, myThrows = 0;
    double enemyDartFlyingSteps = 0;
    double enemyPicked = 0;
    double clashCount = 0;
    double lastThrowT = -1000, lastRecallT = -1000;
};

struct FeatureFrame {
    std::array<float, FEAT_DIM> f{};
};

// ---------------------------------------------------------------- action encoding
struct ActionLabel {
    uint8_t move = 0;       // 0 stop, 1..16 compass
    uint8_t act = 0;        // 0..4
    uint8_t aim = 0;        // throw 0..31 or melee/dash 0..15 (nearest bin)
};

inline int move_bin(i64 mx, i64 my) {
    if (ilen(mx, my) < 500) return 0;
    double ang = std::atan2(double(my), double(mx)) * 180.0 / PI;
    return nearest_compass16(ang) + 1;
}
inline ActionLabel encode_action(const Action& a) {
    ActionLabel L;
    L.move = uint8_t(move_bin(a.mx, a.my));
    L.act = uint8_t(std::clamp<i64>(a.act, 0, 4));
    double ang = std::atan2(double(a.ay), double(a.ax)) * 180.0 / PI;
    if (a.act == A_THROW) L.aim = uint8_t(nearest_throw(ang));
    else if (a.act == A_MELEE || a.act == A_DASH) L.aim = uint8_t(nearest_compass16(ang));
    else L.aim = 0;
    return L;
}

// ----------------------------------------------------------------- feature extraction
// Frame: enemy->me unit axis (ux), perpendicular (uy). Features are z-scored-ish by fixed scales.
struct Extractor {
    Terrain terrain;
    Stats stats;
    std::vector<Body> myHist;   // my past positions (ring)
    std::vector<Body> enHist;   // enemy seen past positions (ring, with vis flag)
    int histCap = 8;
    int lastT = -1;

    void init(const GameInfo& gi) {
        build_terrain(gi.cfg, gi.M(), terrain);
        stats = Stats();
        myHist.clear();
        enHist.clear();
        lastT = -1;
    }

    // precompute per frame the local frame and enemy prediction
    struct Local {
        double ux = 1, uy = 0;          // unit from enemy to me
        double ex = 0, ey = 0;          // enemy pos
        double mx = 0, my = 0;          // my pos
        double along(double ax, double ay) const { return (ax - ex) * ux + (ay - ey) * uy; }
        double across(double ax, double ay) const { return -(ax - ex) * uy + (ay - ey) * ux; }
        double alongV(double vx, double vy) const { return vx * ux + vy * uy; }
        double acrossV(double vx, double vy) const { return -vx * uy + vy * ux; }
    };

    void updateStats(const Obs& o, const GameInfo& gi) {
        const int them = 1 - o.seat;
        const Player& e = o.p[them];
        const Dart& ed = o.d[them];
        const Dart& md = o.d[o.seat];
        const Player& me = o.me();
        if (o.t != lastT + 1) { /* reset window guards */ }
        lastT = int(o.t);
        if (e.vis && e.alive) {
            stats.stepsSeen += 1;
            if (e.st == S_FREE) stats.stepsFree += 1;
            if (e.st == S_DASH) stats.stepsDash += 1;
            if (e.st == S_RECALL) stats.stepsRecall += 1;
            if (ed.st == D_HAND) stats.stepsHand += 1;
            if (e.st == S_THROW) {
                stats.throwCount += 1;
                stats.lastThrowT = o.t;
                double ang = std::atan2(double(e.ay), double(e.ax));
                double toMe = std::atan2(double(me.y - e.y), double(me.x - e.x));
                double d = std::fabs(ang - toMe);
                while (d > PI) d = std::fabs(d - 2 * PI);
                stats.throwAimErr += d;
            }
            if (e.st == S_SLASH || e.st == S_KICK) stats.meleeCount += 1;
            if (e.st == S_RECALL && stats.lastRecallT != o.t) { stats.recallCount += 1; stats.lastRecallT = o.t; }
        }
        if (dart_flying(ed.st)) stats.enemyDartFlyingSteps += 1;
        // block detection via events is not available in the collect loop cheaply;
        // instead track via enemy dart state transitions observed:
        if (ed.st == D_GROUND && e.vis) stats.enemyPicked += 0;  // placeholder
        (void)gi;
    }

    void extract(const GameInfo& gi, const Obs& o, float* out) {
        const int them = 1 - o.seat;
        const Player& e = o.p[them];
        const Player& me = o.me();
        const Dart& md = o.d[o.seat];
        const Dart& ed = o.d[them];
        const Config& c = gi.cfg;
        std::fill(out, out + FEAT_DIM, 0.0f);

        // local frame
        double dx = me.x - e.x, dy = me.y - e.y;
        double r = std::max(1.0, std::sqrt(dx * dx + dy * dy));
        Local L{double(dx) / r, double(dy) / r, double(e.x), double(e.y), double(me.x), double(me.y)};
        // mirror so that local frame is stable: define ux as enemy->me always.

        auto set = [&](int i, double v) { out[i] = float(std::clamp(v, -8.0, 8.0)); };
        int i = 0;

        // [0..31] scalar block
        set(i++, L.along(me.x, me.y) / 6000.0);          // 0 along dist
        set(i++, L.across(me.x, me.y) / 6000.0);         // 1 across
        set(i++, r / 6000.0);                            // 2 distance
        set(i++, L.alongV(me.vx, me.vy) / 250.0);        // 3
        set(i++, L.acrossV(me.vx, me.vy) / 250.0);       // 4
        set(i++, L.alongV(e.vx, e.vy) / 250.0);          // 5 (delayed)
        set(i++, L.acrossV(e.vx, e.vy) / 250.0);         // 6
        set(i++, (e.st == S_FREE) ? 1.0 : 0.0);          // 7
        set(i++, (e.st == S_DASH) ? 1.0 : 0.0);          // 8
        set(i++, (e.st == S_THROW) ? 1.0 : 0.0);         // 9
        set(i++, (e.st == S_SLASH || e.st == S_KICK) ? 1.0 : 0.0);  // 10
        set(i++, (e.st == S_RECALL) ? 1.0 : 0.0);        // 11
        set(i++, (e.st == S_STUN) ? 1.0 : 0.0);          // 12
        set(i++, double(e.timer) / 20.0);                // 13
        set(i++, double(e.cd) / 20.0);                   // 14
        set(i++, double(me.st) / 10.0);                  // 15
        set(i++, double(me.timer) / 20.0);               // 16
        set(i++, double(me.cd) / 20.0);                  // 17
        set(i++, (e.vis && e.alive) ? 1.0 : 0.0);        // 18
        set(i++, double(e.expose) / 10.0);               // 19
        // my dart (0-delay)
        set(i++, double(md.st) / 4.0);                   // 20
        set(i++, L.along(md.x, md.y) / 6000.0);          // 21
        set(i++, L.across(md.x, md.y) / 6000.0);         // 22
        set(i++, L.alongV(md.vx, md.vy) / 1000.0);       // 23
        set(i++, L.acrossV(md.vx, md.vy) / 1000.0);      // 24
        set(i++, double(md.age) / 40.0);                 // 25
        // enemy dart (delayed)
        set(i++, double(ed.st) / 4.0);                   // 26
        set(i++, L.along(ed.x, ed.y) / 6000.0);          // 27
        set(i++, L.across(ed.x, ed.y) / 6000.0);         // 28
        set(i++, L.alongV(ed.vx, ed.vy) / 1000.0);       // 29
        set(i++, L.acrossV(ed.vx, ed.vy) / 1000.0);      // 30
        set(i++, double(o.t) / 800.0);                   // 31
        // assert i==32
        int idx32 = i;

        // [32..95] 16-dir scans (4 per dir)
        // dirs are in local frame: dir k -> angle k*22.5deg; global vec = rotate (ux,uy) by ang
        double cosT[16], sinT[16];
        for (int k = 0; k < 16; ++k) {
            double ang = k * PI / 8.0;
            cosT[k] = std::cos(ang); sinT[k] = std::sin(ang);
        }
        int phase = terrain.phaseOf(o.t, c);
        const PhaseMap& pm = terrain.at(phase);
        double roomMe = pm.sample(pm.room, me.x, me.y) / 1000.0;
        for (int k = 0; k < 16; ++k) {
            // global dir from me
            double gx = L.ux * cosT[k] - L.uy * sinT[k];
            double gy = L.ux * sinT[k] + L.uy * cosT[k];
            // a) walk clearance: up to 5 steps of 420mm
            double clear = 0;
            for (int s = 1; s <= 5; ++s) {
                i64 px = std::lround(me.x + gx * 420.0 * s);
                i64 py = std::lround(me.y + gy * 420.0 * s);
                if (!standable(gi, px, py, o.t + s) || circle_hits_wall(gi.M(), c.body_r, px, py)) break;
                clear += 0.2;
            }
            set(idx32 + k * 4 + 0, clear);
            // b) dash safety: dash endpoint standable, path wall-free
            i64 jx = std::lround(gx * double(c.dash_t) * c.dash_v);
            i64 jy = std::lround(gy * double(c.dash_t) * c.dash_v);
            bool dashOK = true;
            for (int s = 1; s <= 6; ++s) {
                i64 px = me.x + jx * s / 6, py = me.y + jy * s / 6;
                if (circle_hits_wall(gi.M(), c.body_r, px, py)) { dashOK = false; break; }
            }
            i64 ex2 = me.x + jx, ey2 = me.y + jy;
            dashOK = dashOK && standable(gi, ex2, ey2, o.t + c.dash_t) && gi.M().inside(ex2, ey2);
            set(idx32 + k * 4 + 1, dashOK ? 1.0 : 0.0);
            // c) melee reach on predicted enemy pos (extrapolate delayed enemy along vel)
            i64 pex = e.x + e.vx * 4, pey = e.y + e.vy * 4;
            double mdx2 = pex - me.x, mdy2 = pey - me.y;
            double md2 = std::sqrt(mdx2 * mdx2 + mdy2 * mdy2);
            double mdxn = md2 > 1 ? mdx2 / md2 : 0, mdyn = md2 > 1 ? mdy2 / md2 : 0;
            double align = mdxn * gx + mdyn * gy;
            double range = c.slash_reach + 400.0;
            set(idx32 + k * 4 + 2, (align > 0.6 && md2 < range) ? align * (1.0 - md2 / (range + 400.0)) : 0.0);
            // d) enemy dart threat along this dir: distance from me to enemy dart path
            double thx = ed.x - me.x, thy = ed.y - me.y;
            double thLen = std::sqrt(thx * thx + thy * thy);
            double thn = thLen > 1 ? (thx * gx + thy * gy) / thLen : 0.0;
            set(idx32 + k * 4 + 3, thn > 0.5 ? thn * (1.0 - std::min(1.0, thLen / 6000.0)) : 0.0);
        }
        int idx96 = i = 96;

        // [96..127] enemy dart trajectory prediction (delayed dart extrapolated forward 0..14 steps)
        {
            // simulate dart flight from delayed state (approx: use step len table)
            i64 px = ed.x, py = ed.y;
            double ang = std::atan2(double(ed.vy), double(ed.vx));
            double minD = 1e9; int minK = -1;
            for (int k = 0; k < 8; ++k) {
                int age = int(ed.age) + k * 2;
                double stepLen = 0;
                if (ed.st == D_OUT) stepLen = std::max(double(c.dart_vmin), double(c.dart_v - age * c.dart_dec));
                else if (ed.st == D_BACK) stepLen = age < c.dart_hang ? 0 : std::min(double(c.ret_v), double(c.ret_v0 + (age - c.dart_hang) * c.ret_acc));
                else if (ed.st == D_CALL) stepLen = std::min(double(c.recall_v), double(c.ret_v0 + age * c.ret_acc));
                px += i64(std::cos(ang) * stepLen * 2);
                py += i64(std::sin(ang) * stepLen * 2);
                double ddx = px - me.x, ddy = py - me.y;
                double d = std::sqrt(ddx * ddx + ddy * ddy);
                set(i++, L.along(px, py) / 6000.0);
                set(i++, L.across(px, py) / 6000.0);
                set(i++, d / 6000.0);
                if (d < minD) { minD = d; minK = k; }
            }
            // closest approach of the predicted path
            set(i++, minD / 6000.0);
            set(i++, minK >= 0 ? double(minK) / 8.0 : 0.0);
            // my dart returning/coming toward me (0-delay)
            double mx2 = md.x - me.x, my2 = md.y - me.y;
            double mdd = std::sqrt(mx2 * mx2 + my2 * my2);
            double vdot = mdd > 1 ? (md.vx * mx2 + md.vy * my2) / mdd : 0;
            set(i++, dart_flying(md.st) ? vdot / 1000.0 : 0.0);   // is my dart approaching me (catchable)?
            set(i++, mdd / 6000.0);
            set(i++, dart_flying(md.st) ? 1.0 : 0.0);
            set(i++, md.st == D_GROUND ? 1.0 : 0.0);
            set(i++, md.st == D_HAND ? 1.0 : 0.0);
            set(i++, ed.st == D_HAND ? 1.0 : 0.0);
            set(i++, dart_flying(ed.st) ? 1.0 : 0.0);
        }
        i = 128;
        int idx128 = i;

        // [128..159] PhaseMap distances (current + next phase)
        for (int f : {phase, std::min(phase + 1, int(terrain.phases.size()) - 1)}) {
            const PhaseMap& z = terrain.at(f);
            set(i++, z.bfsMm(me.x, me.y, e.x, e.y) / 12000.0);          // me->enemy
            set(i++, z.bfsMm(me.x, me.y, md.x, md.y) / 12000.0);        // me->my dart
            set(i++, z.bfsMm(me.x, me.y, ed.x, ed.y) / 12000.0);        // me->enemy dart
            set(i++, z.sampleLatest(z.latestWalk, me.x, me.y) > o.t + 10 ? 1.0 : 0.0);   // safe now
            set(i++, (z.sampleLatest(z.latestWalk, me.x, me.y) - double(o.t)) / 100.0);   // escape margin
            set(i++, z.sampleLatest(z.latestWalk, e.x, e.y) > o.t + 10 ? 1.0 : 0.0);     // enemy safe
            set(i++, z.sample(z.room, me.x, me.y) / 2000.0);
            set(i++, z.sample(z.room, e.x, e.y) / 2000.0);
        }
        i = 160;
        int idx160 = i;

        // [160..191] behaviour stats (32)
        {
            double seen = std::max(1.0, stats.stepsSeen);
            set(i++, stats.throwCount / seen * 40.0);
            set(i++, stats.meleeCount / seen * 40.0);
            set(i++, stats.dashCount / seen * 40.0);
            set(i++, stats.recallCount / seen * 40.0);
            set(i++, stats.blockCount / seen * 40.0);
            set(i++, stats.stepsFree / seen);
            set(i++, stats.stepsDash / seen);
            set(i++, stats.stepsRecall / seen);
            set(i++, stats.stepsHand / seen);
            set(i++, stats.throwAimErr / std::max(1.0, stats.throwCount) / 3.0);
            set(i++, double(o.t - stats.lastThrowT) / 100.0);
            set(i++, double(o.t - stats.lastRecallT) / 100.0);
            set(i++, stats.myThrows > 0 ? stats.myThrowBlocked / stats.myThrows * 10.0 : 0.0);
            set(i++, stats.enemyDartFlyingSteps / std::max(1.0, seen));
            set(i++, stats.clashCount / seen * 40.0);
            set(i++, stats.enemyPicked / seen * 40.0);
            // mirrored own behaviour
            set(i++, stats.throwCount * 0 + 0.0);  // placeholder own stats
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
        }
        i = 192;
        int idx192 = i;

        // [192..223] history: my last 4 positions, enemy last 4 seen positions (local)
        {
            myHist.push_back(Body(me));
            if (int(myHist.size()) > histCap) myHist.erase(myHist.begin());
            enHist.push_back(Body(e));
            if (int(enHist.size()) > histCap) enHist.erase(enHist.begin());
            int n = int(myHist.size());
            for (int k = 0; k < 4; ++k) {
                int j = n - 1 - k * 2;
                if (j < 0) { set(i++, 0); set(i++, 0); continue; }
                const Body& b = myHist[size_t(j)];
                set(i++, L.along(b.x, b.y) / 3000.0);
                set(i++, L.across(b.x, b.y) / 3000.0);
            }
            int m = int(enHist.size());
            for (int k = 0; k < 4; ++k) {
                int j = m - 1 - k * 2;
                if (j < 0 || !e.vis) { set(i++, 0); set(i++, 0); continue; }
                const Body& b = enHist[size_t(j)];
                set(i++, L.along(b.x, b.y) / 3000.0);
                set(i++, L.across(b.x, b.y) / 3000.0);
            }
            // extrapolated enemy now-pos (delayed + 4 steps vel)
            i64 pex = e.x + e.vx * 4, pey = e.y + e.vy * 4;
            set(i++, L.along(pex, pey) / 6000.0);
            set(i++, L.across(pex, pey) / 6000.0);
            set(i++, (std::sqrt(dx * dx + dy * dy) - std::sqrt(double((pex - me.x) * (pex - me.x) + (pey - me.y) * (pey - me.y)))) / 3000.0);
        }
        i = 224;
        int idx224 = i;

        // [224..255] legality + aux
        {
            bool hand = md.st == D_HAND;
            bool ground = md.st == D_GROUND || md.st == D_RISE;
            bool flying = dart_flying(md.st);
            set(i++, hand ? 1.0 : 0.0);
            set(i++, ground ? 1.0 : 0.0);
            set(i++, flying ? 1.0 : 0.0);
            set(i++, me.cd == 0 ? 1.0 : 0.0);
            set(i++, (me.st == S_FREE || me.st == S_RECALL) ? 1.0 : 0.0);
            set(i++, (e.st == S_STUN || e.st == S_THROW || e.st == S_SLASH || e.st == S_KICK) ? 1.0 : 0.0);  // enemy locked
            set(i++, double(c.throw_pre) / 20.0);
            set(i++, double(c.slash_pre) / 20.0);
            set(i++, double(c.dash_pre) / 20.0);
            set(i++, double(c.recall_pre) / 20.0);
            set(i++, roomMe / 2.0);
            set(i++, pm.sample(pm.room, e.x, e.y) / 2000.0);
            // collapse wave proximity
            i64 fallen, warn;
            collapse_state(c, gi.M(), o.t, fallen, warn);
            set(i++, warn >= 0 ? (double(warn - o.t) / 40.0) : -1.0);
            set(i++, fallen >= 0 ? (double(fallen - o.t) / 40.0) : -1.0);
            // grass hiding
            int gx = cell_index(me.x), gy = cell_index(me.y);
            set(i++, gi.M().at(gx, gy) == C_GRASS ? 1.0 : 0.0);
            int gex = cell_index(e.x), gey = cell_index(e.y);
            set(i++, e.vis && gi.M().at(gex, gey) == C_GRASS ? 1.0 : 0.0);
            set(i++, e.vis ? 0.0 : 1.0);  // enemy hidden
            // my grass exposure
            set(i++, double(me.expose) / 10.0);
            // distances to spawn safety
            set(i++, L.along(gi.base_x[them], gi.base_y[them]) / 9000.0);
            set(i++, L.across(gi.base_x[them], gi.base_y[them]) / 9000.0);
            // remaining to end
            set(i++, double(800 - o.t) / 800.0);
            // who holds the only weapons
            set(i++, (md.st == D_HAND && ed.st != D_HAND) ? 1.0 : 0.0);
            set(i++, (ed.st == D_HAND && md.st != D_HAND) ? 1.0 : 0.0);
            set(i++, (md.st == D_HAND && ed.st == D_HAND) ? 1.0 : 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
            set(i++, 0.0);
        }
        i = 256;
        // clamp everything softly
        for (int k = 0; k < FEAT_DIM; ++k) {
            float v = out[k];
            if (v < -8.0f) v = -8.0f;
            if (v > 8.0f) v = 8.0f;
            out[k] = v;
        }
        (void)idx32; (void)idx96; (void)idx128; (void)idx160; (void)idx192; (void)idx224;
    }
};

}  // namespace v8
