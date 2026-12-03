// V8 PPO rollout sampler (local only): runs my V8Bot (weights from file)
// against a compiled-in opponent; writes per-step (feat, logits, action bins,
// value, done, reward) to a binary file for the python PPO trainer.
// Usage: rollout.exe <map.txt> <seed> <weight.bin> <out.dat> <my_seat> <opp_mode>
//   opp_mode: 0=self(mirror, same weights) 1=strong 2=astra-t 3=hyperion
#include "dart.hpp"
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <cstring>
#include <cmath>
#include <algorithm>
#include <vector>
using namespace dart;

namespace v8net {
constexpr int FEAT_DIM = 256;
constexpr int OUT_DIM = 92;
constexpr int N_MOVE = 17;
constexpr int N_ACT = 5;
constexpr int N_THROW = 32;
constexpr int N_AIM = 16;
}

#include "features.hpp"
#define V8_ROLLOUT
#include "runtime.hpp.tpl"

dart::Action opp_strong(const dart::GameInfo&, const dart::Obs&);
dart::Action opp_astra(const dart::GameInfo&, const dart::Obs&);
dart::Action opp_hyper(const dart::GameInfo&, const dart::Obs&);

// encode the GLOBAL final action back to LOCAL bins for PPO ratio
static void final_bins(const dart::Obs& o, const dart::Action& a, uint8_t& mv, uint8_t& act, uint8_t& aim) {
    const auto& me = o.me();
    const auto& e = o.p[1 - o.seat];
    double rx = me.x - e.x, ry = me.y - e.y;
    double rr = std::max(1.0, std::sqrt(rx * rx + ry * ry));
    double ux = rx / rr, uy = ry / rr;
    double wx = -uy, wy = ux;
    auto rotbin = [&](double mx, double my) {
        double lx = (mx * ux + my * uy) / 1000.0;
        double ly = (mx * wx + my * wy) / 1000.0;
        if (std::sqrt(lx * lx + ly * ly) < 0.5) return 0;
        double ang = std::atan2(ly, lx) * 180.0 / 3.14159265358979323846;
        double aa = std::fmod(ang, 360.0);
        if (aa < 0) aa += 360.0;
        return int(std::llround(aa / 22.5)) % 16 + 1;
    };
    mv = uint8_t(rotbin(double(a.mx), double(a.my)));
    act = uint8_t(std::clamp<i64>(a.act, 0, 4));
    aim = 0;
    if (a.act == dart::A_THROW) {
        double lx = (a.ax * ux + a.ay * uy) / 1000.0;
        double ly = (a.ax * wx + a.ay * wy) / 1000.0;
        double ang = std::atan2(ly, lx) * 180.0 / 3.14159265358979323846;
        while (ang <= -180.0) ang += 360.0;
        while (ang > 180.0) ang -= 360.0;
        int best = 0; double bd = 1e9;
        for (int i = 0; i < v8net::N_THROW; ++i) {
            double d = std::fabs(ang - v8::THROW_DEG[i]);
            if (d > 180.0) d = 360.0 - d;
            if (d < bd) { bd = d; best = i; }
        }
        aim = uint8_t(best);
    } else if (a.act == dart::A_MELEE || a.act == dart::A_DASH) {
        double lx = (a.ax * ux + a.ay * uy) / 1000.0;
        double ly = (a.ax * wx + a.ay * wy) / 1000.0;
        double ang = std::atan2(ly, lx) * 180.0 / 3.14159265358979323846;
        double aa = std::fmod(ang, 360.0);
        if (aa < 0) aa += 360.0;
        aim = uint8_t(int(std::llround(aa / 22.5)) % 16);
    }
}

int main(int argc, char** argv) {
    if (argc != 7) return 2;
    std::ifstream input(argv[1]);
    std::ostringstream contents;
    contents << input.rdbuf();
    auto map = std::make_shared<dart::Map>();
    if (!input || !dart::parse_map(contents.str(), *map).empty()) return 3;
    dart::Config config;
    dart::Game game(config, map, false, std::stoull(argv[2]));
    int seat = std::stoi(argv[5]);
    int oppMode = std::stoi(argv[6]);
    dart::GameInfo gi[2] = {game.info_for(0, 10, 1000), game.info_for(1, 10, 1000)};
    for (int i = 0; i < 2; ++i) {
        std::istringstream header(dart::protocol_header(gi[i]));
        dart::GameInfo transmitted;
        if (!dart::read_info(header, transmitted)) return 4;
        gi[i] = transmitted;
    }
    V8Bot meBot[2];
    meBot[0].init(gi[seat]); meBot[1].init(gi[1 - seat]);
    meBot[0].weightPath = argv[3];
    meBot[1].weightPath = argv[3];

    struct Step {
        float feat[256];
        float logits[92];
        uint8_t mv, act, aim;
    };
    std::vector<Step> steps;
    steps.reserve(900);
    while (!game.over && game.t < 800) {
        dart::Action acts[2];
        for (int s = 0; s < 2; ++s) {
            dart::Obs o = game.observe(s);
            dart::Action a;
            if (s == seat) {
                a = meBot[0].decide(o);
                Step st;
                std::memcpy(st.feat, meBot[0].feats.data(), 256 * 4);
                std::memcpy(st.logits, meBot[0].logits.data(), 92 * 4);
                final_bins(o, a, st.mv, st.act, st.aim);
                steps.push_back(st);
            } else {
                if (oppMode == 0) a = meBot[1].decide(o);
                else if (oppMode == 1) a = opp_strong(gi[s], o);
                else if (oppMode == 2) a = opp_astra(gi[s], o);
                else a = opp_hyper(gi[s], o);
            }
            acts[s] = a;
        }
        game.step(acts);
    }
    double reward = 0;
    if (game.winner == seat) reward = 1;
    else if (game.winner < 0) reward = 0;
    else reward = -1;
    std::ofstream out(argv[4], std::ios::binary);
    if (!out) return 5;
    uint32_t n = uint32_t(steps.size());
    out.write((const char*)&n, 4);
    for (auto& st : steps) {
        out.write((const char*)st.feat, 256 * 4);
        out.write((const char*)st.logits, 92 * 4);
        out.put(char(st.mv)); out.put(char(st.act)); out.put(char(st.aim));
    }
    int32_t ir = int32_t(reward * 1000);
    out.write((const char*)&ir, 4);
    out.close();
    std::cout << n << " " << game.winner << " " << game.t << "\n";
    return 0;
}
