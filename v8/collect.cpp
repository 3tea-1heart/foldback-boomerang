// V8 data collector: runs a 1v1 between two compiled-in bots, extracts
// 256-dim features per sampled frame and writes binary samples.
// Usage: collect.exe <map.txt> <seed> <seat_of_ours> <out.dat> <sample_every>
// Sample record: float feat[256] | uint8 move | uint8 act | uint8 aim | uint8 opp_act
#include "dart.hpp"
#include "features.hpp"
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <sstream>
#include <utility>

dart::Action ours(const dart::GameInfo&, const dart::Obs&);
dart::Action other(const dart::GameInfo&, const dart::Obs&);
using namespace dart;

int main(int argc, char** argv) {
    if (argc != 6) return 2;
    std::ifstream input(argv[1]);
    std::ostringstream contents;
    contents << input.rdbuf();
    auto map = std::make_shared<dart::Map>();
    if (!input || !dart::parse_map(contents.str(), *map).empty()) return 3;
    dart::Config config;
    dart::Game game(config, map, false, std::stoull(argv[2]));
    int seat = std::stoi(argv[3]);
    int sampleEvery = std::stoi(argv[5]);
    dart::GameInfo gi[2] = {game.info_for(0, 10, 1000), game.info_for(1, 10, 1000)};
    for (int i = 0; i < 2; ++i) {
        std::istringstream header(dart::protocol_header(gi[i]));
        dart::GameInfo transmitted;
        if (!dart::read_info(header, transmitted)) return 4;
        gi[i] = transmitted;
    }
    v8::Extractor ex[2];
    ex[0].init(gi[0]);
    ex[1].init(gi[1]);
    std::ofstream out(argv[4], std::ios::binary);
    if (!out) return 5;
    uint32_t count = 0;
    int stopRun = 0;
    while (!game.over) {
        dart::Action acts[2];
        for (int s = 0; s < 2; ++s) {
            dart::Obs o = game.observe(s);
            dart::Action a = (s == seat) ? ours(gi[s], o) : other(gi[s], o);
            acts[s] = a;
            if (s == seat && game.t % sampleEvery == 0 && o.p[s].alive) {
                // downsample long runs of standing still (keep RECALL frames)
                bool isStop = (ilen(a.mx, a.my) < 500);
                if (isStop && a.act != dart::A_RECALL) ++stopRun; else stopRun = 0;
                if (isStop && a.act != dart::A_RECALL && stopRun % 4 != 1) continue;
                v8::FeatureFrame ff;
                ex[s].extract(gi[s], o, ff.f.data());
                // rotate the teacher's GLOBAL action into the local (enemy->me) frame
                // so labels match the network's local output convention.
                const dart::Player& me = o.p[s];
                const dart::Player& e = o.p[1 - s];
                double rx = me.x - e.x, ry = me.y - e.y;
                double rr = std::max(1.0, std::sqrt(rx * rx + ry * ry));
                double ux = rx / rr, uy = ry / rr;       // along axis
                double wx = -uy, wy = ux;                 // across axis (ccw)
                auto rot = [&](double mx, double my) {
                    double lx = (mx * ux + my * uy) / 1000.0;
                    double ly = (mx * wx + my * wy) / 1000.0;
                    return std::pair<i64, i64>(i64(std::llround(lx * 1000.0)), i64(std::llround(ly * 1000.0)));
                };
                dart::Action la = a;
                auto [lmx, lmy] = rot(double(a.mx), double(a.my));
                auto [lax2, lay2] = rot(double(a.ax), double(a.ay));
                la.mx = lmx; la.my = lmy; la.ax = lax2; la.ay = lay2;
                v8::ActionLabel L = v8::encode_action(la);
                uint8_t opp = uint8_t(std::clamp<i64>(acts[1 - s].act, 0, 4));
                out.write(reinterpret_cast<const char*>(ff.f.data()), v8::FEAT_DIM * 4);
                out.write(reinterpret_cast<const char*>(&L), 3);
                out.put(opp);
                ++count;
            }
        }
        game.step(acts);
    }
    out.close();
    std::cout << count << " " << game.winner << " " << game.t << "\n";
    return 0;
}
