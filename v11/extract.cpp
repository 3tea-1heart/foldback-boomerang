#include "dart.hpp"
#include "../training/features.hpp"
#include "context.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>

struct TrainingFrame {
    std::array<float,52> features;
    RelativeView view;
    dart::Player target;
    bool visible;
};

int main(int argc, char** argv) {
    if(argc!=5) return 1;
    std::ifstream input(argv[1]);
    std::ostringstream layout;
    layout << input.rdbuf();
    auto map=std::make_shared<dart::Map>();
    if(!input || !dart::parse_map(layout.str(),*map).empty()) return 2;
    int seat=std::stoi(argv[3]), foe=1-seat;
    dart::Game game(dart::Config{},map,false,std::stoull(argv[2]));
    const auto gi=game.info_for(seat,10,1000);
    std::vector<TrainingFrame> frames;
    std::string line;
    bool confirmed=false;
    while(std::getline(std::cin,line)) {
        if(line.rfind("S ",0)==0) {
            std::istringstream state(line.substr(2));
            int tick;
            state >> tick;
            if(tick!=game.t) return 3;
            for(int s=0;s<2;++s) {
                char bar;
                state >> bar;
                int a[18];
                for(int& val:a) state >> val;
                if(!state || bar!='|' || a[0]!=game.p[s].alive || a[1]!=game.p[s].x ||
                   a[2]!=game.p[s].y || a[6]!=game.p[s].st || a[16]!=game.p[s].cause) return 4;
            }
        } else if(line.rfind("A ",0)==0) {
            std::istringstream action(line.substr(2));
            int tick;
            action >> tick;
            if(tick!=game.t || game.over) return 5;
            dart::Action pair[2];
            for(auto& a:pair) {
                char bar;
                action >> bar >> a.mx >> a.my >> a.act >> a.ax >> a.ay >> a.msg;
                if(!action || bar!='|') return 6;
            }
            auto o=game.observe(seat);
            frames.push_back({motionContext(o,features(gi,o)),relativeView(o),game.p[foe],bool(o.p[foe].vis)});
            game.step(pair);
        } else if(line.rfind("END ",0)==0) {
            std::istringstream end(line.substr(4));
            int ticks,winner;
            end >> ticks >> winner;
            confirmed=game.over && ticks==game.t && winner==game.winner;
        }
    }
    if(!confirmed) return 7;
    std::ofstream out(argv[4],std::ios::binary);
    if(!out) return 8;
    for(int t=4;t+12<int(frames.size());t+=2) {
        const auto& f=frames[t];
        if(!f.visible) continue;
        float y[11]{};
        for(int k=0;k<4;++k) {
            auto& p=frames[t+4*k].target;
            y[2*k]=float(f.view.along(p.x-f.view.x,p.y-f.view.y)/1000);
            y[2*k+1]=float(f.view.across(p.x-f.view.x,p.y-f.view.y)/1000);
        }
        // Probability that a new commitment begins in the eight unseen/future ticks.
        for(int u=t-3;u<=t+4;++u) {
            int before=frames[u-1].target.st, after=frames[u].target.st;
            if(after==before) continue;
            if(after==dart::S_THROW) y[8]=1;
            if(after==dart::S_SLASH || after==dart::S_KICK) y[9]=1;
            if(after==dart::S_DASH) y[10]=1;
        }
        out.write(reinterpret_cast<const char*>(f.features.data()),sizeof(f.features));
        out.write(reinterpret_cast<const char*>(y),sizeof(y));
    }
    return !out;
}
