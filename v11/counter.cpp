#include "dart.hpp"
#include "../training/features.hpp"
#include "context.hpp"
#include "tactical.hpp"
#include <fstream>
#include <iostream>
#include <sstream>
#include <vector>
using Pair=std::array<dart::Action,2>;

int main(int argc,char** argv) {
    if(argc!=5) return 1;
    std::ifstream input(argv[1]);
    std::ostringstream layout;
    layout<<input.rdbuf();
    auto map=std::make_shared<dart::Map>();
    if(!input || !dart::parse_map(layout.str(),*map).empty()) return 2;
    int seat=std::stoi(argv[3]), foe=1-seat;
    dart::Game game(dart::Config{},map,false,std::stoull(argv[2]));
    auto gi=game.info_for(seat,10,1000);
    std::vector<Pair> actions;
    std::string line;
    int ticks=-1,winner=-2;
    while(std::getline(std::cin,line)) {
        if(line.rfind("A ",0)==0) {
            std::istringstream stream(line.substr(2));
            int t; char bar; Pair pair;
            stream>>t;
            for(auto& a:pair) {
                stream>>bar>>a.mx>>a.my>>a.act>>a.ax>>a.ay>>a.msg;
                if(!stream || bar!='|') return 3;
            }
            if(t!=int(actions.size())) return 4;
            actions.push_back(pair);
        } else if(line.rfind("END ",0)==0) {
            std::istringstream stream(line.substr(4)); stream>>ticks>>winner;
        }
    }
    std::ofstream out(argv[4],std::ios::binary);
    if(!out || int(actions.size())!=ticks) return 5;
    for(int t=0;t<ticks;++t) {
        const auto o=game.observe(seat);
        const auto& p=o.me();
        if(t>=4 && t%3==0 && o.p[foe].vis && (p.st==dart::S_FREE || p.st==dart::S_RECALL)) {
            auto x=motionContext(o,features(gi,o));
            float win[tactical::count],loss[tactical::count];
            for(int i=0;i<tactical::count;++i) {
                win[i]=loss[i]=-1;
                if(!tactical::available(i,o)) continue;
                dart::Game branch=game;
                branch.hist.reset(); // Forks may not mutate the factual delay buffer.
                auto first=tactical::prototype(i,o);
                for(int k=0;k<8 && t+k<ticks && !branch.over;++k) {
                    auto pair=actions[t+k];
                    if(k==0) pair[seat]=first;
                    else if(k<3 && (i<16 || i==16)) {
                        pair[seat].mx=first.mx; pair[seat].my=first.my; pair[seat].act=dart::A_NONE;
                    }
                    branch.step(pair.data());
                }
                win[i]=float(!branch.p[foe].alive);
                loss[i]=float(!branch.p[seat].alive);
            }
            out.write(reinterpret_cast<const char*>(x.data()),sizeof(x));
            out.write(reinterpret_cast<const char*>(win),sizeof(win));
            out.write(reinterpret_cast<const char*>(loss),sizeof(loss));
        }
        game.step(actions[t].data());
    }
    return !out || !game.over || game.winner!=winner;
}
