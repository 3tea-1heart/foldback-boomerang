// DAgger collector: the STUDENT drives the game, the EXPERT only labels.
//
// Same feature extraction, same label canonicalisation and same sample filter as
// v13/collect.cpp, so the produced .dat files are drop-in compatible with the
// SFT loaders. The difference is who controls the seat: `ours` (student) steps
// the engine, while `expert` (V11) is fed the same observations and keeps its
// own GameInfo so its internal statistics follow the trajectory the student
// actually visits. That is exactly the DAgger state distribution.
//
// `beta` mixes in the expert action with that probability, to keep the
// trajectory from drifting too far from the expert manifold early on.
#include "dart.hpp"
#include <bits/stdc++.h>
/* FEATURES */
dart::Action ours(const dart::GameInfo&,const dart::Obs&);
dart::Action other(const dart::GameInfo&,const dart::Obs&);
dart::Action expert(const dart::GameInfo&,const dart::Obs&);
int main(int argc,char** argv) {
    using namespace dart;
    if(argc<6)return 2;
    std::ifstream file(argv[1]);std::ostringstream buffer;buffer<<file.rdbuf();
    auto map=std::make_shared<Map>();if(!file||!parse_map(buffer.str(),*map).empty())return 3;
    int seat=std::stoi(argv[3]);Game game(Config{},map,false,std::stoull(argv[2]));
    GameInfo gi[2];for(int i=0;i<2;++i) {
        std::istringstream stream(protocol_header(game.info_for(i,10,1000)));
        if(!read_info(stream,gi[i]))return 4;
    }
    GameInfo ge=gi[seat];  // the expert's own view, updated tick by tick
    const int beta=argc>6?std::stoi(argv[6]):0;  // percent of expert-driven actions
    v8::Extractor enc; enc.init(gi[seat]);
    std::ofstream output(argv[4],std::ios::binary);int samples=0,expert_steps=0;
    const int noise=std::stoi(argv[5]);
    std::mt19937_64 rng(game.t+std::stoull(argv[2])*7919+seat);
    while(!game.over) {
        Action a[2];
        for(int i=0;i<2;++i) {
            std::istringstream stream(protocol_step(game.observe(i)));Obs o;
            if(!read_obs(stream,gi[i],o))return 5;
            a[i]=(i==seat?ours:other)(gi[i],o);
            // `kit/sparring/strong.cpp` leaves Action::msg uninitialised, so the
            // value depends on stack contents. The referee already substitutes a
            // no-op for an invalid action, so mirror that here instead of aborting.
            if(i!=seat) {
                if(a[i].msg<0||a[i].msg>gi[i].cfg.msg_max) a[i].msg=0;
                if(!action_in_range(a[i],gi[i].cfg)) a[i]=Action{};
            }
            if(!action_in_range(a[i],gi[i].cfg))return 6;
            if(i!=seat)continue;
            // The expert labels this state without touching the engine.
            Action label=expert(ge,o);
            if(label.msg<0||label.msg>ge.cfg.msg_max) label.msg=0;
            if(!action_in_range(label,ge.cfg))return 7;
            float x[256]; enc.updateStats(o,gi[i]); enc.extract(gi[i],o,x);contact::add(gi[i],o,x);
            const auto& p=o.me();const auto& e=o.p[1-i];const auto& c=gi[i].cfg;
            const bool dashCancel=p.st==S_DASH&&p.timer>c.dash_post&&p.timer<=c.dash_t+c.dash_post;
            const bool decision=p.st==S_FREE || p.st==S_RECALL || dashCancel;
            const bool moving=p.st==S_FREE || p.st==S_THROW || p.st==S_RECALL;
            if(!decision && !moving)continue;
            if(!decision || (dashCancel && label.act!=A_MELEE) ||
                (label.act==A_THROW && o.my_dart().st!=D_HAND) ||
                (label.act==A_DASH && p.cd) ||
                (label.act==A_RECALL && o.my_dart().st!=D_GROUND && p.st!=S_RECALL)) label.act=A_NONE;
            if(p.st==S_RECALL && !label.mx && !label.my && label.act==A_RECALL) label.act=A_NONE;
            double phi=std::atan2(double(p.y-e.y),double(p.x-e.x));
            auto angle=[&](i64 vx,i64 vy){return (std::atan2(double(vy),double(vx))-phi)*180/v8::PI;};
            uint8_t y[4]{};
            y[0]=(label.mx || label.my)?1+v8::nearest_compass16(angle(label.mx,label.my)):0;
            y[1]=label.act;
            Action aim_src=label;
            if(!aim_src.ax && !aim_src.ay){aim_src.ax=Game::icos_face(p.face);aim_src.ay=Game::isin_face(p.face);}
            double aim=angle(aim_src.ax,aim_src.ay);
            if(label.act==A_THROW)y[2]=v8::nearest_throw(aim-180);
            else if(label.act==A_MELEE || label.act==A_DASH)y[2]=v8::nearest_compass16(aim);
            y[3]=int(moving) | (int(decision)<<1);
            output.write(reinterpret_cast<char*>(x),sizeof(x));output.write(reinterpret_cast<char*>(y),4);++samples;
            if(noise && decision && rng()%100<static_cast<unsigned>(noise)) a[i]=Action{};
            if(beta && decision && int(rng()%100)<beta) { a[i]=label; ++expert_steps; }
        }
        game.step(a);
    }
    std::cout<<game.winner<<' '<<game.t<<' '<<samples<<' '<<expert_steps<<'\n';return !output;
}
