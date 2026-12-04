#include "dart.hpp"
#include <bits/stdc++.h>
// The driver is built with our two independent actors in their own namespaces.
/* ACTORS */
dart::Action other(const dart::GameInfo&,const dart::Obs&);
int main(int argc,char** argv) {
    if(argc!=6)return 2;
    std::ifstream input(argv[1]);std::ostringstream layout;layout<<input.rdbuf();
    auto map=std::make_shared<dart::Map>();
    if(!input || !dart::parse_map(layout.str(),*map).empty())return 3;
    const int seat=std::stoi(argv[3]);const int beta=std::stoi(argv[4]);
    auto seed=std::stoull(argv[2]);std::mt19937_64 random(seed*8671+seat);
    dart::Game game(dart::Config{},map,false,seed);
    dart::GameInfo gi[2];
    for(int i=0;i<2;++i) {
        std::istringstream stream(dart::protocol_header(game.info_for(i,10,1000)));
        if(!dart::read_info(stream,gi[i]))return 4;
    }
    dart::current_info()=&gi[seat];
    learner::actionnet::Actor student; professor::Duelist teacher;
    student.init(gi[seat]);teacher.init(gi[seat]);
    std::ofstream rows(argv[5],std::ios::binary);if(!rows)return 5;
    int advised=0;
    while(!game.over) {
        dart::Action acts[2];dart::Obs observations[2];
        for(int i=0;i<2;++i){
            std::istringstream wire(dart::protocol_step(game.observe(i)));
            if(!dart::read_obs(wire,gi[i],observations[i]))return 6;
        }
        auto& o=observations[seat];dart::current_info()=&gi[seat];
        auto candidate=student.decide(o);auto expert=teacher.decide(o);
        const auto& p=o.me();const auto& e=o.p[1-seat];
        double phi=std::atan2(double(p.y-e.y),double(p.x-e.x));
        auto local=[&](dart::i64& x,dart::i64& y){
            double dx=x,dy=y;x=std::lround(dx*std::cos(phi)+dy*std::sin(phi));
            y=std::lround(dy*std::cos(phi)-dx*std::sin(phi));
        };
        if(o.t%2==0 || expert.act!=dart::A_NONE) {
            auto desired=expert;local(desired.mx,desired.my);local(desired.ax,desired.ay);
            auto bins=learner::v8::encode_action(desired);
            rows.write(reinterpret_cast<const char*>(student.inputFrame),256*sizeof(float));
            rows.write(reinterpret_cast<const char*>(&bins),3);rows.put(0);
        }
        // Coin is held for a short segment so the learner actually visits its own trajectories.
        if(o.t%8==0)advised=int(random()%100)<beta;
        auto a=advised?expert:candidate;acts[seat]=a;
        if(!dart::action_in_range(a,gi[seat].cfg))return 7;
        teacher.defender.past[o.t%64].action=a;
        teacher.planner.history[o.t%professor::astra_planner::HIST].action=a;
        teacher.planner.previousMove=professor::astra_planner::Vec{double(a.mx),double(a.my)}.unit();
        acts[1-seat]=other(gi[1-seat],observations[1-seat]);
        game.step(acts);
    }
    std::cout<<game.winner<<" "<<game.t<<" "<<game.p[seat].cause<<"\n";
    return !rows;
}
