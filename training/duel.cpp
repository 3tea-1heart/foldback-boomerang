#include "dart.hpp"
#include <fstream>
#include <sstream>
#include "features.hpp"
#include <cstdlib>

dart::Action ours(const dart::GameInfo&, const dart::Obs&);
dart::Action other(const dart::GameInfo&, const dart::Obs&);

int main(int argc,char** argv) {
    if(argc!=4) return 2;
    std::ifstream input(argv[1]);
    std::ostringstream contents;
    contents<<input.rdbuf();
    auto map=std::make_shared<dart::Map>();
    if(!input || !dart::parse_map(contents.str(),*map).empty()) return 3;
    dart::Config config;
    dart::Game game(config,map,false,std::stoull(argv[2]));
    int seat=std::stoi(argv[3]);
    dart::GameInfo gi[2]={game.info_for(0,10,1000),game.info_for(1,10,1000)};
    for(int i=0;i<2;++i) {
        std::istringstream header(dart::protocol_header(gi[i]));
        dart::GameInfo transmitted;
        if(!dart::read_info(header,transmitted)) return 4;
        gi[i]=transmitted;
    }
    const char* dataFile=std::getenv("ARENA_SAMPLES");
    std::vector<dart::Obs> views;
    std::vector<dart::Player> truth;
    const bool audit=std::getenv("ARENA_RECALL_METRICS")!=nullptr;
    game.record=audit;
    int atDeath=0, calls=0;
    while(!game.over) {
        dart::Action acts[2];
        if(dataFile) {
            views.push_back(game.observe(seat));
            truth.push_back(game.p[1-seat]);
        }
        acts[seat]=ours(gi[seat],game.observe(seat));
        acts[1-seat]=other(gi[1-seat],game.observe(1-seat));
        bool channel=game.p[seat].st==dart::S_RECALL && !acts[seat].mx && !acts[seat].my &&
            (acts[seat].act==dart::A_NONE || acts[seat].act==dart::A_RECALL);
        auto starts=game.p[seat].n_recall;
        game.events.clear();
        game.step(acts);
        for(const auto& ev:game.events) if(ev.type==dart::EV_CALL && ev.a==seat) ++calls;
        if(!game.p[seat].alive && (game.p[seat].n_recall>starts || channel)) atDeath=1;
    }
    if(dataFile) {
        std::ofstream out(dataFile);
        for(size_t t=0;t+12<views.size();t+=2) {
            if(!views[t].p[1-seat].vis) continue;
            auto v=relativeView(views[t]);
            for(double f:features(gi[seat],views[t])) out<<f<<' ';
            for(int n:{0,4,8,12}) {
                const auto& target=truth[t+n];
                out<<v.along(target.x-v.x,target.y-v.y)/1000<<' '
                   <<v.across(target.x-v.x,target.y-v.y)/1000<<' ';
            }
            out<<'\n';
        }
    }
    std::cout<<game.winner<<" "<<game.t<<" "<<game.p[seat].cause<<" "<<game.p[1-seat].cause;
    if(audit) {
        const auto& self=game.p[seat];
        std::cout<<" "<<self.n_recall<<" "<<calls<<" "<<atDeath<<" "<<self.n_block<<" "<<self.n_throw;
    }
    std::cout<<"\n";
}
