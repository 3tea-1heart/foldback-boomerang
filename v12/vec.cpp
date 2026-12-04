#include "dart.hpp"
#include <bits/stdc++.h>
/* ENCODER */
/* MASKS */
using namespace dart;
struct ArenaMap {std::shared_ptr<Map> map;v8::Terrain terrain;};
struct Match {
    std::mt19937_64 rng;
    std::unique_ptr<Game> game;
    GameInfo gi[2];v8::Extractor encoder[2];Obs obs[2];
    std::optional<movement::Choices> choices[2];
    int mapId=0;
    double before=0;
};
static std::array<ArenaMap,6> maps;
static std::vector<Match> batch;
static double potential(const Game& g,int seat) {
    const auto& p=g.p[seat];
    double center=std::hypot(double(p.x-g.M().width()/2),double(p.y-g.M().height()/2));
    return .045*(g.d[seat].st==D_HAND)-.035*std::min(1.,center/9000.);
}
static void reset(Match& a) {
    a.mapId=int(a.rng()%6);
    auto& m=maps[a.mapId];a.game=std::make_unique<Game>(Config{},m.map,false,a.rng());
    for(int side=0;side<2;++side){
        a.gi[side]=a.game->info_for(side,10,1000);
        a.encoder[side]=v8::Extractor{};
        a.encoder[side].cachedMap=&m.terrain;
    }
    a.before=potential(*a.game,0)-potential(*a.game,1);
}
static void observe(Match& a,float* x,uint8_t* masks) {
    for(int s=0;s<2;++s){
        auto o=a.game->observe(s);a.obs[s]=o;
        auto& choices=a.choices[s].emplace(a.gi[s],o);
        a.encoder[s].extract(a.gi[s],o,x+s*256);
        auto* dest=masks+38*s;
        std::copy_n(choices.move,17,dest);std::copy_n(choices.act,5,dest+17);
        std::copy_n(choices.dash,16,dest+22);
    }
}
// Cheap scripted partners keep slow tournament search outside the synchronous training batch.
static Action script(Match& match,int s,int style) {
    const auto& o=match.obs[s];const auto& p=o.me();const auto& e=o.p[1-s];
    const auto& mask=*match.choices[s];const auto& dart=o.my_dart();
    double tx=e.vis?e.x:match.gi[s].M().width()*.5,ty=e.vis?e.y:match.gi[s].M().height()*.5;
    double gap=std::hypot(p.x-tx,p.y-ty);
    if(dart.st==D_GROUND){tx=dart.x;ty=dart.y;}
    double gx=tx-p.x,gy=ty-p.y;
    if(style==2 && gap<4500 && dart.st==D_HAND){double t=gx;gx=-gy;gy=t;}
    if(style==3 && e.vis && o.d[1-s].st==D_GROUND && dart.st==D_HAND){
        gx=o.d[1-s].x-p.x;gy=o.d[1-s].y-p.y;
    }
    int k=0;double best=-1e30;
    for(int i=0;i<16;++i)if(mask.move[i+1]){
        double score=mask.dx[i]*gx+mask.dy[i]*gy;if(score>best){best=score;k=i+1;}
    }
    Action a=mask.decode(k,A_NONE,0);
    auto aim=[&](double dx,double dy){
        auto l=std::max(1.,std::hypot(dx,dy));a.ax=std::lround(1000*dx/l);a.ay=std::lround(1000*dy/l);
    };
    if(mask.act[A_MELEE] && e.vis && gap<1450){a.act=A_MELEE;aim(e.x-p.x,e.y-p.y);}
    else if(mask.act[A_THROW] && e.vis && gap<(style==1?2800:6000) && o.t%(style==2?7:13)==0){
        a.act=A_THROW;aim(e.x-p.x+e.vx*(3+gap/750),e.y-p.y+e.vy*(3+gap/750));
    }else if(mask.act[A_DASH] && k && mask.dash[k-1] && style==1 && gap>2500 && gap<5500){
        a.act=A_DASH;a.ax=mask.dx[k-1];a.ay=mask.dy[k-1];
    }else if(mask.act[A_RECALL] && gap>4500)a.act=A_RECALL;
    return a;
}
extern "C" {
__declspec(dllexport) int vec_init(const char* directory,int n,unsigned seed,float* x,uint8_t* masks) {
    const char* names[]={"twinlakes","yinyang","stonecircle","skybridge","ruins","icefloes"};
    for(int i=0;i<6;++i){
        std::ifstream in(std::string(directory)+"/"+names[i]+".txt");std::ostringstream body;body<<in.rdbuf();
        maps[i].map=std::make_shared<Map>();
        if(!in || !parse_map(body.str(),*maps[i].map).empty())return 2;
        v8::build_terrain(Config{},*maps[i].map,maps[i].terrain);
    }
    batch.clear();batch.resize(n);
    for(int i=0;i<n;++i){batch[i].rng.seed(seed+uint64_t(i)*19477);reset(batch[i]);observe(batch[i],x+i*512,masks+i*76);}
    return 0;
}
__declspec(dllexport) void vec_step(const int* actions,float* x,uint8_t* masks,float* rewards,int* ends) {
    int n=int(batch.size());
    #pragma omp parallel for schedule(static) num_threads(6)
    for(int i=0;i<n;++i){
        auto& a=batch[i];auto& g=*a.game;Action play[2];
        for(int s=0;s<2;++s){
            auto b=actions+i*6+s*3;
            play[s]=b[0]<0?script(a,s,-b[0]):a.choices[s]->decode(b[0],b[1],b[2]);
        }
        g.step(play);
        double next=potential(g,0)-potential(g,1);
        rewards[i]=float((g.over?0.:.995*next)-a.before);a.before=next;
        ends[4*i]=g.over?int(g.winner):-2;
        ends[4*i+1]=int(g.t);ends[4*i+2]=int(g.p[0].cause);ends[4*i+3]=int(g.p[1].cause);
        if(g.over)reset(a);
        observe(a,x+i*512,masks+i*76);
    }
}
}
