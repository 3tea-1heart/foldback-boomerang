#include "dart.hpp"
#include <bits/stdc++.h>
/* ENCODER */
/* MASKS */
/* EXT_BOTS */
using namespace dart;
struct ArenaMap {std::shared_ptr<Map> map;v8::Terrain terrain;};
struct Match {
    std::mt19937_64 rng;
    std::unique_ptr<Game> game;
    GameInfo gi[2];v8::Extractor encoder[2];Obs obs[2];
    std::optional<movement::Choices> choices[2];
    int mapId=0;
    double before=0;
    long long death[2]={-1,-1};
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
    a.death[0]=a.death[1]=-1;
    for(int side=0;side<2;++side){
        a.gi[side]=a.game->info_for(side,10,1000);
        a.encoder[side]=v8::Extractor{};
        a.encoder[side].cachedMap=&m.terrain;
    }
    a.before=potential(*a.game,0)-potential(*a.game,1);
}
// 64-dim zero-delay privileged channel for the critic, plus the 4-step-ahead
// future labels used by the aux heads. All spatial values share the local
// frame of the delayed observation (same rotation the extractor uses).
static void snapshot(Match& a,int seat,const Action* play,float* priv,float* labels) {
    const auto& g=*a.game;const auto& p=g.p[seat];const auto& e=g.p[1-seat];
    double dx=e.x-p.x,dy=e.y-p.y;double phi=std::atan2(dy,dx);
    double cs=std::cos(phi),sn=std::sin(phi);
    auto along=[&](double ax,double ay){return (ax*cs+ay*sn);};
    auto across=[&](double ax,double ay){return (ay*cs-ax*sn);};
    if(priv){
        std::fill(priv,priv+64,0.0f);
        priv[0]=float(along(dx,dy)/6000.);priv[1]=float(across(dx,dy)/6000.);
        priv[2]=float(along(e.vx,e.vy)/250.);priv[3]=float(across(e.vx,e.vy)/250.);
        if(e.st>=0&&e.st<10)priv[4+std::min<long long>(e.st,9)]=1;
        priv[14]=float(e.timer)/20;priv[15]=float(e.cd)/20;
        int act=play?play[1-seat].act:0;if(act>=0&&act<5)priv[16+act]=1;
        const auto& ed=g.d[1-seat];
        priv[21]=float(ed.st)/7;
        priv[22]=float(along(ed.x-e.x,ed.y-e.y)/6000.);priv[23]=float(across(ed.x-e.x,ed.y-e.y)/6000.);
        priv[24]=float(along(ed.vx,ed.vy)/1000.);priv[25]=float(across(ed.vx,ed.vy)/1000.);
        priv[26]=float(g.d[seat].st)/7;priv[27]=float(p.st)/10;
        priv[28]=float(std::hypot(dx,dy)/6000.);priv[29]=float(g.t)/800;
    }
    if(labels){
        labels[0]=float(along(dx,dy)/6000.);labels[1]=float(across(dx,dy)/6000.);
        std::fill(labels+2,labels+7,0.0f);
        int act=play?play[1-seat].act:0;if(act>=0&&act<5)labels[2+act]=1;
        labels[7]=0; // reserved
        labels[8]=float(a.death[seat]>=0&&g.t-a.death[seat]<4);
    }
}
static void observe(Match& a,float* x,uint8_t* masks,float* priv,const Action* play) {
    for(int s=0;s<2;++s){
        auto o=a.game->observe(s);a.obs[s]=o;
        auto& choices=a.choices[s].emplace(a.gi[s],o);
        a.encoder[s].extract(a.gi[s],o,x+s*256);contact::add(a.gi[s],o,x+s*256);
        auto* dest=masks+38*s;
        std::copy_n(choices.move,17,dest);std::copy_n(choices.act,5,dest+17);
        std::copy_n(choices.dash,16,dest+22);
        snapshot(a,s,play,priv+s*64,nullptr);
    }
}
// Cheap scripted partners keep slow tournament search outside the synchronous training batch.
static Action script(Match& match,int s,int style) {
    const auto& o=match.obs[s];const auto& p=o.me();const auto& e=o.p[1-s];
    const auto& mask=*match.choices[s];const auto& dart=o.my_dart();
    double tx=e.vis?e.x:match.gi[s].M().width()*.5,ty=e.vis?e.y:match.gi[s].M().height()*.5;
    double gap=std::hypot(p.x-tx,p.y-ty);
    if(dart.st==D_GROUND){tx=dart.x;ty=dart.y;}
    if(style==5){ // camp the enemy's grounded dart
        const auto& ed=o.d[1-s];
        if(ed.st==D_GROUND){tx=ed.x;ty=ed.y;}
    }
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
    auto ahead=[&](double lead){aim(e.x-p.x+e.vx*lead,e.y-p.y+e.vy*lead);};
    if(mask.act[A_MELEE] && e.vis && gap<1450){a.act=A_MELEE;aim(e.x-p.x,e.y-p.y);}
    else if(style==4 && mask.act[A_DASH] && e.vis && gap>1500 && gap<6200){a.act=A_DASH;aim(gx,gy);}
    else if(style==4 && mask.act[A_THROW] && e.vis && gap>800 && gap<3400 && o.t%11==0){a.act=A_THROW;ahead(3+gap/750);}
    else if(mask.act[A_THROW] && e.vis && gap<(style==1?2800:6000) && o.t%(style==2?7:13)==0){
        a.act=A_THROW;ahead(3+gap/750);
    }else if(mask.act[A_DASH] && k && mask.dash[k-1] && style==1 && gap>2500 && gap<5500){
        a.act=A_DASH;a.ax=mask.dx[k-1];a.ay=mask.dy[k-1];
    }else if(mask.act[A_RECALL] && gap>4500 && style!=5)a.act=A_RECALL;
    return a;
}
extern "C" {
__declspec(dllexport) int vec_init(const char* directory,int n,unsigned seed,float* x,uint8_t* masks,float* priv,float* labels) {
    const char* names[]={"twinlakes","yinyang","stonecircle","skybridge","ruins","icefloes"};
    for(int i=0;i<6;++i){
        std::ifstream in(std::string(directory)+"/"+names[i]+".txt");std::ostringstream body;body<<in.rdbuf();
        maps[i].map=std::make_shared<Map>();
        if(!in || !parse_map(body.str(),*maps[i].map).empty())return 2;
        v8::build_terrain(Config{},*maps[i].map,maps[i].terrain);
    }
    batch.clear();batch.resize(n);
    for(int i=0;i<n;++i){
        batch[i].rng.seed(seed+uint64_t(i)*19477);reset(batch[i]);
        snapshot(batch[i],0,nullptr,nullptr,labels+i*18);
        snapshot(batch[i],1,nullptr,nullptr,labels+i*18+9);
        observe(batch[i],x+i*512,masks+i*76,priv+i*128,nullptr);
    }
    return 0;
}
__declspec(dllexport) void vec_step(const int* actions,float* x,uint8_t* masks,float* priv,float* labels,float* rewards,int* ends) {
    int n=int(batch.size());
    #pragma omp parallel for schedule(static) num_threads(6)
    for(int i=0;i<n;++i){
        auto& a=batch[i];auto& g=*a.game;Action play[2];
        for(int s=0;s<2;++s){
            auto b=actions+i*6+s*3;
            if(b[0]>=100) play[s]=EXT[b[0]-100](a.gi[s],a.obs[s]);
            else if(b[0]<0) play[s]=script(a,s,-b[0]);
            else play[s]=a.choices[s]->decode(b[0],b[1],b[2]);
        }
        // Future labels: the true state at tick t pairs with the delayed
        // observation emitted 4 ticks earlier (the Python side realigns).
        snapshot(a,0,play,nullptr,labels+i*18);snapshot(a,1,play,nullptr,labels+i*18+9);
        g.step(play);
        if(g.over&&g.winner>=0)a.death[1-g.winner]=g.t;
        double next=potential(g,0)-potential(g,1);
        rewards[i]=float((g.over?0.:.995*next)-a.before);a.before=next;
        ends[4*i]=g.over?int(g.winner):-2;
        ends[4*i+1]=int(g.t);ends[4*i+2]=int(g.p[0].cause);ends[4*i+3]=int(g.p[1].cause);
        if(g.over)reset(a);
        observe(a,x+i*512,masks+i*76,priv+i*128,play);
    }
}
}
