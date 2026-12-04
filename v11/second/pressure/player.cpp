// Hybrid duel entrant. Route planner adapted from the official GPT-6.2 Astra qualifier.
// Source: https://github.com/chen-006/meow-ai-arena/tree/988f5b8718d7d1a9e56e7b54417e04721f5acdac/boomerang/bots/gpt-6.2-astra
/*
MIT License

Copyright (c) 2026 meow-ai-arena contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
*/
#include "dart.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <limits>
#include <queue>
#include <utility>
#include <vector>

using namespace dart;
using std::array;
using std::vector;

namespace astra_planner {
struct Vec {
    double x = 0, y = 0;
    Vec operator+(Vec b) const { return {x+b.x,y+b.y}; }
    Vec operator-(Vec b) const { return {x-b.x,y-b.y}; }
    Vec operator*(double k) const { return {x*k,y*k}; }
    double dot(Vec b) const { return x*b.x+y*b.y; }
    double sq() const { return dot(*this); }
    double len() const { return std::sqrt(sq()); }
    Vec unit(double length = 1) const { double l=len(); return l>0.00001 ? *this*(length/l) : Vec{}; }
    Vec left() const { return {-y,x}; }
};
Vec vec(i64 x,i64 y) { return {double(x),double(y)}; }
Vec pos(const Player& p) { return vec(p.x,p.y); }
Vec vel(const Player& p) { return vec(p.vx,p.vy); }
Vec pos(const Dart& d) { return vec(d.x,d.y); }
double sat(double a) { return std::clamp(a,0.0,1.0); }
i64 ir(double x) { return (i64)std::round(x); }
double segmentSq(Vec a,Vec b) {
    Vec d=b-a;
    double u=-a.dot(d);
    if(u<=0) return a.sq();
    double dd=d.sq();
    if(u>=dd) return b.sq();
    return (a+d*(u/dd)).sq();
}
constexpr int FUTURE=22, HORIZON=13, MODES=11, HIST=80;
constexpr double PI=3.14159265358979323846;
struct Body {
    i64 x=0,y=0,vx=0,vy=0,ax=0,ay=0;
    int st=S_FREE, timer=0;
    Body()=default;
    explicit Body(const Player& p):x(p.x),y(p.y),vx(p.vx),vy(p.vy),ax(p.ax),ay(p.ay),st((int)p.st),timer((int)p.timer){}
    Vec point() const { return vec(x,y); }
    Vec speed() const { return vec(vx,vy); }
};
struct Terrain {
    Map map;
    vector<float> room, core;
    vector<char> wallNear;
    vector<int> wallPrefix;
    bool wallsInBox(int x0,int y0,int x1,int y1) const {
        int stride=map.nx+1;
        x0=std::clamp(x0,0,map.nx); y0=std::clamp(y0,0,map.ny);
        x1=std::clamp(x1+1,0,map.nx); y1=std::clamp(y1+1,0,map.ny);
        return wallPrefix[y1*stride+x1]-wallPrefix[y1*stride+x0]
             - wallPrefix[y0*stride+x1]+wallPrefix[y0*stride+x0] > 0;
    }
    struct Edge { int to; float meters; };
    vector<vector<Edge>> edges;
    vector<float> brush;
    vector<char> usable;
    int index(int x,int y) const { return y*map.nx+x; }
    int index(Vec p) const {
        return index(std::clamp(int(p.x/CELL),0,map.nx-1),std::clamp(int(p.y/CELL),0,map.ny-1));
    }
    double sample(const vector<float>& values,Vec p) const {
        double gx=std::clamp(p.x/CELL-0.5,0.0,double(map.nx-1));
        double gy=std::clamp(p.y/CELL-0.5,0.0,double(map.ny-1));
        int x=int(gx),y=int(gy), xx=std::min(x+1,map.nx-1), yy=std::min(y+1,map.ny-1);
        double a=gx-x,b=gy-y;
        return (1-a)*((1-b)*values[index(x,y)]+b*values[index(x,yy)])
            + a*((1-b)*values[index(xx,y)]+b*values[index(xx,yy)]);
    }
};
struct Past {
    Player me;
    Dart dart;
    Action action;
};
struct Line {
    Vec a,b;
    bool on=false;
};
struct Threat {
    array<Line,HORIZON> s{};
    double weight=0;
    bool known=false, returning=false;
    int owner=-1;
    int signal=0;
};
struct Model {
    array<Body,FUTURE+1> b{};
    array<Body,MAX_DELAY+1> history{};
    double w=0;
};
struct Forecast {
    int time=-1000, context=0;
    Vec location;
    array<array<Vec,3>,MODES> point{};
};
struct Learning {
    array<Forecast,HIST> record{};
    double success[5][MODES]{};
    array<double,6> aimSkill{};
    int shots=0, lastShot=-1000;
    int parries=0,lastParry=-1000;
};
struct Fog {
    int entry=-10000,phase=-1;
    vector<float> reach;
    array<Vec,4> center{};
    array<double,4> weight{};
    double spread=0;
};
struct Evasion {
    array<Vec,FUTURE+1> point{};
};
struct Person {
    Player observed;
    array<Model,MODES> model;
    double confidence=1, dist=0;
    double occupied=0;
    bool enemy=false, active=false, hand=false;
    int ready=100;
    array<array<Evasion,4>,MODES> evade{};
};
struct Rush {
    Vec center,aim,heading;
    double weight;
    int owner, time;
};
struct Route {
    Vec move, aim;
    int action=A_NONE;
    double value=-1e20;
    int follow=-1;
    int parry=-1;
    int turn=-1;
    Vec after{};
};

struct Bot {
    array<Route,3> alternatives{};
    int available=0;
    const GameInfo* gi=nullptr;
    const Config* c=nullptr;
    const Obs* obs=nullptr;
    vector<Terrain> terrain;
    array<Vec,32> compass{};
    array<Past,HIST> history{};
    array<Player,MAXP> last{};
    array<int,MAXP> lastSeen{};
    array<Person,MAXP> people{};
    array<Learning,MAXP> learned{};
    array<Fog,MAXP> fog{};
    vector<Threat> threats;
    vector<Rush> rushes;
    int now=0, lag=0, seat=0, n=0, enemies=0, focus=-1;
    Vec here, home, previousMove;
    double nearest=30000;
    double recovery=1;
    double pressure=0;
    vector<float> strategy;
    int strategyPhase=-1, strategyTime=-100, strategyDart=-1;
    vector<i64> kickDisplacement;
    struct Landing { int x=0, y=0, vx=0, vy=0, first=-1; bool fatal=false; };
    mutable array<Landing,4096> kickCache{};
    mutable int wallSlides=0;
    double flank=0;
    int blockedRun=0;
    array<int,MAXP> contactTime{};
    array<Vec,MAXP> contactPos{};
    double dartRadius=0;

    int phase(int t) const {
        if(t<c->col_start) return 0;
        return std::min(int(terrain.size())-1,1+int((t-c->col_start)/c->col_every));
    }
    const Terrain& land(int t) const { return terrain[phase(t)]; }
    bool pit(Vec p,int t) const { return cell_of_point(*c,gi->M(),ir(p.x),ir(p.y),t)==C_PIT; }
    bool wall(Vec a,Vec b,int t) const {
        return wall_between(land(t).map,ir(a.x),ir(a.y),ir(b.x),ir(b.y));
    }
    bool pitBehind(Vec victim,Vec direction,int first) const {
        Vec v=direction.unit(c->kick_v);
        int vx=int(ir(v.x)),vy=int(ir(v.y)),x=int(ir(victim.x)),y=int(ir(victim.y));
        int last=first+int(c->kick_stun)-1;
        i64 ex=x+(vx<0?-1:1)*kickDisplacement[std::abs(vx)];
        i64 ey=y+(vy<0?-1:1)*kickDisplacement[std::abs(vy)];
        i64 pad=c->body_r+2;
        const Terrain& z=land(first);
        if(!z.wallsInBox(cell_index(std::min<i64>(x,ex)-pad),cell_index(std::min<i64>(y,ey)-pad),
                         cell_index(std::max<i64>(x,ex)+pad),cell_index(std::max<i64>(y,ey)+pad)))
            return cell_of_point(*c,gi->M(),ex,ey,last)==C_PIT;
        // Adjacent hypotheses share a landing estimate. Keep exact phase transitions distinct.
        int tx=int(rdiv(x,40)),ty=int(rdiv(y,40)),ux=int(rdiv(vx,8)),uy=int(rdiv(vy,8));
        int terrainKey=phase(first)==phase(last)?phase(first):-1-first;
        unsigned key=unsigned(tx)*23981u+unsigned(ty)*17077u+unsigned(ux)*1031u+unsigned(uy)*733u+unsigned(terrainKey);
        Landing& cached=kickCache[(key^(key>>13))%kickCache.size()];
        if(cached.first==terrainKey && cached.x==tx && cached.y==ty && cached.vx==ux && cached.vy==uy) return cached.fatal;
        if(wallSlides>=70) return cell_of_point(*c,gi->M(),ex,ey,last)==C_PIT && !wall(victim,vec(ex,ey),first);
        ++wallSlides;
        Body b; b.x=x; b.y=y; b.vx=vx; b.vy=vy; b.st=S_STUN; b.timer=int(c->kick_stun);
        for(int t=first;t<=last;++t) advance(b,{},t);
        cached={tx,ty,ux,uy,terrainKey,pit(b.point(),last)};
        return cached.fatal;
    }
    bool kickProtected(const Body& b) const {
        return b.st==S_STUN || (b.st==S_FREE && b.timer>0);
    }
    void init(const GameInfo& game) {
        gi=&game; c=&gi->cfg; seat=gi->seat; n=gi->n;
        dartRadius=c->body_r+c->dart_r;
        kickDisplacement.resize(c->kick_v+1);
        for(int initial=0;initial<=c->kick_v;++initial) {
            i64 speed=initial, distance=0;
            for(int j=0;j<c->kick_stun && speed;++j) {
                distance+=speed;
                speed=rdiv(speed*c->kick_keep,1000);
            }
            kickDisplacement[initial]=distance;
        }
        for(int i=0;i<32;++i) compass[i]={std::cos(2*PI*i/32),std::sin(2*PI*i/32)};
        const Map& base=gi->M();
        terrain.resize(base.nwave+1);
        Vec sum{}; double total=0;
        for(int y=0;y<base.ny;++y) for(int x=0;x<base.nx;++x) {
            if(base.wave(x,y)<0 && (base.at(x,y)==C_GRASS || base.at(x,y)==C_FLOOR)) {
                sum=sum+vec(cell_center(x),cell_center(y)); total++;
            }
        }
        home=total?sum*(1/total):vec(base.width()/2,base.height()/2);
        for(int f=0;f<=base.nwave;++f) makeTerrain(f);
        lastSeen.fill(-1000); contactTime.fill(-1000);
        for(int k=0;k<n;++k) {
            last[k].x=gi->spx[k]; last[k].y=gi->spy[k]; lastSeen[k]=0;
        }
        threats.reserve(140);
    }
    void makeTerrain(int f) {
        Terrain& z=terrain[f];
        const Map& base=gi->M();
        int t=f?int(c->col_start+(f-1)*c->col_every):0;
        z.map=live_map(*c,base,t);
        int nx=base.nx,ny=base.ny,N=nx*ny;
        z.room.resize(N); z.core.assign(N,1e5f); z.wallNear.resize(N);
        z.wallPrefix.assign((nx+1)*(ny+1),0);
        for(int y=0;y<ny;++y) {
            int row=0;
            for(int x=0;x<nx;++x) {
                row+=z.map.at(x,y)==C_WALL;
                z.wallPrefix[(y+1)*(nx+1)+x+1]=z.wallPrefix[y*(nx+1)+x+1]+row;
            }
        }
        vector<char> okay(N);
        using Node=std::pair<float,int>;
        std::priority_queue<Node,vector<Node>,std::greater<Node>> pq;
        for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
            int j=y*nx+x;
            Vec p=vec(cell_center(x),cell_center(y));
            int near=0;
            double minSq=3500*3500;
            for(int dy=-5;dy<=5;++dy) for(int dx=-5;dx<=5;++dx) {
                int cell=z.map.at(x+dx,y+dy);
                if(cell==C_WALL && std::abs(dx)<=2 && std::abs(dy)<=2) near=1;
                if(cell!=C_PIT && cell!=C_WALL) continue;
                double a=std::max(0.0,std::abs(dx)*double(CELL)-CELL*0.5);
                double b=std::max(0.0,std::abs(dy)*double(CELL)-CELL*0.5);
                minSq=std::min(minSq,a*a+b*b);
            }
            z.wallNear[j]=char(near); z.room[j]=float(std::sqrt(minSq));
            int cell=z.map.at(x,y);
            okay[j]=(cell==C_GRASS || cell==C_FLOOR);
            if(!okay[j]) continue;
            if(base.wave(x,y)<0) {
                float priority=float(0.13*(p-home).len() + 0.33*std::max(0.0,1300-z.room[j]*1.0));
                z.core[j]=priority; pq.push({priority,j});
            }
        }
        while(!pq.empty()) {
            auto [value,j]=pq.top(); pq.pop();
            if(value!=z.core[j]) continue;
            int x=j%nx,y=j/nx;
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                if((!dx&&!dy)||!base.inside(x+dx,y+dy)) continue;
                int k=(y+dy)*nx+x+dx;
                if(!okay[k]) continue;
                float cost=dx&&dy?707.f:float(CELL);
                if(dx&&dy && (!okay[y*nx+x+dx] || !okay[(y+dy)*nx+x])) cost+=500;
                float nv=value+cost+(z.room[k]<300?85:0);
                if(nv<z.core[k]) { z.core[k]=nv; pq.push({nv,k}); }
            }
        }
        for(int j=0;j<N;++j) {
            if(z.core[j]>50000) {
                Vec p=vec(cell_center(j%nx),cell_center(j/nx));
                z.core[j]=float((p-home).len()+650);
            }
        }
        z.edges.resize(N); z.brush.resize(N); z.usable=okay;
        for(int y=0;y<ny;++y) for(int x=0;x<nx;++x) {
            int j=y*nx+x;
            if(!okay[j]) continue;
            Vec from=vec(cell_center(x),cell_center(y));
            if(z.map.at(x,y)==C_GRASS) {
                int count=0;
                for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx) count+=z.map.at(x+dx,y+dy)==C_GRASS;
                z.brush[j]=0.7f+0.3f*count/25.f;
            }
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                if((!dx&&!dy)||!base.inside(x+dx,y+dy)) continue;
                int q=(y+dy)*nx+x+dx;
                if(!okay[q]) continue;
                float cost=(dx&&dy?1.4142f:1.f)*CELL/1000.f;
                if(dx&&dy && (!okay[y*nx+x+dx] || !okay[(y+dy)*nx+x])) cost+=0.28f;
                if(z.wallNear[q] && circle_hits_wall(z.map,c->body_r,cell_center(x+dx),cell_center(y+dy))) cost+=0.52f;
                z.edges[j].push_back({q,cost});
            }
            double jump=c->dash_t*c->dash_v;
            for(int u=0;u<32;u+=2) {
                Vec end=from+compass[u]*jump;
                int xx=cell_index(ir(end.x)),yy=cell_index(ir(end.y));
                if(!base.inside(xx,yy) || !okay[yy*nx+xx]) continue;
                bool crosses=false,clear=true;
                for(int p=1;p<=6;++p) {
                    Vec v=from+compass[u]*(jump*p/6);
                    int tx=cell_index(ir(v.x)), ty=cell_index(ir(v.y));
                    crosses|=z.map.at(tx,ty)==C_PIT;
                    if(circle_hits_wall(z.map,c->body_r,ir(v.x),ir(v.y))) { clear=false; break; }
                }
                if(clear && crosses) z.edges[j].push_back({yy*nx+xx,2.45f});
            }
        }
    }

    void updateStrategy() {
        int f=phase(now), ds=int(obs->my_dart().st);
        if(focus>=0 && wall(here,prediction(focus,0).point(),now)) blockedRun=std::min(100,blockedRun+1);
        else blockedRun=std::max(0,blockedRun-6);
        flank=sat((blockedRun-24)/40.);
        if(strategyPhase==f && strategyDart==ds && now-strategyTime<7) return;
        strategyPhase=f; strategyDart=ds; strategyTime=now;
        const Terrain& z=terrain[f];
        int nx=z.map.nx,ny=z.map.ny,N=nx*ny;
        strategy.assign(N,-100);
        using Node=std::pair<float,int>;
        std::priority_queue<Node> pq;
        bool hand=ds==D_HAND;
        double late=sat((now-c->col_start+70)/110.);
        for(int i=0;i<N;++i) {
            if(!z.usable[i]) continue;
            int x=i%nx,y=i/nx; Vec p=vec(cell_center(x),cell_center(y));
            double q=-(0.25+0.64*late)*z.core[i]/1000+0.53*std::min(2.,z.room[i]/1000.);
            i64 fall=cell_fall_step(*gi,x,y);
            if(fall>=0) q-=12*sat((now+48+std::min(22.,(p-here).len()/c->run_v)-fall)/42.);
            double closest=100,second=100;
            for(int k=0;k<n;++k) if(people[k].active && people[k].enemy) {
                double d=(p-prediction(k,2).point()).len()/1000.;
                if(d<closest) { second=closest; closest=d; } else second=std::min(second,d);
                if(people[k].ready<7) q-=(hand?0.75:1.35)*std::max(0.,3.9-d);
            }
            if(closest<90) {
                q-=(hand?0.46:0.17)*std::max(0.,closest-5.1);
                if(closest>c->see_r/1000.+0.15) q+=z.brush[i]*(hand?5.2:2.4);
            }
            if(focus>=0 && closest<9.1 && flank>0.10) {
                bool blocked=wall(p,prediction(focus,2).point(),now);
                if(hand && !blocked) q+=4.9*flank*sat((8.4-closest)/3.0);
                if(!hand && blocked && people[focus].ready<6) q+=2.7*flank*sat((8.6-closest)/3.0);
            }
            q-=0.86*std::max(0.,5.4-second);
            if(ds==D_GROUND || ds==D_RISE) q-=recovery*0.63*std::min(6.,(pos(obs->my_dart())-p).len()/1000.);
            strategy[i]=float(q); pq.push({float(q),i});
        }
        while(!pq.empty()) {
            auto [value,i]=pq.top(); pq.pop();
            if(value!=strategy[i]) continue;
            for(auto e:z.edges[i]) {
                float candidate=value-e.meters*0.54f;
                if(candidate>strategy[e.to]) { strategy[e.to]=candidate; pq.push({candidate,e.to}); }
            }
        }
        for(int i=0;i<N;++i) if(!z.usable[i]) {
            float v=-99;
            for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                int x=i%nx+dx,y=i/nx+dy;
                if(z.map.inside(x,y) && z.usable[y*nx+x]) v=std::max(v,strategy[y*nx+x]);
            }
            strategy[i]=v-0.6f;
        }
    }
    void begin(Body& b,int act,Vec aim,bool hand) const {
        bool cancel=b.st==S_DASH && c->dash_slash && b.timer>c->dash_post && b.timer<=c->dash_post+c->dash_t && act==A_MELEE;
        if(b.st!=S_FREE && !cancel && b.st!=S_RECALL) return;
        if(act==A_NONE) return;
        Vec dir=aim.unit(1000);
        b.ax=ir(dir.x); b.ay=ir(dir.y);
        if(act==A_DASH) { b.st=S_DASH; b.timer=int(c->dash_pre+c->dash_t+c->dash_post); }
        else if(act==A_THROW) { b.st=S_THROW; b.timer=int(c->throw_pre); }
        else if(act==A_MELEE) { b.st=hand?S_SLASH:S_KICK; b.timer=int(hand?c->slash_pre:c->kick_pre); }
        else if(act==A_RECALL && b.st!=S_RECALL) { b.st=S_RECALL; b.timer=int(c->recall_pre); }
    }
    // Simulate a single body with the same speed cap and wall slide as the referee.
    bool advance(Body& b,Vec move,int t) const {
        const Terrain& z=land(t);
        bool dash=b.st==S_DASH && b.timer>c->dash_post && b.timer<=c->dash_post+c->dash_t;
        bool airborne=(dash && b.timer>c->dash_post+1) || (b.st==S_STUN && b.timer>1);
        i64 vx,vy;
        if(dash) {
            vx=rdiv(b.ax*c->dash_v,1000); vy=rdiv(b.ay*c->dash_v,1000);
        } else if(b.st==S_STUN) {
            vx=b.vx; vy=b.vy;
        } else {
            double speed=b.st==S_FREE?c->run_v:(b.st==S_THROW || b.st==S_THROWN)?c->run_v*c->throw_move/100.:0;
            Vec target=move*speed;
            vx=ir(target.x); vy=ir(target.y);
            i64 dx=vx-b.vx,dy=vy-b.vy;
            i64 q=dx*dx+dy*dy;
            if(q>=(c->acc+1)*(c->acc+1)) {
                i64 l=(i64)std::sqrt(double(q));
                vx=b.vx+rdiv(dx*c->acc,l); vy=b.vy+rdiv(dy*c->acc,l);
            }
        }
        if(z.wallNear[z.index(b.point())] || z.wallNear[z.index(vec(b.x+vx,b.y+vy))])
            move_body(z.map,c->body_r,b.x,b.y,vx,vy);
        else { b.x+=vx; b.y+=vy; }
        b.vx=vx; b.vy=vy;
        if(dash && b.timer==c->dash_post+1) {
            b.vx=rdiv(vx*c->run_v,c->dash_v); b.vy=rdiv(vy*c->run_v,c->dash_v);
        } else if(b.st==S_STUN) {
            b.vx=rdiv(vx*c->kick_keep,1000); b.vy=rdiv(vy*c->kick_keep,1000);
        }
        if(b.st!=S_FREE && b.st!=S_DEAD && --b.timer<=0) {
            if(b.st==S_THROW) { b.st=S_THROWN; b.timer=int(c->throw_post); }
            else if(b.st==S_SLASH) { b.st=S_SLASHED; b.timer=int(c->slash_post); }
            else if(b.st==S_KICK) { b.st=S_KICKED; b.timer=int(c->kick_post); }
            else { b.timer=b.st==S_STUN?1:0; b.st=S_FREE; }
        } else if(b.st==S_FREE && b.timer>0) --b.timer;
        return airborne || !pit(b.point(),t);
    }
    void predictStep(Body& b,Vec intent,int t) const {
        Body old=b;
        if(advance(b,intent,t)) return;
        // At a pit rim most opponents turn or stop. Preserve lock timers.
        if(old.st==S_FREE || old.st==S_THROW || old.st==S_THROWN) {
            Body bx=old,by=old;
            bool x=advance(bx,{intent.x,0},t), y=advance(by,{0,intent.y},t);
            if(x && (!y || (bx.point()-old.point()).sq()>(by.point()-old.point()).sq())) b=bx;
            else if(y) b=by;
            else { b.x=old.x; b.y=old.y; b.vx=b.vy=0; }
        } else { b.x=old.x; b.y=old.y; }
    }
    Vec selfAt(int t) const { return t>=now?here:pos(history[std::max(0,t)%HIST].me); }
    Player hiddenPlayer(int k,int t) {
        Player p=last[k];
        Vec old=pos(p),myPast=selfAt(t);
        int age=std::max(0,t-lastSeen[k]);
        Vec estimate=old+vel(p)*std::min(4,age);
        const Terrain& z=land(t); const Map& m=z.map; int N=m.nx*m.ny;
        Fog& f=fog[k];
        if(f.entry!=lastSeen[k] || f.phase!=phase(t)) {
            f.entry=lastSeen[k]; f.phase=phase(t); f.reach.assign(N,1e7f);
            using Node=std::pair<float,int>;
            std::priority_queue<Node,vector<Node>,std::greater<Node>> pq;
            double closest=1e20;
            for(int i=0;i<N;++i) if(m.c[i]==C_GRASS) {
                Vec pt=vec(cell_center(i%m.nx),cell_center(i/m.nx));
                closest=std::min(closest,(pt-old).len());
            }
            for(int i=0;i<N;++i) if(m.c[i]==C_GRASS) {
                Vec pt=vec(cell_center(i%m.nx),cell_center(i/m.nx)); double dist=(pt-old).len();
                if(dist<=std::max(closest+180.,double(c->run_v)+CELL*0.72)) {
                    f.reach[i]=float(dist); pq.push({float(dist),i});
                }
            }
            while(!pq.empty()) {
                auto [d,i]=pq.top(); pq.pop();
                if(d!=f.reach[i]) continue;
                for(auto edge:z.edges[i]) if(m.c[edge.to]==C_GRASS && edge.meters<1.35) {
                    float nd=d+edge.meters*1000;
                    if(nd<f.reach[edge.to]) { f.reach[edge.to]=nd; pq.push({nd,edge.to}); }
                }
            }
        }
        vector<std::pair<Vec,double>> locations;
        double minD=1e30,bestWeight=-1,reach=age*c->run_v+CELL*0.82;
        Vec likely=estimate,danger=estimate;
        for(int i=0;i<N;++i) {
            if(m.c[i]!=C_GRASS || f.reach[i]>reach) continue;
            Vec q=vec(cell_center(i%m.nx),cell_center(i/m.nx));
            double dist=(q-myPast).len();
            if(dist<c->see_r-CELL*0.59) continue;
            double stay=(q-estimate).len(), sigma=410+std::min(35,age)*47.;
            double w=0.20+0.78*std::exp(-stay/sigma)+0.85*std::exp(-std::abs(dist-4200)/2500)
                +0.48*std::exp(-z.core[i]/3300.);
            w*=0.12+0.88*sat((dist-c->see_r+CELL*0.65)/CELL);
            if(w>bestWeight) { bestWeight=w; likely=q; }
            if(dist<minD) { minD=dist; danger=q; }
            locations.push_back({q,w});
        }
        if(locations.empty()) {
            double err=1e30; Vec best=estimate;
            for(int i=0;i<N;++i) if(m.c[i]==C_GRASS) {
                Vec q=vec(cell_center(i%m.nx),cell_center(i/m.nx));
                double v=(q-estimate).len()+5*std::max(0.,c->see_r-(q-myPast).len());
                if(v<err) {err=v; best=q;}
            }
            locations.push_back({best,1}); likely=danger=best;
        }
        f.center[0]=likely; f.center[1]=danger;
        for(int j=2;j<4;++j) {
            double best=-1;
            for(auto [q,w]:locations) {
                double d=1e30;
                for(int u=0;u<j;++u) d=std::min(d,(q-f.center[u]).sq());
                if(d*w>best) {best=d*w; f.center[j]=q;}
            }
        }
        for(int iter=0;iter<3;++iter) {
            array<Vec,4> sums{}; f.weight.fill(0);
            for(auto [q,w]:locations) {
                int idx=0;
                for(int j=1;j<4;++j) if((q-f.center[j]).sq()<(q-f.center[idx]).sq()) idx=j;
                sums[idx]=sums[idx]+q*w; f.weight[idx]+=w;
            }
            for(int i=0;i<4;++i) if(f.weight[i]) {
                Vec mean=sums[i]*(1/f.weight[i]); double best=1e30;
                for(auto [q,w]:locations) if((q-mean).sq()<best) {best=(q-mean).sq(); f.center[i]=q;}
            }
        }
        double total=0; for(double w:f.weight) total+=w;
        for(double& w:f.weight) w/=total;
        int central=0;
        for(int j=1;j<4;++j) if(f.weight[j]>f.weight[central]) central=j;
        std::swap(f.center[0],f.center[central]); std::swap(f.weight[0],f.weight[central]);
        f.spread=0;
        for(auto [q,w]:locations) f.spread+=(q-f.center[0]).len()*w/total;
        Vec h=f.center[0];
        p.x=ir(h.x); p.y=ir(h.y); p.vx=p.vy=0; p.st=S_FREE; p.timer=0; p.expose=0; p.cd=0;
        return p;
    }
    Vec priorAim(int policy,int seen,double travel) const {
        Vec base=selfAt(seen);
        const Player& self=history[seen%HIST].me;
        double lead=policy==0?0:policy==1?double(c->delay):policy==2?double(c->delay+c->throw_pre)+0.5*travel:
            double(c->delay+c->throw_pre)+travel;
        Vec v=vel(self);
        if(policy==4 && seen>=3) v=(base-selfAt(seen-3))*(1./3);
        if(v.len()>c->run_v) v=v.unit(c->run_v);
        if(self.st==S_DASH || self.st==S_STUN) {
            Body b(self);
            for(int j=0;j<int(lead+0.5) && b.st!=S_FREE;++j) predictStep(b,{},seen+j);
            return b.point();
        }
        return base+v*lead;
    }
    Vec modeledAim(Vec origin,int seen,double travel) const {
        const Past& own=history[seen%HIST];
        Vec start=pos(own.me),toward=(origin-start).unit();
        Vec drift=vel(own.me)*(1./c->run_v);
        if(drift.sq()>1) drift=drift.unit();
        Vec smooth=seen>=4?(start-selfAt(seen-4))*(1./(4*c->run_v)):drift;
        if(smooth.sq()>1) smooth=smooth.unit();
        Vec goal=own.dart.st==D_GROUND?(pos(own.dart)-start).unit():(home-start).unit();
        const array<Vec,7> motion={drift,Vec{},smooth,goal,toward,toward.left(),toward.left()*(-1)};
        const array<double,7> weight={0.22,0.18,0.19,0.13,0.12,0.08,0.08};
        array<Vec,7> positions{};
        Vec mean{};
        int len=std::clamp(int(std::round(c->delay+c->throw_pre+travel)),3,20);
        for(int m=0;m<7;++m) {
            Body b(own.me);
            for(int j=0;j<len;++j) {
                if(b.st==S_FREE && !motion[m].sq() && !b.vx && !b.vy) break;
                predictStep(b,motion[m],seen+j);
            }
            positions[m]=b.point(); mean=mean+b.point()*weight[m];
        }
        double best=-1; Vec result=mean;
        for(int m=-1;m<7;++m) {
            Vec target=m<0?mean:positions[m]; Vec axis=(target-origin).unit();
            double score=0;
            for(int i=0;i<7;++i) {
                double error=std::abs((positions[i]-origin).dot(axis.left()));
                score+=weight[i]*sat((dartRadius+325-error)/(dartRadius+180));
            }
            if(score>best) { best=score; result=target; }
        }
        return result;
    }
    void learnAim(int k,int r,const Player& p) {
        int when=r-int(c->throw_pre-p.timer);
        Learning& l=learned[k];
        if(p.st!=S_THROW || when<0 || l.lastShot==when) return;
        l.lastShot=when;
        int seen=std::max(0,when-int(c->delay));
        Vec origin=pos(p),dir=vec(p.ax,p.ay).unit(), personal=selfAt(seen);
        if((personal-origin).dot(dir)<0 || (personal-origin).len()>c->range+2200) return;
        double travel=(personal-origin).len()/(0.81*c->dart_v);
        array<double,6> errors{};
        for(int j=0;j<5;++j) errors[j]=std::abs((priorAim(j,seen,travel)-origin).dot(dir.left()));
        errors[5]=std::abs((modeledAim(origin,seen,travel)-origin).dot(dir.left()));
        if(*std::min_element(errors.begin(),errors.end())>1450) return;
        ++l.shots;
        for(int j=0;j<6;++j) {
            double likelihood=std::exp(-errors[j]/600);
            l.aimSkill[j]=0.65*l.aimSkill[j]+0.35*likelihood;
        }
    }
    void trackPeople() {
        const int r=now-lag;
        enemies=0; nearest=1e9; focus=-1;
        double minCost=1e30;
        for(int k=0;k<n;++k) {
            Person& e=people[k];
            e.active=k!=seat && obs->p[k].alive;
            e.enemy=!is_mate(*gi,k) && k!=seat;
            if(!e.active) continue;
            if(obs->p[k].vis) { e.observed=obs->p[k]; last[k]=e.observed; lastSeen[k]=r; }
            else e.observed=hiddenPlayer(k,r);
            e.confidence=obs->p[k].vis?1:0.93/(1+fog[k].spread/3600);
            e.hand=obs->d[k].st==D_HAND && e.observed.st!=S_THROW;
            e.ready=e.hand ? -lag : 100;
            if(obs->d[k].st==D_GROUND) {
                double need=(pos(e.observed)-pos(obs->d[k])).len()-c->pick_r;
                e.ready=int(std::ceil(std::max(0.,need)/c->run_v))-lag;
                if(need>3600) e.ready=100;
            }
            Player& p=e.observed;
            Learning& learning=learned[k];
            if(obs->p[k].vis) learnAim(k,r,p);
            if(obs->p[k].vis && (p.st==S_SLASH || p.st==S_SLASHED) && r-learning.lastParry>c->slash_post+c->slash_pre) {
                const Dart& ours=history[r%HIST].dart;
                if(dart_flying(ours.st) && (pos(ours)-pos(p)).len()<c->slash_reach+2*c->dart_v) {
                    ++learning.parries; learning.lastParry=r;
                }
            }
            Vec target=here;
            for(int j=0;j<n;++j) if(j!=seat && j!=k && gi->team[j]!=gi->team[k] && obs->p[j].alive && obs->p[j].vis &&
                (pos(obs->p[j])-pos(p)).sq()<(target-pos(p)).sq()) target=pos(obs->p[j]);
            Vec v=vel(p);
            Vec carry=v*(1.0/c->run_v);
            if(carry.sq()>1) carry=carry.unit();
            if((p.st==S_THROW || p.st==S_THROWN) && v.sq()>100) carry=v.unit();
            if(p.st==S_DASH) carry=vec(p.ax,p.ay).unit();
            Vec chase=(target-pos(p)).unit(), side=chase.left();
            Vec item=chase;
            if(obs->d[k].st==D_GROUND) item=(pos(obs->d[k])-pos(p)).unit();
            bool still=v.sq()<1600;
            Vec smooth=carry;
            if(r>=4 && learning.record[(r-4)%HIST].time==r-4) {
                smooth=(pos(p)-learning.record[(r-4)%HIST].location)*(1./(4*c->run_v));
                if(smooth.sq()>1) smooth=smooth.unit();
            }
            Vec radial=(home-pos(p)).unit();
            array<Vec,MODES> dir={carry,Vec{},chase,side,side*(-1),chase*(-1),item,(carry+chase*0.6).unit(),smooth,radial,chase};
            array<double,MODES> w={0.24,0.12,0.10,0.055,0.055,0.045,0.045,0.07,0.16,0.07,0.04};
            if(still) { w[0]=0.15; w[1]=0.24; }
            if(obs->d[k].st==D_GROUND) { w[6]+=0.24; w[0]*=0.75; w[2]*=0.5; }
            const int times[3]={4,8,13};
            int context=p.st==S_DASH || p.st==S_STUN ? 4:e.hand ? ((here-pos(p)).len()>7700?0:1):obs->d[k].st==D_GROUND?3:2;
            Forecast& forecast=learning.record[r%HIST];
            if(obs->p[k].vis && forecast.time!=r) {
                for(int u=0;u<3;++u) {
                    if(r<times[u]) continue;
                    const Forecast& old=learning.record[(r-times[u])%HIST];
                    if(old.time!=r-times[u]) continue;
                    for(int m=0;m<MODES;++m) {
                        double score=std::exp(-(old.point[m][u]-pos(p)).len()/(380+times[u]*46));
                        double& q=learning.success[old.context][m];
                        q+=0.04*(score-q);
                    }
                }
                forecast.time=r; forecast.context=context; forecast.location=pos(p);
            }
            for(int m=0;m<MODES;++m) w[m]*=std::exp(4.8*learning.success[context][m]);
            if(!obs->p[k].vis) {
                array<double,4> group{};
                for(int m=0;m<MODES;++m) group[m%4]+=w[m];
                for(int m=0;m<MODES;++m) w[m]*=fog[k].weight[m%4]/group[m%4];
            }
            double sum=0; for(double a:w) sum+=a;
            for(int m=0;m<MODES;++m) {
                Model& model=e.model[m]; model.w=w[m]/sum;
                Body b(p);
                if(!obs->p[k].vis) { Vec q=fog[k].center[m%4]; b.x=ir(q.x); b.y=ir(q.y); }
                model.history[0]=b;
                for(int j=0;j<lag+FUTURE;++j) {
                    if(j==lag) model.b[0]=b;
                    Vec intent=dir[m];
                    if(m!=0 && m!=1 && j<2 && !still) intent=carry;
                    if(m==6 && obs->d[k].st==D_GROUND) intent=(pos(obs->d[k])-b.point()).unit();
                    if(m==10 && !j && p.st==S_FREE && !p.cd && (target-pos(p)).len()<6300)
                        begin(b,A_DASH,(e.hand?chase:item),e.hand);
                    if((m==10 || m==2) && p.st==S_DASH && b.st==S_DASH && b.timer<=c->dash_post+c->dash_t-1 &&
                        b.timer>c->dash_post && (b.point()+b.speed()-target).len()<c->slash_reach) begin(b,A_MELEE,chase,e.hand);
                    predictStep(b,intent,r+j);
                    if(obs->p[k].vis) for(int u=0;u<3;++u) if(j+1==times[u]) forecast.point[m][u]=b.point();
                    if(j<lag) model.history[j+1]=b;
                    if(j>=lag) model.b[j-lag+1]=b;
                }
            }
            e.dist=(e.model[0].b[0].point()-here).len();
            e.occupied=(target-here).sq()>500*500 ? sat((e.dist-(pos(p)-target).len()+350)/3500.) : 0;
            if(e.enemy) {
                enemies++;
                nearest=std::min(nearest,e.dist);
                double cost=e.dist+1000*(1-e.confidence)+(wall(here,e.model[0].b[0].point(),now)?1300:0);
                if(cost<minCost) { minCost=cost; focus=k; }
            }
        }
    }
    const Body& prediction(int k,int dt,int m=0) const {
        return dt<0 ? people[k].model[m].history[std::max(0,lag+dt)] : people[k].model[m].b[std::min(FUTURE,dt)];
    }
    // Own movement is current. A body push can locate a nearby opponent before vision catches up.
    void contactObservation() {
        if(now<=0) return;
        const Past& prev=history[(now-1)%HIST];
        const Action& a=prev.action;
        Body solo(prev.me);
        if(solo.st==S_RECALL && (a.mx || a.my || (a.act!=A_RECALL && a.act!=A_NONE))) {solo.st=S_FREE; solo.timer=0;}
        if(a.act) begin(solo,int(a.act),vec(a.ax,a.ay),prev.dart.st==D_HAND);
        Vec motion=vec(a.mx,a.my)*0.001;
        if(motion.sq()>1) motion=motion.unit();
        advance(solo,motion,now-1);
        Vec push=here-solo.point();
        double len=push.len();
        if(len>12 && len<c->body_r+36 && !circle_hits_wall(land(now-1).map,c->body_r+34,ir(here.x),ir(here.y))) {
            Vec other=here-push.unit(2*c->body_r);
            int owner=-1; double first=1e30,second=1e30;
            for(int k=0;k<n;++k) if(people[k].active) {
                double nearestModel=1e30;
                for(const Model& m:people[k].model) nearestModel=std::min(nearestModel,(m.b[0].point()-other).sq());
                if(nearestModel<first) {second=first;first=nearestModel;owner=k;}
                else second=std::min(second,nearestModel);
            }
            if(owner>=0 && first<3450*3450 && (second>2400*2400 || first<0.18*second)) {
                contactTime[owner]=now; contactPos[owner]=other;
            }
        }
        for(int k=0;k<n;++k) {
            Person& e=people[k];
            int age=now-contactTime[k];
            if(!e.active || age>=lag) continue;
            for(Model& m:e.model) {
                Body base=age?m.history[lag-age]:m.b[0];
                base.x=ir(contactPos[k].x); base.y=ir(contactPos[k].y);
                for(int j=-age;j<FUTURE;++j) {
                    Body& current=j<0?m.history[lag+j]:m.b[j];
                    const Body& next=j+1<0?m.history[lag+j+1]:m.b[j+1];
                    Vec intent=next.speed()*(1./c->run_v);
                    if(intent.sq()>1) intent=intent.unit();
                    current=base; predictStep(base,intent,now+j);
                }
                m.b[FUTURE]=base;
            }
            e.dist=(e.model[0].b[0].point()-here).len(); e.confidence=1;
            if(e.enemy && (focus<0 || e.dist<nearest+300)) { nearest=e.dist; focus=k; }
        }
    }
    // Trace closed swept segments, including the stationary part of a returning dart.
    Line fly(Dart& d,Vec owner,Vec oldOwner,int t) const {
        if(!dart_flying(d.st)) return {};
        i64 speed=dart_step_len(*c,d);
        i64 x=d.x,y=d.y,st=d.st; Vec a=pos(d);
        bool caught=false;
        if(st==D_OUT) {
            speed=imin(speed,d.left); d.left-=speed;
            x+=rdiv(d.vx*speed,1000); y+=rdiv(d.vy*speed,1000);
        } else if(speed) {
            i64 dx=ir(owner.x)-x,dy=ir(owner.y)-y;
            i64 len=(i64)std::sqrt(double(dx*dx+dy*dy));
            if(len<=speed) { x=ir(owner.x); y=ir(owner.y); caught=true; }
            else { x+=rdiv(dx*speed,len); y+=rdiv(dy*speed,len); }
        }
        i64 hx,hy;
        bool hitWall=(st!=D_CALL || !c->recall_wall) && seg_wall(land(t).map,d.x,d.y,x,y,hx,hy);
        if(hitWall) { x=hx; y=hy; }
        d.x=x; d.y=y; d.age++;
        Vec end=pos(d);
        if(hitWall) d.st=D_GROUND;
        else if(st==D_OUT && d.left<=0) { d.st=D_BACK; d.age=0; d.vx=d.vy=0; }
        else if(st!=D_OUT && (caught || segmentSq(a-oldOwner,end-owner)<=c->catch_r*c->catch_r)) d.st=D_HAND;
        return {a,end,true};
    }
    void knownDart(int k,int model,double weight) {
        Dart d=obs->d[k];
        const Player& p=obs->p[k];
        if(!dart_flying(d.st) && p.st!=S_THROW && p.st!=S_RECALL) return;
        Threat h; h.known=true; h.weight=weight; h.owner=k;
        h.returning=d.st==D_BACK || d.st==D_CALL || d.st==D_RISE;
        bool any=false;
        for(int j=-lag;j<HORIZON;++j) {
            Vec a,b;
            if(people[k].active) { a=prediction(k,j,model).point(); b=prediction(k,j+1,model).point(); }
            else a=b=pos(p);
            if(j+lag+1==p.timer && p.st==S_THROW && d.st==D_HAND) {
                d.st=D_OUT; d.left=c->range; d.age=0; d.x=ir(b.x); d.y=ir(b.y); d.vx=p.ax; d.vy=p.ay;
                continue;
            }
            if(j+lag+1==p.timer && p.st==S_RECALL && d.st==D_RISE) { d.st=D_CALL; d.age=0; }
            Line s=fly(d,b,a,now+j);
            if(s.on && d.st==D_HAND) people[k].ready=std::min(people[k].ready,j+1);
            if(j>=0 && s.on) { h.s[j]=s; any=true; }
            if(j<0 && s.on) {
                const auto& old=history[(now+j)%HIST];
                const auto& next=history[(now+j+1)%HIST];
                if(old.me.st==S_SLASH && old.me.timer==1 && c->block) {
                    Vec delta=s.a-pos(next.me);
                    if(delta.len()<=c->slash_reach && delta.dot(vec(old.me.ax,old.me.ay))>=c->block_cos*delta.len() && !wall(pos(next.me),s.a,now+j)) return;
                }
                if(dart_flying(old.dart.st) && next.dart.st==D_GROUND && (pos(next.dart)-s.b).len()<c->dart_v+2*c->dart_r) {
                    int pickup=int(std::ceil(std::max(0.,(b-pos(next.dart)).len()-c->pick_r-350)/c->run_v));
                    people[k].ready=std::min(people[k].ready,j+1+pickup);
                    return;
                }
            }
        }
        if(any) threats.push_back(h);
    }
    bool hiddenFrom(int k,int t) const {
        const Player& p=history[std::clamp(t,0,now)%HIST].me;
        if(p.expose || dart_flying(history[std::clamp(t,0,now)%HIST].dart.st)) return false;
        return cell_of_point(*c,gi->M(),p.x,p.y,t)==C_GRASS && (pos(p)-prediction(k,std::clamp(t-now,-lag,FUTURE)).point()).len()>c->see_r;
    }
    void imagined(int k) {
        const Person& e=people[k];
        if(e.ready>=HORIZON-3 || !e.enemy || e.dist>c->range+3800) return;
        int start=std::max(e.ready,-lag);
        if(e.observed.st!=S_FREE) start=std::max(start,int(e.observed.timer)-lag);
        if(start>=HORIZON-3) return;
        double interest=1;
        for(int q=0;q<n;++q) if(q!=k && q!=seat && people[q].active && gi->team[q]!=gi->team[k]) {
            double dist=(prediction(q,0).point()-prediction(k,0).point()).len();
            if(dist<e.dist-700) interest=std::min(interest,0.48);
        }
        const int shots[4]={start,start+2,start+5,start+9};
        const array<double,6> prior={0.19,0.12,0.14,0.15,0.12,0.28};
        array<double,6> weights{};
        double total=0;
        for(int a=0;a<6;++a) {
            weights[a]=prior[a]*std::exp(5.5*learned[k].aimSkill[a]); total+=weights[a];
        }
        for(int u=0;u<4;++u) for(int m=0;m<(obs->p[k].vis?1:n>4?2:4);++m) {
            double place=obs->p[k].vis?1:fog[k].weight[m];
            if(place<0.055) continue;
            int at=shots[u], seen=std::clamp(now+at-int(c->delay),0,now);
            if(at+c->throw_pre>=HORIZON) continue;
            Vec origin=prediction(k,at,m).point();
            Vec self=selfAt(seen);
            double distance=(self-origin).len();
            if(distance>c->range+2400) continue;
            bool hidden=hiddenFrom(k,seen);
            array<Vec,6> dirs{}; array<double,6> mass{}; int count=0;
            for(int a=0;a<6;++a) {
                Vec target=a==5 && n<=4 && (m==0 || place>0.25)?modeledAim(origin,seen,distance/(0.81*c->dart_v)):
                    priorAim(std::min(a,4),seen,distance/(0.81*c->dart_v));
                Vec dir=(target-origin).unit();
                int i=0; while(i<count && dirs[i].dot(dir)<0.9987) ++i;
                if(i==count) dirs[count++]=dir;
                mass[i]+=weights[a]/total;
            }
            for(int a=0;a<count;++a) {
                Vec dir=dirs[a]*1000;
                Vec release=origin+prediction(k,at,m).speed()*(0.40*c->throw_pre);
                Dart d; d.st=D_OUT; d.x=ir(release.x); d.y=ir(release.y); d.vx=ir(dir.x); d.vy=ir(dir.y); d.left=c->range;
                Threat h; h.owner=k;
                h.signal=at+int(c->delay)+1;
                h.weight=interest*place*(hidden?0.14:1.0)*(u==0?0.34:u==1?0.26:u==2?0.23:0.17)*mass[a];
                bool any=false;
                for(int j=at+int(c->throw_pre);j<HORIZON && d.st==D_OUT;++j) {
                    Line line=fly(d,origin,origin,now+j);
                    double possible=c->run_v*(j+1)+c->dash_t*(c->dash_v-c->run_v)+dartRadius+600;
                    if(j>=0 && segmentSq(line.a-here,line.b-here)<possible*possible) { h.s[j]=line; any=true; }
                }
                if(any) threats.push_back(h);
            }
        }
    }

    void crossfire(int k) {
        const Person& shooter=people[k];
        if(n!=4 || !shooter.active || shooter.ready>=6 || shooter.occupied<0.15) return;
        int first=std::max(-lag,shooter.ready);
        if(shooter.observed.st!=S_FREE) first=std::max(first,int(shooter.observed.timer)-lag);
        for(int q=0;q<n;++q) if(q!=k && q!=seat && people[q].active && gi->team[q]!=gi->team[k]) {
            for(int at: {first,first+3,first+6}) {
                if(at+c->throw_pre>=HORIZON) continue;
                Vec origin=prediction(k,at).point(),target=prediction(q,at+3).point();
                Vec v=target-origin;
                if(v.len()>c->range+1300 || (here-origin).dot(v)<0 || std::abs((here-origin).dot(v.unit().left()))>3400) continue;
                Vec dir=v.unit(1000);
                Dart d; d.st=D_OUT; d.x=ir(origin.x); d.y=ir(origin.y); d.vx=ir(dir.x); d.vy=ir(dir.y); d.left=c->range;
                Threat h; h.owner=k; h.signal=at+int(c->delay)+1; h.weight=0.18*shooter.occupied;
                bool any=false;
                for(int j=at+int(c->throw_pre);j<HORIZON && d.st==D_OUT;++j) {
                    Line s=fly(d,origin,origin,now+j);
                    if(j>=0) { h.s[j]=s; any=true; }
                }
                if(any) threats.push_back(h);
            }
        }
    }

    void prepareRush(int k) {
        const Person& e=people[k];
        if(!e.active || !e.enemy || e.dist>7600) return;
        const Player& p=e.observed;
        int pre=int(c->dash_pre), travel=int(c->dash_t);
        int total=int(c->dash_pre+c->dash_t+c->dash_post);
        bool known=p.st==S_DASH;
        for(int seed=0;seed<(known?1:3);++seed) {
            int at=known? -lag-(total-int(p.timer)) : -lag+int(p.cd)+seed*4;
            if(!known && p.st!=S_FREE) at=std::max(at,int(p.timer)-lag);
            if(at+pre+3>=HORIZON) continue;
            int seen=std::clamp(now+at-int(c->delay),0,now);
            Vec origin=known?pos(p):prediction(k,at).point();
            if(known) {
                int moved=std::clamp(total-int(p.timer)-pre,0,travel);
                origin=origin-vec(p.ax,p.ay)*(double(moved)*c->dash_v/1000);
            }
            if(!known && (origin-selfAt(seen)).len()>5700) continue;
            for(int m=0;m<(known?1:2);++m) {
                Vec d=known?vec(p.ax,p.ay).unit():(selfAt(seen)+vel(history[seen%HIST].me)*(m?5.:0.)-origin).unit();
                for(int move=1;move<travel;++move) {
                    int hit=at+pre+move+int(c->slash_pre)-1;
                    if(hit<0 || hit>=HORIZON) continue;
                    Vec point=origin+d*((move+1)*c->dash_v);
                    if(pit(point,now+hit) || wall(origin,point,now+hit)) continue;
                    int sight=std::clamp(now+hit-int(c->slash_pre)-int(c->delay)+1,0,now);
                    Vec aim=(selfAt(sight)-point).unit();
                    double w=known?1.0:(m?0.38:0.62)*(seed?0.32:0.36);
                    if(!known && hiddenFrom(k,seen)) w*=0.28;
                    rushes.push_back({point,aim,d,w,k,hit});
                }
            }
        }
    }

    array<double,FUTURE+1> flight{};
    struct Shot { Vec dir; double quality=0; int target=-1; };
    void prepareEvasion(int k) {
        Person& e=people[k];
        int react=std::min(FUTURE-1,int(c->delay)+1);
        for(int m=0;m<MODES;++m) {
            Vec side=(e.model[m].b[react].point()-here).unit().left();
            for(int option=0;option<4;++option) {
                Body b=e.model[m].b[react];
                if(b.st==S_RECALL) { b.st=S_FREE; b.timer=0; }
                Evasion& ev=e.evade[m][option];
                Vec move=option%2?side:side*(-1);
                ev.point[react]=b.point();
                bool canDash=option>=2 && e.observed.cd<=lag+react;
                for(int j=react;j<FUTURE;++j) {
                    if(canDash && b.st==S_FREE) {
                        begin(b,A_DASH,move,e.hand); canDash=false;
                    }
                    predictStep(b,move,now+j);
                    ev.point[j+1]=b.point();
                }
            }
        }
    }
    double testAim(int k,Vec origin,Vec aim,double cutoff) const {
        const Person& e=people[k];
        double sum=0;
        int begin=int(c->throw_pre);
        const int react=int(c->delay)+1;
        for(int m=0;m<MODES;++m) {
            const Model& model=e.model[m];
            double natural=0,early=0,parry=0;
            array<double,4> evasive{};
            auto contact=[&](Vec a,Vec b) {
                double d2=segmentSq(a,b);
                if(d2>(dartRadius+180)*(dartRadius+180)) return 0.;
                return sat((dartRadius+180-std::sqrt(d2))/340);
            };
            for(int j=begin;j<FUTURE;++j) {
                double a=flight[j],b=std::min(cutoff,flight[j+1]);
                if(a>cutoff || b<a || a>=c->range) break;
                Vec from=origin+aim*a, to=origin+aim*b;
                const Body& p=model.b[j];
                double cover=contact(from-p.point(),to-model.b[j+1].point());
                natural=std::max(natural,cover);
                if(j<react) early=std::max(early,cover);
                else {
                    for(int u=0;u<4;++u) {
                        const auto& ep=e.evade[m][u].point;
                        evasive[u]=std::max(evasive[u],contact(from-ep[j],to-ep[j+1]));
                    }
                    int canStart=j+1-int(c->slash_pre);
                    if(c->block && canStart>=react && e.ready<=canStart && model.b[canStart].st==S_FREE) {
                        Vec base=model.b[canStart].point();
                        double sep=(from-base).len();
                        if(sep<=c->slash_reach+200) {
                            double chance=sat((c->slash_reach+200-sep)/420);
                            parry=std::max(parry,chance);
                        }
                    }
                }
            }
            double average=0,least=1;
            for(double q:evasive) { average+=q*0.25; least=std::min(q,least); }
            double distracted=e.occupied*0.19;
            double late=((0.44+distracted)*natural+(0.29-0.4*distracted)*average+(0.27-0.6*distracted)*least)
                *(1-(0.58-0.18*e.occupied)*parry);
            sum+=model.w*(e.enemy?std::max(early,late):std::max(natural,average));
        }
        return sum;
    }
    Shot aimShot(Vec origin) const {
        Shot result;
        for(int k=0;k<n;++k) {
            const Person& e=people[k];
            if(!e.active || !e.enemy || e.dist>c->range+3500 || e.confidence<0.17) continue;
            array<Vec,30> dirs{};
            int count=0;
            auto add=[&](Vec v) {
                v=v.unit();
                if(v.sq()<0.5) return;
                for(int i=0;i<count;++i) if(dirs[i].dot(v)>0.99985) return;
                if(count<(int)dirs.size()) dirs[count++]=v;
            };
            Vec average{};
            for(int m=0;m<MODES;++m) {
                const Model& model=e.model[m];
                double error=1e30; Vec best;
                for(int j=int(c->throw_pre)+1;j<=FUTURE && flight[j-1]<c->range;++j) {
                    Vec delta=model.b[j].point()-origin;
                    double dd=std::abs(flight[j]-delta.len());
                    if(dd<error) { error=dd; best=delta; }
                }
                add(best); average=average+best.unit()*model.w;
            }
            add(average);
            add(e.model[0].b[0].point()-origin);
            add(average+average.left()*0.085); add(average-average.left()*0.085);
            for(int m: {0,1,8}) for(int u=0;u<2;++u) {
                Vec at{}; double err=1e30;
                for(int j=int(c->delay)+2;j<=FUTURE && flight[j-1]<c->range;++j) {
                    Vec d=e.evade[m][u].point[j]-origin;
                    double delta=std::abs(d.len()-flight[j]);
                    if(delta<err) {err=delta; at=d;}
                }
                add(at);
            }
            for(int i=0;i<count;++i) {
                Vec aim=dirs[i],end=origin+aim*double(c->range);
                i64 hx,hy;
                double cutoff=c->range;
                if(seg_wall(land(now).map,ir(origin.x),ir(origin.y),ir(end.x),ir(end.y),hx,hy))
                    cutoff=std::min(cutoff,(vec(hx,hy)-origin).len());
                if(cutoff<100) continue;
                double v=testAim(k,origin,aim,cutoff)*e.confidence;
                for(int q=0;q<n;++q) {
                    if(q==k || !people[q].active || people[q].dist>c->range+2200) continue;
                    Vec rel=prediction(q,0).point()-origin;
                    double along=rel.dot(aim);
                    if(along < -600 || along>cutoff+2000 || std::abs(rel.dot(aim.left()))>3400) continue;
                    v+=testAim(q,origin,aim,cutoff)*(people[q].enemy?0.30:-1.8)*people[q].confidence;
                }
                // A distant wall impact strands the dart outside immediate pickup range.
                if(cutoff<c->range-10 && cutoff>c->pick_r+200) v-=0.042;
                if(v>result.quality) result={aim,v,k};
            }
        }
        return result;
    }
    double positionValue(Vec q,int dt,bool picked=false) const {
        const Terrain& z=land(now+dt);
        double room=z.sample(z.room,q)/1000;
        double center=z.sample(z.core,q)/1000;
        double late=sat((now-c->col_start+75)/110.);
        double v=-(0.72+0.92*late)*center + 0.9*std::min(1.7,room);
        v+=(1.0+2.4*flank)*terrain[strategyPhase].sample(strategy,q);
        if(room<0.38) v-=1.65*(0.38-room);
        int cell=cell_of_point(*c,gi->M(),ir(q.x),ir(q.y),now+dt);
        int wave=gi->M().wave(cell_index(ir(q.x)),cell_index(ir(q.y)));
        i64 fall=wave_fall_step(*c,wave);
        if(fall>=0) v-=17*sat(1-(fall-now-dt)/36.);
        bool armed=obs->my_dart().st==D_HAND || picked;
        double near=100,second=100, distFocus=0;
        for(int k=0;k<n;++k) {
            if(!people[k].active) continue;
            Vec en=prediction(k,dt).point();
            double dist=(q-en).len()/1000.;
            if(!people[k].enemy) { v-=1.5*std::max(0.,1.8-dist); continue; }
            if(dist<near) { second=near; near=dist; } else second=std::min(second,dist);
            if(k==focus) distFocus=dist;
            if(people[k].ready<=dt+1) v-=(armed?1.55:2.65)*std::max(0.,(armed?2.55:4.65)-dist);
            if(n==2 && armed && k==focus && obs->d[k].st==D_GROUND && dist<8.0) {
                Vec item=pos(obs->d[k]);
                double enemyWalk=(en-item).len()/1000.;
                double myWalk=(q-item).len()/1000.;
                double open=!wall(q,item,now+dt) && !wall(q,en,now+dt)?1.:0.35;
                double guard=sat((enemyWalk-1.2)/2.6)*sat((7.-enemyWalk)/2.);
                v+=2.3*open*guard*sat((enemyWalk+0.6-myWalk)/2.2);
            }
            if(people[k].ready>dt-1 && dist<5.15) {
                Vec dir=q-en;
                double danger=pitBehind(q,dir,now+dt);
                double nearKick=sat((5.15-dist)/2.9);
                double cost=n==2?3.1+7.3*late:2.4+5.8*late;
                v-=cost*danger*nearKick;
                if(!armed && dist<4.6) v+=(1.7+2.3*late)*pitBehind(en,dir*(-1),now+dt)*nearKick;
            }
        }
        if(focus>=0) {
            double range=people[focus].ready<dt+3?4.0:2.6-1.2*pressure;
            if(armed) v-=(enemies>1?0.67+0.95*pressure:1.38+2.35*pressure)*std::max(0.,distFocus-range);
            if(!armed && obs->my_dart().st!=D_GROUND && obs->my_dart().st!=D_RISE)
                v-=0.38*std::max(0.,distFocus-6.0);
        }
        if(enemies>1) v-=1.55*std::max(0.,5.8-second);
        if(cell==C_GRASS && near>c->see_r/1000.) {
            v+=armed?1.7:0.55;
            if(obs->me().expose<=dt && armed) v+=0.8;
        }
        const Dart& d=obs->my_dart();
        if(!picked && (d.st==D_GROUND || d.st==D_RISE)) {
            double dist=(pos(d)-q).len()/1000.;
            v-=recovery*1.42*std::min(6.0,std::max(0.,dist-c->pick_r/1000.));
        }
        return v;
    }

    struct Path {
        array<Vec,HORIZON+1> p{};
        array<int,HORIZON+1> st{};
        double terrainCost=0;
        int pickup=99;
    };
    Path routePath(const Route& r) const {
        Path path;
        Body b(obs->me());
        bool hand=obs->my_dart().st==D_HAND;
        if(b.st==S_RECALL && r.action!=A_RECALL && (r.move.sq()>0 || r.action)) { b.st=S_FREE; b.timer=0; }
        begin(b,r.action,r.aim,hand);
        Vec move=r.move;
        path.p[0]=here; path.st[0]=b.st;
        for(int j=0;j<HORIZON;++j) {
            if(r.turn==j) move=r.after;
            if(r.follow==j) begin(b,A_MELEE,{1,0},hand);
            Body old=b;
            if(!advance(b,move,now+j)) {
                bool locked=(old.st!=S_FREE && old.st!=S_THROW && old.st!=S_THROWN);
                if(j==0 || locked) path.terrainCost=std::max(path.terrainCost,280.0-4*j);
                else path.terrainCost=std::max(path.terrainCost, std::max(0.,(6.0-j)*0.73));
                b=old; move={};
                if(!advance(b,move,now+j)) { b.x=old.x; b.y=old.y; b.vx=b.vy=0; }
            }
            path.p[j+1]=b.point(); path.st[j+1]=b.st;
            if(obs->my_dart().st==D_GROUND && path.pickup>j && (b.point()-pos(obs->my_dart())).sq()<=c->pick_r*c->pick_r)
                path.pickup=j;
        }
        return path;
    }
    double meleeValue(const Path& p,Vec aim,int hit,bool armed) const {
        if(hit<1 || hit>HORIZON) return 0;
        Vec self=p.p[hit];
        double result=0;
        for(int k=0;k<n;++k) {
            const Person& e=people[k];
            if(!e.active || e.dist>7500) continue;
            double score=0;
            for(int m=0;m<MODES;++m) {
                const Body& b=e.model[m].b[hit];
                Vec delta=b.point()-self;
                double d=delta.len();
                double reach=armed?c->slash_reach:c->kick_reach;
                if(d>reach+270 || (!armed && kickProtected(e.model[m].b[hit-1]))) continue;
                if(d>c->body_r && delta.dot(aim)<d*(armed?c->slash_cos:c->kick_cos)/1000.) continue;
                if(wall(self,b.point(),now+hit-1)) continue;
                double late=sat((now-c->col_start+10)/90.);
                double strength=armed?32.0+13.0*pressure:12.2+5.0*late;
                if(!armed) {
                    strength+=(15+6*late)*pitBehind(b.point(),delta,now+hit);
                    if(b.st==S_DASH || b.st==S_RECALL || b.st==S_SLASHED || b.st==S_KICKED) strength+=2.2;
                }
                score+=strength*sat((reach+220-d)/440)*e.model[m].w;
            }
            result+=score*(e.enemy?e.confidence:-1.8);
        }
        return result;
    }
    Vec meleeAim(const Path& p,int hit) const {
        if(focus<0) return {1,0};
        Vec sum{}; double best=-1;
        for(int k=0;k<n;++k) if(people[k].active && people[k].enemy) {
            Vec v{}; double w=0;
            for(const Model& m:people[k].model) {
                Vec d=m.b[hit].point()-p.p[hit];
                double factor=m.w*sat((c->slash_reach+750-d.len())/800);
                v=v+d.unit()*factor; w+=factor;
            }
            w*=people[k].confidence;
            if(w>best) { best=w; sum=v; }
        }
        Vec aim=sum.unit();
        return aim.sq()>0.5?aim:(prediction(focus,0).point()-here).unit();
    }
    double evaluate(Route r,const Shot& shot) const {
        Path path=routePath(r);
        double value=-path.terrainCost;
        value+=0.20*positionValue(path.p[3],3,path.pickup<3)+0.40*positionValue(path.p[7],7,path.pickup<7)
            +0.40*positionValue(path.p[HORIZON],HORIZON,path.pickup<HORIZON);
        bool armed=obs->my_dart().st==D_HAND;
        if(path.pickup<99 && r.action!=A_RECALL) value+=4.3-0.19*path.pickup;
        bool strike=r.action==A_MELEE || r.follow>=0;
        bool slash=strike && armed;
        int hit=(armed?int(c->slash_pre):int(c->kick_pre))+std::max(0,r.follow);
        Vec strikeAim=r.follow>=0?meleeAim(path,hit):r.aim;
        if(r.parry>=0) strikeAim=(threats[r.parry].s[hit-1].a-path.p[hit]).unit();
        double melee=0;
        if(strike) {
            melee=meleeValue(path,strikeAim,hit,armed);
            double discount=1/(1+0.085*std::max(0,r.follow));
            value+=discount*melee-(armed?4.1:3.7);
        }
        if(r.action==A_THROW) {
            double need=n==2?0.29:enemies>1?0.235:0.27;
            if(shot.target>=0) {
                const Person& target=people[shot.target];
                if(target.ready>4) need-=n==2?0.083:0.065;
                else need+=0.20*sat((target.dist-3700)/2200);
                if(target.hand && learned[shot.target].parries) need+=0.13*sat((target.dist-3400)/1750.);
                need-=0.075*target.occupied;
                if(target.observed.st!=S_STUN) need+=0.12*sat((now-c->col_start)/90.);
                if(shot.target==focus && target.observed.st!=S_STUN)
                    need+=0.15*pressure*sat((target.dist-2100)/1900);
            }
            value+=24*(shot.quality-(n==2?1.32:1.28)*need);
        }
        if(r.action==A_DASH) {
            value-=1.85-1.1*pressure;
            if(focus>=0 && people[focus].ready<7 && nearest<7900 && !hiddenFrom(focus,now)) value-=4.8;
        }
        if(r.action==A_RECALL) {
            double dist=(pos(obs->my_dart())-here).len()/1000.;
            value+=std::min(6.4,1.2+0.85*dist)+1.6*(1-recovery);
            if(obs->me().st==S_RECALL) value+=(c->recall_pre-obs->me().timer)*0.55;
            if(focus>=0 && people[focus].hand && nearest<6500 && !wall(here,prediction(focus,0).point(),now))
                value-=1.5;
        }
        array<Line,HORIZON> own{};
        {
            Dart d=obs->my_dart();
            int start=0;
            if(r.action==A_THROW || obs->me().st==S_THROW) {
                start=int(r.action==A_THROW?c->throw_pre:obs->me().timer);
                d.x=ir(path.p[start].x); d.y=ir(path.p[start].y);
                d.st=D_OUT; d.left=c->range; d.age=0;
                Vec aim=r.action==A_THROW?r.aim:vec(obs->me().ax,obs->me().ay)*0.001;
                d.vx=ir(aim.x*1000); d.vy=ir(aim.y*1000);
            } else if(r.action==A_RECALL) {
                start=int((obs->me().st==S_RECALL?obs->me().timer:c->recall_pre)-1);
                d.st=D_CALL; d.age=0;
            }
            array<double,MAXP> returnHit{};
            for(int j=start;j<HORIZON && dart_flying(d.st);++j) {
                bool back=d.st==D_BACK || d.st==D_CALL;
                own[j]=fly(d,path.p[j+1],path.p[j],now+j);
                if(back) {
                    for(int k=0;k<n;++k) if(people[k].active) {
                        double hitProb=0;
                        for(int m: {0,1,2,3,4}) {
                            const Model& model=people[k].model[m];
                            double d2=segmentSq(own[j].a-model.b[j].point(),own[j].b-model.b[j+1].point());
                            if(d2<(dartRadius+320)*(dartRadius+320))
                                hitProb+=model.w*sat((dartRadius+320-std::sqrt(d2))/460);
                        }
                        returnHit[k]=std::max(returnHit[k],hitProb/(1+0.04*j));
                    }
                    if(d.st==D_HAND) value+=1.4*(1-j/double(HORIZON));
                }
            }
            for(int k=0;k<n;++k) value+=returnHit[k]*(people[k].enemy?12.0:-24.0);
        }
        array<array<double,HORIZON+1>,MAXP> defeated{};
        array<double,MAXP> interrupted{};
        if(strike || dart_flying(obs->my_dart().st) || r.action==A_THROW || r.action==A_RECALL) {
            for(int k=0;k<n;++k) {
                const Person& e=people[k];
                if(!e.active || !e.enemy || e.dist>c->range+2100) continue;
                for(const Model& m:e.model) {
                    double prev=0;
                    for(int j=0;j<HORIZON;++j) {
                        double chance=0;
                        if(own[j].on) {
                            double d2=segmentSq(own[j].a-m.b[j].point(),own[j].b-m.b[j+1].point());
                            if(d2<(dartRadius+110)*(dartRadius+110)) {
                                double react=(j<=c->delay || m.b[j].st==S_STUN)?0.92:0.55;
                                chance=react*sat((dartRadius+110-std::sqrt(d2))/270);
                            }
                        }
                        if(slash && j+1==hit) {
                            Vec d=m.b[hit].point()-path.p[hit];
                            double len=d.len();
                            if(len<c->slash_reach+170 && (len<c->body_r || d.dot(strikeAim)>=len*c->slash_cos/1000.) &&
                                !wall(path.p[hit],m.b[hit].point(),now+j))
                                chance=std::max(chance,0.98*sat((c->slash_reach+170-len)/320));
                        }
                        if(strike && !armed && j+1==hit && !kickProtected(m.b[j])) {
                            Vec d=m.b[hit].point()-path.p[hit];
                            double len=d.len();
                            if(len<c->kick_reach+170 && (len<c->body_r || d.dot(strikeAim)>=len*c->kick_cos/1000.) &&
                                !wall(path.p[hit],m.b[hit].point(),now+j))
                                interrupted[k]+=m.w*sat((c->kick_reach+170-len)/320);
                        }
                        prev=std::max(prev,chance);
                        defeated[k][j+1]+=m.w*prev;
                    }
                }
            }
        }
        double speculative=0;
        array<double,MAXP> maxKnown{},meanKnown{},blockReward{};
        for(const Threat& h:threats) {
            double worst=0;
            for(int j=0;j<HORIZON;++j) {
                const Line& line=h.s[j];
                if(!line.on) continue;
                if(slash && j+1==hit && c->block) {
                    Vec delta=line.a-path.p[j+1];
                    double d=delta.len();
                    if(d<=c->slash_reach && delta.dot(strikeAim)>=d*c->block_cos/1000. && !wall(line.a,path.p[j+1],now+j)) {
                        if(h.known) {
                            double retrieve=people[h.owner].active?(prediction(h.owner,j).point()-line.a).len():0.;
                            double reward=(9.5+8.9*sat((retrieve-900)/3500))/(1+0.095*std::max(0,r.follow));
                            blockReward[h.owner]+=reward*h.weight;
                        }
                        break;
                    }
                }
                bool clash=c->clash && own[j].on && (own[j].a-line.a).sq()>4*c->dart_r*c->dart_r &&
                    segmentSq(own[j].a-line.a,own[j].b-line.b)<=4*c->dart_r*c->dart_r;
                double d2=segmentSq(line.a-path.p[j],line.b-path.p[j+1]);
                if(clash) {
                    if((line.a-path.p[j]).len()>dartRadius+c->dart_v*0.72) break;
                }
                double pad=h.known?(h.returning?620:300):430;
                if(d2<(dartRadius+pad)*(dartRadius+pad)) {
                    double d=std::sqrt(d2);
                    double risk;
                    if(h.known) {
                        risk=d<=dartRadius ? 1+0.30*sat((dartRadius-d)/350) : 0.65*sat((dartRadius+pad-d)/pad);
                        risk*=118./(1+0.15*j);
                    } else {
                        int freeTicks=0;
                        for(int u=std::max(0,h.signal);u<=j;++u)
                            if(path.st[u]==S_FREE || path.st[u]==S_RECALL) ++freeTicks;
                        double reaction=freeTicks<=1?1.:freeTicks==2?0.85:freeTicks==3?0.54:0.31;
                        risk=(enemies>1?48.:46.)*reaction*sat((dartRadius+pad-d)/(pad+250))/(1+0.055*j);
                    }
                    if(enemies==1) risk*=1-0.92*defeated[h.owner][j];
                    else if(!h.known) risk*=1-0.8*defeated[h.owner][std::clamp(h.signal-int(c->delay)-1,0,HORIZON)];
                    if(!h.known && h.signal-c->delay-1>=hit) risk*=1-0.96*interrupted[h.owner];
                    worst=std::max(worst,risk);
                }
                if(clash) break;
            }
            if(h.known) { maxKnown[h.owner]=std::max(maxKnown[h.owner],worst); meanKnown[h.owner]+=h.weight*worst; }
            else speculative+=h.weight*worst;
        }
        for(int k=0;k<n;++k) value+=blockReward[k]-0.48*maxKnown[k]-0.52*meanKnown[k];
        value-=speculative;
        array<double,MAXP> rushRisk{};
        for(const Rush& x:rushes) {
            Vec d=path.p[x.time+1]-x.center;
            if(d.sq()>(c->slash_reach+450)*(c->slash_reach+450)) continue;
            double len=d.len();
            double cone=x.aim.dot(d)/std::max(1.,len);
            double aimFactor=0.35+0.65*sat((cone+0.15)/0.65);
            double risk=sat((c->slash_reach+420-len)/830)*aimFactor/(1+0.09*x.time);
            bool blade=people[x.owner].ready<=x.time;
            if(!blade) {
                bool lethal=pitBehind(path.p[x.time+1],d,now+x.time+1);
                risk*=lethal?1.65:people[x.owner].ready<x.time+c->kick_stun?1.05:0.55;
            }
            risk*=1-0.9*defeated[x.owner][x.time];
            if(x.time>=hit) risk*=1-0.94*interrupted[x.owner];
            if(!blade && (r.action==A_RECALL || path.st[x.time]==S_RECALL)) risk*=1.55;
            if(slash && hit<=x.time+1 && hit>=x.time-2) {
                int ahead=x.time+1-hit;
                double slide=ahead==0?0:ahead==1?c->dash_v-2*c->acc:ahead==2?2*c->dash_v-3*c->acc:3*c->dash_v-3*c->acc;
                Vec counter=x.center-x.heading*std::max(0.,slide)-path.p[hit];
                double l=counter.len();
                if(counter.dot(strikeAim)>=l*c->slash_cos/1000. && l<c->slash_reach) risk*=blade&&ahead==0?0.58:0.13;
            }
            rushRisk[x.owner]=std::max(rushRisk[x.owner],risk*x.weight);
        }
        for(int k=0;k<n;++k) value-=rushRisk[k]*25.;
        for(int k=0;k<n;++k) {
            const Person& e=people[k];
            if(!e.active || !e.enemy || e.dist>8000) continue;
            double risk=0;
            for(int m: {0,1,2}) {
                const Model& model=e.model[m];
                double worst=0;
                for(int j=1;j<=HORIZON;++j) {
                    const Body& opponent=model.b[j];
                    if(opponent.st==S_STUN || opponent.st==S_SLASHED || opponent.st==S_KICKED) continue;
                    bool blade=e.ready<=j-int(c->slash_pre);
                    Vec d=path.p[j]-opponent.point();
                    double d2=d.sq(); double reach=c->slash_reach;
                    if(d2>(reach+550)*(reach+550)) continue;
                    if(wall(path.p[j],opponent.point(),now+j-1)) continue;
                    double strength=blade?29.:10.;
                    if(!blade) {
                        if(pitBehind(path.p[j],d,now+j)) strength=31.;
                        else if(e.ready<j+c->kick_stun) strength=22.;
                    }
                    double danger=sat((reach+550-std::sqrt(d2))/720)*strength/(1+0.09*j);
                    if(strike && j>=hit) {
                        Vec target=model.b[hit].point()-path.p[hit];
                        double l=target.len();
                        if(l<reach+150 && strikeAim.dot(target)>=0.48*l) {
                            danger*=1-0.86*sat((reach+150-l)/340);
                        }
                    }
                    if(r.action==A_THROW && j>=c->throw_pre+1) {
                        bool connected=false;
                        for(int i=int(c->throw_pre);i<j;++i) if(own[i].on &&
                            segmentSq(own[i].a-model.b[i].point(),own[i].b-model.b[i+1].point())<dartRadius*dartRadius) { connected=true; break; }
                        if(connected) danger*=0.22;
                    }
                    danger*=1-0.90*defeated[k][j-1];
                    if(j>hit) danger*=1-0.95*interrupted[k];
                    worst=std::max(worst,danger);
                }
                risk+=(m==0?0.46:m==1?0.25:0.29)*worst;
            }
            value-=risk*e.confidence;
        }
        if(focus>=0 && people[focus].ready<4 && nearest<7300 && !hiddenFrom(focus,now)) {
            Vec radial=(prediction(focus,0).point()-here).unit();
            value+=2.2*std::abs((path.p[4]-here).dot(radial.left()))/1000;
        }
        if(r.move.sq()>0) value+=0.08*r.move.dot(previousMove);
        if(r.turn>=0) value-=0.14;
        return value;
    }
    Action decide(const Obs& o) {
        available=0; wallSlides=0; obs=&o; now=int(o.t); lag=std::min(now,int(c->delay)); seat=o.seat;
        here=pos(o.me()); history[now%HIST].me=o.me(); history[now%HIST].dart=o.my_dart();
        Action result;
        if(!o.me().alive) return result;
        const auto started=std::chrono::steady_clock::now();
        const i64 cpuStart=thread_cpu_100ns();
        trackPeople();
        contactObservation();
        threats.clear(); rushes.clear();
        for(int k=0;k<n;++k) if(k!=seat) {
            bool multi=people[k].active && (obs->d[k].st==D_BACK || obs->d[k].st==D_CALL || obs->d[k].st==D_RISE
                || (obs->d[k].st==D_OUT && obs->d[k].left<4000));
            if(multi) {
                knownDart(k,0,0.37); knownDart(k,1,0.20); knownDart(k,2,0.16);
                knownDart(k,3,0.095); knownDart(k,4,0.095); knownDart(k,5,0.08);
            } else knownDart(k,0,1);
            if(people[k].active) { imagined(k); prepareRush(k); crossfire(k); }
        }
        recovery=1;
        if(o.my_dart().st==D_GROUND || o.my_dart().st==D_RISE) {
            Vec item=pos(o.my_dart()); double myDist=(item-here).len();
            recovery=1-0.64*sat((myDist-1900)/3200);
            for(int k=0;k<n;++k) if(people[k].active && people[k].enemy && people[k].ready<7) {
                double enDist=(item-prediction(k,1).point()).len();
                if(enDist<myDist+500 && enDist<3300) recovery*=0.45;
            }
            if(pit(item,now+3)) recovery*=0.62;
        }
        updateStrategy();
        pressure=0;
        if(focus>=0 && o.my_dart().st==D_HAND) {
            const Person& target=people[focus];
            pressure=sat((target.ready-3)/9.)*target.confidence;
            for(int k=0;k<n;++k) if(k!=focus && people[k].active && people[k].enemy && people[k].ready<7 &&
                people[k].dist<5900) pressure*=0.39;
        }
        bool armed=o.my_dart().st==D_HAND;
        bool free=o.me().st==S_FREE || o.me().st==S_RECALL;
        bool cancel=c->dash_slash && o.me().st==S_DASH && o.me().timer>c->dash_post && o.me().timer<=c->dash_t+c->dash_post;
        bool canMove=free || o.me().st==S_THROW || o.me().st==S_THROWN;
        if(!canMove && !cancel) { history[now%HIST].action=result; return result; }
        Route best;
        Shot shot;
        if(armed && free && focus>=0 && nearest<c->range+3500) {
            flight[0]=0;
            for(int j=0;j<FUTURE;++j) {
                i64 speed=j<c->throw_pre ? 0 : imax(c->dart_vmin,c->dart_v-(j-c->throw_pre)*c->dart_dec);
                flight[j+1]=std::min(double(c->range),flight[j]+speed);
            }
            for(int k=0;k<n;++k) if(people[k].active && people[k].dist<c->range+3500) prepareEvasion(k);
            shot=aimShot(here+vel(o.me())*(c->throw_move*0.01*c->throw_pre));
        }
        array<Route,5> beam{};
        int evaluated=0;
        bool budgetSpent=false;
        auto consider=[&](Vec move,int action=A_NONE,Vec aim=Vec{},int follow=-1,int parry=-1,int turn=-1,Vec after=Vec{}) {
            if(budgetSpent) return;
            if(++evaluated%12==0 && cpuStart>=0) {
                i64 used=thread_cpu_100ns()-cpuStart;
                // Some systems report thread time in coarse ticks. A single thread cannot
                // spend six milliseconds of CPU in less than five milliseconds of real time.
                if(used>=46000 && std::chrono::steady_clock::now()-started>=std::chrono::milliseconds(4)) {
                    budgetSpent=true; return;
                }
            }
            Route r{move,aim,action};
            r.follow=follow; r.parry=parry; r.turn=turn; r.after=after;
            r.value=evaluate(r,shot);
            if(r.value>best.value) best=r;
            if(turn<0 && follow<0 && (action==A_NONE || action==A_THROW)) {
                for(int j=0;j<(int)beam.size();++j) {
                    if(beam[j].value>=r.value) continue;
                    for(int u=int(beam.size())-1;u>j;--u) beam[u]=beam[u-1];
                    beam[j]=r; break;
                }
            }
        };
        vector<Vec> dirs;
        dirs.reserve(40); dirs.push_back({});
        int stride=n>4?4:2;
        for(int i=0;i<32;i+=stride) dirs.push_back(compass[i]);
        if(focus>=0) {
            Vec toward=(prediction(focus,2).point()-here).unit();
            dirs.push_back(toward); dirs.push_back(toward.left()); dirs.push_back(toward.left()*(-1));
            if(pressure>0.2) {
                dirs.push_back((prediction(focus,6,8).point()-here).unit());
                dirs.push_back((prediction(focus,7,2).point()-here).unit());
            }
        }
        dirs.push_back((home-here).unit());
        if(o.my_dart().st==D_GROUND) dirs.push_back((pos(o.my_dart())-here).unit());
        if(canMove && n<=4 && (flank>0.18 || (now>=c->col_start && land(now).wallNear[land(now).index(here)] &&
            land(now).room[land(now).index(here)]<600))) {
            for(int j=0;j<32;j+=4) {
                Vec d=compass[j]*0.52;
                consider(d);
                if(shot.target>=0) consider(d,A_THROW,shot.dir);
            }
        }
        for(size_t i=0;i<dirs.size();++i) {
            Vec d=dirs[i];
            if(canMove || !i || (cancel && i%2==0)) consider(d);
            if(free && focus>=0 && nearest<(armed?4700:3200) && n<=4 && i) {
                for(int delay: {2,4,6}) {
                    Vec at=here+d*(c->run_v*delay);
                    int impact=delay+int(armed?c->slash_pre:c->kick_pre);
                    if((at-prediction(focus,impact).point()).sq()<2200*2200) consider(d,A_NONE,{},delay);
                }
            }
            if(armed && free && c->block) {
                int slot=-1,frame=-1; double priority=-1;
                for(int u=0;u<(int)threats.size();++u) {
                    const Threat& h=threats[u];
                    if(!h.known || h.weight<0.30) continue;
                    for(int wait=1;wait<=6;++wait) {
                        int j=wait+int(c->slash_pre)-1;
                        if(j>=HORIZON || !h.s[j].on) continue;
                        Vec intercept=here+d*(wait*c->run_v);
                        double dist=(h.s[j].a-intercept).len();
                        if(dist>c->slash_reach+120 || dist<dartRadius-260) continue;
                        double score=1.0-std::abs(dist-0.78*c->slash_reach)/c->slash_reach-0.06*wait;
                        if(score>priority) { priority=score; slot=u; frame=wait; }
                    }
                }
                if(slot>=0) consider(d,A_NONE,{},frame,slot);
            }
            if(shot.target>=0 && (i<=1 || n<=4 || i%2==0)) consider(d,A_THROW,shot.dir);
            if(free && !o.me().cd && i) {
                consider(d,A_DASH,d);
                if(c->dash_slash && focus>=0 && nearest<6600 && (armed || people[focus].ready>2 || now>=c->col_start)) {
                    for(int moved=1;moved<c->dash_t;++moved) {
                        int follow=int(c->dash_pre)+moved;
                        Vec expected=here+d*((moved+1)*c->dash_v);
                        if((prediction(focus,follow).point()-expected).sq()<2700*2700)
                            consider(d,A_DASH,d,follow);
                    }
                }
            }
        }
        if((free||cancel) && (nearest<5000 || !threats.empty())) {
            Route r{{},{1,0},A_MELEE};
            Path p=routePath(r);
            int hit=int(armed?c->slash_pre:c->kick_pre);
            if(focus>=0) consider({},A_MELEE,meleeAim(p,hit));
            if(armed && c->block && hit>=1 && hit<=HORIZON) for(const Threat& h:threats)
                if(h.known && h.s[hit-1].on) consider({},A_MELEE,(h.s[hit-1].a-p.p[hit]).unit());
        }
        if(cancel && focus>=0 && nearest<6600) {
            int remaining=int(o.me().timer-c->dash_post);
            for(int delay=1;delay<remaining;++delay) consider({},A_NONE,{},delay);
        }
        if(!budgetSpent && canMove && n<=4 && nearest<9400) {
            auto shortlist=beam;
            for(const Route& r:shortlist) if(r.value>-1e15 && r.value>best.value-18) {
                for(int u=0;u<32;u+=4) consider(r.move,r.action,r.aim,-1,-1,4,compass[u]);
            }
        }
        if(free && c->recall && (o.my_dart().st==D_GROUND || o.my_dart().st==D_RISE)) {
            consider({},A_RECALL);
            if(o.me().st==S_RECALL && o.me().timer<HORIZON-2)
                for(int i=0;i<32;i+=4) consider(compass[i],A_RECALL);
        }
        if(best.action==A_THROW && !budgetSpent) {
            Vec release=routePath(best).p[c->throw_pre];
            Shot corrected=aimShot(release);
            if(corrected.target>=0) best.aim=corrected.dir;
        }
        if(best.action!=A_RECALL) { result.mx=ir(best.move.x*1000); result.my=ir(best.move.y*1000); }
        result.ax=ir(best.aim.x*1000); result.ay=ir(best.aim.y*1000); result.act=best.action;
        for(const Route& route:beam) {
            if(available==int(alternatives.size()) || route.value<-1e10) break;
            alternatives[available++]=route;
        }
        previousMove=best.move;
        history[now%HIST].action=result;
        return result;
    }
};
}




#include "dart.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

using namespace dart;

namespace foldback {
// Shared by the training referee and the submitted bot's local simulations.
namespace leaf {
using Row = std::array<float,44>;
inline float unit(double value) { return float(std::clamp(value, -1., 1.)); }
inline Row describe(const dart::Game& g, int us) {
    using namespace dart;
    Row row{};
    int i=0;
    const auto& m=g.M();
    const auto& a=g.p[us];
    const auto& b=g.p[1-us];
    double dx=b.x-a.x, dy=b.y-a.y, gap=std::max(1.,std::hypot(dx,dy));
    dx/=gap; dy/=gap;
    row[i++]=unit(gap/12000.);
    row[i++]=unit((g.t-g.cf.col_start)/180.);
    for(int seat:{us,1-us}) {
        const auto& p=g.p[seat];
        const auto& e=g.p[1-seat];
        const auto& d=g.d[seat];
        double sign=seat==us?1.:-1.;
        row[i++]=unit(sign*(p.vx*dx+p.vy*dy)/500.);
        row[i++]=unit(std::abs(p.vx*dy-p.vy*dx)/500.);
        row[i++]=unit(p.cd/25.);
        row[i++]=unit(p.timer/12.);
        row[i++]=p.st==S_DASH;
        row[i++]=p.st==S_STUN;
        row[i++]=p.st==S_FREE;
        row[i++]=p.st==S_THROW || p.st==S_SLASH || p.st==S_KICK;
        row[i++]=p.st==S_RECALL;
        row[i++]=g.in_grass(seat) && p.expose==0;
        row[i++]=d.st==D_HAND;
        row[i++]=d.st==D_GROUND;
        row[i++]=d.st==D_OUT;
        row[i++]=d.st==D_BACK || d.st==D_CALL;
        row[i++]=unit(std::hypot(d.x-p.x,d.y-p.y)/9500.);
        row[i++]=unit(std::hypot(d.x-e.x,d.y-e.y)/9500.);
        row[i++]=unit(std::hypot(p.x-m.width()*.5,p.y-m.height()*.5)/12000.);
        const int fall=int(wave_fall_step(g.cf,m.wave(cell_index(p.x),cell_index(p.y))));
        row[i++]=fall<0?1.f:unit((fall-g.t)/80.);
        // Room behind the player determines whether a close kick can force a fall.
        for(double step:{650.,1400.}) {
            auto cell=cell_of_point(g.cf,m,p.x-std::lround(sign*dx*step),
                                          p.y-std::lround(sign*dy*step),g.t+4);
            row[i++]=cell==C_PIT ? -1.f : (cell==C_WALL ? 0.f:1.f);
        }
        const double vx=d.vx, vy=d.vy, ex=e.x-d.x, ey=e.y-d.y;
        double time=std::clamp((vx*ex+vy*ey)/(1.+vx*vx+vy*vy),0.,6.);
        row[i++]=dart_flying(d.st)?unit(1.-std::hypot(ex-time*vx,ey-time*vy)/3200.):0.f;
    }
    return row;
}
}
namespace result {
static constexpr float W[]={-0.30260885f,-0.23038889f,-0.08059852f,-0.01469617f,-0.44451213f,0.21602944f,-0.36751142f,0.29090613f,-0.40426135f,0.05798661f,0.07325574f,0.12626962f,0.26801625f,-0.39006928f,-0.14877729f,-0.75723583f,0.28424105f,-0.41793004f,0.23585853f,-0.18389224f,0.34412640f,-0.63668960f,0.09904207f,-0.20570704f,0.05328924f,0.02118246f,0.18387343f,0.13203809f,-0.37573636f,-0.15385766f,-0.34342110f,0.13215728f,-0.02696861f,-0.22805157f,-0.15936083f,-0.29587367f,0.24780674f,-0.30882478f,-0.07415256f,-0.02357321f,-0.12223212f,-0.11731967f,0.19403090f,0.34256238f,-0.10403581f,-0.32719794f,-0.08660952f,-0.08344177f,0.07762399f,0.05826079f,0.21099396f,-0.06658754f,-0.08375766f,-0.29457060f,-0.06390046f,-0.12585557f,0.05501818f,0.13997971f,-0.09667697f,0.12411142f,-0.00094589f,0.05601310f,0.06180838f,-0.15355499f,-0.10876253f,0.14389676f,0.12052064f,0.28210062f,-0.31527433f,0.37365663f,0.11195475f,0.41124639f,-0.20285542f,0.04282848f,0.09925827f,-0.25125724f,0.18018964f,-0.43767646f,0.27484038f,0.04483057f,-0.63842511f,-0.27969974f,0.22998857f,-0.05356111f,-0.31486583f,0.24950299f,-0.08649484f,0.40120950f,-0.05647851f,0.21877794f,0.36833206f,-0.29168200f,-0.02234401f,0.09768843f,-0.21573438f,-0.33412623f,0.29877847f,0.10371553f,-0.03873555f,-0.21091367f,-0.02756945f,-0.29699963f,-0.09466123f,-0.27441666f,-0.13539453f,0.09872369f,-0.32088768f,0.15484475f,-0.14778440f,0.11746267f,-0.29346254f,-0.16529514f,0.13142179f,0.16210373f,-0.00558069f,0.14797011f,-0.10808738f,-0.19708063f,0.09983257f,-0.38172841f,0.32647514f,0.12028616f,-0.03839488f,0.18275933f,-0.13922541f,0.01432127f,0.25411043f,0.53858835f,-0.32535672f,-0.26282784f,0.44582629f,0.42231083f,-0.30144337f,0.34914514f,-0.07470504f,-0.09041268f,-0.17738326f,0.14645150f,0.04959647f,-0.13777319f,0.38766477f,0.21042402f,-0.15528265f,0.29317713f,-0.30009538f,0.05483574f,-0.29461315f,-0.07747923f,0.34239110f,0.07493541f,-0.27777818f,-0.18347599f,-0.05659501f,0.20115779f,0.38076806f,-0.07196856f,0.25376731f,0.02123495f,0.39522734f,-0.09840123f,-0.11826412f,-0.47204012f,-0.33676109f,-0.05085482f,-0.21943966f,-0.06800878f,-0.02654387f,0.01367960f,0.18394475f,0.52556050f,-0.12406719f,0.14922176f,-0.09531493f,-0.18944703f,-0.29663509f,-0.29841617f,-0.09274867f,-0.22051468f,-0.17982487f,0.08909477f,0.25261417f,-0.01160536f,-0.08667039f,0.40420052f,-0.00665416f,0.47986743f,0.21312171f,-0.21731164f,0.06008334f,0.32187825f,-0.06331748f,-0.11885019f,0.05682944f,-0.14829805f,-0.31607527f,0.07412143f,0.11309853f,0.27582768f,0.19923228f,0.23913251f,-0.30390128f,0.11952452f,0.21242110f,0.40550885f,-0.26852152f,-0.26567012f,-0.19336952f,0.22206272f,-0.18037222f,-0.07184509f,0.15855666f,0.09739301f,0.07523328f,0.12135238f,-0.09352697f,-0.14087552f,-0.13386165f,0.10765052f,0.21981385f,0.39145786f,-0.13780078f,0.01855863f,0.21993878f,-0.01977320f,-0.29225677f,-0.38187256f,-0.65937495f,-0.08684048f,-0.28027308f,0.07157969f,-0.13999672f,0.15997197f,0.67159694f,0.30142140f,-0.14143975f,-0.32614115f,-0.24226749f,-0.02026012f,0.06567515f,0.27413815f,0.05393934f,-0.28087828f,-0.54056925f,0.32320982f,-0.79083890f,0.92101145f,0.14705054f,-0.00985733f,-0.18849640f,0.14378354f,0.07339315f,0.13331763f,0.31122172f,0.11310265f,-0.16278598f,-0.20189619f,0.19009954f,-0.82141405f,-0.36092260f,0.05256818f,-0.53329003f,-0.00555920f,0.21771421f,0.14505398f,-0.37423533f,0.27486414f,0.01173661f,0.10514998f,0.01087511f,-0.10816563f,0.16135386f,0.08717421f,-0.25317815f,0.03901544f,-0.08115582f,0.00426458f,0.13999540f,0.18796527f,-0.24756451f,-0.04665728f,-0.38538823f,-0.14610982f,-0.18247853f,0.17001316f,-0.24943459f,-0.00180773f,0.00660787f,0.09615946f,0.15743817f,-0.49856913f,-0.18898088f,-0.27609986f,0.12758404f,0.08313630f,0.33364519f,-0.04183491f,-0.21270983f,-0.30379060f,-0.20959422f,-0.31978819f,-0.17083012f,-0.06789905f,0.12340126f,-0.30981198f,-0.01677103f,0.00852230f,0.04598500f,-0.11749446f,-0.30626380f,-0.36969218f,0.12831350f,0.03617662f,-0.00667769f,-0.19159354f,0.17813277f,0.07397619f,0.05442022f,0.27221242f,-0.11229594f,-0.08193155f,0.28369558f,-0.20205551f,0.07417481f,0.15407781f,-0.12957139f,-0.15631844f,0.47739947f,-0.05853896f,-0.35912812f,-0.24261312f,0.25492090f,-0.32463732f,-0.25932598f,-0.02225562f,0.03709139f,0.03634553f,0.16339459f,0.32043335f,-0.24794267f,-0.27244088f,-0.07376451f,0.50417072f,0.21593320f,-0.01662142f,-0.00296402f,0.52889848f,-0.13719575f,0.26832935f,-0.09901807f,0.20576800f,0.17368296f,-0.20042379f,-0.14656961f,0.01333888f,0.13718651f,-0.41846684f,0.13363497f,-0.17304164f,0.21737185f,0.03215367f,-0.15863536f,-0.27534610f,0.30152208f,0.19748156f,0.11577324f,0.03661459f,-0.31482446f,-0.24356297f,0.10177017f,-0.09580537f,-0.28640777f,-0.05917970f,-0.21646340f,0.27333468f,0.07436225f,0.20934372f,0.32830787f,-0.37434906f,-0.23394945f,-0.32420388f,0.06184067f,-0.13956632f,0.32514989f,0.09259764f,0.13461165f,0.13332790f,0.28635678f,-0.16136976f,0.10256319f,0.01578917f,0.24162641f,-0.04571209f,0.09734111f,-0.05984500f,-0.19111387f,-0.05234941f,-0.21428382f,0.05139251f,-0.08401626f,0.18233894f,-0.02144390f,0.13040303f,-0.06230002f,0.21930325f,0.19467804f,0.13317186f,-0.24615698f,0.16121945f,-0.02182426f,-0.04813841f,-0.07203317f,0.27977160f,-0.12132821f,-0.06037595f,-0.12680602f,0.05768960f,0.05258549f,0.03962526f,-0.20964561f,0.18975392f,-0.24287459f,0.01177887f,-0.11646248f,0.14879158f,0.31229821f,-0.03068066f,-0.23548321f,0.25299433f,-0.31393594f,-0.51212776f,-0.06949922f,-0.04056472f,0.10728533f,-0.06537011f,0.24154775f,0.01275511f,0.06398208f,0.04890211f,0.49057871f,0.34046507f,0.10013896f,0.31451565f,0.32839170f,-0.52080768f,-0.26992312f,0.13662811f,0.07579982f,-0.13654137f,0.01680083f,0.19284683f,-0.09772719f,0.13958538f,-0.10118597f,-0.01851847f,-0.00373144f,-0.08951952f,-0.24495341f,0.09456711f,-0.02890989f,0.05847241f,0.04236133f,-0.07431988f,0.09076899f,-0.03982414f,0.01007047f,-0.04606622f,0.09884265f,-0.01978286f,0.31695807f,0.07840835f,-0.32952988f,-0.08886532f,-0.26616716f,-0.09854188f,0.24538288f,-0.01557794f,0.40767366f,-0.06633051f,0.15725069f,0.07550891f,-0.12936422f,-0.02323544f,-0.02890030f,-0.03954189f,0.44742921f,0.14299838f,-0.22387077f,-0.27255210f,0.13034250f,0.10223562f,-0.02845269f,0.13225500f,-0.15553999f,0.06597409f,-0.21831042f,-0.07110465f,0.09172049f,-0.21115452f,-0.71455187f,-0.08462846f,-0.06332134f,-0.19443436f,-0.12853754f,-0.12893751f,0.36546746f,-0.04604822f,-0.12898622f,-0.01284457f,0.35692179f,0.17639014f,-0.01344128f,0.19598451f,-0.39276689f,-0.20316534f,-0.43548286f,0.14150536f,-0.34543589f,-0.07498556f,-1.17958045f,0.22351992f,-0.11626926f,0.31329080f,-0.23411526f,-0.18216285f,0.30144277f,-0.15873757f,0.02565750f,0.06228514f,0.03916105f,-0.64349824f,0.10153896f,0.04565757f,0.18127264f,0.21335885f,-0.36765075f,0.32277685f,0.00562646f,-0.59065592f,0.60045147f,0.18315601f,-0.31766209f,-0.16860804f,-0.00951903f,-0.18601294f,-0.11207688f,-0.38566831f,-0.25376865f,-0.05097278f,-0.16770944f,0.21029271f,-0.91889614f,0.02126470f,-0.11427253f,-0.18603227f,-0.08111267f,0.18114665f,0.43541792f,-0.01371472f,0.08403499f,-0.16044214f,0.29136524f,-0.26083598f,0.50599045f,0.06621294f,0.08045607f,-0.43860602f,0.01012738f,0.19654550f,0.00193895f,0.24573879f,0.22200428f,0.08526620f,-0.15510179f,-0.18852101f,-0.05384151f,0.14189532f,-0.01536551f,-0.34010229f,-0.29831201f,0.09483216f,0.08472372f,0.08117162f,0.17597133f,-0.12886536f,-0.12423805f,0.40074790f,-0.03966127f,-0.17732237f,-0.62342900f,0.02910102f,-0.43452480f,-0.12377328f,0.33911347f,0.30751771f,0.07231957f,0.12698838f,-0.10748878f,-0.26304558f,0.07131509f,-0.29668441f,-0.09115686f,0.28610465f,0.17174031f,-0.08445842f,0.05147488f,-0.19662042f,0.49804601f,0.18339945f,-0.16157578f,-0.18022294f,-0.00309380f,0.03080152f,-0.19851103f,-0.07176612f,-0.14915572f,0.14584154f,0.00054174f,-0.20900227f,0.06047304f,0.31971267f,0.02280805f,-0.01843025f,-0.11531600f,-0.23241635f,-0.32716641f,-0.04239837f,-0.20521866f,-0.05571690f,-0.14950463f,-0.10784460f,0.06423692f,-0.16803619f,0.33443129f,0.19491899f,-0.02520159f,0.02315733f,0.38839597f,0.07396888f,-0.10146771f,0.15773894f,0.03698242f,-0.35811338f,-0.11341911f,0.11667841f,0.07227460f,0.02548779f,-0.02647056f,0.12077600f,0.02676449f,0.29483217f,0.12067443f,0.05287993f,-0.15035577f,-0.17284481f,0.01375372f,0.09167188f,0.01370327f,-0.00524506f,0.07490450f,0.03015972f,-0.17201361f,-0.14364301f,-0.03749223f,0.37936261f,0.21842709f,0.10590780f,-0.08731117f,0.14606155f,-0.28960380f,0.27482715f,-0.14994945f,-0.00836064f,0.02925867f,-0.22452085f,0.00080950f,0.10432393f,0.30805945f,-0.06946985f,-0.00566094f,-0.17683226f,-0.03362769f,-0.16480780f,-0.06965094f,-0.00844569f,0.00368164f,0.00189263f,0.22079912f,0.02738862f,-0.12106147f,-0.15914072f,0.06455584f,0.03697951f,-0.10627742f,-0.46429843f,-0.10988729f,-0.13167705f,-0.01630622f,-0.13764803f,0.11176405f,-0.15001932f,0.05669329f,0.03497421f,-0.08666459f,0.16096322f,0.41602361f,0.03501813f,0.30078685f,0.03289806f,0.58094525f,-0.19838579f,0.84898067f,-0.03553686f,-0.11550136f,0.02494735f,0.21283555f,-0.78644985f,-0.59141469f,0.27412748f,-0.00875353f,-0.03424184f,-0.11457183f,0.85810810f,0.23208010f,-0.08103585f,-0.44622871f,0.12669593f,-0.10366264f,0.01872162f,0.45220998f,-0.00003248f,-0.41108623f,-0.15846661f,-0.27311188f,0.32241610f,-0.00544672f,0.09523235f,0.12509535f,-0.31887701f,0.55525339f,-0.04469786f,0.32207727f,0.00945764f,0.17668223f,0.15266795f,0.63110131f,-0.04179967f,0.09332080f,-0.07049906f,-0.16860485f,0.32440779f,-0.37553483f,-0.22478417f,0.23753396f,-0.12493246f,-0.17521851f,0.04261624f,0.20491686f,0.09247887f,-0.50591534f,0.07809784f,0.04496963f,0.03048283f,0.04055892f,0.19155882f,-0.39413163f,-0.33312997f,0.13888302f,0.36812845f,0.03466277f,-0.32238320f,-0.55176628f,0.13308223f,-0.27192634f,0.04506315f,-0.12044705f,0.04801906f,-0.15347517f,0.37071693f,-0.04555427f,-0.03338566f,0.12027157f,-0.24861769f,-0.09128848f,0.13270758f,-0.06154162f,-0.13961311f,-0.13125814f,-0.18353289f,0.06287061f,-0.27898815f,0.25716981f,-0.11490049f,0.00610897f,0.05991439f,0.05545422f,-0.15397786f,0.11096627f,0.00804783f,0.22010706f,-0.06166991f,0.18750791f,-0.55734676f,-0.46670660f,0.02674523f,0.15727611f,0.34339339f,-0.03745529f,-0.09934288f,0.13228799f,0.11982498f,0.09900358f,0.04019731f,-0.60178447f,0.16744882f,-0.18618082f,-0.25841680f,0.02685508f,0.24594481f,0.05184761f,-0.10252862f,-0.28262094f,-0.05727103f,0.56334275f,0.03870126f,0.08951868f,-0.27371013f,0.24420355f,-0.04518092f,0.18452832f,-0.20488465f,-0.73458183f,0.22625607f,0.21275352f,0.39187944f,0.18040502f,-0.12644976f,-0.07632761f,0.31769073f,-0.13032904f,-0.06817751f,-0.15731785f,-0.04414122f,0.38021064f,-0.29590821f,0.21945423f,0.13496028f,-0.18328318f,0.01802049f,0.03375927f,-0.06505290f,0.19976501f,-0.04790628f,0.05071266f,-0.23306879f,-0.14921349f,0.02771988f,-0.18507566f,0.09947428f,-0.16247521f,0.21457997f,-0.36974615f,-0.17616040f,0.22931130f,-0.40406922f,-0.00640430f,-0.30220044f,-0.55105174f,0.21218626f,0.19941278f,-0.31271768f,0.02820963f,-0.14509846f,-0.38895422f,0.08067403f,-0.36149660f,-0.08597150f,-0.11104245f,0.28373641f,-0.30295521f,-0.33988571f,-0.07589662f,0.08626062f,0.38714126f,0.21592061f,-0.09565342f,0.21823463f,0.03965413f,-0.02811079f,-0.12489914f,-0.11154357f,-0.08142194f,0.14928924f,-0.11731359f,-0.06437034f,0.03180144f,0.20819455f,-0.05339119f,0.01830206f,0.46869165f,-0.00337588f,0.09088603f,0.54715544f,0.51703149f,0.00566962f,-0.26229307f,-0.15394464f,0.02336082f,0.27504480f,0.30369285f,-0.14464819f,0.56572807f,0.01737775f,0.42603937f,0.69292557f,0.12090815f,-0.08437119f,-0.00272032f,0.01574239f,0.06037456f,-0.25110465f,0.24369144f,0.30805475f,-0.19173117f,0.16245836f,-0.39404544f,0.21650259f,0.87890536f,-0.16370656f,-0.23165646f,-0.32396823f,-0.01401948f,0.02539700f,0.10355432f,-0.23278016f,-0.01969794f,0.20092413f,0.06016762f,0.07832278f,0.05334442f,-0.02069552f,-0.05393457f,0.37387785f,0.04168268f,0.02794321f,0.07525923f,-0.06467730f,-0.20317808f,-0.00009521f,-0.04127146f,-0.07116153f,0.07521531f,-0.06021639f,-0.14239438f,0.10170310f,0.24578212f,0.01028659f,-0.08278766f,0.27458841f,0.12365919f,-0.01903767f,-0.07926266f,-0.11153371f,0.05351960f,-0.32825950f,0.10225071f,-0.11244965f,-0.50906861f,0.01377240f,0.42429864f,0.28922951f,0.03289923f,-0.23280652f,-0.00080142f,-0.43183267f,0.05914197f,0.16820276f,-0.62835473f,0.01546238f,-0.06660995f,-0.03941509f,0.14155132f,0.06347078f,-0.00748343f,-0.09853997f,-0.25622931f,-0.32803163f,0.07733083f,-0.13979453f,-0.16633257f,-0.06386685f,0.28237471f,0.00942315f,0.18858807f,-0.29895714f,-0.26513210f,-0.12084129f,0.15081970f,-0.08206519f,-0.13441908f,0.05435243f,-0.12217086f,0.05357797f,0.05901933f,-0.06703054f,0.07672021f,-0.20570868f,0.12667526f,0.52067018f,0.11155535f,0.03364234f,-0.44168612f,-0.10188410f,0.21836182f,0.00970426f,-0.85539389f,0.05791719f,-0.25183594f,0.13269791f,0.18130022f,-0.36105832f,0.09530213f,0.00997123f,-0.11240797f,0.06670106f,0.25358176f,-0.18655102f,-0.40623719f,0.01551528f,-0.03451658f,-0.07652314f,-0.16462646f,-0.11388053f,0.14865613f,-0.04264761f,-0.25305593f,0.00426803f,0.22716752f,-0.53674018f,-0.31410214f,0.25006562f,-0.01690516f,0.08320149f,-0.26939869f,-0.44886029f,-0.36554140f,-0.19278598f,-0.48017812f,0.01090056f,0.07934248f,-0.26859927f,0.00023875f,0.18292779f,-0.64712667f,0.04986697f,0.02657717f,0.18149397f,0.00731205f,-0.31867674f,-0.02520642f,-0.10024567f,-0.09845433f,0.09984032f,0.06122201f,-0.05310002f,0.37697893f,0.24523884f,-0.02996084f,-0.11553415f,0.00484107f,0.10356405f,-0.11209427f,0.13101687f,-0.09122517f,0.01386549f,-0.08979855f,-0.44365868f,-0.07604635f,0.06006453f,0.04829267f,0.14777318f,0.02805746f,-0.10427573f,-0.15321241f,0.16287048f,0.20708095f,-0.13672026f,-0.27933276f,-0.30966911f,0.03499183f,-0.26088905f,0.06413660f,-0.11471967f,0.00572224f,0.16010340f,0.02994571f,-0.11663947f,-0.28881371f,-0.03256526f,0.23631446f,0.22935085f,0.17491938f,-0.34387964f,0.01948051f,0.31805056f,0.27404538f,-0.07912721f,0.15331690f,0.43229708f,-0.29652554f,-0.33091393f,-0.07645365f,-0.02283476f,0.43096444f,0.14302802f,0.05511729f,0.03251753f,0.03205590f,0.48359665f,0.00037856f,0.23975556f,0.21670000f,0.13033442f,-0.07818218f,0.14453088f,-0.14663041f,0.22497354f,-0.22635370f,0.30968884f,0.01680108f,0.04409305f,0.17484556f,0.10379403f,-0.16880050f,0.08556734f,0.35584015f,-0.14612977f,0.28334722f,0.22949417f,-0.18350941f,0.13076167f,0.33947751f,0.08513151f,0.01366417f,-0.10256539f,0.02223025f,0.04716615f,-0.28318134f,0.17345448f,0.19298504f,0.04852139f,0.01452255f,0.14785129f,-0.07800785f,0.41417271f,0.18801688f,-0.06729639f,-0.21996477f,-0.00171989f,-0.19764502f,-0.12565325f,0.09137119f,-0.03007367f,0.04870061f,-0.26872319f,0.12702300f,-0.00048202f,0.05268144f,-0.05555623f,-0.03284147f,0.20035239f,0.17449059f,-0.26554710f,-0.00205537f,-0.32132143f,-0.02073271f,0.08443582f,-0.17056635f,0.13309883f,0.23183590f,0.33120233f,0.09620792f,-0.16893235f,0.11017931f,0.11713972f,0.28064221f,-0.28512374f,-0.40934640f,-0.07253752f,0.14124058f,-0.03361554f,0.15929259f,-0.17884012f,-0.22784612f,-0.33684292f,0.18789522f,0.10760083f,0.10189859f,-0.32246447f,0.12238909f,-0.67953539f,0.12709220f,-0.05989964f,-0.05519997f,0.06486494f,-0.05376089f,-0.60551977f,0.04378994f,-0.69863737f,0.36982509f,0.18551919f,-0.28177014f,-0.19702290f,-0.22069740f,0.03176067f,0.05939415f,0.26211053f,-0.21151598f,-0.10920023f,0.14864329f,-0.10957617f,0.21222098f,-0.49315304f,-0.11416488f,0.25768557f,-0.37786981f,0.25261465f,0.15270571f,0.45911369f,0.14443475f,-0.41227832f,-0.26253167f,-0.28036880f,0.42777833f,-0.32596245f,-0.12677853f,0.34770980f,0.20119184f,-0.31122601f,-0.16582148f,-0.46684811f,-0.10517451f,0.08990792f,-0.02501985f,-0.23556055f,0.11785869f,0.29840192f,-0.33645356f,-0.13062078f,0.19562028f,-0.03337247f,-0.00652868f,0.19301499f,0.04872822f,-0.60670674f,-0.22751190f,-0.09624577f,-0.06480434f,0.09929437f,0.07679592f,0.18041155f,0.28538042f,-0.09680735f,0.12042809f,0.12098333f,-0.10341335f,0.00906617f,-0.15876994f,0.16762833f,0.21600074f,0.14424410f,0.30282649f,-0.14295401f,0.18422009f,0.06574252f,-0.15894884f,0.15836039f,-0.03750560f,0.12233134f,-0.30391839f,0.43652397f,0.02954940f,-0.18173325f,0.01431236f,0.41016638f,-0.00101341f,-0.19274731f,0.08374488f,0.18370897f,-0.04382328f,0.17590359f,0.26329386f,0.04463604f,0.06396575f,-0.13063185f,-0.20058061f,-0.03543178f,0.22972901f,0.11553014f,0.04366074f,-0.10762361f,-0.04599823f,0.14223930f,0.15548345f,0.07539839f,0.03582740f,-0.37859118f,0.03860019f,-0.25365901f,-0.10981033f,0.12096476f,0.21062231f,-0.16358133f,0.11092001f,0.28025174f,0.30769694f,-0.03102527f,-0.06892113f,-0.07347544f,0.08400192f,-0.10813896f,-0.08691084f,-0.10403961f,-0.06492497f,0.02876403f,0.12052343f,0.15319240f,-0.47667849f,-0.07496929f,-0.02512050f,-0.20735720f,0.02950284f,0.06513312f,-0.06472190f,0.14402935f,-0.00953755f,0.01959282f,0.12178008f,0.03761634f,0.10334447f,-0.18763085f,0.00543272f,0.26900417f,0.19650032f,-0.00046601f,-0.23773329f,-0.01562851f,0.07190465f,-0.35472849f,-0.06517813f,-0.08761770f,-0.04857281f,0.13325277f,-0.03980922f,-0.08249021f,0.06251543f,0.05336546f,-0.26205400f,0.18369417f,-0.03601425f,0.04441639f,0.03978093f,0.06429047f,-0.03074067f,0.31957680f,0.06118014f,0.05783530f,-0.11472587f,0.00712523f,-0.10167866f,0.11735857f,0.11882348f,-0.13208611f,-0.17760840f,0.06103453f,0.26636967f,-0.01032822f,-0.06046253f,0.14746502f,-0.19677143f,-0.06450096f,0.11832112f,0.06890064f,0.10003702f,0.20277019f,-0.19695143f,-0.08297627f,-0.12930226f,-0.15522055f,0.12424095f,0.12239537f,-0.36845183f,0.99201977f,-0.59149879f,-0.15662453f,-0.28348815f,-0.11337930f,-0.08662487f,0.67192680f,-0.05400176f,0.36871415f,0.11686414f,0.06591727f,0.17939425f,0.13532951f,0.43358347f,-0.42914867f,0.13499209f,0.11442868f};
static constexpr float bias[]={0.05754369f,0.01344285f,-0.04382750f,0.03562953f,0.01366678f,0.01467044f,0.02115826f,0.02048394f,0.05667612f,0.06089805f,0.03964271f,-0.07112239f,-0.00390123f,0.00458293f,-0.03568307f,0.07393663f,0.05341775f,0.03830045f,-0.04646145f,0.01111407f,-0.07779950f,-0.06031907f,-0.09408381f,0.02395774f,0.03384388f,0.02383054f,-0.00937872f,0.00185439f,0.05339389f,-0.02828057f,-0.00698050f,0.04504837f};
static constexpr float U[]={0.23423846f,0.78473967f,0.63601607f,-0.09437504f,0.42064074f,0.46268061f,0.89620280f,-0.05340319f,-0.51897645f,-0.13027725f,0.04214949f,0.10836800f,0.33730438f,0.33075550f,0.40054411f,-0.88263547f,-0.41522169f,0.64481205f,-0.20544539f,0.19120938f,0.22856030f,-0.21029280f,0.17316781f,-0.26873332f,0.06634988f,0.20483808f,-0.13798419f,0.13452065f,-0.50239545f,0.09839600f,-0.24721067f,0.14908686f};
static constexpr float base[]={-0.06188377f};
inline float value(const leaf::Row& row) {
    float h[32];
    std::copy_n(bias,32,h);
    for(int i=0;i<44;++i) for(int j=0;j<32;++j) h[j]+=row[i]*W[i*32+j];
    float score=base[0];
    for(int j=0;j<32;++j) score+=std::max(0.f,h[j])*U[j];
    return std::tanh(score);
}
}
namespace survive {
static constexpr float W[]={-0.30064949f,-0.22059147f,-0.07720184f,-0.00556726f,-0.46953222f,0.22097515f,-0.41283098f,0.27346560f,-0.57162654f,0.04654372f,0.07998425f,0.13179201f,0.29396814f,-0.43090385f,-0.08568735f,-0.81242967f,0.29866466f,-0.41895527f,0.26563299f,-0.16773571f,0.35754466f,-0.59061533f,0.07521939f,-0.17461823f,0.06973876f,0.02378963f,0.16027860f,0.10166737f,-0.38704064f,-0.13349383f,-0.34232798f,0.13926850f,-0.08678685f,-0.22736657f,-0.20317233f,-0.34618855f,0.18988889f,-0.28491282f,-0.05998587f,-0.03766949f,-0.11292823f,-0.13609511f,0.20667799f,0.34153438f,-0.11734283f,-0.32463226f,-0.12122528f,-0.09556080f,0.09324112f,0.12013728f,0.03125953f,-0.01039987f,-0.08402468f,-0.35150358f,-0.12263519f,-0.15485737f,0.05170185f,0.14496051f,-0.13630660f,0.09579279f,-0.10981276f,0.08444747f,-0.00018683f,-0.12736113f,0.02254694f,0.09491395f,0.08547383f,0.29130757f,-0.37682721f,0.40463907f,0.09810061f,0.40447676f,-0.21804491f,0.02479789f,0.02959152f,-0.24758105f,0.15432124f,-0.44902506f,0.13099383f,0.05960297f,-0.67712182f,-0.24088025f,0.41470766f,-0.08268816f,-0.33219355f,0.28820103f,-0.10023996f,0.51985282f,-0.06372052f,0.15244918f,0.40352824f,-0.13422133f,-0.06957906f,0.11024135f,-0.18685305f,-0.34592426f,0.35767892f,0.09804644f,-0.04461765f,-0.29499590f,-0.01245954f,-0.35074043f,-0.11405711f,-0.26672930f,-0.18126656f,0.11144215f,-0.49052757f,0.15706788f,-0.12485882f,0.09771380f,-0.28499797f,-0.07841076f,0.06820483f,0.04829998f,-0.02772170f,0.13562490f,-0.09955133f,-0.18314883f,0.06110223f,-0.34741530f,0.28983793f,0.09670931f,-0.02574688f,0.23146361f,-0.18859260f,-0.02979732f,0.32874662f,0.52824771f,-0.36645770f,-0.29491365f,0.37763241f,0.41753852f,-0.27874693f,0.31387672f,0.00183992f,-0.12625915f,-0.30133325f,0.14441785f,0.04277397f,-0.12537417f,0.38594738f,0.24571444f,-0.14121230f,0.30079705f,-0.26655874f,0.09058061f,-0.46482739f,-0.04187471f,0.38733506f,0.24694291f,-0.31845102f,-0.29051679f,-0.05151463f,0.22750810f,0.37353855f,-0.08165967f,0.25257802f,0.02444734f,0.53435355f,-0.10585402f,-0.08934392f,-0.47704083f,-0.34362715f,-0.03060648f,-0.16081654f,-0.11854605f,0.08230513f,0.01154392f,0.15023534f,0.52807075f,-0.14116229f,0.11000861f,-0.09961925f,-0.18509947f,-0.38190919f,-0.30347240f,-0.07698263f,-0.23270123f,-0.18702243f,0.05745488f,0.23827156f,-0.03147063f,-0.07660127f,0.38218910f,-0.02334371f,0.47622910f,0.22218440f,-0.16431199f,0.07293751f,0.31957823f,-0.06051485f,-0.14900614f,0.04554879f,-0.08845837f,-0.35967752f,0.08350908f,0.16571224f,0.28322116f,0.26227194f,0.22288325f,-0.39036217f,0.13357678f,0.21064427f,0.40131757f,-0.26152232f,-0.25072503f,-0.23727188f,0.19426434f,-0.17627585f,-0.03223551f,0.13454303f,0.11924136f,0.07198262f,0.17039748f,-0.08331131f,-0.19133477f,-0.15392813f,0.09271975f,0.23513819f,0.42845991f,-0.15273835f,0.00137632f,0.28010130f,-0.01590581f,-0.37667215f,-0.21956584f,-0.74054998f,-0.17211697f,-0.25783643f,0.12062341f,-0.04164644f,0.12236541f,0.62358683f,0.24703890f,-0.15597749f,-0.31714192f,-0.21520312f,0.09470214f,-0.01290548f,0.33866012f,0.04544759f,-0.36166489f,-0.54872483f,0.40168816f,-0.65149277f,1.04422569f,0.19777316f,0.09652866f,-0.14608532f,0.18345003f,-0.00367685f,0.09114700f,0.24775021f,0.17977178f,-0.22471076f,-0.16958919f,0.16657849f,-0.87750745f,-0.36065799f,0.04424245f,-0.56336558f,-0.01051493f,0.20899814f,0.14422761f,-0.33643335f,0.28204009f,-0.01020450f,0.09845795f,-0.00149780f,-0.11162228f,0.18620241f,0.09254359f,-0.26263508f,0.00710994f,-0.04474549f,-0.01115535f,0.11889836f,0.13782625f,-0.23886231f,-0.05169218f,-0.39512464f,-0.15900393f,-0.18063082f,0.15221331f,-0.24377380f,-0.01694258f,0.00504187f,0.07800274f,0.08483024f,-0.44651985f,-0.17304528f,-0.24472184f,0.15509655f,0.02061456f,0.32755166f,-0.03112628f,-0.27479690f,-0.37352633f,-0.18164329f,-0.31288701f,-0.20562346f,-0.13203192f,0.13761574f,-0.35346442f,0.03903371f,0.00491107f,0.11339718f,-0.06361958f,-0.35103369f,-0.35137329f,0.14021911f,0.00076055f,0.00590131f,-0.16226749f,0.16762930f,0.04445268f,0.05325618f,0.30775553f,-0.21030110f,-0.03487821f,0.37970319f,-0.24293791f,0.14526476f,0.14159323f,-0.07840965f,-0.22420135f,0.39837623f,-0.04632929f,-0.52060944f,-0.22175550f,0.24363600f,-0.38618079f,-0.26759407f,-0.02985591f,0.24586232f,0.09981702f,0.16956204f,0.32785654f,-0.22648683f,-0.30858269f,-0.03970422f,0.40585440f,0.23254058f,-0.01432253f,-0.01289930f,0.51871282f,-0.13364647f,0.23216772f,-0.12835355f,0.21334380f,0.13375649f,-0.19900233f,-0.24342149f,0.01333888f,0.15536825f,-0.36843255f,-0.05640612f,-0.13842773f,0.24713151f,0.02385500f,-0.13942164f,-0.28298387f,0.33628854f,0.19843826f,0.14408873f,0.01097590f,0.10109922f,-0.23407818f,0.06071790f,0.13725848f,-0.63554460f,-0.04055226f,-0.16490468f,0.14264631f,0.22057755f,0.19134277f,0.32204136f,-0.51758248f,-0.25768512f,-0.36249363f,0.12309525f,-0.14090629f,0.41904548f,0.12422013f,0.09257787f,0.11961514f,0.26562914f,-0.17214346f,0.10143187f,-0.00028480f,0.24777311f,-0.05679808f,0.12611111f,-0.05955571f,-0.20353998f,-0.06210814f,-0.21748860f,0.03515283f,-0.10978003f,0.17527394f,-0.01494700f,0.11740492f,-0.00518439f,0.21374704f,0.18408643f,0.12087751f,-0.23352633f,0.14200421f,-0.03530385f,-0.05677392f,-0.06778789f,0.26977858f,-0.15624689f,-0.06059391f,-0.06825197f,0.03569448f,0.10192811f,0.06128961f,-0.13841483f,0.20723836f,-0.38413164f,0.02506402f,-0.22466971f,0.14773868f,0.29597327f,-0.02760507f,-0.31239170f,0.24650121f,-0.29393792f,-0.45993128f,0.02664289f,-0.06776809f,0.13516271f,-0.02458452f,0.20038666f,0.00904385f,0.06014929f,-0.00824415f,0.46861708f,0.33966753f,0.09492291f,0.31652725f,0.32491672f,-0.61336535f,-0.27349353f,0.11817403f,0.02285713f,-0.08776888f,0.05697941f,0.20143506f,-0.12622750f,0.14450881f,-0.12914787f,-0.02319832f,-0.03614583f,-0.07533757f,-0.24657816f,0.07237878f,0.00390931f,0.10261039f,0.01330533f,-0.05485160f,0.05681789f,-0.04849198f,-0.01452282f,-0.09273748f,0.01449368f,-0.00188222f,0.31269467f,0.15243514f,-0.26664636f,-0.08157763f,-0.24514873f,-0.14098622f,0.22725289f,-0.01214847f,0.43569767f,-0.08626328f,0.07634340f,0.09854945f,-0.10500909f,-0.01385678f,-0.08929653f,-0.02068724f,0.43456697f,0.17109957f,-0.09025215f,-0.31752038f,0.10764553f,0.08028927f,0.00632766f,0.15699096f,-0.19175120f,0.04248391f,-0.30025986f,-0.04270811f,0.04675849f,-0.12759638f,-0.63017982f,-0.06895973f,-0.05576061f,-0.29074547f,-0.17219007f,-0.22717771f,0.39168078f,-0.00335871f,-0.14242756f,0.06093020f,0.35487330f,0.18891893f,-0.03751113f,0.18008818f,-0.25951600f,-0.25286520f,-0.45321393f,0.13432533f,-0.30973744f,-0.08836838f,-1.19473374f,0.19026716f,-0.19613050f,0.28353336f,-0.24057454f,-0.14445707f,0.27841792f,-0.15654171f,0.06063068f,0.09743809f,0.01865273f,-0.65649718f,0.01179039f,0.12351910f,0.16000947f,0.15388803f,-0.43109712f,0.31801763f,0.04602293f,-0.59161866f,0.56115341f,0.25553989f,-0.32641721f,-0.15795693f,-0.11114499f,-0.10763560f,-0.12475497f,-0.37899613f,-0.24230585f,-0.05378984f,-0.18477970f,0.21261570f,-0.96427846f,-0.00471428f,-0.19411296f,-0.20807801f,-0.06838237f,0.19497550f,0.44565570f,-0.00496464f,0.08218435f,-0.18819956f,0.28914216f,-0.25476915f,0.54371929f,0.09706864f,0.10769345f,-0.42818388f,-0.02503120f,0.21087764f,0.02996461f,0.27678180f,0.19343606f,0.06407937f,-0.16733281f,-0.15891767f,-0.07077584f,0.14262667f,-0.02044884f,-0.34653065f,-0.30274573f,0.07650658f,0.21947919f,0.12036616f,0.23003595f,-0.16827781f,-0.28996494f,0.36555719f,0.00094740f,-0.13314250f,-0.70874816f,0.12629740f,-0.37490958f,-0.05533681f,0.32677647f,0.36212513f,0.09427837f,0.26458505f,-0.07017925f,-0.32043481f,0.19088896f,-0.27691767f,-0.03503333f,0.40095878f,0.15691029f,-0.09514202f,0.06614897f,-0.15449996f,0.42565370f,0.21714789f,-0.16362779f,-0.17962520f,-0.02815451f,0.02267461f,-0.24754132f,-0.07612085f,-0.15637782f,0.14993502f,-0.00471180f,-0.19705480f,0.02773921f,0.30102861f,0.00483047f,-0.03862541f,-0.11461978f,-0.23283197f,-0.30915833f,-0.06273916f,-0.19606189f,-0.07363220f,-0.16672419f,-0.12303574f,0.07404497f,-0.18150197f,0.31819704f,0.18687965f,-0.02093930f,0.00353997f,0.37493196f,0.05361589f,-0.06372984f,0.13142693f,0.02796283f,-0.33831394f,-0.09355700f,0.10568733f,0.05048048f,-0.00210316f,-0.01700381f,0.11199495f,0.00599388f,0.30583930f,0.10280251f,0.03506741f,-0.13544932f,-0.15298817f,0.08266828f,0.10509197f,-0.00139468f,-0.05136284f,0.06574972f,0.02069144f,-0.18949011f,-0.27486116f,-0.07733719f,0.35283738f,0.20061767f,0.09801456f,-0.10559458f,0.15623769f,-0.31655085f,0.25942445f,-0.17439149f,-0.01536973f,0.06415214f,-0.23188338f,0.01958078f,0.09749505f,0.33296689f,-0.06132157f,-0.01334314f,-0.19694942f,0.00940955f,-0.17386121f,-0.07373407f,-0.04274260f,-0.01496076f,0.00905590f,0.17069522f,-0.00435632f,-0.13650684f,-0.14080182f,0.05104380f,0.07107810f,-0.08087132f,-0.41053456f,-0.03079629f,-0.11093032f,-0.01140254f,-0.11884424f,0.17833430f,-0.20518599f,0.06895597f,0.03251940f,-0.06999030f,0.12899081f,0.38069090f,0.06178042f,0.22316752f,0.02116978f,0.50400251f,-0.12451103f,0.83218831f,-0.01614408f,-0.03842135f,0.02211705f,0.17756639f,-0.76452845f,-0.48197281f,0.20194642f,-0.06869244f,-0.05515574f,-0.13094574f,0.81289637f,0.26975662f,-0.15788278f,-0.37909111f,0.21987063f,-0.10094412f,0.05328241f,0.42039838f,-0.03337637f,-0.40157244f,-0.16778101f,-0.32598931f,0.30881920f,-0.04571092f,0.11935116f,0.18136550f,-0.18116239f,0.55302507f,-0.10395797f,0.30098516f,-0.03263996f,0.04579571f,0.14051518f,0.68082982f,-0.06765942f,0.07238599f,-0.03696430f,-0.16794869f,0.31040755f,-0.28397396f,-0.13466163f,0.33771700f,-0.07370975f,-0.10406794f,0.04547944f,0.17954399f,0.13672538f,-0.51052386f,0.06727148f,0.09200893f,0.09368730f,0.00226615f,0.18059926f,-0.36641675f,-0.28860167f,0.07909285f,0.44733742f,0.03973910f,-0.31493732f,-0.61052990f,0.09486699f,-0.25769249f,0.01233790f,-0.07965276f,0.02574998f,-0.15089162f,0.36159554f,-0.04383061f,-0.03767851f,0.01590657f,-0.16990802f,-0.09849551f,0.08631247f,-0.10159764f,-0.12234496f,-0.12475858f,-0.24551897f,-0.02382055f,-0.38832787f,0.09016050f,-0.13636975f,0.00057300f,0.11061167f,-0.03547926f,-0.15012048f,0.13156049f,-0.02235636f,0.17163934f,0.00456244f,0.20891382f,-0.57520604f,-0.54913718f,0.03448870f,0.09842843f,0.38107404f,-0.04586895f,-0.15200657f,0.22480206f,0.09236903f,0.08232582f,0.07501025f,-0.53616345f,0.19341657f,-0.19520085f,-0.21799442f,0.07409798f,0.23057644f,0.12027982f,-0.09918084f,-0.27821466f,0.00555207f,0.62437230f,0.06802667f,0.07294574f,-0.34679130f,0.27243814f,-0.03205879f,0.11343190f,-0.19906797f,-0.70223695f,0.24685742f,0.20666136f,0.33189386f,0.19616626f,-0.07748625f,-0.03849974f,0.29362723f,-0.19212392f,-0.07783416f,-0.15274131f,-0.02203407f,0.34987110f,-0.30906615f,0.11770539f,0.16456299f,-0.28745008f,0.06164194f,0.07428844f,-0.02705444f,0.19073893f,-0.03960545f,0.04540372f,-0.15435398f,-0.17461483f,0.05954236f,-0.21854329f,0.06757873f,-0.12982665f,0.19687653f,-0.40145281f,-0.19229238f,0.26700729f,-0.43600824f,0.00544462f,-0.33925617f,-0.43836966f,0.19564718f,0.14559010f,-0.31903258f,-0.00835243f,-0.23413347f,-0.34056219f,0.02627310f,-0.32004398f,-0.03861503f,-0.08825977f,0.27952954f,-0.27920899f,-0.21561410f,-0.05101092f,0.08202066f,0.32445469f,0.26059067f,-0.05810145f,0.26994041f,0.06057549f,-0.04288116f,-0.10748046f,-0.11197156f,-0.07573019f,0.20227143f,-0.11110856f,-0.02053533f,0.16906880f,0.25709412f,-0.09725475f,-0.01099584f,0.49415979f,0.07910970f,0.10043606f,0.49628600f,0.29004842f,0.07032946f,-0.42977479f,-0.08728694f,-0.04235175f,0.27715531f,0.25228772f,-0.13812990f,0.43273273f,0.07234219f,0.48572621f,0.69808656f,0.06782203f,-0.02992816f,-0.01580744f,0.10946590f,0.12653223f,-0.27499801f,0.21087468f,0.26708004f,-0.17321630f,0.03629605f,-0.31843045f,0.19346368f,0.86028641f,-0.34736988f,-0.27933046f,-0.35803571f,-0.04668436f,0.02150951f,0.12155276f,-0.23802650f,-0.01251351f,0.20189089f,0.04591445f,0.07278775f,0.05263582f,-0.02423720f,-0.04260233f,0.35172665f,0.06480808f,0.02809671f,0.05688369f,-0.03548782f,-0.14109726f,-0.01550963f,-0.05299943f,-0.14264299f,0.04763862f,-0.08856998f,-0.14634447f,0.14274009f,0.22480834f,0.00517795f,-0.07147712f,0.27430132f,0.12752348f,-0.03364915f,-0.00842882f,-0.04423167f,0.12353943f,-0.34090558f,0.15602978f,-0.08726339f,-0.56305152f,0.00169847f,0.26196098f,0.29521233f,0.01732901f,-0.25133967f,0.01006702f,-0.47656354f,0.00219436f,0.18373694f,-0.65232378f,-0.04745364f,-0.12202051f,-0.08472099f,0.08292377f,0.05483562f,0.05965798f,-0.18924725f,-0.23396891f,-0.44913727f,0.14613138f,-0.15618823f,-0.10600790f,-0.06479505f,0.22561319f,-0.00226772f,0.21458067f,-0.30305898f,-0.28192985f,-0.12878126f,0.22006576f,-0.04346205f,-0.12175446f,0.05308721f,-0.17444535f,0.08108756f,0.04861421f,-0.11038589f,0.00397624f,-0.22313465f,0.17543685f,0.54811043f,0.11726708f,0.05806424f,-0.61233705f,-0.10799918f,0.17661282f,-0.05699461f,-0.85539389f,0.00434393f,-0.21177402f,0.11427066f,0.19272746f,-0.44619957f,0.09177432f,0.02213328f,-0.01377033f,0.00640925f,0.29259840f,-0.18655102f,-0.50341046f,0.04559354f,0.03238061f,-0.09306473f,-0.24307127f,-0.10043775f,-0.06529295f,-0.02159641f,-0.23287955f,-0.01798817f,0.22530641f,-0.49851906f,-0.48269904f,0.25926009f,0.04780444f,0.20420082f,-0.04348321f,-0.48656818f,-0.41909993f,-0.04754773f,-0.60211354f,0.02528435f,0.03839212f,-0.36673114f,0.02134947f,0.26877651f,-0.47568643f,0.02961419f,-0.03829805f,0.15636489f,0.02860025f,-0.38642004f,-0.01520455f,-0.11256877f,-0.08109578f,0.09611103f,0.06802233f,-0.06102174f,0.34871784f,0.24325146f,-0.02615590f,-0.10202663f,0.02134584f,0.07486206f,-0.13143407f,0.14247610f,-0.10826629f,0.01595709f,-0.06624191f,-0.43779767f,-0.08389771f,0.06934337f,0.04635566f,0.12856676f,0.02786574f,-0.07638441f,-0.15741532f,0.15653713f,0.23512638f,-0.13173674f,-0.29654613f,-0.30189791f,-0.00644376f,-0.29243636f,0.02467337f,-0.05869842f,-0.01769384f,0.17505983f,-0.04096256f,-0.13387389f,-0.23855568f,-0.03563238f,0.25791603f,0.21069454f,0.10733764f,-0.37951189f,0.00965399f,0.33998358f,0.30071503f,-0.02597660f,0.16876397f,0.44261885f,-0.31190526f,-0.23034783f,-0.17060229f,0.01495644f,0.41459519f,0.13336264f,0.06501228f,-0.05378929f,0.04796670f,0.47284913f,0.02805671f,0.21630508f,0.18434486f,0.14269277f,-0.19560423f,0.16092584f,-0.19584137f,0.20982070f,-0.19174559f,0.33651963f,-0.09469254f,0.04288073f,0.11000302f,0.07571474f,-0.18882854f,0.13868970f,0.37031043f,-0.15717728f,0.30858555f,0.20547213f,-0.18626384f,0.07915104f,0.35181946f,-0.02365205f,0.13196442f,-0.08720662f,-0.00947018f,-0.03493357f,-0.25817853f,0.21549514f,0.11603409f,-0.00324112f,0.00426613f,0.12699057f,-0.12589124f,0.48868427f,0.23629370f,-0.12276893f,-0.25327328f,-0.01095893f,-0.14399129f,-0.18267296f,0.07125203f,-0.06461003f,0.04748185f,-0.28421131f,0.12797557f,0.00174389f,0.05143162f,-0.11612023f,-0.02233737f,0.16159369f,0.10566280f,-0.24331412f,0.05338222f,-0.35134882f,-0.04864559f,-0.02872504f,-0.15896459f,0.13682078f,0.18563755f,0.36308610f,0.10670770f,-0.13316593f,0.07693778f,0.13564157f,0.30144063f,-0.27639204f,-0.47038209f,-0.05322075f,0.14357585f,-0.06126859f,0.09517620f,-0.16392426f,-0.26011440f,-0.33072981f,0.18687299f,0.05800668f,0.05664705f,-0.34131193f,0.07337080f,-0.69640106f,0.14257297f,-0.07711081f,-0.19325869f,0.08883642f,-0.14574154f,-0.66814607f,0.03097123f,-0.71607506f,0.36123586f,0.11556268f,-0.27001667f,-0.22878504f,-0.19065110f,0.01648979f,0.11652270f,0.23600779f,-0.23242827f,-0.09282459f,0.16668272f,-0.09312227f,0.14459185f,-0.48761123f,-0.15875830f,0.25907749f,-0.48069599f,0.25408867f,0.14210631f,0.46297887f,0.16078708f,-0.45111287f,-0.30240360f,-0.33318368f,0.42925373f,-0.32475138f,-0.06665792f,0.35336900f,0.21650049f,-0.26938915f,-0.20639457f,-0.43650132f,-0.10241155f,0.10661937f,-0.03218773f,-0.25025412f,0.11022597f,0.30086845f,-0.35159248f,-0.13517898f,0.12840408f,-0.08246818f,0.01245313f,0.27372995f,-0.00665734f,-0.66578007f,-0.16170923f,-0.06542845f,-0.13745518f,0.13713938f,0.08587591f,0.13707915f,0.32678077f,-0.14220004f,0.25983316f,0.17840555f,-0.07935400f,-0.07971296f,-0.06400082f,0.11277790f,0.19821896f,0.29332033f,0.33739311f,-0.24977674f,0.14567322f,-0.06946472f,-0.11467794f,0.04699927f,-0.07733396f,0.07729061f,-0.29225045f,0.38662851f,0.06775088f,-0.17708606f,0.00074734f,0.37296298f,-0.01112801f,-0.17339748f,0.08297694f,0.14279576f,-0.04792960f,0.14364217f,0.26981765f,0.06675825f,0.07742058f,-0.13760577f,-0.17891355f,-0.06704947f,0.20914128f,0.11989602f,0.03181054f,-0.10224310f,-0.02743313f,0.07197566f,0.17010058f,0.04731943f,0.05657720f,-0.34661496f,0.01454069f,-0.21884178f,-0.13096975f,0.14069904f,0.20983790f,-0.14757733f,0.07693096f,0.37906593f,0.29572508f,-0.05512673f,-0.09064152f,-0.01873569f,0.09043916f,-0.12372018f,-0.02118623f,-0.11062932f,-0.04550523f,0.02765703f,0.10377381f,0.11487530f,-0.49877560f,-0.03844167f,-0.01327493f,-0.19465868f,0.00973880f,0.08467621f,-0.03867435f,0.17678267f,-0.06869414f,-0.00349047f,0.12647407f,0.07961006f,0.08075571f,-0.16817813f,0.01768598f,0.26450443f,0.18214318f,-0.01686613f,-0.19667673f,-0.01881055f,0.04316180f,-0.36591947f,-0.11684486f,-0.07131345f,-0.05679120f,0.12990904f,0.03159148f,-0.08713085f,0.07975961f,0.06150620f,-0.24306670f,0.16185436f,-0.01093464f,0.00962795f,0.02520035f,0.15528013f,0.00150615f,0.30108187f,0.04472765f,0.00558680f,-0.09740408f,-0.02392245f,-0.09141628f,0.09678467f,0.14403667f,-0.12674958f,-0.15096578f,0.03910146f,0.23522967f,-0.00563974f,-0.03698906f,0.14038111f,-0.28865519f,-0.10841192f,0.11424049f,0.09118460f,0.10882460f,0.16011581f,-0.18055974f,-0.08766031f,-0.17988993f,-0.17512126f,0.16173266f,0.18827124f,-0.35222504f,0.98050290f,-0.46854386f,-0.23246886f,-0.28953731f,-0.15869449f,-0.08400349f,0.64094377f,-0.07456147f,0.40423131f,0.10822674f,0.05720106f,0.17222063f,0.15069623f,0.34705704f,-0.45486489f,0.12548277f,0.08031154f};
static constexpr float bias[]={0.05095507f,0.01910346f,-0.06423585f,0.02944037f,-0.01084195f,0.01099948f,0.01529018f,0.00516291f,0.03182343f,0.05360197f,0.03208799f,-0.07321527f,-0.01410959f,-0.00830148f,-0.04325074f,0.06754130f,0.05041830f,0.02933268f,-0.04599235f,0.00887941f,-0.08006079f,-0.10269548f,-0.09423534f,-0.00551515f,0.03170512f,0.01798904f,-0.01413874f,-0.00185942f,0.04322724f,-0.02947907f,-0.00815071f,0.03646037f};
static constexpr float U[]={0.23048244f,0.89085257f,0.63633496f,-0.09633700f,0.39721632f,0.41891304f,0.93395030f,-0.05001107f,-0.52383327f,-0.12011929f,0.05334925f,0.08571044f,0.33041328f,0.28189704f,0.37066144f,-0.91851968f,-0.38290170f,0.53975874f,-0.20305918f,0.19033232f,0.19721493f,-0.23297934f,0.22124274f,-0.24862356f,0.03103707f,0.21934709f,-0.12363825f,0.12533022f,-0.44256654f,0.06988938f,-0.24039313f,0.11078564f};
static constexpr float base[]={-0.06613344f};
inline float value(const leaf::Row& row) {
    float h[32];
    std::copy_n(bias,32,h);
    for(int i=0;i<44;++i) for(int j=0;j<32;++j) h[j]+=row[i]*W[i*32+j];
    float score=base[0];
    for(int j=0;j<32;++j) score+=std::max(0.f,h[j])*U[j];
    return std::tanh(score);
}
}
namespace tactics {
static constexpr float W[]={-0.28436834f,-0.22083884f,-0.11159414f,-0.03420159f,-0.46705991f,0.19977589f,-0.33967319f,0.28108189f,-0.39138737f,0.03779786f,0.07002601f,0.13784434f,0.24706149f,-0.35574713f,-0.17865868f,-0.71766293f,0.24540709f,-0.41169301f,0.24814926f,-0.17633833f,0.35093525f,-0.66155994f,0.14845248f,-0.23996964f,0.06684297f,0.02708110f,0.18327653f,0.16500039f,-0.35820249f,-0.14768098f,-0.37953803f,0.11914582f,-0.01901255f,-0.25678533f,-0.11237595f,-0.28286543f,0.24796410f,-0.31546295f,-0.12640899f,-0.00527637f,-0.17623225f,-0.09327749f,0.21366787f,0.33219332f,-0.13763851f,-0.31202531f,-0.04128394f,-0.08699242f,0.07562527f,0.07022399f,0.21015693f,-0.09905209f,-0.07046678f,-0.30473357f,-0.04915084f,-0.13427275f,0.05211884f,0.13503510f,-0.06877102f,0.10600964f,0.02463693f,0.03316399f,0.10995281f,-0.15882222f,-0.15605380f,0.21183202f,0.15332757f,0.26812345f,-0.32919109f,0.33808711f,0.14530863f,0.39283556f,-0.12027746f,0.03863170f,0.07430068f,-0.23667324f,0.18099189f,-0.40496796f,0.31703839f,0.02316619f,-0.54116380f,-0.34257805f,0.25613937f,-0.00119874f,-0.34746587f,0.24209689f,-0.19500588f,0.31410450f,-0.07583129f,0.22015332f,0.35070589f,-0.30150610f,0.05502957f,0.08179465f,-0.22813644f,-0.30670792f,0.25700524f,0.11313611f,0.00347106f,-0.13596283f,0.01072025f,-0.22581002f,-0.10891647f,-0.21780750f,-0.07982967f,0.14172019f,-0.22030452f,0.11016381f,-0.18730271f,0.12241752f,-0.28117999f,-0.28834531f,0.20449144f,0.13744065f,-0.05435360f,0.15135320f,-0.14861982f,-0.15662736f,0.14868273f,-0.41138110f,0.30172154f,0.12600167f,0.00099028f,0.09508176f,-0.19786227f,-0.01182734f,0.23590586f,0.50123924f,-0.25737706f,-0.18176430f,0.35648793f,0.42493469f,-0.29916385f,0.35218307f,-0.06645500f,-0.06318307f,-0.17150584f,0.15011966f,0.02165472f,-0.15447189f,0.37932813f,0.15149768f,-0.15331089f,0.24778263f,-0.26726943f,0.07573298f,-0.25759885f,-0.10434220f,0.30051079f,0.03365416f,-0.25286451f,-0.11401990f,-0.05628021f,0.16815363f,0.38556427f,-0.10408619f,0.25422913f,-0.00905629f,0.32101977f,-0.06555538f,-0.11030208f,-0.45711899f,-0.35909072f,-0.05828438f,-0.18753885f,-0.08279257f,-0.03156712f,0.03649669f,0.14649054f,0.51773685f,-0.13956802f,0.15376163f,-0.07844503f,-0.22106908f,-0.28813964f,-0.27342862f,-0.09705889f,-0.23448898f,-0.12134341f,0.09104053f,0.29451886f,-0.06733158f,-0.15840794f,0.42423213f,-0.01131379f,0.46473691f,0.20884931f,-0.18995379f,0.04991024f,0.31244829f,-0.06888795f,-0.09718476f,0.15296660f,-0.04664191f,-0.33921555f,0.05356818f,0.12855400f,0.25590867f,0.17560866f,0.23991361f,-0.29372796f,0.09867011f,0.20196234f,0.41523650f,-0.25050339f,-0.31012538f,-0.17931835f,0.17994934f,-0.15827927f,-0.05046213f,0.20992818f,0.09995513f,0.06900369f,0.09788783f,-0.10648883f,-0.11228442f,-0.10910251f,0.11919815f,0.19928251f,0.39541519f,-0.11418656f,0.02376519f,0.15838544f,0.03258010f,-0.21263237f,-0.35515371f,-0.68572211f,-0.03950356f,-0.20287900f,0.03801323f,-0.12770823f,0.24049781f,0.62383282f,0.34062251f,-0.17362601f,-0.34821504f,-0.25617799f,-0.04654771f,0.08668380f,0.24598332f,0.09530607f,-0.25812930f,-0.53564888f,0.24543902f,-0.76228464f,0.86410367f,0.06147203f,0.02011978f,-0.23558700f,0.10133773f,0.13251436f,0.17029239f,0.32286036f,0.05929842f,-0.11113048f,-0.21888910f,0.18230711f,-0.84851694f,-0.36346209f,0.06378031f,-0.60384810f,0.01165399f,0.19113119f,0.15157481f,-0.38645923f,0.27709767f,0.03041684f,0.10406763f,-0.01304780f,-0.10426412f,0.18213151f,0.07835720f,-0.25564426f,0.03874238f,-0.12106024f,-0.00476537f,0.13453244f,0.21906427f,-0.20449650f,-0.07517626f,-0.38550186f,-0.13656551f,-0.15658958f,0.14987125f,-0.24683639f,0.00240293f,0.00934807f,0.06634989f,0.19612050f,-0.51150149f,-0.14504649f,-0.29929754f,0.14494540f,0.12301928f,0.38234383f,-0.07270512f,-0.20452453f,-0.28585073f,-0.21510644f,-0.25684053f,-0.14401068f,0.00175117f,0.08965265f,-0.30315644f,-0.09437121f,-0.01839707f,0.04110721f,-0.12002815f,-0.26211587f,-0.43597749f,0.16044000f,0.04581118f,0.02188684f,-0.20755053f,0.13170169f,0.06917372f,0.05348627f,0.30407304f,-0.10457017f,-0.05240262f,0.17977592f,-0.17702901f,0.12707390f,0.11952042f,-0.05533601f,-0.06105527f,0.42074671f,-0.10663328f,-0.35405087f,-0.29299891f,0.30124527f,-0.27128327f,-0.18859614f,-0.03784188f,-0.03392717f,0.05021122f,0.11486627f,0.33368552f,-0.25136271f,-0.21093914f,0.02852960f,0.42927825f,0.18375367f,-0.06131700f,0.03402648f,0.57970679f,-0.18340473f,0.33851284f,-0.10902333f,0.24937791f,0.13089924f,-0.20564410f,-0.09059198f,0.01333888f,0.04829986f,-0.38410056f,0.02360944f,-0.13322440f,0.13075328f,0.02166927f,-0.15319039f,-0.28861141f,0.30102810f,0.21416269f,0.02459604f,0.08273795f,-0.40023971f,-0.08781761f,0.08968096f,-0.12055361f,-0.13343036f,-0.14574637f,-0.15816756f,0.13733676f,0.07913443f,0.19395578f,0.35623029f,-0.15876955f,-0.20754319f,-0.25033072f,0.02796409f,-0.11614747f,0.17103858f,0.03946475f,0.14787845f,0.15576646f,0.27233902f,-0.13357766f,0.11557518f,0.02740694f,0.22510056f,-0.02092523f,0.05350945f,-0.04531660f,-0.20998153f,-0.05856239f,-0.25449991f,0.05340207f,-0.07411564f,0.15067746f,-0.00985955f,0.12729740f,-0.04221118f,0.18852283f,0.16471018f,0.11677468f,-0.17842945f,0.14138161f,-0.03248849f,-0.06906760f,-0.03343830f,0.26423734f,-0.12463778f,-0.07855231f,-0.10692311f,0.02825053f,0.08371402f,-0.04758053f,-0.21522799f,0.15149042f,-0.20084055f,0.00690852f,-0.24381584f,0.11449847f,0.31651425f,-0.06381176f,-0.16289388f,0.28216776f,-0.28986073f,-0.59396690f,-0.08473492f,-0.04929579f,0.05656044f,-0.10521815f,0.15092315f,0.04299179f,0.12192377f,0.11580358f,0.42611432f,0.30589837f,0.12486569f,0.31959680f,0.29182765f,-0.41671222f,-0.19106972f,0.17915925f,0.06422519f,-0.12268780f,-0.00089200f,0.20942114f,-0.05989290f,0.11834038f,-0.10253417f,-0.01121222f,0.00105972f,-0.10573557f,-0.23755603f,0.08340696f,-0.01444497f,0.04661974f,0.08286719f,-0.06515565f,0.10653305f,-0.05768834f,0.01351249f,-0.03810457f,0.17836995f,0.00383590f,0.29484361f,0.08197234f,-0.34611133f,-0.02664271f,-0.24919608f,-0.03960992f,0.22354689f,-0.04033221f,0.37374568f,-0.04652340f,0.13414769f,0.09325972f,-0.17488742f,-0.00773436f,-0.03343771f,-0.03214799f,0.38628975f,0.10904884f,-0.21846066f,-0.23823792f,0.15142573f,0.12126609f,-0.04284527f,0.10944431f,-0.16494097f,0.10385083f,-0.20759249f,0.00583755f,0.12383845f,-0.28472385f,-0.73698312f,-0.09421463f,-0.03566322f,-0.17976542f,-0.11007810f,-0.03853292f,0.33240387f,-0.08565812f,-0.11646325f,-0.07733549f,0.36073536f,0.16815647f,-0.04861744f,0.19132453f,-0.41552746f,-0.18656634f,-0.35536930f,0.04440980f,-0.35851917f,-0.04065373f,-1.17216241f,0.13261360f,-0.08487086f,0.21360949f,-0.12025292f,-0.11377881f,0.35027507f,-0.12918250f,0.05077105f,0.09913529f,-0.05849138f,-0.62757415f,0.04705188f,0.12219656f,0.31091163f,0.17346230f,-0.32213616f,0.26684532f,0.08827118f,-0.47653908f,0.49898914f,0.19175662f,-0.32012311f,-0.05902050f,-0.12113480f,-0.14594865f,-0.09546936f,-0.39171201f,-0.29544544f,-0.04772364f,-0.18781328f,0.19093437f,-0.89062893f,0.03617275f,-0.11117779f,-0.18122166f,-0.10263824f,0.17680185f,0.40623319f,-0.02043014f,0.07346492f,-0.13954473f,0.28137451f,-0.25377268f,0.49349266f,0.04493427f,0.06086867f,-0.43400142f,0.07146204f,0.17638586f,-0.00861809f,0.22391669f,0.24679087f,0.10264287f,-0.13459496f,-0.20380479f,-0.04055903f,0.12008932f,0.12952937f,-0.34077317f,-0.30234364f,-0.03106461f,0.05019236f,0.09892913f,0.12021916f,-0.26340601f,-0.10023054f,0.26188311f,0.03094747f,-0.05593999f,-0.45280668f,0.02299027f,-0.40003243f,-0.16855326f,0.21029991f,0.30168238f,0.06535792f,0.14540513f,-0.02195153f,-0.37363222f,0.11201220f,-0.38816547f,0.03589004f,0.33751729f,0.04416751f,0.05164085f,0.00631938f,-0.07056718f,0.43968582f,0.29074043f,-0.16644795f,-0.17016488f,0.00278978f,0.04617615f,-0.17635581f,-0.07092462f,-0.14727019f,0.16141969f,-0.00603381f,-0.20552522f,0.06846914f,0.31728709f,0.00419823f,-0.00606237f,-0.11592829f,-0.24498214f,-0.32559386f,-0.04548151f,-0.18658286f,-0.06616358f,-0.14609562f,-0.12214325f,0.07200700f,-0.17684612f,0.32783523f,0.18503858f,-0.00258363f,0.01163205f,0.39048710f,0.07152177f,-0.11022866f,0.13675088f,0.02422916f,-0.36711100f,-0.13051909f,0.14095843f,0.06610255f,-0.02055814f,0.01290470f,0.12624006f,-0.00985151f,0.28465465f,0.13601188f,0.06627351f,-0.17220965f,-0.16849577f,-0.02819414f,0.10011928f,0.00101845f,-0.01536015f,0.04920853f,0.04266609f,-0.15547404f,-0.18091275f,-0.00456387f,0.35313591f,0.21347925f,0.11911535f,-0.07367405f,0.12950133f,-0.22297548f,0.28516087f,-0.15376522f,-0.03484665f,0.02747062f,-0.22581872f,0.02759404f,0.07518849f,0.31307399f,-0.11606433f,0.01373097f,-0.12723492f,-0.08868248f,-0.12638198f,-0.11876603f,-0.03359848f,0.03743597f,-0.08304862f,0.25493380f,0.02093545f,-0.06634469f,-0.08204760f,0.03326282f,0.06892590f,-0.07964444f,-0.42459673f,-0.08812357f,-0.06982558f,-0.07472380f,-0.11976645f,0.13625658f,-0.06906038f,-0.00663047f,-0.00243790f,-0.01612743f,0.15401058f,0.41347396f,0.05238628f,0.31859976f,0.01141694f,0.52953339f,-0.22408645f,0.82514822f,-0.06650682f,-0.12896238f,0.00009005f,0.23402117f,-0.77546382f,-0.56297845f,0.33464029f,0.03182266f,-0.04504765f,-0.14447603f,0.82861811f,0.26015896f,-0.00623149f,-0.47142178f,0.14301451f,-0.07713471f,0.02474835f,0.49032313f,0.01580116f,-0.44852418f,-0.10520766f,-0.25232553f,0.33882993f,-0.05752224f,0.12049321f,0.08240873f,-0.23684493f,0.52465111f,-0.03721884f,0.31947219f,0.05849231f,0.17360945f,0.11668980f,0.61254847f,-0.06675700f,0.14589277f,-0.03341361f,-0.12684704f,0.28488269f,-0.33339003f,-0.26042506f,0.16777672f,-0.10506284f,-0.17998116f,0.06054631f,0.26441059f,0.00827283f,-0.45216748f,0.05282034f,0.04984391f,0.11143196f,0.01634938f,0.21293475f,-0.42620346f,-0.32622004f,0.15617985f,0.33864635f,-0.00050880f,-0.27561888f,-0.46257839f,0.14777286f,-0.29565659f,0.10744890f,-0.17201161f,0.02903625f,-0.15915374f,0.34437802f,-0.02084309f,0.01027216f,0.19502659f,-0.22866558f,-0.07399513f,0.16977338f,-0.06376470f,-0.18769063f,-0.09214390f,-0.20222308f,0.12187611f,-0.39936250f,0.35190776f,-0.13263564f,0.03287980f,0.01321378f,0.02960856f,-0.19417772f,0.03215639f,0.05175158f,0.28434956f,-0.09346642f,0.20977938f,-0.53845179f,-0.34706831f,0.00316928f,0.20317951f,0.30180088f,-0.10334892f,-0.09000513f,0.08845738f,0.10867543f,0.09917801f,0.06623002f,-0.57064658f,0.13178989f,-0.23627381f,-0.23518890f,0.03278917f,0.24190392f,0.03009125f,-0.08630389f,-0.25132012f,-0.02498378f,0.56859887f,0.03052142f,0.10577551f,-0.22841445f,0.20252423f,0.03881172f,0.26010504f,-0.19196193f,-0.62286258f,0.23234145f,0.21208452f,0.33171254f,0.21612833f,-0.13543515f,-0.10559586f,0.28384283f,-0.12909876f,-0.05384371f,-0.23133603f,-0.07581541f,0.37487903f,-0.27558959f,0.19762127f,0.08388582f,-0.21902323f,0.03676720f,0.03202444f,-0.09094061f,0.15724163f,-0.03792113f,0.02998163f,-0.27779138f,-0.09993526f,0.00342367f,-0.18562037f,0.08619568f,-0.18897018f,0.27853742f,-0.31299800f,-0.16967471f,0.20777380f,-0.41331804f,-0.00411992f,-0.27197334f,-0.53786886f,0.20272006f,0.21588016f,-0.30585909f,-0.04275299f,-0.12507956f,-0.37115416f,0.08547772f,-0.38546297f,-0.06851677f,-0.07293310f,0.21929044f,-0.31080732f,-0.45833153f,-0.06534047f,0.10199389f,0.37606078f,0.20791891f,-0.09392028f,0.23437859f,0.06714065f,-0.02179287f,-0.12112826f,-0.10691246f,-0.10418853f,0.18923412f,-0.07822432f,-0.07729433f,0.08059765f,0.20291576f,0.01323923f,-0.10195886f,0.44877321f,-0.04184389f,0.04681806f,0.54296684f,0.44330892f,-0.01576873f,-0.35305196f,-0.18572198f,0.02170847f,0.26853496f,0.32942185f,-0.10555074f,0.61087811f,0.05381751f,0.41194448f,0.66824174f,0.11209319f,-0.10476340f,-0.04186146f,-0.02184953f,0.06620539f,-0.20978296f,0.24341625f,0.29835817f,-0.20197408f,0.17936707f,-0.35471228f,0.21521886f,0.88162333f,-0.07151411f,-0.21655464f,-0.33393720f,-0.02283051f,0.03217396f,0.08524524f,-0.20217068f,-0.02277584f,0.20871049f,0.04432070f,0.08599915f,0.05954475f,-0.02704924f,-0.07394073f,0.39371979f,0.08055012f,0.00433768f,0.07675780f,-0.11118026f,-0.14528088f,-0.01095795f,-0.03586934f,-0.06694661f,0.09260353f,-0.06850094f,-0.14345320f,0.08517920f,0.27677464f,-0.01924003f,-0.09841221f,0.27203301f,0.11971577f,-0.03522545f,-0.15457143f,-0.08732394f,0.01994617f,-0.28470293f,0.13603382f,-0.17527078f,-0.51440150f,0.03877378f,0.46786827f,0.31389099f,0.04970620f,-0.24243082f,-0.06279870f,-0.35748482f,0.03972499f,0.13811851f,-0.61147207f,-0.00800992f,-0.08441803f,-0.04039462f,0.13558330f,0.09897070f,-0.10162141f,-0.04417641f,-0.29912144f,-0.24681421f,0.06182092f,-0.17960951f,-0.16637956f,-0.06260318f,0.25271434f,-0.00687224f,0.09272004f,-0.33623898f,-0.24924682f,-0.05282292f,0.08461334f,-0.13210081f,-0.09485384f,0.11751463f,-0.12179615f,0.07754372f,0.00294796f,-0.10683237f,-0.00220545f,-0.22079127f,-0.00473596f,0.50801319f,0.14924230f,0.05234027f,-0.38886276f,-0.12576132f,0.16211122f,-0.02026942f,-0.85539389f,0.07117448f,-0.33977535f,0.08913875f,0.22602956f,-0.40448362f,0.10740955f,-0.04445960f,-0.22120892f,0.00426884f,0.20322420f,-0.18655102f,-0.38225001f,0.06419861f,0.02344404f,-0.05911044f,-0.06868486f,-0.08385065f,0.03934645f,-0.01685950f,-0.22857627f,-0.01667240f,0.19936572f,-0.48192036f,-0.18351445f,0.18639366f,-0.05225468f,0.12185188f,-0.23749118f,-0.27981612f,-0.18500163f,-0.09810461f,-0.44916576f,-0.04544185f,0.06394920f,-0.08093198f,0.07293918f,0.15678173f,-0.67623466f,0.02650927f,-0.08687615f,0.15661402f,0.03116399f,-0.30995208f,-0.03576131f,-0.10144708f,-0.08248890f,0.08409749f,0.02967738f,-0.06271991f,0.36486074f,0.23100795f,-0.01643977f,-0.10347413f,-0.00245388f,0.10322297f,-0.05986568f,0.10191765f,-0.10841554f,-0.00294120f,-0.12899113f,-0.43765828f,-0.06581707f,0.03018453f,0.10310794f,0.12138014f,0.04713139f,-0.09189655f,-0.14509171f,0.15839806f,0.22804286f,-0.12612255f,-0.25833422f,-0.32107648f,0.03641279f,-0.26088905f,0.08475956f,-0.11767905f,-0.01843082f,0.20544188f,0.04814692f,-0.04575453f,-0.28667840f,0.02685401f,0.19147901f,0.17939845f,0.13593772f,-0.27463639f,0.05308666f,0.23196109f,0.31864151f,-0.09801213f,0.20034972f,0.36913145f,-0.23746151f,-0.36275330f,-0.14740296f,0.00621940f,0.37917355f,0.06520970f,0.11010878f,0.03738478f,0.03290830f,0.43277338f,0.04726510f,0.20426808f,0.17839138f,0.16903940f,-0.05479796f,0.15133861f,-0.11729513f,0.25220895f,-0.19798698f,0.31194571f,-0.01121988f,0.06508016f,0.19134644f,0.10211361f,-0.16102433f,0.03135895f,0.30482444f,-0.09065837f,0.29387578f,0.19287044f,-0.16903606f,0.11888560f,0.33166033f,0.13916695f,-0.05869585f,-0.05821956f,0.01260122f,0.08811728f,-0.29357871f,0.15685342f,0.18983990f,0.07050374f,-0.00306080f,0.14921860f,-0.05979597f,0.31143138f,0.20731753f,-0.07690985f,-0.17840804f,-0.00984903f,-0.20099953f,-0.12836947f,0.03649083f,-0.05512063f,0.08648597f,-0.24014735f,0.14654146f,0.04554097f,0.04629856f,-0.06492276f,-0.04728414f,0.24228956f,0.17376941f,-0.22250949f,-0.02421068f,-0.29250666f,-0.00621494f,0.07884344f,-0.15126765f,0.16943417f,0.21166065f,0.29781705f,0.03946933f,-0.14481623f,0.05904279f,0.14167345f,0.15929464f,-0.34075499f,-0.34900296f,-0.02071034f,0.10568188f,-0.00129395f,0.16445829f,-0.08787348f,-0.22252324f,-0.27066183f,0.13054058f,0.04213640f,0.02437806f,-0.26966193f,0.09912196f,-0.65937191f,0.18230756f,-0.07079853f,0.07127589f,-0.00114190f,-0.07732038f,-0.56918406f,-0.03915469f,-0.65199393f,0.28167984f,0.12261564f,-0.22095276f,-0.27189845f,-0.22277261f,-0.03460720f,0.00992928f,0.19495890f,-0.16033061f,-0.11217554f,0.12173793f,-0.14981847f,0.23350535f,-0.50052893f,-0.08646912f,0.22759230f,-0.36989161f,0.21529877f,0.17149237f,0.48486310f,0.14852467f,-0.38580519f,-0.24484783f,-0.27500948f,0.38457811f,-0.29337445f,-0.15123928f,0.37067011f,0.22475168f,-0.33564234f,-0.11106647f,-0.51060796f,-0.06919554f,0.11911685f,-0.04279874f,-0.20268974f,0.13432480f,0.32515082f,-0.34723747f,-0.11829757f,0.13981965f,-0.03718255f,-0.06778355f,0.24814518f,0.07564861f,-0.64163339f,-0.26316738f,0.02524953f,-0.05683554f,0.20566115f,-0.05501156f,0.07888968f,0.15927906f,-0.14200467f,0.04758904f,0.05199122f,0.00847013f,0.00457238f,-0.12197030f,0.13975835f,0.12143657f,0.27719879f,0.21988136f,-0.04821145f,0.07625556f,-0.00179179f,-0.04281213f,0.11585894f,0.02050527f,0.02226943f,-0.23142534f,0.33072272f,0.02778834f,-0.17251053f,0.01642384f,0.41878787f,-0.00182022f,-0.18919785f,0.07355626f,0.18971744f,-0.06046402f,0.17138733f,0.27663210f,0.05154785f,0.05282521f,-0.12419952f,-0.19701558f,-0.03567205f,0.22277573f,0.09761083f,0.04103590f,-0.10687882f,-0.04861025f,0.14625229f,0.17276302f,0.05757209f,0.04066647f,-0.37810835f,0.04997667f,-0.26150659f,-0.10810851f,0.12677982f,0.19644268f,-0.18037362f,0.10774177f,0.21213846f,0.30276051f,-0.00842657f,-0.06846026f,-0.10067804f,0.06200583f,-0.09433071f,-0.12073360f,-0.10136721f,-0.06403022f,0.02151954f,0.10213023f,0.16128638f,-0.44350174f,-0.04770025f,-0.04611843f,-0.13638748f,0.04948243f,0.04750044f,-0.07558832f,0.08505773f,0.03301314f,0.01035687f,0.11158229f,0.02749486f,0.13578992f,-0.20683709f,-0.01521118f,0.26277161f,0.19534938f,-0.02248291f,-0.15694836f,-0.03131975f,0.08688317f,-0.40350264f,-0.04287343f,-0.12071325f,-0.11895600f,0.08567218f,-0.03926030f,-0.13438492f,-0.01208181f,0.09301806f,-0.20703974f,0.11372985f,-0.05434559f,0.06233744f,0.07218183f,0.05647082f,0.01357353f,0.30274206f,0.04934200f,0.02688734f,-0.20251927f,0.02132095f,-0.04850369f,0.11665986f,0.04610166f,-0.09532291f,-0.11658186f,0.12692538f,0.30690441f,0.02429467f,-0.10876454f,0.20307581f,-0.18472101f,-0.01742571f,0.09671801f,0.06927314f,0.12194888f,0.23492676f,-0.21611622f,-0.03853336f,-0.13481912f,-0.18751246f,0.07197574f,0.07725844f,-0.39400628f,1.01222658f,-0.58417696f,-0.18621780f,-0.31450495f,-0.14154631f,-0.11926613f,0.69102496f,-0.05480206f,0.37755784f,0.07412498f,0.06391659f,0.21505965f,0.13909952f,0.42787251f,-0.44888616f,0.13425101f,0.09183515f};
static constexpr float bias[]={0.05601831f,0.02150884f,-0.04421280f,0.04250307f,0.01344066f,0.02055592f,0.00941840f,0.03275838f,0.03477534f,0.06168362f,0.04776833f,-0.07005416f,-0.02249742f,0.00897214f,-0.02830906f,0.05893885f,0.05283241f,0.02453880f,-0.03878900f,0.00162481f,-0.07661558f,-0.06053075f,-0.07390644f,0.00991238f,0.03282793f,0.02385745f,0.00947849f,-0.01027654f,0.05082902f,-0.02805068f,-0.01462084f,0.02234788f};
static constexpr float U[]={0.12690710f,0.77238524f,0.50551176f,-0.11206286f,0.40443709f,0.46050915f,0.74060011f,-0.03396375f,-0.50146103f,-0.10353430f,0.06668931f,0.10545809f,0.23241065f,0.26757014f,0.34845600f,-0.76373458f,-0.32534435f,0.56512481f,-0.18618847f,0.13491175f,0.20104492f,-0.23319483f,0.15121236f,-0.23239094f,0.05185370f,0.13307336f,-0.11913835f,0.08316574f,-0.42276329f,0.10230383f,-0.17033206f,0.11120142f};
static constexpr float base[]={-0.06015030f};
inline float value(const leaf::Row& row) {
    float h[32];
    std::copy_n(bias,32,h);
    for(int i=0;i<44;++i) for(int j=0;j<32;++j) h[j]+=row[i]*W[i*32+j];
    float score=base[0];
    for(int j=0;j<32;++j) score+=std::max(0.f,h[j])*U[j];
    return std::tanh(score);
}
}

inline float leafValue(const dart::Game& g,int seat,int expert) {
    if(expert==0) return 0;
    auto row=leaf::describe(g,seat);
    switch(expert) {
        case 1: return result::value(row);
        case 2: return survive::value(row);
        case 3: return tactics::value(row);
        default: return 0;
    }
}





using FeatureRow=std::array<double,30>;
struct RelativeView {
    double x,y,dx,dy;
    double along(double a,double b) const {return a*dx+b*dy;}
    double across(double a,double b) const {return b*dx-a*dy;}
};
inline RelativeView relativeView(const dart::Obs& o) {
    const auto &e=o.p[1-o.seat],&p=o.me();
    double x=p.x-e.x,y=p.y-e.y,r=std::max(1.,std::sqrt(x*x+y*y));
    return {double(e.x),double(e.y),x/r,y/r};
}
inline FeatureRow features(const dart::GameInfo& gi,const dart::Obs& o) {
    const int them=1-o.seat;
    const auto &e=o.p[them],&p=o.me();
    auto v=relativeView(o);
    FeatureRow f{};
    int i=0;
    auto add=[&](double z){f[i++]=std::clamp(z,-4.,4.);};
    add(v.along(p.x-e.x,p.y-e.y)/6000);
    add(v.along(e.vx,e.vy)/250); add(v.across(e.vx,e.vy)/250);
    add(v.along(p.vx,p.vy)/250); add(v.across(p.vx,p.vy)/250);
    add(v.along(e.ax,e.ay)/1000); add(v.across(e.ax,e.ay)/1000);
    add(e.st==dart::S_DASH); add(e.st==dart::S_STUN); add(e.st==dart::S_FREE);
    add(e.timer/8.); add(e.cd/20.); add(p.cd/20.);
    add(o.d[them].st==dart::D_HAND); add(o.d[o.seat].st==dart::D_HAND);
    add((o.d[them].st==dart::D_GROUND || dart::dart_flying(o.d[them].st)));
    add(v.along(o.d[them].x-e.x,o.d[them].y-e.y)/3500.);
    add(v.across(o.d[them].x-e.x,o.d[them].y-e.y)/3500.);
    add(v.along(gi.M().width()/2-e.x,gi.M().height()/2-e.y)/4000.);
    add(v.across(gi.M().width()/2-e.x,gi.M().height()/2-e.y)/4000.);
    for(int j=0;j<8;++j) {
        double angle=j*0.7853981633974483, a=std::cos(angle), b=std::sin(angle);
        double dx=v.dx*a-v.dy*b,dy=v.dy*a+v.dx*b,space=0;
        for(int k=1;k<=5;++k) {
            auto x=std::lround(e.x+dx*k*420),y=std::lround(e.y+dy*k*420);
            if(!dart::standable(gi,x,y,o.t+k) || dart::circle_hits_wall(gi.M(),gi.cfg.body_r,x,y)) break;
            space+=.2;
        }
        add(space);
    }
    add(p.st==dart::S_RECALL); add(std::min(1.,double(o.t)/gi.cfg.col_start));
    return f;
}

static constexpr float inputWeights[]={
    0.202375f,0.417606f,0.571710f,-0.458262f,-0.328271f,-0.048555f,-0.275899f,0.762407f,
    0.369383f,0.176642f,0.305833f,-0.066436f,-0.307635f,0.030036f,0.410421f,0.018080f,
    0.034848f,0.020169f,-0.262668f,0.055939f,0.361986f,0.456555f,0.016791f,0.400475f,
    0.332842f,-0.409954f,-0.190105f,0.301558f,0.607006f,-0.423121f,0.060340f,-0.115646f,
    -0.726743f,0.597983f,-0.450026f,-0.081812f,0.187652f,-0.245558f,-0.001268f,0.189166f,
    0.138463f,0.087136f,-0.171315f,-0.135824f,-0.060085f,0.536286f,0.004764f,0.336215f,
    -0.188762f,0.172378f,0.114109f,-0.374087f,0.066002f,0.484437f,-0.010956f,-0.493199f,
    -0.179873f,0.028427f,0.055509f,0.058604f,-0.267177f,0.174331f,-0.176795f,-0.280111f,
    0.191488f,-0.376908f,-0.204740f,0.310029f,-0.287631f,0.161613f,0.051725f,0.190840f,
    -0.196400f,-0.292021f,0.444778f,-0.156042f,-0.027221f,0.455617f,0.301293f,-0.368829f,
    -0.217132f,0.615681f,0.103460f,-0.195056f,0.181677f,0.755224f,0.901827f,-0.327409f,
    0.610038f,0.117314f,0.120773f,0.065501f,0.254002f,0.148385f,0.583979f,0.046949f,
    0.558121f,0.059631f,0.166000f,-0.051663f,-0.272645f,0.207854f,-0.059095f,-0.386176f,
    -0.450408f,-0.019087f,-0.050781f,-0.235487f,0.044494f,1.052495f,0.409807f,-0.463942f,
    0.314778f,0.060642f,-0.393121f,-0.048496f,0.000901f,0.790786f,0.859340f,0.065651f,
    0.371008f,-0.353158f,0.423196f,-0.169228f,-0.199458f,-0.015207f,-0.998769f,-0.034989f,
    -0.022036f,0.076295f,0.005163f,-0.043789f,0.332827f,0.389038f,-0.046565f,-0.042580f,
    0.013294f,-0.100010f,0.192038f,0.108075f,-0.001120f,-0.470485f,-0.423989f,0.511792f,
    0.140436f,0.011105f,0.112185f,-0.463887f,-0.428655f,0.334348f,-0.231226f,-0.029056f,
    0.226142f,-0.084392f,-0.024490f,-0.404808f,0.622008f,0.189477f,0.057589f,0.048573f,
    -0.083093f,-0.043786f,-0.009065f,-0.226682f,0.047757f,-0.027562f,0.039144f,0.020294f,
    -0.662408f,0.092660f,0.058036f,0.056088f,0.474912f,-0.090577f,0.028445f,-0.154764f,
    -0.007429f,0.612788f,-0.323269f,-0.131822f,-0.482341f,-0.120707f,0.233363f,0.002261f,
    0.260261f,-0.018608f,-0.141918f,0.290706f,-0.134836f,-0.285846f,-0.108290f,-0.022729f,
    0.275936f,-0.127175f,0.145355f,0.189959f,0.596833f,0.110517f,-0.224490f,0.183863f,
    -0.181084f,-0.584127f,0.344941f,0.441882f,-0.066402f,0.063045f,0.198399f,0.341306f,
    -0.054847f,0.394469f,-0.121760f,-0.159088f,0.342650f,0.336068f,-0.149268f,-0.302132f,
    -0.192843f,0.017860f,0.098738f,0.040140f,0.570468f,-0.114275f,-0.273153f,0.095211f,
    0.775607f,-0.257004f,-0.246307f,-0.209198f,-0.579219f,-0.524038f,0.213243f,-0.225665f,
    -0.049847f,-0.227576f,-0.292719f,0.187401f,0.291716f,0.223968f,0.139570f,-0.163360f,
    -0.519104f,-0.182941f,0.487170f,0.477995f,0.605779f,0.690220f,0.052404f,-0.549488f,
    0.348519f,-0.274246f,0.305579f,-0.367490f,0.080146f,-0.502699f,-1.175590f,-0.130189f,
    0.056006f,-0.878809f,0.374646f,-0.645392f,-0.124752f,-0.497844f,0.294884f,0.801042f,
    0.292074f,0.025425f,0.936609f,-1.039714f,-0.157159f,0.099531f,0.508411f,0.343990f,
    0.298385f,-0.265967f,-0.630361f,0.065650f,-0.685246f,-0.443158f,-0.613704f,0.784921f,
    -0.177554f,-0.120549f,0.849104f,-0.127476f,-0.115008f,-0.373867f,0.283040f,0.282829f,
    -0.302403f,0.858132f,0.439496f,-0.014430f,-0.180748f,-0.083086f,-0.965444f,-0.510243f,
    -0.779662f,-0.715788f,-0.272626f,-0.392549f,0.468290f,0.982351f,0.774905f,-0.850336f,
    0.916394f,-0.890723f,0.489152f,1.501522f,-0.440376f,-0.744535f,-0.443852f,-1.225065f,
    0.029940f,-0.520538f,0.478388f,1.231422f,-0.076287f,-0.002974f,-0.916177f,-0.911179f,
    -0.329950f,-0.850673f,0.204081f,0.282886f,0.950282f,-0.214696f,0.024533f,1.956831f,
    -0.276541f,0.248586f,0.145520f,0.191192f,0.083686f,-1.149267f,-1.731746f,-0.764123f,
    -0.183306f,-0.238266f,0.027553f,0.298452f,-0.002726f,0.331197f,0.259127f,0.081588f,
    -0.746325f,-0.512419f,0.698179f,0.192531f,-0.141742f,-0.007777f,0.168428f,-0.266884f,
    0.299488f,0.148340f,0.334967f,0.168486f,-0.409272f,0.322826f,-0.938190f,0.173937f,
    0.226728f,-0.645743f,0.614512f,0.195219f,0.215437f,0.619959f,0.172980f,0.288592f,
    0.102945f,0.823001f,1.105415f,-0.290901f,-0.088897f,1.099035f,-0.122163f,-1.209036f,
    0.456303f,-0.107201f,0.597976f,0.148425f,-0.300814f,0.399258f,0.290438f,-0.759041f,
    0.607807f,-0.466097f,0.227963f,-0.946449f,0.268976f,-0.194045f,-0.017564f,0.072442f,
    1.032995f,-0.168783f,-0.921070f,-0.686686f,0.408780f,-0.003816f,1.496709f,0.274511f,
    -0.574222f,-0.305485f,-0.579838f,1.072428f,0.676608f,-1.202069f,0.493592f,0.683639f,
    -0.312065f,1.236971f,0.013562f,0.216283f,-0.275331f,0.528923f,0.185003f,-0.254473f,
    0.674708f,0.075341f,-0.212953f,-0.359622f,-0.231982f,0.041222f,-1.182472f,-0.366686f,
    -0.375832f,0.396526f,0.437066f,0.451539f,-0.971193f,-0.519019f,0.503718f,-0.035118f,
    -0.432788f,-0.145174f,-0.092259f,-0.006424f,0.078111f,-0.094143f,0.002906f,0.052235f,
    -0.016235f,0.114504f,0.280247f,0.233089f,-0.265853f,-0.202103f,0.301582f,-0.028566f,
    0.013913f,-0.303417f,0.210282f,0.335110f,0.150598f,0.063297f,0.193849f,-0.176934f,
    0.051895f,-0.124159f,0.225141f,-0.329309f,-0.081105f,0.138746f,0.518966f,0.244008f,
    0.045994f,-0.112601f,0.174388f,-0.102982f,0.084283f,-0.020872f,0.110091f,-0.182295f,
    0.292180f,-0.146545f,0.207038f,0.581511f,0.278860f,0.011295f,-0.060530f,0.187292f,
    -0.463133f,0.326834f,-0.004896f,-0.006990f,0.278493f,-0.985681f,0.177178f,0.819404f,
    -0.329056f,-0.448181f,0.042307f,-0.273272f,-0.163947f,-0.123344f,1.271739f,0.027367f,
    -0.426926f,0.578554f,0.512381f,0.795915f,-0.242870f,-0.346700f,-0.068302f,-1.651751f,
    -0.038663f,0.881428f,-0.730200f,-0.254034f,-0.297610f,0.392035f,0.085858f,0.294657f,
    -0.416486f,-0.769809f,-1.016816f,-0.049361f,0.303790f,-0.464967f,-0.373568f,0.174823f,
    -0.903727f,-0.338749f,-0.900773f,0.327606f,0.488781f,0.752739f,-0.169529f,-0.197333f,
    0.365417f,0.540589f,-0.059580f,0.265068f,0.078659f,-0.368406f,-0.589208f,0.044224f,
    0.174100f,0.372133f,0.140844f,0.244719f,-1.092560f,-0.080349f,0.291345f,-0.045182f,
    -0.264432f,-0.104888f,0.054959f,0.932316f,0.383156f,0.153619f,-0.233630f,-0.096479f,
    0.342558f,-0.513000f,0.033372f,-0.104481f,-0.052511f,1.069750f,0.315418f,0.378407f,
    -0.792114f,0.297467f,0.815129f,0.009661f,0.423625f,0.038464f,0.844212f,-1.265207f,
    -0.283281f,-0.124595f,0.281917f,-0.182575f,0.192956f,0.217562f,0.568169f,-0.338992f,
    -0.304871f,-0.193845f,-0.162914f,-0.302309f,0.233332f,-0.734620f,0.006923f,0.117608f,
    -0.148062f,0.224339f,-0.062874f,0.316318f,0.309359f,-0.105037f,-0.268951f,-0.333185f,
    -0.029034f,0.105307f,0.058195f,0.013867f,0.378586f,0.477108f,-0.158612f,-0.325163f,
    -0.099428f,0.632871f,-0.004021f,0.295401f,-0.494684f,0.310912f,0.318596f,-0.215064f,
    0.387601f,-0.431668f,-0.011555f,-0.019037f,0.945457f,0.025620f,-0.304132f,-0.229935f,
    -0.525074f,-0.035281f,-0.138918f,-0.437364f,0.436019f,0.738742f,0.060597f,-0.025045f,
    -0.175741f,-0.312990f,-0.127920f,-0.093121f,0.101378f,0.120399f,-0.132836f,0.149037f,
    0.156025f,-0.085301f,0.193598f,-0.320291f,0.427249f,-0.147343f,-0.401799f,-0.496112f,
    0.401485f,-0.287035f,-0.260105f,0.052939f,-0.351635f,0.184781f,0.159731f,-0.020083f,
    -0.290632f,0.426851f,0.471906f,0.180079f,0.169486f,0.237992f,-0.047677f,0.100232f,
    -0.174198f,0.435034f,0.536663f,0.173630f,-0.085729f,0.226987f,-0.139073f,0.184546f,
    0.611193f,-0.081947f,0.159998f,0.160150f,-0.000299f,0.096174f,-0.173282f,0.032069f,
    -0.445748f,0.019991f,-0.236271f,-0.065036f,-0.123366f,0.237001f,-0.221681f,-0.342552f,
    0.109402f,1.121322f,0.330182f,0.087728f,-0.649686f,-0.159986f,-0.053010f,-0.203999f,
    -0.211657f,-0.427354f,-0.588456f,-0.292427f,-0.193953f,0.164990f,0.401397f,-0.089862f,
    0.072853f,0.467372f,0.339871f,0.282613f,0.078645f,0.076881f,0.005266f,0.336663f,
    -0.109979f,0.036058f,0.471862f,-0.220952f,0.094617f,-0.021642f,0.699289f,0.074012f,
    -0.279579f,-0.010606f,0.153674f,-0.340548f,-0.070311f,-0.211907f,0.226385f,-0.231646f,
    0.199652f,0.122821f,0.351616f,0.095456f,0.477570f,-0.436527f,0.154093f,0.335499f,
    -0.024784f,0.074616f,-0.082586f,0.056088f,0.270703f,0.267762f,0.167574f,0.222443f,
    -0.190376f,-0.162843f,-0.068618f,-0.269723f,0.205093f,0.035045f,0.238371f,-0.152960f,
    0.077652f,-0.603032f,0.249447f,-0.030300f,-0.308451f,-0.086987f,0.230613f,0.286262f,
    0.812490f,-0.250130f,-0.079197f,0.102644f,0.329578f,-0.025643f,-0.025922f,0.029712f,
    -0.470569f,-0.245604f,0.117960f,1.002885f,-0.002008f,0.154072f,0.537238f,0.869066f,
    -0.163892f,0.277619f,0.301379f,0.128702f,0.048847f,-0.708452f,0.015310f,0.472624f,
    0.062440f,-0.479411f,-0.251295f,-0.073763f,0.926746f,-0.275535f,0.030457f,-0.281502f,
    -0.339656f,0.017919f,-0.100659f,-0.825459f,0.233727f,0.024795f,0.198141f,-1.537071f,
    -0.874894f,0.009542f,0.029623f,0.056261f,-0.240468f,-0.152119f,0.199158f,0.161151f,
    0.659328f,-0.178682f,0.013594f,-0.019631f,0.384090f,0.029674f,-0.188060f,0.252908f,
    0.001386f,-0.180348f,-0.057767f,0.587701f,-0.336544f,0.473720f,-0.379317f,0.086056f,
    -0.160124f,-0.295673f,-0.265203f,0.266151f,-0.641199f,0.121568f,1.075866f,0.362260f,
    0.306223f,-0.445823f,-0.007075f,-0.160840f,-0.478241f,0.012347f,-0.010952f,-0.417832f,
    -0.626879f,0.370190f,0.173147f,0.213620f,0.273751f,0.365730f,-0.204340f,0.888608f,
    -0.137301f,0.235702f,-0.032561f,-0.010622f,-0.126789f,-0.495167f,-0.196580f,-0.271863f,
    -0.262109f,0.481692f,0.100911f,0.530504f,0.366822f,0.232424f,-0.326617f,0.253713f,
    -0.087189f,0.345906f,0.246050f,0.173581f,-1.736625f,0.899788f,-0.279505f,0.353128f,
    0.343530f,1.212202f,1.051024f,0.425029f,0.222333f,0.130216f,-0.389113f,0.288630f,
    0.007515f,-0.426886f,0.100595f,0.272123f,0.385622f,0.860926f,-0.228927f,0.442018f,
    -0.027724f,0.345573f,0.106374f,0.118898f,0.144779f,0.226774f,-0.454958f,0.121766f,
    0.083000f,-0.213823f,-0.896204f,0.130613f,0.385124f,-0.542523f,0.369058f,-0.542684f,
    0.648125f,-0.236664f,-0.976819f,0.472396f,0.247237f,0.251459f,-0.176958f,-0.192246f,
    0.093170f,0.672963f,-0.245386f,0.104913f,0.030992f,0.204900f,0.906843f,0.442293f,
    -1.383376f,-1.649672f,-0.313268f,-1.566594f,-0.509017f,-0.109494f,-1.217869f,-1.298823f,
    0.464557f,-0.012953f,-1.256380f,-0.787214f,-0.429868f,-0.277632f,-0.280698f,0.063502f,
    0.830250f,-0.196183f,-1.550015f,-1.166650f,0.377231f,0.840902f,-0.277956f,0.219226f,
    0.637226f,0.172355f,0.130667f,0.178876f,-0.199572f,-1.535369f,0.381766f,-0.267489f,
    0.140795f,-0.604880f,-0.018141f,0.386926f,0.977292f,-0.156499f,-1.259225f,-0.023451f,
    0.396095f,-2.330246f,0.851547f,-0.504389f,0.095884f,0.652222f,0.507638f,-0.958412f,
    0.012239f,0.358339f,-0.117894f,0.169753f,-0.072591f,-0.242576f,0.134132f,-0.525873f,
    0.242320f,0.754085f,-0.693293f,-0.313960f,-0.334664f,0.105181f,-0.113250f,-0.048980f,
    -0.300934f,-0.266978f,-0.496353f,-0.145026f,-0.211518f,-0.350622f,-0.171207f,0.028292f,
    -0.197884f,0.205260f,0.301772f,-0.143132f,-0.290804f,-0.288481f,-0.314868f,-0.221153f,
    0.272701f,0.098235f,0.227232f,-0.324879f,0.014666f,0.387842f,-0.113358f,-0.114217f,
    0.109882f,-0.350365f,-0.048798f,-0.237686f,0.088357f,-0.252890f,0.226966f,-0.407205f,
    0.041107f,-0.607444f,-0.670857f,0.212212f,0.178101f,-0.020204f,-0.351214f,-0.020705f,
    -0.209251f,0.242644f,-0.355057f,-0.187243f,0.304920f,-0.009173f,0.023378f,-0.143625f,
    -0.177915f,-0.444960f,-0.190989f,-0.358595f,0.133908f,-0.076822f,-0.283911f,-0.261715f,
    -0.296737f,-0.157257f,0.071354f,-0.077607f,-0.065102f,-0.339377f,-0.137631f,-0.109053f,
    -0.038035f,-0.044989f,0.116612f,-0.095377f,0.360420f,-0.181694f,-0.171369f,0.178929f,
    0.312140f,-0.111624f,0.405450f,-0.129677f,0.078409f,0.462847f,-0.167691f,-0.362369f,
    0.568757f,-0.418936f,-0.146449f,0.427357f,0.036926f,0.643396f,-0.242862f,0.285056f,
    -0.035435f,0.013703f,-0.406946f,-0.112963f,0.660899f,-0.163700f,0.425842f,0.016744f,
    -0.128195f,0.501366f,-0.528191f,-0.659887f,-0.045155f,-0.005396f,-0.258732f,-0.483403f,
    -0.197437f,0.608714f,0.008987f,0.329031f,0.277201f,-0.177901f,-0.330944f,-0.298176f,
    0.288456f,0.027492f,-0.017249f,0.134016f,-0.083985f,-0.120325f,-0.466486f,-0.210616f,
    -0.000065f,0.128080f,-0.005469f,-0.189336f,0.338812f,-0.058229f,0.225854f,-0.731245f,
    -0.075192f,0.181696f,-0.451130f,-0.268212f,0.122942f,0.030257f,0.031502f,-0.123762f,
    0.226124f,0.188169f,-0.100865f,-0.299573f,-0.276990f,-0.187186f,0.136481f,-0.043179f,
    0.382621f,0.112459f,0.023471f,-0.379656f,-0.281765f,-0.104207f,-0.095776f,-0.218123f,
    0.004599f,0.166008f,-0.143124f,0.136963f,0.098991f,-0.056573f,-0.482140f,-0.387908f,
    0.384712f,0.002870f,-0.385314f,0.349469f,0.129341f,0.019658f,-0.167731f,-0.465868f,
    0.049819f,-0.464206f,0.163346f,-0.321965f,-0.070544f,0.296623f,-0.503588f,-0.131851f,
    0.228508f,0.199963f,-0.010766f,-0.042318f,-0.017988f,-0.111697f,-0.258905f,-0.100918f,
    0.025966f,0.236081f,0.681393f,-0.197070f,-0.048435f,-0.027571f,-0.133843f,-0.159931f,
    -0.312817f,0.454759f,-0.094174f,0.103742f,-0.086151f,0.216612f,0.003490f,-0.193100f,
    0.155948f,0.021918f,-0.121261f,0.002523f,-0.049219f,0.066325f,-0.380248f,-0.114955f,
    -0.076629f,0.036395f,-0.021053f,-0.009999f,0.007257f,0.370783f,0.323707f,0.282969f,
    -0.493536f,0.025027f,-0.096651f,-0.148698f,-0.132524f,0.296976f,-0.063034f,0.276486f,
    0.534382f,0.373935f,0.092227f,0.595338f,-0.028095f,-0.441656f,0.083350f,-0.296172f,
    -0.092944f,0.128004f,-0.100395f,0.147208f,0.685623f,-0.455129f,0.064719f,-0.002956f,
    -0.643979f,-0.283034f,0.396324f,-0.212709f,-0.237324f,0.073085f,-0.093700f,0.013084f,
    0.222114f,-0.271322f,-0.045218f,-0.039413f,-0.193924f,0.119070f,-0.528526f,-0.050980f,
    -0.294195f,0.281857f,-0.577235f,-0.378524f,-0.299630f,0.357722f,0.388041f,0.017821f,
    -0.220783f,0.358243f,-0.223263f,0.302477f,-0.227845f,-0.155867f,0.003119f,-0.093992f,
    -0.173469f,-0.185024f,0.259009f,0.181601f,0.025298f,-0.135633f,0.074083f,-0.467325f,
    0.065224f,0.368254f,-0.348935f,-0.055535f,0.215818f,0.008722f,0.354370f,0.233317f,
    -0.353489f,-0.218461f,-0.087559f,0.262059f,-0.281083f,0.006422f,-0.362274f,0.184706f,
    0.091986f,0.180908f,0.330665f,-0.205879f,-0.225327f,0.143688f,-0.012906f,-0.072230f,
    0.097425f,0.318773f,-0.051449f,-0.255667f,-0.302338f,0.075283f,0.307571f,-0.223138f,
    0.008982f,0.249653f,-0.427087f,0.424240f,0.338243f,-0.295175f,-0.100467f,0.070779f,
    -0.378973f,0.139247f,-0.329700f,0.098881f,-0.370820f,0.063430f,0.323750f,-0.090082f,
    -0.606924f,0.177947f,-0.425417f,-0.149197f,-0.018308f,-0.065571f,0.091215f,0.248329f,
    0.014739f,-0.186556f,0.020969f,-0.183504f,0.156040f,-0.441109f,0.201350f,-0.413467f,
    -0.576612f,0.296564f,-0.211906f,0.158864f,-0.306888f,0.112651f,-0.345829f,-0.117060f,
    0.100389f,0.197624f,-0.177642f,-0.029596f,0.175441f,-0.008970f,0.325150f,-0.531967f,
    0.656681f,0.194279f,0.278468f,-0.070176f,-0.366489f,-0.337125f,-0.064894f,-0.680794f,
    0.340205f,-0.945201f,-0.408083f,-0.548864f,0.896528f,-0.894138f,0.069727f,-0.042505f,
    0.082267f,0.387016f,-0.202159f,-0.287375f,0.517239f,0.213547f,-0.415945f,1.122145f,
    0.345208f,-0.359585f,-0.365149f,0.130229f,-0.098391f,-0.125958f,0.161847f,-0.469144f,
    -0.713667f,-0.453482f,-0.074958f,-0.314964f,-0.468468f,-0.202563f,-0.189015f,-0.223858f,
    -0.356253f,0.120429f,-0.692019f,-0.345437f,-0.286753f,0.160771f,0.117484f,0.159685f,
    0.528720f,-0.586219f,0.487270f,0.030327f,-0.020804f,0.545139f,-0.465317f,0.029045f,
    0.367423f,0.070632f,-0.271077f,1.015361f,0.040877f,0.131351f,0.317787f,-0.565676f,
    0.006457f,-0.033088f,0.578152f,0.045604f,1.584412f,0.430807f,0.498355f,0.106523f,
    -0.024233f,-0.491916f,0.414610f,-0.518307f,-0.144702f,-0.321532f,0.381586f,-0.252725f,
    -0.298202f,0.805399f,0.433267f,0.127675f,-0.202160f,0.233060f,-0.072647f,0.021726f,
    1.236367f,-0.560599f,-0.399977f,-0.907147f,-0.103694f,0.266151f,-0.028806f,-0.381672f,
    0.173717f,0.328950f,-0.036636f,-0.176062f,-0.316249f,-0.124512f,-0.133820f,0.340124f,
};
static constexpr float hiddenBias[]={
    0.050723f,-0.153689f,-0.079968f,0.144679f,0.254823f,-0.097798f,0.048199f,-0.079385f,
    0.253590f,0.062684f,-0.039462f,-0.021133f,0.280687f,-0.141657f,-0.153250f,0.109398f,
    -0.007119f,-0.121169f,-0.006855f,-0.111433f,0.104246f,0.061823f,0.229266f,-0.158308f,
    -0.451062f,-0.071464f,-0.045944f,-0.040248f,-0.119500f,0.153800f,0.157437f,0.046927f,
    0.365940f,-0.105868f,0.172961f,0.125853f,0.225795f,-0.016197f,0.121389f,0.110162f,
    -0.007142f,-0.258426f,-0.099237f,0.107897f,-0.186375f,-0.105931f,-0.203575f,0.215110f,
};
static constexpr float outputWeights[]={
    -0.214889f,0.026522f,-0.198005f,-0.305199f,-0.094500f,-0.644859f,-0.037250f,-0.486555f,
    -0.002381f,-0.407901f,-0.023058f,-0.739316f,-0.070245f,-0.613270f,-0.067648f,-0.366633f,
    0.156599f,0.279304f,0.282410f,0.282374f,0.421636f,-0.147541f,0.532629f,-0.371960f,
    -0.144548f,0.407111f,-0.218710f,0.702742f,-0.291165f,0.426254f,-0.411743f,0.116062f,
    -0.005343f,-0.207049f,-0.189116f,-0.267853f,-0.407074f,-0.064965f,-0.563851f,0.043124f,
    -0.249372f,0.072663f,-0.438418f,0.129344f,-0.526052f,0.006680f,-0.544241f,-0.195092f,
    0.012630f,-0.143215f,0.254364f,-0.327563f,0.405862f,-0.287328f,0.457612f,-0.132401f,
    0.326310f,0.271916f,0.511799f,0.371296f,0.596155f,0.382620f,0.638492f,0.375919f,
    -0.205939f,-0.165161f,-0.372329f,-0.215420f,-0.527274f,-0.016742f,-0.504922f,0.189969f,
    -0.189062f,-0.053648f,-0.248475f,-0.228259f,-0.217787f,-0.380304f,-0.008485f,-0.381743f,
    0.357733f,-0.194657f,0.517002f,-0.411932f,0.605690f,-0.230219f,0.616384f,0.063896f,
    -0.031935f,-0.004989f,-0.153717f,-0.069089f,-0.157070f,-0.361249f,-0.150278f,-0.455925f,
    -0.261139f,0.227685f,-0.459636f,0.403093f,-0.644232f,0.543902f,-0.693294f,0.641392f,
    0.102698f,0.154465f,0.128552f,0.236013f,0.200635f,0.387265f,0.227860f,0.536685f,
    0.406483f,-0.112092f,0.492167f,-0.111925f,0.549680f,-0.030537f,0.625317f,0.028339f,
    -0.077122f,-0.142799f,0.004985f,-0.209279f,0.087189f,-0.381429f,0.193479f,-0.480605f,
    -0.125809f,-0.279865f,-0.171566f,-0.431994f,-0.154634f,-0.229355f,-0.240546f,-0.126945f,
    -0.129928f,-0.073467f,-0.355227f,0.077655f,-0.626246f,-0.007984f,-0.685438f,-0.038735f,
    0.111208f,0.426247f,0.113990f,0.506294f,0.076385f,0.039614f,0.131918f,-0.297443f,
    0.030463f,0.392834f,-0.070832f,0.566124f,-0.180751f,0.408926f,-0.137432f,0.295528f,
    -0.262958f,-0.340177f,-0.197987f,-0.380237f,-0.031884f,-0.171124f,0.167323f,-0.206051f,
    -0.048914f,0.033114f,-0.085153f,-0.358976f,-0.154139f,-0.570105f,-0.134965f,-0.396532f,
    -0.003382f,0.430423f,-0.040189f,0.419812f,-0.041463f,0.149391f,-0.030943f,0.296334f,
    -0.405628f,0.145257f,-0.313437f,0.260164f,-0.190469f,0.286846f,0.022904f,0.430319f,
    0.139490f,0.089154f,0.222796f,0.188491f,0.282032f,0.325136f,0.318222f,0.426388f,
    0.142952f,-0.014583f,0.231904f,-0.123643f,0.373546f,-0.397068f,0.438837f,-0.401427f,
    0.308479f,0.091230f,0.452752f,0.233745f,0.553553f,0.326363f,0.657283f,0.346350f,
    -0.316440f,0.086185f,-0.182139f,0.452913f,-0.094015f,0.542703f,-0.065046f,0.349217f,
    0.107043f,0.127190f,0.229496f,0.267466f,0.384126f,0.192335f,0.495484f,0.062793f,
    -0.209421f,-0.344351f,-0.297696f,-0.405112f,-0.308442f,-0.290225f,-0.270006f,-0.310452f,
    0.157674f,0.000110f,0.079443f,-0.204252f,0.108710f,-0.499950f,0.128441f,-0.281109f,
    -0.017334f,-0.381332f,-0.023210f,-0.436980f,-0.080430f,-0.189022f,-0.164416f,-0.205658f,
    -0.244636f,-0.017001f,-0.449102f,-0.146801f,-0.666102f,-0.237097f,-0.782007f,-0.217439f,
    0.240514f,-0.103866f,0.261505f,-0.133783f,0.250450f,-0.274011f,0.046522f,-0.350520f,
    -0.374541f,0.096513f,-0.547302f,0.031942f,-0.755295f,-0.067645f,-0.875072f,-0.024849f,
    -0.176130f,-0.066370f,-0.341948f,-0.182195f,-0.500950f,-0.052077f,-0.572596f,0.075220f,
    0.034570f,0.031420f,0.148739f,-0.093681f,0.232508f,-0.435684f,0.333690f,-0.525584f,
    0.194586f,-0.060205f,0.255291f,0.172309f,0.323264f,0.350294f,0.350848f,0.219107f,
    -0.241676f,0.056522f,-0.414232f,0.060081f,-0.573248f,-0.105549f,-0.541773f,-0.260883f,
    -0.150492f,-0.339529f,-0.111203f,-0.492880f,-0.123213f,-0.564348f,-0.145558f,-0.552082f,
    0.131908f,-0.213453f,0.359964f,-0.266112f,0.424858f,-0.185200f,0.478533f,-0.152730f,
    0.000783f,-0.464021f,0.065122f,-0.782690f,0.077173f,-0.451568f,0.122035f,-0.138383f,
    0.271540f,0.153323f,0.312416f,0.223205f,0.270480f,-0.002148f,0.302208f,-0.013525f,
    -0.023003f,-0.130182f,-0.100757f,-0.273538f,-0.171836f,-0.092609f,-0.257296f,0.242091f,
    0.128016f,0.060907f,0.323126f,0.155073f,0.417072f,0.169355f,0.437050f,0.156021f,
    0.018898f,0.155485f,-0.023629f,0.452648f,0.073629f,0.448975f,0.150216f,0.296021f,
    0.170390f,0.025114f,0.319746f,0.199136f,0.355972f,0.391241f,0.340796f,0.393816f,
    -0.192363f,0.021870f,-0.256818f,0.471790f,-0.346206f,0.533325f,-0.453630f,0.033297f,
};
static constexpr float outputBias[]={
    -0.298800f,-0.005091f,-0.192957f,-0.052451f,-0.089469f,-0.025554f,0.009168f,0.070964f,
};

struct V {
    double x = 0, y = 0;
    V operator+(V b) const { return {x+b.x,y+b.y}; }
    V operator-(V b) const { return {x-b.x,y-b.y}; }
    V operator*(double k) const { return {x*k,y*k}; }
    double length() const { return std::sqrt(x*x+y*y); }
    V unit() const { double n=length(); return n>0.1 ? *this*(1/n) : V{}; }
    V side() const { return {-y,x}; }
};
V xy(const Player& p) { return {double(p.x),double(p.y)}; }
V xy(const Dart& d) { return {double(d.x),double(d.y)}; }
V velocity(const Player& p) { return {double(p.vx),double(p.vy)}; }
double dist(V a,V b) { return (a-b).length(); }
double near(double distance,double radius) { return std::max(0.,1.-distance/radius); }
Action command(V movement,int type=A_NONE,V aim={}) {
    Action a;
    movement=movement.unit()*1100; aim=aim.unit()*1100;
    a.mx=std::lround(movement.x); a.my=std::lround(movement.y);
    a.act=type; a.ax=std::lround(aim.x); a.ay=std::lround(aim.y);
    return a;
}

// The extractor and submitted player share these strictly observable features.
inline std::array<float,52> motionContext(const dart::Obs& o, const FeatureRow& base) {
    std::array<float,52> out{};
    std::copy(base.begin(),base.end(),out.begin());
    const auto v = relativeView(o);
    const auto& foe = o.p[1-o.seat];
    const auto& ownDart = o.my_dart();
    const auto& theirDart = o.d[1-o.seat];
    int i = int(base.size());
    auto scalar = [&](double x) {out[i++] = float(std::clamp(x,-4.,4.));};
    auto vector = [&](double x,double y,double scale) {
        scalar(v.along(x,y)/scale);
        scalar(v.across(x,y)/scale);
    };
    vector(ownDart.x-foe.x,ownDart.y-foe.y,4000);
    vector(ownDart.vx,ownDart.vy,750);
    vector(theirDart.vx,theirDart.vy,750);
    for (int state : {dart::D_OUT,dart::D_BACK,dart::D_GROUND,dart::D_CALL}) {
        scalar(ownDart.st==state);
        scalar(theirDart.st==state);
    }
    scalar(foe.st==dart::S_RECALL);
    scalar(foe.st==dart::S_THROW);
    scalar(foe.st==dart::S_SLASH || foe.st==dart::S_KICK);
    scalar(o.me().st==dart::S_DASH);
    scalar(o.me().st==dart::S_STUN);
    scalar(o.me().timer/8.);
    scalar(foe.expose/12.);
    scalar(o.me().expose/12.);
    return out;
}
static constexpr float ctxIn[]={0.17983f,0.25892f,-1.21383f,0.48393f,0.47844f,0.18561f,0.42523f,0.12444f,-0.07319f,-2.89332f,0.20550f,-0.30166f,0.50756f,-1.00692f,0.06432f,-0.60633f,0.47695f,-0.88991f,-0.30161f,-1.19639f,-0.63180f,1.33803f,0.84367f,1.05206f,0.41875f,-0.59012f,1.41485f,-0.00360f,-0.05004f,-0.94328f,-0.19482f,0.37578f,-0.18063f,-0.22115f,-1.79619f,-0.19738f,-1.53660f,-0.79135f,-0.64566f,0.70852f,0.23489f,0.42658f,0.69724f,0.31472f,1.29561f,0.59631f,-0.65637f,-0.80378f,-0.19478f,-0.01076f,0.05861f,-0.30261f,-0.20366f,0.03942f,0.50717f,-0.16646f,-0.04543f,-0.40037f,-0.28667f,0.17378f,-0.26129f,-0.02517f,-0.10144f,-0.19734f,-0.38752f,-0.31529f,-0.17552f,-0.18285f,-0.08395f,-0.03918f,0.13718f,-1.14928f,-0.15848f,0.18328f,-0.40818f,0.39920f,-0.14619f,-0.11070f,-0.18265f,-0.92195f,0.78438f,0.43178f,0.02031f,0.53768f,0.71812f,0.36703f,0.10818f,-0.11973f,0.36346f,0.13022f,0.32883f,0.08282f,0.23760f,0.11929f,0.14298f,0.19343f,-0.13160f,-0.15198f,-0.26839f,-0.09277f,0.04787f,0.10896f,0.41764f,-0.06855f,0.37570f,-0.25843f,-0.12609f,-0.01591f,-0.34481f,-0.16259f,0.52555f,-0.12435f,-0.15310f,-0.05412f,-0.37496f,0.12179f,0.28659f,-0.01394f,-0.17185f,-0.45038f,-0.05654f,0.23346f,0.46826f,-0.16869f,0.22752f,-0.12753f,-0.09289f,0.20980f,-0.07383f,-0.07343f,0.49743f,0.55195f,0.15980f,0.04306f,-0.32842f,0.11242f,-0.05305f,-0.11016f,-0.19151f,-0.24801f,-0.24021f,0.20112f,0.06696f,-0.18714f,0.06520f,-0.08793f,0.19518f,-0.44353f,-0.23728f,-0.13220f,-0.09350f,-0.45781f,0.13460f,0.30590f,0.01619f,-0.00619f,0.08750f,0.27251f,-0.21955f,0.08688f,-0.16168f,-0.14330f,0.02943f,-0.09583f,-0.12061f,0.04115f,0.17135f,-0.06595f,-0.06690f,0.51493f,0.01420f,0.02962f,-0.18956f,-0.23867f,0.01908f,0.18756f,-0.00989f,-0.22175f,0.07099f,0.15694f,0.45112f,0.00274f,0.02131f,-0.05653f,-0.15571f,0.01172f,-0.08821f,0.20662f,0.07054f,-0.68407f,-0.21342f,-0.07941f,0.13364f,-0.06883f,0.03197f,-0.18069f,0.05158f,0.02095f,-0.20007f,-0.26439f,0.21282f,0.15961f,-0.08677f,0.04420f,-0.03388f,-0.28571f,0.01142f,-0.09972f,0.02426f,-0.05215f,-0.31250f,0.19845f,0.05568f,-0.13097f,-0.09270f,0.05178f,0.16588f,0.00364f,-0.28788f,-0.06823f,0.33190f,0.28998f,-0.02442f,-0.07747f,-0.37950f,0.38735f,-0.18671f,-0.47637f,-0.32263f,0.22677f,-0.05107f,-0.14051f,0.27177f,0.06325f,0.29464f,-0.07693f,-0.18687f,-0.14983f,0.41641f,0.23401f,0.36124f,1.13600f,0.56265f,-1.77062f,0.06789f,0.50523f,-0.08113f,0.61505f,-0.51429f,0.44954f,-0.84642f,-0.05687f,-0.39179f,0.71340f,-0.12373f,-0.49351f,-2.03872f,-0.09554f,0.38774f,0.66300f,0.49916f,0.08655f,-0.66696f,0.82521f,0.97308f,-0.02290f,0.16461f,-0.06810f,-0.26973f,0.03584f,-0.00830f,-1.66100f,0.57373f,-0.20336f,0.32713f,0.85856f,0.90914f,0.36414f,0.11971f,-1.22926f,-0.02211f,0.44979f,0.14999f,-0.61332f,-0.55106f,-0.10380f,-0.39446f,-0.04630f,-1.62778f,0.69256f,0.80419f,1.35679f,-0.02396f,-0.54049f,1.24463f,-0.80077f,-0.32010f,-0.36081f,2.43045f,-0.22632f,-0.11477f,-1.27689f,0.96941f,0.92235f,-0.81430f,-0.33248f,-0.80817f,-0.19530f,-0.34407f,0.14856f,-0.38755f,-0.17078f,-1.21514f,-0.35862f,-0.00479f,0.30392f,-0.48596f,-0.10144f,-0.26595f,0.27522f,1.38916f,0.44226f,0.33893f,0.30005f,-0.64773f,0.67462f,0.72584f,1.70453f,0.60983f,-0.43677f,0.03781f,0.00713f,0.70139f,-0.90668f,1.25440f,0.99651f,-0.62206f,1.31092f,0.51115f,0.49544f,-0.90429f,0.60423f,0.79864f,0.20476f,-0.10183f,0.05907f,-0.93099f,1.00589f,-0.60627f,-1.42700f,-0.96133f,0.59103f,1.42470f,-0.68267f,0.28691f,0.48539f,-0.54739f,-0.21198f,1.54803f,-0.51345f,-1.50278f,0.24834f,0.23512f,-1.86528f,-1.21962f,0.14293f,1.36128f,-0.05003f,-0.59963f,0.39037f,0.08012f,0.69994f,-0.07467f,0.08557f,1.34901f,0.28111f,-0.84632f,0.85305f,1.06788f,-0.03738f,1.50913f,0.69918f,1.23758f,0.51030f,-0.85851f,0.33467f,-0.89897f,2.53241f,-1.54665f,2.28256f,0.30463f,-0.45045f,0.26320f,-0.55184f,2.06208f,-0.85399f,-0.99102f,-0.34122f,0.44957f,-1.07796f,-0.67603f,-0.25946f,-0.46108f,-0.51474f,1.45001f,0.56844f,1.51560f,0.40806f,0.84161f,1.43910f,0.54057f,2.53249f,-0.71639f,0.51256f,-0.41066f,0.76889f,-0.34587f,2.65298f,0.75721f,-0.33831f,-0.03223f,-0.14702f,-0.51162f,-0.60285f,-1.23123f,-0.01460f,0.42138f,-0.61155f,-1.61200f,-0.87225f,-0.19414f,1.76308f,0.48158f,0.37853f,0.08344f,-0.11208f,-0.37908f,0.80639f,-0.22249f,-0.03915f,0.24474f,0.15288f,-0.17665f,0.10111f,0.09149f,-0.57247f,-0.10112f,0.17354f,0.34212f,-0.24510f,-0.27302f,-0.14308f,-0.14968f,0.15174f,-1.02720f,-0.56160f,-0.72478f,-0.17140f,0.26798f,0.00699f,0.01752f,-0.45060f,-0.13849f,0.38584f,0.12233f,0.13645f,0.39084f,-0.00429f,-0.25983f,0.17977f,-0.22574f,-0.12890f,-0.15371f,0.41906f,-0.09320f,0.19528f,-0.04009f,-0.15764f,0.18694f,0.21178f,0.63545f,1.67543f,0.41535f,1.52252f,0.02593f,0.28709f,0.23557f,-0.34264f,0.54442f,-0.96566f,-0.37607f,-1.08115f,0.30676f,0.96283f,0.04003f,-0.11628f,0.85115f,-0.07150f,0.84775f,-0.84904f,1.07088f,0.09048f,1.16230f,0.49373f,1.35342f,-0.42341f,0.46937f,-1.23336f,0.40425f,0.00665f,-0.61042f,0.24239f,-0.01246f,-0.17665f,-0.18314f,0.40665f,-0.10783f,-0.18346f,0.69441f,1.36572f,0.45297f,0.11488f,0.22220f,0.07131f,-0.19274f,-0.23756f,0.30801f,-0.03789f,-0.02232f,0.65244f,-0.04533f,0.36401f,-3.17649f,-0.54093f,0.35656f,0.20117f,0.24004f,0.27208f,-0.27678f,2.22729f,-1.77020f,-0.91271f,-1.19894f,0.08066f,-2.15126f,0.11807f,0.37369f,1.47680f,0.32137f,0.00672f,0.34548f,-1.42125f,-0.94837f,0.70742f,-0.08415f,-1.26069f,0.17192f,0.21972f,0.93519f,-0.09235f,-0.68465f,-1.84904f,-0.61743f,-0.06019f,0.16925f,-0.40208f,1.20531f,-1.60603f,-0.16751f,0.38613f,0.45010f,1.74490f,-0.20436f,0.34529f,-0.81676f,1.34382f,-0.25519f,-0.32879f,0.20302f,-0.27334f,0.12486f,-0.17800f,0.35682f,0.36722f,0.33093f,-1.21283f,0.01978f,0.04385f,0.04302f,0.12610f,-1.04473f,0.12036f,-0.36277f,0.49501f,0.42608f,-1.15183f,-0.21042f,0.28441f,0.78698f,-0.43109f,-1.18833f,-0.70996f,-0.98107f,-0.41566f,0.32536f,-0.40409f,-0.21855f,-0.64507f,-0.11897f,-0.02884f,-0.60959f,-0.22735f,0.55877f,-1.13700f,0.74417f,-0.57385f,0.23519f,-0.52705f,-0.11500f,0.10200f,-0.55265f,1.15900f,0.42480f,-0.18361f,-0.03621f,0.24230f,-0.48597f,-0.42556f,-0.91438f,0.22872f,-0.03611f,0.37635f,0.01066f,-0.36087f,0.17938f,0.47846f,-0.14202f,0.33173f,-0.84279f,0.53845f,-0.14915f,0.99333f,0.13855f,0.09343f,-0.17331f,0.09287f,0.28920f,-0.39077f,-0.26412f,-0.01365f,0.08527f,0.45119f,-0.24202f,-0.38269f,0.66423f,0.02954f,0.24177f,-0.26796f,0.14861f,0.26986f,0.13771f,0.86707f,0.16966f,0.19434f,0.27019f,0.04894f,-0.26293f,0.85396f,0.09150f,0.04465f,-0.25358f,-0.01860f,-0.15941f,-0.23919f,-0.25792f,0.60162f,0.06160f,-0.62648f,0.04500f,0.49606f,-0.03960f,-0.49390f,0.57881f,-0.33011f,0.51134f,-0.52794f,-0.27001f,0.27066f,-0.01978f,0.33362f,-0.10458f,-0.30613f,-0.06173f,0.18684f,-0.34364f,0.03710f,0.54277f,-0.58754f,0.36679f,0.06407f,0.14056f,0.39394f,-0.49467f,0.05679f,0.07739f,-0.56489f,-0.24495f,-0.14079f,0.09017f,-0.04772f,0.09970f,-0.06215f,-0.25465f,-0.15243f,-0.57450f,-0.17797f,0.20105f,-0.18275f,-0.65941f,0.60011f,0.02595f,0.15246f,0.41095f,0.15299f,0.44211f,-0.16875f,-0.24027f,0.15538f,-0.00186f,0.05346f,-0.37243f,-0.43177f,0.70791f,0.12863f,0.14091f,-0.85577f,-0.18610f,-0.48568f,0.08454f,0.39837f,0.27933f,-0.46130f,-0.34591f,0.47272f,0.50092f,0.37336f,0.16993f,-0.33552f,0.80337f,0.07133f,-0.62694f,-0.40925f,-0.49543f,-0.10822f,-0.17523f,0.13112f,0.15389f,-0.83757f,-0.11522f,-0.29555f,-0.72446f,0.08822f,0.04223f,-0.48355f,0.03513f,-0.24642f,0.08137f,-0.30594f,0.28801f,0.14039f,0.30274f,0.27275f,0.24242f,-0.25334f,0.31812f,-0.17988f,0.23576f,0.55595f,-0.16795f,-0.33483f,0.66482f,0.09953f,0.05708f,-0.90285f,0.33350f,-0.02599f,0.06683f,-0.49156f,-0.13765f,0.05422f,-0.15852f,0.07183f,-0.02360f,-0.11085f,0.30184f,-0.41086f,0.45342f,-0.04393f,-0.13781f,-0.05131f,-0.25073f,-0.17015f,-0.62298f,-0.00828f,-1.14257f,-0.91599f,-0.37196f,0.68251f,-0.23091f,-0.48223f,0.15057f,-0.70135f,-0.17454f,-0.07068f,0.38739f,-0.01388f,-1.04235f,0.82024f,-1.42750f,-0.12307f,0.21837f,0.35489f,1.71257f,0.15216f,-0.38179f,0.97728f,1.62213f,0.11601f,-0.01103f,-0.58901f,-0.38666f,-0.41759f,0.96642f,-0.17094f,-0.35112f,0.36847f,0.33377f,0.57213f,-0.28179f,-0.29964f,-0.10856f,0.25141f,-0.29924f,0.86731f,-0.47626f,0.56946f,0.37345f,0.49686f,-0.08587f,-0.44120f,0.07386f,0.27236f,-0.47721f,0.41806f,0.21688f,0.70803f,-0.12164f,-0.29264f,0.01316f,0.07074f,0.27085f,0.73634f,0.38274f,0.18068f,0.02887f,-0.68593f,-0.55570f,-0.47094f,0.27155f,-0.34592f,-0.25486f,-0.06899f,-0.38488f,-0.82470f,0.10234f,0.13354f,0.31597f,0.09582f,-0.20547f,-0.09628f,0.27998f,-0.02793f,-0.58415f,-0.53622f,-1.00755f,-0.11858f,0.34154f,0.36198f,0.19640f,-0.12304f,-0.00914f,-0.00603f,-0.88364f,-0.88960f,-0.62360f,0.43478f,0.57156f,-0.37025f,-0.11945f,-0.26447f,-0.30496f,-0.30870f,0.59865f,0.32747f,-0.05462f,0.38923f,0.00917f,-0.00589f,0.11352f,0.72030f,-0.12580f,-0.08755f,1.24382f,1.47800f,1.62051f,-1.27354f,-0.37085f,-0.21018f,2.04098f,0.18507f,-0.14967f,0.13354f,-0.08580f,0.70298f,-0.07930f,0.00454f,0.62003f,-0.77226f,1.70518f,0.47649f,0.75629f,-0.23492f,-1.11511f,-0.19884f,-0.30942f,-0.05431f,-1.06414f,-0.06294f,-1.18291f,1.56946f,-0.31780f,-0.08476f,-1.84096f,0.84878f,-2.81818f,0.29701f,-0.38975f,-0.30275f,0.94357f,-0.69934f,-1.02233f,-0.42007f,0.79947f,0.50494f,-0.02747f,0.88345f,-0.45010f,-0.34672f,0.12912f,1.36859f,-0.35895f,0.45668f,0.44216f,0.09033f,0.26324f,-0.01161f,0.70122f,-0.17058f,1.42439f,0.25501f,-0.46729f,0.65652f,-0.11589f,0.38078f,0.83963f,0.14426f,0.39032f,-0.88002f,-0.70143f,0.01970f,-0.11627f,-0.76689f,-0.19271f,-0.12686f,-0.11817f,-0.27237f,0.27869f,-0.38689f,0.19157f,0.87238f,0.24446f,-0.26461f,-0.26365f,0.86467f,-0.17748f,0.26402f,0.50588f,0.05942f,-0.77142f,-0.16034f,0.76974f,-0.36359f,-0.86501f,-0.02211f,0.18327f,-0.38558f,-0.18879f,0.24508f,0.35099f,-0.17110f,0.53672f,-0.61345f,-0.50723f,0.13478f,0.37391f,0.96782f,1.34873f,-0.51553f,-0.77987f,0.26710f,0.59912f,0.63957f,-0.27719f,-0.09200f,0.54958f,-0.45825f,0.22650f,-0.45554f,-0.02778f,0.47967f,0.03759f,-0.66592f,-0.66619f,-0.07103f,0.24931f,0.09245f,0.40222f,0.20922f,0.68268f,-0.26217f,0.54923f,0.29277f,-0.91078f,0.12561f,0.18976f,-0.19928f,-0.24668f,-0.50358f,0.39052f,-0.61074f,-0.27504f,-0.29754f,0.73240f,-0.51019f,0.45764f,-0.25499f,0.80550f,0.34404f,-0.44032f,0.06641f,0.27515f,0.24478f,0.71544f,1.21161f,-0.48705f,-0.15963f,-0.06206f,0.15200f,-0.34715f,-0.76332f,0.15231f,0.34143f,0.83789f,-0.69567f,1.03545f,-0.51961f,-0.17496f,0.72113f,-0.25354f,0.08591f,-0.90287f,-0.60401f,-0.07079f,-0.37325f,0.98098f,-0.20404f,0.05254f,-0.02751f,-0.96723f,0.93898f,0.58567f,-0.20010f,0.02894f,0.33179f,-0.31585f,-0.03676f,0.08050f,-0.46389f,0.45570f,-0.00098f,0.60518f,-1.25839f,0.91315f,0.37824f,1.08553f,-0.02383f,-0.72379f,0.05978f,0.26837f,-0.15253f,0.19610f,1.20131f,-0.04826f,-0.60969f,0.29341f,0.31953f,0.28487f,-0.31605f,-0.18953f,0.48960f,0.51429f,0.20782f,1.03981f,0.38452f,-0.83071f,-0.01934f,-0.65218f,0.44473f,-0.42167f,-0.46815f,-0.53253f,0.14872f,0.55896f,-0.35735f,0.73023f,-0.42963f,-0.26350f,0.26794f,-0.30920f,-0.79459f,-0.14309f,-0.75382f,-0.42377f,-0.26196f,-0.13892f,-0.10101f,0.35409f,0.51762f,-0.02464f,0.26142f,0.86326f,-0.32154f,0.23096f,0.07249f,-0.40773f,0.26700f,0.28145f,0.37060f,-0.99953f,-0.66213f,0.24693f,-0.61457f,-0.76336f,0.38748f,-0.19665f,0.27461f,-0.57386f,0.08441f,-0.56913f,0.29790f,0.60989f,0.20015f,-0.32713f,-0.21786f,0.34655f,0.54450f,0.19894f,-0.11301f,-0.00167f,0.43388f,0.68847f,0.00797f,0.18265f,0.07492f,0.41750f,-0.48285f,0.14450f,-0.32876f,-0.44310f,-0.21211f,-0.17038f,0.06003f,-0.21326f,0.85942f,0.92632f,-0.60253f,-0.22069f,0.14543f,-0.15815f,-0.36030f,-0.37788f,-0.29654f,-0.05043f,-0.04008f,0.02388f,1.14843f,-0.07761f,0.01954f,-0.45610f,-0.52777f,-0.23192f,-0.01110f,-0.63755f,-0.03942f,0.29670f,-0.28723f,-0.12471f,0.03446f,0.14050f,-0.15815f,0.67153f,0.33374f,-0.37575f,-0.02789f,0.84210f,-0.21550f,-0.51447f,0.78519f,0.32637f,-0.43165f,0.03343f,0.33062f,0.36159f,-0.62860f,-0.68605f,0.45794f,-0.05543f,-0.32377f,0.02483f,0.63531f,-0.73456f,-0.01347f,0.16900f,0.37262f,-0.32504f,-0.38616f,0.01489f,0.23414f,0.02516f,0.01990f,0.30749f,-0.39200f,-0.06369f,0.74855f,0.14735f,1.14763f,-0.32552f,-0.55205f,0.39301f,0.25139f,0.59612f,-0.45727f,0.24213f,-0.67006f,-0.05855f,-0.07434f,-0.01802f,0.60134f,-0.13908f,-0.23139f,-0.76162f,0.04925f,-0.32598f,-0.10445f,-0.17449f,-0.76633f,-0.12849f,0.18974f,0.27589f,-0.37724f,-0.13343f,-0.01819f,-0.27525f,-0.48502f,0.10716f,0.03060f,-0.28088f,-0.31879f,-0.76679f,-1.17079f,-0.68386f,-0.04983f,-0.26944f,-0.49901f,-0.05448f,0.00910f,-0.06450f,-0.03681f,0.86872f,0.86419f,0.26432f,0.07924f,0.90811f,0.36615f,-0.75020f,0.17462f,0.51963f,0.47854f,0.09557f,0.13750f,0.55145f,-1.37054f,-0.23731f,-0.42476f,0.19398f,0.24340f,0.61418f,-0.29754f,-0.86007f,0.11982f,0.48540f,-0.06050f,-0.38375f,-0.78783f,-0.54005f,0.59541f,0.04169f,0.14577f,-0.27973f,0.06581f,-0.50838f,-0.25103f,0.31123f,0.11363f,-0.10005f,0.44179f,-0.32063f,-0.58620f,-0.83386f,0.28553f,-0.18623f,-0.30363f,-0.00860f,0.53969f,0.29498f,0.05227f,-0.81562f,0.82100f,-0.63662f,-0.72461f,0.09406f,0.10201f,1.28948f,0.80143f,-0.72861f,0.75335f,-0.41016f,1.97823f,-0.37486f,0.18153f,0.58896f,-1.80124f,-0.01409f,-0.11537f,1.73728f,-2.45541f,0.18348f,0.42794f,-0.81977f,-0.68530f,0.17202f,0.75457f,0.15843f,-0.55355f,-0.02250f,0.99246f,-0.43219f,0.67094f,-0.46514f,-0.06739f,-0.71645f,-1.29850f,0.34927f,-0.00009f,-0.37248f,-1.37665f,0.61695f,0.42358f,1.33981f,-0.12612f,1.62948f,-0.66625f,0.76012f,0.22416f,0.69802f,-0.08903f,0.25511f,0.17160f,-0.61617f,-0.39091f,-0.07977f,1.21703f,0.75958f,0.61067f,-0.36716f,-0.15088f,-0.72135f,0.50337f,0.48162f,-0.46530f,-0.71882f,2.10319f,0.38901f,0.26443f,-1.69010f,0.56327f,-0.54902f,-0.59814f,0.75046f,-1.24248f,-0.29660f,0.20864f,-0.26302f,0.53295f,-0.30514f,1.36401f,-0.56102f,0.98250f,0.87354f,0.59710f,0.35127f,0.30912f,0.73618f,0.42472f,0.16699f,0.31462f,0.99201f,-0.54514f,0.34594f,1.50182f,0.06807f,0.03144f,-0.29884f,0.35088f,0.08851f,0.08329f,-0.15055f,0.30652f,-0.23008f,0.02966f,0.02228f,-0.13938f,0.04802f,-0.40826f,0.06768f,0.02257f,0.20099f,-0.05825f,-0.29965f,-0.35181f,-0.15771f,-0.11379f,-0.08268f,0.05931f,0.64455f,-0.18505f,0.13960f,0.10585f,-0.01303f,0.15318f,-0.10385f,-0.13838f,-0.24095f,-0.12257f,-0.12886f,-0.19781f,-0.18001f,-0.13563f,-0.04900f,-0.05471f,0.02684f,0.20988f,-0.09001f,-0.35980f,0.45896f,-0.06951f,-0.28259f,-0.14495f,0.50717f,-0.20138f,-0.08759f,0.10886f,0.21837f,0.05404f,0.00690f,0.00596f,-0.14415f,0.04639f,0.35181f,0.08146f,1.74304f,0.44453f,0.15456f,0.23586f,-0.30872f,0.22925f,0.55837f,-0.49316f,0.54150f,-0.00079f,-1.20649f,0.71302f,-0.00613f,-1.73800f,0.68576f,-0.04662f,-1.45078f,-0.41459f,0.73559f,0.16415f,-0.09449f,0.67633f,0.00158f,0.10798f,-0.10135f,0.19319f,0.02601f,0.12824f,0.30122f,0.60478f,-0.01626f,1.22517f,1.77908f,-0.10110f,-0.19114f,0.88664f,-0.02931f,0.11748f,0.14173f,0.23144f,0.10594f,0.19914f,-0.07996f,0.65549f,-0.39940f,0.03598f,0.15783f,0.20432f,-0.07795f,-0.08518f,-0.30117f,0.58582f,-0.08594f,-0.00444f,0.21162f,0.38736f,0.30130f,0.10169f,-0.07770f,-0.21198f,0.00915f,-0.21587f,0.11374f,0.13850f,-0.30331f,0.28238f,0.49126f,-0.34610f,-0.12363f,-0.03143f,-0.03841f,-0.16976f,0.16208f,0.46180f,0.11229f,-0.21676f,-0.48240f,0.34156f,-0.14138f,-0.02183f,0.19515f,-0.11941f,-0.03865f,0.31531f,-0.69950f,-0.26283f,-0.99463f,0.46413f,0.10030f,-0.03365f,-0.99806f,-0.04761f,-0.51292f,-0.40968f,0.27977f,-0.56007f,0.78888f,-0.50022f,-0.19881f,0.43501f,0.00740f,-1.24003f,-0.29464f,-0.22027f,-0.39970f,-0.83266f,-0.27217f,-0.24290f,0.05964f,-1.05141f,-0.24813f,-0.74179f,0.10342f,1.13592f,-0.20418f,-0.54736f,-0.98895f,0.36497f,0.09735f,0.15873f,-0.79158f,-0.33702f,0.35967f,0.56502f,0.11261f,-1.06405f,0.65594f,-2.41817f,0.87892f,-0.04281f,0.23630f,0.18814f,0.76535f,0.10727f,-0.55534f,0.27170f,0.39405f,0.35152f,0.27132f,-0.07371f,-0.16396f,-0.00759f,0.71083f,-0.62623f,0.05818f,-0.13353f,0.62989f,-0.03099f,-0.06886f,-0.19977f,0.06740f,-0.49685f,-0.36022f,-0.20796f,0.36709f,0.22617f,0.17138f,-0.06307f,0.82232f,-0.05881f,0.58085f,-0.19646f,-0.48679f,0.57395f,0.94159f,-0.35510f,-0.31179f,-0.11585f,-0.15356f,-0.03545f,-0.11774f,0.37212f,-0.18818f,-0.12869f,-0.18346f,0.28464f,-0.03627f,0.86922f,-0.10390f,0.13621f,-0.82029f,-0.04477f,0.04971f,0.21592f,-0.05539f,0.44483f,-0.06721f,0.07884f,1.27349f,0.12502f,0.47481f,0.72146f,0.15332f,-0.22394f,0.00465f,-0.45632f,0.49211f,-0.07329f,-0.83506f,0.30858f,0.81008f,-0.14725f,0.16919f,0.40283f,-0.03732f,-0.32356f,-0.81369f,-0.98377f,0.61969f,0.36225f,0.76932f,0.01189f,0.35717f,0.22076f,0.14346f,0.64646f,-0.06631f,-0.36806f,0.16846f,0.66986f,1.13699f,-0.16316f,1.62687f,-0.53616f,0.50217f,-0.78116f,-0.05803f,-0.41329f,-0.39375f,-0.13155f,0.51616f,-0.85640f,-0.10352f,0.06481f,-0.49641f,-1.17847f,0.69518f,0.16939f,-1.09201f,0.10929f,-0.60636f,0.01796f,0.47509f,0.21475f,-0.03795f,0.23691f,-0.67104f,-0.20670f,0.33693f,-0.10884f,0.07036f,-0.06938f,0.00768f,0.10399f,-0.29385f,0.22029f,-0.39606f,-0.21949f,-0.21430f,0.55897f,0.79773f,-0.08885f,-0.12410f,-0.06422f,-0.61039f,0.07166f,-0.10997f,-0.41113f,0.14663f,-0.40399f,0.12598f,0.19382f,-0.57474f,0.07894f,0.16390f,-0.81417f,0.35806f,-0.48102f,0.27719f,0.40865f,0.27831f,0.34059f,-0.23858f,0.62665f,-0.21241f,0.42364f,0.81936f,-0.14977f,-0.25475f,-0.23519f,0.29030f,-0.32133f,-0.26049f,-0.54827f,-0.38025f,0.45667f,0.39846f,0.46483f,-0.69887f,1.06176f,0.35847f,-0.46027f,0.31119f,-0.29647f,0.71282f,-0.04331f,-0.62564f,0.17141f,0.32967f,-0.68689f,0.57128f,-0.35632f,-0.11520f,-1.05105f,-0.09648f,0.50259f,-0.55854f,0.21064f,-0.04844f,-0.83881f,0.28910f,0.25010f,0.06113f,-0.63848f,0.39323f,0.24744f,-0.58739f,-0.63963f,0.96726f,-0.69075f,-0.39829f,-0.60682f,0.48549f,0.97652f,-0.74111f,-0.01768f,-0.81914f,-0.18051f,1.08765f,0.27129f,0.36829f,0.31002f,-0.28920f,0.09708f,0.54890f,0.44728f,0.53635f,-0.58306f,-0.14377f,0.10192f,-1.75754f,0.09535f,-0.43768f,0.55563f,-0.18282f,0.64898f,-0.70100f,-0.20933f,0.21610f,-0.09261f,-0.50858f,0.34839f,0.26395f,0.32699f,-0.20218f,0.79294f,0.19764f,0.50301f,-0.75423f,-0.37936f,0.23547f,0.66931f,-0.34288f,-0.00974f,0.45025f,0.47866f,0.16477f,-0.83668f,-0.71297f,-0.09237f,0.25382f,0.03038f,-0.19760f,0.23034f,0.40471f,-0.29721f,0.83829f,-0.23588f,-0.32858f,-0.37417f,-0.23159f,0.65254f,-0.53824f,-0.48485f,-0.19776f,-0.53139f,0.18545f,0.66372f,-1.50911f,-0.10726f,-0.63111f,-0.15896f,-0.28735f,-0.32014f,-0.07821f,-0.39971f,0.18964f,-0.13853f,0.14678f,-0.45003f,0.00214f,-0.76027f,0.58828f,0.20426f,0.31330f,0.20175f,0.07261f,-0.40501f,0.08707f,-0.40247f,-0.06919f,-0.13519f,-0.07057f,-0.88853f,0.31648f,0.71750f,-0.16517f,-0.60017f,-0.30890f,-0.33485f,0.13003f,0.13837f,0.00456f,0.43399f,-0.30171f,-0.53913f,0.26543f,-0.30450f,0.09414f,0.12118f,-0.55921f,0.54761f,0.09149f,-0.43458f,-0.92300f,1.41119f,0.10613f,-0.14872f,0.30507f,-0.80983f,0.48103f,-0.06996f,0.26992f,0.69025f,0.07443f,0.17788f,0.07570f,0.39837f,0.06314f,0.18133f,0.14040f,0.18699f,0.66470f,0.24900f,0.09563f,0.14234f,0.67711f,-0.38449f,0.43444f,-0.16712f,0.08902f,-0.08570f,0.18293f,-1.02333f,0.59198f,-0.26969f,0.32714f,0.35102f,-1.41323f,-1.33520f,1.23503f,-0.38159f,-0.54394f,-0.47135f,0.59358f,-0.94145f,-0.09959f,-0.73911f,-0.05455f,0.34101f,-0.19457f,0.49370f,1.16096f,-0.09686f,1.07490f,-0.41232f,0.67698f,0.15913f,-0.44383f,0.10145f,-0.67033f,0.20592f,-0.55744f,0.30335f,0.08360f,0.11023f,-0.25631f,-0.15406f,-1.89925f,0.04335f,0.10903f,-1.00354f,-0.38265f,-0.65966f,-0.30365f,0.15457f,0.65996f,-0.66476f,0.48174f,0.19513f,-0.71755f,-0.61234f,0.13624f,0.51404f,-0.72551f,0.82088f,-0.09368f,0.23906f,-1.29643f,-0.04480f,-1.34384f,-0.10631f,0.61117f,0.19179f,-0.11036f,-0.55374f,0.68395f,-0.92842f,-0.39861f,0.39688f,0.17394f,-0.91552f,0.00073f,-0.31272f,0.39007f,-1.09312f,-0.19901f,-0.81314f,0.42185f,-0.63534f,-0.04164f,0.10529f,0.51336f,-0.72733f,1.52098f,1.35257f,0.50403f,-0.16698f,-1.32218f,-0.05456f,-1.17760f,0.01360f,0.55572f,-0.10674f,0.41214f,0.37869f,0.82665f,0.42004f,1.44964f,0.28814f,-0.07723f,-0.08489f,-0.65526f,-0.45225f,-0.30793f,0.09723f,-0.53041f,-0.11467f,1.84415f,-0.61065f,0.67625f,0.99195f,0.90118f,0.64892f,0.37792f,0.49712f,-0.29943f,-0.68616f,0.34560f,-0.51062f,-2.04169f,-1.55849f,1.47590f,1.17054f,0.35001f,-3.22544f,-1.69471f,-0.09080f,0.38812f,0.42740f,-0.79632f,0.65064f,-0.45046f,-0.95951f,1.18277f,0.03730f,1.14529f,-0.98829f,-0.52567f,-0.09254f,-0.42707f,0.73887f,-0.04405f,1.05980f,-0.16605f,0.34161f,1.37828f,-0.48375f,0.78531f,-0.30439f,-0.68799f,0.78214f,0.93264f,-1.18292f,-0.18072f,-0.42769f,1.96373f,0.16332f,0.66957f,-1.39364f,-0.16985f,-0.99158f,-0.08318f,-0.13737f,0.14040f,0.10472f,-0.13002f,0.05309f,-0.55394f,-0.44132f,0.56599f,0.18893f,-1.75168f,0.29135f,-0.36713f,0.15516f,-0.87396f,-0.24498f,-0.07167f,-0.36876f,-0.48918f,-0.58238f,1.48222f,0.21952f,-0.14181f,-1.16471f,0.44654f,0.53051f,0.78416f,0.62573f,0.44303f,0.09308f,0.25866f,0.92022f,1.52124f,0.09755f,0.63663f,0.55101f,-0.13518f,-0.13072f,1.55061f,-1.63762f,1.95204f,-0.52921f,0.08961f,0.28011f,-0.62854f,0.04047f,0.53621f,0.08419f,0.23327f,0.52048f,0.50410f,0.01539f,0.72502f,0.10088f,0.06689f,-0.90952f,1.50851f,0.61793f,-0.55614f,2.05914f,0.18081f,0.26859f,-1.26098f,-0.14716f,-1.45697f,0.41522f,-1.52988f,0.57989f,-0.06562f,-0.49036f,0.34811f,-0.04763f,1.24958f,0.67422f,1.29309f,0.16484f,0.63262f,-0.41279f,0.22835f,0.38070f,0.34895f,-0.44925f,-0.93690f,0.22087f,-0.04369f,-0.90528f,0.37865f,-0.74711f,0.28986f,1.19452f,0.61911f,0.34881f,-0.05591f,0.21879f,0.82664f,0.09686f,0.20786f,-0.23998f,0.63253f,0.25317f,0.96847f,-0.38415f,1.09528f,0.65381f,-0.08164f,1.26896f,-0.47726f,-0.01543f,-0.64143f,-1.55538f,-0.20787f,-1.22568f,-0.03705f,-0.06632f,-0.50381f,-0.27789f,0.28570f,-0.29460f,0.75427f,0.44492f,-0.07261f,-0.11865f,-1.31154f,-0.73347f,0.03756f,-0.01640f,0.24399f,0.29171f,0.24676f,0.82010f,-0.14614f,0.15840f,0.12076f,-0.59643f,0.37325f,0.26130f,-0.12325f,0.20488f,0.01737f,0.11291f,0.02193f,0.01615f,-0.02286f,-0.04993f,-0.65146f,0.59716f,-0.12917f,0.16642f,-0.10792f,0.00170f,-0.35394f,-0.01497f,0.08843f,-0.30472f,-0.46727f,-0.19924f,-0.22713f,0.06210f,0.35816f,-0.00816f,0.19479f,-0.05051f,0.52576f,0.05276f,0.41516f,-0.99569f,-0.43091f,-0.35220f,0.39710f,-0.40242f,0.09948f,0.62908f,0.95170f,-0.06472f,0.14640f,-0.47715f,-0.58498f,-0.03019f,-2.84293f,-1.60428f,0.08067f,1.18039f,0.77145f,0.65425f,-0.51093f,0.52569f,0.00195f,0.21731f,0.88929f,-0.46262f,0.39154f,1.58291f,0.10760f,0.35385f,-0.17230f,0.89251f,-1.11501f,-1.29273f,2.40239f,1.58266f,0.22441f,-1.22542f,0.03942f,-0.11983f,-0.02199f,-0.00259f,-0.56661f,0.24718f,0.33631f,0.35307f,-0.20186f,-0.45736f,0.45564f,2.46732f,0.95271f,-2.31341f,-1.60557f,0.66274f,-0.85071f,0.72483f,0.27624f,0.24001f,-0.32824f,0.23145f,0.55398f,0.05166f,-0.10067f,-0.04367f,0.54001f,-0.06381f,0.42648f,-0.40514f,0.44648f,0.26725f,0.45187f,-0.01691f,0.67664f,-0.44296f,0.13641f,0.14810f,0.91903f,-1.47505f,0.29879f,-0.04110f,0.26171f,-0.19467f,0.20133f,0.08139f,0.35828f,0.05272f,-0.04125f,0.11865f,-0.41797f,-0.47504f,-0.37574f,-0.48819f,-0.24201f,-0.08445f,-0.16242f,0.11054f,0.14520f,-0.04501f,-0.09568f,0.10431f,0.59930f,-0.68058f,-0.37407f,0.14254f,-0.37965f,0.03943f,-0.27499f,-0.67429f,0.26056f,-0.19980f,0.05465f,-0.49722f,-0.16245f,0.20794f,-0.02471f,0.03482f,-0.35482f,0.46365f,0.10239f,-0.38743f,-0.06967f,0.12816f,-0.42238f,0.15065f,0.06150f,-0.12959f,0.13678f,0.26602f,0.44205f,0.20695f,-0.42886f,0.04252f,-0.21689f,0.05240f,-0.47108f,-0.26144f,0.02459f,-0.06454f,0.32120f,0.06002f,0.41143f,-0.48121f,0.20875f,-0.26375f,-0.46492f,-0.35832f,-0.12780f,0.34964f,-0.38313f,0.12953f,-0.73264f,-0.37463f,-0.33185f,0.13655f,-0.53161f,-0.06973f,-0.50553f,-0.14514f,0.07261f,0.06478f,0.22108f,0.06619f,-0.90276f,-0.17518f,-0.57089f,0.52271f,0.09264f,-0.15169f,0.11933f,0.26220f,-0.10507f,-0.01857f,0.14769f,-0.64728f,0.20745f,-0.07962f,0.07040f,0.44541f,-0.47349f,-0.06643f,-0.18023f,0.13752f,-0.10899f,-0.29329f,0.01823f,0.29053f,0.20797f,-0.07398f,0.20289f,-0.24077f,0.10488f,-0.24390f,-0.06610f,0.01790f,0.14146f,-0.02962f,-0.05106f,0.48195f,0.49903f,-0.59041f};
static constexpr float ctxBias[]={-2.06579f,-1.19344f,1.42564f,-0.44635f,-0.73951f,-2.04055f,-0.99039f,-2.60630f,-1.00982f,4.75702f,0.64682f,-1.78947f,-0.58562f,0.85412f,0.54490f,1.93680f,-2.13195f,2.18587f,0.26506f,0.59782f,0.89616f,-0.44742f,2.08232f,-1.45865f,0.41564f,2.10652f,-1.07028f,1.43041f,-1.45755f,1.21866f,-0.24004f,0.31336f,0.54982f,-1.05215f,3.37469f,0.71822f,0.69387f,1.58732f,0.78431f,-0.35070f,0.52124f,0.67174f,-0.35574f,-0.82036f,-2.58743f,1.19908f,-1.04879f,0.29918f};
static constexpr float ctxOut[]={-0.10947f,-0.10136f,-0.06959f,-0.21343f,-0.00774f,-0.21983f,0.05560f,-0.17843f,-0.48322f,-0.27582f,-0.15196f,-0.22264f,-0.08498f,-0.28316f,-0.12079f,-0.24467f,-0.11353f,-0.18255f,-0.10464f,0.06024f,-0.31529f,-0.41473f,-0.01401f,-0.14707f,-0.04407f,-0.31521f,-0.09025f,-0.29771f,-0.12712f,-0.18186f,-0.18401f,-0.03738f,-0.07494f,0.06953f,-0.09960f,0.11032f,-0.23679f,0.15042f,-0.27367f,0.14583f,-0.24194f,-0.03156f,-0.58803f,-0.18191f,0.05681f,-0.03202f,0.03717f,-0.05301f,0.00955f,0.02110f,-0.03702f,0.05864f,0.21027f,-0.27210f,0.67040f,0.01829f,-0.10536f,0.03442f,-0.21945f,0.04431f,-0.29788f,0.03846f,-0.30276f,-0.02735f,0.27779f,0.38168f,0.13950f,-0.12050f,0.22645f,-0.23860f,0.24305f,-0.18774f,0.22616f,-0.09173f,-0.10854f,-0.47058f,-0.06284f,-0.06070f,0.01955f,-0.19020f,0.04337f,-0.33515f,0.05152f,-0.38331f,0.02548f,-0.16775f,0.07052f,-0.32305f,0.06109f,-0.06173f,0.10903f,-0.15502f,0.15412f,-0.23243f,0.15352f,-0.27681f,-0.10434f,-0.13627f,0.10944f,0.16229f,0.07096f,0.31222f,0.14660f,0.43949f,0.14600f,0.53400f,0.14187f,0.02391f,-0.10316f,0.06237f,-0.05528f,-0.09071f,-0.13797f,-0.15853f,-0.18890f,-0.20496f,-0.24463f,-0.22155f,-0.38585f,-0.41302f,-0.12194f,0.02985f,-0.02836f,0.02023f,-0.00679f,-0.01061f,0.01407f,-0.04594f,0.04883f,0.34359f,0.42422f,-0.41745f,-0.00605f,-0.05522f,0.10005f,-0.08554f,0.17273f,-0.11863f,0.21667f,-0.11612f,-0.12998f,-0.51888f,0.33503f,-0.00790f,-0.09888f,-0.07379f,-0.20782f,-0.14344f,-0.22131f,-0.18120f,-0.19549f,-0.15895f,0.47369f,0.21137f,0.04416f,-0.08164f,0.15287f,-0.10667f,0.24445f,-0.07489f,0.31648f,-0.05983f,-0.09320f,-0.31526f,0.29532f,-0.04114f,-0.16713f,-0.06117f,-0.31411f,-0.06954f,-0.30680f,-0.03539f,-0.25306f,0.15098f,-0.22904f,-0.27163f,-0.10626f,-0.07839f,-0.22066f,-0.16252f,-0.28858f,-0.20755f,-0.32714f,-0.19770f,-0.06211f,0.11798f,0.07794f,-0.06562f,0.09731f,-0.03985f,0.20274f,0.03473f,0.29783f,0.10954f,0.37600f,0.35639f,-0.06500f,0.25162f,0.08779f,0.13405f,0.15162f,0.26198f,0.20069f,0.28319f,0.21822f,0.24254f,-0.30522f,-0.30980f,-0.29097f,0.07083f,0.02019f,0.22805f,-0.02073f,0.33719f,-0.07892f,0.42373f,-0.09016f,0.06555f,-0.16050f,0.04449f,-0.05158f,0.11656f,-0.13939f,0.24394f,-0.23578f,0.25008f,-0.29611f,0.19209f,-0.29096f,0.46350f,-0.16717f,0.13936f,0.02242f,0.25410f,0.07066f,0.31095f,0.07156f,0.33814f,0.01966f,-0.00928f,-0.23851f,0.21002f,0.10124f,0.07898f,0.18529f,0.15125f,0.21689f,0.11107f,0.24435f,0.04720f,-0.28439f,0.18435f,0.15966f,0.09861f,0.04878f,0.15240f,0.10817f,0.15161f,0.08023f,0.15113f,0.09001f,-0.15688f,0.56341f,0.31929f,-0.03788f,-0.09597f,-0.04373f,-0.21923f,-0.03175f,-0.28647f,-0.00062f,-0.29025f,-0.33590f,-1.00539f,-0.19689f,-0.11735f,0.12297f,-0.21504f,0.24528f,-0.24871f,0.28048f,-0.22476f,0.27595f,0.07990f,-0.05932f,-0.10792f,-0.03882f,0.06201f,-0.08349f,0.10678f,-0.10541f,0.12318f,-0.11662f,0.10874f,-0.58546f,0.31073f,-0.44490f,0.07622f,-0.03491f,0.18159f,-0.11343f,0.25969f,-0.12644f,0.31855f,-0.05924f,-0.13703f,0.54321f,0.63625f,0.00730f,0.04312f,0.08267f,0.16046f,0.08934f,0.25094f,0.08605f,0.26463f,-0.48409f,-0.40174f,-0.28220f,-0.09952f,0.07141f,-0.22259f,0.07034f,-0.30368f,0.02816f,-0.37592f,0.05293f,-0.05453f,0.18189f,-0.20815f,0.00614f,0.00497f,0.10138f,0.04615f,0.22459f,0.08430f,0.34868f,0.13443f,0.44266f,0.00917f,-0.12740f,-0.05365f,-0.01825f,-0.08388f,0.08324f,-0.12630f,0.23332f,-0.15846f,0.21716f,-0.43372f,-0.35378f,-0.22209f,-0.09897f,0.14566f,-0.15242f,0.25943f,-0.16422f,0.26158f,-0.15708f,0.29451f,-0.06034f,0.14211f,-0.08091f,-0.07785f,0.04577f,-0.13326f,0.05234f,-0.21860f,0.03079f,-0.27094f,0.05676f,0.09562f,0.67474f,0.41179f,-0.03777f,-0.03622f,-0.07550f,-0.10116f,-0.10086f,-0.22174f,-0.11618f,-0.33815f,0.40133f,-0.07843f,0.14402f,-0.05767f,-0.12832f,-0.11005f,-0.18522f,-0.12889f,-0.20783f,-0.07621f,-0.27568f,0.00081f,0.26707f,0.00752f,0.14553f,0.02184f,0.24160f,0.01988f,0.35210f,0.04695f,0.39511f,0.05416f,0.37092f,-0.04940f,0.41664f,0.15085f,-0.12501f,0.24005f,-0.18941f,0.30758f,-0.19680f,0.30511f,-0.18850f,0.28178f,-0.42046f,-0.02197f,-0.05770f,-0.13428f,0.02405f,-0.10126f,0.06662f,0.10442f,0.04707f,0.23521f,0.21191f,0.20176f,-0.36933f,-0.06310f,0.12676f,-0.10376f,0.16093f,-0.11878f,0.14781f,-0.10344f,0.16406f,-0.55272f,-0.03361f,-0.12693f,0.02696f,0.08888f,0.05795f,0.19580f,0.05380f,0.24917f,0.06266f,0.25261f,0.37512f,-0.43174f,0.00151f,-0.04412f,-0.06029f,-0.12585f,-0.12103f,-0.22993f,-0.13190f,-0.35836f,-0.11150f,-0.17879f,0.23656f,-0.02040f,0.05334f,-0.08687f,0.07775f,-0.22465f,0.08894f,-0.22929f,0.08965f,-0.12462f,-0.00694f,-0.23736f,-0.55901f,-0.10269f,0.02300f,-0.24522f,-0.04799f,-0.35041f,-0.15570f,-0.43231f,-0.17900f,0.14245f,-0.07896f,-0.37666f,0.04476f,0.13686f,0.09847f,0.27698f,0.16467f,0.32544f,0.21984f,0.30487f,-0.37401f,-0.31670f,0.16393f,0.06906f,-0.08063f,0.14005f,-0.19719f,0.15167f,-0.23622f,0.17455f,-0.23266f,-0.41543f,0.19422f,0.06186f,0.02503f,-0.03936f,0.02538f,-0.12258f,0.05751f,-0.19377f,0.11477f,-0.18383f,-0.41044f,0.78075f,0.35257f,0.00117f,0.16909f,-0.05649f,0.25281f,-0.16077f,0.19272f,-0.18910f,0.10968f,-0.15393f,-0.13002f,-0.35206f};
static constexpr float ctxOffset[]={-0.00410f,-0.04921f,0.00679f,-0.06662f,0.00837f,-0.00039f,-0.02094f,0.05814f,-3.07494f,-2.86636f,-2.63036f};

// The same discrete physical actions define counterfactual training and search priors.
namespace tactical {
constexpr int count=23;
constexpr double turn=6.283185307179586;
inline int sector(double x,double y,const RelativeView& v) {
    return (int(std::lround(std::atan2(v.across(x,y),v.along(x,y))*8./turn))+8)%8;
}
inline dart::Action prototype(int id,const dart::Obs& o) {
    const auto v=relativeView(o);
    const auto& me=o.me();
    const auto& foe=o.p[1-o.seat];
    const auto& disc=o.d[1-o.seat];
    const double theta=(id%8)*turn/8;
    double ux=v.dx*std::cos(theta)-v.dy*std::sin(theta);
    double uy=v.dy*std::cos(theta)+v.dx*std::sin(theta);
    dart::Action a;
    auto aim=[&](double dx,double dy) {
        double length=std::max(1.,std::hypot(dx,dy));
        a.ax=std::lround(1000*dx/length);
        a.ay=std::lround(1000*dy/length);
    };
    if(id<16) {
        a.mx=std::lround(1000*ux); a.my=std::lround(1000*uy);
        if(id>=8) {a.act=dart::A_DASH; aim(ux,uy);}
    } else if(id==17 || id==18) {
        a.act=dart::A_MELEE;
        if(id==18) aim(disc.x+2*disc.vx-me.x,disc.y+2*disc.vy-me.y);
        else aim(foe.x+4*foe.vx-me.x,foe.y+4*foe.vy-me.y);
    } else if(id>=19 && id<=21) {
        a.act=dart::A_THROW;
        double lead=(id-19)*(.5*(5.+std::hypot(double(foe.x-me.x),double(foe.y-me.y))/720.));
        aim(foe.x+lead*foe.vx-me.x,foe.y+lead*foe.vy-me.y);
    } else if(id==22) a.act=dart::A_RECALL;
    return a;
}
inline bool available(int id,const dart::Obs& o) {
    if(id>=8 && id<16) return o.me().cd==0;
    if(id==18) return o.my_dart().st==dart::D_HAND && dart::dart_flying(o.d[1-o.seat].st);
    if(id>=19 && id<=21) return o.my_dart().st==dart::D_HAND;
    if(id==22) return o.my_dart().st==dart::D_GROUND || o.me().st==dart::S_RECALL;
    return true;
}
inline int nearest(const dart::Action& a,const dart::Obs& o) {
    if(a.act==dart::A_NONE) return (a.mx||a.my) ? sector(a.mx,a.my,relativeView(o)) : 16;
    if(a.act==dart::A_DASH) return 8+sector(a.ax,a.ay,relativeView(o));
    if(a.act==dart::A_RECALL) return 22;
    int start=a.act==dart::A_MELEE?17:19, end=a.act==dart::A_MELEE?18:21, best=start;
    double value=-1e20;
    for(int i=start;i<=end;++i) {
        if(!available(i,o)) continue;
        auto guess=prototype(i,o);
        double dot=double(guess.ax)*a.ax+double(guess.ay)*a.ay;
        if(dot>value){value=dot;best=i;}
    }
    return best;
}
}

static constexpr float cfW[]={-0.0598f,-0.2384f,-0.1077f,0.1747f,0.3197f,-0.5939f,0.0471f,-0.0001f,-1.9743f,0.0099f,-0.0276f,0.2389f,1.8120f,0.0280f,-0.0306f,-0.0059f,0.2181f,1.8859f,2.2322f,-0.0115f,-0.0210f,0.2916f,0.3054f,-1.2660f,0.0082f,-0.3185f,-0.8389f,0.6640f,-0.4210f,0.0466f,1.1824f,-0.0601f,0.0174f,0.0108f,-0.0336f,0.0282f,0.0365f,-0.0894f,0.0296f,0.0144f,-0.0620f,-0.0079f,0.0045f,0.0517f,0.0140f,-0.0236f,-0.0644f,-0.0301f,-0.1098f,-0.0254f,0.0093f,0.0474f,-0.0197f,0.0361f,0.0599f,-0.0834f,0.0069f,-0.0954f,-0.0272f,-0.0323f,-0.0568f,0.0247f,0.0739f,-0.0358f,-0.0190f,-0.0006f,0.0099f,-0.0275f,-0.0288f,0.0465f,0.0374f,-0.0053f,0.0271f,0.0095f,-0.0170f,-0.0312f,0.0023f,-0.0348f,0.0076f,0.0000f,0.0069f,-0.0091f,-0.0403f,-0.0102f,-0.0133f,-0.0611f,0.0133f,0.0512f,0.0069f,-0.0273f,0.0163f,0.0297f,0.0146f,0.0108f,-0.0548f,-0.0183f,-0.0104f,0.0770f,-0.0844f,-0.1041f,0.0066f,0.0948f,0.1360f,0.0064f,0.2728f,-0.0014f,0.0043f,-0.1948f,0.0500f,0.0035f,-0.0402f,-0.0138f,-0.1034f,-0.0422f,0.1583f,-0.0760f,-0.0140f,-0.2682f,0.0566f,0.3088f,0.0122f,-0.1689f,-0.0427f,-0.1362f,-0.0141f,0.0071f,-0.1191f,-0.0017f,0.0339f,0.0266f,-0.0119f,-0.0269f,0.0120f,-0.0353f,0.0247f,0.0017f,0.0439f,-0.0254f,0.0031f,-0.0244f,0.0200f,0.0106f,-0.0011f,0.0086f,0.0017f,0.0245f,0.0508f,0.0082f,0.0049f,0.0065f,0.0536f,-0.0273f,0.0293f,0.0395f,-0.0370f,-0.0153f,-0.0360f,0.0015f,-0.0254f,-0.0137f,-0.0817f,0.0035f,0.1801f,0.1197f,0.1346f,-0.2071f,-0.0894f,-0.0147f,-0.0376f,0.0186f,-0.0630f,0.0662f,-0.0243f,-0.0012f,-0.0921f,0.0285f,-0.0997f,-0.2304f,-0.2408f,0.2671f,0.0016f,0.2056f,0.0392f,0.1228f,-0.0179f,-0.1342f,0.0704f,-0.2691f,0.0406f,-0.0376f,-0.1415f,0.0011f,0.0306f,0.0694f,-0.2580f,0.1179f,-0.0378f,0.0004f,0.1398f,-0.0117f,0.1221f,-0.0260f,-0.0739f,0.1044f,0.0623f,-0.0756f,0.0851f,-0.0219f,0.0026f,0.0254f,0.1620f,-0.1011f,-0.0846f,-0.0948f,-0.1705f,0.0726f,0.0513f,0.0117f,-0.1602f,0.1186f,-0.0808f,-0.0058f,0.1395f,-0.0353f,-0.0476f,-0.0025f,0.0969f,0.1484f,0.0379f,-0.1780f,-0.1089f,0.0211f,0.0663f,0.0195f,-0.0014f,0.1351f,-0.1228f,-0.0277f,0.0884f,0.0061f,-0.0385f,0.2268f,-0.1196f,-0.0153f,0.0327f,0.0418f,0.0691f,0.2431f,-0.0192f,-0.1026f,0.0211f,-0.1829f,-0.0561f,0.0491f,0.0569f,-0.0338f,0.1764f,0.0041f,-0.0329f,0.0261f,0.0086f,-0.1041f,-0.0059f,-0.0006f,0.1296f,0.0540f,0.0335f,0.0021f,-0.1137f,-0.0560f,-0.0770f,-0.0512f,-0.2226f,0.0992f,0.1100f,-0.1475f,-0.0245f,0.0312f,-0.2243f,0.0026f,-0.0586f,-0.1159f,0.1026f,-0.2070f,-0.0970f,-0.0385f,0.0975f,-0.0895f,-0.0044f,0.0204f,-0.0719f,-0.0304f,-0.0167f,-0.0264f,-0.0146f,0.0152f,-0.0004f,-0.0183f,0.0053f,0.0966f,0.0422f,0.0172f,-0.0168f,-0.0162f,-0.0052f,-0.1302f,-0.0520f,-0.0621f,-0.0121f,-0.0512f,-0.0070f,0.0683f,-0.0108f,0.2697f,-0.0518f,0.0823f,0.0138f,-0.0494f,0.0191f,-0.0109f,0.0559f,0.0884f,0.0005f,0.1184f,-0.1968f,0.0921f,0.0213f,-0.0726f,0.2649f,0.0469f,-0.0066f,-0.0041f,0.0364f,-0.1580f,0.0101f,0.0311f,0.0484f,0.0207f,-0.3509f,0.0691f,-0.0091f,-0.0776f,-0.0697f,-0.0427f,0.0120f,-0.0905f,-0.0581f,0.1354f,0.0173f,0.0291f,-0.0880f,-0.0664f,0.0926f,0.1048f,-0.4618f,0.0001f,-0.2480f,-0.1755f,0.1404f,0.0769f,0.0603f,-0.0089f,-0.0569f,0.1207f,-0.0301f,0.0959f,-0.2389f,-0.0365f,-0.2267f,-0.3510f,0.2829f,0.3253f,-0.0048f,-0.2534f,0.4912f,-0.0148f,0.0269f,0.0569f,-0.2114f,-0.1578f,0.0964f,0.0783f,0.0513f,-0.0168f,-0.1981f,0.3001f,-0.3736f,0.0093f,-0.2788f,-0.0622f,-0.0131f,0.0170f,0.2220f,-0.0453f,-0.0435f,0.1371f,0.2158f,0.1751f,-0.1251f,-0.0652f,-0.8851f,-0.6089f,-0.7700f,0.1955f,-0.0655f,-0.2574f,0.2573f,-0.0150f,-0.0131f,0.1955f,0.2461f,0.0329f,-0.0504f,0.1314f,0.1723f,0.0415f,0.0526f,-0.1479f,0.1963f,0.0062f,0.1480f,-0.0927f,-0.0579f,0.0233f,-0.1631f,-0.0111f,0.0325f,0.0412f,0.1203f,0.0426f,-0.0494f,0.0052f,-0.0472f,0.1336f,0.0805f,-0.1390f,0.0308f,0.2142f,-0.0411f,-0.0246f,0.0037f,0.1684f,0.0622f,-0.0500f,-0.0081f,0.0062f,0.0098f,-0.0039f,-0.0257f,-0.0130f,0.0816f,-0.1057f,-0.0986f,0.0005f,0.0512f,0.0098f,-0.2048f,0.0043f,-0.0138f,0.0372f,-0.1102f,0.0331f,-0.0961f,0.0118f,0.0330f,0.0144f,-0.0642f,-0.1735f,0.0177f,0.0881f,-0.0904f,-0.1514f,0.0162f,0.0657f,0.0046f,0.1268f,0.0483f,0.0079f,-0.0376f,0.0752f,-0.0246f,0.1087f,-0.1536f,0.0013f,-0.1023f,0.0317f,0.0275f,-0.0097f,0.2062f,0.0203f,-0.0167f,-0.0315f,-0.0568f,-0.0527f,0.0326f,-0.0004f,-0.0025f,-0.0797f,-0.0173f,0.1629f,-0.0060f,-0.1620f,0.0041f,0.0387f,-0.0222f,-0.1720f,-0.0603f,0.0453f,-0.0246f,-0.0448f,-0.0298f,-0.0100f,-0.0615f,0.0017f,-0.0896f,-0.0207f,-0.1364f,-0.0114f,-0.0187f,0.0230f,-0.1405f,0.0003f,-0.0308f,-0.0490f,-0.0051f,0.0200f,0.0836f,-0.0016f,0.0458f,0.0609f,0.0002f,0.0196f,0.0021f,-0.0158f,0.0054f,-0.0838f,0.0176f,-0.0574f,-0.1044f,0.1579f,0.0498f,0.0081f,-0.0820f,-0.0126f,0.0264f,-0.1456f,0.0381f,0.0183f,-0.0913f,-0.0792f,0.1044f,0.0466f,0.0883f,-0.0193f,0.0135f,0.1528f,0.0434f,0.0483f,0.0677f,-0.0499f,0.0310f,0.0284f,-0.3241f,0.0105f,-0.0143f,0.1507f,-0.0102f,0.1318f,-0.0192f,0.0710f,0.0806f,0.0466f,-0.0973f,0.0464f,0.0282f,0.0585f,-0.0002f,1.1559f,-0.4661f,0.0113f,1.5986f,0.1451f,0.0525f,-0.0231f,0.0963f,0.0025f,0.0010f,-0.1598f,-0.0909f,-0.0246f,0.0645f,-0.0015f,0.0008f,-2.1716f,-0.9681f,-0.5246f,-0.0130f,-0.7833f,0.1884f,0.9687f,-0.0094f,-0.0073f,-0.9344f,-0.7226f,-0.0406f,0.0006f,0.4028f,0.0269f,0.0188f,0.0469f,0.3383f,-0.1032f,1.0943f,-0.2063f,0.0225f,0.0804f,0.3365f,-0.0315f,0.0527f,-0.1346f,0.4850f,0.1509f,0.0943f,-0.0298f,-0.3425f,-0.0386f,-1.2431f,0.0954f,0.0443f,-0.1061f,-0.5692f,0.5039f,-0.0178f,-0.3363f,-0.1674f,-0.3178f,0.2600f,-0.0465f,0.4712f,-0.1111f,0.1351f,0.5575f,0.7110f,-0.0198f,0.2344f,-0.0735f,-0.0696f,0.0142f,-0.3182f,0.0165f,0.0279f,0.0829f,0.5379f,-0.0915f,0.1060f,-0.0007f,-0.2912f,0.2019f,0.0786f,-0.4991f,0.0247f,-0.1182f,-0.4136f,-0.0477f,0.0158f,0.6436f,-0.9575f,0.5775f,-0.3324f,-0.0362f,0.0768f,-0.0219f,-0.0335f,-0.4812f,0.5272f,0.0270f,1.1463f,0.7900f,-0.0065f,-0.0162f,0.7127f,0.0269f,-0.0154f,-0.1160f,0.3702f,-0.0322f,0.0637f,0.0203f,-0.1223f,0.4917f,0.7223f,0.0277f,0.0161f,0.8297f,-0.8537f,0.5033f,-0.0232f,0.8524f,0.5871f,-0.5162f,-0.0737f,0.0294f,1.4565f,0.0452f,0.1373f,-0.5680f,-0.3125f,-0.1255f,0.3239f,-0.4982f,0.0608f,-0.0032f,0.0769f,0.0144f,0.0081f,-0.0119f,-0.2141f,-0.0143f,0.1063f,0.0161f,0.1873f,-0.0328f,0.1690f,-0.4520f,0.0149f,0.5636f,1.3396f,0.3036f,0.0146f,0.5067f,0.2457f,-0.0522f,0.0035f,-0.0130f,0.0924f,-0.0538f,-0.0525f,-0.5773f,0.4612f,-0.1057f,0.0147f,-0.3079f,-0.0238f,-0.0248f,-0.3947f,-0.0046f,-0.0354f,0.1097f,-0.4546f,-0.0631f,0.0807f,0.0191f,0.0519f,0.3044f,0.3116f,-0.1952f,-0.0236f,0.6342f,-0.9489f,-0.2567f,-0.0194f,0.0204f,0.1982f,-0.2281f,0.3809f,-0.0431f,-0.4776f,-0.0307f,0.0388f,-0.0298f,0.0711f,0.0562f,0.0188f,-0.2911f,0.0485f,-0.0189f,-0.1302f,-0.0065f,-0.0210f,-0.1476f,-0.2802f,-0.0213f,0.0195f,-0.0218f,-0.1033f,0.1446f,0.2259f,-0.5741f,-0.0582f,0.3669f,0.0335f,-0.0716f,-0.0058f,-0.1608f,-1.5851f,0.1814f,-0.3184f,0.0324f,0.2138f,-0.0600f,-0.0848f,-0.4061f,0.4066f,0.0053f,0.2987f,0.2765f,-0.1397f,-0.0146f,-0.4468f,0.0166f,0.0019f,-0.1483f,-0.2872f,-0.0842f,-0.0223f,0.0342f,-0.2043f,0.4530f,0.6728f,0.0662f,0.0325f,0.7234f,-0.0833f,-0.3267f,-0.0203f,-0.0360f,0.4929f,-0.2747f,0.6856f,-0.0590f,0.3946f,-0.0100f,-0.0090f,-0.1611f,0.3699f,0.0532f,0.5933f,-0.3283f,-0.0733f,-0.0250f,0.1363f,0.0167f,0.0016f,0.0970f,0.0706f,0.0246f,0.1807f,0.0047f,-0.1329f,0.0445f,0.2285f,-0.4619f,-0.0091f,0.5988f,-0.5107f,0.4918f,-0.0136f,0.0440f,0.0747f,-0.2353f,-0.2446f,-0.0031f,0.1739f,0.0679f,0.0062f,-0.7076f,0.3897f,-0.0214f,0.9536f,-0.9459f,0.0255f,-0.0206f,0.6151f,-0.0070f,-0.0239f,-0.1206f,0.3677f,-0.0221f,-0.0227f,0.0007f,-0.0321f,0.1749f,0.0817f,-0.2606f,-0.0211f,0.8264f,-0.4669f,0.5468f,-0.0075f,0.8147f,0.5542f,-0.4984f,-0.8927f,0.0109f,0.2114f,0.0484f,0.0720f,-0.4751f,0.0503f,-0.0325f,0.4026f,0.2096f,-0.0603f,0.0049f,0.3335f,-0.0329f,-0.0029f,-0.0462f,0.2250f,-0.1089f,0.1196f,-0.0091f,0.0400f,0.2728f,0.2986f,-0.0237f,-0.0279f,0.4555f,-0.1818f,0.4676f,0.0152f,-0.1556f,0.1151f,-0.3063f,0.7302f,0.0310f,-0.0701f,0.0258f,-0.0509f,-0.0138f,0.1512f,-0.1281f,0.1446f,0.1340f,-0.1003f,-0.0114f,0.1581f,0.0261f,0.0111f,0.1042f,-0.2264f,-0.0786f,0.1492f,0.0092f,0.0089f,-0.0566f,-0.0836f,-0.4139f,0.0158f,0.2848f,-0.1923f,0.4246f,-0.0080f,-0.5711f,0.0727f,0.2441f,-0.1630f,0.0085f,0.0693f,-0.0861f,-0.0339f,0.1446f,0.0244f,-0.0245f,-0.0049f,-0.0968f,0.0105f,-0.0068f,-0.3327f,0.0149f,-0.0097f,-0.0117f,0.1211f,-0.0198f,-0.0487f,0.0014f,0.0185f,0.1934f,0.2462f,-0.0639f,-0.0008f,0.0033f,0.0979f,-0.3952f,-0.0058f,-0.0693f,-0.0210f,0.1796f,-0.0458f,-0.0004f,0.0941f,0.0194f,0.0068f,0.0262f,-0.0496f,-0.0318f,0.1833f,-0.0142f,0.0657f,-0.0432f,0.1364f,0.0349f,0.0296f,-0.0704f,-0.0261f,-0.0302f,0.1184f,0.0242f,-0.0308f,-0.2069f,0.0460f,-0.1042f,0.0115f,0.0280f,0.1240f,0.0765f,-0.0072f,0.1521f,0.0131f,0.0197f,-0.0359f,0.0111f,0.0342f,0.1268f,-0.0281f,-0.0085f,-0.1022f,-0.0177f,0.1140f,0.0416f,-0.0058f,0.0124f,0.0357f,0.0264f,-0.0388f,-0.0670f,0.0018f,-0.0198f,-0.0339f,-0.0180f,-0.0267f,0.0379f,0.1048f,-0.1323f,-0.0125f,0.0016f,-0.1002f,0.0825f,0.0008f,0.0835f,0.0039f,0.0561f,0.0374f,0.0050f,-0.1373f,0.0141f,0.0519f,-0.0166f,-0.0903f,0.0610f,-0.1578f,-0.0308f,0.0721f,-0.0079f,-0.0385f,-0.0423f,-0.0365f,0.1960f,0.0763f,0.0066f,0.0763f,-0.0132f,0.0671f,0.0024f,0.0569f,0.0308f,-0.0628f,-0.1011f,-0.0077f,-0.0612f,0.0427f,0.0021f,-0.0225f,0.0567f,0.0264f,-0.0134f,-0.1739f,-0.0730f,0.0009f,-0.0346f,-0.0043f,0.0255f,-0.0268f,-0.0342f,-0.0305f,0.0078f,-0.0746f,0.0233f,0.0027f,0.1948f,0.0013f,-0.0321f,-0.1115f,-0.0391f,-0.1889f,-0.0108f,-0.0963f,0.0319f,-0.0141f,-0.1179f,0.0142f,-0.0564f,-0.0078f,-0.0167f,-0.0476f,-0.0657f,-0.0404f,0.0138f,0.1234f,-0.0151f,-0.0205f,-0.0281f,-0.0372f,0.0568f,0.0967f,0.0857f,0.0095f,-0.0116f,-0.0847f,0.0239f,-0.0527f,0.0567f,-0.1240f,-0.1070f,-0.0637f,-0.0014f,0.0032f,-0.0233f,0.1052f,-0.1419f,-0.0206f,0.0613f,-0.0614f,-0.0956f,-0.0015f,-0.0313f,-0.0125f,0.0267f,0.0802f,0.0015f,0.0195f,0.0113f,0.0367f,0.0073f,-0.0042f,0.0668f,0.0469f,-0.1198f,0.0570f,-0.0070f,0.1664f,-0.0407f,0.0386f,0.0184f,0.0848f,0.0042f,0.0279f,0.0442f,-0.1461f,-0.1069f,-0.1179f,0.1694f,0.0436f,-0.0140f,0.1486f,0.1978f,0.0213f,-0.2741f,-0.1178f,0.0098f,-0.0921f,-0.0159f,-0.0760f,-0.0344f,-0.0594f,0.1772f,0.0490f,-0.0866f,0.0051f,0.0514f,-0.0004f,-0.0186f,-0.0258f,0.0111f,-0.0169f,0.0572f,-0.0662f,0.0410f,0.0643f,0.0260f,0.0045f,-0.0949f,0.0903f,0.2039f,0.0318f,-0.1171f,-0.0305f,-0.0829f,0.0075f,-0.0693f,-0.0733f,0.0639f,-0.1523f,0.0286f,0.0427f,0.0857f,-0.0421f,0.1767f,-0.0386f,0.1203f,-0.1321f,-0.0202f,0.0584f,-0.0336f,0.3577f,-0.0212f,-0.0523f,0.0266f,-0.2142f,-0.1231f,0.1701f,-0.0089f,0.0748f,-0.0192f,0.1287f,0.0335f,-0.0593f,-0.1290f,0.0110f,-0.1326f,0.0193f,-0.3652f,0.0243f,0.1552f,-0.3306f,-0.0045f,-0.1450f,-0.1044f,-0.0926f,0.0412f,-0.2091f,0.0944f,0.0888f,-0.0715f,0.1854f,-0.0063f,0.0037f,0.0062f,-0.0570f,-0.0549f,0.1778f,0.0078f,0.0708f,-0.0211f,0.1153f,0.1920f,0.1052f,-0.0843f,-0.0690f,-0.2388f,0.0967f,-0.1362f,0.0015f,-0.1134f,-0.1082f,0.0709f,0.1152f,-0.0292f,-0.0712f,-0.1526f,0.0185f,0.1430f,-0.0978f,0.1051f,-0.0157f,0.0128f,-0.0677f,0.0126f,-0.0140f,0.0081f,0.0261f,-0.0090f,0.0831f,0.0387f,0.0342f,-0.0363f,-0.0265f,-0.1063f,0.0364f,0.1967f,-0.0201f,-0.2578f,0.1191f,0.0333f,-0.0349f,0.1589f,0.0062f,-0.0910f,-0.2051f,-0.0188f,0.1103f,-0.0940f,0.0276f,0.0571f,-0.1923f,0.0134f,-0.2016f,0.0603f,-0.1529f,0.0169f,0.2455f,0.0304f,0.0132f,-0.0617f,-0.0973f,-0.1387f,-0.0491f,-0.0277f,-0.0635f,-0.1071f,-0.1231f,0.1443f,0.0029f,-0.1068f,0.0321f,0.1522f,-0.0789f,-0.2097f,-0.0048f,0.0650f,-0.0767f,-0.1618f,-0.0573f,-0.0000f,-0.0153f,-0.0815f,-0.0834f,0.0449f,0.2547f,-0.0721f,-0.1178f,-0.0576f,0.2103f,0.0804f,0.0042f,-0.1789f,0.1796f,-0.1108f,0.0695f,0.0274f,0.0073f,0.1810f,-0.0588f,0.0432f,0.0217f,0.0284f,0.0018f,0.0244f,-0.0413f,-0.0421f,-0.0927f,-0.2284f,0.1301f,0.0151f,0.1510f,0.0541f,0.0230f,0.0771f,-0.0627f,-0.0153f,-0.1854f,0.0582f,0.0680f,-0.0024f,0.3871f,0.0032f,0.0099f,-0.0320f,-0.1625f,-0.0604f,0.0339f,0.0348f,-0.0306f,-0.2034f,-0.1214f,0.2197f,0.0320f,0.0313f,-0.0574f,0.0799f,0.0278f,-0.1076f,0.0135f,-0.0963f,0.0772f,0.0399f,0.0050f,0.0313f,-0.1105f,0.2039f,-0.2223f,-0.0179f,-0.2055f,0.2382f,0.1354f,-0.0640f,-0.0811f,-0.0287f,-0.0817f,-0.0296f,-0.2610f,0.0104f,0.0732f,-0.0171f,0.1903f,-0.2065f,-0.2368f,-0.0248f,-0.1103f,-0.2524f,0.1287f,-0.0365f,0.0675f,-0.0468f,-0.0575f,0.0339f,0.1083f,0.1365f,0.0666f,0.0198f,0.1189f,0.2585f,-0.1053f,-0.0570f,-0.2559f,0.1697f,-0.1065f,0.0235f,0.2275f,0.0017f,-0.0184f,0.0545f,0.0094f,-0.0706f,0.0808f,0.0261f,-0.0160f,-0.0933f,-0.2327f,0.1605f,0.0350f,-0.2791f,0.0137f,-0.2071f,0.0413f,-0.0505f,-0.0182f,0.1839f,-0.0415f,-0.0679f,-0.1138f,0.0052f,-0.0012f,0.0170f,0.0187f,-0.0172f,0.0042f,-0.1155f,0.0246f,0.0386f,-0.0213f,-0.0202f,0.0189f,-0.0636f,-0.1912f,0.0407f,-0.0500f,-0.0203f,-0.0585f,-0.0861f,-0.1711f,-0.0149f,0.0100f,-0.0035f,-0.1226f,-0.1310f,-0.0003f,-0.0381f,-0.0812f,0.0957f,-0.0190f,0.0036f,-0.0720f,-0.0152f,-0.0000f,-0.0000f,-0.0000f,-0.0000f,0.0000f,0.0000f,-0.0000f,-0.0000f,0.0000f,-0.0000f,-0.0000f,-0.0000f,0.0000f,0.0000f,-0.0000f,0.0000f,-0.0000f,0.0000f,0.0000f,-0.0000f,0.0000f,-0.0000f,0.0000f,-0.0000f,-0.0000f,0.0000f,0.0000f,-0.0000f,0.0000f,0.0000f,0.0000f,-0.0000f,-0.0000f,-0.0000f,-0.0000f,0.0000f,0.0000f,-0.0000f,0.0000f,-0.0000f,0.0000f,-0.0000f,-0.0000f,-0.0000f,0.0000f,-0.0000f,0.0000f,0.0000f,0.0000f,0.0000f,0.0000f,-0.0000f,0.0000f,0.0000f,-0.0000f,-0.0000f,-0.0000f,0.0000f,0.0000f,-0.0000f,0.0000f,-0.0000f,0.0000f,0.0000f,0.1179f,-0.1008f,0.0735f,0.0323f,0.0533f,0.0513f,0.0188f,0.0624f,-0.0825f,-0.0396f,-0.0094f,-0.0021f,-0.0668f,-0.0074f,0.1629f,-0.0470f,0.0973f,0.0855f,0.0448f,-0.0261f,-0.0390f,0.2850f,-0.1401f,0.1103f,0.0432f,-0.1354f,0.0742f,0.0625f,0.4642f,0.0295f,-0.1037f,0.0259f,0.0409f,-0.1872f,-0.1487f,-0.0355f,0.0496f,0.0651f,0.0379f,0.0045f,0.0720f,0.0052f,-0.0060f,-0.0040f,0.1183f,-0.0286f,-0.0134f,0.0038f,-0.0407f,0.0929f,0.1630f,0.1673f,0.0115f,0.0558f,0.1557f,-0.0603f,0.0207f,-0.1132f,0.0048f,-0.0261f,0.0682f,0.0237f,0.0083f,0.0045f,0.0255f,0.0137f,-0.1237f,-0.0508f,-0.0884f,-0.0156f,0.0448f,-0.0133f,0.3073f,-0.0203f,0.0159f,-0.0421f,0.1479f,-0.0375f,-0.0314f,0.0065f,-0.2225f,0.0677f,-0.1288f,0.1427f,0.0058f,-0.1233f,0.0985f,0.1658f,-0.0044f,-0.2638f,-0.0583f,0.0115f,0.1688f,0.0183f,0.0431f,0.0386f};
static constexpr float cfB[]={-0.0369f,2.2723f,-1.1508f,0.0765f,-4.0010f,2.2150f,0.1043f,0.0484f,1.6505f,-0.0672f,0.0542f,-0.1805f,-2.1953f,0.2197f,-0.2975f,-0.0338f,0.2211f,-2.6403f,-4.8787f,1.6984f,0.0121f,-2.9437f,2.6490f,0.2539f,0.0390f,-2.7776f,3.6998f,0.8617f,0.6379f,0.0206f,-3.8669f,0.0684f};
static constexpr float cfV[]={0.0143f,0.0127f,0.0238f,0.0242f,-0.0106f,-0.0024f,0.0222f,0.0147f,0.0168f,0.0114f,0.0279f,-0.0070f,0.0310f,0.0003f,0.0544f,-0.0245f,-0.0379f,-0.0210f,0.0045f,0.0150f,0.0257f,0.0060f,-0.0063f,0.0409f,0.0368f,0.0006f,-0.0729f,-0.1837f,-0.1835f,-0.0488f,0.0228f,0.1806f,0.3014f,0.0748f,-0.2432f,-0.1380f,-0.3144f,0.0840f,0.1956f,-0.0368f,-0.0470f,0.0053f,0.0817f,0.1046f,0.0826f,-0.0367f,-0.0226f,0.0323f,0.0608f,0.0356f,0.0126f,0.0632f,0.0433f,0.0090f,-0.0278f,-0.0084f,0.0040f,0.1311f,-0.0048f,0.1807f,0.0458f,-0.0413f,-0.0478f,-0.0583f,0.0033f,-0.1738f,-0.1510f,-0.1455f,-0.0290f,-0.0195f,-0.0365f,0.0262f,0.0484f,0.0393f,0.0403f,0.0335f,-0.0027f,0.0228f,-0.0090f,-0.0187f,0.0255f,-0.0344f,0.0155f,0.0198f,0.0394f,0.0175f,0.0249f,0.0000f,0.0142f,0.0114f,-0.0028f,0.0163f,0.0397f,0.0517f,0.0926f,0.1250f,0.1308f,0.1306f,0.0735f,0.0519f,-0.2222f,-0.2957f,-0.2015f,-0.0787f,0.0318f,-0.1445f,-0.2363f,-0.2836f,0.0940f,0.0937f,0.0363f,0.1719f,0.1462f,0.1233f,0.0449f,0.0380f,-0.0301f,-0.0703f,-0.0552f,0.0045f,-0.0453f,-0.0472f,-0.0022f,0.1614f,0.0717f,-0.1084f,-0.1845f,0.0172f,-0.1611f,-0.0346f,0.1196f,0.0593f,0.0600f,-0.0023f,0.0978f,0.0943f,0.0865f,0.0302f,0.0023f,-0.0037f,-0.0132f,-0.0289f,-0.0428f,-0.0081f,0.0021f,-0.0040f,0.0124f,0.0003f,-0.0287f,-0.0114f,-0.0788f,0.0245f,0.0124f,-0.0477f,0.0083f,-0.0038f,-0.0075f,0.0221f,0.0201f,-0.0011f,0.0127f,-0.0062f,-0.0032f,0.0047f,-0.0038f,0.0107f,-0.0037f,-0.0002f,-0.0022f,0.0103f,0.0021f,0.0003f,0.0016f,0.0195f,-0.0056f,0.0136f,-0.0056f,-0.0021f,0.0005f,-0.0050f,0.0087f,0.0062f,-0.0074f,0.0094f,-0.0792f,-0.0386f,-0.0491f,-0.0796f,-0.0766f,-0.0684f,-0.0437f,-0.0593f,0.0150f,0.0868f,0.1084f,0.2718f,-0.0087f,0.2380f,0.2064f,0.1874f,-0.1200f,-0.1175f,-0.0163f,-0.1359f,-0.0980f,-0.1023f,-0.1342f,0.0097f,0.0035f,0.0055f,-0.0025f,0.0081f,0.0074f,0.0038f,0.0131f,-0.0080f,-0.0118f,0.0107f,-0.0025f,-0.0035f,0.0035f,-0.0160f,0.0145f,-0.0064f,-0.0070f,0.0049f,0.0012f,-0.0056f,-0.0012f,0.0072f,-0.0002f,0.0108f,0.0159f,0.0137f,0.0019f,0.0049f,-0.0037f,-0.0134f,0.0002f,0.0070f,-0.0006f,-0.0095f,0.0191f,0.0033f,0.0011f,-0.0084f,-0.0013f,-0.0005f,0.0006f,0.0022f,0.0094f,-0.0097f,0.0083f,-0.0318f,-0.0410f,-0.0177f,-0.0135f,0.0139f,0.0106f,0.0048f,-0.0063f,-0.0409f,-0.1065f,-0.0572f,-0.0090f,0.0512f,-0.0437f,0.0806f,0.0205f,0.0049f,0.0088f,0.0011f,0.0343f,0.0118f,0.0009f,0.0079f,-0.0063f,-0.0444f,-0.0870f,-0.1021f,-0.0859f,-0.1264f,-0.0944f,-0.0348f,0.1742f,0.2033f,0.0688f,0.0175f,0.0094f,-0.0223f,0.0650f,0.2190f,-0.0184f,-0.0081f,0.0110f,-0.0458f,-0.0164f,-0.0026f,-0.0143f,-0.0098f,-0.0027f,-0.0074f,0.0028f,-0.0161f,-0.0144f,-0.0278f,-0.0517f,0.0146f,-0.0128f,-0.0223f,-0.0042f,-0.0097f,-0.0193f,0.0224f,-0.0273f,-0.0023f,0.0185f,-0.0048f,-0.0269f,0.0105f,0.0111f,0.0306f,0.0174f,0.0030f,-0.0036f,-0.0074f,0.0244f,0.0423f,0.0292f,0.0322f,0.0187f,0.0398f,0.0626f,-0.0741f,0.0399f,0.0014f,0.0286f,-0.0228f,0.0366f,0.0256f,-0.0099f,-0.0484f,-0.0446f,-0.0219f,0.0355f,-0.0027f,0.0019f,-0.0006f,0.0063f,-0.0009f,-0.0034f,0.0048f,0.0033f,-0.0022f,0.0002f,0.0013f,0.0026f,-0.0033f,0.0008f,-0.0120f,-0.0048f,0.0007f,-0.0073f,-0.0022f,-0.0140f,-0.0121f,0.0114f,-0.0002f,0.0751f,0.0690f,0.0406f,0.0090f,0.0149f,0.0365f,0.0522f,0.0737f,0.0082f,-0.0128f,-0.0960f,-0.0249f,-0.0524f,-0.0285f,0.0090f,0.0346f,0.0068f,-0.0080f,0.0049f,-0.0959f,-0.0835f,-0.0433f,0.0193f,0.1478f,0.1515f,0.1043f,0.0421f,-0.0556f,-0.0623f,0.0767f,0.1283f,-0.1825f,-0.0992f,0.0489f,-0.4521f,-0.0653f,-0.5179f,-0.0226f,-0.0885f,0.1104f,0.1096f,-0.0062f,0.2155f,0.1638f,0.1452f,0.0666f,-0.0405f,0.0053f,0.0988f,0.0988f,0.0751f,0.1397f,0.0872f,0.0454f,-0.3787f,-0.3828f,-0.1107f,0.2254f,0.0698f,0.3138f,0.0350f,-0.2661f,0.0023f,-0.0169f,0.0007f,-0.0610f,-0.0530f,-0.0530f,0.0556f,0.0473f,0.0389f,0.0481f,0.0615f,0.0503f,0.0487f,0.0446f,0.0435f,-0.0333f,-0.0785f,-0.1282f,-0.0658f,0.0093f,-0.0948f,-0.1490f,-0.1509f,0.0630f,0.0643f,0.0025f,0.0753f,0.0669f,0.0786f,0.0200f,-0.0053f,0.0020f,0.0147f,0.0078f,0.0142f,-0.0018f,0.0049f,0.0029f,-0.0015f,-0.0008f,0.0037f,-0.0006f,0.0182f,-0.0007f,-0.0077f,-0.0084f,0.0014f,-0.0105f,-0.0027f,-0.0077f,-0.0021f,0.0038f,0.0085f,0.0327f,-0.0337f,-0.0933f,-0.1000f,-0.0860f,-0.1355f,-0.0954f,-0.0308f,0.2047f,0.2519f,-0.0038f,-0.0955f,-0.0453f,-0.1359f,-0.0250f,0.2000f,-0.0031f,0.0079f,-0.0101f,0.0679f,0.0841f,0.0849f,-0.0119f,0.0816f,0.0689f,0.0791f,0.0586f,0.0521f,0.0479f,0.0885f,0.0982f,0.0546f,0.0993f,-0.0392f,-0.1523f,-0.0138f,0.0139f,-0.0578f,-0.0037f,0.1104f,0.1074f,0.0034f,-0.3232f,-0.3069f,-0.3243f,0.0241f,0.0587f,0.0484f,0.0820f,0.1051f,0.0687f,0.0850f,0.0703f,0.0654f,-0.0810f,-0.1545f,-0.1365f,-0.1841f,0.0050f,-0.1716f,-0.1436f,-0.1948f,0.0964f,0.0800f,0.0005f,0.0998f,0.0739f,0.0693f,0.0536f,-0.0050f,-0.0126f,-0.0093f,0.0012f,-0.0045f,-0.0068f,0.0003f,0.0007f,-0.0018f,0.0034f,-0.0002f,-0.0005f,-0.0079f,-0.0010f,0.0030f,-0.0162f,0.0056f,0.0052f,-0.0002f,0.0123f,0.0093f,-0.0007f,-0.0049f,-0.2248f,-0.2117f,-0.0144f,0.0292f,0.0576f,0.0575f,0.0315f,-0.0885f,-0.0124f,0.0251f,-0.0315f,0.0733f,0.1516f,0.1755f,-0.1194f,-0.0583f,0.0159f,0.0217f,-0.0017f,0.0689f,0.0357f,0.0095f,-0.0237f,-0.1514f,-0.0264f,0.1279f,0.0632f,-0.0932f,0.0605f,0.0894f,-0.0132f,-0.1150f,0.0010f,0.2919f,0.2687f,-0.1643f,0.2853f,0.2309f,-0.0248f,-0.1387f,-0.1592f,-0.0150f,-0.1625f,-0.1509f,-0.1546f,-0.1091f,-0.0487f,-0.0147f,0.0647f,0.0969f,0.0877f,0.1028f,0.0513f,-0.0141f,-0.2236f,-0.2381f,-0.1125f,0.0930f,0.0842f,0.0764f,-0.1259f,-0.2401f,0.0202f,0.0139f,-0.0098f,0.1023f,0.0692f,0.0586f,0.0056f,-0.0675f,-0.0337f,0.0015f,-0.0001f,-0.0307f,-0.0116f,-0.0114f,-0.0385f,-0.0126f,0.0334f,0.0623f,0.1569f,0.0218f,0.1361f,0.0826f,0.0292f,-0.0630f,-0.0708f,-0.0089f,-0.0856f,-0.0769f,-0.0783f,-0.0410f,-0.0049f,-0.0135f,-0.0051f,0.0043f,-0.0054f,-0.0216f,0.0081f,-0.0020f,-0.0014f,-0.0126f,0.0028f,-0.0138f,-0.0226f,0.0052f,0.0055f,0.0044f,0.0246f,0.0336f,0.0028f,0.0189f,0.0119f,0.0030f,-0.0019f,-0.0337f,0.0113f,-0.0092f,-0.0228f,-0.0453f,-0.0037f,0.0139f,-0.0216f,-0.0300f,0.0580f,0.1728f,0.1848f,-0.0144f,0.2374f,0.2249f,0.0703f,-0.1007f,-0.1067f,0.0080f,-0.1890f,-0.1788f,-0.1637f,-0.0398f,-0.0118f,-0.0186f,-0.0067f,0.0048f,-0.0001f,-0.0342f,-0.0150f,-0.0100f,-0.0007f,-0.0300f,0.0010f,-0.0519f,-0.0077f,0.0226f,-0.0236f,0.0051f,-0.0098f,-0.0211f,0.0027f,-0.0304f,0.0030f,0.0087f,-0.0361f};
static constexpr float cfC[]={-0.0973f,-0.1180f,-0.0594f,0.0236f,0.1754f,0.1150f,0.0249f,-0.0358f,-0.5663f,-0.5855f,-0.2174f,0.1925f,0.3302f,0.1622f,-0.1681f,-0.3860f,0.0641f,0.0822f,0.0590f,0.4095f,0.3520f,0.3617f,0.2346f};

struct Frame { Player body; Dart disc; Action action; };
struct Candidate { V walk, aim; int type=A_NONE; };
struct Bot {
    // Selection among tactical profiles is fixed before the match.
    int opening=0;
    static int selectOpening(const GameInfo& game) {
        const auto& terrain=game.M().c;
        switch(std::count(terrain.begin(),terrain.end(),C_PIT)) {
            case 424: return 1; // twinlakes
            case 344: return 1; // yinyang
            case 256: return 5; // stonecircle
            case 416: return 3; // skybridge
            case 220: return 2; // ruins
            case 312: return 3; // icefloes
            default: return 0;
        }
    }
    bool openingDone=false;
    // Some arenas reward good cover; the thin ice map punishes an optimistic single forecast.
    bool scoreCover=false, requireConsensus=false;
    int profile=0;
    int chooseProfile(const GameInfo& game) const {
        const auto& tiles=game.M().c;
        switch(std::count(tiles.begin(),tiles.end(),C_PIT)) {
            case 424: return 1; // twinlakes
            case 344: return 1; // yinyang
            case 256: return 5; // stonecircle
            case 416: return 3; // skybridge
            case 220: return 2; // ruins
            case 312: return 3; // icefloes
            default: return 0;
        }
    }
    std::array<V,5> forecasts{};
    struct MotionGuess {
        std::array<V,3> expert;
        int group=0, stamp=-1;
    };
    MotionGuess pending[32][4]{};
    double meanError[4][4][3]{};
    int samples[4][4]{};
    V residual[4][4]{};
    bool learned=false;
    float actionPrior[23]{};
    float commitment[3]={.15f,.15f,.15f};
    // A prediction is scored only when the matching delayed observation arrives.
    // All measurements live inside this match and are indexed by time and motion class.
    void calibrate(const Obs& o) {
        int delay=int(gi->cfg.delay);
        const Player& e=o.p[them];
        V real=xy(e);
        int group=e.st==S_DASH ? 2:(e.st==S_FREE ? (velocity(e).length()>100 ? 1:0):3);
        for(int n=0;n<4;++n) {
            int due=tick-delay-4*n;
            if(due>=0) {
                const auto& old=pending[due%32][n];
                if(old.stamp==due) {
                    int family=old.group;
                    int count=++samples[family][n];
                    double alpha=1./std::min(18,count);
                    for(int k=0;k<3;++k) {
                        double& loss=meanError[family][n][k];
                        loss+=alpha*(std::min(3800.,dist(real,old.expert[k]))-loss);
                    }
                    V error=real-old.expert[0];
                    double len=error.length();
                    if(len>1900) error=error*(1900./len);
                    residual[family][n]=residual[family][n]*(1-alpha)+error*alpha;
                }
            }
            auto& next=pending[tick%32][n];
            next.stamp=tick; next.group=group; next.expert[0]=forecasts[n+1];
            next.expert[1]=real; next.expert[2]=real;
            V v=velocity(e);
            int horizon=delay+4*n;
            for(int j=0;j<horizon;++j) {
                V nextPos=next.expert[1]+v;
                if(!ground(nextPos,tick-delay+j)) break;
                next.expert[1]=nextPos;
                if(e.st==S_DASH && j>=e.timer-gi->cfg.dash_post-1) v=v.unit()*gi->cfg.run_v;
                if(e.st==S_STUN) v=v*(gi->cfg.kick_keep*.001);
            }
            int count=samples[group][n];
            if(count<3) continue;
            double total=0;
            V estimate{};
            double scale=280+80*n;
            for(int k=0;k<3;++k) {
                double w=(k==0?5.:1.)*std::exp(-meanError[group][n][k]/scale);
                estimate=estimate+next.expert[k]*w;
                total+=w;
            }
            double trust=std::min(1.,count/16.);
            forecasts[n+1]=forecasts[n+1]*(1-trust)+estimate*(trust/total)
                +residual[group][n]*(.45*trust);
        }
    }
    void forecast(const Obs& o) {
        learned=o.p[them].vis && o.p[them].alive;
        if(!learned) return;
        const auto f=features(*gi,o);
        const auto view=relativeView(o);
        float h[48];
        std::copy_n(hiddenBias,48,h);
        for(int i=0;i<30;++i) for(int j=0;j<48;++j) h[j]+=float(f[i])*inputWeights[i*48+j];
        float y[8];
        std::copy_n(outputBias,8,y);
        for(int j=0;j<48;++j) {
            float v=std::tanh(h[j]);
            for(int k=0;k<8;++k) y[k]+=v*outputWeights[j*8+k];
        }
        
        auto ctx=motionContext(o,f);
        float qh[32];
        std::copy_n(cfB,32,qh); std::copy_n(cfC,23,actionPrior);
        for(int i=0;i<52;++i) for(int j=0;j<32;++j) qh[j]+=ctx[i]*cfW[i*32+j];
        for(int j=0;j<32;++j) {
            float s=std::tanh(qh[j]);
            for(int k=0;k<23;++k) actionPrior[k]+=s*cfV[j*23+k];
        }
        float latent[48],out[11];
        std::copy_n(ctxBias,48,latent);
        std::copy_n(ctxOffset,11,out);
        for(int i=0;i<52;++i) for(int j=0;j<48;++j) latent[j]+=ctx[i]*ctxIn[i*48+j];
        for(int j=0;j<48;++j) {
            float activated=std::tanh(latent[j]);
            for(int k=0;k<11;++k) out[k]+=activated*ctxOut[j*11+k];
        }
        for(int k=0;k<8;++k) y[k]+=0.85*out[k];
        for(int k=0;k<3;++k) commitment[k]=1.f/(1.f+std::exp(-std::clamp(out[8+k],-20.f,20.f)));
        forecasts[0]={view.x,view.y};
    
        for(int n=0;n<4;++n)
            forecasts[n+1]={view.x+1000*(view.dx*y[n*2]-view.dy*y[n*2+1]),
                            view.y+1000*(view.dy*y[n*2]+view.dx*y[n*2+1])};
        calibrate(o);
    }
    V estimate(double relativeTime) const {
        double q=std::clamp(1.+relativeTime*.25,0.,4.);
        int i=std::min(3,int(q));
        return forecasts[i]+(forecasts[i+1]-forecasts[i])*(q-i);
    }
    std::array<Frame,64> past{};
    std::array<V,16> compass{};
    int us=0, them=1, tick=0, sight=-999;
    Player lastSeen;
    V anchor;
    std::vector<int> route, coverRoute;
    V cover;
    int coverUntil=-1;
    void scoutCover(int t) {
        const Map& m=gi->M();
        const Player& self=past[t%64].body;
        auto cost=grid_dist(*gi,cell_index(self.x),cell_index(self.y),t);
        double best=-1e30;
        coverUntil=-1;
        for(int y=0;y<m.ny;++y) for(int x=0;x<m.nx;++x) {
            int steps=cost[y*m.nx+x];
            if(steps<0 || m.at(x,y)!=C_GRASS) continue;
            int fall=wave_fall_step(gi->cfg,m.wave(x,y));
            if(fall>=0 && fall<t+65) continue;
            V q={double(cell_center(x)),double(cell_center(y))};
            if(circle_hits_wall(m,gi->cfg.body_r,q.x,q.y)) continue;
            double s=-dist(q,anchor)*.28-steps*8.;
            for(int i=0;i<16;i+=2) if(ground(q+compass[i]*650,t+40)) s+=48;
            if(s>best) {best=s; cover=q; coverUntil=(fall<0?int(gi->cfg.steps):fall)-40;}
        }
        if(coverUntil>=t) coverRoute=grid_dist(*gi,cell_index(cover.x),cell_index(cover.y),t);
    }
    const GameInfo* gi=nullptr;

    bool ground(V v,int t) const { return standable(*gi,std::lround(v.x),std::lround(v.y),t); }
    void init(const GameInfo& game) {
        const auto& tiles=game.M().c;
        auto pitCount=std::count(tiles.begin(),tiles.end(),C_PIT);
        scoreCover=(pitCount==344 || pitCount==416);
        requireConsensus=(pitCount==312);
        keepBlade=(pitCount==256 || pitCount==344 || pitCount==424);
        shortPickup=(pitCount!=312);
        reserveBlade=(pitCount!=312);
        switch(pitCount) {
        case 344: valueExpert=1; break; // yinyang: result
        case 256: valueExpert=3; break; // stonecircle: tactics
        case 416: valueExpert=2; break; // skybridge: survive
        default: valueExpert=0;
        }
        gi=&game; profile=chooseProfile(game); opening=selectOpening(game); us=game.seat; them=1-us;
        for(int i=0;i<16;++i) compass[i]={std::cos(i*0.392699081698724),std::sin(i*0.392699081698724)};
        const Map& m=game.M();
        V center={m.width()*.5,m.height()*.5};
        double best=-1e30;
        for(int y=0;y<m.ny;++y) for(int x=0;x<m.nx;++x) {
            V p={double(cell_center(x)),double(cell_center(y))};
            if(!ground(p,0) || circle_hits_wall(m,game.cfg.body_r,p.x,p.y)) continue;
            int wave=m.wave(x,y);
            double score=(wave<0 ? m.nwave+1 : wave)*1800.-dist(p,center)*.18;
            if(m.at(x,y)==C_GRASS) score+=450;
            score-=.035*dist(p,{double(game.spx[us]),double(game.spy[us])});
            if(score>best) {best=score;anchor=p;}
        }
        route=grid_dist(game,cell_index(anchor.x),cell_index(anchor.y),0);
    }
    double homeDistance(V p) const {
        const Map& m=gi->M();
        int x=cell_index(p.x),y=cell_index(p.y);
        if(!m.inside(x,y)) return 100000;
        int d=route[y*m.nx+x];
        return d<0 ? dist(p,anchor)+3000 : .65*d*CELL/10.+.35*dist(p,anchor);
    }
    // Replay our actual commands with several plausible choices for the missing opponent inputs.
    Game reconstruct(const Obs& o,int style) {
        Obs old=o;
        int from=std::max(0,tick-int(gi->cfg.delay));
        old.t=from;
        old.p[us]=past[from%64].body; old.d[us]=past[from%64].disc;
        if(!o.p[them].vis && sight>=0) {
            old.p[them]=lastSeen; old.p[them].vx=old.p[them].vy=0;
            old.p[them].st=S_FREE; old.p[them].timer=0;
            // The weapon state is transmitted even when its owner is hidden.
        }
        Game g(*gi,old);
        V drift=velocity(old.p[them]);
        for(int t=from;t<tick && !g.over;++t) {
            Action pair[2]; pair[us]=past[t%64].action;
            pair[them]=enemy(g,style,drift,t-from,true);
            g.step(pair);
        }
        g.t=tick; g.over=false; g.winner=-2;
        g.p[us]=o.me(); g.p[us].team=gi->team[us]; g.d[us]=o.my_dart();
        if(!g.p[them].alive && o.p[them].alive) {
            g.p[them]=old.p[them]; g.p[them].team=gi->team[them]; g.d[them]=old.d[them];
        }
        g.LM();
        return g;
    }

    Action enemy(const Game& g,int style,V drift,int step,bool replay) const {
        const Player &e=g.p[them],&p=g.p[us];
        V delta=xy(p)-xy(e), move=drift;
        double gap=delta.length();
        if(learned && style==0) {
            V target=estimate(g.t-tick+1);
            move=target-xy(e);
            if(move.length()<75) move={};
        }
        if(style==1) move=gap>3300 ? delta : delta.side();
        if(style==2 && step>=3) move=drift.length()>50 ? drift.side() : delta.side()*-1;
        if(!ground(xy(e)+move.unit()*gi->cfg.run_v,g.t)) move={};
        int kind=A_NONE;
        V aim=delta;
        if(style==0 && learned && step==0 && e.st==S_FREE && g.can_see(them,us)) {
            if(commitment[1]>.43 && gap<1700) kind=A_MELEE;
            else if(commitment[0]>.37 && g.d[them].st==D_HAND && gap<g.cf.range) {
                kind=A_THROW;
                const auto& seen=past[std::max(0,tick-int(g.cf.delay))%64].body;
                aim=xy(seen)+velocity(seen)*(2.+gap/740.)-xy(e);
            } else if(commitment[2]>.53 && e.cd==0 && gap<4000) kind=A_DASH;
        }
        if(style!=0 && (!replay || step==0) && g.can_see(them,us)) {
            if(gap<1450) kind=A_MELEE;
            else if(style==1 && gap<6700 && g.d[them].st==D_HAND) {
                kind=A_THROW;
                const Player& seen=past[std::max(0,std::min(tick,int(g.t)-int(gi->cfg.delay)))%64].body;
                aim=xy(seen)+velocity(seen)*std::min(10.,gap/720.+2.)-xy(e);
            } else if(style==2 && gap>2000 && gap<4050 && e.cd==0) {
                kind=A_DASH; aim=delta;
            }
        }
        if(!replay && style!=1 && step>=int(gi->cfg.delay) && dart_flying(g.d[us].st)) {
            V toDisc=xy(g.d[us])-xy(e);
            if(g.d[them].st==D_HAND && toDisc.length()<2350) {
                aim=toDisc; kind=A_MELEE;
            } else if(style==2) {
                V side=velocity(g.p[us]).length()>20 ? (xy(e)-xy(p)).side().unit() : delta.side().unit();
                if(drift.x*side.x+drift.y*side.y<0) side=side*-1;
                if(ground(xy(e)+side*650,g.t+3)) move=side;
            }
        }
        if(style==2 && g.dash_moving(e) && e.st==S_DASH && gap<2200) kind=A_MELEE;
        return command(move,kind,aim);
    }
    struct Sweep { V begin, end; double weight; };
    std::array<std::vector<Sweep>,16> blind;
    void predictUnseenThrows(const Obs& o,const Game& now) {
        for(auto& frame:blind) frame.clear();
        if(!o.p[them].vis || o.d[them].st!=D_HAND) return;
        const auto& e=o.p[them];
        if(e.st!=S_FREE && e.timer>2*gi->cfg.delay) return;
        const int lag=int(gi->cfg.delay);
        for(int release=-lag;release<=2;release+=2) {
            if(e.st!=S_FREE && release+lag<e.timer) continue;
            int start=std::max(0,tick+release-lag);
            const Player& seen=past[start%64].body;
            V origin=xy(e)+velocity(e)*std::clamp(release+lag,0,3);
            if(dist(origin,xy(seen))>gi->cfg.range+900) continue;
            if(!seen.expose && ground(xy(seen),start) &&
               cell_of_point(gi->cfg,gi->M(),seen.x,seen.y,start)==C_GRASS &&
               dist(origin,xy(seen))>gi->cfg.see_r && past[start%64].disc.st==D_HAND) continue;
            for(double lead:{0.,.65,1.15}) {
                V aim=xy(seen)+velocity(seen)*(lead*(lag+2+dist(origin,xy(seen))/740.));
                V dir=(aim-origin).unit(), from=origin;
                double travelled=0;
                for(int age=0;age<17;++age) {
                    int k=release+int(gi->cfg.throw_pre)+age;
                    double len=std::min(double(gi->cfg.range)-travelled,
                        double(std::max(gi->cfg.dart_vmin,gi->cfg.dart_v-age*gi->cfg.dart_dec)));
                    if(k>=12 || len<=0) break;
                    V to=from+dir*len;
                    if(wall_between(*now.live,from.x,from.y,to.x,to.y)) break;
                    if(k>=0) blind[k].push_back({from,to,lead==0 ? .88:1.});
                    travelled+=len; from=to;
                }
            }
        }
    }
    // Returning darts home in on the moving owner. Forecast multiple possible turning arcs.
    std::array<std::vector<Sweep>,16> returns;
    int earliestArmed=99;
    void forecastRecovery(const std::array<Game,3>& worlds) {
        for(auto& slice:returns) slice.clear();
        earliestArmed=99;
        for(int branch=0;branch<5;++branch) {
            Game g=worlds[branch%3];
            V drift=velocity(g.p[them]);
            for(int k=0;k<16 && !g.over;++k) {
                const Player& owner=g.p[them];
                const Dart& disc=g.d[them];
                if(disc.st==D_HAND) {earliestArmed=std::min(earliestArmed,k);break;}
                V toUs=xy(g.p[us])-xy(owner);
                V direction=branch==0 ? drift : (branch==1 ? toUs : toUs.side()*(branch%2 ? 1.:-1.));
                if(branch==4 && disc.st==D_GROUND) direction=xy(disc)-xy(owner);
                if(!ground(xy(owner)+direction.unit()*g.cf.run_v,g.t)) direction={};
                Action pair[2];
                pair[them]=command(direction);
                pair[us]=command(velocity(g.p[us]));
                V start=xy(disc);
                int phase=int(disc.st);
                g.step(pair);
                if((phase==D_BACK || phase==D_CALL) && g.d[them].st!=D_GONE)
                    returns[k].push_back({start,xy(g.d[them]),branch==0 ? 1.:.8});
                if(g.d[them].st==D_HAND) {earliestArmed=std::min(earliestArmed,k+1);break;}
            }
        }
    }
    static double clearance(V a,V b) {
        V d=b-a;
        double fraction=std::clamp(-(a.x*d.x+a.y*d.y)/(1+d.x*d.x+d.y*d.y),0.,1.);
        return (a+d*fraction).length();
    }
    double attackDistance() const {
        static const double distances[]={4100,2800,6000,3600,5500,3200};
        return distances[profile];
    }
    double position(const Game& g) const {
        const Player &p=g.p[us],&e=g.p[them];
        V here=xy(p);
        bool armed=g.d[us].st==D_HAND;
        bool foeArmed=g.d[them].st==D_HAND;
        double gap=dist(here,xy(e)), home=homeDistance(here);
        double s=-home*(g.t+65>=gi->cfg.col_start ? .080 : .027);
        int wave=g.M().wave(cell_index(p.x),cell_index(p.y));
        int fall=int(wave_fall_step(g.cf,wave));
        if(fall>=0) s-=std::max(0.,55.-(fall-g.t))*6;
        if(g.t<coverUntil) {
            int x=cell_index(here.x), y=cell_index(here.y);
            if(g.M().inside(x,y)) {
                int steps=coverRoute[y*g.M().nx+x];
                if(steps>=0) s-=.42*steps+.027*dist(here,cover);
            }
        }
        if(g.in_grass(us)) {
            if(scoreCover) {
                double coverValue=g.can_see(them,us) ? 78.:410.;
                s+=coverValue*(profile==2 || profile==4 ? 1.35:.85);
            } else s+=(p.expose==0 ? 230:105)*(profile==2 || profile==4 ? 1.6 : .7);
        }
        // One reachable escape square in each cardinal direction buys room to sidestep.
        for(int j=0;j<16;j+=4) if(!ground(here+compass[j]*440,g.t+3)) s-=24;
        if(sight>=0 && tick-sight<45) {
            double desired=armed ? (foeArmed?attackDistance():2350) : (foeArmed?6700:3000);
            s-=std::min(8000.,std::abs(gap-desired))*.034;
            if(foeArmed && !armed) s-=300*near(gap,4000);
            if(foeArmed && !p.cd && gap<3200) s-=60*near(gap,3200);
        }
        if(g.d[us].st==D_GROUND || g.d[us].st==D_RISE) s-=100+.016*dist(here,xy(g.d[us]));
        if(armed && keepBlade) {
            s+=425;
            if(g.in_grass(us) && !g.can_see(them,us)) s+=310;
            if(!foeArmed && gap<4200) s+=240*near(gap,4200);
        } else if(armed) s+=profile==3 ? 155:65;
        if(!armed && (foeArmed || earliestArmed<6) && g.can_see(them,us))
            s-=190*near(gap,4900);
        if(foeArmed && g.can_see(them,us) && gap<6000 && (p.st==S_DASH || p.st==S_RECALL))
            s-=130*near(gap,6000);
        if(g.d[us].st==D_RISE) s+=30.*(g.cf.recall_pre-g.d[us].left)/g.cf.recall_pre;
        if(g.d[them].st==D_GROUND) s+=45;
        if(p.st==S_STUN) {
            s-=95;
            double steps=(1.-std::pow(g.cf.kick_keep*.001,double(p.timer)))/(1.-g.cf.kick_keep*.001+1e-8);
            if(!ground(here+velocity(p)*steps,g.t+p.timer)) s-=650;
        }
        if(e.st==S_STUN) {
            s+=95;
            if(scoreCover && armed && gap<g.cf.range) s+=80*near(gap,4400);
        }
        if(scoreCover && foeArmed && !armed && gap<4300 && e.cd==0) s-=125*near(gap,4300);
        return s;
    }

    int valueExpert=0;
    float rootValue=0;
    double trial(const Game& base,const Candidate& c,int style,int horizon) const {
        Game g=base;
        V drift=velocity(g.p[them]);
        double score=0, scrape=0, fogRisk=0, returnRisk=0, initial=position(g);
        for(int k=0;k<horizon;++k) {
            Action pair[2];
            V walk=c.walk;
            if(k>=3 && !ground(xy(g.p[us])+walk.unit()*gi->cfg.run_v,g.t)) walk={};
            int kind=k==0 ? c.type : A_NONE;
            V aim=c.aim;
            if(k>0 && g.p[us].st==S_DASH && g.dash_moving(g.p[us])) {
                V reach=xy(g.p[them])-xy(g.p[us]);
                if(reach.length()<1600) { kind=A_MELEE; aim=reach; }
            }
            pair[us]=command(walk,kind,aim);
            pair[them]=enemy(g,style,drift,k,false);
            V before=xy(g.d[them])-xy(g.p[us]);
            V previous=xy(g.p[us]);
            g.step(pair);
            if(style==0) {
                for(const Sweep& arc:returns[k]) {
                    double margin=clearance(arc.begin-previous,arc.end-xy(g.p[us]));
                    double risk=near(margin,1450)*arc.weight*(1.-.045*k);
                    if(risk>returnRisk) { score-=800*(risk-returnRisk); returnRisk=risk; }
                }
                for(const Sweep& shot:blind[k]) {
                    double margin=clearance(shot.begin-previous,shot.end-xy(g.p[us]));
                    double risk=near(margin,1350.)*shot.weight*(1.-k*.052);
                    if(risk>fogRisk) { score-=1200*(0.16+0.8*std::sqrt(double(commitment[0])))*(risk-fogRisk); fogRisk=risk; }
                }
            }
            if(!g.p[us].alive || !g.p[them].alive) {
                double late=1.-k*.032;
                if(!g.p[us].alive && !g.p[them].alive) return score-60;
                if(!g.p[us].alive) return score-(profile==1 ? 1000:1700)*late;
                // Do not reward an imaginary opponent for stepping into water.
                if(g.p[them].cause==K_FALL && g.p[them].killer!=us) return score;
                return score+1180*late;
            }
            if(dart_flying(g.d[them].st)) {
                V after=xy(g.d[them])-xy(g.p[us]), line=after-before;
                double t=std::clamp(-(before.x*line.x+before.y*line.y)/(1+line.x*line.x+line.y*line.y),0.,1.);
                scrape=std::max(scrape,near((before+line*t).length(),1250)*(1.-.035*k));
            }
            if(k==3) score+=(position(g)-initial)*.45;
        }
        score+=position(g)-initial-260*scrape;
        if(valueExpert && style==0 && sight>=0 && tick-sight<15) score+=1600.*(leafValue(g,us,valueExpert)-rootValue);
        return score;
    }

    // Choose bearings that still hit under two different forecasts of the target.
    std::vector<V> intercepts(const std::array<Game,3>& worlds,V walk) const {
        std::vector<V> shots;
        for(int style=0;style<3;++style) {
            Game g=worlds[style];
            V drift=velocity(g.p[them]),origin=xy(g.p[us]);
            double travel=0, bestError=1e30;
            V intercept{};
            for(int k=0;k<15 && !g.over;++k) {
                Action pair[2];
                pair[them]=enemy(g,style,drift,k,false);
                pair[us]=command(walk);
                if(k<g.cf.throw_pre) {
                    // Match the release movement without creating a projectile in the forecast.
                    pair[us].mx=std::lround(pair[us].mx*g.cf.throw_move*.01);
                    pair[us].my=std::lround(pair[us].my*g.cf.throw_move*.01);
                }
                g.step(pair);
                if(k<g.cf.throw_pre) {origin=xy(g.p[us]);continue;}
                int age=k-g.cf.throw_pre;
                travel=std::min(double(g.cf.range),travel+std::max(g.cf.dart_vmin,g.cf.dart_v-age*g.cf.dart_dec));
                V offset=xy(g.p[them])-origin;
                double error=std::abs(offset.length()-travel);
                if(error<bestError && g.p[them].alive) {bestError=error;intercept=offset;}
            }
            if(bestError<g.cf.body_r+g.cf.dart_r+650) shots.push_back(intercept.unit());
        }
        size_t count=shots.size();
        for(size_t i=0;i<count;++i) for(size_t j=i+1;j<count;++j) {
            V sum=shots[i]+shots[j];
            if(sum.length()>1.85) shots.push_back(sum.unit());
        }
        return shots;
    }

    // A recall occupies the current square. Compare the remaining channel time to
    // the earliest a visible opponent can reach it or send a shot through it.
    bool keepBlade=false, shortPickup=false, reserveBlade=false;
    int retryRecallAt=0;
    bool exposedRecall(const std::array<Game,3>& worlds) const {
        const Game& g=worlds[0];
        const Player& self=g.p[us];
        const Player& rival=g.p[them];
        V here=xy(self), origin=xy(rival);
        int left=self.st==S_RECALL ? int(self.timer) : int(g.cf.recall_pre);
        if(!ground(here,g.t+left+2)) return true;
        for(int k=0;k<std::min(12,left+2);++k) {
            for(const Sweep& arc:returns[k])
                if(clearance(arc.begin-here,arc.end-here)<g.cf.body_r+g.cf.dart_r+160) return true;
            for(const Sweep& shot:blind[k])
                if(clearance(shot.begin-here,shot.end-here)<g.cf.body_r+g.cf.dart_r+100) return true;
        }
        // Forecast a known outbound dart as well as a returning one. It may be on
        // its way even when the owner is unarmed and the return arc is still empty.
        for(const Game& world:worlds) {
            if(!dart_flying(world.d[them].st) && world.p[them].st!=S_THROW) continue;
            Game projected=world;
            for(int k=0;k<left+1 && !projected.over;++k) {
                bool flying=dart_flying(projected.d[them].st);
                V start=xy(projected.d[them]);
                Action moves[2]{};
                moves[us]=command({},A_RECALL);
                moves[them]=command(velocity(projected.p[them]));
                projected.step(moves);
                if(!projected.p[us].alive) return true;
                if(flying && dart_flying(projected.d[them].st) &&
                   clearance(start-here,xy(projected.d[them])-here)<g.cf.body_r+g.cf.dart_r+130) return true;
            }
        }
        if(sight<0 || tick-sight>24) return false;
        double gap=dist(here,origin);
        if(wall_between(*g.live,here.x,here.y,origin.x,origin.y)) return false;
        double uncertainty=std::min(8,tick-sight)*g.cf.run_v;
        double rush=(rival.cd<=left ? std::min<double>(g.cf.dash_t,left)*g.cf.dash_v : 0.);
        if(gap<uncertainty+1300+std::max<double>(left*g.cf.run_v,rush)) return true;
        if(earliestArmed>left) return false;
        int freeFlight=std::max(0,left+2-earliestArmed-int(g.cf.throw_pre));
        return gap<uncertainty+g.cf.body_r+std::min<double>(g.cf.range,freeFlight*g.cf.dart_v);
    }
    bool readyForOpening(const Obs& o) const {
        const auto& e=o.p[them];
        if(!e.vis || o.d[them].st!=D_HAND || e.st==S_THROW) return false;
        double gap=dist(xy(o.me()),xy(e));
        return gap>gi->cfg.range+gi->cfg.run_v*2;
    }
    Action decide(const Obs& o,const Action& guide,const astra_planner::Bot& planner) {
        tick=int(o.t);
        past[tick%64]={o.me(),o.my_dart(),{}};
        if(!o.me().alive) return {};
        if(tick==0 || tick==coverUntil) scoutCover(tick);
        if(o.p[them].vis) { lastSeen=o.p[them]; sight=tick; }
        const Player& p=o.me();
        if(p.st==S_STUN || p.st==S_SLASHED || p.st==S_KICKED) return {};
        forecast(o);
        std::array<Game,3> worlds;
        for(int s=0;s<3;++s) worlds[s]=reconstruct(o,s);
        const Game& now=worlds[0];
        rootValue=leafValue(now,us,valueExpert);
        predictUnseenThrows(o,now);
        forecastRecovery(worlds);
        V here=xy(p), delta=xy(now.p[them])-here;
        double gap=delta.length();
        bool target=sight>=0 && tick-sight<35;
        bool ready=p.st==S_FREE || p.st==S_RECALL;
        std::vector<Candidate> choices;
        bool canRecall=o.my_dart().st==D_GROUND || p.st==S_RECALL;
        bool unsafeRecall=canRecall && (tick<retryRecallAt || exposedRecall(worlds));
        if(shortPickup && o.my_dart().st==D_GROUND && !unsafeRecall) {
            V pickup=xy(o.my_dart());
            double steps=std::max(0.,dist(here,pickup)-gi->cfg.pick_r)/gi->cfg.run_v;
            if(steps<gi->cfg.recall_pre*.6 && !wall_between(*now.live,p.x,p.y,pickup.x,pickup.y)) {
                // A short walk with solid footing can recover the weapon without a channel.
                bool clear=true;
                for(int k=1;k<=int(std::ceil(steps));++k)
                    if(!ground(here+(pickup-here).unit()*(k*gi->cfg.run_v),tick+k)) clear=false;
                if(clear) unsafeRecall=true;
            }
        }
        // An empty command also continues an existing channel in the referee.
        if(p.st!=S_RECALL || !unsafeRecall) choices.push_back({});
        for(int i=0;i<16;++i) {
            V dir=compass[i];
            choices.push_back({dir,{},A_NONE});
            if(ready && p.cd==0 && i%2==0) choices.push_back({dir,dir,A_DASH});
        }
        if(target) {
            choices.push_back({delta,{},A_NONE});
            if(ready && !p.cd) choices.push_back({delta,delta,A_DASH});
            if(gap<3400) {
                choices.push_back({{},delta,A_MELEE});
                choices.push_back({{},delta+velocity(now.p[them])*2,A_MELEE});
            }
            if(dart_flying(now.d[them].st)) choices.push_back({{},xy(now.d[them])-here,A_MELEE});
        }
        if(o.my_dart().st==D_GROUND) {
            V pickup=xy(o.my_dart())-here;
            choices.push_back({pickup,{},A_NONE});
            if(ready && !p.cd) choices.push_back({pickup,pickup,A_DASH});
        }
        if(dart_flying(now.d[them].st) && now.d[us].st==D_HAND) {
            Game next=now;
            Action pair[2];
            next.step(pair);
            choices.push_back({{},xy(next.d[them])-here,A_MELEE});
        }
        if(canRecall && !unsafeRecall) choices.push_back({{},{},A_RECALL});
        double best=-1e30;
        Candidate chosen;
        auto consider=[&](Candidate c,double prior=0.) {
            double a=trial(worlds[0],c,0,12), b=trial(worlds[1],c,1,12), d=trial(worlds[2],c,2,12);
            double val=.55*a+.24*b+.21*d+.26*std::min({a,b,d});
            if(requireConsensus) {
                double low=std::min({a,b,d}), high=std::max({a,b,d});
                double middle=a+b+d-low-high;
                val=.36*a+.19*b+.14*d+.37*middle+.20*low;
            }
            if(target && now.d[them].st==D_HAND && gap<7000 && now.can_see(them,us)) {
                // Standing on a line the opponent saw four ticks ago invites a blind throw.
                V lateral=delta.unit().side();
                V v=c.walk.unit();
                double crossing=std::abs(v.x*lateral.x+v.y*lateral.y);
                if(c.type==A_NONE) val+=(profile==4 ? 160:52)*crossing;
            }
            if(c.type==A_DASH) {
                val-=profile==1 || profile==5 ? 25 : 120;
                V landing=here+c.aim.unit()*(gi->cfg.dash_v*gi->cfg.dash_t);
                if(target && now.d[us].st!=D_HAND && earliestArmed<=6) {
                    V rival=learned ? estimate(5):xy(now.p[them]);
                    double approach=dist(landing,rival);
                    if(approach<gap) val-=540*near(approach,4600);
                }
                if(target && gap<8500 && now.d[them].st==D_HAND &&
                   dist(landing,xy(now.p[them]))<gap && now.p[them].st!=S_STUN) val-=(profile==1 ? 0 : (profile==5 ? 90:620));
            }
            if(c.type==A_MELEE) {
                val-=20;
                if(keepBlade && !dart_flying(now.d[them].st) && now.d[us].st==D_HAND &&
                   gap>gi->cfg.slash_reach && std::min({a,b,d})<100) val-=150;
            }
            if(c.type==A_THROW && earliestArmed<6 && gap>4200 && now.p[them].st==S_FREE)
                val-=std::min(250.,(gap-4200)*.12);
            if(c.type==A_THROW) {
                // Keeping the blade leaves both a parry and a slash available.
                // Demand stronger evidence for a throw against an opponent who can counter immediately.
                bool counterReady=earliestArmed<=3 && now.p[them].st!=S_STUN;
                if(reserveBlade && counterReady && now.can_see(them,us)) {
                    double confidence=std::min({a,b,d});
                    val-=160+std::max(0.,230.-confidence)*.48;
                }
                val-=(profile==1 || profile==5) ? 22:100;
                if(p.st==S_FREE && target && now.p[them].st==S_STUN) val+=110;
                if(profile==3 && gap>3300) val-=350;
                if(now.in_grass(us) && !p.expose && gap>gi->cfg.see_r && now.p[them].st==S_FREE) val-=profile==2 ? 520:180;
                if(gap>4250 && now.p[them].st==S_FREE) val-=profile==3 ? 500:120;
                if(now.d[them].st==D_HAND && now.p[them].st==S_FREE)
                    val-=std::max(0.,gap-3100.)*.12;
            }
            if(c.type==A_RECALL) val+=p.st==S_RECALL ? 15:0;
            if(learned && ready) {
                int id=tactical::nearest(command(c.walk,c.type,c.aim),o);
                val+=1800.*std::clamp(double(actionPrior[id]),-.55,.55);
            }
            val+=prior;
            if(val>best) {best=val; chosen=c;}
        };
        for(const Candidate& c:choices) consider(c);
        if(ready && target && o.my_dart().st==D_HAND && gap<8500) {
            V walk=chosen.walk;
            for(V aim:intercepts(worlds,walk)) consider({walk,aim,A_THROW});
            if(learned) {
                V lateral=delta.unit().side();
                double flight=2.+gap/740.;
                for(double adjust:{-2.,0.,2.}) consider({walk,estimate(flight+adjust)-here,A_THROW});
                V aim=estimate(flight)-here;
                consider({lateral,aim,A_THROW}); consider({lateral*-1,aim,A_THROW});
                if(now.d[them].st==D_OUT && gap<5500)
                    consider({walk,xy(now.d[them])-here,A_THROW});
            }
            for(double lead:{0.,.55,1.0,1.45}) {
                V aim=delta+velocity(now.p[them])*(lead*(2.+gap/740.));
                consider({walk,aim,A_THROW});
            }
            consider({walk,xy(worlds[1].p[them])-here,A_THROW});
            consider({walk,xy(worlds[2].p[them])-here,A_THROW});
        }
        // Rescore the route planner's proposal against our three independently
        // reconstructed opponents. Do not restart a dangerous channel via idle.
        auto blocked=[&](const Candidate& c) {
            return unsafeRecall && (c.type==A_RECALL ||
                (p.st==S_RECALL && c.type==A_NONE && c.walk.length()<.01));
        };
        for(int i=0;i<planner.available;++i) {
            const auto& r=planner.alternatives[i];
            Candidate c{{r.move.x,r.move.y},{r.aim.x,r.aim.y},r.action};
            if(!blocked(c)) consider(c,750.0*.36/(1+i));
        }
        Candidate primary{{double(guide.mx),double(guide.my)},
                          {double(guide.ax),double(guide.ay)},int(guide.act)};
        if(!blocked(primary)) consider(primary,750.0);
        Action a=command(chosen.walk,chosen.type,chosen.aim);
        // ---- V8 boost: lethal melee on a locked opponent (trial-confirmed) ----
        if(ready && target && chosen.type!=A_MELEE) {
            const Player& foe=now.p[them];
            bool locked=(foe.st==S_STUN || foe.st==S_SLASHED || foe.st==S_KICKED ||
                         foe.st==S_THROWN || foe.st==S_SLASH || foe.st==S_KICK ||
                         foe.st==S_THROW);
            if(locked && gap<gi->cfg.slash_reach*1.25 && !dart_flying(now.d[them].st) &&
               !dart_flying(now.d[us].st)) {
                Candidate c{{},delta,A_MELEE};
                double v=trial(worlds[0],c,0,12);
                if(v>best+12) { chosen=c; a=command(chosen.walk,chosen.type,chosen.aim); }
            }
        }
        // ---- V8 boost: press an opponent channelling recall ----
        if(ready && target && chosen.type!=A_MELEE &&
           now.p[them].st==S_RECALL && gap<5200 && !dart_flying(now.d[them].st)) {
            if(gap<gi->cfg.slash_reach*1.15) {
                Candidate c{{},delta,A_MELEE};
                double v=trial(worlds[0],c,0,12);
                if(v>best+12) { chosen=c; a=command(chosen.walk,chosen.type,chosen.aim); }
            } else {
                Candidate c{delta,{},A_NONE};
                double v=trial(worlds[0],c,0,12);
                if(v>best+15) { chosen=c; a=command(chosen.walk,chosen.type,chosen.aim); }
            }
        }
        // ---- V8 boost: intercept the enemy dart when it lies on the ground ----
        if(ready && target && now.d[them].st==D_GROUND && !dart_flying(now.d[us].st) &&
           o.my_dart().st==D_HAND && gap>gi->cfg.slash_reach*0.9) {
            V ed=xy(now.d[them])-here;
            double edist=ed.length();
            double ewalk=(gap-1400)/gi->cfg.run_v, mywalk=(edist-1100)/gi->cfg.run_v;
            if(ewalk>mywalk+1.2 && edist<9000) {
                Candidate c{ed,{},A_NONE};
                double v=trial(worlds[0],c,0,12);
                if(v>best+15) { chosen=c; a=command(chosen.walk,chosen.type,chosen.aim); }
            }
        }
        
        if(p.st==S_RECALL && (a.mx || a.my || (a.act!=A_NONE && a.act!=A_RECALL)))
            retryRecallAt=tick+int(gi->cfg.delay)+3;
        past[tick%64].action=a;
        return a;
    }
};
}



struct Duelist {
    astra_planner::Bot planner;
    foldback::Bot defender;
    void init(const dart::GameInfo& game) {
        planner.init(game);
        defender.init(game);
    }
    dart::Action decide(const dart::Obs& obs) {
        auto proposal=planner.decide(obs);
        auto action=defender.decide(obs,proposal,planner);
        planner.history[obs.t%astra_planner::HIST].action=action;
        planner.previousMove=astra_planner::Vec{double(action.mx),double(action.my)}.unit();
        return action;
    }
};
DART_MAIN(Duelist)
