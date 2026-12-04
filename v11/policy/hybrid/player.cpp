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
#include "dart.hpp"
#include <cstring>
#include <queue>
#include <cmath>
#include <algorithm>
namespace v8 {
using namespace dart;
constexpr int FEAT_DIM = 256;
constexpr int N_MOVE = 17;
constexpr int N_ACT = 5;
constexpr int N_THROW = 32;
constexpr int N_AIM = 16;
constexpr int N_OPP = 5;
constexpr int N_VALUE = 1;
constexpr int OUT_DIM = N_MOVE + N_ACT + N_THROW + N_AIM + N_AIM + N_OPP + N_VALUE;
static_assert(OUT_DIM == 92, "out dim");
constexpr double PI = 3.14159265358979323846;
static constexpr double THROW_DEG[N_THROW] = {
0.0, 1.5, 3.2, 5.5, 8.5, 12.0, 16.5, 22.0, 29.0, 38.0, 50.0, 65.0, 85.0, 108.0, 132.0, 156.0,
180.0, -156.0, -132.0, -108.0, -85.0, -65.0, -50.0, -38.0, -29.0, -22.0, -16.5, -12.0, -8.5, -5.5, -3.2, -1.5};
inline int nearest_compass16(double ang_deg) {
double a = std::fmod(ang_deg, 360.0);
if (a < 0) a += 360.0;
return int(std::llround(a / 22.5)) & 15;
}
inline int nearest_throw(double ang_deg) {
while (ang_deg <= -180.0) ang_deg += 360.0;
while (ang_deg > 180.0) ang_deg -= 360.0;
int best = 0; double bd = 1e9;
for (int i = 0; i < N_THROW; ++i) {
double d = std::fabs(ang_deg - THROW_DEG[i]);
if (d > 180.0) d = 360.0 - d;
if (d < bd) { bd = d; best = i; }
}
return best;
}
struct Body {
i64 x = 0, y = 0, vx = 0, vy = 0, ax = 0, ay = 0;
int st = S_FREE, timer = 0, cd = 0;
Body() = default;
explicit Body(const Player& p)
: x(p.x), y(p.y), vx(p.vx), vy(p.vy), ax(p.ax), ay(p.ay), st(int(p.st)), timer(int(p.timer)), cd(int(p.cd)) {}
};
struct PhaseMap {
std::shared_ptr<Map> mapPtr;
int nx = 0, ny = 0, N = 0;
std::vector<uint8_t> usable;
std::vector<float> room;
std::vector<int> latestWalk;
std::vector<int> latestDash;
std::vector<uint8_t> apDist;
static constexpr int NEVER = 100000;
const Map& m() const { return *mapPtr; }
int clampIdx(i64 x, i64 y) const {
int gx = std::clamp(int(cell_index(x)), 0, nx - 1);
int gy = std::clamp(int(cell_index(y)), 0, ny - 1);
return gy * nx + gx;
}
int nearestUsable(i64 x, i64 y) const {
int gx = std::clamp(int(cell_index(x)), 0, nx - 1);
int gy = std::clamp(int(cell_index(y)), 0, ny - 1);
int id = gy * nx + gx;
if (usable[size_t(id)]) return id;
for (int r = 1; r <= 3; ++r) {
for (int dy = -r; dy <= r; ++dy) {
for (int dx = -r; dx <= r; ++dx) {
if (std::abs(dx) != r && std::abs(dy) != r) continue;
int x = gx + dx, y = gy + dy;
if (x < 0 || x >= nx || y < 0 || y >= ny) continue;
int v = y * nx + x;
if (usable[size_t(v)]) return v;
}
}
}
return id;
}
double sample(const std::vector<float>& f, i64 px, i64 py) const {
double gx = std::clamp(double(px) / CELL - 0.5, 0.0, double(nx - 1));
double gy = std::clamp(double(py) / CELL - 0.5, 0.0, double(ny - 1));
int x0 = int(gx), y0 = int(gy);
int x1 = std::min(x0 + 1, nx - 1), y1 = std::min(y0 + 1, ny - 1);
double fx = gx - x0, fy = gy - y0;
return (1.0 - fy) * ((1.0 - fx) * f[y0 * nx + x0] + fx * f[y0 * nx + x1]) +
fy * ((1.0 - fx) * f[y1 * nx + x0] + fx * f[y1 * nx + x1]);
}
int sampleLatest(const std::vector<int>& arr, i64 px, i64 py) const {
return arr[size_t(nearestUsable(px, py))];
}
int bfsSteps(i64 ax, i64 ay, i64 bx, i64 by) const {
int u = nearestUsable(ax, ay), v = nearestUsable(bx, by);
if (u == v) return 0;
return apDist[size_t(u) * size_t(N) + size_t(v)];
}
double bfsMm(i64 ax, i64 ay, i64 bx, i64 by) const {
int d = bfsSteps(ax, ay, bx, by);
if (d >= 254) return 25000.0;
return double(d) * double(CELL);
}
};
struct Terrain {
std::vector<PhaseMap> phases;
int nx = 0, ny = 0;
int phaseOf(i64 t, const Config& c) const {
if (t < c.col_start) return 0;
int f = int((t - c.col_start) / c.col_every) + 1;
return std::min(f, int(phases.size()) - 1);
}
const PhaseMap& at(int f) const { return phases[size_t(f)]; }
};
inline void build_phase(const Config& c, const Map& base, int f, PhaseMap& z) {
i64 t = f ? c.col_start + (f - 1) * c.col_every : 0;
z.mapPtr = std::make_shared<Map>(f ? live_map(c, base, t) : base);
const Map& m = z.m();
z.nx = m.nx; z.ny = m.ny; z.N = z.nx * z.ny;
z.usable.resize(z.N); z.room.resize(z.N);
z.latestWalk.assign(z.N, PhaseMap::NEVER);
z.latestDash.assign(z.N, PhaseMap::NEVER);
for (int y = 0; y < z.ny; ++y) for (int x = 0; x < z.nx; ++x) {
int j = y * z.nx + x;
int cell = m.at(x, y);
z.usable[j] = uint8_t(cell == C_GRASS || cell == C_FLOOR);
double minSq = 3500.0 * 3500.0;
for (int dy = -5; dy <= 5; ++dy) for (int dx = -5; dx <= 5; ++dx) {
int cc = m.at(x + dx, y + dy);
if (cc != C_PIT && cc != C_WALL) continue;
double a = std::max(0.0, std::abs(dx) * double(CELL) - CELL * 0.5);
double b = std::max(0.0, std::abs(dy) * double(CELL) - CELL * 0.5);
minSq = std::min(minSq, a * a + b * b);
}
z.room[j] = float(std::sqrt(minSq));
}
{
std::vector<int> waveOf(z.N, int(base.nwave) + 1);
std::vector<int8_t> neverCol(z.N, 0);
for (int y = 0; y < z.ny; ++y) for (int x = 0; x < z.nx; ++x) {
int j = y * z.nx + x;
int w = base.wave(x, y);
if (w < 0 || w >= base.nwave) { waveOf[j] = int(base.nwave) + 1; neverCol[j] = 1; }
else waveOf[j] = w;
}
std::vector<uint8_t> reach(z.N, 0);
std::vector<int> q(z.N);
std::vector<std::vector<uint8_t>> reachPerPhase;
int nPhase = int(base.nwave) + 1;
for (int f = 0; f < nPhase; ++f) {
std::fill(reach.begin(), reach.end(), uint8_t(0));
int head = 0, tail = 0;
for (int j = 0; j < z.N; ++j) {
if (!neverCol[j]) continue;
if (waveOf[j] <= f) continue;
reach[j] = 1; q[tail++] = j;
}
while (head < tail) {
int u = q[head++];
int ux = u % z.nx, uy = u / z.nx;
for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
if (!dx && !dy) continue;
int x = ux + dx, y = uy + dy;
if (x < 0 || x >= z.nx || y < 0 || y >= z.ny) continue;
int v = y * z.nx + x;
if (reach[v] || waveOf[v] <= f) continue;
reach[v] = 1; q[tail++] = v;
}
}
reachPerPhase.push_back(reach);
}
for (int j = 0; j < z.N; ++j) {
int w = waveOf[j];
if (neverCol[j] || w > int(base.nwave)) { z.latestWalk[j] = PhaseMap::NEVER; z.latestDash[j] = PhaseMap::NEVER; continue; }
int lastF = -1;
for (int f = 0; f < w; ++f) {
if (reachPerPhase[size_t(f)][size_t(j)]) lastF = f;
}
if (lastF < 0) { z.latestWalk[j] = 0; z.latestDash[j] = 0; }
else {
i64 lim = c.col_start + (i64(lastF)) * c.col_every - 1;
z.latestWalk[j] = int(std::max<i64>(0, lim));
z.latestDash[j] = int(std::max<i64>(0, lim));
}
}
}
z.apDist.assign(size_t(z.N) * size_t(z.N), 255);
std::vector<uint8_t> dist(z.N);
std::vector<int> q(z.N);
for (int s = 0; s < z.N; ++s) {
if (!z.usable[size_t(s)]) continue;
std::fill(dist.begin(), dist.end(), uint8_t(255));
int head = 0, tail = 0;
q[tail++] = s; dist[size_t(s)] = 0;
uint8_t* row = z.apDist.data() + size_t(s) * size_t(z.N);
while (head < tail) {
int u = q[head++];
int ux = u % z.nx, uy = u / z.nx;
uint8_t du = dist[size_t(u)];
row[u] = du;
if (du == 255) continue;
for (int dy = -1; dy <= 1; ++dy) for (int dx = -1; dx <= 1; ++dx) {
if (!dx && !dy) continue;
int x = ux + dx, y = uy + dy;
if (x < 0 || x >= z.nx || y < 0 || y >= z.ny) continue;
int v = y * z.nx + x;
if (!z.usable[size_t(v)] || dist[size_t(v)] != 255) continue;
dist[size_t(v)] = uint8_t(du + 1);
q[tail++] = v;
}
}
}
}
inline void build_terrain(const Config& c, const Map& base, Terrain& t) {
t.nx = base.nx; t.ny = base.ny;
t.phases.resize(size_t(base.nwave) + 1);
for (int f = 0; f <= base.nwave; ++f) build_phase(c, base, f, t.phases[size_t(f)]);
}
struct Stats {
double throwCount = 0, meleeCount = 0, dashCount = 0, recallCount = 0, blockCount = 0;
double stepsSeen = 0, stepsFree = 0, stepsDash = 0, stepsRecall = 0, stepsHand = 0;
double throwAimErr = 0;
double recallWhileHidden = 0;
double myThrowBlocked = 0, myThrows = 0;
double enemyDartFlyingSteps = 0;
double enemyPicked = 0;
double clashCount = 0;
double lastThrowT = -1000, lastRecallT = -1000;
};
struct FeatureFrame {
std::array<float, FEAT_DIM> f{};
};
struct ActionLabel {
uint8_t move = 0;
uint8_t act = 0;
uint8_t aim = 0;
};
inline int move_bin(i64 mx, i64 my) {
if (ilen(mx, my) < 500) return 0;
double ang = std::atan2(double(my), double(mx)) * 180.0 / PI;
return nearest_compass16(ang) + 1;
}
inline ActionLabel encode_action(const Action& a) {
ActionLabel L;
L.move = uint8_t(move_bin(a.mx, a.my));
L.act = uint8_t(std::clamp<i64>(a.act, 0, 4));
double ang = std::atan2(double(a.ay), double(a.ax)) * 180.0 / PI;
if (a.act == A_THROW) L.aim = uint8_t(nearest_throw(ang));
else if (a.act == A_MELEE || a.act == A_DASH) L.aim = uint8_t(nearest_compass16(ang));
else L.aim = 0;
return L;
}
struct Extractor {
Terrain terrain;
Stats stats;
std::vector<Body> myHist;
std::vector<Body> enHist;
int histCap = 8;
int lastT = -1;
void init(const GameInfo& gi) {
build_terrain(gi.cfg, gi.M(), terrain);
stats = Stats();
myHist.clear();
enHist.clear();
lastT = -1;
}
struct Local {
double ux = 1, uy = 0;
double ex = 0, ey = 0;
double mx = 0, my = 0;
double along(double ax, double ay) const { return (ax - ex) * ux + (ay - ey) * uy; }
double across(double ax, double ay) const { return -(ax - ex) * uy + (ay - ey) * ux; }
double alongV(double vx, double vy) const { return vx * ux + vy * uy; }
double acrossV(double vx, double vy) const { return -vx * uy + vy * ux; }
};
void updateStats(const Obs& o, const GameInfo& gi) {
const int them = 1 - o.seat;
const Player& e = o.p[them];
const Dart& ed = o.d[them];
const Dart& md = o.d[o.seat];
const Player& me = o.me();
if (o.t != lastT + 1) { /* reset window guards */ }
lastT = int(o.t);
if (e.vis && e.alive) {
stats.stepsSeen += 1;
if (e.st == S_FREE) stats.stepsFree += 1;
if (e.st == S_DASH) stats.stepsDash += 1;
if (e.st == S_RECALL) stats.stepsRecall += 1;
if (ed.st == D_HAND) stats.stepsHand += 1;
if (e.st == S_THROW) {
stats.throwCount += 1;
stats.lastThrowT = o.t;
double ang = std::atan2(double(e.ay), double(e.ax));
double toMe = std::atan2(double(me.y - e.y), double(me.x - e.x));
double d = std::fabs(ang - toMe);
while (d > PI) d = std::fabs(d - 2 * PI);
stats.throwAimErr += d;
}
if (e.st == S_SLASH || e.st == S_KICK) stats.meleeCount += 1;
if (e.st == S_RECALL && stats.lastRecallT != o.t) { stats.recallCount += 1; stats.lastRecallT = o.t; }
}
if (dart_flying(ed.st)) stats.enemyDartFlyingSteps += 1;
if (ed.st == D_GROUND && e.vis) stats.enemyPicked += 0;
(void)gi;
}
void extract(const GameInfo& gi, const Obs& o, float* out) {
const int them = 1 - o.seat;
const Player& e = o.p[them];
const Player& me = o.me();
const Dart& md = o.d[o.seat];
const Dart& ed = o.d[them];
const Config& c = gi.cfg;
std::fill(out, out + FEAT_DIM, 0.0f);
double dx = me.x - e.x, dy = me.y - e.y;
double r = std::max(1.0, std::sqrt(dx * dx + dy * dy));
Local L{double(dx) / r, double(dy) / r, double(e.x), double(e.y), double(me.x), double(me.y)};
auto set = [&](int i, double v) { out[i] = float(std::clamp(v, -8.0, 8.0)); };
int i = 0;
set(i++, L.along(me.x, me.y) / 6000.0);
set(i++, L.across(me.x, me.y) / 6000.0);
set(i++, r / 6000.0);
set(i++, L.alongV(me.vx, me.vy) / 250.0);
set(i++, L.acrossV(me.vx, me.vy) / 250.0);
set(i++, L.alongV(e.vx, e.vy) / 250.0);
set(i++, L.acrossV(e.vx, e.vy) / 250.0);
set(i++, (e.st == S_FREE) ? 1.0 : 0.0);
set(i++, (e.st == S_DASH) ? 1.0 : 0.0);
set(i++, (e.st == S_THROW) ? 1.0 : 0.0);
set(i++, (e.st == S_SLASH || e.st == S_KICK) ? 1.0 : 0.0);
set(i++, (e.st == S_RECALL) ? 1.0 : 0.0);
set(i++, (e.st == S_STUN) ? 1.0 : 0.0);
set(i++, double(e.timer) / 20.0);
set(i++, double(e.cd) / 20.0);
set(i++, double(me.st) / 10.0);
set(i++, double(me.timer) / 20.0);
set(i++, double(me.cd) / 20.0);
set(i++, (e.vis && e.alive) ? 1.0 : 0.0);
set(i++, double(e.expose) / 10.0);
set(i++, double(md.st) / 4.0);
set(i++, L.along(md.x, md.y) / 6000.0);
set(i++, L.across(md.x, md.y) / 6000.0);
set(i++, L.alongV(md.vx, md.vy) / 1000.0);
set(i++, L.acrossV(md.vx, md.vy) / 1000.0);
set(i++, double(md.age) / 40.0);
set(i++, double(ed.st) / 4.0);
set(i++, L.along(ed.x, ed.y) / 6000.0);
set(i++, L.across(ed.x, ed.y) / 6000.0);
set(i++, L.alongV(ed.vx, ed.vy) / 1000.0);
set(i++, L.acrossV(ed.vx, ed.vy) / 1000.0);
set(i++, double(o.t) / 800.0);
int idx32 = i;
double cosT[16], sinT[16];
for (int k = 0; k < 16; ++k) {
double ang = k * PI / 8.0;
cosT[k] = std::cos(ang); sinT[k] = std::sin(ang);
}
int phase = terrain.phaseOf(o.t, c);
const PhaseMap& pm = terrain.at(phase);
double roomMe = pm.sample(pm.room, me.x, me.y) / 1000.0;
for (int k = 0; k < 16; ++k) {
double gx = L.ux * cosT[k] - L.uy * sinT[k];
double gy = L.ux * sinT[k] + L.uy * cosT[k];
double clear = 0;
for (int s = 1; s <= 5; ++s) {
i64 px = std::lround(me.x + gx * 420.0 * s);
i64 py = std::lround(me.y + gy * 420.0 * s);
if (!standable(gi, px, py, o.t + s) || circle_hits_wall(gi.M(), c.body_r, px, py)) break;
clear += 0.2;
}
set(idx32 + k * 4 + 0, clear);
i64 jx = std::lround(gx * double(c.dash_t) * c.dash_v);
i64 jy = std::lround(gy * double(c.dash_t) * c.dash_v);
bool dashOK = true;
for (int s = 1; s <= 6; ++s) {
i64 px = me.x + jx * s / 6, py = me.y + jy * s / 6;
if (circle_hits_wall(gi.M(), c.body_r, px, py)) { dashOK = false; break; }
}
i64 ex2 = me.x + jx, ey2 = me.y + jy;
dashOK = dashOK && standable(gi, ex2, ey2, o.t + c.dash_t) && gi.M().inside(ex2, ey2);
set(idx32 + k * 4 + 1, dashOK ? 1.0 : 0.0);
i64 pex = e.x + e.vx * 4, pey = e.y + e.vy * 4;
double mdx2 = pex - me.x, mdy2 = pey - me.y;
double md2 = std::sqrt(mdx2 * mdx2 + mdy2 * mdy2);
double mdxn = md2 > 1 ? mdx2 / md2 : 0, mdyn = md2 > 1 ? mdy2 / md2 : 0;
double align = mdxn * gx + mdyn * gy;
double range = c.slash_reach + 400.0;
set(idx32 + k * 4 + 2, (align > 0.6 && md2 < range) ? align * (1.0 - md2 / (range + 400.0)) : 0.0);
double thx = ed.x - me.x, thy = ed.y - me.y;
double thLen = std::sqrt(thx * thx + thy * thy);
double thn = thLen > 1 ? (thx * gx + thy * gy) / thLen : 0.0;
set(idx32 + k * 4 + 3, thn > 0.5 ? thn * (1.0 - std::min(1.0, thLen / 6000.0)) : 0.0);
}
int idx96 = i = 96;
{
i64 px = ed.x, py = ed.y;
double ang = std::atan2(double(ed.vy), double(ed.vx));
double minD = 1e9; int minK = -1;
for (int k = 0; k < 8; ++k) {
int age = int(ed.age) + k * 2;
double stepLen = 0;
if (ed.st == D_OUT) stepLen = std::max(double(c.dart_vmin), double(c.dart_v - age * c.dart_dec));
else if (ed.st == D_BACK) stepLen = age < c.dart_hang ? 0 : std::min(double(c.ret_v), double(c.ret_v0 + (age - c.dart_hang) * c.ret_acc));
else if (ed.st == D_CALL) stepLen = std::min(double(c.recall_v), double(c.ret_v0 + age * c.ret_acc));
px += i64(std::cos(ang) * stepLen * 2);
py += i64(std::sin(ang) * stepLen * 2);
double ddx = px - me.x, ddy = py - me.y;
double d = std::sqrt(ddx * ddx + ddy * ddy);
set(i++, L.along(px, py) / 6000.0);
set(i++, L.across(px, py) / 6000.0);
set(i++, d / 6000.0);
if (d < minD) { minD = d; minK = k; }
}
set(i++, minD / 6000.0);
set(i++, minK >= 0 ? double(minK) / 8.0 : 0.0);
double mx2 = md.x - me.x, my2 = md.y - me.y;
double mdd = std::sqrt(mx2 * mx2 + my2 * my2);
double vdot = mdd > 1 ? (md.vx * mx2 + md.vy * my2) / mdd : 0;
set(i++, dart_flying(md.st) ? vdot / 1000.0 : 0.0);
set(i++, mdd / 6000.0);
set(i++, dart_flying(md.st) ? 1.0 : 0.0);
set(i++, md.st == D_GROUND ? 1.0 : 0.0);
set(i++, md.st == D_HAND ? 1.0 : 0.0);
set(i++, ed.st == D_HAND ? 1.0 : 0.0);
set(i++, dart_flying(ed.st) ? 1.0 : 0.0);
}
i = 128;
int idx128 = i;
for (int f : {phase, std::min(phase + 1, int(terrain.phases.size()) - 1)}) {
const PhaseMap& z = terrain.at(f);
set(i++, z.bfsMm(me.x, me.y, e.x, e.y) / 12000.0);
set(i++, z.bfsMm(me.x, me.y, md.x, md.y) / 12000.0);
set(i++, z.bfsMm(me.x, me.y, ed.x, ed.y) / 12000.0);
set(i++, z.sampleLatest(z.latestWalk, me.x, me.y) > o.t + 10 ? 1.0 : 0.0);
set(i++, (z.sampleLatest(z.latestWalk, me.x, me.y) - double(o.t)) / 100.0);
set(i++, z.sampleLatest(z.latestWalk, e.x, e.y) > o.t + 10 ? 1.0 : 0.0);
set(i++, z.sample(z.room, me.x, me.y) / 2000.0);
set(i++, z.sample(z.room, e.x, e.y) / 2000.0);
}
i = 160;
int idx160 = i;
{
double seen = std::max(1.0, stats.stepsSeen);
set(i++, stats.throwCount / seen * 40.0);
set(i++, stats.meleeCount / seen * 40.0);
set(i++, stats.dashCount / seen * 40.0);
set(i++, stats.recallCount / seen * 40.0);
set(i++, stats.blockCount / seen * 40.0);
set(i++, stats.stepsFree / seen);
set(i++, stats.stepsDash / seen);
set(i++, stats.stepsRecall / seen);
set(i++, stats.stepsHand / seen);
set(i++, stats.throwAimErr / std::max(1.0, stats.throwCount) / 3.0);
set(i++, double(o.t - stats.lastThrowT) / 100.0);
set(i++, double(o.t - stats.lastRecallT) / 100.0);
set(i++, stats.myThrows > 0 ? stats.myThrowBlocked / stats.myThrows * 10.0 : 0.0);
set(i++, stats.enemyDartFlyingSteps / std::max(1.0, seen));
set(i++, stats.clashCount / seen * 40.0);
set(i++, stats.enemyPicked / seen * 40.0);
set(i++, stats.throwCount * 0 + 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
}
i = 192;
int idx192 = i;
{
myHist.push_back(Body(me));
if (int(myHist.size()) > histCap) myHist.erase(myHist.begin());
enHist.push_back(Body(e));
if (int(enHist.size()) > histCap) enHist.erase(enHist.begin());
int n = int(myHist.size());
for (int k = 0; k < 4; ++k) {
int j = n - 1 - k * 2;
if (j < 0) { set(i++, 0); set(i++, 0); continue; }
const Body& b = myHist[size_t(j)];
set(i++, L.along(b.x, b.y) / 3000.0);
set(i++, L.across(b.x, b.y) / 3000.0);
}
int m = int(enHist.size());
for (int k = 0; k < 4; ++k) {
int j = m - 1 - k * 2;
if (j < 0 || !e.vis) { set(i++, 0); set(i++, 0); continue; }
const Body& b = enHist[size_t(j)];
set(i++, L.along(b.x, b.y) / 3000.0);
set(i++, L.across(b.x, b.y) / 3000.0);
}
i64 pex = e.x + e.vx * 4, pey = e.y + e.vy * 4;
set(i++, L.along(pex, pey) / 6000.0);
set(i++, L.across(pex, pey) / 6000.0);
set(i++, (std::sqrt(dx * dx + dy * dy) - std::sqrt(double((pex - me.x) * (pex - me.x) + (pey - me.y) * (pey - me.y)))) / 3000.0);
}
i = 224;
int idx224 = i;
{
bool hand = md.st == D_HAND;
bool ground = md.st == D_GROUND || md.st == D_RISE;
bool flying = dart_flying(md.st);
set(i++, hand ? 1.0 : 0.0);
set(i++, ground ? 1.0 : 0.0);
set(i++, flying ? 1.0 : 0.0);
set(i++, me.cd == 0 ? 1.0 : 0.0);
set(i++, (me.st == S_FREE || me.st == S_RECALL) ? 1.0 : 0.0);
set(i++, (e.st == S_STUN || e.st == S_THROW || e.st == S_SLASH || e.st == S_KICK) ? 1.0 : 0.0);
set(i++, double(c.throw_pre) / 20.0);
set(i++, double(c.slash_pre) / 20.0);
set(i++, double(c.dash_pre) / 20.0);
set(i++, double(c.recall_pre) / 20.0);
set(i++, roomMe / 2.0);
set(i++, pm.sample(pm.room, e.x, e.y) / 2000.0);
i64 fallen, warn;
collapse_state(c, gi.M(), o.t, fallen, warn);
set(i++, warn >= 0 ? (double(warn - o.t) / 40.0) : -1.0);
set(i++, fallen >= 0 ? (double(fallen - o.t) / 40.0) : -1.0);
int gx = cell_index(me.x), gy = cell_index(me.y);
set(i++, gi.M().at(gx, gy) == C_GRASS ? 1.0 : 0.0);
int gex = cell_index(e.x), gey = cell_index(e.y);
set(i++, e.vis && gi.M().at(gex, gey) == C_GRASS ? 1.0 : 0.0);
set(i++, e.vis ? 0.0 : 1.0);
set(i++, double(me.expose) / 10.0);
set(i++, L.along(gi.base_x[them], gi.base_y[them]) / 9000.0);
set(i++, L.across(gi.base_x[them], gi.base_y[them]) / 9000.0);
set(i++, double(800 - o.t) / 800.0);
set(i++, (md.st == D_HAND && ed.st != D_HAND) ? 1.0 : 0.0);
set(i++, (ed.st == D_HAND && md.st != D_HAND) ? 1.0 : 0.0);
set(i++, (md.st == D_HAND && ed.st == D_HAND) ? 1.0 : 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
set(i++, 0.0);
}
i = 256;
for (int k = 0; k < FEAT_DIM; ++k) {
float v = out[k];
if (v < -8.0f) v = -8.0f;
if (v > 8.0f) v = 8.0f;
out[k] = v;
}
(void)idx32; (void)idx96; (void)idx128; (void)idx160; (void)idx192; (void)idx224;
}
};
}
namespace actionnet {
static constexpr char packed[]=R"POL(귾闻䏡㐗腒곃県駳緰堅栗䒧搞㞅爽굿㛝꯴䒟㯺醠끢歿ꑾ釲綅吏奶ꐠ䶗玹㹍㫞崢鞀怏扑摾畅脃냥鸗宖珁䐩鋀稉㨅攙鹒硿厒鍠犀㒀꿮諻鐓潇鏘咬낀灂㝯鄅臁罻䲇啑陃넾㿲䳟䨬ꑴ䶠慟鐞熽㩺䃱㟪鯠鑏蓰鑟瘽뎄㟻阊含璠钟厠玂뉽㜂㧰柜ꎘ댠剀狾곻骳鴵刻䏀扏酀눻ꭲ닞ꗿ叇鏰原刿늀㴅鈂吙㱸䑸璱䶿㛇ꌟꕧ爁꿷돷䓰㐡㑂귾㴆矤圔寅瑑댛磷궑㗗龱瑋牸匡珈㞭䆃䛶巎琤ꓗ㐠㥝睆䋲뇼薿ꍹ薧䋣㫂㥘哽鸱怃鴈菾啠銛ꬻ㑟泋叩靜撾腠閺겻㱬鬋㞉㠴䒟㞱鍁筏宋㼤婖偘撲嘡各簍㸄嗷涮蚤浾ꎐ輠癁괄億鸂葓卦蔟咆百꧶㳱䏦䮬鑀䊿牡牿귻䃼꯬偋鰘㒞铂烻㤉꯹騛菟搇搿占砾㬏贋䰼㟱捱늡轟ꦸ㙾ꤟꯩ矗菠鏠剿滾㑸䘦䖮䄘䲐鑯哞眿褏狫㱵䟔嶰珿㘽꾀냺㿻Ꙓ颣荁蒯樼㑂ꄭ帛塡暋鏥ꚺ喛갻吕ꏣ呩譼崿䘆霢㧗꾇潨釦㦋屲䟍咇瞰㦕ꏁꠥ枣赇鉀陜沂吃ꃲ忽顈镾㑞唼꽵㣣냁描䯗竈韑鍟珐亀공衻偣ꭱ蛀呾硈㺄䛳䨸䘤䇍㙈騟㱬驻㘈旆窨鳗镽굔獻㑸ꈑ㘝琐䲇葑瓽犽겄꣭韙摃鎯錞勿焃괇ꗹ䨩鯰ꑷ䌐㗡瀄䢆䣷ꗒ㱏泩瓿뀄漄䇭㓤釚韃毗㐐呀㒄㐆䫶杘炪殧鐐爠갂꿿驏ꢛꑚ吗㳂銢넁㚄ꟾ娏ꯨ笐䕧呫ꙵ겚뉠㧉矲镐䉱原淈껹㟙蛔氣㰞贏鋺鬉㢍欖鰛诿孶꾑댺殽㔎鿹䉃宸甿蓠堖독䃨ꔌꅏ璐裧桔㤠㼍㕼㐙篼ꯋ毾䀯鍻畿㒂鬑釯꽯ꐯꏿ冡늄㡮鸙萃돇瑾敲瘠꾎㮐伆篈㲨鮀厭瞜끅㮈ꠊꐅ萃莿瑟珡늂귽ꈈꈉ㾷䰘䕑㐡疻㒈㟹埼㿈䯐茏㔀灻ꪈ㠄蘖鰟ꑇ덎难늋䖁㫟蚤ꏐ孯䐠咢㛿㐇䋮꘢㑚蔟葰盾燼낐嘋㞯韾荠뎿痾犽넃꿲鏣澓掸끣䐼栾䛫濝䯚㠠䖟咑噗㗱㳺㐄堈珬ꔐ㡐嚙禿Ƛ娑鯒䏣驡ꑑ㘦瑃䀘㗴乤揨紈玢珀紊ꀀ勲蟼꿻䎟ꌝ吻㪍㱼㸮㰚裨瑩ꥰ돿㐀곹ꏬ駕倫䮘ꏀ뉁爿궅㰏䷴꿘姨ꕌ飀깾㻽䔅㐎韨魟擟㣟㓀㩾㬐㯪毰鮸匰㒾㓁꯾긏ꏟ俿鱨鐏阀瞀㪈䗾䷤础䭸댰㒾獀긂髼㷻构꯯䅀咞㐄㛼돴发怎钀菟吿끃꿸㘇秨㚴䉰珟珟낂ꗷ꯹㑽䯠뎏鐿ꨄ돂㰇㰁凨砤揘儡껌瀆軕㩳惚輐닯㛠镾濅댌䴌ꏲ鏻篞茽榡㡵蚗䜘䁚颻鱷斐䵢䊎ꆆ啅矾䰰吨喂嘀㢹긌迬㨡孴㔗龯禞䚾䴏㟵蘼갇骿돾亁溹ꪉ㷷㿀谼谿芟놝琄뇸鳾꿭诳抗䓜坡㭁㝺㟳娔ꮜꮿ憀劀궃낅㨋俚殸荨钟閽㝀㙽䜆㷮鑄鮗닿囿㘁긅ꟹ갇韧겟莀뉿瓄㣾㤃䟶ꡜ㒟ꘑ㓠犂㖒ꠂ喩籏㲗璯鑀瘿㖉ꤐ凳倰鎠厾鎄㥃ꕻ䐛忴㭤ꍬ鏱닂矹㞃ꨍ釿羷沧㑟㬾缤꙳禹舤豨㒯颁뀀돮侠埗劀毨钦闟놠㖯㞄槂耂㾗叠ꩠ埣襋넀赱ꂂ胋ꛀ痐鯀擻䁻嫲鷫㮟噤蒐㧙疀天꣱噉谀䰐咭駂㐵㢐넢阧濿孠늒坞㸼ꊇ㫾뎬磣呖意㰺䅵낇㟈穠郟崯儯焁矺埽ꄙ逡翓걘勎熟焾뀂㰄藌堓鯸玿闁碄넊㟢ꯤ恣㲏䖾瓠㐅䁶ꔊ䐓顀泠䖐鲂珆㢃䗤簐ꛣ珈犯呼㕂㖋䜈ꈨ꿧䅁捣곻㱉㱿㻠闰蔤嫭扣獁汈㸙닳谩籿铧䓿髹瀇鹿䆡铣巋노鑽냢ꔶ饸藒碕螣鬨䐪㐺ꛎ㯮砡㹇璌钐琁雛哄㷰䐐㯉菟窆㐺樚氼陞䐑㾔聛ꤘ玎䐢㘇䲎哞耢䌄돧剓埜鱌啷蛥끍錟䌷ꐬ琠狺㛳㻩䈬怏媨䉌鑖䒍㘈갈寷㮼䈏愽䭟撸霆䗶ꐎ翻䲠䓾砢굿㘂叻䘼氜岀政玼熼䃵䈛㷰䑰䮰㑏癄潄䎅괡燣玈ꮐ膀僡涋꜈㽊帒驳䑞ꌆ嗜炂㥴ꧼ꯽栫泏䟺樹榿ꪁ髭䠏鰐䍦勘畄괵偅㠔翠鱗譟野狿늈굟䫚덛卡萺喬阺ꧾꃱ䀝㠀끩䯧勯隺胺끢柹掀領䊐䖠垿㣹㟞곹龍䎨㪨ꆐ垞澵馋ꫳꨡ代錷葽獼㮯㕶넴阕籇䰈ꚁ煾㭁ꏬꗲ㟓䐠鱀ꈮ仾댷ꑿ鯴爁獏댿ꋞ煘낃놑ꇣ凛塛汸煎錀꽲ꓱ躼華䑧哀琏疂狆ꞌ댘昋ꁘ獏鐀玿㪽ꭷꋷ戃䱜䳐ꍰ㔞㖽㪊ꬑ鈵尗笸㛮犿瓹ꝶ怊懶ꍋ㨽匯닽덅㲊꧰䐣걐ꑿ鈮㘂淰닿駰鯃瀯擠泀陀뀽遽䜓阴㐻峐喱霿㶾㚧今菆崢涟㘱㕙聽㸄囘䭊絜돐厯㐂砅顾䫡㱈塏鶐叞壢㘩颂韯忥控䓯恁吝ꦁ괇鄇㱱倐곘摾㓅柾ꦴ縔癘㱋峉苮琂긼뀍賳ꀫ譳箰萾發瓼ꨁ錉簧柏荨扞軠㕽玨㗵栄꾛哈㑁兟꠼㘇鷤㾽鐄璿琿㖂竆㧻ꏺ䯗鿐岸拀冢泆䊉ꀗ娭ꁔ㮈爱郝꼂굻눇埛㿘鲈㓰镛㰲ꫝ刍驈ꄃ疺聰凍珃䅷갅萛簯䱏醐对朂ꙵ䇮樊硳讈昮睶眸ꞁꗸ叉倀篟拿皞뉾厤蟡䟋닲銫啶鞶盇눗锃騉鰮鶨钰꼝痀斅㫑娮坙㒹狄錠悂닽箒뇳嫛獐耡櫴焇㳑嘑鮏忻䌕鑠冺㞀彏ꇂ袋孜滿邀㽜㩺廽裨送簋谠㑎鏜㣇굲鯶ꀕ林笸匼냾維㖅鸃尡뀧筍䔍刚덷뉳뇐赟㐿屠茀鄜㝸㣾鷧䨵䱤䏟扠㐃畆㜍鄄吇衔㲧啎炾祀꬇锞ꐯ䠣掰뉟䱢녻鶆䳢馪挛豨旀饷㕂ꢎ髱鰑篧歏叏늂㦾㭗ꇝ珫軷ꯧ뉾蓞㯂䃺䛹㧨鿘걏璞뎾끀냹껲꿗㜋翿梿元닱놌划娒䳨搇瓂덢熸㵻ꏫ鏗聋䓾珡珟뇿ꎅ舀稩㿏紶掎釼㢵걸ꧯ釗瀃ꭘ䉮긢돻騈댢ꈟ耟萿隠獟竾㧴꿰巧瞸鱇鑟烣箁덵댚濏诈搗鎞劣ꧺ㞅萐궺䎯䬷玀造洺ꃾ诰꘏莧䍰ꏁ눁㠂㯾ꔉ㗻柨诀唠刾㕼㣸눈ꗡ便뎠拞鑡놁돽䄋ꠔ堿갠䓞녁煊㪀㟯ꏜ㟣猸鈰钟瘄귿㧾䀌叠搘厏뀾닃ꥩ㴼跨叧簟㔁늜㬫껱飽玏俟谈吿뎞곀ꖄ댉凤鯋㒲王瞚ꌊ깵ꋯ頃ꡃꔖ獾鄝㝽䣻귽繍琐㕦꒢琻꽃ꗳ㤋䧄灇駈䗜炟㢿귺ꏷ姳㟤谯唒勛爎뇬豇吓돰ꐷ뇮鞀ꤽ䔐谆㐽厄歨啮鉾熆㵿験ꈋ鯿㱘唿皡㣿ꐊ䗲阎菟葞萾烁㚍ꭻ倠눌䲏诗瑯劀甽㘀㤍㧜诬掗닰醾댼꺇괉꿧耏鐯搿덀㓂너㷸뇾汋䑀萰凿拽댂射䠎㰼闈鑂덁汰곸ꓴ꯿珃魸掀嗠筽䫼稏䘩诰蔿珀ꬾ䯈䛵㣪䀌篙䎯䐰㖞㘼㥻囨䕀擯黁渞擡碅ꓝ賠ꦍ聫ꉮꗬ睗彁ꬠ䇲矲鱸焿隅邟䔋麊漰忢搬貢喃劣㝉㑨这㽭潔殗谟㪸媽䧩珺蜟讻ꅞ钛趤꼽뎍ꛀ揣韸厗斯唣稄넅꘍寷而误ꑡ嚾焾ꉽ耘䘷偵籱ꐰ눡㦀냺ꟿ恭炔卆攐玁뉄㬈꬐含柼宏䏁喟㓂㟺䀋㷘耔ꏧ뎏甞犄갈㣼与琄筷䐟啡ꮽꐆ嘑㠀ꑘ䭏搰轸脶㑝鿭䏩龬겟猎啡㗄䓵ꈸꝷ蠻簇蒡늡砂낾倛䠦调貑萀燿뉅㺅鼏鏡吟䭄耩钋焜韡朢눰㼿蕘ꗐ妡牃躄㼀䏪吐菟钄凂程긁ꔇ䟷獼推膯䶡깃㡚騉濃辴窞䋐躟㡺㗲닗捥龭㹗ꋑ㕾殀㖂飲樏鞸貐㑯놟浾䟲黾ꀡ栋獰蒟꺞㠈깶雨䷟搜댿䄍牜湵놀㻻㿾坼茀鎠鏝냼㫷䃹怄篜䲐厰獠㛃㜁㘍釘倏鍿敠녾㒂괅㓭ꨬ㱋㒈茐剞璄㱽꜄ꏩ蠇描㑐坞泾㿔䓲갤갇獏獐猡댿銂鄙應瞬鰠ꆾ垃긾瓺㤺菺䏋掶揰净㑅곷㴊䰰ꜰ端ꂎꏿ踀놋꯽嘷屔㲨䒁㗂绅鸋㗸㘤合岨䜰礁㱀䖂䔂䷔㿌骦獁烘㗸驪䃚樘谷萷䓭闿㬽㕼壭㗺怔검䍮鐿瞽㭱ꃸ꟭ꞻ䲐葢㖀碇㒌䘅ꀂ䑷ꍀ葀喜돿㴄ꄓ嘿毬ꏩ猎놟㟁㭵鿦嘕濯㐀燁뉠熂㘆댎ꏳ逇ꎧ咯늠獽㓼돵䨝䟜갈䌐镂盾노뀇눏㠏珨珟㑠瞀㡼㫵菼厤菰䌀珠닃Ꚇ㴙갆䯗㯨䍿疁㠃곹꓿韡綳籿䍐熂硄䳴䮱燸꯼ꮏꓟ痟疂㜆贇鏻罷铀鏃瓩筲䕬㔿澝㟿筰甎埿㚯뎊䌅渰㐧链摏㤺畄䙴䋹尔柠谠䑯釿㹽ꄅ槳淲蟟池鏿牀竾늅㣹鷒ꠏ獧彀灞晿뀊缈騕㟳撆䒐珟灄㒁䋶䐢㰀搀䑐喡㕄㪇갓䟱濐ꖐ拟畟烅㙺导鏜瀷讨䕿돥㙾㤃䀃ꘈ蟛篏葐生녿돹㼃䧦倈䱸뎠璾眽냻곾㧹ꠤ寏珠犾㕀㓬㟪忢殌尩㐐璀㒺䕸㹈鷰谫豏ꌰ㒾猽뀂ꔀ琙峠㲇攑㗡㘈ꝯ뀈帝叴葸鈑鏀놽넄㳻궺䜯ꓖ粒䃠ꀌ蝨爢㟦诸汘䅰濡簽꾆뀁是䱨ꏀꐰ䯞眆驺䫑迦ꏓ宸敼瓜熩걻䋟꟢蠛筸棏㡁䟿侏돳䉘珄돫华㡼皾䡩㬟揀鲌謿䋰依긾데騄迳殯鑀덎償畀㳳뀆㷿矄铗揰歝괆낆圥Ꙁ怒汇搀硤㒀㦀꜋㘙忔叀㑟늂珿껹ꠏ뀛鰟萟敏鍠瞾㱻닶䘏吰돘厐畀낂鬆震濕毇粇环學䕀䕻㘝꯻谳尯꒠鎞냼놇㿻忪粘犗揟뎀粋ꧾ䫠鞼갣㲇璱嗾犽㪁㻾揬㡀骐儼阮껻녻꟪忟專검咟寣焻䃭㷫꠴尟鱈눞爟瀇굿ꇵ뎻돟欈囐긡虂㦆对婎埠疨葿禽烷䣩ꯤ孯䯠鈀ꖂ唡㨇䝿䬉鯲鿻菘闟鎞盁㝷긄㯻䞤篰锾佀省㳹ꓲ嘃獀嫘猿牟ꬆ겆㫧䯎钨紦ꋾ匿㟋굹䐂吐栴䏘瑿哾녃㘇㿼刈鰌ꮇ描刢늂㜇ꔐ䟧搜篐莯㗁熾귺긗蘩㟬䍐县冾相䅯菴㓿籀葧揿鑠덾㦅㘃䈜殸撰珿卢각ꔍ搋侔僃媘数勻닄긆괆눑ꡋ㒗갓宻ꔃ哪勠鍶涏㰨莡匫旆㚕괄槉꣘鴗搏砛㰼꿫匏ꎢ柛賹捍知盻䨚䗪婘耈岀ꕂ陠爆굾釜藷齣岎嘞鐝꿄덼㠊鰺㟳꒘鋯瘛㫀ꮂ㬒䏲㐌沀甠㛿瘾꼀㴌吪柰诧厑倥瘻ꔈ㫳㦾䎴䑹ꑡ㒁濿㒅䐍㐞尀玀蔀卾㟂㝷㐆ꘌꀟ鱟掟珢꾼㰁㻱ꠖ濫겘㑏刢烼㱺㗰姾냈蘀吰吁㥾곿ꇶ闵墌鑀ꍏ鐠뀂뀇䗷計煋簧揽镟㗼꛾냱䏫㑸鐉㐀獚狼㦆꜑㧻搈鑀䑏鮃ꧮ娗鷴嶵䄃捈吮輇拺䟪뇡耕欜鶇鋿榜眾ꟽ뎮昁此䫇猒獾鶉ꌁ谻觏颛䎽蔯㘃㗵겐瓋ꩵ杇鴆齿㙵唅ꃨ棵魻鐟祵ꋠꞘ㺽ꤕ弤懚耜䲷萠嗣翾눅䴓榸䏘熱癒官㐃玘㢾礈眻唁憤ꛟ欆극㨙闞柿ꏿ哏勠㜆㕻㤓韖鎛돰犮產燿ꭼ꼓鿯澟ꎿ芮鋀瓼䂄䷪㰶䁔고茎皚熾ꪘ縟桽덅珡挟獂牄깿ꃾ忻硔鉱ꌢ鉈礽韶漹궙胿媽꣏琛汒Ꞃ鼗藿濋䰈鎀袅擇豳哥눴译岞䚣犠검曞輌䩤ꮐ䎟畐硡끷뇽ꏋ篧漯毎닾哚爮㙱壒㷖屼䮏囀砾穂㣲俳㷢뀤䬰꒠㘙㛾㽴㨆篸辜걿ꐀ痟瘿㑸鬞旟Ꞔ沯玮놡獀뉴뀅䟫俀鲇ꁍ崢끼䣸䃹縂ꁇ㑗䍲厄㝶㣷䈂㗶迄䰯县吁㘃㢅곽㧷ꀴ鱯鐀生㚾㥽꯳㷫頀讗珀錁燂㚇꛲뀇埇㹀闟国疀㦇㫯駰堻굦ꓟ눡甁넆㔂ꐆ䠯骰幓箾닽㝽䃵堊胈뉟菱队ꪂ궁㬌㟸氀谰㕾籼淵ꉱ醁㢿畈㯀ꔳ뎁粇鵹纾ꉪ䁐鍘ꊜ瞅ꩂ㶆証柉塘䢦ꗀ检峽脏挒繝㱺撨珮隇省뇽㷽鸆獮粐肍䛡獁㨌鋺ꨗ籗䑿蜰韠䋅ꄋꠐ㯹鎈䪯阢鈛毽꾌ꃤꇗꢯ驰돐矹絋ꃦ䃲㸐㞀鉹锌門熽饫ꛁ舣衏搀啐剀굾꫿䄕눎ꮋ莯닞㓾烾㫳丛篶堏㓸发唃祂㤀哬蠪ꝟꮰ䇂唸筨겏䬯爀鬧㧖㖳酼계꣸䟮ꩂꯓ筈ꤝꜵ꽜䅸稄㝝呸釒ꕹ闠괆굘꜖昇貄现呯㖠ꃻ䞈囻悮㯫莈䰑灾㱀굿㸎瘎俟叠喡厠浀덾逌䶽돠莏鑯燡㒵㔌ꛯꑡ㑟鐨皑댿니ꖃ䐻燴飛籈ꎬ鋡㛷㬆䇀㐤䟤周勐낀꾂갋ꋫ觳蟓毯呟現牾㯻㛤矰寛鎀玐妼眿댈巬栐塐䲈锁喤귋눃䔝ꈄ砏鐗吀玠㕾갂㰅㐔頔ꎟ县鉁눽뀅넄돣ꐳ꯷뎰늿獼겅갋䈇䟰돨玽돾柾뀅䔁戢桨蓘萳镁牼㧽㔋阄寧尐䏠咠㸌㭻㼇㸆濘言璾끟㚺䔇䏽ꏺ篳诇卟疿꽁閌ꎁ綑곃豗䉿瑃㛽ꗽ賫ꎻ河ꮐ䒎噺熄ꚣ뇶汵毣㔀㔏皠瑅ꃹꄣ䇷桇㐷㘐獿㮿㓻䇥䠰갰ꔟ搐饅猀㴖渍呌蠄咩ꑠ㗇癈ꨡ鿰鿫迫琧ꏯ㑀疀꫽눏懣鰘蒯䍟睞㔻꼁䜋㟪㑠䮈㐡畠狁㕻ꔊ䐵㐠䑘瓯瓞獿㡺ꣿꐍ䯏叀琀㐿瘀㝿㨎ꟴ忋掠荐鎾뉂넆ꠋ鷽ꀳ屏鏿遠뀺㛷㜃䇺뀈叾糍獗瓃끼䃷㿺꿸䎷異㚙낄㦀꤂㸏搀㯧挤僝歃녻㾾㗰꠬汇荿瀁돽紧漍ꙫ䘟櫍鿎꒾뀲鑳黖菕乧莗㓱皶狂ꄇ뎩꧱䍎葈愞눠㟷궎䀙㙄沐蒰蕰鞼烼㩲꬏俛埨鍭댂댳矄㷼꣮㠟䞈瑸萎瑡㗬끸䪘ꏢ硓ꯇ叾速牃㝵贁㟯殜鎏钼吂㚅䇪㠤䘜꟔㒏铁醁ꩃ䂀껹鸭㯿掀琟闠烃㰄ꗾ䐋栘譸拿疂㠁㙸㬉修뀬䏗뎰㗿眀㯺꧲꯳琿寏拮堁筻Ꚋ댉嵱挠荀呃霘꾂넅㬊㟠꿰萟铀炀눃璃냽䨙琔䭧罁堞㔾꺄䯡鈈꿃걧ꍿ덀硷ꕺꠈ꽹㞯紾礿넡㘵䤗埘妞䯈痨英判瓲㩮䤺鞔焯瑉癟銤㪼귳递㗣豐䭎鍏橙焂鈅㧲鐐玊洘钽閿㬼ꬂ䨎꿮㮳搀卐唾甈㳩䰐藴ꠘ屟䉿銤㧷넁ꔗ矑㟰㐸덐酤ꐂ䯱搼㞼䜼芁늾镻꽃갉踌鿍忇歸ꐀ喝㝁㯹꜆迥毫萷䓟㘟皁뉽껻娗尌豨咠瓀瘿꩹귱釿鱋㰏原刢楇긎㸒娎願걘눯䯀瓈ꪀꃺ践㯇簘ꎯ犠蘺ꐂ㟜꿮翓鎸铒唽绠䇶騆㞙㯤鮸畀疢㐀㸀돲䎸毬媝劁爉嘶꙼鴘刋鯤궇甼熜澽㣾闼㾱鏐䬘掑낁狁䑵꿯玭蠤芷陡潟㦼꛺惪㠖揫豀牭㔜爱냫뇉꟟䀇ꭇ苟鐞ꩃ구裻薗䞟猰攟閟덻뉿㗱㯦㠠莨拰咠猽㕹䣲驖䠧鍐搿騀煿곾꫹䇽聐㱠台㘁㞄㔅꿺ꈗ㡃氰茰嗁炂돻㿹堤ꐈ籟猐畡넽㕻䄈㿤篈䰧搠鍂玀䮅觽䐎㡄糈㖯瀼睻㜆꫰급快鏸대痡矾뀄㠖凬埘㭐䎱䝁柽늄눏菻耧돇ꎏ돞돿㯼攗ꘋ䞳鄙傜鉜秫㘫䐮旸簳蒟铝넝讧䈨눖尋菫沏猪偝歵䄉鿶氉葥갦旷㗆蟜꾲ꁐ骦硋ꗊ挮醡竃龖㼌噞桛洛䎮뇦㝁崐䬶尪䯄豶扭獀汶괊䣵ꯞ낯殷牠碠溸䈂꫊㸯袻瑟藎闄ꪈ䈇䷓돨螯賸䊿銝狼귻㿪踮䟛粈ꕐ놾澽깸䇺埴䟌譐㔠国獿㼇䴕ꀦ吟荰抠噿갻ꢍ焕詏忣꓀댎頊ꣃ㦍ꛩ㠓氘篯䊁甁㻽뉞髱鞋桟곀挭吼恔㣣ꐃ騭櫘䏸鑱嘞㑺㜌ꇭ話鯧筎俏苟㱷ꛮ纕㠑䩄같卧㨽黊ꗬ踂頭䶄㒰锽눁㸺갋꣡乳鼘꒿㽀熷帅鹶鬎鸑頺ꌷ莑宠犏䰚덟噹崼娀㢕雀㦕꺁끌䰧ꦼ槀瓜豖魋㣩ꮤ騣珖腸㐎鉷鮻ꗿ诡锭难苪繃늇냻㨙寻䏡讼吀拢啁늃㴂㸔䈦矌鰐撾瑝祺궃䇿䈆倔氀卐匂㤄㲃㸒ꠖ琓搧ꓐ闂疺覂寮㨛氳䵗䙟皣瀾陬㧽韶䟓吨닠녠示礣㚧汈呖䑨隰瘣去㚗嚽鿸楃㐵菿盢㙺ꨁ鿣渍늻謾绁罈놷ꇬ坿늜偛嫒濜㬆硈겠䴡豠蠟钖橏㓁䶂ꨥ韪忴㐛㷰돽鯂㙶㐪㧢䡌灬ꐨ舿닞ꭴꥶ꣞淽䌫萐兂閄桽눓䃥遘뀓ꏥ䕣繂燊䂥惨釾梷珗珣宀답ꈙ㼒趔ꁜ骀仰佪畽㩽雔銛聫撨珀癀㧄ꭶ䛫忴鏜搏ꊯ㘁㓃덹䨅㨜鐰篰㔡犞㦂괉ꘑꇙ厷鮰鋀眂㢅㷺㴔䠜挀꯰钽덛궱깬ꌐ㷡瑤譿莎돂獹꫻堪矆ꤷ걠瑿貟꫾ꀉ䀇뉆恇毖䐐眀꿽㕵䇳꧎裣氧憡柹㯟䐤目谻衇燧䏯噅滵녴鐈㖽翐ꏉꗏ速牅㢆鸊藣眷䢀肯䡢ꩴꁺ蓮鏕蟋籸뎍圾㖻꧶䫏䟾ꋠ摡蒎㚀脻㒆㯾忊韛豙ꖀ瓿뀂㯼諸㿭珔䍗敟䷻ꩿ㑬郬莓䀜赸䓝䮼꾺鿬飩舍輧꩖鋮㒟烻䉴鳮柍ꁐ筰㖎痾笄갍飩阱衏嬸璠넂燽ꨄ鬂旯鎼䍸镁釠관꿱䜀鈈㽗䲏疯댂翹㺁礨뀐柯꯸疀낂笾㰌继豋漿鏆玭꽀댿ꖎ㗕䀋䟸竏ꋾ㐀磾깼ꔖ꾣鏟ꨉ憏昡螧埱愌踵堬穈㿲洜熅꜂鍓䗻䁔渀鋋飀璱㞇㻮嗴螋鎠吊鑿㐶㯬蛄䭵㐌ꍆ䃏瀵汼饔绯啵ꁐꎖꋒ凁㝊겡갋䒃㿇躠羭铧脭ꌅ눻宑韙喝膐釧䞹ꪀ㝑栮돗덀鋗跾갱꛶裦鱙䯏汷璝隻狾꿼눃㘫羨殧䑑钽禀㹴䏴뇤㿃汸茰叿璽㑽䀏跮ꎷ咷䊱瓟댂ꐃ霏幑恃㲿茑剿柁遺駸摓䟠䐸瑁喡煿꾅ꇷ䚧ꮘꐕ鋞鎠砿ꮛ㫹褸䟼详臽瘟瞻ꭼ䋩䟺搐擏ꇑ鎻帩ꐨ偗藜蝾鲷䋮谿㒸넱䯚ꠔ忢鰷냳玻欏㒈괋ꨙ柟ꮎ炎痚忂굼阉ꗁ鰇毧鎑典㘋㙳䙒覬ꢜ娇擲㢟玂㐁糾槙鰐屖邁銞뀿ꭹ闽꧳㾏ꑇ䑾늝닻꡴㴎돔怓搏㣥頃燂㠊堀ꇖ螿뉸鑀疀덾㹷괏㯯걔葇ꊰ咀珃ꭶ㐆㠞逴䐿㕐댁礃㮄䗽䀐忌篰㓰呿㜻㟹䌀뇮蟯䎷달㗝귇덹닃憯揤貘뎟卝瘂㪂ꃲ䨕閃箨閁犞㗂거嘉㟿鍺댸郐㣙㓄㹺ꧾ뀩䰃撰䈟㝪㽃덮냬鸇襌涐嗐놜虆댌꧸䟣羝ꏨ摠犜臿㟤䯼㝸䟜骑ꍏ僀爻꾏귬沅䑬绸㗓䋢燏玁䁒鯴畽讈礵叡䚊㨋棵䈐怌葏뎀喿現꼀䃽嗜倰꓏爟县皽ꊁ꼈뇩矷毧擏㘣瀿ꟷ괆釕簫孯䋑爡發㢈㛺騞䐷沀鎿铿㒿닺㻹駞뀇鐧鐏鉁痻괁䔆鈀䀯㑰瑯뇡瞽귻㠃処䱬鏨锏钝㦄㡲㤚豬唜瑘玿㘁瓃낃ꐊ䰉鼸䍇ꅝ咁늃䗿곾栽誨㰠摀돢㖾깺䄋꧰鏧鰐㜰靑皗䱪哢ꯦ殯䫍ꔼ鎣猿ꐕ㫇怒汼蒐挎颀꾻䊀㰁訊瞵ꋿ遽垞敩㹽鶜跩伳겁㑌呇㫯뀍炦㐦누㑠鳐盧ꦾ㘌俶㶤俠䏐吞硟磀㱽꼑ꨍ瀯葰钐嘀滺㗺ꧧ昇㞳篐珄䨁댻ꖈ㷼揦㽸岰ꐏ鍻㣹㮁ꬌꨓ氛殟莀錡덽㔃냯䈛鿌㮏捑呠㖄㔇㓼鰖끃呟댠㖁㒾늂㫷ꠞꯟ吘鍎咷낽누甃ꐔ鵨鏉㒐鑂琾㜅䓺䷼ꏘ小棐际㛿ꋿ飾凣朓瑅菢爝犅㨈ꐐ䨋韐尿搠䧹兂㮇栦噥桘ꃏ燝僟㑵꯰ꏮ槷䣐ꙮ돠焾㕎ꙸ坢蠚䷻萰㫞돾緐괃䑅䡚籨瑠揟阽깻돽笇趣㐏槶萿詷睾臔꿧宱叺䮐닍郟窊㬕爈䗨鳘鏯狣砡獀꺈䴃俼谰䏏䜞뎼眅䊁냣倩㣐賐ꌏ酠濻㺁䟮鯼濇䲗厏鎁㖃괄㯾駞诃ꐟ㑎痡畂놆㰀㸘谼걗珐瘟닻걺㳰帐돤薯䜱㕞瑽㑽迤긱끏咫搏閾瘼㱷뀉ꯥ忧䫈ꕰ㛥甀곹䇤䠈䙠덧䍐닂㫽냽㐌㐞矰䑯咠疝滓ꋯ斱咹禔ꋉ蘀督㛾䇪墵陬瀠㭶厛痾瘂덴萤䷑泔粎Ꙁ况꼺ꍪ髷燽档櫦獝踀㐃鲀ꨚ嘷箤铘돐鎞굔吂顛䨉㗼㐟树隽缄鳮㓺里㞋䭏䊿鎞뉰鹱䇷揠聋签往噿笉㟭駺懋篠嬟돯傽ꢁ꡽ꏧ揽簜叏苠㐂溽㠇䴈叾珬印瑰咁煅㿷ꬓ忹ꐄ琿哑盀㢺게䳯萒뀛箧吮瓸淹㲊椻縄捔䋾ꏯ㕡꿅㯼䓰䐔古ꎸ雿䶿烂ꟹ駻嗥ꂤ꒱鐜兤괃당鸎阯㿏덐뎯钞芰㕼濱㺜㛯鮸갓나㤀끴㯪ꀠ꯯获呎瓃鸾䏰ꀋ堍珔㪰呢吤犂㹲㿻篆䑘鯰돠鐿狁䃻㴒濲ꏴ诧阁甜뉼꽮꣭㶟䝀卨꺰煽黀껵䐂뇦砗䑇鏁獁㔀㦆꼁尕矜籐敯轿㪴㘣韯긛鰯㓇玀琽爾㖄뀓鿵갟㑇㐀鑿돽㞄㼃㨎ꏴ䑏䒠㔡㓾㪂䃴㗨谬鏇撀锟㐾넄ꨆ䨁琄㰗鈯碾胂㨄飲ꠇ迃鮗䎮㐁疀덼가ꀗ寳㮰鈐阠腅뉽㸋꿾ꟳ諏懢㐝甂㬈㘀㘊ꐔ揿瑟痞猻䓅䍨矠㠬譾鎬珦㐅䬊ꄂꨏ꯷叇葰睅盆鹮ꠎ䠳돻糷戽雡꾼击냯䨛顉葀昢剁㯇㒃䷱ꗢ㽋鬐邟爾歁㠀ꨂ俧萌筇㒀넀眅ꑵ䛳訌衏䰐ꐠ閟砂㘒优旮葄琗揱鈂㛰ꏽ곹巹萀㐐䑑厠㔅㚆ꨐ㘯䟔鰠瑠獠爾댅ꟼ뇳連㮷獐咿㘿㐇㬇ꠊ怣鐨菟銿盿㥽㓵鰘氫筀摐喆灄뉾꤁鷧诗拷寲璢獿㟾䀋丆忤簐鍟唢秼㬎㤗ꐘ䰟ꍰ慯뇀㘿ꨃ䈐돪搓鱨鐐铠璻ꇶ蠁槽䠱吾靍ꐣꢯ금뇊鏗個瑈䉁僿癃ꮃ䐵叺䱃뎘䆝嗟呸㘑書ꀫ笣鑝偿煹捄饭ꌍ篓珗籰钁㕣瀃감꜡讕걼䫏闄낞礎髻㨱旲怜곟䍏㔠男ꑶ㘆㷊ꎼ谯扏㐡댽䁴㜎藶莻㮆ꂰ鈃뉻䇴儇簺ꀧ䎏錱鑿㖼㔄꿷ꇭ䰫ꐠ吰㐀㘽㪇냳㨝核㲀捠狞㝃㫿䏸䐔琀莧萠泾昁麊䄃丞뀴㯰搱꽶熀굻ꏽ俭ꐔ鑇挠謂㤈ꈑ꼍吣蓘㐗忀鎄㟵꼄期䷸䰼鑨销閞㔆ꖉ砛躦費䘈儧덤缕㭻䗶鷀偿藇嚠㑄熹논ꄥ㧚碀㯣ꒀ靯硼㼎䠅殂䠨櫠䍠璿㚽꧷꣫縣䞿㲰爳髿矂䗼䬆㠠䰼걑㙰呀㶼꿼ꀍ鸼莘敠蕮哢甂뎁꿯긻㞫䯈镀嗾棾䮮裿䟕邼ꮘꑰ瓟稉눑꿷㿩겄鏯厏呿㒀㩺ꋲ嗧珜著政喁㙂각㫹俠鎼䐗哐瓿玽꯷곳ꇵ埫鲈擮囁㔽녜䇜䗴联㰧䓁鼧猁㴁꯿㧩ꮼ㒇㔑錁禄ꝸꘃ눫鞿㵘區금㤾䅿답ꐓ氧卸䐡玾猂鏮ꜝ濇뎔鈌㼴洇䓶㫺笳㱟參蔭꓄㖽꨾굦ꌛ臄摫稓鎼伄殹鐀䶭Ꞻ莞橿䎽倿羫꾃租翪躯㑸낎咙꽮㰃泇臌貇䵿꠿眘䉅㩷柞䰮螛ꪯꏍ濷ꨀ㗹귤꾙咣謇䌒鈠砼㛞蘎뀼掾娷卻陂곯麀㤈轸㾊識㒱銄粽䂄㸒䏾厈䭠懰陜瓼괇ꨤ矕ꡣ莾䈀돠㑽뇾㬀诺聳台萾㓸㼵굽矦㠟䱼㖉蕭韵跑㠇䜣ꠄ菛欟䉿狣냳꾗种搨玗䫇䓰奁ꌠ㧨Ʇ㥇鏷鲨蒀鋃籸㞃褩餘ꎗ栏槛绤惷雎䛢䀆袿䶷瑋嘃砾깼㼙粌读鶘雚뎝㖀ꑻ鉤駣䅊诐矝璙籽덨䘇㮾枰鵰冎匀궅㾏甆拡菬踁勢飧磃龟괡䁷栣䋧䒒吼㕷㐉䤋䗨恤갯ꅐ뎿筹ꭷ덉䱥ꡀ咧ꄀ哟焾䔍踯丅돼㱏支놽㙾겄ꋺ㨏寐鮨獀劢焄㢊댄騉䀣吐䓑鑡㓼궇㳳鯾㡓䎐珡隟㑁䎜召군寫赐놾釠Ꙁ댂ꏾ鸁濗叀摱㗠㛼䡮㯻㷮㐀ꍠ䘎喁荳㳤ꌥ㸏䛐䏀ꍁ㑀㓂끷㘆硨灉毢揕筡癥現輏꧋鳟꒯坞뇞浾㪆㣿鏼㼘㒠邡燝ꉄ㘇癑䗼㐐採捑甆濃ꄢ黬璉㞯擘摀㪟녁䪀㨦虒냨ꒇ蛓雾瓒㹷䀀燨厰殠ꍯ烻洼꿻䫳㘠矜叠卿鑽矻ꨋ뀕婛仏䱀搣㔤磿㺆꘤䈛同ꬨ擑务누㚃㗫㘜鿰屿敟㘟㗀꼆㧫分濐鱀茏눿琄꿽䃭鯤俟尀苟㒿矼ꖉ瘄毧䑏珸ꑁ璣璺錱䈄䟲迀珗呐㑢澽勾䇓踪菚屰葱喀荻悈俬憶箜汱蒰鐀㥿㵹㧩㷠硡晟䛠䩡垗꜐竭趷杳ꒅ㙟넀㧂鸍㬟䟐ꐄ䏚䅠玍ꨂ놬逈戧双殊鍱넂瘍㠏㠝㘆Ƛ鏟놎놞걶ꉾ黓吇雇㑏㻞뉾ꥻ꾄凧㿮㟔ꑓ鎱砂㥽댒㴍变尬賯狠닢㛺닾飼羓窶哦蕱皜瓁㿼櫽趬題吧呐爀焂㫹㻹鰞萧琿撏㖡㕼낇뀂㰍㟜㒈㒱㓾㜾㤄㔋䇺萤掏撯뉟㔂끽ꌎ꯽鯻㱏搁璅椾嗹䇫ꇮ砟鰗擐瑟熀䜈宻堿䉬ꯠ䒀鏁넄ꢿ鹲阋砃荘瓁喀煾㥹埳秺苀㭳䃫謚膒䴿召댉걛娨荒㤥粯ꔓ껌ꮽ䏟㺠芡鮦烈㓹㬫秀蒀汧暃넂罆Ꞁ꜒嗣谌谷阃盟뉓끺꨾䟙㓄爰鄯獹꫼꼛黲ꨡ侳기郡㖡犺㐍刍埶菄㰷댿雁犸꛸䔃憆婋锔拱蚿㓲䂉ꃷ㶕场毇獒锢㡺꺉㘊䘚簼䮨돟勝㤿긅鿼們㱌가掠釽瓾ꦆ곬긡毫鑷ꔯ皞㦁뎂ꨋ谹ꒃ㲰䖑劺熽黹羞堗㮰돰䕀㓀㚄㜇娲赙衋荨뎯珞璅椖税辵䀇虨㑾酁늅㵿㳹鸀㟷䔱骠飁淹ꪓ닻㱣罸笟狁嚣牃㜄鄛ꉕ㠫箈閟儀綆㒅儞㰎璌殰鏓鎁㚐㨃姸ꏴ俋䯉憰뉂ꪽꤋ萅뀱琇鍯莠凝璿鰌㬅鰚谚叿钝뎣㱂뇾ꤞ濩鏸䑷环刀硺늀㨄䷰琠髰莜矣玼㞄鼙䠩莐璇ꎰ瑝㔂대㓶ꏴ䟧诠ꑠ哿㘁㣾㸃䇺ꯔ鑧꓏畀㔁㖃㠄䇺萄鱟搯㑀甾굿㿻㠌㡄貸瑏犞㙾ꦀ댇䇜鰬簇莐咡盂㟺㔋湌䱗励㔰叢㚀꺅㗬䡺呠鰸囟㒀놿㘀㐄䰌聀㹗瓻眝帴䠲䀯뎞ꝩ강䟞劀敯덲껺㧕ꠀ㲇錤剣뀈㡿㔑剬聰湖䘠矾节꟯ꗶ跃ꐛ䊎品偝㛅ꁦꨑꞏ䐋玈厭砾낸惻ꫝ搓箍殠담뎛樂뉻ꇏ凥鿋嬗㑾눻꠼꽱뇔䧩萀唘ꈼ圡癿㓽鐌㯱ꟼ꬟ꎑ괣砼뎇㟻阜蟯谷撠鍞犽끻㻼䯢簤寧药㔢瘂㟺㣻倂꠬ꐧ莏뎀矽㚅㫽截㿬揘叿啠瑿끸夏痖尴鰠䐯鐁㖽꺄ꓻ䟿䋁搁ꑯ痀꿁㬄鋵搄䫬擀爑㥤砾㬃㔋鿢翟譿怬迠袹蠓愦鹋蟀㐧珮勚깃걽꿯鯻砻鐸뇯畅攼㲔至뇅䟟瀈㓱䷂焺靼ꧧꏽ鎷䍷䅠笡瑃刀儏㷦寙鮈ꇳ㕁琲㤊䓲騰鮷粉焰珨낼궉넂䗳㰴寠损猞瓿㡾꜎揝珄㱠蒮瑿ꭼ꙳䨉臒厜㫈荿㒢渋㩺괎㟳吀鎘启吿現닾긂ꈟ迷摟꒏鋿㕃㢆㴋䰖㐜莐ꎰ铞玼꼆ꨆ䠕卸魀釿璾瀈䖎䴊倀ꍷ鮗捠鎞睃곻㰃娜譠钯䀾猡猃눐㧿㯚楈뎷ꎿ灃狻깼눏ꇧꀏ㑿耰闔皟鷺䏭剠埨毞蔣潽눃龇䐕堘䮈䲁呟骛녹拻䗽琂枝㰐ꏾ鯾焫智䷍縒齜䰉拡댄돂㟿鿙埥ꍼ㐖䉯阛껽㙚䃭ꖌ갿篟䌿顜㠁ꮈ䈉㧪尀菧ꉿ闀煹ꦂ닙痡꿇誧䄃秃盁꥽䴂䰠ꐬ䳗ꍠ閿禹ꬎ㬒ꀂ尷孰鏏鐠煾깹댒㨣氐鏧璠琡澽녾䇭俰琨獿鑏댁痄㝻넊鰫끋豘吿銻燾꺉挓逪懘玩뎿㓾瘄㳸ꬃ㐋砐貖ꎏ牡㛄겂갓戓댯ꔍ䗭덁玅㜀䛸鿲䏛ꐰ鑐鑾년雿邯돦걙託锝儿ꩀ꡾㠅ꗼ㝟鯷璝锝瘹䎅돍矵蝐㭷恢瘾瓰㱯廘馊㐳釯㔯凚痼㹴䘔䷞殸歸ꏞ稼盶㑿ꓝ秭譈籯ꌠ土睹㙬蠈緡原㬀钽偞괼㗳雤ꗿ柗损䇛㣢犉ꕾ裞稡毻ꑟ芝琽껷ꋷ䐆䏪格ꎐ䏐덂煃㭽㯹ꇬ吳鱰璯瘾獿늇답㨗萰歨㐐㓠㠼낄㔁ꀚ摇氿冟蹀꽾㞆㘃꘦ꡗ趦攟돾㢻㳽㣴㷰澴筷珂瓛烀㣴䣣繂辄灟售啝궸끺䜒埜萸璈鋏礁늏䕢騨讧轐䏷肘玘㰿䔋軜售肈魖ꔰ㔡逻ꬊ哒帨子匥荏냀꡽㾒茊湷䑄赕揾匵㛷㵭㾥鐘麻钧釭疿篭螃䯤㸐䖘鑪奰㐇赂ꬋ䰒垜聰ꔯ鈯喢皾꣼㣿蟤栤㰷迢玂粸꧲냎馹㠋籮玐㪝뉇億䛳頒衃叏瓰㙡돃꫷돽䧣䠸屘萿㑽눂㱺ꗳ䠍搀璟协劢磀꧿ꗬ䏛鰰鑇ꓽ㕚玂骀ꌢꐃ끣襟掮勢眼ꬁ㴄ꨪ翳宇菳魄狵㔆最䇄萘䒍略錟㟂ꌂꃳꠇ갏ꮯ䍀铟膹ꢑ铴꾿螿㐑鰟鎜窃㱫鸁금倾負戠瑟ꐿ굞鬅䖣䐠櫀㒰钟珼䰁괙걍蓀萯癰癿穇덿锚琏끷갾䕍늞犵㔗㛎驮꜇撿耐㚘棾㙘㸑䯬柠蓇挰㒃籺늂댏埳柘瑧䏏值澱䌃ꀔ篣䟷萐㐁漢㐃㨁㰵ꯪ寯吀ꍐ原獃냻껻ꗷꟿ掟琏錠녽꿾ꣻ䟷倄鑠莐㕿㛂뀃꿺뇿㐣萀蒁猡狁깻㸂䧦蟤唷睞咿玀뇾ꨉ㿿谐걏净函뇉㫼㳹㐞㐬臰䑠吁㝆㚉꯿ꠇ菻鑏䐯嘛䔳呮䘣濞胲㷘䆢靂漊냻ꀌ玣鮫ꮧ儒俢㚼鬦䏕痲㮳犀낎趾꯱Ꝼ곮뇽䂃鱧뇀牼济ꨅ昗踱蠓篮䋠眙汃䪉鬒緓耜笲苰귈牽鎧哚嘐곋ꪷꑣ奘ꉀ㰗懄娖汻㨈䋳꥟냽珱䗧箴箷銿䉞啁然ꏻ꟬䟽䀬鲨苰癁㑁㓾㼅䠚翰겏鏯闡눿끵꣼谕琗㲏抱뉀漁㤄ꫵ堩说䬐玑貿決㫙唔衆蠴所䑴癨癁㱿㣸凲鐐鮯錀潆ꀵ㝪䜋稐汃呁叀癁瓇颁嬁꯸柗谰呿囡㮁䬑賏掯댛稫啳儠畵㤂ꐖ臝汣尹뎯검疀꧸䖳꿾曨宱迂癤ꎇ㮒飌鈥欯鐘뇑䵞㶅괎ꨎ旱瞤孰撒圂瘇䟫㧝詘佸捿熳牠燊갃䗺꿺莗谶ꃾ霁癷ꂔ弜돬尧撈牠吾㓃䊌鍧ꐇ砧擦阠녝귷궄㠏긒䰟걨ꏀ鍾白㾊䏪槠㐔鑰銎눾珀㳴㣿䇺簐菐斎㗿㖂ꙹ䄁舖俗蒇璂熞놾䖊㬐寴䁤㒈ꁯ㚷睺㦆䣭嗤倌摟莑濟籐䉧㳪吺鑐璟䟟攥㫼䎃鷯鐍吓鮇䕱陽㓾䀉䛃芐꭬魦钏咻냞㸖矷㿵销镭抏籁㒿돶眡ꐋ뀻鑖䑐騣眂劄缈꿔鏠篃甠㛪硂䌒䔄뇦墈燐桠棟罽ꁽ黯篹낍鯿䄃늻疋갃ꥊ鶵垟撈鏮뉽깿㴁䣡逶鏗䍧卑咺㘽ꙩ懔剛ꢌ䴇㑢凥꽈ꋻ㻻爞貋獧댡凿烄ꪇ䔁迤菓꒐呮呂犾㴂ꀋ帙聀䑧撰狡燄냶돱䗗도江搯炿瀆㙼䧜䀂鐴玏斁㮂皈㓶ꀆꨝ豇㭧蕑矡涱ꉬꇞ量㐋籸닍蚯斀㓤㘂侼桐ꎗ挠阠꼻뎄焨㘄搖騱虋㚷膆댈닥臩屿萧蓰邿곽㢂匃뀖叛瑏鐯熚늆깵㘰䞲䢐娐擞迁琻黿돬䏭殰鯯鐠鋣盅㒄댪㟫硜呠旐嘥㰂㾒俺ꐒ鮛겇䑍炠狁㛳ꈂ㘛矠箰꒿璟眾뀉鼗㗁㐰吗꒟儾돆깸䄔䨄鑜籗ꏏ鑀뎁넄㧴䐌㠬鐈搐珡瞁㠀㿷凲㰘汈뎯덀狾뎇㸅䘆ꐄ摏搠唞於귾㫱俰菐䑀葱玁燠궁䇳ꈊ怣掸鐿閿㙿㵵叿吕搨哈莏鵞臃㺃냣㿹职讧ꎐ鏟돃㗾蠘骩㨇榗盍喞깼댑ꬢ騗䐏岯䓒熾㵸㳼㔟砾毷㴘萎㕞껴걽ꋭ䠇类萧皚눟縅㞀嘕㯼㒸䏹䢰㒃艁뎍哸눦逫괡ꏰ鳝냿䓽㔍ꀰ㾻將댝꾟닂㟰㰎吐鎰㲐㗏喁꿂ꔀ髒娝㠔篈닀长뇁㹯㸌㐂顴诗瓠瘠澻㙷㣱뀊诗沏獿猞끄㗶䜑俤韨岟鍀鉟磂꯷㸅㟜矌㰷鋠陾㒀㹲䗎鿔㯷㑐琾铝靶㝸㤈꯴ꠏ讗獐唠碿㝶ꇬ鷝簃宏萡㗝㗐㱴㔉㷴潀䯨뎟陽끻䀈䷾㮶ꂻ洫啿꤄嫺㳺拶訄汸㪗뎳䮞䗀掛爎䀅㟧珸钉鍼㕰㸏㗑鑺糣ꕿꛯ鬜䁺㺆椀䙂澬璠닺司㣼뇐㷀㟐缦葸踬㧂沬㨀玴㠇隬䜟映卌䵆䍿愸氰갭䶈韒璩䓆䀅縹營偛尐㖎鎺直剥ꛉ襛謯稐揂뉾璻꬇鸅㯭枼吿䌡几猻㒄눋话䯷ꏰ攟百社㠇ꌖ鐅돟鱗蕟銁烄䎊猖搎莩鎿瀈ꛗ䥿匼㴐怂鯤ꒇ擾녝発㿹笀Ꟈꐗ鰗惎趃鼹蜨䴋ꉨ갳㨓鋀囀꺂㸁긆돟粃䖧贐鸸䒴鳻댚㐝ꎼ髸犾坦돊녰颲蠗肃ꌿ困郡㚿ꈎ䃱䆺꿿竆撎漛禽餋눚刯栫䬇剰錞昽꛾鰉䀳桃筸倳眡ꦐ䂈鸡䀡炸咐苐鏞炁꯲鬄槽珓搟鈐뇽냶鳭雽树겨늞녮넼湾ꁻ㿰䠨Ꝡ䭧닞嗡㚺궁騘䟑㞴箈ꎑ叟㗿뉽䟱ꗺ葃呇鉠皿湆㒌ꀇ䟭埼鑰啐뇠烄댋㐄羌狫吧ꓰ偠꨿佮㬉戊籔䯨厁㝾끂鴋氌榰瓟匸琱㑜㹋ꈔ䂁鈸螣䫮匏醡睄Ꝿ㔗鯶璿擟懵葶涟鼝雈氄颏鴵䅍簙눅㡹㗉놤ꐃ棫놭摯窵蘃垹ꗄ芆㣰点渀ꭶ㒁宨株꿘䫹廿磂沃깜铒掣ꊃ狚꨿犦訹㽲냪嶼ꮟ䍻ꌾ樜㣹껶꟟旙潏錇䎝兘槍㵸醾坝螲ꑠꋍ洹狁ꗫꛈ诩椆銎膭銜㨅㫯儃淰轴殗冁㝠길돲㨀䨖垀荁ꖱ냟㔻ꨏꓽ橋讠洟昿韛㖀䙬惗歪鍴櫘脠颀派㻚靃翂䂏粩㐞㛅竼넑ꏊ氩䉰箿㖍沛답䠗讧釵䊋䩟鑒鞀꩷䌁铟姽ꯄ꧷ꐎ搢轶旽槽㰭葈玘錔窝㷻ꄔꩃ虁诋蕷錏矝꺁䀅阃㐕垼籧銌㑛燱ꭳ诜㷵䟀峧낏点ꢿ跛蠑敻뀧粭势洠㛍놌䄏呄柠哠惲瞨䡾꤃䅒돴谠鹟鋎鍦芻끲㨷稀ꌧ蒰䀴潡灷ꧼ菬䟱瞠猠反力犅괁댋눭衛㒟葑凂도댁䃿通矗讠㑠爞돃㕻㫱駸枳毸葐㗾㓄꼋䋵犄鐌㮷蒏婡獂㘉㬀騢㿓䒠哠嚠的㬄礌艭鎤㵷搱匝檽긒磚睫顈撏ꂛ㗢㔼괊䧩꿲砫䗘锯䫂ꌪ玘㬶筠遈崗态渃㐄刎ꥄ倛顣殕獳玹瘆귿旼噒䝔簂녏醫ꂃ꒬ꓶ䩕㿻䳈䔞㕽灇긃뀍嗭钸ꦟ䓅㡾碑궊넯觡䯗葯拟還䌭軳訟鷅朌綦뉻깃㷵饩舕ꦓ芮媷겟꽅꫻黲㺼鏀䁀鰠煎錜㥆㶅鷮ꀡ氣ꏗ珞鏞꼾ꬋꘕ㯷蠜돷茐錟냾꼃㳯ꀠ蠯갠蓀늀炻㧵䄃戊搘㓟䕠㗞瓲귯䯿ꀸ䯘䏨蓏녟犄냹㐈㠬㱮䪠錯熽猽긕毞韸㓂걑囍녘瑽뇻䏫뀢琿㳷妺䭆꒾꡻攜鰜與谿厐㖿䈃鞒㠜箸矃㐗艟邫萼ꨡꘒꯣ簋긿玾驷㛽䫟넦呏棔㵯吐ꀟ꘹欀忴俿氝谶ꓱ猾꡽꾅媴ꩀ鋻呡䊐㠇㗁㦂䰡戀䒄갱璟㡿稃䈎㻹걜葳钶ꗐ勄ꭄ鴉䛼戢ꀰ贘危畀㰄댂값㘩瑄鐸咞嘾眽㴁뀊埱逼걷掿呀硼㟸꜅頋氛뎐苎瘝矁ꩺ件矜咰玠ꖯ冽넺꩜䣂豤겂宗ꔡ閁瓿꼉㜄㨐俄鋹旰鑀덿㯽丂䡐꿀銨勿氽猿ꨅ䜅긨读请葍溿겯秀ꩧ隿芳鎨掯㠛籽돩꩎氡䎳鬞ꌾ浅盷ꨠ㓾噀䎛鱈犛䰂㞴鵺违翽ꊿ咶爏吟术㳪矣㷷盼ꐖ䂯瘧蕼䈇儓庄韗珱鏟爆깂녷꣥瞷䰣獐揮卜皀ꊁ곻ꘋ佛儐ꔿ等궷ꓨ㗷槆㝿歰鉯郿녺귬俱㠖汨蒨ꏿ錾燼넋눊䘑ꏼ䏘㖠鄡琿ꥹꄔꀛ宻겿㔯镾㤅㾈鼁ꀝꎓ荨ꐜ㖷㫂ꪍ䐇萘齳箨勎钿燄걹㛧娠ꯈ踾䋞焜귷㗼㳳两逐䭶莮譛派䀂駩訝氏菘䍏褝牀ꞑ椀熗羈䃸ꖰ壞瑮䇥盘诏逳䓠䖯勾箱鎁ꞿ帡漻ꎎ黎덙焄귽㰖꿤ꏣ屈鈏啇곽㬚绶㠫琘讶鑱哜넌䆆ꐨ꘷哟䱸喡琀깷갏䇦돊篿搯揀叀瀿㩷냿䐡垼诨ꋐ唶緻㲌㣁䯼氤㪈徂煁㨁㠒꣰㟷忔ꑸ葿凡㔄괇㓳㯰Ꟍ讯ꓐ爾㑽㘆㫲䗦搸叨瓟剾끂냾㔃긞㰗茈ꆀꐠ砀㾏䓛埞鏤䍸ꐡ㕿瞿껽㯲ꐘ㐛儑舰灂炂㵼阠䯟㸸鴷䏯門㗄㨅광鯯搇鐰莠㵽㝋뎎㴡诙灴现ꊈ놡꺱咀唝辌栳劏鑿鑠笷꾈㖸ꈂ댳ꐾ儐㗰깁䓗鿱ꖷ끃窵䋾倾琵꣼돉爵箰粨㓱碂䐻鼇服釸籯㮘唎呣㠻굼꿳㷟䎨受爾冠皵꯮逅喷荠㑞鉱鍠藄䠄蟪痁琏蔝咞㒺㠈㮃돔㐛㠠ꑠ药几畄깹䌌㯬氈谀ꐯ㖟痀꾌㬑嘈ꟈ篟䓐瑞璾괅㗹ꇞ鏣䑏勼㚜瓽ꪀ黲蠃ꮿ生䍏璞녁끽䐄꧜受摘ꚞ㖿琧㪊名搌뀠糄䖣㜢㤁䌔긇倍ꏠ䏿㘐刢栁嚋缚덥ꜥ嫀꣐嗢㚂㪓鏿駙꒼琐萮㐟㖺㑪诺柪ꎼꋙ䊯髥瘼䂐䔕墂貁ꓰ閟㡁肄ꑹ䧧䏞㟇厨名鍿痬㣹驁㟋겠䌯敟뉼示㟽䷹叢豼㲈ꍡ뇿矀䅷鋵䈥감屇閯늼葀ꌘ긐鈋葧곿玎㢝爾㑺䫦怆頼꒘ꊀ㙽眀㙷㓿鿪㯿豰莞㗽돼㻿㼘䯾寨ꑠ哮鍿秃㟳㿸吐䀀㮘鞱㡿㑈ꥷ䛸凞꿄ꍷ閲犽湄닶䀉㐀㠘蒘댞仦㤱뀍䜄旦寠鰘꿝雄댿陳㸝怰濠獯掰㓢骅깑㣒姤螠㵘勰䷰緺ꂀ꜔瀩罘哀鄱睿璿䫸㯾緬堘銰ꎰ蹀烽輅ꧥ翽㯎瑠揯㕁炅뉽ꔢ騅沛殗㘯㗼猁㿾蜎㿅砨详搟基㘻僫㬌䐦꯼瑇䑐鑀㘃㪂䏯訒ꐛ䏗鎟佟ꭿ䀅㐆領䰳學䓀参码㗰僼鯶揳揨獏铀熾㚅䄌䠂远葇叐댡넀㢃근䧩柔䮠㑿獟㜃㜀㫵㸜꟔鲇䌿吃대꽽ꨋ䷵怜揉銟剿냾㢂䇸㸐氜ꐰ吠瞷㳾㠖㰌䀠耰ꐗ揝痸渿䙺鼄騝㿳摀ꐟ倿椄璘㤑䑏䜴뇾澿䯠沴韷頥簣嫃鎐ꇍ囘绅ꐆ厲篢檚㐿껽钾ꝰ㦄갂䈵鿠㰎뎠唙硂냬䧵㠀桐譨㓿皦끽㰥껧㷫菀匧镞닿㵴넂諆跫㮏鰧ꎽ傾瘁ꧧ迳돫寏䍰ꕮ疟년ꟹ䨊呀㐏蔈꒰녡꺻䦇凳迾堗现錀㐀㗽ꪊ돸鐓搫ꑨ䋐鈂的낈䄋鰊ꀧ뎧䋀㗂潁돾ꗳ叟玸䒏㓯㨟萾倉㓱筒霸ꎡ蘱㟳眃댃㳿跮㠳荨䋟㡣㕻隐껶㯱鰔粎鼿缂牼늉爃䘆䠸譸哿咡矁伌䟣㔞乜䜾韌烞㪗䌆凿䏢台괰獡坼㡳㸊ꬬ㷥㣄鐟蘐唞璅㟳逕ꈏꡟ搦萞句犂늑ꬦ䇛磀ꑐ䓞儾놄꧵耫翛꠭㱯珲㓼矃뀃阂蠳鯯가品鐝누놃뀕鿑厣歷獏熡㙿䩴각鏳翗受꘡㐿痴㔎ꠐ㐫垠毐鐿鑡㐂㟹넏丣揰䰘門門离㷴䫰關꾻㱧獠啝㥅㵷넏萛䎯蒸蚠厡㮊㑷냨㘛䐠歠擡搿㛏㫺㿹姴逐豇ꍮ品㖅鞁㨦ꇮ栛꫗ꍎ焟㩨㗸ꄌꟅ篳걯捾霂睾ꬁ耂痻鑯稝脟蹁叽䴂哿妬偈櫰即㨿䈹䔏凿碀尼䙘蓮黠㛸㗶널庇台木ꆾ㲽㐻厉伊蘠鮸搘䄫镀極귩磝㖓贄誅虯꽔睾㘖划늄屇䏐茣皀睁㢌䳹寘顀菏莿鏞뀷鲚ꫨ갡豳簎荀叠㝷㝱꛼騝眯㐠ꔏ㙀낿㮀䔏㷰鯰䰿捿閂瓽㷶ꇹ䀫俜毈䍀눡넽㦁㤅㗜箴尷勁厢稄䘊䃫ꀊ柧寯㙰熆㴺㚆㠎ꧤ获授鋀铁暈雿ꆺ鏳殳抏느礝椧ꄄ곺㰩ꡟ䱯摯鉁㞁㬎谍㭡㵘噗䰛踉㫀鳩ꌓ凁㰯꒧䁯哾烁㞋㗰그侸艠닂丿눼ꩾ눎ꯧ꒤䑗㢃璢䖊겏氹馒鳫鉈啠侅節㝰怋㷀鱁댞ꕂ鞼皎䘁ꬡ꾳䀸鯸搰㗟㠄ꩿ꫷䧫萘沧荐㑂㖷鸁蠉䶿ꠠ귈甞璜㽾䪎曜迬瑃哈蔏痞㟿㤉䄐䐒㠬员뎏疞烽㪄꧵㰕诜䭿攏늞㠁㘇ꏹ䏛矤岗鏐㙽祿㐄䓨龢翗䱨蕐鎢䄅㪈긂韣籇葷䎠鍠碽덤鸏괣䐟䮐㒃刀珐㮺黵氅ꁬ永揯阡댂꫹㿰舎䱐琸艭閤矑畴㰡氬荟ꏯ甎鎼甅跽蘈搅龟厞犓珟검골欂莑㪟䊞簐佚ꕼ녣㗣덀羬歇叒囡瘌ꩧ꜑羑毙䔿燣俀꤇鬃篿栫搿籀䔽㗞㞻㝯㷦꿪꾟鯞郎釀㐸ꃴ䣌鰮ꢣ孏뀮㒢欷驶騐橕靏䋶닮眜㫃낃䨍俜㑤㰠䑿疠祀ꦎ괃갳友琿鐡疁뉃㒎倀姼汔ꍨ鎎犿㨿꛻㓘㶲栨啯䔂鴢称憖㔓䏠螼厘斱㒜禀靾ꠣ龭睫䑘膮㕺很菠㐐눔栫嬨뎞뇢盽궋㐒䏎您孮尞䆛蹁醍꟞橽矴魶䘰鉧絾鰅ꀆ鹙澋摉槰鏣禽ꀝ㣰䐂頟厮珜鐷㑮鿼㧰鸠撛嬷鏾녢涺꯵霅濣䂣掸ꉆ唾ꮽ곴뇼䀙徤簙䌡㦁炁꜃儇鏮聓꫖慱㙝瑶ꎋꀇ갏㲛鰉凮瓛焽ꆂ黚鏹垃谟邭㔿漁ꣷꬁ䇗鐼㭗犟狢㜄㤂ꘅ䈉埤護䊮늁漺㠇䯫頪鮻㮏铯獿磀늁㬋㿺堰璗㑑呾꿊㡳㼈䰒葘䭸铏㐾꾁㡿妟䍰蒣鎏犎費羂굵䦎巴殐檨꓿뉢祂닼ꗿ귱ꦓ䲶ꗂ啾㐇颅㗰鰗鐏綿芟㢞玴㩸ꘚ蠡蠫篈搿鎿놻가다㩋鿌狷ꔀ놿돂누騥䇻䑬篷䕏鎜硁㫵鬒꿳䠓䲯ꉀ铽痼㮋㘂訸耋揠ꓟ錠璾㟾䤑䷶걜貇瑐嚀㘾눇넗Ꟊ吻㗉敯闄냅뇷䧻尺ꡤ掸䑲畡爂녻괈㷵㯨ꎨ䒏閁燀꽿㔋㸈鏠鑧吐鏁늽㛾㔈㿺䰔寐琏璁냀㝹㓺ꗒ倓豀뉰卸溴㡯눡ꗹ㠛毈卯뎀늿㔀忴䁒䁬籐㑰獡㛇鷿姼눲迃子蒲狾뎁㤀㤅ꗠ돓蔱䷐瓅浧㰂鷳贃獗닯揠ꩤ碿㝰ꓴ凑꒐摗㓒꼠眊餇䔖䰂䭃䮰摍銣涳㨄韖刣蝔ꏎ鎀匜湁㝷䬈訒ꏫ捘㒯刣爾꾇㼍砲塤摘占卜뎁뀆꿱㧩菬㮯鐁늾狀㑽䘀䧢耨閠䋤七湃꾆叭䨘簴哟镀嗀玁끼㜍䘞瀤鮈獿닿㔽㟺㔍ꠊ翛䱗ꔐ㐞玀꼄㔉俼蠼箏钟㕞球꽽꯶辫鯳䓟茟嗜㭾㰃怦䐻氘䱀铠鋟痾뎇髼闯炈䧧蔱参㛉㑾䯲ꁒ顗걟瓼덠璃㗺㫻㐆俄㕘䋣鐸軾䷝겁尓㡡笸ꕠ鉢귁䃸닰篩堔呐隀㐀䌀㩺瓢㟞齤揀枠鈁縀㩛刁双耔ꐈ䑐鄂熆㞏㰮牂俰㵰共㤁楂㹻頑帏㐰计疡睞뎄댃䇿㯼萜鱐鏱璾滁㔍䋳䷾栴겏䈞돠簃䈕䤅緞겋ꖏ描呡㜂㐃㨃㿾韼寧撏獀灂㜅꟰䨍蠼受ꌟ啞焂㟽㘄䟤菜氟덏匠玿굼㔄鿴鰃ꮸ叱土㫵㿹ꤰ譣簿呗瓰㑿瑁㑽䌅搎ꭨ寰䓞铠満ꍹ凬䇎鱍돈뎎門焀㬄껷专㾄筀啡琸懽䉓ꤎ嗭儠䴰䑠进㙱궒贀禣䐴䑯꯱卝䁀飛䃾熬硏烘锭橝뀷ꍿ곸꯯口萨ꗰ噿닊㾈航短䏴ꮟ啟盾纕뀕怐吆꣬굳笏珤燼닱꛲ꧡ厧鋯鑏놺檂㾅䣖瘰珿㠗ꗏ埞경㫸鄝懑ꌷ䬿䊡軞檻ꦃ㼄䯘鿈㒗哟㖀犿ꢃꠐ诳鏃字茀녾漀㲁䣾怚掰㒷疏癟㟺녺釾踍辋鉷䍯镝畁㲘队靥率揀ꔟ隿늀괅㓽귺纇䨨䀜熁뎼ꝸ䠋樖䟏ꗠ萯醠澿㤉㫻尠鞨撗蚽溙뀶譀꽶櫇迀㑲薂乻溽㟧恉栌蝴竏鍐瀪碁㦪㨌虨䐔꓏膓䡠碇該稪吁ꮰ鎅僎爝扽뎘尃樝羀㬿亰눿詄돿烸捲宧ꋑ䐭灩㶆Ꞃ䄩冲頰꯮掏껃㭼㑳㜒㐊ꍰꇇ鋂㘂潻㙼㟺谤㞿荗懂鋁揂㱡鰃䷿瞌琨蔐钣㒅ꗺ髨䟝厼讇爱놟燵㙿㸒訆毛㑿ꌱ酞渄ꗼ髤䗕꿤厘膡务㔺Ꞗ雔散鞛䍟䒀嘂㩇䆂꧶換吨䒎恋瑾湸꿴嫫蹔끈捄菁瘽귻ꪁ긗應宰䮧瑟䟥禃鸆墁墀灭ꂶ꘽䶣猴佴墭渞栄陇萯鍟㘄간弞縔끛谠鑬釤瑾는愕꿒ꡇ犧鐠酚汿䟱瘌辝篘ꋅ댁鐷꿃껯䘏㸰忈걘犿爾㿄뇷댊䈓还ꑏ唞甠焁㷳ꠇ倁䎤ꎨ䅍鬻㨐䄅䓱ꨎ怛豈獾댹㚼뉹괁頟灃咏萠狿댾㔈㧻阘濗描ꔯ珁㟃눂꘎堗䀰議铠㒀疂늁닳ꐁ簯蔀眰需澁댒돱鰍㟣㲡鏠劁㓽㒁㤈処蠄㪀눳栘瞼㞃䔒㨢霬几뎱叾焄㒆㴐鐄㠃ꭸ玐谠낇㓨蜳藜蚫돆锧劝䊄ꪂ닌艇徟璾茐釀睼놕踥䇓傄籝ꧠ㙘䒾䅾ꧯ駇걇萟㑌匿牺늠㛫銶鮯㜿剿㳠洱ꗽ訍毭䣇獸螜铢絸ꃵꨘ柙꿠㑦荞呤疵ꅿꬡ淏萜䱏ꍲ錜敱꫷꿮뇙䀳䴟艟创笄ꨌ닪堏珌㐐萱瓿냁냺ꠎ鏷萯꒏錐燀猽㛿㘃ꨘ恃钐萀덟濿㵾ꋲꧣ㟗咈钱剥瘙댇㣱㠖蠜鍧䎼瓟눻㯸䏮㧨怜玸烢덢㢃㰉䐂䠌꾼氁뇰陟㭀댒꟱䈥籈뎈꒯啾玚錪䟼礂㲰㖩䮱叚瘿㱞爕綯濽㵀甠鏢紼걿㴀嗠翄簷ꌲ㑜껅䠗뇽亟螘蹈闱峿䃃䋵槣痬硟㑁㝯넢螂덷塤鿨蓳叇桰稜㷾닮鼗ꯙ㞤㖰叏醧筺ꭶ㼧駤厨籿县瘞绂䅺㜛㗔ꡬꎇ䚽뉽盾㓶柛揔堤宀钟㚡瓽㰉꿷㗻呔겠键冡瑅늉䈄꿞瞫簨政鐾㐺㫶䤄騤氷䒀䔁圽㔄㨀긘䗷蒨㺀ꥻ돿㗺꿿䇰ꇢ䰳데㼰闂彭㘇䄅阂鿴虷鏾煸盁鳹㤠尒逐㲗匡錿绽넉鰛味ꐓ䰐䘲㒀㓆꿽怚ꁖ堫괘焲镝덽彷䃼돠玹鍈ꍔ逡璌㯸淸鸖韌毡拢嘆귄녾鄛䅽翔䋟䍟滛瞾㟣䓱鴢ꐻꆯ咟勜놽剸䠕渠籠꒘擲瘟댃㰉䰌ꠔ硛菿ꍠ辁洽䤊丙疢䝈㮐擭㗤㩆㫾넅ꑑ뀏䏷꒟呾瞼㔅꯱嗧揔吐㔏勁㕃놄㸋䗠尤鮘蒠唁甀㘆뀎韫琿汈㓏哃㨎㔧㟾ꇘ聟诟䓞錠㘃㧻㰄㿺瀴䎸䔡喽걽돲㤓搆倴꬘狇妆㲻껼嗸꟤染㯀ꍠ㓾덀躇凂뀪幚Ꙇ菿瓘挮鵿䗁䰬踴呧瘠鴼궀㢃鈌砑꡷㰟䚽뎤叻ꬆ萁뀞㰻呂勿㞣ꪀ㖏脒㷹뀼댝䑁滷㛉鋭㼜ꇊ肶鰏䉪玢爪㚁㓓谪怇䍙镠爛꿆㺀䓝谰돷猗ꏿ늜椽ꁣ勗鑌㯨䯹唿饠끈널꯼瞭ꏐ琏ꑿ啁㠄㒈䄑䠊倰ꐰ䒀疿獼㮃㬌䨐㿤鎨덐爽㓼㯾㤄闺䁇摸厠孡㱈돿귴尡䐤污焲円㖼ꭷꠅꧩ鏯䮷莀䨢㭺皂ꠅ鰉珟葠塎墕熰귥꣯䐭琼鑐揰啢뎂껾꓿淹㺷㟽䪞꾟㡿㲃䏺뀜鑇闏斱ꯚ氭㶈갎醋䖷宀䞁늠澼Ꚅ毩堟顗䐍꒞狂굼ꀁꌓ龭獫卧䊠炾ꢶ醂㜇跖䟼䏨咠加㢅곯뀭㰅篜笠捯长燀ꑩ軮鏫韣䏧㑿刞歅뇫穀疞朻㩇醏괠浺ꦋꓦ鿥䐚㲀花睾秂눋뀜蟕县宀䓏卞炆㱸ꐜ凋俜㒯ꎯ뉟灹Ꚍ鷪뀝珟䏈痟獿氇ꄀ駧怍耴孇䌞猀댆꤈䴓鈤籣局蔐卼蛶遟䜼韢㟿錗ꛯ俆㲴돹ꇳ煁ꀄ捗鐯僾灼㤁㿢湨䯿㣿餿铠萀勵仚笎辬讪䅯珁㽺䃴鋽㒣氤淼甿㰹睼諵䌅璢간囯ꊏꏽ㳉䳼壿ꀀ꿱歟㓤喅㨐䅮遲易沈䰧莯㙙瓾㸌鈖繫璳㲆ꊑ㖞꤂㔈㴀뇤迋捠䊿泻町ꧢ綡离㡌成甼誤ꎅ蜑㷃鉈鑻ꯖ勏㛟㪇껿䌌討埣茘抐無㭂꬇㠎꧄鱓䎰䕿僀溅䅿䟤ꨴ韛瑀蕐哠ꎍ辉鄚㘻䱈谐圀㰃䨾뎍凶ꏦ尃譠闀냢鴃鹢㞱꿑鍻鱘䈝雟腂鼎騷凗礢鐠玠焢㙄㡶釛已㫰馱䑩耺涶飈鬊䖍瞨犯瓐込狺㤅ꨘ妓璏䊸昋璀瞧㑹㻒ꨤ侯搠啰瑠疆㳹鼧䰡汀㲟ꚟ颛㪾䅥댊醕倛誰ꔠ焹玂ꇯ㛻ꖼ瞢搖鉍倿㘺뇰댄䇫專籇鏐牞㚃䯻돫㱍鿭덈菿銢㠻ꟺ뇬눫栣諁㓠厂疼㦇㛻姢瀸䏘ꌁ嘝璁㢈ꐐ栗걀䰟덀뉡眿끼㴌䀢꠨籧掐郠㔼곴䰢䘔ꐬ捧ꏲ熝ꔆ㬉䈆㠆簈呷䓟凞뎾䣸僽䧊怄䱨䇲啢疠ꠜ㐅瘚菳䍸销㗽㚃꯸頄堩㯠㲦轚넩爟㡱吏ꐂ鐇덷旎瑂珹귻俶鸊澨㮘鉁鋁꾁걾곝ꇻ罧櫟䁐丁덂鿮㴆徜ꀤꋇ꒑渾狺꡼䋧䆬鞨䱿甏实睻噼㧾蠔螜筏ꌑ㒽玺Ᵹꃼ觙矧ꐟ䎮놀煼껵韮㐟梔걇掮㛟㞼뇯ꇱꇏ殇鮰摿啟牁꿻괐吙琌琠䍰销낃녷㟹凪ꏴ掟䑰댿盾뇽뇶ꠗ簇ꏿꔏ啾㙺꤁닯琅翛䍿钁剽㚼䣮㤏㸌鐀ꑯ甀县㒂䁿蠜迁鿰鯗䋐㝝녂ꂆ㜉垜罜䒮㒰㓀珂㗾귺怃尤㯸餱㦤戀争ꉿ嗟衄㭩膂闂㑁㟷鏶鯵䒫莯硠劙罃㛙想䗊뀤뎟꒠㕝熃덧ꫨ埻翘琿鋑夾뇄䫽눬꧵遈氧㝞勣赇눎㸖䀞袬䱷呾偢㥿㿿鬁ꏽ吗䱨䏿闿뇿뎅ꠉ詍猤掅悟侞㗃㠅ꈂ꟧毳㯈ꖱ鐞㠁㩼䐁䀊氜掐匰㖾畄뀁냱ꏳ含籐ꐠ厾㔽돺㤄凮琨ꯀ獐㔠㖁㹻䨏闒䀧鐰挽噞닿㲃닋七珄㰀呀喞煾돼牗䱏㐴䮸䎐㕢㨈㦒㓠䰢ꀬ摗ꍿ唞냾꺇꯶㘅뀴䪛ꊸ歡瓓㻭磶꟎毳䰆鏲呖洓㒀ꏚ鸱灋昰撟菣낾挀鸌䶭뀵劇㚒梿畾䒆铛痙歠汷䍲皺꼓끻卪㐔貘叆稯闸꧂㗪䄈㿂鏸鐈瘠㐠㩆돻ꄊ䐱龼㒰呿犢㤅䛶돳鯣琻陡蚟㟼㟅ꡳ䔣毒㠘鱰刁㕀뀽㬄ꧮ㷿㡀鱸莰刾猂㜂ꧮꇧ每㲀鋀嘢㡾㚁㧰㯸鰬璗鏀뉁甂㠎ꄝ䘅葬㮑占灢射꿹銄꿣环琟䔐㖡뎽낃跽悓諀尅匿钀活烷惿䏠䁈㧰柎銝砀㯾㐋㯖辈鏺ꃽ鼟꘹눓次껾㜪欧䋽亟㘈㫵ꐃ㡕推贈敂賂滋鰃ꤻ谏贫ꏠ唀閃檿곾鋺䯑齔殷冰盺汿买ꫭ疅籌拯環讝畽鰕뇥ꠣ堯䴰苒넁珃껾䤍귺诧鐇锰㑞眃㩼뀀埙蛘邵唐矂䆾㮐㰌恎讴ꔁ厎發돂너ꛭ透㑇萀䋰㘞熂급㣶䐂揠ꮸ摐鈞礁㫽꿭㨉篴菿ꐰ嗁百ꒃꠐ㮫台갠呠燤㚎㑽鏠冟籌㮿蒿甠㗃꼆䈊淸肺늏䕏瘿紹㠂靴꒹鿊粮拠㕥犁㣹ꫮ䗽蠁爁炮係鬁䑫곁篵銏櫵꼏猅ꪴ냫닮㟏宭ꍰ㢔勅軽㚄别ꘈ耿尃痁꽤纼䔢䈐䨚栘㓠鎝吿넂蛧㴝厢氺넧葈趽灬ꇷ䧳釨䡏咈ꢽ壜湉䠍搓摒還㴉ꚲ窡砉䒕䐗뉒彄馈撊댤鯁㶅䯮矮鱣紕珝畛㜂㺋㧿叔䠀䍠ꑱ㘁꺽㸇꧶忿뀼瑷爟㐝猼㔃㔃懚毘㰀㑑熂着㘆ꡆ象蓘粈玱눁瀼ꋶ輆ꏵ怚ꍐ献鋡爁ꨄ㤖눮銖㰑撸燡놹䧶鰛箶㜬诀㐰靺뀻㻶꟮娥䠼汘䞛䒐鴄驣䓊鎈湞䑗僲硂ꁼ鬉盶㗹恨㐩耏㔽ꪾ굳ꘁ嵿原䯟摀幹渂啯䌗濘瓘䍇䒱銝꽅養雴吏桯谾镮猂㓃넋䧁偌껤货偎ꫛ㘹굡霝鹓轳岠䘟釢꽆䑾叼ꩆ鐃錽㒬嗊ꌉꁯ与䇘ꀴ讷琡㙞㧌㪆꟬ꏗ䠏鯈㕎院牁덴䔐鐨葛䰨䌟厾긾㰃ꌀ㧙葠毗ꔯ爠畼㾄䘍돦谻䱸ꡯ璽眎鶪逕崃꺺돗珎雿穅ꬅ䄋뀖䀿啠抁镂瞅㜕ꇼ匿ꞿ崈ꋁ瘻獀㑷䗮頚江䒐㜱嗾盅꫓䭛ꑼ㼋鱂蔿㙠㙉㨉䣊氊鲓덶厀烣瘸鎿꼆搽篟걨剴寽櫐澁䅓珮颼摪梀片䌷㻮䲼ꕪ芇釨鳐鏇纀倇島韾䱜ꑁ鎂濢炁䔋鿼뀳呃鯈葞醣㥃䋹頗搷讠歇疏漿玃馁ꋮ駙ꮛ搏ꖿ劼燁강㧯萎ꠧ갇䎟牢砀㸄ꬋ㸡栴玐獏呢疇㓸鸉돭鎷꒠䎐㚞㠼괅䃵遚簟镑鉍㑺玻ꬆ㯬㘬簰䮪掰啞㜼ꭿꔗ䠛俰獚铐㑂놀ꖁ铩谅坨泞挱溿㶼검닳騝䐿䯰捿廥欿璁绎幊㞝侎鑒鑢깊䷴ꃿ鰭邛ꭰꗟ瑡댷忻䫧騐나殈硓鈀秾㐉哴嘒鿜곷搠威걃㷹黲清㰇呟ꎐ鏸硃ꖈ눩垿炏㱸噼陀뉰꾒導嘂㢄鯗댒騿瘹낉䤑俒䒌댯烁爄甩꤁닺怉聼诗吞獞煀긍㨊䀈各㐈铡喞濄㖃㯶ꠂ忻篐㑀댁瘁닾ꗾ급叿㱐蔑㑿瀾㩹㤈同珀㳈ꌰ獝㛀㧶ꌀ㘭鰈㳶呰厾덽꾆㟾ꗬ搟閧ꐍ骄㦃㮂ꋱ㗷뀤兟䖀坟格㰄꤀䀕俼厀錁畁㢾뀳嚽悊㣀骀盳吃넃ꠄ䨮戴ꠌ䎱撀嘁膂㜂蜺꠨낏鯻攐鎄炀㓷鏰榵꯼鬿ꓐ癡댁㫾닷痙菔뎏㑐躠硁㙹닜舟䌗䑀凐現縼䪈㛿ꩠ堋鍩噰닟누䁺㿛爸尯ꊨ鈟甀꣄㴇䯴鯘連汗卍닂눼㨁ꗮ俧簜玏㐏剢㜾㞄ꨁꇹ寣㱘叐㖢㟄낆䋹䐌俸䱨ꓐ鑠눿껹㣺䨞䀀莨덑刜㡸꺃ꌍ돽揧月鋲玾獽㤂㯰ꏺꐧ돷ꙏ钝眑㨄ꠄ螿毛抡ꖾ眠뎻㳶䀄㠀柬厐玠珀相䡵尌或끗ꑎ谟涗돃㕪黩驋揧汀鑰닽淾㾒꤆剑꿤咇㒑酃댁鑼ꨉ嗧㮷简ꅾ釀ꕹꭻ謁鸅菻启厐勠뉁댎닡㨙菘葏뉐遢ꦁ㲐㗳鈜珳又唠喟꿄㢈䫦鸘㐛魘菀咀㖺㥯㘃姜꿌殷钱닾甀㢅긕귯ꐫ箯䍐㕟㐀꿿㰈鿸搋節뎟卿疾넄꯿㠕揔㰠鐠啠㙁㗻곿㨅古돀鈞玟㙂㠂㬓剀蠄歇燣鏁덀돼긇뀏寿籐聰㖡녋㪆대樥搼㨐䌡㗽牃궉㗿ꠎ诿華葏㐠嘇臻덳燯牏䨠潮䦳㒲酨圥巀硓䊿償厉燀갗ꠉ爗籘摏喁늂濟嘂鴲䏥裡诩䕒噅疃㭴霍뇵黳櫾侯盼玄㣳爃侪珘㐠捁趃넹ꨉ돛渭ꡇ䪀珏琝瀿㚅㯺㧪琘歟닾财ꂈꎉ圅湞뀛㓸독眃㩴냹䃭邘꠳㐧댱畝녻㩶넑䈩ꡐ籯搐钡甾꿾ꠋ䠙꯰受䏿돂珼돹㸄㯴气哟䎯雭뉎ꮖ뇼釫篛䲏꭛间늻껼돹逗羻䱸斀埗禃뇎䈄闶偛䔀逡䵗淾뀄儋㠂濘ꍰ铯靝㰻欑ꄷ돻ꌖꓫ阧䎠燆㘙㠏鯺粻鑏狢訢㝻넇ꘐ눹瓑铁䬔皁㬍뇷겶趛猳ꦮ酮甛㑻䅵鴕ꨙ砤呸艠㓡竅婯䈣繪㮼㱘ꉞ厾爳㯾圷栀鿬㰏댡壝긷颋䇴㾊鐤ꏝ逞畡㤁ꓽ哬揊龔沠ꏞ阿뇁뇵䗺濨徫谧钯都碻겄韫嗽谨茧䎿邝漻㠌갓懧忤鍐斑늢㓆㪍䬖忤䎔殿钂鏢놄喌㷽訶篗ꒈ曰㾁溃㠅㓴䧤ꟸ䱧铟爣洽䇫㠖䐒迴気攟要㸽㸍緼鰇忟㰠뉠儢눸䋴馳鸳滏府ꛏ勽潭굷菮篽㛯瑯ꍰ넼㢅㸒ꠚꏥ硳㲧ꏯ釾漼ꃳ蜐訥䮆㶟疯㖝검㣼Ꜫ熥ꃻ䈷ꉯ趡磺窆깒눉鰽겇ꏄ猁讒㠋댧䰁鿌琾钎叼瘃ꓷ耐濛廿氷蒜䲽ꁾ㡵眨矌碈ꬮ醮ꯄ댾갅ꃠ鶵䬪䌐疎凡귆꽹㷥䷖鮐㱿艁猂뎁䍺闤應鰐獘荑㑼㫂꛽㨔꧚箿屨뇮鑼歹ꝟ䟋耀撀犱녢㢽㭄䀌㣥闤菷粷꒐倿貫諴ꏡ긛䭿琟喀꭛爪Ꚕ駙㕟翨泘䊯璾㽀㾈锍꾻篮늼阧뉉꒱䰏鰠㟗徍寂钛疄紻돿ꏿ种ꏘ䒈咣磄矃玃㣯毈龱劗刅咡怈㖅瓹臹讛筿缯镡揷걺귟ꐗ꟏籶䉐醜淁닡ꋷ熹顴㑗擂垤盃㠙愉带꒐鏷摑瑿爆ꝸ躸㪱迈屿鑯瑠꨽돷돒䨓羘덶攞㗾㒾넉㸒䗲古蒈獟뉟熽㕽㨒㐔篤玏捯痢냽㞂꧷闝耓揧䌯㖣㶇㶃긠丏萸댏匽叾焴㜂ꨓ鯱ꐏ䎏㔐댠㛃곰僩闚揃ꐷ搞泃娉䖗䜀䀸砯䏏璑占睄ꝿ竻組䪓頏婼姠꧊䢒ꔴ깕実ꪰ㖿皾낃䰃꘯緑ꎋ巷搮寽갋㸎㼴ꠦ裛덠颲鉙㖋㘂ꔸ깛螋呾䅑痛굅꺁僯踗鿃ꮂꏀ轠그껱ꣲ鶧䮞葙㗀鑚ꦈ䒊仢扜䯯扙瑑兾搇㹶椝牎径닩卑鍡燃꯺魀ꏗ灻筯늑睜㠄㮆㧷㐈갠控鉁넿덆㳸䯵刌案糧鍰铞瑼ꭻ䌒ꀊ螛孯뎁鞟疿㘂䐤緰莧걧䎯燇ꚿ꼜䄇䧔䀌泐䊏熠焄卭髨觟迯䭘䇰伝ꨃ䃵褐ꐁ䭻댘䑿儠烿䊋䄁갶㮧錇䎣皹祫倌ꛝ濏囼㪉꘎門敄㨆꫻瀓厝萸꽞剾鑹권금鐓瑏瑉瑰鉦㐁财㓼亄氓涷荠镀玌ꪄ䈧긪箣寏놤稠獙億䴾ꗼ哐抰㔀錚殈䀁䇋䠐瑗獨ꘑ猛橄㥻漏㞃㮟籡䁂韃㘁껷竳矍澤詉䒯吞㚄㮃㻰凰堜돠䐯㖂㠄㣾㼃鏸逋䎏铀鐁燁㐅䀂嗺ꠘ㱷咀唀낁ꦋ꯼頫进浟㔾儾滃鷲꤄韡䟯箨珰畟皾錌㿏䧦ꀃ萟㒯㘽䮾坽㓞駘汷履璠锁猾㢁䃧徦娇鮷骿衃疶䬨ꟃ㯑碄泈ꐋ喝ꗿ腹䟳䧪頴鰨郀뇢뀁鳣㼈㵾篼ꎏ挎叿덈㔀ꈛ刃怄葈唯碂㛂㜀壷뇨㽻ꯉ錋唣놸꾔괁ꑃꡇ膠璎単ꍺꥹ귔凫㮟ꈇꇮ넸ꦾꞀ囵殔鿣㐘荣痽穊㶋觹䖿건㲇鎱爿㢄㠃䇶㷞䡈厨咠闿냻㰅ꏽ逍砧鯠苠돡㖁㯼ꬒꠉ含ꯘ萐阞歽㟷㰠䈼箼讟厰嚄涉ꝱ䓚叾耴鰗ꓠ县㔼䐇냱偙怤鐐斟㗁瘏㓍瑗ꈡ石屿匲눡瑁㛼닼逅嗣겮䕰㕤皰Ꙩ䈉禱蝔稏钱邧玼㮍㯘䰬氐䴏鑒祷爿䯫㐙嗄㳗峠曎骟㚰㫿돤縝獯鐇揝㒝皬㖈鏉㐏ꐈ䑶닯链牂꽬㘆頤頓곇鑑鎡㓀ꬅꟸ꿩換每犰銡砶ꗴ㼥뀺螏蔗㑲㐆犐ꟴꀪ蠭倇尙揲创뉀㒈꿺䯻迌毿哯唁煽㖈ꘐ鐓簫菟狰琁瑿괂꜋꿭蟿䑟錿㖞대걲雡旻䯰瑠ꍰ獻焽䛽껽嗿琼䰇猀璠砽㒂訐菡塣鑞蔏皠꾵걷돫鿆㱇ꓰ蓰鐡㜼㦆㨐觨琇䱐감ꛀ䐪哫鷚緡㿌抹琒亄냾괗䗭戢炏䜨务馠궼䧽迧栭䜷厏䑝初㔾긊樂㡑㠘賞䐠囗癆髝鈒妧萣洞锽郧낿䒟鯺撽寘䷿䉁鄜ꤶꭷ闹㐇頜指抠加㚹뉽跣燯砿ꔟꆕ煟ꚸ꜃감渋蠗鮿뉭囝渿㴂긘娉吼豘萀冢砃㹿㐑鰔硣學䊰嚽뇃댉꟫尧ꁘ㑧萯㘂㙽뇷꯶琕葟揶甐瓢浽ꨉ䐀貯启鲠钐啽煆㯸꛶琗鿨獆攀琀껳㘍ꄝ굕荼갆끼㖽狄㱶ꀘ駏揧ꟿ啡圳庵ꪱ녫꧍睜䯐㐞嘞돻ꮕ䈙淒ꏯ鯠덕鉢㒃갆䰊ꑀꞏ괠葰㥃稀넇냸釕䐧鬘茐溝냅铳㼓珘萋厗䌮嵠댹媅돣矿潩䑀䁦獂矽㢂넌闥韯孷揟釽渂돹ꫫ눫㱗ꏏ䟏㘀㛾㢂㰍釨鎗率摡儃熁긃ꘃ䐛䰸池萿咠녽㣾댁㘟琼叏咯钡댂㮁뀃㷿頀䎏돿呞㛼겅䃲舘矫㱏㐏吞꿅㔃㧵杀ꯨ㑟ꑿ눾砽궄꯱꠯衃늟ꔝ㖾괂㑺儉昌䞐箘捀硜뇂㖂ꔄ鷿鎓鑠꿠榻呄䉎若ꇄ渦鯟庑霛淀䁫돫氁龻䒯댐辔羻ꅩ攕駈矻鱘鎾㞙猱僺ꃅ揹受糠甬犠碵ꑾꛣ戁ꠗꭏ韍珝㐐㩽菧㸛谔ꯦ舿痗洺㥶꛼䘳殜诈钝俾덂㹵雦矿环茿觿痄潌驴賭膣挧㮿胐函ꅶ갋갌㗳鏈㰇剿剣溂궆긇少濌ꏯ댎瀛㑃㒁䯾䘎珨㮐钐玀畁꡾頕姍꒴钗ꌱ镾㨆㩳ꣽꮯ걊瑧锎鋠爿㜅㴉跴늟鬱熌逼燸鑻䧥楜陣泶돀仙灍㠈ꋷ釳㰷䎨黡꺸癣㕯꫊昡䱫撾鏒僡ꔅ꿺俢䯞翗菑ꏂ눼犂ꆁ귺緹魪尟ꇽ㔀꾇㑹两退ꐄ谀萢疠㐑㦅ꔼ끇郳豷꛰輀㔾ꪔ鋵㺝鰤淿ꎑ㟽관넇䯟㗸塘菀㑑癿爂댆㛿昜翐䌨뀎韀낆ꖄ崎横鱀䑟曭办羄㙻㓼䨈逬葇钰錡㔼㚇䃳䷶氀鮸䒟匠疿㜀귽䷽台掠蓏厞닁뇾㻴㗴偀䏹㑡瓣眀ꆇ锒硙踇汷瓯㔞瞁꺀㻲鸘吓㐿㐠办㐀㥻䃺㸲ꏨ괯势㠁瓾㙼괆倁濼璈䗯麗管藯懯䧜㠙瑗㒿㖅뎇꙳昑鰸耫叆搟늂㥴叻䷙导鯈萠雰卽㼵ꮋ車㰘頨猧꜠噢睻㻴䐐꧀俗돐ꐟ녘끻ꨏꠓ槛螳ꐈ莭县泶㮂돟눿ꟿ殯唐獢牂금㟾뇼겏鰷䉎늡牊놇㻹恊願꫷獾冟磼눅꜇䈍䁐咀葑뇀燿ꪂ곭꟭돯ꍯꑀ县炂껼껶巷珴ꏈ䍀㗂畿㟶䐍樘埴瑘蕁囥獄뎅ꌉ鿍万䣱䓐呁猃늈ꟼ㘩뎴锯䖟㜠瑃뇿黴㐗瑠醸㔞癦淽㘍㻵鯨ꡓ屗㒱㣥ꭃ곘夒犠댨䰈便㥲猊ꮅ䇞頠圯樀溾덿㒀놁ꓨ䘏耄㯍䔐皱㐿꫕ꔁ螧㯬䅰鑴譠㐆菱꣮熻佺鯈ꍚ遁댶냷䫾射賌䯨䛀铁犁㷖嘱踹䙠䳉䝫裆砉䃠帛萻蜈敨遒냈噅㨇鐠含갈諑韔㫾꯹㫞꡿丛萀鱏ꌰ爞猽㦂䛴倞鏸萇䐰㓠덾㛺꧱꯿瞿㰯拰狾矃㔈ꣲꈃ貫叇捐豛㓌㼀䗮氺瀯憮㔎牢狼㱼㸄叨倨䱀蕠甅㖉㤄鬍碷䵌䐩煼뉢睂㪜꼇꧹汃毈䌀늁覿漜篰瑺紪蘝炂깼㤅㝟堃㯶䯼鳀铭玟涀㲤鏯墑鏐緶ꎲ蹂灄踎괟菣ꂆ㨧㗠䭾猼덼闹駡걗鰖ꚿ㑟곉㞏䃥防篛琧䈰㐃榁㲠ꘚ寯ꐘ屟鑯㕂㙿꽷ꓼꧯ菧䯷珯㯁皀㑦㸑㟖尤蒐䚐濿㜾ꘂ䬓뀜気鯟㐿뇿냁눁귻阍뎿ꏗ鎟錾狃㓾䗼㯤ꠐ珯㓰錿烀㭼䏶긞鱃䎗徎䶝熷㯷㗾谴桀궐䏇狾뎾뉽䌀刄ꟴ䰯끠㥁걊㪅㣽逼㰈誇ꔟ㓿爉䣺ꔌ㷯柠萘玀坞궾䆐鐕㤃귏鹦酏雝猻㽬鿮ꗽ㮧琁燝卢秺㽲䏰悐鿄総ꄡ鈼ꚿꏿꗳꀵ頏氶犯㗽泸㚔雃䀷ꍀ髧냑仟것ꙸ烻熀鯃㨇鉿놞㗹騂铴鈍䞧誘ꆠ㢟暷颀뇲膝鏻毟ꋡ鉝磽㳻韩ꇋ睗刞鉐湀揃깸蛴垙矘區ꉯ啡犿ꣻ䬍縈㰯孠匠坞궅ꅾ䏺戄耘筈䖱傽満냳䰗㘞衰㑿蕐顡熂굷帉証瞻匸勰圈獻갂鸛减珠莨녡磢汴눙駵韏珏䲠덼㐴瀻陳ꓹ柣頠钘㓰녝沺㭫겾丆韗扠邐开蜌㰁霏緧摸攰ꐮ厤笉꣼㳡鯔濩珗䎱癠ꅇ㡻谖叛萤ꏾ䓐돾练㶑䳽帶蠨薱鑎㲂灂䢃ꨅ邟墔掯㗱닠綌㛿ꃺ濵埼每茰甠뇻껽곣蠝搣꬯ꒁ돝ꂻ䅵㠼稜簏貇䍏녁근ꦎ㤎称돇ꍏ늞釂㛺㲀鴋䟓鏬䱠璡煝獀㶋ꜜ㸭領莗뎟錁珃뇻ꋱ凱걌讗蓀獡毄㖅䄉婐瑴掰냞踯㔃㿽㐉䨌诀䲿咑긡涊꧴ꠙꠛꑳ宯ꗾꦜ㠁㘓ꇹ跱瀳꒯䑠盁녽冇易䔃ꌈ抬戣趿꘲군拄瘗䱃山㓐凢瘼ꢇ脦㸄ꝴ挒煿濫ꦼ䊗㘁鷰ꁃ媎ꑟ㔚畸눁ꓒ快䭼䵐攓㷟㟏崉넷燕豘葟愡녡눂㔅輍䀮忤䐁摽냀꽾䣲껙踹堟닸珮甙꼼꛶蛳䩭耠ꮧ唞犹缀㱼倔致蟿꒟ꎞ醢熽㭴䄆嗦堄區䔱癿渻눁䧺鯾控箧珑劀㜅ꨄ䄅诖瞧揇扑狡稳㕳곘뀃翘穲銑䚚疲㩴꜈꯯ꞻ珧蔰磝焪㔐㶚눘韃氰㒐鷂殁ꜚ淿뀀龯莇㑟덿㖿늇簲뉗㟝卑ꊂ嘢鼐뎇㼌㷤吘㱟珏鎀筄㼀漇䏑堌窰莀琂犽螊㯦䗒捯鯐葎濠箿끻旻鸈珳䱈嘮㓿㺵㛼磚꧴卻䑙뇯霡擀㖂猁减许氏ꑞ烞爃㝺ꟻ䠗鏔ꍿ咯鋡珽䙹擿銠ꀗ䯗鑞珠甿끿댈꿹㠿㯐ꏐ㖀瘀귻꯷ꨑ蟷㑇鏐甁㖽굹ꨎ㸣氰鎠叀唠矂꾀㤅ꇾ韛县玿玝㗾㕼訅꯳桋ꑘ畟㛻芝㩺근䗻蟌鑷吠瑿㐿눒㟧㸌䠠㰀瑠浞꺃㤓돼跗㿴宐菠珁畃㑭꤇暟䱬䏖杸ꉤ뎓귊匎䦪堏哸膀閁냅냥ꪺ꨿犮蘰䉎瞣ꭆ넌藫䏝鲟珘褯冦㜻㸄鸇柩暈댯庮痂隀䀀䃨乷鏸䱹咰껠뎺鲊䧠凮蠣㬰鐑瓺汾䛶㳨鈆鿻䊀㒿꽹桂飾觴繋诘厷䏌뎢곸굷铲知翟菗銰烟疾겆䷸ꠔ籗鲘꒯兾㧅㱴ꐒꧫ寃吸喑圡꺂㲀鷲刃辤籷ꐿ哞牼ꔁꃧ枫範蔈䐿鐀繀㶚鰕㸝㡠㲰䑯뇽꼾䣗韴侓厀呀鎍犂朽㽊錂淛苯卷擏劀渿㞃餃꥙伋厽ꂋ浄烏닸曠衄廻秈䆍兌煱꤇㤀䇸鍀咆鈳獜琊㚈囹请壃咨㒑矣㿿䆂弌㞼恜吰蔃꺜㜓귽㐽翌㡬黀协犡泴㽻눑䨙篰㒷䇰傟㦶꯿㧾䯔谀ꭷ琿偡냾ꗻ壪譿簘鐈䉀碣㚂굻㠕㿰鏈ꑿ덞鋾熃㶋㷮鐜堛䍇镯劢禽㫸㬗뀢总菸啀锠渃ꮃ㰊騎顋宠狿霁灻긂ꀋ搡鏃趈蕂㖿ꊅ黕곱䇩葄菘ꍰ뉀琿璆괱箙䀏鐧搿뎀䰹蔀䏚矎揟궦蒠㙝熁괊韺巡吸觯䷝聚参ꢄ㟞㗼䏴劀鎾꼄㠄鸎㲽旾䡨驩㞡刃竂ꈆ㧦琐䱓ꉍ友滖㬴镻鷽牛䐛貗䎌禞槻㹹돓叛鯟ꯏ偑뉾昄㰌㐑巔蒐닰揀鑡㒾㪎䐃꯼诛欶䈀鞿瀰鳽練臉韨欐䁾煿書ꍶ껿懓古艷苝因뎹ꥷ㐝蠶ꠏ賐ꔎ뇝㗆ꭸ髭阳簧谨閑鑁껃䆆鬎䯡䡠箇斱皝殹㚋紊喭鱫ꓘ啎蹡ꏂ꣬鬭査硄尿损允溽ꗵ嘕枴㴯挐ꏾ댛㷇긛䪗ꐴ进㱏掀㘟濄금꧰君甌䕛눿轿綎侏ꨐ㩇肙橰垰咥㦁㘗藭ꐡ倿紷蓟祂㠊䍰ꈏ䶩決㪐㓺䪾㞪ꒁ槗ꀢ宯钊ꆠ嘃碿㺉旼䗠鿴劉枱熝流齴ꓳꈱꑋ絞锂㝞㬂㱹䄃懌ꐼ䒯茏厁㝾ꬁ뇬羽ꁄ湸㗡厜礴㢈鷺瘗箣简艱㘀㑅㑵䠋ꠚ鿧蒟咐咠㣀뀊괁忥꾰鲷㕎犁㖃ꥼꔃ䰥ꯜ岗畠㐾畽㴂藺騇恷莠揰뉿礊䎓대駨鿓萧䕟铢㖺끺锅渳箛ꮏꑟ玁눸䫽裻䂗桗鍀荿鋝㤁귿꣹駍ꮳ蠘㥳뉧憅ꮟ귞嶗峨设ꐛ紿恬䖄進㓙ꑌ䇏瑒ꨀ沌ꟽ꨼珫氷咧琥噂괕낏㼤蹼呛嵙匟轥鱿꼁䐆喃柗逗莮䝼犷芈䐋訜硫錈㙰鈂㸾뀁㤲忘羸䒧舰凁㓾뎀䇯鯪䱀樶㝭粂㾺㚀꟫䇕ꭩꭈ擏瑁犂꺇㼑ꏜ瀋ꐰ勯㖁矀뇷㷽근迷殈鍿阽現댊곷埫㾤鏠擏錞㛂㚃㰐䨀瑰㮨ꎠ瓞㪰岕恉鳆忋돧镮뇽瓂㠊拿臆歛勹돐㗀ꘇ꭯妣蓿欜㒀玡熄㓿낉꯺揗돬䎏鑘盃ꃺ鸱鄨姩谔㓗꙯鏾鸯㲈꓾㟽꿀鰏鈑锝ꪈꮄ頾㘷僤没陠鏣䫀넡叿㘄鐠갰哀煞痆ꩦ䌃辈ꠧ䋇蓁顀꿁䢂阷调䰌尷ꉣ爞㗿㓷韴㧻枬钀獞鄂뇄덳꯸돫蜯㕘蚑珜㝃㝵䳽柆ꀌ譐䒠煁녆㫺꿺䗟呈呈葟늿煿걸ꓻ闟濻㮈䔿㔿琼㡷㗿司顀箇㓟劂畼㪇ꌔ下履泘响璀濄㙷䏶偊吸㱨ꑐ㕀焽낆㸌ꇺ䏴ꭘ哎鋁況㞘餖阃鰦叇匁厁㟀㕽䋳䇼栈瑐峮㝄䮃鎦成鹇㢠窠ꕠ铤瓄鬃弫搊澐ꪀ䋏㒋曂놗꟭㧵㿬㑸늱載덇貧䈠䯨鐸婿扟珂炆곿鼫ꈟ逧沘鏲啃㳠㔅儀䘮澐珡挠霨稾궉㨊淪塘ꏨ持鋤禹관㤍緜聄踇黐瓕겳ꊋ㣺揨䢐屇獲㖠㬉괅㸔韮篫ꏨ䌯뎟낻㔅꬇嗵돈屷蕟燞㟄㟹돵꧗鞳䐿㑐뉞磂꼆勲萘籃卷忐铟棂㖎夹領䮌豨鐟璝꽀㟼㸏䏢ꤜ啅ꍖ獠眃䈊ꈅ鰱葓ꎗ甏騧畵곹곻倫濘鐯㯰髲놶鳖㰞耘辇謦ꎀ껂滈䠑䜆㸄召蔨摢麠꽅崅䇫ꗼ嬰㫰熌堂ꬫ䤃꓅诳澈摠닳嘄㖎㙻䇽鯂汷ꮿꏯ借㩾㭸䰄涖射斠ꕄ㾞焾㩻긝姽堌甠대㗠㬀댅㛺ꈀ恟摏䉮帧㧀䃦䇋導篓岧唠嗁犃ꭿ㓲逢箷汏華釁㚁댈㛽頤ꏇ뎯瓀囂댂㡾ꋺ倇摌呐닟釡濾눃㣼꟬毣䮶锜뉱녂놀䯻㷘鎽葃萠癡㞼㜆㤁㟴菰괍ꂞ狛禃㤂䇥꧶㭬鍱昰郿綺돻㯹귢蠗瑏蓐踈鑾ꥺ炶㨖偙끧䄼焁煅鐁䟫巪蟴摷䌑郠깮㚆돖䯡輴呈瞍鋡䥭㜛箴갨꾣ꬰ䕿냞浽㱼ꃵ榹砠ꐷ珁箛濄㴃㯵꯸砃箨錌軿犩㟿䬁凾鱄㐿掑顀畃㨏姽ꠞ賋鎿喍㥟꼝ꇾ鸁㰱菔吀启㕾㮾뀃㯯돞堟籐葰鑟끃㭽꘏丗瀌簠璠功睃뉸䐉䨎砌鐘搐㑾獀㘈댇姻簰擏敟潣뎁뎇ꐉꨋ萋㯼뎁嗀㑿겅긄嗹逄䎿嘢놾礂닻뇿ꀋ匷댙눏哙㠹뎄ꘊ叱䑀뎨獞礽能ꖑ枫㪹근宀꒻鏁뀺㟼刘㟲応ꋏ掯匤㞇ꧬ堓뇤吳돨닰泛嬽迳搌濵鯿㩟獠儢濉骀꼕鐓宻鮘釱글냆䪅꣪䯡䭐掸芐疠㑄ꨇ㸁韆ꞻ搏鍀犜꫼㕲鈂꧉㐓㫘忟因耋꫹駵ꏃ菧䬯ꐿ邟깹꡵䬍䀆尤箇搰煂㔿금㧰后갠汏蓿疂㗃꿷鿫尛場请攞咽獿낄㿹㯼瞰ꮿ鍑뀜碽㟵긟吩寤粈荓雂漄ꨊ䘉堈篴诸瞝瀟㖈ꙸ阂栕屼謟䏙吃괂㬀눎䨣耼殨㑯늿掷瓝堒䏕伝苪啮뎞濈긏軛迥ꁀ毯葿盢緾돫忶鷊䟗鎁钑鏀琄䫬㔖觮ꏈ咧뉯矾牀놇䗮㠊齐莐䈐댢犺㜃锩騉䐯笿蔐畝篂ꥦ䛽㗞永萏鍯鎢璃돷ꔓ㸑召㓨鍰䶢㒀꺉꛿嘹갔ꑏ琯圜皹㫿괄ꀓ꟫莯瑰鎿㛃괁㘈䨊㯨篨鑐錁녽㬈㣲頌毻㰨叐琿着긆ꘆ㗱砌㰷镁痞놃㪁䌂鷦ꏣ爟艸뎾늀뇻괃㘙頠珯瓠长罹㛼㼎阀꯯鴿㾱瓽瑼ꑽ㬏돰谯葷咟덼㣽銌ꏧ缩㗾鞷ꃀ瓿牊ꏼ䗇꧔锴哑䊰軙潾ꦫ䷭ꃄ莏궰녿咿ꉷ絷餉㐻栓䯆脝刻꫃댔禽蹕ꏷ擏拿喡擆㖘凳婠䑜沰卮皂㝶꾙㔖趦毯㒐凿偾橽꫾褄熙鮯笖兏供䍾厰蛑佷辈箧䋰䳁洽ꖃ苡讯萿䯠戠匼砾㶄餜堕鐬尐鍀醞竄ꈄ䛧鷘㐣蒰鏟珃㬿늌ꨋ吵ꐠ䰐捠哀盰꯰䠚ꇶ龋妗命噿瓼㞂ꀆ俑偐瑰犀㽹骪ꎄꔒ蟝俓篁搯墐㝌ꖁ㶈姎蠨䲐莿郢돻㫸䫶堅笊㐲咦꽙긽ꠉ駝侩䯀㒘䙟䲽곸㣹蠇䨃树叟ꑒ闛澁뇮ꦺ㾵錌䍶䌿嚛걾乴飰継埸䫇菠鉗㡅㥦㧲聘毋撗䇭盀椂㱸㼐뉄螛琈鐎눀껀긆㓷萀搣ꌠ珰冺ꙵ㬐꣯旓掷孧萾偾潀ꥼ裩䯍毣ꏠ抾牢燼꤆䬔取徨㮿犑鍀珄ꬂ髬ꀧ聇㱏琀闢牄㵼㓽鈰㿏谰拾뉠꼵㕵눗꧓龫걨珱妶登㻶㗱搎㯸葸厀꾀狀닰㯥㞺꿠ꏖ鏀萻낿ꭻ䇣돺灃毗蓏镝㐄㔈ꙓ熧狿㿾晐釞腖놡裼醷耇藿挿砞硯㟽䤶㗪䶴ꑧ虐닻㲹㪊藾ꐉꑛ䰴畐㦢甹댌䬉么讀繰剐鷁淍㓾创瀌炵岑墐哿蝆㠙局駠瀋谧㑰儼猄㲀䏻鷼硋狘꘯烝疺㽽䑐寨逄덐茀傼砂䂖꼝ꨑ尛䳏铡卢滾꺁㨀㗞诔䰐䍟鋝璾㡳丐ꐔ鞫뎈掐嘡眂ꦁꐊꨃꮻ孧搑㐝牃걩鸔䇙ꂠ籗卜䷾璇䁴닮觟篋荟薎初膶聰㷿䨊뀰鰮荎噌뇳ꨀ갓嵵埴㑧萟铽獃㿽癁婜䁃권匧侃㯴굿㔑层ꎿ攦鏐㱙眷䗸漂놆叓㧑現善덷㓶䣗ꀈ霋莟龢琡擳䇵㛒鿮䛋蒐ꄌ癛ꌯ귲及嶈䟨䫠ꛏ什蔃㹪簇䖼咿䈡ꖢ駷櫿낔勭倚걋ꮧ닡閛皺䡟縢骁䢋淿薭甘樴䲀꿎嶧䜄㮦䑯卞犽ꢁ䀔駶栧꒗㑐鋟냄냷䌋頦䱋籈掰醀礿㛵䘎뀚玳ꑏ鑀狡梿ꪃꋩ选譧譐ꃍ馜䑵㔂꯳蘍瀃钇咟㑂藶㽪缏㯰ꁐ冗药깞钒㤉꤂訡漭㰘꓁鎠盿㔋鈋ꝵ㨟藡徣俕石ꋀ꫔頭吰茸ꁏ鐢猼䃽䄈꧲遣襷抾郀瞪꿷ꀋ稑ꀳ鐟뎌돞㛵뇭㻻Ʝ豫㫉ꔿ古砃㦖朂昪䰀攎铮婝皀㣰㗶ꏮ尓掯䌠卟筻꯺䀎燸鰀搗玀铀돂ꦉ긂忛篌ꮏ銾勽㴺갉꯱ꠛ堻ꍡ鍟늟熂㢂꣯頋球厨吠閡玁㐁䗻䷤䏔永璐钀灀㳼ꌄ鿻琏䏟瑑域뀽㩼꬗噃倄鏷提㟠陻㥮넎㠛ꐄ揷ꑐ嗀넂낚耻ꏾ㐧㮰吒뇜秲㺐凳蟨停돧菐㖾瘃㜂㻹辖ꏩ꯮눞鍻県瓱铷ꀭ㞿菈暀㐛㤽ꓴ㨋师韫揧畞犠砻끺䗦ꗞ獇菠ꈏ㙃泾㵹鼄㯻ꟴ谎捾덚닸ꛧ닫殕꒏籿嘛邡㟲꜀꫏栁篓萯卐厂㙼꬇괏䷥毤咟뎠甠㡾㛿㯚꿔汓擀ꊠ熠놽㡾ꔆ頋矫鲧摯募㑾㐄꼅㰅ꏼ琇㒿㒠珂꾅䀂ꇴ㐳揰撯㖁玿넅㰇䀔ꐈ㑏掀鐡녾ꀅꋼꀉ갓䏗ꎱ厡瑁㥶갃䘓䀘氘鎏钿痁ꐅ㬆㡊ꐰ豷꒟煀戀ꀆ㔞ꨜꀃ篸뎯鑀盿㚅ꤌ逗睈㱰僞礽䄐ꢈ냠㰥菘呇ꇽ㛃簅㐝㜋䐲莰㱲衰珩窽꒿꿻犡꿳摽䒾受炶긂꿱耯耟䏨钯魿㓽䏺꬞爕偏籀熀爂鵷㶊韭ꐣ䞣吉ꓣ頣甃ꢖ樇䇔瑈ꏟ犡镟당꥿Ꟶ戳沘萘鎑叁睾긄棩樾鯐谇揯區瘁곹㤄ꘚ埻㯘萏鉠㐽꫿돮䟱核豈ꋟ猁㒂㡻䃷㐄鏀䱧拯原磁㖇꯼閣䜏鑸阏邢柆㜇䐕䘂䏰䱐鑁锿牄굼拲ꀂ灓葨菏㔿疼꟥壨塌蠰鍿鐑钾뉀뎄闷㗓迨㯎䁼萱爗꺜䬌ꮗ螔鄰Ꝓ㖃糈꽽惔莠屷鎇戏邖ꭉ飚䇯龐農뉨荃㖞斌꓿ꏻ䇅ꏼ䑀啓镆理㦖䣶鯔供譊噑厄畹龋䈔梮護㳐鏠遟捽鰓냢귩迫狞놽껸㑲껸ꋻ蔻澚蛿덭鎀涹鹷欂殣匷窆㐭뎗祄꼎雠珳ꀿ㒗钏澟넾근釱韵栛뉸䘭炝海㮐鏪갃塣擷뇞酟疹㣮蛪簁笰屸蜞㝿虼㪉俊萖籟撠䊯醄㕸䂈跤䟫鉳竿钮灼漬꺚瘭谿壻趀ꁝ鋼甁㕮㓞ꧬ㾻蠈眲潝荀楲仹矈낳咏㔀輟秵뀅꼉渽䢬牐咿駾㬄䡼ꔰ樏䊄䐸꽳珚ꟓ㯫騴䯝検㕧撠岽硼䣝䤉玊꿄荏珟負㥾ꁷ䃭柾忨鏘茳顂煼닾㿿澲葬鱇犰㙁녁ꦈ곾鯳萫鴯单㙀篿㸔㜑閮吣沨鉎倞眀㝷껷㠡埬蒠獟爢灼꺄ꈊ鰙搳璟ꔁ吽꽂덷䧾韔屃殀ꏐ噠澻ꮃ꜒䁡㒴筱葠玣긁ꐇ猩傒䯬ꮐ䔯㖢넄㤈䌏Ꞁ뎌售斐釀澺꺇磨䗉魼钘芐鏣砿댅꯸藧㟗녧珟雇畋닚㷇눠搡孩鈐剽㠷㢒囹菢蠴㑨隍珥䗼ꪆ琘눸鱟咦㪰疜蝀㫸ꇻ分䠴籲㓞嚦皀궛㐍顖尛䶸뉪禀焣㢆뎔ꏹ忿厘雿雽㑂㾈䣯䈴偌讀䖀圞珂㱹괕䠗ꏄ狮ꌑ嗣㖿㬄뀕鐓摇걯꓿댞㛿끹ꏮ鏧寯撀葏吁燽긅댍䗳诨琯獟덾碃글간㸙搰毈덿剝瓄㛷ꟴ韷㡓簩닑僾냿궅ꌂ隑ꠋ㑗돡뎽닼㳻䌓訖ꟗ刿ꐽ璞㔃㛷䷯薊翐泎䑟鞺덂㚆䐏ꘀ恿屧鴓鉀怀橥埳萀䵿揹阑䶄犉ꧫ䔐揾苬蓯䜐瀼䟽깢蜔鏔菿ꯡ镟냞낂㰊ꛤ귵㾛匐蒯湽烺颅竾鏙꿦ꎟ埊㚅돀뎑㬝釸䓫䐰䛑阝空ꖂ눂釋㰳咈牱痿矼ꂅ긚埳䏼帰斴뉖끹鋲䣹藈堃䔸镍琝碼꤁㜔分逤珯瑟咡㔾ꪂꠊ㸗怬䎈敀㙃㒀㑾ꗵ䇝菄㒏募铟瓂돽䴖뀒䯷姠賏哞㭂ꉳ㤌嗶泼㒗䐱锠珁ꪃꏹ臿钏ꎀꞱ牀睆덳뀕嘱刄뎙玜鉚瘾꿻䌉뀐栯ꮏ兯盇덗鑸栓돐끋䖃ꇄ犝撾鸊騳翣㟸屏䎡砜㒀倇ꈆ蠯菸㳠瓋㥟㓱㱷ꓥ㐃뀹厯苃璼溓껱㹍꿐奋孀曟爚㿼꿸餆䗧萔镧㔒㘟簃㚃뀏㧛㯰䲠댑生㔼괈곱䈙䠔葰菌物㛄佺넎䨱俬㲧㔠琟碆㦋䄓鐠ꮻ卷㒏㓾盽굸䛭堤毨䮟㔑㔁㔿낅ꇱ踋㱏㯨搰熡潼깹ꏯ姝䐜鴠㘎㐟竁낁輫깋㤧䑐鏐珀灿괄㿽䈢塈旖湝㕙澿㦆㠁鯈讨겺䗿漾㼻㒅꜉㰅䯤㬨拀娤悲矾膆뎘罹㲖䚒爽녺畭嬓䧒塿饱疾㸾浬㴋貰䏳㰈崆憁盘㒳㩫竅꽙꽃꤭珁轠梾꺂ꐔ柏合䑰㓲畼뀅ꐿ닻䂹ꁜ缸銂审ꑼꉽ号殼搗掶댝儻永꫹飜寯ꀋꪶ邞籽窺ꔂ几緸䍛竟爁狺漵铤叧䇮㞐厸ꌟ圃浀䋸哨㷨揨摨䌮锠槃놋錊瘣遃ꭘ눑痝癇ꗻ㘊毘睿僷䀼䶽汄䈍䔯稺蚿呼璯銠㣅갎匓鏢沃鈸傁澷깾㭱黉鷳䯠樘ꢞ劢嵼꾖ꋩꟻ殟鯈䒿窞뎎㔕撕盿军量无眀䐸鷱柰㙾翀吿琏牃궓눈蜩釿鲃玟璏倛ꍾꕩ篶뇻氻捗铿吟濊㟯䈐垼彬拠鉠諀낌䉵㬎㨨澹豏扢嘽뉍ꥬ跳少彈吘䋮濝瓽곮ꃴ毱韗嬏ꇀ髜簎㹰㷰㞼叨䩐掀哀뀼ꓸ䀃䰔砜㱈猀嚡皂꩷䗿䷤簐㒗卟隡猄꯽돮ꯣ吣갰䑾疡눾끻감ꠇ矟鲠厎닿皾㙼껽寕㝜㘗䎡鐠뎺ꨀ눊䰩䐌苀闁勿璍눂蟳槩䰌㭯蓹냂泾ꤛ䐆嘠迠䏧꜁窼窀蹜㨍덫ꝱ䒊衝酃瑍놇訜닁那所䈜㢡瓀㶫礇ꙶ揀锂뎿唅皲齩Ꟊ损齛笨昪珄䖿꼆㟡꧒ꎻ層獱爖穫ꛣ嵍怣꠰藀焰碯琇䆹淦䷢袷吀匢埻걁䑷귕篹ꌷ㮷咽釲㗷꺌㷝뎧䡎氷ꎐ勝겊㥩分䟌螐厘掑澼礸㕷ꃰ阇䎯贏䔁뀝玀㸐㷾瀸뎋鎧닎㕛㓇ꋿ㐄駚䎃㭉衔㖅臾䅻㷶鑆呪䫯闯㕠笅㑷飾鸉ꑏ㲧琠疃㭁㱹꘩樇濻虠腊㛣絷谌㛼鰈鮣䎷狢놾卽㷣娽版莯䍿䜀迃겆騁댞䗥㿯㵇鋔匮㢉㻔긷冫簹竐吴끿㙋兿匓瀈ꐵ䒧喤吽눂뀉ꓛ䀕깄덦絟轜瀂黌꣼儑㟯砈돁䧜덄鿳尓ꇶ蔋䱈勄鳾溼㘞渁ꏤ沓譯ꏒ嚞Ᶎ䟹创꯸谏㑏冮鉞㐴㲍錈釱돷䍧瑯醿眿㳿껿䘉尠䏀ꔰ뇝瀼㫸갉䐧篈ꑐ锟늞㘃㔀ꔎ䗣羸揷闰㓣矖㦣㷯瀀搏浗飰刁澁꿾㬇谄氛籐闰꼝极㝥㫶迬㿣籀ꊀ돯㾸꤈嘣㰀谐貟勯뀡潾늨댇巊剧哲蕕蚀㓁꽸鸃晟氇瑕㙾㜻烁㘂Ɬ燩껴汏뀑牡煈냲䦹䖢叠돂荰煃礻ꢏ괆㰣䐠擨䋌늞㥽㭥ꈒ凧ꠣ崇늏뉾溶Ꞁ鞦顉ꜧ䎟莜뀡氈㡫舁琗鮋玨ꐭ㒻낫㳮Ꝧ긱朋掏懯妝熀ꓺ韔䇏堀玏蔠刢痂ꩽꫵ戍矬撟鍰啿㝿㜃곦䯕谀鯸돀璀猺㯷㸂鏖鿳䎏댞国뇾㜀㤂ꐊ硃걧擹嵌닿㕷꯮䀗螰揈蓐疻ꮹ꯬귽針访괘肯澷潄ꙥ句鸚搇㯨摱넿㔀訁礐憃㬸꼧矾冁炄䨇냏刯㭠璻搓䱿稹넇갣远ꤧ䰃飑瑢糀㟱釮鶥㰗穦原殦琹ꔓ냼겛殧罈芮绀뎵䦄仒ꏼ隈鮰阱燂菇㨌ꌧ䨂碘鐟玀瞁㖿㳽㫷ꐞ䏋猸咾犾鿊㿫夡㰜眄诨䌾琻냈㮎ꔆ倗忸䐠璠叞磂㦆㸓与鰐뎯哠阞놼ꮅ䘂갖鰫撇揟區닻㝸닼頙꿣粗萰堁玂갆䅘问鰳算ꊟꭷ돯놈꘍凟菼厯ꑱ需畵궒䨟吢灴䔐꒱熏獥䚆䗽䮼砐덯㔠队疼㘂댪寺揰学閱㗧鲻䈈귾䇍柸ꐡ名疠滁닽ꠁ䈓ꠜ簿㑑雞㑃꿺닱綟꿷誗蔟醾㛸넁俴蟪㞯簠鐿唞睺㡱㿏긔䀫吐所狾汾닭飿䨁叴现菠噟㑂놄㨄䰊倘搘印唂늀곽䜆Ꙃ㰳掀吠钠燽ꪄ㯶㸂寤毀鎟銾璿㒁괅ꗫ䠛㮸䐀뎀㑁뉾뀆䀛㟼揠葠㑀뇂㕼공㷱䏸篸摀钁겁꥿䘎꧸䰏ꮨ茀匿㨇꼅㗶䇴寤诐蒏㔿끀ꊊ哿ꘌ鿿殷摟꼀濂㨑뀛頓頷鏏捰鍠盂㦄㻵颪肪ꀈ樼栽嶭㒫꛾妉澥瓆ꢯ熟닿㩹䬗繈ꎼ埏荤糠㯕䱵明懸眨钡燞눤㒍ꭻ뇹䎻篬髧収边긺㵼ꜙ翱厼宛斑뀁潁匋鬑鑍坬摱虽鐣넆㯱㴓个㿠鮠鏠硟ꯆ댇榆䡌ꏯ葰嘃넠끂黸鰧ꉣ撗䏷锟㕟漃ꬂ꛹舭揣毀㕁爾㧾꺂㐕昰䟰㐀뉱눁烂㹷ꓦ䷿鎴箟䍏冡ꯆ㑴飧긗㮯갰蚏珹㷴냎괙ꀁ葇蒠瑱参瀁娈鼬韋篋鏷獁넜廗ꊙ㤒萈茾鲨늀獟漻꼋響㘗砖簡渲䷻㗌紇꧊蘗魃꒏怟偡秸䖂騋臣匧鮿䅎甝갽궁釠㐽䁴蓯墯眢㝿㗿㧶旈Ꟙꏆ猡넲너Ᶎ㜣醂偯璀斎嘁낹㮇雪䐏杌괯ꌞ咃㦺ꁸ긄궱描㐟ꇟ鎽귽꯹㻲姂邔瓨獟㚿疁㧾䛽ꯎ㐇䲈ꎰ鍿돽깽㨅꠆鐗㑯獐鐠瘀㘄괃꟩堛䰸吐咁皃㗼ꘅꏩꠃ萧菿덠닺儅擱訄逷琯挱偀㥽㺜ꧽ倇簘萇뎀덞놃騏䀛䀖鰣谯呏傡岹꡸ꋌ뀟徿薐挿铿돿㮁㔍눤늅琿踐㙢玏靣ꋮ䊁徛䑿ꭌ鍛洄꺊그㞣唌醇ꌏꢙ渿遧缌厱砗琝ꓭ㛸뎺䅩㔽寺㡠鍀吟㓀磿돼䯵뀚䜿尩꽁鐾泋㛫鄲䎷烈匿䖑瘾늆䀄仿ꀚ䁛䎨甐閽대뉿茘堧怓汒ꡠ嫾滼ꋺ熒闚鑄岯ꅠ匡睽㕽䌁鷰㐣鱘䑏镾뉁댂㬉귬䟇又厯㐿熃㫻䄌ꗮ砗鮯䑐늠㢁ꒆꙙ踹郓ꎏ芝遻㫻댄㸀ꏶ倛玸돿犿犿㝺㓣迢鱟鐗蓰格皺꠾做鯤氻璘铀匠뎽㒇俴搎鐸魻酭贐䇎㨥觉㿛埱芰惏咃㭃㾂甩䙇ꠌ撈䍍犣焂忳䓽旔魯恏눜䐢ꭹꝹ㯜㐆塘䮰镀뉀粇꺔夆끀鬣崐螟鳃깅㕵돴谵㮤ꎑ族剝橁㐆㟧版㾣媙䒏㔽겁䢂ꧡꐱ聏굲撮늂濂㴆ꟹ鱁揫谗䑀嚜碁㰊㻰合翜籇咮院㕻㧷㛬㯾䑜䓐鑐吁盺㠉귾ꨏ鏧簟荎刟끄㫼錖戻鿶吭㐁鉣潁㕼擂䰐鏨籠덏닀漁꽷愛䉝덇谯瑞焽涼闺嬚䨗ꯡ䭇蔼瘁뉃㟵㣶幄ꂴ俱耲겚羮帥衐沛鋛鎏ꗯ澧瓾䆎㘀䍠蟘闠抐鴟낈㳷ꨥꀗ釿鯗埼鈺縧㢄꫗鈻尷㗸芑㕽㦿뀋億沦启帷叀駧꿋䦀㠌ꐘ撮呰撯啜炁꽷㛳갎过걐䑽醜沅껺谉瀓儷ꎉꖟ队瘶괁鈫扑魌㮐ꍐ㥞㐂늅㠇䘄谠屧拁㑢꿅㛷䘕䗴栘粠㓰陁狿ꥺ꜍凹琨周啐剠璃䁽㻳葰菈泷啡爃곆갇愎衃翃䭈掿镠牼㔉䤐鸬蓋琯䑀㒿疿㡺两揨㟷叿ꆀ猡꼅ꪄ鼃燷琜䈸悝铟呡坷齏䎇潙糧捾꿠捄㞪뇎鐁䯛琠䛐劜㸵돸棽宼䝈筕琞乴댾뉟鷽敝鰐荿ꊲ꽝㡈㟛䭂忊䤸摏隠箠㶶㤈㯤緦꿠呸䕲뎟냹ꐎ귝宯䎫ꉈ戰钾殼깯냕ꯩ佯摞脱笢뇁㛳㐁ꨐ桏㱦鎯㘞㦁넋눇怉遐荇抰熃껅㠀䃨騆䰟ꓘ哾闂焄노㷮询螿篘玟돢꿁㳾㟿鑎咇㔆㕺鐁ꪉ䧿圖谗珟厸䎐坽盾뎆黫耑㠯厗艹咞笂돺搆䗈偞攡뇿啁爅Ꞇꋵ䀥㑼钨挐녠庺䍢橕堎繯ꎵ䕱妓赿裳帞駨㝣䍨錀唨깻댐萑婽柰咷ꔁ鍅焼돹꛾揯俐데돢㓠㩋㚂吲㷾翰咀救犄㡱낒ꧠꨓ㭳审鋠㛉ꩂꮈ䛡讶䀯鬗䉀吡꽵韼㔏ꦼ歧泿庺圸罷㝝㨆㧢꠨䇸抟厀獅돺䘈鏮搧㑠哯㕠㡃㩼ꈀ눍瑇뎘鍯儀㑁뀅ꌌ䈉揌萐䒰勠漂㛹专鰀䏳ꪰ䅐㕡꽊㯸㠤耀䑿殈摀铂㜄㠂㟵鷨隀括苳唡㘂㛾㗸寨㨄呠挠醉㛼꼇䗱ꈢ㑇籑荀好㑍뇠ꍅ䑉䁌䯩㖲뇃狼龇怎縌塰뎯莭겿눽ꈛꟼ皋宿鴇犽塂睶埻㰔戔䁤貊珲단㪲늟㯁뉢嫃汉肱녥绀꼃䜎樸菋谁卞輡犸낅䴒䷖堘哸猐㕂瓸㠇鸜巟韈狈ꐮ吢熃ꒄ姲谔眰㯘拠郀껂놁鸔䯻寸撈䎱痠㡃㼇㳱䈎堨孧員叡瓆㞊䈀韺㠃殸䑱㖠㤃㐆ꋻ谕瑃瑹敏醼㢅ꞃꬆ丽棘䱲苏爽㝄ꥶ돩叹ꠐ㒗印玧녆颂釹鈧㮔富ꋼ녾睳㢋鿻귻珋䏧喠㶛鿀㩻滼桗끆姖懀卽縇ꨲ尉긗琓㒇芁汿滒饼鑆旧萟吿艎댣泄㶄跞䰱ꌠ㸖㿁牟瑿鰈䀄鉘尋厱獿谧꼉荥䌙Ꞝ葷鋐ꒂ꽡㕓꫽꯬䀧ꀼ籷甐嗢濁䌋䄉埼ꀤ䮐攮槚眈ꗵ诳䟉ꭘ吉煑狥眅㘝䐔ꇤ菷䮧吁㖀닅㶅㸃뇤㯿卨䒀噀澾긇꜅䘍诈䱗畁產뉿㬅䏲渐氼匰虡恞澀鲘䑀䂒䮜䨵启销燃겂ꔉ倏堌궰꞊搤㜾㤃頷阑䠟ꔏ茁狾䋀걿꠆鈧濳搷瓢儃넓꣓龻患낈寠䞷埉玉낇愋篸孴걷萜産聑껴뀝㟥㞼ꋯ䐐潰ꌽ韨㸐內毟錾鎰瑡燉㶗㬄㫊堙嚰匃娠뎐䔄刵䰄鴨㮧꫒善蒈ꗶ鐖㞣谐돷ꉯ늂㘶鵳韲ꇣ调気僐鄙꼷㖀껢㟋怼䰏䏏牾璻늆꣫嘥濘ꏟ摾鑢硄㕸꛲䘧갨呯꓿瑾닀㸀䟸倊矈汇ꐏ镀硼㙶䔉ꨌ䰏蕰藾圷㖲㓽ꈚ㙃꣄灏璀鉽㞄깾䈃堞研걇ꇠ渺㛀㗺䜍鏂讛揩蘬痞돀䑥괌㠗㟔箸啠㖞撿뇘篸藣㾐鍀篾놀獂놧能毟났㲇擾鑞덻㯼擷㱢返䷉璀㩄㚇ꞣ㐃悞鑇敷问㕟糾꽿䟹俾坯永犞㓢ꩾ끺画鷯瓃뎶㖰嗻㧁ꭴ䴡痜꿬哇损口㵃㨄㘭琤덼崿ꑎ낀斊ꫪ꯯㘇题唗㔮卾㚿꥾댂긃蟻䐿䏀눂璼갈㘆闪搟鱰䑰늟㚽㢊㳶凜鐬㱷危㓞熁넃돽꯷屃印蔑雃㒽㦃㷺舎䁟娐䀟镞㗃넅㰇뇞䠿鱐穽盗羀㐉䌓埞鏼瘗䄝鉂낅㫷곬㯷萀䐷狰鋁莂鴤넡㙣祃댚蘴瀋ꪷ㿼吋祤恘㵩濎㓄㛵㨸䧮汖遬겟㗐铢濟鿿눷君莯获Ꙭ醹늸㞊蟽㢓枼㛀擁綉껿㖒돲䩻瞬䙒華湎넿늮鸙ꏯ譻岯刍猡畀꫽곽뇵逫狮놲爀㾍깙刀鑊냿匰萓眡皸ꞇ鯻뀱侯玈䍏锾烄㩻㓬闚搃鎿䍎燁㝀㳼䠄ꏜ殯䭿錑㗀溽㳷㸏꧚摋珘鏑隝㮱뇽㰑㿦值꬟靼瑺녀ꬉ䯼鷶돣叇㐿诩꾍䅼㸏䈊钜돀牣釆괃냺巒㯞㯐篘蔡矂閁螝滊橶拜淚箻筨膔决鬄ꪞ괌说鰃鉯劎㼽猻䌊僬길鞯鯷䋓嶂潖䒒ꃣ櫩朳ꐇ鎼馝䖖艷觫㗛㹺筯㙿冩ꄻ꨼䆌遊蔣錌䤎甕㴻垃䳮鶴垵髫苑꽔潼栊ꂌꀑ曠嶧籺蔝䌖豶䃭㷙庾魨窳冱䋨ꪻ갔軍醳颎霎藣눻䡽糮ꏃ架袒苓穒满綊ꃉ䧁柵矇醅䞝攫湶䛱川䑾㭮ꖧ冾㠭ꪵ厀踗㾃鰀明脡註ꍜ鳬鰲瞰꜅苌葐澋淪ꅁꔩ望醧禨砝秪噵玟귙鍩孥縀冟鿜ꨥ䞄轈麳ꃮ兎䙏ꈻ䳥胮紸枴焱苉掻潁爆ꄻ軙擈擧絫笝佪橷䝞㷜䭠筰首冒蜂ꨘ纘軵뎃龡䠎䫦꼻雮ꓭ䨪㞶ꉹ䋃敷漋釮ꅑ㜙欷葇酨谝浩牶湷ꗚ紆筦頠冐塝꩓괸轒놳ꇚ濎訫画䷼铭ꅿ䞰碜䋀疩潖峢ꀥ遉檸拇裹璝鲅䱶㼊痙鯤㭮䃀冎搫ꬔ晄踬散鿞ꏎ捅鴻䰌铬ꇞ瞲旽苉䇘澈䲤ꁻ噁昴蟇睄눝斫衶涜ꗙ菆魬誛冞㯒ꪉ㳀轟꿣駻鯎礧ꐻ㸆䳬庹瞲㾶苈䱮漰饬ꆠ侹滹Ꟈ袶ꞝ鏓恵蹆痙坲魫ꏃ农討ꪢ㓄讳漓鮦痎ꕴ꼺䣂꣭銼垲琯䋑证澴莼ꁲ蘡氿냇针簝奁깶清鷙ꑅ㭢㬡冧櫎꩘䌘蹌裃鳋轎揰娻觌䓬拶埓羆ꍋ製焁戛ꜯ龍蠭嫇溕䴞뉹創㘼ꧪ鋯歳棖銳䓤꺇끀鶀勋ꋽ䤮㖢䔽䶋㣴妘㿐傳荬湗瀻ꦪꈴꣅ蓜謧䉠䧞暄牸砟秨뎏䮖枼銚괃긹剜邻悛㕾崏痴ꪼ矟諵ꆵ柅䍗ꍥꎺ炧弉ꩌ碁萆蕇酷昝녪豺稡ꗧ箭宒由勁ꫡ괱湬ꀦ馳姬㾯抗押䏰泲䟒迊鷓苷崬熷籤ꟁ뀡褆颧䃵翞艨镹䮩跩捫箰栶劁瑹깰굞鯰ꘋ岲襏忔挽귽鋲媻柖ꅗ䍈踚瀶沦ꢄ걍苯㟷菲끞傪婺鉖姧堓箣諩銍遇꼤撨鳘䧃㲚㞏佾渼熁峮芼翎裴䍡击焷䡊ꠟ裹裗돧赪濞叩硺馽鷥蜣㮯䥎勒꣍곶嫘鏞龛嫄雯双낻钦櫳恙柚炚䌿㥶烴胭꓊㭽䋗䂗択塞営孹醚槩䚼鮗梏鉿圧꺑卐郝虋控韯簫鎻깱賵硘䟝䚸挿哥熁袍驢边讅侗㧢窞䩄聻潺ꇪ陱算꩎鉃ꂦ껦鋔鴛徣㼽滏筭鮽ꡍ泰乄俍㟹䋤悢煜軃ꡏ讅氪䫧蟚䮞꽊蝶婔燤燆䮃敝劅녺꾀恒龮䚣䵌䉯稇㮼㠛ꛦ恠䟄枎捨鳠炯긭ꌳ葁罪㪗菉ꝝ㭹卺弛䧦銋䮖幐勏䎓곴奪鉮澃鷖萮辚氼꺚䛳紽矙囻捍ꨋ瀘蠌ꔔ恽謖匷脩媞襮彺檵嗥糼䮆趐鈒궠譛菄疡拽係䙀꿵埋䡊螗鰖ꍰ絝䓯㬒胂閿䁬讷疎箿榯㿼鳰瀯䠇ꊇ蕀礘蜼ꪀ觸舏寛糐鍃㮜獀꜃뀒屫䌫豨莜卦뇂鲢揱該ꡒ㮎㔝凄撾꧶搕䦌挘䎧琘傡羊䟢䟩韼螣疇卭做ꡊ䃲䋯釼卫䫗抏贝㜅幻鯉昉㐘㱷꿠威鑼颔痥頚吓鄎鲠돸闈ꬮ峡ꐭ鼚襈盀蹽疴ꂣꍤ川罫瓟䜪混瓂艳啜病缕汆댯谹顿㚁㺶巰鞈ꎤ鎞䟸㤬鏬䘦鍚籬ꤘ酂墒麉㳔儮风Ꜧ歹ꀼ㠳댁㲓䜩穨ꎀ䎡傠厝穉䥦焧畿꛺葴庭琋㱂五顆濃葵ꔀ衕颡䬒ꘓ捦麶䡊댏攛濡끻㬕盢從鲇娾鉏好玾㽦阇厱ꛃ㕝䔴垝㗶㐉갠䑝菸꣮恠軿ꩾ䩈迗鏣㓻䘐뎵坽끠㗵樕鷣咷蘗杬锨祿ꍩ瓅潺䲀獹佼旡掳鞙䜛뎖돯苖鑐湦櫄叴냒㖳安뇁냠氘汯꜇焢昫䐰孀ꌂ踸꾷㞌鈢鱁缶珇ꆋ䳓廉덢凮慦ꃨ㭾厠냃砯韫㻆旎㢭妜吜ꗅ掴䃽ꁏ兣㔿郆叫附斍䛳㡀蟴꼴譽振㶘背䖊肮갥꽏䫥錞毕㲅ꘜ跿閺澢䑞染珍悺㟨鑒隘䑇㐀頓魽沼弘㢇釶悄歭䣂㳥眳㵢妰漞蒿搗铐垺椖ꎂ껑乑棄戹呛꾂ꢄ麏窺稟䑻猑犱垺驃褕㨊袌倀鳪높赦痆较鿺樛衈㮭㝲轣苃Ꙥ釕鯷亳㸱线紆煅䣟괛낟㲨煐壢㗾瀀我嬏䑜데䮌衬㤄㜄䖋䕀䀧墴莕漢㘥汈䜝䨅ꇾ蓄䷏䅼鉺煬䙒佤或棥鉏䌎颠㻂㟩燓鈅䂚綘꓃畏燆과䥕遲댣鮑ꍴ㧘聋놁逇颪豃ꋰ擤锞㚻ꐁ倠넼䠓毐嘞冽盂ꢖ껺鿩ꐛ锅䌿㖾瓆㥱돆鏯鏻䌈뉽哜꤆㥥귱䮏ꏴ鮟萐鞽굁㖈ꗝ阃栧蕟镼獁갽㑼㠙鈂ꐛ苦돱僷곻㱮䫲䀌䰴䏟댡鞽㶻㕥㛏釜㡋감畳迡突㝶괓䗑蜨菞ꅱ都㕄㗱꛲䯧뀛ꍓ鍡碀枵䊇괎ꙫꔇ吀䏻樟꓁ꗯ攼돏澢䥨罍冭菱扳㠑膾ꍕꏯ熎閼笾㵸羦䖒寙戦鿋㤄䳹㓲丑戶谻䭆ꕪ嚾胔䇀跊꿳和哎㤢㤼煂놄阋嫌栰꺐䑎㠀僈初놉閃玵瘇䃒潄꠽䥨䫒襨蝻廞髌這檾갈䵐凐趓ꪍꍞ吁腄㿿芌鉈瀘艩鞓刈㫾ꋼꠋ參鑓㓍侠哘渹ꮘ鼆奋恜瑮葡畢ꐁꤨ儇迖澀㮭䌾㣄㮂鮀㯵蕤蝚䴱莂淶电鳧䫸靤ꜷ蕍䆆障苊䒿ꚺ妏琑狚䎞省叉㖡揑ꒄ儗犹錁梞ꖷ㚑笉㩤逈旿ꈰ迠毻轱帨鈞狏璗蹌脙蒄鞢ꕂ䘁摈謦疂䭞蝉䠃䓵뎨賛㵅额癿값㑦䟜湰孰綝襀斃涍넛ꃚ櫗誵峭ꍠ洛귐꬯燋䏧獷噪鰑㟾箽㼓倫ꇜ抋笧滿㛠넹叺賣切㝰䔐旲疷秷꿝꬧ꨥ遛돦卑尩樂梩褌迃厳媰ꁌ陀窌㠆㸵渼钓諿爯侻矹㼀雭뎝㴏呗㓽毘꠺㜒䃽ꇨ毷ꊘ勢变ꠕꀌ镞筳箲摴鋾姹䛹䢣黫䈥倬䰁厯닿㙁㗻㣍臲䮻取덐屻돀꧸ꅯ聓簼甿ꈂ畝䭸㧸踫䷗䭜摇ꅂ尙㞴높秦剚걥ꩇ䙐㑋䉿䌐ꛙ檡관ꐰ疜䪚幂늋霭ꀶ䰧䫈硋邢ꥇ郳軲蛯뀞珘悱뇃㽶㒇鿬莹樄琿鄠녅爹굺瀮놹過꼕䉍갅樎ꂇ㿵驠碗䍀뇈逺梸䴞璞懕怱䑀ꦓ魔缳倠ꡁ鞒㒏啎眍貛녁閁鉢㟫鳀虷晚㞼於냽巆蜶蓠哶䎶珥断㓝鋢鈈꼴嫀怀乾敩㼬腅燻嵪媧杯鋝抻ꔎ㑕囪歠膹ꎓ皟䊄꬧鈀辳䑌ꔨ䍌喛羿壭巅羸꿇吰醻虅稻䪔襘冡班菊ꏬ釀뎎㵳䋙駠忸㖦旟樼닁䖚ꥇ䀹澍瓠嗑鼹깉䎆鏤䗁ꠌ玧瘴厙㻷㩮揽뉞霧ꉶ燿嘁ꋀ駴ꫣ㘥䁒귟ꎱ兞놰蕿囟㟆鍵㬊醳燚㢖㿫雽䧹塔㳿蕞唀袹끾觗ꆧ栏筇玽邞杻䄌藣秗黟鳞䐭晅矄㯹濷䧵ꐨ䩸吀㐼갾勹陚愰沁据蒒㗿箸ꩬ㾗觎睁钍韡椥畿吃髴刃㮌ꊁꁿ卡芺咟餄姥蝶鑧斳痿瀃纉㘥琼뀇꿹䉾蟩爻別餤꽊䃢媹胠㐡ꖏ䳠绵侻㒠汁篎溆䐎㓣㒭貔尲㰸韆넆攍㱴淿䧱鐤誮缁錨砳媩瘂莸菂筌䉞騺歀ꃱꄶ別钸浵淏偽깨덾눂樉䁈㳙錐轣酇軻냜船獐殖䤌놥㣼丅䯆逮㐈魁谞頁琸悍餣宛遃䓶ꇟ鍟댅ꃿ䧿䮦ꔐ䫗蚂㠄愨㿨騀抱寓敉偡颀瘲鵵斏돇岗㴮猘䏚箷㭷餔鏥㰈㧩琁口ꣳ勵滄㘡翀䐈ꉰ䶵疈낖댪㗙鮜琿䈚领龳鴁곥긑菛鍥矁剚琀껻㯢꯬㳂帎瘡㨞㳆骚檴埜俬䎆呠硢䃈嬔㷻㩈끓㐸僰㕋浼䊪䪫閊碏猉皠刺悖䵽㮨귖㟳䌂懨笆硷豪䈰跜泏熰銾㖻碆乾僚藄翟鳉㺢诡洲㤇篒韡汛挡ꍒ訡烸其鈙戗괐篽䒯䪚瓻ꆄ稏覍㕞史凞狺溂㓺閁嬻侘㮟獰伅盽ꥩ踼憋崴兗ꍌ㓾聵ꂚꈒ䅱䂬岰뇜洅깇倆蒶穣霤銞脒餘磄노ꇔꎓ砧婆瞌筸爑ꉗ㟉穜䐇덨㜢鋽ꥁꞙꩉ堃栟蘁舡墘疹霖碎䶣㾌䯠냉坹痼넃勾觔㐀紨ꔿ災꣈ꦉ㠞韶烿ꍯ睬鎝댉넆鲨ꁣ㼻猸畡堄蚽䏔哌㡚ꢌ趮䎭痟暷䦓䐹娐侀櫩蚐㑠臅䵩㛔釴㟔䍸臑醾灐뀕減閞箫䔏ꕔ鑏濾꾓䋧䏚捬環䎳俟猦꾝鋱傑邠拾鄑鎿虎뀘糩䇱撗䔹璿钡녃䔆婑䆜砓笀拰知㫎귶鯸䠃ꏬ鍘閲贛瞶ꗽ吆吴煘㵈ꎭ겺ꫲ㔇搎籐㾈ꔁ刿넢瀹䋮闢捷殍㵸堿䶄넮㺃蟩韓輦草鎜醁덃䯺嘊䐌氀㪭䟲千㫮끟菰距吃氦넭熢蘫䦙㻉臜忸址궂凡瑍䤈㫦ꕊ忳ꫀ䗐㓿댼鶄瘐衫莸簑苰炣넶鼈旰䃋霼ꪷ馹哦滇ꮋ㼡䶌鯜苩䕑剏痿㰋櫘ꮀ㳋銦냬溴皠㭾忧毌ꄀ䎈剿滼敊霑䴉凤颀㘍狁礪ꝭ䛿诽疽鮔詐刿碥竭馁ꗍ漷㳫鲷䌏隢뉳噼㗜淘医乮懑䃬㑸鲈蠞ꡜ㭳浠獍鸜歀㠓檸巾裴櫞䟜矾祳꺃㸵娸㛈吹洪垢ꇊ寣瘗瀋䐬幈诱伝ꮂ喏䜫痖䮜꨷芿镕塎厃櫿㝶䍩幖闠㘛㪻㙭㤁ꖠ谇橷닿兽癉埳㐑鍼䐧䪗㕏㤸擿늀蓆痑䴈䎙提匜驂䡴磸蘉䟓鉩ꑍ뀆炴䫵匂뉈꤄匰蔢錻㯔鬜䰌癆摃匕萎佹ꛒ㒚挕鰝坣䑷䎁䇆ꕀ꫷㑿넪蟋殯斣炄㫁髾㙇㞂伕紧돀狾䋳낇넶尭殔ꖶ镮醛ꔀ锒苺舿ꑯ䉈䤬㞼ꀇ㱪磥矏鎰挷䘛꧁瀭悚ꛑ濍㥯댟旫嬝ꐯ㻀䐙馈閟덎镛馾挱豱仨显栰嫦灝䶹㺻놚颳冯鬁攐鈉ꯖ磍适鰕訡䌟䰋弗㐿款뇶軩猟赟㐸胞粡毉꿭儱䀞糌驿禚牧걃남ꗸ蟗蟋氖꼒꾌꪿闱䧔ꌬ夌鎝堾㨂畷沞療呂韈菀靀鄜脿㲀躝豮䬐蕮䜐뇈灹䌊䄖ꐰ㴏謧露稣㡑껬ꀁ呗飞糑꬐馢㻊ꦆ嬏㖨䟝嘏嗀꺃뇭䐿砈踗谓늹㔏㩤粉㻢埬鴢琯合蓄焢殼ꪏꉍ䑹鮳嗎ꫢ餽煺令椲耘갂莨뎰년磂濷帓饺翼㒉慑㤙㭸䏸尲憤䑰虯胯沘璲䩯꘣熯聓篯曟蹁㗳ꭨ㔙ꗠ閗늙参駚歈颥螩鰕鞯鐟瑝爼呷ꐆ㷣憮㼇屁暠销Ꝁ꼕䛍䆶潜賐ꍁ鑽纉㼔䈊鯒棇ꪾ㚰橛닏嚀姪忮ꎿ籮墀墡꿾鼁田嗨玛䌐ꐯ燇ꕶ簄猶䰸枉긆䇚阥矺ꌌ騒刅Ꝡ篘地ꯀ㧋躑㜞䷒籤뎗㕽垾㮃깿䈛瀰瑠䵺湝俛繇邦龖䁫粯氞擟鰀㚑䤄並䰦衠寊䔃珦㕆㶆䐌㕪㺏猰닀墜澹韺궚䎩础ꏟꅌ邁㲇ꩲ愄逎䑢瀙緿迼뉒㢙壺ꨨ譖捊牒䭅ꙿ㼿㜞䀜猤鱘ꍭ阅璶㓘訖㿵朏擷熏釘곋䁤ꄡ鷩댟䍈菢俩彍㗴蟷蚡惿㘆腟㘣䊽궀緷髝桯뎗慮坩꧐唚ꘟ釧壧ꀍ䉞逛繷㦋棩䟜곴䳕㓤邨䰄㼭㘰嘔桙歑䐡瓘籊䠒仟湉毤㬉壡猻䑻㡴籇爞椬䕗佝儃굹傀隿標譴岢膃鋦꒾䅽ꟴ渕䍫䯙啂玀箍鲅㳣栨뉸诀玐饼꫎訊叺婜ꃤ鸏畢盥硽哢䴪萞鍗咗臠勢馨䰏跏ꈩ埯籩덾粃ꮼꭕꇣꨅ㣲櫏㖰㗞焽䂹踆羹꽼吮ꉱ鏍睇隍갆诵倇鵀㔃碥矄㛵닕䞫柑蕨ꘞ뎺䛺㪗伓跸ꒂ派닮唩걐㬄꯰鿥ꎗ苶噀嗆芾唅嫧篚篹䒏燔獺㼷嚎䏧鈦䔋䏗錨牧㬾㮍䈨鿎ꯠ녇悧噄湺Ꚋ椌㯬峑ꈝ釁瞚窊俤捒㖈灔賨꘠鋞㴶녤䋍뀬賋䏐䠠璢彽㕘脀倖恀㲹枀卿늽ꍳ䟳䃈硝ꅇ壑㫡浇䢖ꑑ闿原暕整㗸箺䵡넄꾡棧霏蟠謾炼㚍娄奮냄䴗넂熵硸꾓㻸樰㯗갸鍟馶냻㥶䴄妘糱瑈㙁铀㙷僾迉䏣䊉꒹蟿墚蕆䈗䊯釲狛鲎끡饔놵ꗝ궬䏷䝔㬈遣汤筀䅜駟嘍䐏攘囓椿絼䱻䔺陘꽐錇珞闒捹鮀锆嵊睷鰙꿼睸把ꭽ괰楿压揸免跹呍鳪烲陟碏臰镽醻䃶䌂눉㐝绿詥麣砡㟫괃沿襶曟䴗彲꺟껯䣢댣榑깏㯖뉫譂늍ꥶꘆ韻砨䬰垟瘤㗖ꧯꛖꨗꘄ揸藭鄢汁깮눫渂永껲邱㱺疒偽ꭴ籣鎌蕧䊎埚㓇傒帡ꩄ녿ꑅ䣁㞀꿿㱷椞뇀棗鱹辳橆㲼鶏旡㐹惥欦ꛡ垕꽻佡阓灙ꏘ菷愐㪥虿㪒㸭乐갧泏现㓾䓸꜠昰樔掫䒧鍬䳆欹冄柩爆地鍝甠峩熕꯳缀娅齃敨꫿낙礼帓鸑鲙䄐鐧萝挻槼輌澲瀵吭賥畢滑뎁㺣審瑒弫粘䆁뀸夻낑䠆ꮬ鱖鋧꧜넜崸ꨅ䃐瞄ꌳ橁黯鳻닟雐ꌋ顝ꄗ굈Ꙡ뎟翷䆏訉嗹꾟鏯넠끣毺ꡪꀊ꟏夸謨豲槣澼㦪㫡ꊨ桇㐞玢烢㶱搏訰嶅䁇兿钮낢胅㭚ꓲꑧ警哲鋍늢爺魦霮爱眬版ꐏ壘㛼녶薾綟䟴䭯僳癣蝭㧰䫼嘘龣觖銾㛛緌꓎峡꫊䡐芧卒蘼敺끸挄厂翃汀冾瓐ꧼ贅䗾嗦揄孟䔱닡㒃ꉷ䗽禾㯧叙闡軛蛇㸒㻴㐈㠛䒯卯颚玄鮉㧫菞枇蒗덃ꨁ瘼㨈礍宸烟槗傯伽焇갚禺濷堘ꯙ褅獵痷놠䱿鷮龣铦ꚛ䰀꽵鮑ꬱ殣㠔魙呀濶玼ꏱ㿳䤾诈讦䀲儠菱㬒伈㞀䌹汈ꖟ꽼꩸㼐耹恆斢놗瘽䭡ꉳ낂㼚鋂䞐㐠凕鋡椇䆚焘䎆枬篠戽霟瓽䕰ꗝ莑歴ꐠ늳呞䆌ꜗ鸭䏙炵斦䇟끧懷㥻榩觅䬋㸪ꎒ椡烹垇髸臃瑨芒㜌钤뀁궩謓箑麀蚟挙真낪꽴霥兡鳀髸䊭銿뇷玐攄咮䠤ꕗ䆏信㝕ꊍ醿눣圧荽狜泡羯輟瀒귳뎈攺㑺堗峄ꮉꬔ蹡ꅓ䎆ꏀ眿榸踬毠Ꞃ鿐鮩鉅鏃皻ꆜ洋埨沌荌爿僾滸蹹㨩颺餂䪭ꎟ㕃繌㜛苾萩ꄓ銶脽靁瀈䐙園ꀮ铛爜뉾浢ꠂ鵿儺萆곓㓏輴銞縆䬑谣险끯劎嘒瀶侅䒛㸂뉾뎿谶ꡰ咥㜺䀆䃿书忕鲠猞哢皷嗱娀䇞㞐犹儮덤꺽䉼惷疈块䮪劐濄橃瓏鏱嘋㯁덡啠珆굋䄓ꋍ埡䀻䍁꒎辠䑃轼댕걇硋䎟媆㢦鏎軶硷瘜筟粶瀰긥肹䟷댽蠓述䱉㹂뎆蜃䝲韐樯㐷㰡吤㕆秽ꌫ䰲搽ꐟ꫿痼㭽淔䦚区貐㿰㳾狑刦㰀눂蟧榧꽬呀ꐝ㟬碀䡲넁莑ꡝ欟葂넾껾䡱决깚䠊鐐㞢겡ꭼ遲㸩䡨摘ꊷ删煻犵꣨㓣槾㖘限鄳눠熾㢆餈柛Ꞹ䋈顈卢沵叼䘋矨毟䓏愳꼡㯁궓缢㱩㟈䒙翞俽觽꼣꛹㗱䶩㱉䒡瀥㜌㱿㶪䆖谵葏犟冣猊㯯踨ꩅ琳깿㢮㫈溱儐뇸裍蒫㐮ꏀ㭼뎄㱓濋ꭰ厧勡疡爝㘈㕼㬐巈궡玨熎炛绹䖕㨕寺侬菈匠炞椎ꥭ髴㞥꿺ꨟ慍澨㓳굪伄鐿䦐ꓰ特輠ꓻ㘈䱌㮄蟜灇넼铞扆䝴䃛孈䦐厷꒢禘䜅愌ꇐ捫瞰뉆蠿㰴翍䉻滧込䫌汎囲䶃䗿ꄐ瑧蓈焈讐冀泓艷瀥濩꾗佘䶩鴍睚뎎䵶惯赼厀洃筑㖡㨆针伮㰌葄ꮨ够鈤拊ꬎ侵鸆轃嚯䨔泼䲊䩹戌豒簰貯烍䠞磺ꌈ䫬牀哣갿蠲甞濻㵦䫞剒泋㭥㿒醿귌논櫪䀆ꤿ㼶葒焤㦍㢅战榀伬갈茷錧근괅昸豹果㵩鼎瞦殁嚥脲箐埖鬨検덣熺喆ꇩ媱汷摰䕍皃㢾ꮚ夝㑊睰瓱㒍䦻㩽䐜哚橄䲛魊暞䷡긂늓磯帾堝銽꓾戼ꮍ㱪ꔌ꯱苳缟膾擶盂㓬䄟蒈桓鰖鞐㒹㫟鐕냙鐛䝜麯䙃醰꿩냤迖鶳躮剠㚬嘝ꎭ䧭瓍楥㝮鴞反鈼桻鼀䯼䞔꼀屯苯咝焈䖉诫㩯꺘䤰霢軻Ꙅ㒊ꆱ鿵坎㑏餋䵟梀뀔槿釛炆岈郍䧗瓸鮀嫍뉎鱋䲬朡俿鷯㽷꜕嫷鯠欅䛳颖ꨋ댥殬槌柭宰䏳爨摏匊吒근㼒귉嘢劤蒑䷯速憱鐣囯谠浨㒕妈唞桊螈簙剈熇㐽䦫彅漪岘ꑀ鈭瓿ꆽ乀㮘䈄孬剹啲뎿㭆枅ꇴ柺壣勵ꌑ倾ꟶꆆ睉暃聛㰮懥堈甅꾓䴛㾞萌䓸䊴够ꓬ㸍뉪谥韗鴟䚺禡朴ꔂ夒鈓犿踡乿瘠挢䬨拑凩罳揽鹏다䁍鱟䑀㟴髊㒠醕귦뇧䌓㳆䑔ꝏ熦芚넝梑ꤥ蛝覙硟若醎㰛괈䨐楈䰛隫瓐꿓涣돍㓸笸癤꿾峔痤韛棻媐銛钝ꃨꈭ柺㦢꠬䗩棟旷鎿㥏唣浌鯀㕵讶辟黏㧗猛궹淹㛡㒳䁰䮸童戧䵄곃危닢蠽宗踨惄鐽㨏驭購瘻哀걇慞浊翷ꨪ藷䡋獛菩菱鋿ꯀ뎕鼨䨳痼䳹ꌢ盀籼㔖洷㲾搘稧唬邽盘㾡䗦稬寠獦捐軞熆難䕁濆鐈䱏昝骂㟁㢓夌詈鑟廇們鑽瓳䄊飯놟佚櫸㥴簻㖊娀ꘞ登荳鎤㙑㪝䐍䦎㸭꘬翷字ꔀ啽䁻굻櫔牪朜䐀鋀蠾瀹䐂迉堧ꑏ豇㗾뎳瘍㳢楢宮簳毮鿂鍟䒻뇷㼍㘊㣐䀏挟䳨碽㞜䣹ꟴ㯿䲙卲醃激곧꫶埧蚸䊷噐狖溂冃櫛鸒㱊腀ꙏ錝殻ꋷ怂釰偺뉗䂞瑿爊겍닙ꀣ꽛揰㒠㕕냏譽㻻爒鱿單脠㻤裯䭮㻯㹜䂥䕠ꪂ鍥㱭돧닔䈵䭈痐䅂깡䄎蒗ꂢ䨣坐䆏㙒뉥蔆鸧ꫭ俹瑻㹰萃鷓蘏菺ꨏ垵殣葉開窾舸꺐돽嘃嫨玡梐㔂詻袢埂㜸沰ꖧ兎鶎磏㦌倫語郓㓵虾崁簾㮅䬘鈆倧肒䗔瀰漌鮁䮻㷢鴈䤹㗑錙絸㽬糾ꎟ㣷ꎤ㚑戆㖇㮁鏆䐅뎄㤇釋瓼㔫呚꯽遵䯯꓉㜬椚楽㒑䯁蟖㟌杇盟偵㰱㭴堽揼瞠诸ꃠ곃갣鄥匀날䑪䪟䎳赃㴈䊁鄖私齘丩匕鬤겐끙謴걵磷䂖꩞鈺穐镮㫵䅒賌ꌞ䛙㕹焖麸烑頂ꢃꭗ哯阂㙂刓舍搬困㬦燆咚浂㘱蒿熟髐歟敲疛粈䋠壖矦頸洘撣酼䀌ꄒ鴅氇佨宊哓躧痾㟤揑㸭莴镉꓎깽굸䃠霫渉埜대扌滻熻녨鴂藵糃狯犰亾玾䁫椕淇䁋䊟链叧愺闹湿稱瑻鎞境犾艭괒篮萷ꎄ狖肎眃犷䍮䫴叞徰뎸㓱倿ꙵ䉴诲安㽌鬟ꍡ偼歾鐐欺怂枳葟平냢䒟鲅䛗돢氈剞隤沀㠃끶滎ꮆ翠䱘潽哞ꤒ㓑㸋亚㐕놡瘀趘돿䳬㣘诔胏勆獺皻뉻ꝩ䓷摎ꬻ簎瑙龁ꭷ㸍勿䮆䣡谇꽝䄜氨돛㭯鐄箴授瑁궝橹䐈烊䖙ꎨ呖䋞댤㬴镭䪼꠾隨贿胠堰粿㞃㬛珚ꁼ鋕돑儂竬䀅姶뀌俦歜ꔮ怣㒈阄游耮䬼賰腰弁画䙷郜耑邊西䞱霖藇㘐ꦻ毷塻돈ꞡ矟砆豿恄㩀蟳淯斡囃稬ꕾ咓䐌堠讘껸㤢꿋铢䴊絼㘄岧璞迢窲꾗嗠簭作䍐逴䶞늻㭬䋻걘馔号匟鄣꨼㥰愢早禃닙䏞磜甬閆駡䗒䌓募䋮猆궵郾坻鮴䮳竾坟珧蘸꣦ꄞ䟋㱈伈阐醵㚃睽㪰鸚诎拑鏱郁漢뀅ꟙ刋䓳꒯ꕿ녪돇䃥槄꟮恷뎧瀚燥ꓻ貛㘘濊뀴狏阏㒂蒵璤峑掙蝟粦䁣勹끾鈎㳫鮪ꞿ㹷䦜犙溳娶鐃噷鐯獗蠼吞籌賤㧟氲擀搐嗲㑂镴丣靎㦏㒷ꩇ䰑牡徾䪐䗻腴奈糆䞡炝㕯騤脩鶋墟檉匏軥ꆈ귴ꌞ깗ꀿ䒱蟡殻ꔴꑣ䏰畤蝻굅蓎瓀㫆譻笜姱ꮘ꬟蓭卝瑴寱癆䦺㰠䊱薍伬덯㷾対꺸꾎䋐獐跄焺㛹껣䐟鏙㰶睟厢㮽㑺鼍禱蘴㮖堯䱡㵋㦌癊瑀㣉꒾圦ꀼ겐哯揌殯끕趑锹鵥㕾錍阳䱇鲿놀棻遟拋䪠㚒鵲䲒궺鍷㳒呧疓紝Ꝛ茏僿ꋏ牷깺阜竧嗓㜌璮揊兙꾑垃䌐䀴笩萮瘄倵茿䛲笜㰿棜䑾䟎歞꩐鏸蘷勫歿ꙿ䐟닶涋냪萒嗙䏖誱枴匙尻櫺閭萳䶧玼蒁㸷ꔳ澕너芇颏盝莮錡㷻鴖賹ꖪꢤꑰ挭硴羉ꔚꛣ䯣沣䱗䗯㧉㪈鐆䄹忢㿛䰒ꐅ鈡ꦁ䜃㻒㮐璴돮䖅㝘翋꾲軡呢뎋畸卢丫羳꾗鯨膕恔示嘒仺燹䳱堋꾤捧䇸釨粛䉊ꀃ怏銸㡧捸㶍硠腒鉲蟔귫㮻簡砜熌䈃䧵萻辭ꜣ阞䆐坹撳䩮尚薺䟓匆㶰尠굱㽜鏱憳냾葵劒怃珴ꉳ㔍槺残䒵ꄿ餛꜆醕䋻丆耼欰镟銶掾껲괉놧埏诟臡꽘㐵输竢舡掇捯晓䳵滖䥱鈃噾㸇岒阡浜睂꺋秠菦彾䔹揌迈㕶胗㰢訨ꛬ畿炍嵤竱뀃霪뀡䀸无䚢賖㹔䌚䣔袢壄髨ꄀ俙毲ꀇ㰏湒䯉귉瘇狛㵍ꖅ諩靱夂鱨ꔟ雚㫐䎕昵蠴翷篷ꥏ䴃芲건飙骑瑫籇㑎烿檬䄏蔖燭讔素莃餅窾䖇诟厫끯币䏏贠睲ꠠ鰘꾱꓃畚呾鈿ꝳ龦緂潻垇姨ꎍꪨ㝄ꞝ곞꘏菥筘䏮ꭀ盄顮哫鼘䰰笷㑌咾惌事냈ꁅ뎳嶱ꀾ꺣磷閞欈꤃꠆꫱芎㷢误齹꼖䅹ꮼ緧䎐觛ꯌ鴊魎䨩錍돱咽奞睾ꕶꎼ潱ꁟ㬏景勷㼂ꫫ돳摗摤㸈壞縤絶謂裖邪讛絷郓㲅父踛枱㞂뎱곴闛銺ꕈ㟨仛恬軈嘗ꛝ鎟煃勑䧼鐌撯玟劭疋蘿䒝毄媐蝴瑯䠜祤ꪊ㗳꨷評恫㐡ꄑ㴟鑲뎆䈤様尯㕕耒㞩碆ꏵ匨䀢鎟琇面溂篇ꢟ䏘判뀳鯰㕡堣琅ꒈ樏榷㟇谾ꈏ矤ꈱ䦝峪遢㽣毠恏陁旱䛽茟㧦ꠙ鏷䚳迨깲㳮於䁆ꡳ겆瓝皚潺䲉㯹㩄氄厰㣑雽棿坞닇刡弤筩甫炑脾侉䛺䱄衑䏭呁眿煋덬鮻馻謎芨䢺냆砈ꉵ䳝㐞䟹嬨倐㡇긽䔏胁性聓汅꟠遞ꔵ䔏氰測絨ꋧꗑ焗넯눘礕깾謦ꀈ隚傠䦵닻路跉䡫銂薍㗄돇鋺噈诶嬼讝蔜㘺䚷꽞鐑乕ꎔ蒇꘎네깲龅姉鵪ꐄꩈ㚁淅ꬷ刡帜疘䭸鋦鈠颤纻㒢灿砵䄃鈠㓝私疇䰋狟菍䡈䭗䖰鉧㐅姳䰍堜瀷ꩠ傠囡답伊萊䀍價簿猐醀䧽㦆㜕堈䝜鴸䆿獛ꣃꣶ餚ꯇ䞘꫈琁㒻㮺뇳看梍碋䱏焀顤眈䶆꫿癏㮿芙熂閝ꃍ뇹脂帅䡀ꬷ钲輾猷萟ꃉ憷꓏걦䕀閶怳뇷ꩣ莡䁨歈哳蝣窀㸉商돴㔞察筜瀛薽鞖ꀲ冭筗瑻䏣逡栻锅袾㾴䛘ꎾ枞㨸苒ꑸ葀ꖩ걚鰨琼浐琽㾞惇詻蔐䉹䓱嘂䒠鿘燽帆ꐓꋪ銂謿琕㫼讵畣㥧牟ꃄ鬥欪鉷锏㥦谌浘葿禨熀麲劭䁔櫼鏘拰鉏琽鏽䘀釨ꡨ蕅뎯斦㩅㪩ꨏ㾝䲄ꪐ嗃妠构㜈㟕岂㾸䶗䋟阀疵㼂虍㨏꯿呕靌銞椅ꁱ頚妱颼ꩶꔿ陵簼阑䷿牲玻䎈瓱굸䳸閑荇蜃䮓嚩녆烢歓꺜鰻奵魕趦ꌀ烄櫳긓ꇷ涩韫庱鐽歞澺㴆냜蘝琓蒘꒿鎚낕긃ꛩ徝냜筇獁軹狽䍫蓓䈟愼汦뎐뇛鵶奾軚䗯炸歱啎㗢砋㕩転䀣寨啮鐁껡瞼ꎦ鼾깣玧ꋘ莯迄睼㾀鶫㰛雰珶ꋬ疢㿔괉댃瀗䀟䋙琙鵼紀㝎愞瀛鐌ꢶꒅ啜㫋㺇査祟鱖㾘鰕㧺鼼ꐕꧢ噛䏛鴨㟽㟻毾䔅긠撅㲔ꧏ䜁귿泿덶㤍殾褴鱐㖍穙ꉷ긙껼民掜㮐嘠녝椓㚘㨱嶤Ꭓ茞眰㢸皀醂鈦䡍꿴吥䖄跧댹䈁鄫吆꾹㖩ꍳ闶㔖䚃譂鵃꠷貧鎚嗷ꯀ끫蔋㯫㒘寶懟踙ꁴ䣵埐分寰詶烏叼樅㡿㻏㒈ꂍ抨ꅲ꼜㐅녰䌛媐谅䑇几날돉㐌㤣藜柸鱏璬凾螄鎆䔖㶚搄㑨㐃搾㨂桲輰逡鰛閶僋㥸㨓奰䣾가谞㷾拍ꝇ괣䂂巠澿䙃榧罫嶂檹ꠡ瘢而䏈襨牮㓼䎽㢜餆鑝ꊬ奭吉곭䗸䭰꫾꭯佬錨拾佡ꄧ䫤嬁宫鲋荡斠帤䦄䱨닯跫佻ꠎ惝魕葹䔪䄕銌珓溞茌锚焋䉐狠뀚跎㕂ꓮ唃挋㞏夕媌䜌汲磂迒䨃襰擁餷蝄荩䟢咷廂ꡈ餴ꔃ謣旹雔浹熐ꧤ䮯繴叴䑷匰额狂ꓡ꜊毫냈赆鐪躢炃ꏘ彐耠䩣每彠ꪀ㑹䀀㬎㬂辛뇐䋮仴篸㗟㰯潨莒紵庐䧢ꃅ倀넸꒍罺ꋷ匣遢䐪ꮡ尻變柷奘麯铿瑬곛諐鎹ꝟ䍗䃓竸惿䣴䫖卐筐䠰䇠堂㵊꼐堳訖徣啩꟯逥瑉놅䘔剨ꜙ厀㚠鏸㔆䊏爔ꉼ㔜岀㓐㥂莂䠃幌懊砹㵧䅋匋絅㹺伡埾䰌ꏙ㠟鎂鑸㛥髤逻埗광鍰㢟樱㢝囿剞僬歆像鶚䄄䓞䰚谦瑄㫏划陣㕹䤒ꫯ柩賓騐錰盜㱃뎠䯰堐砯䪗舟鳇굻ꑷ鈌住県㳅柘稃댃꣬郓㐕䞳㯑雝铦㔰Ꚍ넡抍㛘英搻咿捂㹪黂痍塠鱾ꓣ㞛㲵贗ꔎ莩羗ꌧ䖛焟筃㶕䠣羸䮔讘菿閝濶ꬍ脃㐙伸㩇ꍽ寇㦄끦넅艅鑔魮葜塚놉㡰霑癃澋곏坡鈝沏꫽鏘掹넸珟拮僨捼䌜閹淵谴泮唀夹㬊㜍㐡攰댬欷术遘ꎾ뀏蜕歕䯄篠反꺚댎蚃㐀摔筀鰆䒿剞穲䙙男䇷撕篅鿁燃煈㑪旧葔ꟃꅨ怹냀病꽺긱鵵罳ꐧ꓿砜ꇺ鱿ꤧ㸁軳䌎戜溺㑆ꨅ藔䰧邐鍎䉒傅궪㾈裩䙉㾁鑟酳奥琵뉹揉譲宲㭸鐝哥Ꜷ꿵癎귟縆魮荽㑻繼㕯闞利䠴㯇皴醝銓㬟懘藦ꠧ鍦劐刟ꩂ䳮镅귫뀁嫹繰禠烄꭪髛牵ꍤ驰ꔑ㐠눾䆊藴瀥㓇篙蛰国簅눉栛爥녫댦悏㨝洇㨘䤱篓颠茐萫秀ꥀ㓘鴟溕꿤技凢鄠뇽幷伪迄屯嬯篿厣ꟷꗪ궶阣籠毦䎭頁確꙯惱ꨬ䐟뎗叿慺끊侄㢽䪌東赉澯瞃疖驞绤䃃狟㫞䔞꥘焬頷轐琙꺯蒠넨眢㖁㛨甒㧝箘屟䄭讽䉴媆䝔嘜껯盞낢哽䊗䱿㰄湾㬉庼塪㗋犨겯䈋ꠦ翻㘟䔀牺齒飸긪㷑梘䔟ꋌ鉵꿇䞔䗍听痵勇間喛ꀺꉰ集碼胘语友濽㧚篞ꗆ椻瀙꺻掯牠겳迹臤秒葝ꦍꜽꤌ羱㚑萯杫悬馰䡬牂괁䷱溓㝾建擯眭㡙甿稣棉捗裔沅闫褤ꪍꀡ鶸䠁뎤璥䍬疀꘬ꍕ琮趘䏳赒焓㤇ꚳ䑷毐榗荻寸痞嶠究叚㣠疢鍋贷䓎玸垌掌髡害峇話蓛녔䲐ꘓ旳簦俌ꫂ闀砞㘁늁䧿込꿳察盛煻忺늅綬瀇꭬銒闏燁돾鬂䠚㷪㐇ꌷꏾ箁㭸갖鏷词獏謾慮追瀳醀䛡㸄㿜尢蘮늜닊ꎇ䷞㥠掄魉矜硞藱ꑴ닻熷蠃㬗燭揾沉ꔎ霜灍柋돆抑酂葵ꨋ䇼駒察穧䈮鐻牻㩜馷侽達捶炿堈녵㚉贎歽겨諷肵橹礼䫹꿤縧墫殆艣赡璂㳾凯鉊葟ꪾ脲㙃겉鹩忟徚撼돫擲鋀蚃䙯笇癹㸇呗玏눝ꟶ颈㟎吴濌㧟꟧佚簌늠䍐끌ꎆ䶀隯奁綼䇪㤭斾㿔憽砏求聁ꠛ巸䡜垤畐咿飽淆Ꝗ壑怀ꝳꐙ蔝㘝犁廹鈀䏩猇㐖厕긣癁乳ꦠ䠭꿠吰荎湦ꐅ꜈灂霃恰筧獡锞瘷꫹迿龹鐋ꕪ낯輺㚎끲寥㗶䟸貲ꆋ喁늋鬃ꗰ䶽䟼䩐錍歿羏꤅舁薽㑸撈荮㪥䇺㑯椂毂瀀屉㓓姅笁髾놝闫鏗擞勤넾秀䙶淸戬璐璇鑐鑽朹䅼䔉谞碟籘닾댟껸㶈ꞟ鈫璔唀韣ꨡ査㾈稰覭珣㫠㧤紧皍郀䜓揨鎳豙揕ꬠ㢺ꨌꢼ蹷犭鑐ꄃ磟荽䆊欑为ꀀ萡轤糹疽㬆萘㹅竜問괌鯻䪲䈂瀴꺒넗䲕꘏磡ꥅ꽄峀㧔荩呐鉰譶翈낋㓎栎飁憟鑢騣ꕄ꧝澞䨞㠴玙楀訄냶駮犳鰆넋灑莣烥惽끶帢㮊鿏ꆲ䒯匽籸뎍渉兤菐㸙暸噡㸱閷䨬旐䶧鑆噏㘼㲏녣唤䀤愀汘ꔏ㭩縐㽪撹鮎ꢇ汧䌒鰖꣍껬觎淯逝犁ꎾ犆焁ꋗ刈갲羻ꦈ獞轸箰㾎峔排겘㳡䐡醟㥷䚰蔡翡㿛䈊ꍴ鈤䌼㯵㔦牞ꌇ꒎鄡꿂翁끟槮蟝㔒䭪悿굂峰埸矏斉㑧办蛢꽟櫉㧑ꗹ䇁掏摐蚂굡꓊齻귮氯忰鄶麢兿窾㻩㠃疲鱳崷晱靽檲䩸꫻醷矨爠䂀亁㩺䝮围埢뎨擇댏还獺䍺稙䖃魣卟凼灐疹㷱鐧䰛끄駏䇼熝궳㠔崇戸睰姖胐睆炵돨士榸ꁯ筏瘐㬕榄驥鸞寏勳贇㽿贛戕ꖐ揚鿜냾錾䙐䁡滭㔀鳩浟ꜹ敟咴嘜㢬ꄾ硠㵔帽鄷ꔿ㐜琚䗘蔷꽡廌裒饛䷾䏌䬚栉꟒㶋蹮愭䡵㔮䠌ꎳ宙罩鉕拳ꪃ䁄䐋洁鐁㐨膑閁囹ꍿꊩ弌滞䑘攦荔橦ꈘ鑵琏妊ꁋ鵕넭良训锋柮寭鲼贠他逷誔桱绪跙莋㸘烄邛䅹锞嬠鑴瓸䶰䍌㔡箋討㔕塊啧㑗ꃃ㕗站껽㯨谰頸겁叆녺䅉匈秲㖉讠귯篳琀犭궃㛨酬矬䶩蠿呆ꛈ㷯崞時㣼ꎁ䝱禀粋㰂漍乖걘峖扴獨焀㐣懾稄鋘搐憳㡆㐍䣑猆顑孿揁ꏀ号舐닿明銓ꌇ籩䑲潋냏墄䳠鈐哗猐摑唛窻䝢觩畷ꑏ䑇軍꧃놴䞈䄞騎簜㭯缲㣽昂ꝵ楅兜蟈叩ꌟ㦃薊꾓꧒爥㡷䇏덁䲥㡃䒇㗣觵孠ꯎ雓꺄ꬿ끍ꔌ只豭铗덒奾ꭂꮣ鮵緅邫ꏱ忶禼拏꤉导ꧠ矂舐晝兡괖㣞帪䇰洝掑眝燽꧑螯㼡䏞䅀旯揂佃类꥿䐄鉆낄嶮ꒁ瞤脾굤爕鐀䌞瓯鉁阣澋鴀㫟阴鯄嘈ꃰ鎂蕅丫㐉ꟲ豾㩈눲邁㪆謘㔢꯭龛騦ꏋ鏢㒩궀笍䁭荣鎯䀯奦滊䌁嗋䗄낈ꖝ償繩胱㻥埋ꨰ䁐䊸曎駿旺귲㢙鑀ꁻ劰䁎迚늿豰仼懦䍄穩藟僡걅꡶꿦귏䦄紭郳跳罶万㛶繆遤乙꟣갡登ꢤ燌뎑衫鰠鋰塆笕鵭栝鮶꿣鮐耐籪艃ꕢ稅川鍃ꯞ鍟硠椱嚙㢁䀦栙寠ꏢ犣㿯䏵蟙柟咂洂䡝灼㛱䘱꘻歡仗嬯䌎㒄㴅䒄ꐚ帿嬿㗯蕾嫍桽鳫㰃ꦬ諼錨雀냝碆ꂍ蘦椾鞛㴟䝱炃㻐䤙翕꼄梇돪剿刡緁Ꝟ釡뎇崔ꆶ鐊䣄譯銖謿꧍颓䬐㐼꧌柭䑴奈琂珳婿穡눺畴璐羝㧉礸吀嘼䩦䘊Ꝼ䗄鍎幔ꨶ膱鑦笺ꢊ輘薣钠緒鷒窜茷蕼珦孳矄痐徃㜙菂ꣾ뎝긅鰟䆁㑪剷巑䗝褭硣口揆䦺끤䡐㼊嗮灔㟟豏雱㤚䐁䞑눁䈩瑙豱댳궤谿㾍㱘騜㡐蹁霠銻䒈덧ꯌ娧蒨겵冑诈㓽㩫廝踖餋綰璽癯䋒鈓덈浩ꋐ䳿꒤娥汁㲶ꄡ繃韄痯鉂詂禌阿ꇠ柇畃浀猾鮬㹈尅㘚皌ꑴ嬰蠑籝聹镳迪虹琗擀㔳瀸猃粝嘉鱤㴂ꋁ铰㧚깉꽣餪눓摋㤠㒩钲㦂褑䣸㖼ꄫ㔗㙋黼菻緫金鬹辪돰嵜囖猲郯缐㘔忊捛꣰䬄謀霅蛮侭낯갏拢炑痾違辕腭墰豷蚉鉽䜲㣥꺬鸃䄲䎓鉱爞歺䄀峭崮暜姷䌮䢈㕷妥䫍呛轻㳐蹁과䏮꿕氹肝ꁛ錦懭靟湒髹㐞酼蝮萞뀿㚸꒿늃꣕괯䟃嫹㔁錤秃꯵顄ꭃ氛厀㚢㛜竃걹勻ꘈ頣㯀刱瑅꼅䞀ꂨꙡ潀㭸꠶噦燽曼㘋侴돨ꗞ㖂늾뎌䅮䤒㷌汨驀腣갠㴁끷鈫㞳ꯞ数鐁債㹌㐐韈吉倜掯ꌍ鍿댼낇㘝璐颼㰮댂镁窺䀕㧭鏴괃賦䒎剡痷㢌껂鷍䯿洈锁犡㭾䘋䥛㦬垻髎笠逡걸㞰訒縦菗訠蓃軿ꞽ䄤厵修屙嫖嘀琄蘺뇯燌喇宻ꮨꚻ뀥笼锇䓄肦꠼詶硞끂攑鷜ꯃ蹊蜗掁䞼逘㩵䲮䪳小䇽誏䀄㬆㓬겆浕ꍞ珊蓧鎿勾齮趝ꂿꨗ伔㰷䂭焂虂迱ꓓ怍彘ꓦꚏ货抃㚡䓥嘉녃季霐屾爾㝻ꋱ䡥貓箱덬㝝畽넕廠倲赯讅芒獹穴齭㸹㐾峤굈璂哦譽겇㔋刢堗甁朏靸䫂㷧鯀獍各䯀뉞㝼珈鏡峥㖜袈祘僻玗私꒚ꏪ嘫灋ꓩ돏껆㝇䠦ꏼ濵鿤䲿ꌭ꺄瓀䇨㓷驚箓端犝䱿㰆胬菞偟㼫䯀痠賅粉䑴羸禲㼼珱ꎰ傝꾷䆉㠥璞谀㱯㥀儅㤿ꚇ駿깟䐴䰒覡娠뇃ꨟ憥玲䭾㮠晢略櫇霆㷣瀎糧茘厜杧扇㗶꯼ꇵ䁧籘茍갠ꍿ㟑눐洫ꡈ獐瞱놣蜃僰熾꿿鑊갨㛇闥ꥂ㬍㓡馠鑌䳟蛎侤ꊆ侢駦㟧桟唶啱兴瀌ꮚ꣫旿㣃䨑琞傡鹳다瓫尅끘鑘灞覟罐끀ꃸ㩗谴浸陏㝼浅鿹䷽萢澼髚㳢痺漁攏頷舙咷岧뀒㫠㹍ꎅ㼁佊厜槲㷣喿ꦂ㢗猃㨷豄鯾阞礡膼㑣抸跫裔沍膻扖䄆깜蝁ꎯꏏ诀皿铽簹䍺倥瀅㮳䨯㝂굸狈ꮑ姞吂ꍸ縙躬销鲴龀鷨娇皧䏮ꘝ鼜㮿骛蘉叵㰰㕷旙欴洊꟞䃓阔桞勎坒箔䈙倔蟀閣砐귅槔泼댃骨蓏䶷璗䳑镫壢椯㫴䣙忺낂鱸浐酢穹锞䬨㟂撬덂鑞钡期괄鶶䚵ꚓ鈗烯껿㺌꙲铺趡含䅗㒮渚栈䴉㣼谁恒ꭗ껬ꯟ䉁㱥闏㸉ꔐ꧵徠꼻孀㝴鍿詹怿茮㓡뉙ꍂ䆠ꈀ㧍谤詰䜰㳿揃䳱ꇑ갛篫鍏㺱騙㯼꜅魖妷鰡璆꽞甿䅉䇳㜀簒乿钗关ꂁ栶ꪈ嬚粀谛䱿攟馁槸䐅㴀䙜軌觧铯錿櫁伆Ꙑꐠ頇禎釣酣꾼긒褒阍蠫䯐䊑뉢㵃馗곦厯ꂇ寔挢㝂ꗼ䮊蝵㧁琔据叙閞鑹덱ꣷ渭䐫䒈翀锟翺㥵哳忴瀘䬇腮轥㓸㽺簑㧝㯀豰厰䷢ꜿ㰈ꗥ䑩鮫䉨拣煝狻꯿賰籉ꎳ돟爽눜礂㽱鸈稥孯鰗唽鲜ꚻꕪ蛚讇迏捯抮姞㔶㳴㜎ꁎꏇ寷猁덁괻䥶ꫠ䠑뀰実旀澜珁呲䋅刖錌뎇狞僽玹ꏱ褆騵邛ꐎ蝾㓅盋㠎ꃙꀕ螈곷玻俙篎䀒兮堼꽌箕栿㦛稈鴎谥秷杛굧녎奣狻䕝갆讝洣ꎡ꘯煽ꯍ憐䀟穚堌돷ꍀ饃ꔙ꟩嘦疾毬䨵㘲赥Ꭓ戙ꓘ鎱䳟泂酑菿Ꞿ㽺唔簊偫屙㝁䱼괈긑鏕㑏㳐뎏䒰磻㾈鬍䯡翠蔰錎枫吻砾ꗳ蚵诡鐟鲩刭载㰂ꏙ甾蠓ꮃ訐伭倃瘻ꂈ縰꿙杫䫶铭䴚ꟴ굻㷬ꧨ㞀銟祏嗹䍷ꐣ胇濧㱏匯茐㭡㫃꿭ꧧ䡥杘㧿癰㒇꿲ꒅ裯ꖤ鑋㕰谑늜㡄莚笁ꈑ菧걸ꃟ辻橆ꬋ榺於蹿洙䝜远꤇坼不旼悀骡梜犟䖇ꈉ棂ꈾ佌䷁蕤禿䕄ꡢ怌䷺䎄돸䋺貢獾㠐鰟꟝籃ꔿ揬钥緂뇫㨖帘诧㱕㙒嚈㫿蔇㣞臖揇導銎埠㛿꾔錛嶷㰀䌸㘾㗿ꊆ㲜곾襙谔厢脎贃㢇ꘝ霮鐷株筸㗾꼨㮄꯺ꀌ豯䀻䬇뉝鑞䈶㕼叠旦萗摀뉏㔙넃鵨儍눤㱏艷葭揻䒾㭴砡鯇䄳䈁椈颢挸䧾꣊搻돫嘍釲亗玻㖋绢窯䞛뇮碼㧤ꔀ踋䌭뇠桓ꮗ囡께絰鶜雰繫稐摧傰獜䅁꿴㯨䎴矧紾ꅂ闞搹갗갈懋徼擞㻾祣皈ꣷ鈆歇ꋜ丷䕌䜻耮ꂳ껨砟垻갏瑮颽뀿ꝗ䗗굼뇯鮞据辀꧹꺎㻇驀鄟洘덑㥂禂㯨缙疱黠吠茞唢縷㘃减堰垷諩ꑯ䶾䌺ꁩ茚桃现鬀命煿㕾啣毆꒗ꏜ諏儯㙁縻녥꿟鐍髗副䓡汰뀴냅䔀停韀㪏㐽漟梻䀍꘏跍翎粟䈁劼鳻齸ꇷ渡翌璤ꝯ㝚䀭鵲㛹讐뎋艾愎눻籄䡝韦ꈉ谣㭠錁僂䀱㪚䨨蠎龗欇芿곧鑵䯾圹㾤䢛荎呰治㜑꒖僸莯鿟嫇늂妡栴䬕㼝ꨒ㓃屙揯櫢䏵ꫛ踓꘭记拨䈌䬿곽꺂处蚖ꏰ걾菜괞㧑饠䳍齼碛㩆䎍㖾敃돩䨠觬鞓勷图韤꧁꿴ꓧꕏꌻ流ꁕ加歄ꍫ䈹奬犴㒸鉼竢沀僫꼤ꦕꀧ取睆䡠祓ꑯ礇鈥诃旰鞀遝넸꜀鴆鈍垖綬嬢嚸柬䵯꾗瀱㱜䭀䅿獃굼隉蜇䰣厠㓷漩ꖼ褭颃䇇豝ꟛ究營단磷慼궩ꮡ苔蕧ꄳ騡ꏁ贊紸赙符璷꙾突驹魼縵㡏鐴鈾鵜垹㷯깛軔毝䮷学舭枡洅㽵哉ꖴ巽珖귋欦㫴碀渉䵢樳戲灓镟㪴䙟禠㐵翅斿鍬质耷㿹櫙刦鐏涙赓剧硹奺籌箥谈榧䝀㡜缄冓䄔㺔酸叇䒬锜㪼ꄍꌮꧻꎻ鮱啀넜秈䮡㠞䷿㑙鏇䗂魾䛱䍑錍㬽䪐窩藀냪捷嘁肬喽賀鍠嚮恈䨂䇽䷵鶢㐚卟鋱閙绐瓇臚枃验嵪搠圿㛯눣裭갈䒀酠捑㟽叉덟㯟ꐎ갃尠㜽碡沇㩲ꔇ䙇ꟸ㳨뉏驂㬊ꏼ朋瑆ꀜ搇揂㜜㐆䎃尚㧪瀀ꕈꉏ㟄熉㐃䄓冶吐䱧閁塁긹䴄꿸귝硗簩蕰꺁窀괚㫰ꑔ寋泟鎓鑠笄㩻䇺菪瀯攧䒭功簽䳲丁踸選䍧㖯㗢瑉ꠚ䗸꨺碫䯩斠埁溿㭶䯬綨鿤魉烟躦簻꫰匍㙄搙侾甞尴ꭁ䐌䄂菨㦷鎞璠꺕너葷㸉䧔뀞㵫ꂍ뀣线닚ꚿ㺽愇钿㒝돿癱㷼ꏹ꿃瑫闀䕐登꣄䗰輇祃衬到ꂥ滸瓲ꔡ㸓睎녯黯匮呣氢꺃嫨鯠摛瓗㱠㘠㙶껵鸙頕羻峇銾䮻窇㡽㨘緼羸ꪱ끽蹟㖀図㱡鈚䡲詶斞醹䁈㒞곷걗㒪茱挡ꀣ꼼䃾ꇰ꨿蝪ꋆ瘒娻䉳㝷惯旜堸鱦撕夦賾꤆嫹偦㾔贱㒃㭞넼㱴㗧㪦鿬뎖冂丠껂늤囗覸頿꩖磽匝粻㸍뎞뉤㒜娡ꂼ汄㚅貜䗰끴硯絉茠祄瓼㤫ꋻ羟簟搷喒窧㮼ꝷ鸯㸑㽇괎䄼瘟甂嵦堾䰌肃鉎鍬局鲠䗴琕䮓䖣猐ꕟ瓋犺ꟶ懓殹寳嬈斑겂疐댘곀깗꾰诨䠴賁㥄ꬃ廙㞼齠喰迿鏢ꥳ鑵䋚凴더牆Ꙃ鳻獀㭬漲鰦黻筠댒僇㜭갤洑Ꞟ蟢鸙炌熄ꏺ낔㠟蘠垙搧뇝湀汴墆蟾喟莜鯸茿詺痉䨖ꇶ誋㢤擎㚳秸㗂뀂㳧瞲鮛铥唽貣爷䧺ꇴ禣ꢐ㪮菲綧氅䡢㧈㾒聃㭈蚠顖瞹냹㸳ꉺ䣣毗摌轿廳㲖놰翿澀篹圎㨚絳㤒匵㾐硾덚壢颠礶乚鿮茝塧놏彍嘾鏂㦚蛨俫鑰㒧咼匋㶌ꉬ䋪疪ꮐ寖䎀鐇沺錘崛뎪Ꞙ魸摏馹긊䦡籉屫筻ꩵ坱㯥䝋닾蘴䠶乓啯材늡烽桾䢂谺迯鐙ꂏꁑ罐䟹㕉敦綧呧㷤鈿藹괇㘮舂達诏恑轉瀻龅䃠ꡈ鿜ꚷ䌎盾㗈劚䞼碼垌꨽讯竸껃㹧꙱扬洼㣘窟氁犌䄗倥䀬聏鰘䋱嗤猂鷴鰕㘽譌䰮擣駼㡋譹넼衅問䟽捏鯪걽䈿괼球瓗镐亝灃蔺꜔㾛䠚峰涾枞氏䓽儬荀痷卜叹䒲效涼䃋갉莓ꓤ蚱㘰鰃臅ꣾ賚ꀸꢿ寭ꖝ㡹怄鰓唩局芤氏鉂귧睃ꨙ蟠砣蠼䌉斒凩䆉꣯簰ꀱ鞏鱡剳鮥矉ꡳ餒釩䲧唹響돻㰶㣱鷹毕鉇㩆戰洅㡑岑鰊㪁羗괮鎇彚旾䁤僢俖돝憷邫瘅㤻靥㙷泈꯫嫥䡟鐻琎녨雅珙끴鋚婗뎴簷ꨓ严箒䋛㑏䙰燝䫼颇鑞踗填䭷꽴貿氏䚋ꥒ稫卬毇丶㦡㘂㖟儖阰厃곷䧐摙ꭋ㸉㳊迤孻池瘳瀘ꥼ䎎跻吱醜ꭟ啬네ꫂ怑䳘꒜裷璆鎲鎁棿䶚遟鏽㮛䪂ꅀ俻㺹꞊蘈伫破毈ꆰ選睽䳱蜦ꯟꠓ䑈聱麩냾䖇ꀢ皃㟥鎈ꗢ焝术끸诛㞧孨鵗叧繚摱㬍拡㙞Ꞻ鲎金击暷ꦏ鈶辋糏嗁衡鋀灁飧䭒ꠖ䐓鍅瞎뎼㸾ꁲ叐㷏豐䭱瘾焟㣄冈꜑尅㑻魷䎽鉂槎㠚㯰蟰㭌㲞斟噛玳冏鰿篭葇萏悠㝜㬵鹱郚䙃攼勨꒝烯犁亗秓菓㙏摡鏯닞攎䂕ꐃ巅逜帯ꗄ咿㱾깵鷱騵袳钇느닚㲮㽿曟稆逈箁䍒狽簃㯢戋凚䟰䐈疟勡淼㢟鏧遃䡿㘏늍璣ꒄ㝵䇣韚螐哦ꊯ㒀곷꯰ꯡ船漛䯐ꌿ调羏匄䀏蠀㱣苍菞璠곭頟匿ꀞ㣲ꏰ臄猕瘺ꁿ列㯶ꗷ鬼疣煝䇩箄盿䈧댊䩎㟛㞫澆긄ꦶ黿瀗䱺蟳녰皮䫰䱉ꡘ傟搑㚡㛜꼹녵烖衈梷걧瀑ꢙ挶賶㻖薞摬껩㖱ꧡ盵䶃㳁果袸䱀伖㑤良꣦租뎫䁐珟灎为肽ꥰ㰱뇦㕆ꮞ琎濟䝏巡择蔃瞑嶁ꌭ䷂肁ꮜ軥箻衴ꯙ䙮㝫蕱㞍菋뀇琔穇手㟜松䖆蟼搉肤樧溎骙䒅ꅿ賕柳笧鯎虲镹ꬆ郼栃屴䬼鲮蕜遷朵鴩ꣻꇵ瀆歈硁驣瑴䩶䧉䶮蝜鴘珍礚箻䁶哊侐謄玞錟凹㚌䌁眡㱉䑨秨璽刷䇂ꊝ姦瑐轄筏䊮忥笛ꮪ谛ꯓ曻賸薏늄겇鬔㳵Ꙝ宴麖烐낅낍㗽坡横㯻関覂頄聆끒棠ꉾ꓋峏咼㘛秕髽ꤺ纃㠷姌㠜玧駚剿䬚秀龮泾弍赨ꡮ긧蠣瘹䡝蔗臄辥䢖䍮䏓곶攬贾唱㠺滁哶㻴葜寖㲊限㖢瓇㫛廷䉎㮓謑瀓䃵獸洆䯽效㯏魰校ꇔ洽㣷嬐塌柌匦瑍놼緊㝬䞯悦㮗䑘嚀ꞗ狽鑿䴠㧨㑘괐舠伔罄䐕駬瀩毸㒸萞鉤耳돰ꂁ莳瑜氏郑坡㭶ꓝ눁嗗聃㶇鋿祄洎䖪ꬣ尵鞰殏擱殣煒ꂔ嗷慨硫捐鎫沷녂㬂䘖掲綟揸臹價焾萀夔䊔彵峯ꊣ괝淃㖆넄㧏ꢌ踸僮鑾냃鱐㢹爢滜꩏錯跪臅ꔢ㗭ꘀ鏰鰀䜞血矶ꙷ哺䮤戇ꑶ䜝璂牉꾐㗂瞞賓鱏嘽煃㸸걞胆葉鬸醸啋畃㑼镭哸ꨪ䔋굲你鏡ꊴ骂圙醜㿻璘拦㢺拿䯪㫽怴驯樿朏귀旀懺胳㶭宐究䙬뇙㱇䂩㬸婶䁠玉疢䱅㱻㨠䃳馴埛鰉ꔃ兤蘐곶䨂谚㩠原䍐堛畉ꇶ姼鐐䃑譢鿭壁蒃峢性叮俁ꑀ脽畤燅ꮊ甲途濧懸㑍眂泽㷬뀧ꇋ墻粗矯囇댁䔅ꎽ篗桭瑖ꗊ䈻㱌㬁䇀덎肙髩慅鋣獽돳哹㯈轫㨧꟢潀㽹꜠㸭䷎崋髖ꗱ婆껺㥫귺革琯典ꡒꧢ毊䊕꧷禳鮺䃝霘꥜ꇰ꛴䛭淀蔭嬯牢奣炲냪吡琪悿㴒㒴㪻搂ꝫ瓳눦簳뇦냠赸䂇鈚峦ꐞ錄诟砃㒷梑ꄲ넴䲁㰿㲉呰呹橄ꋟ渹꿻琻㗭뉑猷臭频樮躞璤꒯吃髵ꉪ덑䜂揼皚댢䊁出ꍳ䦍鿽纻鼷ꕟ蠣珦维恺꾪䟝䠬ꑞ吠玠걁颀鑍枫㡀놬ꠐ陆눃䒔鬬枏忀괊胿㟃ꩈꦗ窚ꕏ璣狨錝㣺ꜽ꿯䐩秐끧啖댑껦涋ꎔ痕鐏ꑿ蔐䟍坝갈骐ꓨ毃呤䶡蓁炝炳鴡縚㟡㞼擂齠霾䐁偿郊㐑鞌㵰睝蹚놵꽿蘬嗧塳䓆䗯僟ꩈ䯯憷谢蟬䱐撏篡裴㫘䬀踦ꮧ浰蚡詨粷䦆司氬ꠓ浯瞹㚄㝎䅕麭㸻启ꐾ俯篦涁㸠匈砰玗躇蛑㞃羹㔙鴰駏諗䴏椲㣠玬꼝漐衡壘揱꿂凟䘐㦙䀨寘链呀搫顅꾉㶍㘭㹆擌ꭡ掎㛤疼녽谕鐇㲣ꖱ刡㖰縼ꪛꩆ䐙礌ꐏ曩岛缻鵽釽屋㿨蓿靚唫덉ꡜ诫귏뀒騠䚝欦ꇠ圍㔌學䓭ꍧ㔯瑊矺ꁌ櫚憒䴱媍砰鉅䆁뉾䤫꺰鏘舘玽剦秖ꀊ嗧屠琐楎끡鉗㦌騒ꇰ運讳剉귫恾눐翮琢蹝낣蒬喍淁㭼㺏㤘纤莇蕎뉱뎀ꚍ鋿糮润닣䪀냏畎泂ꔀ闏䰧硄渥錀꿊臩㝭䙦籢肜稶扞洿龾䘥耉鍥㳻槀馜ꀚ牴鏙齁婃怭蒒惰罤拶馟颂征棟ꍱꓮ魠眸儋嬠宮媨幘蟇兝縐궅꬘㒆罔ꔆ刪監㑺䀤征垶俼ꪹ煐鑟䌳ꄡ踔寚垉窏ꁼ독辅䄍藿ꪙꮤ啚䍼嘤盵㒊酎㪁梫槙珎䱊珳䋵鯂阏狤ꨖ适㕸蜁Ꜩ䜦毜迠尠哻錢呁㤡鏒蠙㐔鯘莽烩늶䒊㭆㰀搿紏皀눂䂷鲒ꄚ妩鿐縮뇝瀂놂雮䛣꟦琯讟癀鎡ꜹ㧼擿䆄개䱲酁貂돹鯹阃瘫毰毀Ꙡ醾瑏뇱꪿䑗守搹㒯닣瘹㦔ꈏ䇓鏜ꑟ钿疟獽ꩿꘓ갉瑿菐猏걇湇冚㬪判倸隩莲䳧㥄ꏺ缄객꾲㳠蟿㤻歃閏鈹ꠃꄗ䍖䈁冿㡅꺇䝚衎齐㼹軨弅䜇궳뀑旟畄鴿獌癤賘婯锄將㟩屇ꊠ闛걽㑨仏鐈佸厝荁飿䆲㺕㼤瘶齿垩钍㙽꫼ꠗ㔑㘶ꀜ斞逇簝㦴㥖닫懩涘ꬨ虀铁㶿㒖演扼鐟㵏ꏿ厬艇蹋鋀鞟诠薂ꅫ嘥ꅹ鸂襎䏉垼鬮꺫檠扮㯹瀁㨧甡镎缜灁㑘㞏䏽垴䤐菲睍늖拻簍㣠佶結ꋏ䡟ꐢ癀䒣秆緁輯䴖㚟㴌䄱Ꟶ胗喴侽ꑨ䈵礤䕸괛巠倹卼筝閏姂渀占ꋳ䟯ꝭ誨냾낹뎎꣖蝏䙏对謲늮너㐓눤肷鐐䤋꫘ꆴ津ꤺꞂ㐇敾篣㑘兲叞迶龀畛毤ꗾꉠ拁㴤그㷰跮揅傁樇茾謻㝳꛹粱ꆥ窿葆㣏㙨渻㳯꬈蟱恷鑢僑滞祾ꞗ棘濜䍫鏮椟偺潝垔仓涴賬㑿埠呼氵跳䬰㜺頗䋹斍潩鵸矟翼掟歕㒈瑟妌㮴謀넖騑ꀀ昧暂ꐢ洍ꀌ髞鐿玧鑨瓼㛆煁劒㜠衶菓䴦淧뉽羘壸ꕡ軑䑀掸ꢠ꫾곤茍祥樹㺠㶥彈濥凸뀣鬜犝佄䲰摑깥翅㡿嵫嗒運鲗春鄀㐀䒄姃刎㓥㸙㒫焩ꚼꒅ蟥葭篰鎨眬䅜囁굪愍冶鏷鴨郭夠簘㴏逕䐛鲥箆膬锸澵驽꠲忳衄㭸獞逡䄜飣ꀘ꘡簆䳞뇠煀瘺ꐧ棂鐤靓汹挠㛆㗱叾磦妻纰貗㜿穚낼䥀䡞ꑲ䃬ꭇ㹐煻蘺䙫꿬釣㼇穀抭雃漹댕锕㐹霍卿䘐孿浵낎䴌㙲갈懮墡伢愲䇭䗶㞶轈率䙊渟灹䬃蓉柛㣇鏇꟟瀻㥵댂苵䐃䝤ꉘ嗭踼骆䆎竾榫ꭸ篮ꑽ髆溻䘏濯趔垷譸냱䐻涉ꚛ骮莹㒨䊘㤟醜惂깽攎㟎䰨ꖮ궭莣담髥꿻㿽罼㭾酠漂援䗖磙鞭韇艿畀濘㔖ꬕ僨ꇞ棃䊱㓫끞䭂ꝳꔭ鯉ꎀ䎆ꏋ㡜Ꚋ㲌餏塅佤蕷邍清茷㬁鄝ꖳ枋璾傏劆紽䐊謟螟䌧丷眑笜煼ꐄ忹䦆途ꋶ喐吼晌㛰㓺秊诋蓀䚯꠽歳齗讵㖹莜燿醀嶄敳䉾珻㖺陃䕱爁鵤笴㞃䤐㸄瘐镮㿟傉窮㹯迏㲫缰ꨧ㗞豥窋玜ꏗ虝ꑃ踇坎碝䢄ꂌ㔺豖潿㓧惢굥矆꺱怽媔꒓㸮遣坄懶鿐꤅嗱屳觚壱孢琅侜趴岼龛돥郌㝪䡌蟫繂ꁓ叞貐劏白甁Ɡ怬嗿謯䱎겣鐨撸剶ꌑ㶡ꠈꦭ胭㶺㼊대穝돀鲱献凰礿鉇ꞈ긄氟遀裖높砡㣃䧰頴꫑낷菸ꠠ珋㡀䥭餘䉴Ꝩ꩷斾꽁笎꠆㖐寸倕鍽腡趠拊ꦅ焖龌灋㷺獀圄欋蘁㛥釒䱇锘蘲瞽뇒㞏藧鱕悸䴯䌲䐽䊌ꘅ婈琬꯯鋟阱㔂编駼柪㿾䁴꩑䏳員簂䜅囉練㝵扨醀瓛气꣬䜋駮鰨鋉ꊂ뎜㧷䞇䰙殉裤籩㑟疝㢲䘊拺瀖灜号愾瑡瑀䴒㣑뀜ꂳ䒧萳卼燮ꥯ籂瘼螗泈ꅏ釥龆㤏宵淎砑獞裼㗄淺鶖鷞臇䍳攸兰乃皵㙾笩䠈峩琲鳾䠛㐹㓴䨄䚦獕鍎댠䱅煄㯴阷䞯㒗嫑늰猺갈ꋗ㩎寴簉爫朠韅訿꿞淯桵综篞䓟借䯽깫䥖귨ꠐ雦靆涛榹啸仿牚欜ꕷ千爇洵ꤥ苠䱁鋄瓸啬犝ꋰ㨎돴扈㬜剾눁綀椻냹ꌓ臍俸䮳畑畨꯱咟峞䮔꽠萮史譃꺒㚚璢돬谫䶦꒢毅敁Ꚉ縵茤괫뉭規舙愅詣譆臷埇布冒鯌㝲訩枾欗ꬴ瓗擻錝鑅壷藰鸹頻鬖裢娧ꥷ긦鿛縚辫㾶嗹堟粺䣽钩䵽埔䭁愁獦䔻薊刄剄譃節錞덽菸ꥴ닾䡣礁꼩㒰煺鶽㺟荏ꑛ脾摾끮鑠痿猒㦧疐ꑫ檉臛ꯖ뀃㥤闧䁉盈덱䀽痀磇䓢艘簟捛宴炟痕㷌ꭝ泈尟검凧龓牁梷뎃㫫鿸須䢇铏郧㡐뎕䀅꿀漦䪆澑皞鱅㼗弸倗悇藿ꋺ䴄궆嗭怜趪䙆걗阌鰷뎦ꗭ蚲䲁䑨偨埯隡㟷䁋梳藢ꯜ鋁ꕵ趯Ꞌ鵨嘔눀纂겨偁ꃞ戶蟺闺噼骫勱疝乢煄뀊夘菶瑋籵鑟䇚ꠃ䀏众낶亳毸ꕽ胗㹈㲋闚ꯉ杚誡䃎勴茋鰐㿇懊寐剸搮㛀ꒋ㩿怙幺讫朗寵稢愫䎇ꋹ䮷呈擜ꎣ璤䌎䥩ꔅ䕻䞐긆閏瀛䕅㢠询趣珻敷峖㩽㕻㙬ꋭ箹䲴诺㿿偼煼䄘迲㠝鏉锪勃魘磅䂅锤㘋確豆ꚿ㑽㦌꼏姻厸㮫殆䕱鼝ꐅ姸鯓吧杫章煑纼纹鄋녘絗㢀镯痵㛡䜊嗫栖騞衠賯䍓眡裻눎鸥陡ꏠ鵘㚾㥉蛼㫻郖鹳鞟酷ꆜ獰ꤾ堀竝藴辬ꅡ㕺蹄磃䡾搗냄䢫䴊澓酡簾罩㳛珎ꂷ葟㔄靄닀䭳䏬蠘ꓸ꯷鉂咻㠁㱱柤꧰㭋菁璊㜻呂䆆鈁註ꍤ攚㐀侙㐄꡴䡃䨚㑔挶돞馼盻鳾鬟诫㢃赏愿뉦璅ꩻ礔㠆㟨㔳芒锝箼㜋䇠ꎄ倯節䒎転禭闥伮䉊꾯鱖㕀늟燔㪇謴鷭右孮癍隙蓉㦉脋꧳걋ꈇ閣猞珿䵳ꓖ瘑ꤿ䮠爑㼂ꌳꤌ洠鈅恌噥芄猝簁뇻搭格ꮠ䶦昭굀끈靬洒갚菼㕀ꈑ骛䁛剭护姚돻굣判㭠甀䎁䃈꟰ꏲꯞ狀盥坴丈藂䊯璘鐇抮錠귌䵬㕨簘顃㮽福㫾穗䒁㴁橘鉰猞哀皿㾼㴖射龌㲣吧獗销粮䢄ꇮ灋꒎瑙坽㐺꺋㤄ꓩ艩逸㰏荏锧柌낟俴鹌柿䰭痱䲺㖴괊惗夌簩戮ꖮ俱늵ꨂꀍ䆓ꏛ걂罁豦뉷ꉟ筿犭ꏃ璡鎎굸懊뉠擌괻枷鸸噾䫈賁靱玻Ʝ坸굞ꕘ㛧聳䁪秘骇䂇跱댆着業皃嗘砐孬ꍟ㧣馃筌ꋣ仈㓐屫㣪軬诜놲壡䍬牢䏐竈㢰炄㳆䔓䀻忔椝篐觝珚魃䈚䤨㗊烀鯨䌰呡掿꿧䏇갊닻ꯋ䑢酺犿깾㧟뀮梳鈸揮混덃ꤌ頖恇獝氞䝍鍥淽䔃紅㡔气䲪嘮伽磍䅩燩很䁤䯠㤓뉛㔷굤嗳殾瀛卷ꖳ壛攌꬘驈备枃厸煳痿䓁陻焞差鎴㩟䉏牅練ꖕ눞緝돐卾怲逫櫂䌖唾寂猳궧啜㞜橁㨊ꈮ䆍䭳䒐閯꘣꨻궐귡蘋ꌈꬒ怱娜䅿扵軔耽郃孥匐礝겊䂆埚㽰㧼譐址唨恹宄洲屲㭨踩鍈季槁깴饤覟䯚挸螪龜羌㡋䨇抠鼴槽뇞㢠莾䩹嫻駛鬛檖꡶堂㹽匀뇬䧍掘葾꟢轉끹꫱仵덺柤瓣牏烣㟈遾溲䎖䪸ꕿ瓳鉢砳ꯎ酒熡ꄡ稀腲鯠㷽ꩡ㷈䯄㰿毉ꃃ傻㠿ꬊ蛪瘨諚嫐说皥꯬ꬍ柩陔䲄姖ꛔ鑽盐꬐燭吰꟫驨ꛋ㕋篾꟒杋鰆裃跙ꐍ㧤碎蛴埯㧃䲘嶆ꇴ賜栍鈃㜂ꡀ瀨匏澏偽꡾匥餦굧䤚嵸桏辩뇏稁䯭㪔龸杸㟠㩆匂㭻䬌痲运嬠舠竞㶀迲浊后屴吤넭旯㱷䈍騋箳櫯锫蛡馞꽎䨈䟢耦ꢃ葠茑㡃纊䌢錄桍䃟競痭退㰸ꟳ蜇遞搗卷卢儦泅꾆鏙闣漩葙댿㢩痏㛟꟝龥鑨䲰敾焝鵂峰䈃䇨㽿ꏠꕐ뎚灹ꉦ㧨ꀂꉴ乿瑰劕㡇掕鏥昆ꀧ匘鞯㙤걆䥪䛘꾔古腘甝飾ꖮ吙刅韒褤挾ꖢ鋠煼궄ꠋ帩胄钾ꔐ煤꙰䋚簩忤鞘汮蔡瀙ꨌ鯾㻃㠾羈䮆㐯꺡㛂鞊ꟿ갅龯ꎰ藠痺㞱䂈鐋搵䷼箦晠颀㞅㳳忭昔蠧㑨曏饺濻龀㻮渞櫋竰ꗱ鍄꿲䲃褊駉꯯寴捞骂筦偭忓魨厤锲愎呜눂ꁟ鴀襣㠼ꋜ垑㖀祿ꝱ뀅趙䂗箿搟赁㩄䔡㔃䰆猳ꎈꖠ盹焆锎㴍懪날犿鈍浣棋㖍ꬣ喟鰣㲞珌吁냲ꇷꈡ耉鲋搀吁颀窄鼒㪸妑ꑠ鯿ꍱ넄㮸닮님䦝碩軆陏瞺按䢇霳䆳焌萦꘾毛깳ꗲ还許填䏩ꕱ砠鎷奖㫘幌꒠곞嘔穠踯鷨璩凼褈敗㝍騬㑹걣砅阷摘袩㒌뇿招㷮貶ꉕ吮氱䠱睧簶鶌稭뎄餒돀ꃏ諁㿷踮壻墂蹌㭤Ʞ睕輰㒿㨈饨꼏ꩰꖢ垏꣺㬊䔥舾䍠긺哿圼梹뇗㱋戜傔账癍鍰癲纗韙塁䯤洗䆍갗犇䋬鈵㲥瑙派䙻囙댻ꐀ嘐殐낄㾷熜韄㺷禋伢樨꺀갱脂韾羑暛䯁舢琊ꍇ뀅㡞ꒉ㳺像欂脿괩掭癠鞇꼂紅긟겗糙喽閠篵䛹斤帖炣艰扌凞䄅䟶䳎觘廫萇龑凤秹뎖哾鹓箋䮠掅叀篼㵱砫葁꽟ꐏ㖰㡖犈俜昉踯椳孑脘㜝ꦻ讁鑊ꗉ䚈鯺鐏鎄蠺㙪廒跬拯搎炀ꪺ蚁굱廽簶㮇慕畽㐔睋幮娂梤暇咞噂犃蟳醖㸋晄甸䣿擅趑ꮽꕼ㻸躲翜欇咑椆牅䞃鄃菺㑸豘Ꞡ㐢ꪌ㯱膧簕鯬귎頰盛ꕴ鵮惫彊据挾澑끄㺊却变螊漛就ꌀ冿豆璛埼䊈錬鵷茯爪괵䃾菤栧瀴㔸ꈄ勂䮈ꟼ䇰蘨䁰玷痬㝪㵆䄁鸖ꀯ돳唩ꍐ熤뉼䯨巘鿬棣搯喒壝縁ꬊ尒臎耇蒐ꌿ㚁㟸꺘鈟爍ꏐ䵞凢哅睿ꭗ䯯萾䘄鳰䐽嗄瞻䛭脚駵搈趐鎾啡燀㿞闪怑䠤鎨ꠀ㠁灿㓼꟪耵眻寨덭㟿㚅刃柩Ꙑ调諎育鄝笹놀꿳樳螴噷釠愢澊㝢㸂䀴偻䰘ꔑ唺냉ꠋ樝萾峎䐿䖡䭞眉꿀㛖㰮䤔賘䓳㟜椭㳻댒韣俟薑櫰鞿玴䏿㻏憎墻唀뉡霾碉蟮㨑ꏔ玿琶葐䪀ꬾ䂕ꇩ姍ꡀ鴟鉏证终꾁髵鐉鞼咟鄾佞굂㕭瘠闕㿬籉ꎍ鞼矁䶜頖㐤ꞅ蘨늞坚檽㢏㓟譚갴곦霰兄㿂䢈钘淓ꏃ举摡候돺꘩蠶掐鍧哟蚲㚀ꩃ㐆㨑釚各鰁匀ꥇ덷놔鯥杏搏귿ꏎ姅灵㧎닇氋䢅谨植壊俈凩ꪁ갇螫玩䇅껅鵌㘐谀閫㐷昸廱㤡껄ꨃ䬰䶔ꟷ㰍꜐無㞀躉雴媋粌吖舼錃㙀薌ꫳ簣㡏琠藱皣뎊冒俭忸挌氷共猠決꽿㼐긠忣撿䕁涨鏷ꖋ㸄皜꿘誟ꅎ煺ꬼ긒鋫绅㽿䩡ꘫ哀芙䁵唤丒䐀厨畭㳃湄㟶椬練说搟뉟㕾㢄㛽䢪꿀㞈殈鈑鑹녿㤗꿧鷣氇误ꑟ㛡汇䥴鸌稥濟娾䑢㔛㕄꼄ꋧ毣袄浗灳穂㝋㣸냨ꈋꁛ䴠䌒㑄㤁蹐凒陈頼誖눱渡㚐ꤎꯄ䈯㝭赐掽韕䊆꡶旦忸圠檙蠏塨끻閣닠豑㑣눐꓂긹ꠉ娐ꐔ呑毐喙囏韤㣺㯦鿽耛鿐猧囀啅䇉넃栨鸊筇峙䌑㑀格陼ꬮ㘙ꮗ苠ꄝ潚滇堜귛鈳㯗挼琒睡潺㷨彆㡊닲걍喀鉘掻䜬狀녂㔜㪟冣瞛眏㗯嬣嘆ꚦ괿肰ꕇ礇婾術櫻芹ꗇ悌꾠腈仫鸣䀣꾭鉏匨瓂㾇䊓研枼ꃙ㰰鎱籣晿뇧愅渨窻浀꺃䵷纀㴞竡闘壌醔냿넁龿羈鸌貉惿茯ꜣ礥粶ꉻ圍喂㱧ꕗ䍲剃ꝺ邎ꕿ桡鰳屖ꔻ塉긌㟛錡踫俳ꕨ搐凅缦䄒蔣䟴箼洞政堟㽉䟗㯀觠㳋薈配镇䊆愳頵渋ꎻ畏ꛏ뎫猴닻铻矉㝨거덠焢ꏃ갑濜ꋿ豏䯨덂崠㣍吤ꄋ鰽費鑞ꁻ嚣潬㓭瀌銌读蕑瘛喟橳嬌蛧縑ꢔ錸杲债疉놢㠩跨籔㙐塼礼祳馞欝㙚螹魆疮笙旍鷤㯩箾琜莇鏌綽櫇驞鎡䷽奘箺䇛㤿눊䥥䋕䟒逼㭹㡦㟤ꬄ냰石槶䟓呶鐰궚硴㨒㓘凬ꎠ뉆烹軻㫐仾笏㙁鯗䕀닢遵䦈媎賻綯筛ꎷ璱貀㖄阮陇膩鎿䔶䐀덠덨ꩴ仛㞖Ꞣ鳠㦏怄꺴ꠅ賠䷆ꑉ诬㜜㥿械侫病迣闿嵾䅾刦㬽ꔁ㗍瞈漯詅Ɦ採窴갢锟經ꒌ娰蛞畩棢ꧬ锢鷓讘嬮褫넟褈䡣揧姍歂瓮瓀捝䮃ꏭ泻躜皿泽㪫㢩決늕領咯㲆鎉㼂䨷嗹ꦒ圮궮後夿ꇬ놡䋉呪插肂㐸曫飞沞넇ꐔ㛪塺괣揭犀넧渮灝돬凵狷壩抎丙鑎㶀哗豀漣鷸蹭玁睸䖅ꗒ㶹㟬ꗍ䖬釡胉䁳龨硋䄻㰠翞㗢猷伀朩꒶꽗舿濌꼡㡻㶄㫽來球狗꠿鐁檃ꃑ舷尅算㯏㸾㻄꾼髛ꛕ痙㰃㲦俠慵뇹噽菔訇毯䭉ꖀ堿歲긎璫偭鿠鴀鉞煇癎䔘뇨搟竻嵁玨姹ꑷ㯟俣䏔갛䒠暮鯽㰺㚊輗ꯅ佯笗於㜧甁㓦㠙曄ꫴ毨䜫钝㟋ꍼ廕꿏友ꌘ畟秧㯁ꀞ毬鷗㩳穯䞏頞箂䊁崠韲轄勎叓皂琈鍮닧溅荱ꊥꈽ竩槉ꕟ瀃牯迈婗䊠囀湅ꋲ㜃뀘㠻畷ꔴ獗柉눇蔇喋꧿櫈덳瑝돼䦓꓃䑕䰯䴡㓁꼿㿍酵夷仼垳敇瑣砻㾆䝰㞕瀌峄㰹傰殧焂䆑ꫩ鑫㠺掑菄䙃㧆䀙崕狎蘇收䖀匦당㙮꤉氍呔欹䊜圙觼㲣訨鶳惌瑯堞巉穹凩蚠䈪瞁괡劔禢蛸䔞凰搘罓鯽莏㔼꡾阓꬇蚕屃獰艳磁㥈㬆ꣻ搟鰄緧蓿閄㪀ꦎ눯庅넃䳎䌠㛡睹蚝尪걵鑁旕鶟策母兺ꔤꩬ酌觹烣謼㦎뇉ꌺ䍓烬硬瞬㶓䋀易滙帀ꁤ滱扺皇筜檝꓈籵棈痗魨孜愵冁塁ꦪ铤謁鵣鏒骎䁀뀻ꘫ磫嘜瞮佸苃闳溾揖龟浩戻备茮儝麜幵竳淖桝孞煾共鮍ꨭꂤ觉ꥣ贙鶎鞦眺鳨士㳗䞪滢芺綛漽阐龓摙扝㡧璖簝㝹깶峜鷘芬筙긿兪ꪨꦏ丈譭膣轃鉎㐂茻꬀㳫鿫Ʞ最䊶砱滶ꧤ黭눉攰祧灚垝颦驵ꑥ緔吩㭔梀冋桵ꨓꚐ訬顣镗蟎轕椺姫㣫䢦垶飴芺䙆漌囦鼯睑扪棧歵㠝兑뉵䌩闘餎孙雵养淾ꧯ꾸詯哳鑻疎虭꠺薿㳬茆垭驢䋄蠨漃끠齋㙑廅膇縄耝献恶瓴跗㭜魠滒冪㸣ꧾ妴蹬竣釉꩎㔖活綰惪㗸䞴塚䋁謇滳㵊ꀦꥑ搪辧濗㔝釡걵䴴緗ꝃ筢㘝冕ꅐꥤ㞔豻褳醔敎䚬欻굻惫ꚗ垮貪䊯ꖳ滩棎ꁕ寙愸厇憒傝哘灶书緗瑖筙膃兯惢꧑盤貑匳镍髎谴稺跂鳫揚枰䥏苀䳹溺늸黹毙撟詇熸岝䩡鑶牨嗗腋㭙㮓冁欱ꦀꞔ覡竓鑰寎䎒䬻規磫㶩枫砐䋇承演궆ꆨ侙新깧獗䐝廗陶䫥藖뀘筝咓冄畑ꧠ媤諨抳賴痎飠褺噑泫걪㟘鲺荬瞌灍滘ꪵ铱榸彧蕏趞薹譹疖嗨齵㮻扟釨骤괔萤ꀮ鎫㞌䤯儂撽괔㻴抑矙攠ꌒ澗烂狨꣖麩磭竷鵹撞䈆孷㩉ꗬ羗认鮐鈌ꂞ깅迬ꆧꘋ䈎䟏茧褽孶嫶漷俕劯䍞崖灧皾ꢓ冑谀男鑴崝沦㱻棯嗩㯥讥货鋞㓂긱龢鴪盓㴧勏괱ꦼ垬䣷㿴鿈緈捈踯炍臩ꍉ雑迬㿇ꭐ䮞閳偺䍚䗭魪殲玟劐䗣꼔䉺頨䖓呍㔏鵟宼划胶䶜濘䊍荎曉焠庈ꪯ䩭綼閧ꬎ冞薦桺琪姧䭬箯瞔勂巽ꬰ䵰ꆺ礳䗡遯䂈놽孢黮ꏛ䟏荵挥鬡熒瞉ꦬ葥贺髗邸貝垘㩻碇旨嚀ꮨ葙鉔蔥괧慤鮞虛柼糏謋嚽跄꛴髖徽虻拷鬖烝睢꟝滑诲騗鞲蘞䦜鍻煮㷠品订꥚功軸곎ꒊ鲭嘛㪐觏镏簻掂鳳嗌濜膕ꍘ妢瀐珄ꛮ潁瞹儷轈㝞㻞婻鳋뇬该箐脯剣徎괁攄騩僫扫㛯璔䪽稩黳覀澼겉䍎帄熁喅ꨇ幹軽臇堯ꦝ駶㙸ꑙ秞㔌宨郅劶蔦궛ꭞ鷵鈫员羏逛閽귽曳豁䟑撖挤䴎潅ꆂ꜏鼑时䵗捡圞嶦她記懩燘㮑譙凟偁꺌㜂ꆋ譋敁讯ꁳ逼佇䃵䁞迋皝ꍖ诞熍㿰ꌅ䷕蜝絇庾焞羇驻䊌凮㛌鮷㭤鋓ꋣꗗ第粗ꊂ厀굹뇺娧䧪䭻鰱鐿㪆㙎雱ꨆ量㐈贗莲酾궄倃ꃺ瀭鐓錐厡꼃㓉魻ꐚ濛堇莏ꄁ꺿㒇黲锎臽捌咩僰鉅榿괃錋厁咰䓞돿剂泼堙ꣲ꠫貰欿忎求淃䌲壊莘萄吥叀鉧挿魽惭鸅囗琨嘏囿呉ꊀ䄌騴浯뎢ꈜ還浿鮌尡簘傟號璿㪀㓀鱟㞖嗥돸騞帐餄渄㒘仯䗠鍈搙嚑隞ꮋ굝惽衲炢犷琎珝뇈㞝㛞嵸㜛鶑䙌댢绻䞃旺㗖鍡橀䑟㝟Ꙅ彬㤗ꑂ㞸丟镁骳䜾뉲輇㙑꾦ꏸ腮㝄걱㗥椑爉齸䶵꒠琉滄낐嬍禞黸毰擨객낎镥䇰蘀돐鵏熯盾籉㛸圃毠偤䌁ꊠ渁爯겇黡䇷䐧䰩菎珠泻ꑽ丐氂걜孟ꒁ㡝精㫤ꧻ臫颋㬷哑剺댆黺㬋忀끨撷ꅑ冁㦁㚃䗦㾔㱀浟葯瓠窄㒑㣧ꀌ꼫岙ꆲ㞸秿㭀崈珨摃魰揀猾ꗯꗽ䏆㷨㴀贯㑾郀瓽鬎帼䎼葨蓸憁瑚㛽䂊ꋲ䐏ꠤ㲶鏣끿瀆䌛㬠倴逧詾㐯瀟秊㳬圝堾蓴宀瓮㓚댇㤔댦尡柈䱹뇂霄焸䋯䐌돶坛糠ꎍ㒜꫌㸎䄂桄豏䰆䚦琸榄䀈撺䘂鸔㕁印爝㫆臶㭊萞仏璨㰟嗀꤅㓴ꔄ昕㡋菸芮槺굻侌䟍ꧦ屯䐿Ꝑ础㹾뀅烯堦蛳譞菑夂湻䶌黿初撸蓏玀㡣狀ꥪ蟖簅갻撯뇠㶠癀䪅迖柳䏬素䛟猁硻귽ꠎ耯蒟㑰䔬厉湸㬁㟽ꥶ돧貧堟勢㬁귽鳀傋毄湨꒮괂㘿甀ꌫ귓寿㰷慳稸脾ꑹ搇㰞䡋鎱華儾도㛲ꐉ㟏謴錗環勀䂆냵ꬒ嘗䠨덠뎇鍜㜍鵖같怉塨捙卐牄놅꒟雮鈋譓㬸唾僻㗷鹧㜉翶鎈ꐸ扟轝㝻鱧눈갱类笷莝噿淆䧼䇴䈘㳀㓀琠銢뎼㖕㛭史䠍鬧늠洽犾㚄䳷澤㞛䮟敲簂꨸뉷䓭柢ꡗ讯揣璃羆ꮚ逇應瑷ꏿ䐏閝瘵냸音䷿䡘髷釱痁㡃걳觙䋿导璐煀郻㙿䀀㠬懲处簦陭꿡虺鿯㫞ꀎ翓蔀댱跹桺鞖輚鏯鯋䎷捐狤瑅㷰㳵秠䀏겐뎟塄꽹㼂㰞渒咋匯蛁鏾㥸ꂞ㯩忼硠筿눼넅瓁늂꘼㠏䐨覡㙯剿꺸䕾뇹牃碓孏꯴銤ꥱ걫㧶ꧤ鍿魱댢瞤磺귨弯旘顿钠狝ꢥ䟼ꓽ껽蠓彄꓀䑟㗛灿宎訏䗉뀅뎥咅귤焉䌐臷琼瑄嬎㔐百꨷ꓸꐱ䖝礽嬩鶾響㺄䖅䬇姢俀榢搾霺簿끾嘏類烄髰釰陡沁㥹㬕㗒桔ꍰ睑眤珽꾊䓴㿆걥歞犱詞ꯀ뉺锠ꀇ䂀䫉녎党菺긒㕓揼㑬築匟㝡곏䕪令鈞峏䲞少卂盿뀥꫹菧簋豦蔐鎠ꭵ岠ꘆ痍傼鲶戭躂굺ꨛ觤偗崠蓰牏畢洁䦌ꤖ濽ꡛ㚿摟꽂귎ꚁ䈨矪ꘄ䶖ꛐ吁㤉䐙鼌귿郒댠Ꚏ铁꾊Ꞓꏺ깹뎫蓨ꒁ湛㲇넊國怸合叶抟㖼櫷䜓ꘕ뇑䮫錧燡㫠璉닺㼫爚鑴甶琱䵿㼌㧨䯇揮诧ꌷ晁劆㙃䜅閽ꯗ殛粠顭鬣礽㔀䫍䷘䁌獧㑟꧀泷㞀僣瘢龻拨䇿冚擶ꋛ瓸ꐌ㝰呯落沟㥅蚍尢琶萃謐䓣㒦空㓽䏲妄豘蔉勋㝣䫂꾉練䗣䱰蕧膀圞湅㿽闻귣寻珨䀞㢇瘽㥎㛟瘸谗䞐蓀簞氃䕰꿛㸅霜岁搬唣呼䚒鈳踓頷秇锎䱣ꬂ瓦닚扱侰筡瓻优琂ꝼ易䖻偃鎔限㟞䏀냪ꀩ鸗鴞ꓦ瘝대箍㤬贜籗霌趾蚼邵檎乿鏮瀭㿐揬䰟꼂ꛋ뉥㼰韺殧烺ꔥ派罂闧䟛ꀜ俾谢嗬낁㒉ꗿꀀꟍ㯒琗䷞煽㙀䍵瓥明䭟鑉隞樉내괅諲㟙ꞥ鯺㤜駤爲㒈仼䧕䭄瑐懮疺矂塸ꬳ꧗㯓司䤃畽磺ꯨ꿼䘻审䋿䊃駢曁鑾鷤孕魜婁䙁㡛猴㾬ꝃ頉厀疈暫句ꩄ꩷廵橭ꑃ賷萼咜疼㬈甼ꡙ뀸ꮝ冴趰눏ꖒ㘿돈灮궒㵽碡熉㒘ꌎ䀯譛嶨薰猄끐黳谱屭鐸嫿銭疽玹㒞䣮䧞胕닐旝監㜫蓸㳬俤钧蒏潡簛眈䗵挕樤낭ꖫ憞㙂궎錡䋁ꈒ㱧䍘唞閈뇶ꈅ䣲䈿羐ꪐ䨁㠝煮ꔆ矙鏕氟䔰揎媃㚪䠝㠙䶲宽牙ꎡ簟ꈆ㶂ꟗ媕吣繐犐奞ꝺ䜀洈䐄葐笁䛬癝䥰針贮连꡸尮逋妒蛺颖㛺旤哀ꪠ嚣堻函䢆䧣㿄殗댷抡瑘眽坻倐궲㚂艁녮达耷ꬩ崶ꀪ䟏謲撯漘稅ꇬ䧤㠢蟋谖腳砜溪䍷蟸꿳䁃㪘唡狂㝻㑱닭鰅䮳爹叁㒾瀷꺊諵涥䱟䎸䊝㞛뇺塵櫺縄澋擀旋卅㬆䢥蓱돁歅搰習穽絏䓻践痃㱣嗇呴鏽瞿䪅ꘓ䟗䠯鑀喣傼槅邈㓧埈罰ꫨꈂ紨ꩁ㹖頙䦩岓祧㧃嫺缏㣸扡闕裀귌㒯顽㪿뀖烮剥韏饩늑궥㖋㓢넬돛郺怟蚡韽ꦃꃣ驍疁宇ꍈ呁꺈嚸껳鎡脃偐謺咐粧䌈ꡌ鬛䆳葌莧ꩿ顣굨䂫긬鉷珇掹懯騼眯䋦誵늶ꞃ겑隠頇贴닙渁離挟㑞ꖠ겒滏蠊䜢䱪鳗놘䊮焂濗㠝꬙걟Ꟈ㗾㕱閥㝶偱峲뎜㸷걱ꥬ境繺鏫㴷嘸도鷮䒱㠞狻㥍礮㱑㫨鹨㓬㽤愻䍯ꠗ頩館虮琊榽暼彲兿憢㛘㓧䍒㟠舕纄踠㯍务ꮚ擋唟㿽䈆䩂呌谓尸䊢櫽㱜㸎ꑋ螒瑜꒝㒑髢殐냫ꓰ鯽ꍘꗅꖮ塸犋꽮萢瘫䔛ꔾ㗬㩊㙄뉥貾硙氀驧䍏閅秆광夠ꨄ飄꯱咖籜肆㝾糯㑰搰殇耞矂玨鶜倩诎䮋㔃燾大낼嚀觋놈犨鐝摻鯈敼녻䃩鉰箫汯艳騖㢷荿簕㞡忾瑧䑟嗧縻㱹踘佳忄긴昞嫂ꌏ䴅䃨㷲譴闡掝鄠䅅謑䞢撌獘财蝚긥㯸鼙懷嶩ꪎ亠Ꞵ逯䡄偑拝浌犘㰈孓聞더铓櫸懞愇ꈘ䎬麅꼞旲낏䅡㣙葭ꀃ㣝瞮嘞氍㲆犴ꙍ蛻鬶觾ꓺ睔嶩䟓覿㖥鎂觽䤂儈凹齘鷁Ꙣ䞼梙蛻蝮骚䣜珋稲坆殻䆕華倖潓鄧㖼伥綄㨣稷踏ꎾ泷䊳闞Ꚋ馡唺ꀦ䮏鯀薮鏂㐁ꭿ䊢迈Ꞌ赿揌畚㥴峹軱驹诓櫶玎疂燆논넘㗙㞀屹挿佟깾ꢀ槍䞺応叟匁狁梶㒏刓꟠㑣唦㕯㓜긂㹹당돹鞣箨疯锜菉邉䣶濴贓欏躿稧珼㹟뇫ꂣ䰛搐畡垽痴껽娯鈄貸篏䉯呀求韷凷㘵踄㵟钏괿矼伄順䯹ꁲ櫡禠錢耷欒珰㰤䁩ꯨ瓂㲂䡼驵꺞悉鿼䓩ꃲ籟牗꧛곶䩇玐곘犺孼ꤍ꿿䃜嬢米덟ꘜ锁葴㬔䴋蘀뉔瓮锿锆鶉劌揲ꘘ걑唠ꌬ놔꙼䅀鄩嘡䑸ꑇ鏯鏡㦼墙嗤瞝諰损颯㖘篍꫺贮瑙㟜㮀酶㗗瀨궆䄌㩌ꁸ㑖㒰轚㺻䎟댵湬埼匇㑑丼돳裯䧍鹤篓帷䏰駠괶ꨂ洏玓呙嫩䝰趆榩䶗磫눗枇㷂曯猝䪈䂃㣰䉈䟨㖙뎰雠目ꪜ鏷庯蠠細ꎐ㵹濂轜㼔韢郪沎鑠吽䍾䦀迵꘿蝮鬐狞璘治䏷䏨釢斜欏厽俷ꨇꖓ戥奺㣥掂茢䴻㶿酦귄籇鑃讠䆛沂焇겒㰷珠騬꡸啬琟놶䃀ꀆ㔙偯谯䍑덡㗳㸍訇翷傐䧦ꛐ舟䭉顮張鷥ꎠ毠膬铹絽䒀父吕谌獯䎫凊渍䂃䛷枠莻䧦畜뎻㤅䒙苖㑅ꬍ萟杰柹焹㞇ꞽ넃柺걷꿬匚ꮏ돾侦䠬矀糸龯咅紈咑澒覞禄㥐䖁儽痾䥳朓嗉忼搧盡貁碿뉌㷢喪婤㬞是难ꬦ㷢痩住ꏠ爘敾늑犋ꏹ껰巗㩌骰珰㓜炃䒍Ꟑ过鞷讏甎盢㰺䃴眵ꟑ珣蕨盟甠皅ꓯ꓍鶧怣갘羭銽꧀璊鸦鈥漧詡琽傺溹ꁻ毀痤鬓拧囍䮝꿿鉼蟧䐁掸萗懏醾玌㪇刞稉諻窾䉠哿楴㥰䟏瀰肌宗ꇏ譟濺꤅Ꟊ艛翆苨惝狀橸䠗꘧戵謈㓨牢輾樶갍긢阕鏷ꀈ㔟銞굃껲錞㞻뀌魘憐儣瑶늅닢䷛㑘㱡醬냡燉骁击毞环鎇ꖎ囕뇽ꄏ껠瞵掃㮆儬ꫀ稆ꍣ賕埍尰ꐖ䇯勷瓁끳嗒㠼瀠譶䙎濺脱ꃭ胃㙓鏫計聭渀犄优ꃟ旓㯟箯ꖾ涝䀼걛褕薁뎯鋿咯匢놳閉䜒陞末䧞䏭培缿鸀㔝㶧菼ꔞ䅾喼楸㪇긷䈫擜櫆坑俢냃䴆䬄姊ꒃ㳮启湟熃ꃰ軍㵽㘴鮹畾䮘뉻ꍲꏨ箍栧㭵鈯과方䒊곔뀇蚆㭶뉟꽺瞇䏷飙莫㾴詗뉴辽甶㣼ꀄ柷瑫㑟疰껀犽꯲뇚㷍꽌㭥忠㚡냼㣺ꃱ㗑䱸歁藐镺㗽꛶ꟸꇝ侃鋘玠犽댠꾀嫟꯺澋寨咿咡矸㟶곑菹갤谯嘍雠껂끭凼淈鿄㰆鋐釟Ꜹ薀㘥뇦鍯덖뉝烞ꐷ덿늹谙鯳鋎痮끞濾鿣駝㷓鞘䓶狒傂欀꤉铯顥柋嬷銂㞁꺸㓰껗樝砠髦苾溝꿀馓㖼ꁠ琎勩뇬伂돷䘓ꀐ눵杣揑腑份渵ꌏ褙晁㮛뀉䙾溿괃ꍺ舜鯯끫孠猐겡ꮵ눋귧获㰨粘揎닄獁놎䟭蘆䬗誰䍎瞳뀻괈鏙釥损댖燫䫞磈魨觫駃䰐鐎ꂞ鐸灾ꁹ囓ꇬ㯳䏏蜏䷞䀯냥ꫦ갽柷谀勏鑠珆㪉ꯧ舙叟芨ꐏ珁㢀뇴ꠑ鍭诿吰䗯囃疼㠏㜔鈸莇殏돎雟㟺꿺㔁尉俠沧낟域껻䊃鐑鷷翻銟ꕏ錞懃㯾䰬㗔聠갍댾盽㟄㲄곻㠉鮨ꎠ摾㒽渂ꔋ䃷䆴㝈撖愀䡟猀㬎嗬䇚ꏠ䮏匿猀甀㧸꜑嗑尀㯷燡也窽돲谛快衳䯯蓯踡굸녶难㘇箈㰿껂壟ꗺ㙩蛛꾿돷荸ꑀ禹礃驵韙韏宫宀爐喾뇠ꪋ囚燾讧嬘ꐞ礠냺䁺跩㨉겈鳖镝镀故㟮䃺藸推갏懎吾淿賾鸁娹㯐挞鋝滜抻꭪㗡将徇窗蕽份㖈跮鋪鸇枏簟燡꽢겺ꊌ蛵渹㯓닮慐啿狱䘎理䰤峈揤珿冡녾㥼䯟뉚䊳㬠苮阿꼹䌔댘ꈓ譈ꩩꆏ唾樀ꉺ꣯晃灧膶䝯遂簌귽輤䰛逗늉阑噢簻ꞎ鯱ꏓ偳注ꅰ萢ꒊꭣ꽅訵寃䎡焎痷㜸ꥶꌖ讍澼竾ꉍ枹㴊㯷ꐉ䮫濘谰琟껗籲麀䷻藪逰熿厽漅窲㩱釐舋劏吉덀邁枽䐖䷭矖环恐虾鍤簈꯯褣睑垗鐸喎㓀㙾麃䬞䘶ꫳ겎鋭矽䄃뇶㛲駇茐ꖟ徾㕹깹㟾긗꯭買謮ꛡ玝鑄㺈怖韾ꔟ摤鍼钼眉녲鴅搙䌧嫐摯㞙꤀ꒇ釫痭䭗蓞䅠ꕡꨄ㪜䬛㥴軠ꐯ卬為㬿㵟賺宯悔㲐䂴楠㚺돺忸刍蟤瑗꒠䳣경ꛫ嚁㯞彰燾㗢珚㛹돽读痩㲴捱댮㛒祻ꅹ곸돿猷魏ꋮ閼겴䘈꿸㿧迴돰琰颀㥹䐂㘦꿬ꀏ化ꖢ喞玉ꙩ俩鶾꿫推꿝雽꫿迬稀䱓㟸菈芮뉞ꬺꘅ蒼ꈥ彯檧咎亀碿驽鬋毿讣鑷銐玁뎬㤀洘鰫鰻笝ꊰ嗢당㘁껺㘭硌鎷㰟浘ꜽ꼏닰嘙寘孱勽頡괼ꐌ㯻斂萌铈䎠势璃ꭹ鰜㷭錔鋞荮㖤會껳㣱鈖鐇㑰㐃囡뉽㰌图刐葌菠닼湝꺆㪀蜛뇷勣掏䌱阝㾶饻䣸鯮偣獘擟ꮺꏾꒄꛮ埩ꌰꏞ銾郼㱅㕻髪寳頃赧눿獾箩㧻꿙懛歋櫷銮꺁궃㹴蟫尗埓卶枏釕덵㻵ꀛ搕辗鏭鐻㐁猶ꖂ㨠䘆㐴鰟닽㢞甄遬判ꗆ㐳司荐爙檶㼋곭觱㡊孎鑝덧柆䏴鸑䎥氬ꮯ䕾狼㟾跸㚺䉀鸅謘鐰酜뉸ꓫ곸釗鏇匞ꉍ丛滁颏黓䭷鰐㰞䌼鎻닆㩧䮣秠埿谐懾눷祾雾䓼掮瞞谮珮喟爻䪊ꇋ䨥齔鵏갟尩뀷㭥뇯駧䟧摑놠㙛䄾㻴鏡柿菴挗濾髥湬ꚇ㠆䈴䀠ꉧ蔝㢞朴㧸雏驟萛殽䙀鑞댇䇽僴駜掫ꍰ犡䭛琀镣ꘛꗷ簫競燿煀眷㟽꫓蘉齓낝莐厣ꀖ녮긕靹盻课満䶋渰鎄䨇爂㟗察ꑰ叀㑂괌勸参菴寰佌匿늁ꆋ麁鸃硃呇醞굾뇸㪋㨃꯺吧尀䏰鋿㒹꯸갃闛匫䭈ꎯ鑁枿㱼㔎蠄逘䱐鑟凢㪁㱾儀䱊蠈撗勯㓽瑁꯻ꗔ韩㾏㮧ꇏ叞瓄뎖髝駟迳莮댍늟瀷ꢆ琉倇厈㰧良燼ꮁ눆仇屘羿诞㓟鈠㢶魵擯舦蠀ꋧ釿冿浽꾈냸顥㯛崸免뇰橯㛵黰稟棣匆ꃿ唡淆ꖋ蓆再䭛糙蝭濡㔾䍸㘕䠆惇䍨鋁隢꫱㦎铭覱䏻錿낯啟꿁긂ꔕ鈏怿宏唣甂攅돵꿈阥誜艾鄿㭠ꣻ㳳균㧽輜鐍藏道烺녱囯簈頸㯗釿㐺꾽䗡厳与栐ꑑ䉐繟ꊅ䲡嬘䁗袁甿仑鍹紶꥿帮䞄ꘇ穦㖻轻渌㥽ꯚ䕱꜔ꮆ踼䵹꣹㗥敆羼顏㩤虞굤㻄돳갤踹岔絠ꋎ熖皹궅甠㿲㭟錃䇬ꗠ㥁㹑繓沝䓮ꈞ귫醥籇骕緼끜㐦痹鑟炂癏㼞钥꡵扠蹾哟兜㡀ꊰꐇ熅㡳悎ꠛ덝禇꽻㹜䯦꡴㸶Ꞡ諡㧔豝虘䯕뀷淨璑硶㚃㗠Ꜻ呏鿰㷆撲嬳㭋꧰峄䭘禓扎瞏镈轁㭆爿㦰茔瘰濐㴻ꄃ䤆㓥胔悃斶꤭郡澓䝹磯㨔弳ꌇ裐姑㒅䛴軍ꆏꑉ긝눱櫏㝁敢莝ꊰ斶轙ꧣ釁鹣䠪糷鹻鍓겯ꡍ鰨䍓䶝䗳㗾皨䦁傴磺泽㠢靃鞛ꪌ敗瑑仁廇㵼絃䗆꾭慾葰隧꾓蹢鲿㨙꠱幘㔟駢癋俞꠭禥齳浆酑꼤溆㜊绣긷歗叠㔿萻潆ꤋ髏辣塼銯ꇾ逧ꓴ긊墶懼歘搷ꐰ碽蒇ꆟꇩ끇铦钧ꕮ㑻㥁俽绹濯恷㳢䖞盧熍誌䌻澼資㯯猰㥝猄䖊声䈍漠疥䍢嗥ꥴ㦉堒䆺ꀌ䳴皛㠞肉뀍䜓鏪ꏼ뇿珐滠肻䑸拀嗜䝐䔗놭轄礽꾛軃䧟睡䎆䓿㟹㛹閈껹驟댼摕䓘꺞扽㙼㸆䷶徰驧䌍疠睷갟鼗保ꮴꈮ牢筁潴䱩贈辱率ꨉ缡澻날䟢夸倖恔浱ꇬ瞹꣬꯻ꃩ鐷靖䖁㝮亽灳鰈庲寎朘萷薠渄꺸긃꒧舧诘䋯儠겇ꔾ깘莳羝米楘ꀠꪤ曬㚇鿛䣋皟緗铌낀煾餔㛿圬㡜鉯녏璗䯺㳽踋慕頌댟揍噽激镪迿䨫殰吖鏍願罿ꈻ岋氬莊珨瀪靚계㡪駪朩李禴逾끤㝊ꏱ吔㦽ꠘ㲕彸넗窂Ꝧ褓ꂅ啨뎯댮焓槷ꕞ㗎顂揷匹ꆭ넄㒇䬆ꗧ谁鐃㮖㘮炽㹷㝢者揍參ꎧ嗽壡㬻醅䘕萖珇닦蒝㔜箿덫㔜覿叨谯ꈍ硼牻㞌訅闝貏箞陰燃瀂䂋圃臘䁣呷䚯꿽㠿ꕴꟷ嶛囀ꋸ啀䱻ꦶꋸꋭ辋䎇毆댟匙樼댈돏䨅嬧꭯鉎꽽㛇㠂䏳叢ꍌ筮돃踝笸녧鄜秳豿㳧虁눠뀻덳雕涥㝐䋾㽂砀殱곮軺濷側ꪠ鎯閸㢽ꕪ鯴榽毐ꋠ녂堼ꩠ㶋嗝藊忓珉挝唢㕼㕵臋柕偸糷䘭砅ꢄ글㻩膨덀㔮銠凛꘴贃阍娵鮔叅ꆎ䶺ꄰ齯亳尒㬷꬟㗼沞뇄诟ꛡ诵潿䓧掠焟뉂鼓臧展俧琞懱禥놀꿵㚿뇰鲃䍮䇬뀝榀㜄隯䉅鍈膈돿覠꡷㽹ꤗ鑣鍷䳨㐀ꯟ死谄阴㗥깴㑷敾跛놿귿鼠臓䞿獡藑鐣ꦱ㐌凪䐮㱌ꯨ搞勿灈㯵䖻䨐魘嫷蚙叿甹鐓㚸冸뎗婾钿눽㖈㫿䓳궜罯貐鉭遺眽ꑻ㴉ꑖ谧啟㓀吾琠ꕴ韋㘛窧卨俍돡濺꬀공厯摌扇㐑嘜㹧꫸닶䟳ꋛ葾銽㛣睶껪挒寶珈訯놎兹竁瓲긿訁磏걧㒘咞ꬮ㩰䳩㮒鿋䱾镍儇瓾궏䏬堚栌곟㕞㖻橽礅鞡巗侐荰牝鋁㨱㩦頍繗毯獑脼珒熥ꄈ軓넩뎦捇䋮鑡潸꙼嚃濱璐꒦㔰궔㞾ꧧ稯讹葻请哟鈁곱냦닡䦱挘拮깑礁꼻㳹ꏿ禿塤鈡皏疷秉饩苦놩猣㯑ꎐ吟뎠㨍䫅ꇖ猟㭠蓍隠㟵䷨ꃩ㷫蠬沇ꏽ铅敁䔁櫕司轤閟鍁鋙橽躇蜫䀛㬬芆닯炸鲵껭亸翬害䈞蝭达뎆苭诛厵䎧谆鑰両꛷閏雑瘷矿毎挒靠꨼䁱䳲埸끰掾鋠궝깴ꂆ郚搃瑲窠鄜釂꥾㠔꼂幍銜㕁値꾙毸鮀逯ꠇ辻ꀏ蝼늝꼌駱途柉貔牐냞軂皹䂅근綵郀呀뎎껄ꗄꤖ䋖練荋犦播甲禿ꢂꛠꞳ獯刿낪訙灼顲盲㖕谹尖轁琵㤹鹷㻐騐䁯ꍇꚞ䱗䆱귴駪阱䰿ꍱ邝껣硂䪒껛燡䟋掾㓝軽瑽㿕蘇疝鰏ꏎꕭ砠㖻钄伒ꁐꎗ魞㔭图㝶놀㔠趿㿐䓯ꄯ珚焺㵼褧귷尟笏攟鉡귾䈆㜔㗘꯸啖蘝瑻澇껸가姓ꪌ欨咟끜殾齴黠镗罳诞劰醻椶㼍㛉毐曣猏䍾瀽簁㛼꣗菓掤驇댢込痽귦ꐉ疻鳏铞曎烡꧸ꙩ鎪叡韤名估瓿龶㿟飍藝䱰詉꒱隖罼鉢蒾菩羜䪉聂嗛殠㬖净姴돃䮠班㠆涳㙹ꯡꟉ汸搮ꚭ駢挋䅼劼薢鼸䑶錱冚ꑴ笂錹阃霼誾掌濘꒲꣬겧䉅坫㮶擏汃㢌迟菍懯䝻谶뇟谿ꬶ錜竪顓鏏獦扠磢榽䧨埩㠂葼诗䋟䵽㑺것껩鏿䠞助뇼辝ꥹ댇騤䐷䛼돑눀䶺爲鿺頔萻ꍗ砏꘍錡ꮉꭰ댤鯧颛늀捿傣놽䐔䛲闂䠤㑙掍꽤녊낒㯛ꈲ鯇掏덬稷獺鰋駲访寷率銜決㫽ꇸ껗鯓鐐䳵䅡軸㕸귴廱珺栃汇鐽댺㻹ꇫ鐉鈳瞓挠䓞激냇㚒麪꧹辛飯珀吟닿㛱ꨓꞫ돛鋗㘮呂㔺Ꞇꠌ詅孛갘ꎞ吿篺㒀㗿䯟䰐峿醠碿놷䊃꼋揵䱿厠ꓱ闝枼㺎嘲篾岛㰷擿㜙㔇㑭鬀姽䭨櫸甡錿畽鰂鷼㘃潼鱿狁诜泽䊕䇳螰堃莧돜牞꽇뇸괐ꟑ篧덆㑁也缺Ꝼ鈖㷏䱋镆敁귁漻㛪꫒醿卬갖뀲㧡曹ꩩ軹闫遄髠䏲外穄髯雭禓ꌰ䭐䌓猻潠꾎䧇冪龧꫰損畄㟸乾겴鷷偔鑏揾硄斀꽪㧴熼睈尟遐炘ꨲ藹謶鏗돠䩥䇏굜數ꫯ겾燽獧獇㒮䲃璄鱪ꌂ參ꎫ鰟ꈑ輠겿꜊烫騻翏䫮狀夠닸䏡埗耄걠㩝熟䥺ꭽ龗韌䙁㿦厁䆾僃냶䞔갊㐽坔岩ꂁ곝ꤴꘊ谇頝㬻ꠡ䝟겝潀鑦阬榝塴莁䌭溂眱㨝䣺變肐䐸捝躄济验꿩㐍茓娞䐞㦐简ꄓꇓ閁ꝓꌖ猘䬿筅ꉣ軧韧栄㱞㾱軵㛴髵㫖鰀㱻댗雭낺㯳녵垳蠚貏醉缿一熄䨟䦚篘汧㹥铎烻㼈醥翾䉝㞔欷ꚜ卤蟌瓵損㠍繼㔧唣劻㘸ꞁ䮳갂㯫鷖敿叶㮂䡶廹豀頰ꋙ苽价麀偺伱㿬霨嵗揭奁杊鳜ꥌ䗯鮤ꅏ䀑鯵犉㜆긇咁㰈咾鞀䵢灕ꚕ豊陷吼䮾낓闙晴餜裞斻矣䄐ꖳ湟礁꿲넦逥埳捧叀놄괾꛳꫒巕罜玶啐祽뉵ꢀ蘄辧ꀠ貈勰塟㤶鞒ꀖ谛聿錧収댾㚉ꮐ壉㾀䮠撀ꇁ饂䂅䚏꬝矙㿄䋧䓞瓀놌녹勛羨死䓡炝飜㴹ꫮ焒詃ꮋ吞돠澻㟂㢏ꮁ꘧忷铸㒯焣䄆鰐切頖萆诗獏㣠疁덾笄稹䱳橷鑲牰缇㣖㫇㶞尼吀䏐跚矴㑮刚癞炫窹鍜㑼泷乸䇪䶠呓䐙虰喗紸䴊䰡剂㓜鈟蒭瀕焽ꗾ忙ꁘ䟧議ꌂ璾皃䤁㞵啎㟴帡菛軪ꦼ눇遐艭轿䉐ꌂ嗡덽늒賛䮥坘ꑹ爾㚘뀼㞂瓨䆰烌紐䜁喗㔌ꉠ櫤燂䓣琧毲妼緷䡱㮸鿠ꀗ㬿ꝱ陾登ꮀ꼂駳莶㖍䛍豜瓷㢑Ꟶ㞛诬燹ꛭ皿憷㼃償䷸捌捸撀疁㖶ꖓ勛頄擷咷넼닞걃꡷㯺詨厧갏咽犛磰댋娝瞦桛敟艾㖼ꮹ돴覿帿潘僸蚀啽畹ꥸ髟瀃더卟搡皺㚴长껋㱳鰌尯濮浣窐鱯㬈淴塘怈뎑吡杆铱䤫遜豟翹㖞仟漄餅굍菀䘖䠐桽嵠녍齀秧阃啯厶ꏝ㮼ꭡ䅍ꘌꮝ蔌孶㑵緦演橱唨龪㪞崉꜁它坉豆䴇婙岏鯷擌䴤ꁂ냋ꔒ臓竊觚狣煆꾄ꮟ擢괫騗뎡닍㠶ꭅ追寖醼蚀ꌧ璟暚璯䅩䷮덿呔䶟郿贻ꈆ닡霗砟灔䋐뇡碼깸ꐘ㐱㨖筽匿녲䱼뇐깘ꔔ日䟰䲊ꔾ恝㔽䩽꧙ꏝ梻餦䘬顺ꗅ㗽逜㦟朱䮸揱娣碼㝴夈꿈伸蓩炂澠秅㿷煀逛砘䋨茐漬㚅뎮鴧訥掫鮕曤餸㤪ꆔ焖丕葸拐㓎閝彫軲㤬倾寏叮늓颇鑌佾郛㟕ꠄ瘙䞒辁ꬼ亝㷳蟶ꞻ荎砟鮼残㪂滻懀鏛挗茞嬻꼈䤍怆柄꽴挐霒㥾炅㤗拸䱚鿯浸䈬儇뀈긏霉鎽䰳ꍸ挾䷝㵽ꣶ鷬瞓逧振㓡鎥檀㢗挈剴ꀓ䍎ꌟ礿넴䡹꧘鹁Ꜧ苇ꡍ啡깋ꤙ攑踒誻寇錳君縵䆑礫詼岐賘藻剾缊饀愚눕豃㖇揢꽁犅Ꞌ鳷蟍豠鑐恝嬜㺆争鸟꿗닋稇玮䷂糀㗷阊篍䞔咐閁瀃畇㲃䈝忪鎿紆膑硾㮁㣸頪逧碛槿掿狿ꟷ䍹拾淨䴀䪧净瘂㥁ꗤ最怊寍鑁䋜䲣硃豿ꌇ嶝ꮋ婹鑁獁殁꽭鮾鷱㸇䁏䆱傸箃㬅餯㾋汸洨恾꺕瓂귲壺ꎰ宓䖘䗍逛㷉ꑹ丧閆ꜫ橁鎴筀䅭顧跿宫䳇閵舁歝涄髭骲嶳洿获螐姄耸很㯩Ꞵ聠ꔐ㽲峔澮傔骻䲍䌯㲞搘㠝巋䱦烦ꨱ㪮萧顾粒䈥꛿돠赵毜髅뉀灼黋䓭꿀ꀹ塮加ꡌ殢㕇ꆔ砂ꡡ賿닭㐍酢ꊊ䴓㛖䕛Ꞌ泔烯㩟皆锉稟ꖉ氳抡婐炽녻끞外ꯜ槽诈嬖稥ꧦ㕇錈顥㣫浸䎢垟曅䗪侾鶺烜鯀啢깻歂꛳ꤪ涹㻀㯉誓㝂欩塠拙陪ꒇ镦ꛐ忸㔌齳鴩臯果ꤦ㱎榞橵阈怀鶌潍㕮矦卥篺韹舑㧩놋勳捐㸶緔ꮀ醓녛洖粯惑嚟憻䈈䫂趮賤籵䞏咶㱇㕺戰樬梫䑷䆱瑄雳䒌匝犜㡠깗乑돤猋谅黤簹你莈鏹喅㰳㵠㖝訷瀛ꌙꍡ籘㪾Ꚓ泞Ꞟ那瑟遾磥ꏻ㰗돇갻欈掇省駁㯃紈꿮㸳貐笝揰焜開㽭怯鸈餔萄䘐跦鿷堐기篑叓氷瓍낃뀸鏯諮궗㠌犸蛳䴂璥鱾ꔊ扃鰧蒈댿熃낽䇟㯢鯚㭷䐰炎霚氁䊀䃠䧆鲋籷ꆽ樇꼶㔊吖䐈垌䏿搠㠽걱鿻너㐑屰ꐘ뉠琡㠆䁰国阘屈沀协㖢닸㸉囯埠㐬㭈琿癥㔿䆐莵鰋堛細鎟뇣璃귏匛並ꡤ굽ꎽ哢恾㕽㔐埩媬魯焹蹛㣁㸄䐃蠾鱬涧拏卛窼뉮韤鿡ꮟ敠䒰㕼謌䉰狊裛뎔犹杍窝槱䭫鼌䮡栓尊龜㔧戧㨅ꈒ䶩塔夵塐猕䧲㱧꫗倩埛钎䈐啹恽䪂釪넿夢穧꒭넆㕍顱凵恈莳瞂椰人箾뀘櫮帾䃅皆澡嚁淀䑄唫蘖ꞛ趠绢枿滆늅埬ꄂ鮷䱮砿隁㾰꺓菲㽶꾅峵㽑皗뉽㘌韡毹靗钶꾅輼摻鴊䤝䇐㱧汐玠녅淲䕾ꏣ귷䤏誷哒皻㓅䅷飔㷋橰ꬠ芢傻괻髸꫿俳㑟魿덜侁決䙿鈄遅ꡧ巇鋐皀㠳㙩倃䀄뎘淅握㪿鑋䱤䀊蹚矓豟㙎呄㸁酫刢蹢ꮻ䪥璿霤餺㶂ꔊ逻尨揱䙏㝅ꩶꒀ곤䖳䠸媗萣㥈柱偱㿸氒끴嬽羼辢灄䮔禹㰳蚜憾攰饃넿꯻ꠉ걭芷ꐱ䅞殙渁絫ꘚ呏犷璨ꓐ诗溈鬁㳽㾈葌劰锂钅䐺뇹淳㧆瑔官冽뉚귃㟠哘剸㭬鳩蝫哣膹뉵꓈鎱倜鈆摣㤀Ꜽ놇ꫡ叫徘䍁遘灙䆵ꑷꨤ訷㾸鯘猐輤㨭黱ꏋ뀿餓驠ꋋ뀋渴䬇烍㘀哶鑎䟞꾥䅸錐埳ꦵ䃸搚玟寂赇㣾焧뀖媿ꘆ㥌㐸擵辏낾戩獌㱿㜄犝敊㡻鋷偏뀐ꌰ鋰淴濌㐕㤔鯄靿ꑥ喺靼㺚㫦譏㶩꟔夰戟僛曹龞䏭ꡗ使雠蘰圧鯅隐ꌾ嶕䏿鴨倣鎿㶶㬅댍簱냨奯臢輞県㥾ꈯ綝䤎咀䗌夃渹㟬烘ꠗ轣菉牡皿柵隊꣦醥柳牨ꝿ鉟㤶㛸ꗶꀥ瑊䏊叒窅甴ꤖ槨鴐菣ꮢ邞猁㗻䆑俽嗠泈㬗狞硥烍ꮉꏜ䮳螷鴞菔髙砱璘锗㧫龗敧霎姾犳霆觲藥獳瘼摿砟ꈍ㚄三䅖㯔檿덀毚渀뀍闙蹃尓搀芁叟滲䳩駞疣菴㐐눿潃榭궍㠔ꨶ㰏櫪䋊㑇汁ꨋ觹牉毈掩傤녟沅㫸ꄺ㐡揸ꧠ瓍砡獂驼㟘緲ꀓ獟鎢껂繸䌓槥孾恄畞茀늚睖ꟹ黿牯眓掆ꟑ壓狻ꈆ㯲禖鏌꩘叞遽榲ꡱ涁韚ꐼ嶏㔾뇢논ꄂ냹䙃璷䳯莠輡精놃댚姟鲛鑏䁰爡殂넂㛺痆鿻捞ꎟ鐼㒾궃끍鞹砏댯敼咽狺갋部偏栴沘ꇯ刟꼻㨎铳䨋䡨歸痌甹沾녷倘凪㠣獤錠镠擸궈凹同誸蒟㠮닼䆂蜄详氛坴꒐匌卛淾鹰鼬聃硧筠腼誾皊㮄뀁膑鱳撮䍯轜秹돟㚪稠ꝗ毟昰㲞淿齪鳕꠵鞶㔯莛潻㙿㖁笐ꐍ陫䶨㷡砻ꏃ龉ꪢ䆻彼牯扡塃璺ꍲ脤违枏꧸꒡亪淯ꠓꈌ眥䡏讪䒐炠꡵䅮覎贻彔䏘蓸犣㢸㴇꘯䯟宇琕旬人禵䔜䗪ꦎ枢겮늍卷歺ꥺ绬鰸搧ꁮ䎬鈷湷㩮鋁護ꀠ騕浭晟ꦾ羌䣼迢彟厙덱剾睂䖕㓩秌鲈꭯ꜭ刻㲽ꀁ㸀耀炓㲭燀ꮼ닸눗㤫꟔傣闉唏傣㐯䣶ꈃꏣ炀䍇덏鍖ꍄ꤅黪㟛䁄卉䃠殥慷颁帊垺뀨㲰ꋃ唝냎㛶䯺ꟾ䍗窷䍲닄鼅䌔韲怑坛苟别㓀糎꧱䴤䖾垸犑넮沁扼㱦綢㘩ꏢ汜萐끳瓁ꚍꌁ诇錠댆珫깦脶䋷簨䪅㽰攏鉾軴紁꺀瓦ꐣ䒇䌱璐儿綸ꅶ㔑灋霄괮礻喛꫃䩳錐㟭剤笯眡连瘼儃鬀駃僷䇑䖻熜㩅㖑鬵禥轏懰蔯㑽䝿韫䔈刪꿉㭧ꤣ뎺痀㧅樖爖眀哘䗯蹇䅓辉꿿薏彫㑯ꈃ氣㿁逎脚姺欜䒿醰囄꾊ꋹ褛ꇁ伷㨎㟳늣烿괃調돎耝䰭卡錞沵令褕䆋砀긐渽奿ꀽ㷿䗶䲎歼累僰锺㸈唍嗏觬ꐨ䬏ꟾ呝珀䤙怂否坯搧芣宀ꟊ㼚㐲逶䤱荰虭㘀甸ꌇ䇶瑦塨瑛濬닻끄䪍吋㘾墑䁡䃑놥燲鼒䫲ꉈ輺彷聜놜湵䍂䝖熸걐漗菰糊䆸颉叹鯈遦ꑰꎬ鐥㻟控胴鮌尫賅ꔱ㮟䖍殐겾偙菤旖鍜瑠䗆饾郓䗝齀槦珒獇缐庁ꆪ桗䠠ꪆ堆鼼詀帀곖掤殳渱꟞傪刳㨀笡嗱경镘囻甹㸫塵贼鷿厨司䢴箆洩ꆉ烪鏡惮誌盀睦罄꫉ꬖ嗽魚延褰鉿樹淲篫㟊涀狹ꦴ嵣蘒豳ꈯ鶻ꬒ籟ꈋꦽ뎽䠠蔤䎴㜛뎩䇲毱潆ꝙ黁䕒䴝鬆껓錸盏瓤㩖䢢屏鉨辑窣䥖釛燣걨濰幂轟궺葶Ꙛꎵ娋瞠갑瓭ꦁ哂峠拓䶀漶誟뎒䣇臖껚ꃉ繍䌀銯㟣眴瞻姼㸇䂼鮝纰뀛哉갦ꑭ脺琫寷粷㓋诽桳璓瓅衺꽗哈作傃돊㕠搄扉谓酟昡瓠㨌娇櫯ꑆ拫鑷蒡唤羮䣸ꀸ㗷䮩镞撟焀殍鷳㟛旾㯰ꑧ㕣坁㫇阐訕縏俧舡꿂蚞硯ꡪꛏ鎽䁪ꍐ咍돤ꥄ㝍㟬倘꬗豷㑯锼擵ꎊ㐎慮ꓔ特锂뎠犷賾雄塱聁䱲袍㘥㳮닠㓳昶莇鈨痐鰸㨌鳶㧯㨬柡欶囡渿殌䥦戲䏟䰰鲏䘎㢠甿㣵崄嗶貔膸㕓鉤㠵鷳鴦瘭㮧댨癰铉梄꾅笲谕㝿氱ꝰ伞㠼䂔㸊谘鏏銟鍰閥瞟㽱錛湑菸㵙ꃍ壤㣯鼂㬞堚꽻鬯鍽㘥猶䢆㯻籮读殩菡㪣㷿㰌栬膒돝箧柮噡焂걫㘴ꇒ꒻䏧蹝㑜毅䬶䐁幚ꦨ䆁愡낻瓽譼㺽剌ꐨ宯ꐯ㝟碄㤉致Ꞑ鿓摕덝趙籂㫣藡覽끌ꔞ冬銚捸㭡꼈嗿倈茱擭錟椊倢䐾嗼ꏯ钆薁洽漈ꏾꝝ榱讴䓸刭澗㱾㠇狺顕䝃搪懃辝羸ꄀ㜉淢梻揉茤놂瑟㘀厦䨚璕氇胑墁爹뇰꜃縋塣꫐ꆻ囟㛳䈚紦翳殟鑨蔁鋚㚶ꕿ鿺韍忣爙䅀㙣㮀ꞈ㳚䗘Ꞽ魷ꊭ瘅㛿낏냷鴃柇汢良㗽ꐃ㑿䄏祪罔提鐠磄ꪉ꽲㤆戌ꏌ櫠蛞冸粻䛿䬝餾㻬孷悱뇡ꨀꚍ䈂䗶䡤鱨隿瞕㣅䡱䋪怖㑴屟늯굚㔽閃鯡逭鎟䏐뎂呂㒀㩭峦꘠ꂋ댎ꄏ嗼갿㽿ꐞ䠯鰄尰莛剜泵뎋鼠柋ꮰ司鹀玞氱㴁霂稍䢇裀闞꺟廼꣝㬬玞磨䋗ꍎ輁潳䁺㻶䵬忤鮑䇠迃沈ꁥ僷䈦坤茩阀現ꞈꮙ뀊䐗㰰吰䃬甙㩅굚䶁䦖吰簰䍐跼洽㛿ꟻ遷ꝧ籧瑟돛㢂鯼䛯蘊捓䔇㙏酧戋㱵旫ꖲ㿿熑畒㓡㖐䅩㓴踢꫃ꯘ嗰烣瀳㖅䋾忨歴犨価㞝㰄㰁鏁鷅眗鎠鈌颀洿㵮两㖒垜䍕鑏덁ꈷ䕼꼾塇곬殍遼剻窏ꆑ蓭栍厬㴈镨녧硁鲙踄꠭ꠗ㷆愁踀놊佽売鴪侫苇䛘吜戮鯖苮ꇇ俈㓿ꕾ呢㚼ꏨ鄖ꯥ倓돨琝交浄ꒅ縇Ꟈ讷䑀镀皙꫷긁鋥㾧毨箩藁痛琹ꓧ专覰搻䮨唑桂潾䲇䰂笖錯錘吟吤㓀䋬賆訧덐䏇ꍸ㚄돇闧ꗕ놳龗뎠닑銶社ꠂ글玛曧䎁䎀錽㖼ꎆ꯼玡䞇䲟Ꙁ喹㙃䛶ꗢ姥䟀㑿䉡뀝淲㝼㬈逖彯莕䞲嶪苁陚潑苺ꃈ陁束眧荿늝憂剶廻㗘鹡筣賢冋挴ꧫꑤ访姃迺導㺵鈻䜻烫仏垰㧸䊿䤝溟纆ꆴ꒑擳遧珕ꚝ岀衶㔙闚卪孪䮮冕钸꫃陸踨凃ꙁ岎愜謻癓僬綠瞲䇾䋖㱛潦ꈨꃘ仙曆鏧镔㤝䮒ꙶ꼉跕鉤魕痴內袼꧂荨豝莃ꂓ绎奬稻곴擬鏲垲聾苍ꥸ漭㕴ꆋ㣙晀ꔇ蠲丝ꓛ䁶ꠠ痙岑㭥冀兽檪ꩾ颐豌鎃骼栎策㤺鄀䃫因Ʞ钵䋃綡滒㩂麌㒩挕訧致貝秽鱵㗴跙澎筢俫具嬀ꨪ㔔赾垳鰗甎㖯蜻闛僬䵸枰黊芳譖源颼麥竹慲愇橊䢝갍뉵茷䷘掋孤꛻冋㗹꫸㕘ꆀ毣沾浯硯犽傏峵㤟俊巬挽湴煏㽁ꑇ䄉纅䠗댇겜㓅ꉹ䲿䧩㧦㮂霈銎隿꽓吲饃㛋慿膯鋦粼枑勴們忑䊡ꍘ䋸焽舁ꊅꡙ趪㭗挗豞꣦꽻淖䇤礏讫坱鋁皯ꮶ成ꏖ掻帼鶯䯟䠽哘䣲䀁忖㬻捥䛷烟剻꯬役羻㘗醄骞篞饺꣓巨䕴殶䐤銑烄Ꙓ䷊館鬣㒩唏ꆟ醽꧳䋳篾辫㵞ꍄ皔烃蟥꒿刭砂資未䏞燺䭶ꢌ姧楿㭱藪銟誖굖ꑸ靸繃倐䚏䟒薼磌鳵醾垼萠捂賻熖誝꨹鸹賞畷鑄燞燾㹷咋ꇫ荠讈ꨇ副揃궼毐鯦儛垅盏葂뎼뎿哶嶄忕媑指㗒煤揽꬐跕擖鐇嗟늝豼㕻)POL";
struct Actor {
v8::Extractor encoder;
std::array<std::vector<float>,3> kernels, biases;
void init(const dart::GameInfo& gi) {
encoder.init(gi);
std::vector<unsigned char> data;
unsigned bits=0,acc=0;
for(size_t i=0;i+2<sizeof(packed)-1;i+=3) {
auto p=reinterpret_cast<const unsigned char*>(packed+i);
unsigned c=((p[0]&15u)<<12)|((p[1]&63u)<<6)|(p[2]&63u);
acc|=(c-0x3400u)<<bits;bits+=15;
while(bits>=8){data.push_back(acc&255u);acc>>=8;bits-=8;}
}
int at=0, dims[]={256,160,160,86};
for(int k=0;k<3;++k) {
int n=dims[k],m=dims[k+1],sc=at+n*m;
kernels[k].resize(n*m);biases[k].resize(m);
std::memcpy(biases[k].data(),data.data()+sc+4*m,4*m);
for(int j=0;j<m;++j) {
float scale; std::memcpy(&scale,data.data()+sc+4*j,4);
for(int i=0;i<n;++i) {
int q=data[at+j*n+i]; kernels[k][j*n+i]=(q>127?q-256:q)*scale;
}
}
at=sc+8*m;
}
}
void forward(const float* x,float* out) const {
float first[160],second[160];
int dims[]={256,160,160,86};
for(int k=0;k<3;++k) {
float* y=k==0?first:(k==1?second:out);
for(int j=0;j<dims[k+1];++j) {
float value=biases[k][j];
for(int i=0;i<dims[k];++i)value+=x[i]*kernels[k][j*dims[k]+i];
y[j]=k==2?value:value/(1.f+std::exp(-value));
}
x=y;
}
}
dart::Action decide(const dart::Obs& o) {
using namespace dart;
float x[256]{},y[86]; encoder.extract(info(),o,x);forward(x,y);
auto best=[&](int start,int n){return int(std::max_element(y+start,y+start+n)-(y+start));};
auto& p=o.me(); auto& e=o.p[1-o.seat];
double phi=std::atan2(double(p.y-e.y),double(p.x-e.x));
int mb=best(0,17); Action a;
if(mb){double angle=phi+(mb-1)*.392699081698724; a.mx=std::lround(1000*std::cos(angle));a.my=std::lround(1000*std::sin(angle));}
if(o.my_dart().st!=D_HAND)y[18]=-1e20;
if(p.cd)y[20]=-1e20;
if(o.my_dart().st!=D_GROUND && p.st!=S_RECALL)y[21]=-1e20;
a.act=best(17,5);
double angle=phi;
if(a.act==A_THROW)angle+=v8::THROW_DEG[best(22,32)]*.017453292519943;
if(a.act==A_MELEE || a.act==A_DASH)angle+=best(a.act==A_MELEE?54:70,16)*.392699081698724;
a.ax=std::lround(1000*std::cos(angle)); a.ay=std::lround(1000*std::sin(angle));
return a;
}
};
}
namespace foldback {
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
struct Frame { Player body; Dart disc; Action action; };
struct Candidate { V walk, aim; int type=A_NONE; };
struct Bot {
int opening=0;
static int selectOpening(const GameInfo& game) {
const auto& terrain=game.M().c;
switch(std::count(terrain.begin(),terrain.end(),C_PIT)) {
case 424: return 1;
case 344: return 1;
case 256: return 5;
case 416: return 3;
case 220: return 2;
case 312: return 3;
default: return 0;
}
}
bool openingDone=false;
bool scoreCover=false, requireConsensus=false;
int profile=0;
Action proposalFromNetwork;
int chooseProfile(const GameInfo& game) const {
const auto& tiles=game.M().c;
switch(std::count(tiles.begin(),tiles.end(),C_PIT)) {
case 424: return 1;
case 344: return 1;
case 256: return 5;
case 416: return 3;
case 220: return 2;
case 312: return 3;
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
case 344: valueExpert=1; break;
case 256: valueExpert=3; break;
case 416: valueExpert=2; break;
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
Game reconstruct(const Obs& o,int style) {
Obs old=o;
int from=std::max(0,tick-int(gi->cfg.delay));
old.t=from;
old.p[us]=past[from%64].body; old.d[us]=past[from%64].disc;
if(!o.p[them].vis && sight>=0) {
old.p[them]=lastSeen; old.p[them].vx=old.p[them].vy=0;
old.p[them].st=S_FREE; old.p[them].timer=0;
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
if(risk>fogRisk) { score-=1200*(risk-fogRisk); fogRisk=risk; }
}
}
if(!g.p[us].alive || !g.p[them].alive) {
double late=1.-k*.032;
if(!g.p[us].alive && !g.p[them].alive) return score-60;
if(!g.p[us].alive) return score-(profile==1 ? 1000:1700)*late;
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
bool clear=true;
for(int k=1;k<=int(std::ceil(steps));++k)
if(!ground(here+(pickup-here).unit()*(k*gi->cfg.run_v),tick+k)) clear=false;
if(clear) unsafeRecall=true;
}
}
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
auto blocked=[&](const Candidate& c) {
return unsafeRecall && (c.type==A_RECALL ||
(p.st==S_RECALL && c.type==A_NONE && c.walk.length()<.01));
};
if(ready) {
const Action& z=proposalFromNetwork;
Candidate c{{double(z.mx),double(z.my)},{double(z.ax),double(z.ay)},int(z.act)};
if(!blocked(c)) consider(c,740.);
}
for(int i=0;i<planner.available;++i) {
const auto& r=planner.alternatives[i];
Candidate c{{r.move.x,r.move.y},{r.aim.x,r.aim.y},r.action};
if(!blocked(c)) consider(c,750.0*.36/(1+i));
}
Candidate primary{{double(guide.mx),double(guide.my)},
{double(guide.ax),double(guide.ay)},int(guide.act)};
if(!blocked(primary)) consider(primary,750.0);
Action a=command(chosen.walk,chosen.type,chosen.aim);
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
actionnet::Actor policy;
astra_planner::Bot planner;
foldback::Bot defender;
void init(const dart::GameInfo& game) {
policy.init(game);
planner.init(game);
defender.init(game);
}
dart::Action decide(const dart::Obs& obs) {
defender.proposalFromNetwork=policy.decide(obs);
auto proposal=planner.decide(obs);
auto action=defender.decide(obs,proposal,planner);
planner.history[obs.t%astra_planner::HIST].action=action;
planner.previousMove=astra_planner::Vec{double(action.mx),double(action.my)}.unit();
return action;
}
};
DART_MAIN(Duelist)
