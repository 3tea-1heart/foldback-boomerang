// Hybrid duel entrant. Route planner adapted from the official GPT-6.2 Astra team finalist.
// Source: https://github.com/chen-006/meow-ai-arena/tree/988f5b8718d7d1a9e56e7b54417e04721f5acdac/boomerang-team/bots/gpt-6.2-astra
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
#include <sstream>
#include <string>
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
vector<vector<Edge>> walk;
vector<char> stand;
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
int node(Vec p) const {
int x=std::clamp(int(std::lround(p.x/CELL)),0,map.nx);
int y=std::clamp(int(std::lround(p.y/CELL)),0,map.ny);
return y*(map.nx+1)+x;
}
Vec nodePos(int j) const { return vec((j%(map.nx+1))*CELL,(j/(map.nx+1))*CELL); }
double walkDistance(const vector<float>& field,Vec p) const {
double gx=std::clamp(p.x/CELL,0.,double(map.nx)-1e-5);
double gy=std::clamp(p.y/CELL,0.,double(map.ny)-1e-5);
int x=int(gx),y=int(gy),stride=map.nx+1,i=y*stride+x;
double u=gx-x,v=gy-y;
return (1-v)*((1-u)*field[i]+u*field[i+1])+v*((1-u)*field[i+stride]+u*field[i+stride+1]);
}
};
struct Past {
Player me;
Dart dart;
Action action;
};
struct Line {
Vec a,b;
bool on=false, homing=false;
};
struct Threat {
array<Line,HORIZON> s{};
array<Line,MAX_DELAY> past{};
double weight=0;
bool known=false, returning=false;
int owner=-1;
int signal=0;
int kingHit=99;
double kingDanger=0;
int allySeat=-1, allyHit=99;
double allyDanger=0;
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
int countedAt=-1;
array<int,3> opportunities{}, attempts{};
array<double,MAXP> receiver{};
array<double,5> dodgeCount{};
double dodgeMass=0;
};
struct DodgeTrial {
int tick=-1000;
array<array<array<Vec,MODES>,5>,3> endpoints{};
array<double,MODES> weight{};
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
bool intercept=false;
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
array<DodgeTrial,MAXP> dodgeTrials{};
array<array<double,5>,MAXP> dodgeWeights{};
array<double,MAXP> dodgeTrust{};
struct Scene { int time=-1; array<Player,MAXP> seen{}; };
array<Scene,HIST> scenes{};
array<Fog,MAXP> fog{};
vector<Threat> threats;
vector<Rush> rushes, friendlySwings;
vector<int> primaryDarts;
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
int side=0, ownKing=-1, enemyKing=-1, assigned=-1, point=-1;
int wing=-1, pace=0, duty=0, islandTiming=3, kingStyle=0;
bool roam=false, crossed=false, king=false, modelContact=true, groupLearning=true, mobileRing=false, royalPush=true, coverFriends=true;
struct Rally { int start,end; Vec position; };
vector<Rally> rallies;
bool rallyActive=false;
int marked=-1, forward=1;
Vec goal, guide;
double goalWeight=3., navHere=0, shootRisk=1, kingKickRisk=1;
double zoneThreat=0, zoneRelief=0, urgency=0;
int navPhase=-1, navGoal=-1, navTime=-100, pointSince=-200;
int previousAlive=-2, lastFloor=100000;
int screenTime=-100, screenPhase=-1;
Vec screenGoal;
vector<float> nav;
vector<int> nextNode;
vector<vector<float>> pointDistances;
array<int,MAXP> lanes{};
array<Vec,MAXP> spawnGuess{};
array<bool,MAXP> seenAlive{};
array<double,MAXP> spawnAccuracy{};
array<double,MAXP> importance{};
array<double,MAXP> setupSupport{}, incomingSupport{};
array<int,MAXP> kingLives{},kingInv{},immuneUntil{};
bool guardRim=false;
bool exactDuels=false, finalAssist=true;
bool readOpening=false, openingDone=false;
bool planLeaps=true, leapActive=false;
int leapTime=-100,leapPhase=-1, leapNav=-1;
Vec leapStart{},leapEnd{};
array<int,MAXP> dueSeen{};
struct Packet { int time=-100, run=0, intent=0, since=-100; Vec where{}, velocity{}; };
array<Packet,MAXP> radio{};
int localEnemies=0, localFriends=0;
int ringPoint=-1,ringTick=-100;
Vec ringSite{};
Vec orient(Vec p) const {
return side?vec(gi->M().width(),gi->M().height())-p:p;
}
void readPlan() {
side=int(gi->team[seat]); ownKing=gi->king[side]; enemyKing=gi->king[1-side];
king=seat==ownKing;
const std::string& name=gi->names[seat];
lanes.fill(-1);
for(int k=0;k<n;++k) if(gi->team[k]==side) {
const std::string& who=gi->names[k];
std::string label=who=="sol" || who=="grok"?"A":who=="hydrogen" || who=="kimi"?"C":"B";
lanes[k]=gi->point_index(label);
}
wing=(name=="sol" || name=="hydrogen")?1:-1;
duty=name=="hydrogen"?-1:name=="kimi"?0:1;
roam=name=="grok";
std::istringstream lines(gi->plan);
for(std::string line;std::getline(lines,line);) {
std::istringstream words(line);
std::string key,who,value;
if(!(words>>key>>who>>value)) continue;
if(key=="lane" && (value=="A" || value=="B" || value=="C")) {
for(int k=0;k<n;++k) if(gi->team[k]==side && (gi->names[k]==who || who=="ALL"))
lanes[k]=gi->point_index(value);
}
if(who!=name && who!="ALL") continue;
if(key=="wing") wing=value=="N"?-1:value=="S"?1:0;
if(key=="role") duty=value=="HUNT"?1:value=="GUARD"?-1:0;
if(key=="pace") pace=value=="PRESS"?1:value=="SAFE"?-1:0;
if(key=="flex") roam=value=="ROAM";
if(key=="island") islandTiming=value=="RIM"?2:value=="LATE"?1:value=="EARLY"?0:3;
if(key=="kingstyle") kingStyle=value=="SHELTER"?-1:value=="RAID"?1:value=="SCREEN"?2:value=="COUNTER"?3:value=="COVER"?4:0;
if(key=="contact") modelContact=value!="OFF";
if(key=="learn") groupLearning=value!="OFF";
if(key=="ring") mobileRing=value!="FIXED";
if(key=="push") royalPush=value!="PLAIN";
if(key=="aid") coverFriends=value!="ROYAL";
if(key=="rim") guardRim=value=="INNER";
if(key=="duel") exactDuels=value!="BASIC";
if(key=="finish") finalAssist=value!="SOLO";
if(key=="opening") readOpening=value=="READ";
if(key=="leap") planLeaps=value!="OFF";
if(key=="screen") forward=value=="DEEP"?2:value=="RING"?0:1;
if(key=="mark") {
marked=value=="KING"?enemyKing:-1;
for(int k=0;k<n;++k) if(gi->team[k]!=side && gi->names[k]==value) marked=k;
}
if(key=="rally" && rallies.size()<10) {
int a,b; double x,y; char first,second,third;
std::istringstream data(value);
if(data>>a>>first>>b>>second>>x>>third>>y && first==',' && second==',' && third==',' &&
0<=a && a<b && b<=c->steps && x>=0 && y>=0 && x*1000<=gi->M().width() && y*1000<=gi->M().height())
rallies.push_back({a,b,orient({1000*x,1000*y})});
}
}
assigned=lanes[seat]; point=assigned;
if(ownKing>=0) kingLives[ownKing]=int(c->king_lives);
if(enemyKing>=0) kingLives[enemyKing]=int(c->king_lives);
}
void watchKings() {
if(ownKing<0 || enemyKing<0) return;
for(int k:{ownKing,enemyKing}) {
int seen=now-(k==seat?0:lag);
if(obs->p[k].vis) {
kingLives[k]=int(obs->lives[k]); immuneUntil[k]=seen+int(obs->inv[k]);
}
kingInv[k]=std::max(0,immuneUntil[k]-seen);
}
}
int message(const Player& me,int act) const {
int intent=0;
if(act==A_THROW) intent=1;
else if(act==A_MELEE) intent=2;
else if(act==A_DASH) intent=3;
else if(me.st==S_THROW) intent=1;
else if(me.st==S_SLASH || me.st==S_KICK) intent=2;
else if(me.st==S_DASH) intent=3;
int x=std::clamp(cell_index(me.x),0,63),y=std::clamp(cell_index(me.y),0,63);
return x+64*y+4096*intent+16384*(now%4);
}
void receive() {
if(!now) return;
for(int k=0;k<n;++k) if(is_mate(*gi,k)) {
int v=int(obs->p[k].msg),time=now-1;
int x=v&63,y=(v>>6)&63;
if(!v || v>>14!=time%4 || !gi->M().inside(x,y)) continue;
Vec at=vec(cell_center(x),cell_center(y));
if(obs->p[k].alive && (at-pos(obs->p[k])).sq()>3700.*3700) continue;
Packet& p=radio[k];
bool contiguous=p.time==time-1 && (at-p.where).sq()<1550.*1550;
Vec delta=at-p.where;
p.velocity=contiguous?p.velocity*0.56+delta*0.44:Vec{};
int intent=(v>>12)&3;
if(!contiguous || intent!=p.intent) p.since=time;
p.run=contiguous?p.run+1:1; p.time=time; p.where=at; p.intent=intent;
}
}
void watchRespawns() {
if(c->mode!=M_CONTROL) return;
int seen=now-lag;
for(int k=0;k<n;++k) if(gi->team[k]!=side) {
const Player& p=obs->p[k];
if(!p.alive) { dueSeen[k]=seen+int(p.timer); seenAlive[k]=false; continue; }
if(p.vis && seen==0) {
spawnGuess[k]=pos(p); spawnAccuracy[k]=0.66;
} else if(p.vis && dueSeen[k]>0 && seen>=dueSeen[k] && seen<=dueSeen[k]+2 &&
orient(pos(p)).x>=gi->M().width()-7400) {
int age=seen-dueSeen[k];
if(!age || (!seenAlive[k] && spawnAccuracy[k]<0.85)) {
spawnGuess[k]=pos(p)-vel(p)*age;
spawnAccuracy[k]=age?0.81:1.;
}
}
seenAlive[k]=true;
}
}
void rememberScene() {
int t=now-lag;
Scene& frame=scenes[t%HIST];
if(frame.time==t) return;
frame.time=t;
for(int k=0;k<n;++k) frame.seen[k]=k==seat?history[t%HIST].me:obs->p[k];
}
void watchReactions() {
const int t=now-lag,react=int(c->delay)+1;
const int offset[3]={3,6,9};
for(int k=0;k<n;++k) {
DodgeTrial& trial=dodgeTrials[k];
int elapsed=t-trial.tick-react;
if(elapsed<3 || elapsed>9) continue;
const Player& target=obs->p[k];
if(!target.alive) {trial.tick=-1000; continue;}
if(!target.vis) continue;
for(int j=0;j<3;++j) if(elapsed==offset[j]) {
array<double,5> likelihood{};
for(int u=0;u<5;++u) for(int m=0;m<MODES;++m) {
double error=(trial.endpoints[j][u][m]-pos(target)).len();
likelihood[u]+=trial.weight[m]*std::exp(-error/(420.+offset[j]*25.));
}
double highest=*std::max_element(likelihood.begin(),likelihood.end());
double lowest=*std::min_element(likelihood.begin(),likelihood.end());
double total=0; for(double w:likelihood) total+=w;
if(highest<0.11 || total<1e-6) continue;
double evidence=(highest-lowest)/(highest+0.03)*0.52;
Learning& l=learned[k];
l.dodgeMass=l.dodgeMass*0.965+evidence;
for(int u=0;u<5;++u) l.dodgeCount[u]=0.965*l.dodgeCount[u]+evidence*likelihood[u]/total;
}
}
}
void recordThrow(int k) {
if(!groupLearning || k<0 || !people[k].active || !people[k].enemy || !obs->p[k].vis) return;
const Person& target=people[k];
DodgeTrial& trial=dodgeTrials[k]; trial.tick=now;
const int offset[3]={3,6,9};
for(int m=0;m<MODES;++m) {
trial.weight[m]=target.model[m].w;
for(int a=0;a<3;++a) {
int j=std::min(FUTURE,int(c->delay)+1+offset[a]);
trial.endpoints[a][0][m]=target.model[m].b[j].point();
for(int u=0;u<4;++u) trial.endpoints[a][u+1][m]=target.evade[m][u].point[j];
}
}
}
int distanceBand(double d) const { return d<3500.?0:d<5200.?1:2; }
int phase(int t) const {
if(t<c->col_start) return 0;
return std::min(int(terrain.size())-1,1+int((t-c->col_start)/c->col_every));
}
const Terrain& land(int t) const { return terrain[phase(t)]; }
bool pit(Vec p,int t) const { return cell_of_point(*c,gi->M(),ir(p.x),ir(p.y),t)==C_PIT; }
bool wall(Vec a,Vec b,int t) const {
const Terrain& z=land(t);
i64 ax=ir(a.x), ay=ir(a.y), bx=ir(b.x), by=ir(b.y);
if(!z.wallsInBox(cell_index(std::min(ax,bx)-1),cell_index(std::min(ay,by)-1),
cell_index(std::max(ax,bx)+1),cell_index(std::max(ay,by)+1))) return false;
return wall_between(z.map,ax,ay,bx,by);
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
double kickExposure(Vec victim,Vec from,int t) const {
double direct=pitBehind(victim,from,t)?1.:0.;
Vec lateral=from.left()*0.32;
double sides=double(pitBehind(victim,from+lateral,t))+double(pitBehind(victim,from-lateral,t));
return 0.59*direct+0.205*sides;
}
double emptyChance(int k,int dt) const {
const Person& foe=people[k];
if(foe.ready>dt) return 1.;
if(!foe.hand) return foe.observed.st==S_THROW?0.78:0.52;
if(foe.observed.st==S_SLASH || foe.observed.st==S_SLASHED)
return dt+lag<foe.observed.timer+c->throw_pre?0.:0.15;
return 0.08+0.28*sat((dt+lag-c->throw_pre)/8.);
}
void init(const GameInfo& game) {
gi=&game; c=&gi->cfg; seat=gi->seat; n=gi->n;
readPlan();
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
if(c->mode!=M_CONTROL && base.nwave>0) lastFloor=int(c->col_start+(base.nwave-1)*c->col_every);
terrain.resize(base.nwave+1);
Vec sum{}; double total=0;
for(int y=0;y<base.ny;++y) for(int x=0;x<base.nx;++x) {
if(base.wave(x,y)<0 && (base.at(x,y)==C_GRASS || base.at(x,y)==C_FLOOR)) {
sum=sum+vec(cell_center(x),cell_center(y)); total++;
}
}
home=total?sum*(1/total):vec(base.width()/2,base.height()/2);
for(int f=0;f<=base.nwave;++f) makeTerrain(f);
for(const Point& zone:gi->points) {
vector<int> unused;
pointDistances.emplace_back();
int destination=closestNode(terrain[0],vec(zone.x,zone.y),false);
distanceField(terrain[0],destination,pointDistances.back(),unused);
}
lastSeen.fill(-1000); contactTime.fill(-1000);
for(int k=0;k<n;++k) {
Vec start=gi->spx[k]>=0?vec(gi->spx[k],gi->spy[k]):orient(vec(base.width()-4200,base.height()/2));
last[k].x=ir(start.x); last[k].y=ir(start.y); lastSeen[k]=0; spawnGuess[k]=start;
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
if(base.wave(x,y)<0 || base.wave(x,y)==base.nwave-1) {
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
makeWalk(z,t);
}
bool walkable(Vec p,int t,const Terrain& z) const {
return !pit(p,t) && !circle_hits_wall(z.map,c->body_r,ir(p.x),ir(p.y));
}
void makeWalk(Terrain& z,int t) {
int width=z.map.nx+1,height=z.map.ny+1;
z.stand.resize(width*height); z.walk.resize(width*height);
for(int j=0;j<width*height;++j) z.stand[j]=walkable(z.nodePos(j),t,z);
for(int y=1;y<height-1;++y) for(int x=1;x<width-1;++x) {
int j=y*width+x;
if(!z.stand[j]) continue;
Vec a=z.nodePos(j);
for(auto offset : {std::pair<int,int>{1,0},{0,1},{1,1},{-1,1}}) {
auto [dx,dy]=offset; int k=(y+dy)*width+x+dx;
if(!z.stand[k]) continue;
Vec b=z.nodePos(k), mid=(a+b)*0.5;
if(!walkable(mid,t,z)) continue;
double clearance=z.sample(z.room,mid);
float cost=float((b-a).len()/1000.+0.15*sat((520-clearance)/470));
z.walk[j].push_back({k,cost}); z.walk[k].push_back({j,cost});
}
}
}
void openingAssignment() {
if(!readOpening || openingDone || now>16 || (c->mode!=M_CONTROL && c->mode!=M_ELIM)) return;
int seen=0; for(int k=0;k<n;++k) seen+=people[k].active && people[k].enemy && obs->p[k].vis;
if(seen<3 && now<7) return;
openingDone=true;
int zones=c->mode==M_CONTROL?int(gi->points.size()):2;
if(zones<2 || zones>3) return;
array<Vec,3> goals{}; array<double,3> allies{},foes{};
for(int j=0;j<zones;++j) goals[j]=c->mode==M_CONTROL?vec(gi->points[j].x,gi->points[j].y):
orient(vec(gi->M().width()/2,gi->M().height()/2+(j==0?-5000:5000)));
for(int k=0;k<n;++k) if(k!=seat && people[k].active) {
bool enemy=people[k].enemy;
if(enemy && !obs->p[k].vis) {for(int j=0;j<zones;++j) foes[j]+=1./zones; continue;}
Vec at=prediction(k,2).point();
array<double,3> mass{}; double sum=0.;
for(int j=0;j<zones;++j) {
double d=(at.y-goals[j].y)/(zones==3?2900.:3600.);
mass[j]=std::exp(-0.64*d*d); sum+=mass[j];
}
for(int j=0;j<zones;++j) {
double p=mass[j]/std::max(1e-9,sum);
if(enemy) foes[j]+=p;
else if(zones==3 && lanes[k]>=0) allies[j]+=0.74*(lanes[k]==j)+0.26*p;
else allies[j]+=p;
}
}
int selected=0; double best=-1e30;
for(int j=0;j<zones;++j) {
double ours=allies[j],theirs=foes[j],value;
if(zones==3) {
auto control=[](double d){return 1./(1.+std::exp(-1.6*d));};
double before=control(ours-theirs-0.12);
if(ours+theirs<0.75) before*=sat((ours+theirs)/0.75);
double after=control(ours+1.7-theirs);
double travel=terrain[0].walkDistance(pointDistances[j],here);
value=11.5*(after-before)-0.26*travel+0.82*(j==assigned);
} else {
value=-1.9*std::max(0.,theirs-ours-0.85)-0.65*std::max(0.,ours-2.6);
value+=0.90*std::min(1.,ours)*std::min(1.,theirs);
value-=0.20*std::abs(goals[j].y-here.y)/1000.;
if((j==0?-1:1)==wing) value+=0.4;
}
if(value>best) {best=value; selected=j;}
}
if(zones==3) { assigned=point=lanes[seat]=selected; pointSince=now; }
else wing=selected==0?-1:1;
}
void selectPoint() {
if(assigned<0 || !roam) { point=assigned; return; }
const Point& post=gi->points[assigned];
const auto& postDistance=pointDistances[assigned];
bool relief=false, challenge=false;
for(int k=0;k<n;++k) if(k!=seat) {
bool alive=people[k].active;
Vec at=alive?prediction(k,0).point():spawnGuess[k];
double walk=terrain[0].walkDistance(postDistance,at);
if(!people[k].enemy) relief|=lanes[k]==assigned || (alive && walk<4.3);
else challenge|=walk<7.8 || (std::abs(at.y-post.y)<3800 && walk<19.5);
}
if(!relief && (challenge || obs->owner[assigned]!=side || now<100)) {
if(point!=assigned) pointSince=now;
point=assigned; return;
}
if(point>=0 && now-pointSince<82) return;
if(point>=0 && obs->taking[point]==side && obs->prog[point]>0 &&
(here-vec(gi->points[point].x,gi->points[point].y)).len()<=gi->points[point].r) return;
int owned=0; for(int i=0;i<int(gi->points.size());++i) owned+=obs->owner[i]==side;
double best=-1e20; int selected=assigned;
for(int i=0;i<int(gi->points.size());++i) {
const Point& zone=gi->points[i]; Vec center=vec(zone.x,zone.y);
const vector<float>& field=pointDistances[i];
double travel=std::max(0.,terrain[0].walkDistance(field,here)-zone.r/1000.);
double allies=0,foes=0,nearestFoe=100;
for(int k=0;k<n;++k) if(k!=seat) {
bool enemy=people[k].enemy, active=people[k].active;
Vec from=active?prediction(k,2).point():spawnGuess[k];
double d=terrain[0].walkDistance(field,from);
double otherEta=std::max(0.,d-zone.r/1000.)+(!active?std::max<i64>(0,obs->p[k].timer-lag)*0.20:0.);
double influence=0.75*sat((12.-otherEta)/9.)+0.25*sat((travel+5.-otherEta)/5.);
if(now<70 || !active) {
double committed=enemy?sat(1.-std::abs(from.y-center.y)/5200.):double(lanes[k]==i);
double opening=active?0.78:0.35;
influence=(1.-opening)*influence+opening*committed*(active?1.:0.62);
}
if(enemy) { foes+=influence; nearestFoe=std::min(nearestFoe,otherEta); }
else allies+=influence;
}
bool ours=obs->owner[i]==side;
auto chance=[](double balance) { return 1./(1.+std::exp(-1.8*balance)); };
double balance=allies-foes+(ours?0.28:-0.18);
double without=chance(balance);
double quiet=sat(1.-(allies+foes)/0.9);
without=without*(1.-quiet)+(ours?0.98:0.02)*quiet;
double with=chance(balance+1.55);
double v=12.5*(with-without)-0.29*std::min(28.,travel);
if(ours && nearestFoe>7. && allies>0.6) v-=1.1;
if(ours && owned>=2 && foes>0.5) v+=0.65;
if(!ours && owned<2 && allies<0.7) v+=0.8;
if(ours && obs->taking[i]==1-side) v+=1.25*sat((12.-travel)/10.);
if(i==assigned) v+=now<65?2.6:1.15;
if(i==point) v+=1.55;
if(v>best) { best=v; selected=i; }
}
if(point!=selected) { point=selected; pointSince=now; }
}
void objective() {
Vec local=orient(here), middle=vec(gi->M().width()/2,gi->M().height()/2);
int routeWing=wing?wing:(local.y<=middle.y?-1:1);
shootRisk=1.; kingKickRisk=1.; goal=home; goalWeight=1.;
if(c->mode==M_CONTROL) {
selectPoint();
if(point<0) return;
const Point& p=gi->points[point];
Vec center=orient(vec(p.x,p.y));
bool ours=obs->owner[point]==side;
double allies=0; zoneThreat=zoneRelief=0.;
for(int k=0;k<n;++k) if(people[k].active) {
double d=(prediction(k,2).point()-vec(p.x,p.y)).len();
if(people[k].enemy) zoneThreat+=sat((5500.-d)/3000.);
else {zoneRelief+=sat((3500.-d)/1450.); allies+=d<3500.;}
}
int ourPoints=0, theirPoints=0;
for(int i=0;i<int(gi->points.size());++i) {
ourPoints+=obs->owner[i]==side; theirPoints+=obs->owner[i]==1-side;
}
double remaining=std::max(1.,double(c->steps-now));
double lead=double(obs->score[side]-obs->score[1-side]);
urgency=sat(0.42*(theirPoints-ourPoints)+0.85*sat(-lead/(remaining+100)));
double offset=ours?(allies?1700.:700.):-470.;
double lateral=(seat%5==2 || seat%5==3)?620.:-180.;
goal=orient(center+Vec{offset,lateral});
if(ours && forward && obs->taking[point]!=1-side) {
int camp=-1; double best=1e30,nearestInvader=1e30;
for(int k=0;k<n;++k) if(gi->team[k]!=side) {
if(people[k].active)
nearestInvader=std::min(nearestInvader,(prediction(k,1).point()-vec(p.x,p.y)).len());
if(spawnAccuracy[k]<0.6 || obs->p[k].alive) continue;
Vec base=orient(spawnGuess[k]);
if(std::abs(base.y-center.y)>3500) continue;
double d=std::abs(base.y-center.y)+std::abs(obs->p[k].timer-lag-30)*28.;
if(d<best) {best=d; camp=k;}
}
if(camp>=0 && nearestInvader>4750 && (allies || forward==2 || nearestInvader>8500)) {
Vec base=orient(spawnGuess[camp]); double bestSite=-1e30;
for(double dy:{-1120.,0.,1120.}) for(double gap:{4200.,5400.,6500.}) {
Vec post=orient({std::clamp(base.x-gap,center.x+2400.,center.x+(forward==2?6700.:5200.)),center.y+dy});
if(!walkable(post,now,land(now)) || wall(post,spawnGuess[camp],now)) continue;
double v=-0.58*std::abs((post-spawnGuess[camp]).len()-4550.)-0.32*(here-post).len();
if(v>bestSite) {bestSite=v; goal=post;}
}
}
}
goalWeight=ours?3.2:5.1+1.1*urgency;
if(obs->taking[point]==1-side) goalWeight=6.1;
shootRisk=0.90-0.19*urgency;
if(mobileRing) chooseCircleSite(p);
} else if(c->mode==M_ELIM) {
double bank=middle.y+routeWing*5100.;
if(std::abs(local.x-middle.x)<1300 && std::abs(local.y-bank)<2750) crossed=true;
if((here-middle).len()<3400) crossed=true;
int hold=islandTiming==2?260:islandTiming==1?110:0;
if(now<hold || (wing && !crossed && now<180 && local.x<middle.x-1450)) {
goal=orient({middle.x-1000.,bank}); goalWeight=2.9;
} else {
goal=orient({middle.x-200.,middle.y+routeWing*380.});
goalWeight=now<220?2.8:4.5;
}
} else if(c->mode==M_KING) {
Vec selfKing=king?here:ownKing>=0 && people[ownKing].active?prediction(ownKing,2).point():home;
Vec quarry=enemyKing>=0 && people[enemyKing].active?prediction(enemyKing,2).point():orient({gi->M().width()-4500.,middle.y});
if(king) {
shootRisk=kingLives[seat]>2?0.53:kingLives[seat]==2?0.74:1.27;
kingKickRisk=1.65;
bool sheltered=kingStyle<0 && now<185 && enemies>=3;
Vec station=sheltered?Vec{4100.,middle.y}:Vec{middle.x-2450.,middle.y+routeWing*1450.};
if(kingStyle==1 && now<240) station=orient(quarry)*0.42+Vec{middle.x-800.,middle.y}*0.58;
double squeeze=sat((now-250)/170.);
station=station*(1-squeeze)+Vec{middle.x-350.,middle.y+routeWing*450.}*squeeze;
goal=orient(station); goalWeight=sheltered?3.8:2.4;
if(enemies<=2 && kingLives[seat]>1 && now<450 && (quarry-here).len()<11500) {
goal=quarry; goalWeight=1.75;
}
if(kingStyle>=3) {
int inv=int(kingInv[seat]);
shootRisk*=kingLives[seat]==1?1.20:0.92;
kingKickRisk=1.95;
if(inv>=10 && focus>=0) {
int target=focus;
if(enemyKing>=0 && people[enemyKing].active &&
kingInv[enemyKing]<=lag+8 && people[enemyKing].dist<8200) target=enemyKing;
Vec at=prediction(target,7).point();
double gap=(at-here).len();
if(gap<1900+inv*c->run_v && !wall(here,at,now)) {
goal=at+(here-at).unit(obs->my_dart().st==D_HAND?950.:1280.);
goalWeight=4.0;
}
}
}
if(kingStyle==4 && kingLives[seat]>1 && kingInv[seat]<10 && now<395) {
double best=-1e30; int ally=-1,foe=-1;
for(int a=0;a<n;++a) if(people[a].active && !people[a].enemy && people[a].dist<12500) {
Vec pa=prediction(a,3).point();
for(int e=0;e<n;++e) if(people[e].active && people[e].enemy) {
Vec pe=prediction(e,3).point(); double gap=(pa-pe).len();
if(gap>12000 || wall(pa,pe,now)) continue;
double v=-0.18*std::abs(gap-5100.)-0.21*people[a].dist+
410*sat((6.-people[e].ready)/6.)+220*(e==enemyKing);
if(v>best) {best=v; ally=a; foe=e;}
}
}
if(ally>=0) {
Vec pa=prediction(ally,4).point(),direction=(prediction(foe,4).point()-pa).unit();
Vec front=pa+direction*1950.;
Vec a=front+direction.left()*1480.,b=front-direction.left()*1480.;
auto cost=[&](Vec p) {
return (p-here).len()+2500.*(!walkable(p,now+8,land(now+8)))+
1100.*kickExposure(p,p-prediction(foe,4).point(),now+8);
};
goal=cost(a)<cost(b)?a:b; goalWeight=3.7;
}
}
} else {
double kingDanger=1e9;
for(int j=0;j<n;++j) if(people[j].active && people[j].enemy)
kingDanger=std::min(kingDanger,(prediction(j,0).point()-selfKing).len());
bool escort=duty<0 || (duty==0 && kingDanger<8300) || (kingDanger<3700 && (here-selfKing).len()<6500);
if(escort) {
Vec towards=(quarry-selfKing).unit();
goal=selfKing+towards*2500.+towards.left()*(routeWing*(side?-1.:1.)*1350.);
} else {
Vec to=orient(quarry);
goal=orient({to.x-1300.,to.y+routeWing*(now<130?2100.:1150.)});
}
goalWeight=escort?2.8:2.75;
if(now>380) { double p=0.75*sat((now-380)/150.); goal=goal*(1-p)+home*p; }
shootRisk=0.87;
}
}
shootRisk*=1.-0.14*pace;
}
void chooseCircleSite(const Point& zone) {
Vec center=vec(zone.x,zone.y);
if((goal-center).len()>zone.r+200 || (here-center).len()>8800) return;
if(ringPoint==point && now-ringTick<5) { goal=ringSite; return; }
const Terrain& z=land(now);
bool ours=obs->owner[point]==side, armed=obs->my_dart().st==D_HAND;
double best=-1e30;
Vec selected=goal;
auto examine=[&](Vec site) {
if(!walkable(site,now,z)) return;
double v=0.,closest=100.,second=100.,fire=0.;
for(int k=0;k<n;++k) if(people[k].active) {
Vec at=prediction(k,4).point(),axis=site-at;
double d=axis.len()/1000.;
if(!people[k].enemy) {
v-=2.6*std::max(0.,1.85-d);
continue;
}
if(d>10.) continue;
if(d<closest) { second=closest; closest=d; } else second=std::min(second,d);
bool clear=!wall(site,at,now);
double ready=sat((8.-people[k].ready)/8.);
if(clear) {
double danger=sat((7.6-d)/3.8)*(0.39+0.61*ready);
v-=danger*(armed?2.0:3.25);
fire=std::max(fire,sat((7.3-d)/2.)*(0.95+0.65*(1.-ready)));
}
if(d<4.7 && people[k].ready>3 && pitBehind(site,axis,now+5))
v-=1.65*sat((4.7-d)/2.4);
}
v+=(armed?1.8:0.38)*fire-1.25*sat((5.-second)/2.8);
v+=0.95*std::min(1.45,z.sample(z.room,site)/1000.);
v-=0.48*(site-goal).len()/1000.+0.20*(site-here).len()/1000.;
if(ringPoint==point) v-=0.15*std::min(2.,(site-ringSite).len()/1000.);
if(ours && zoneThreat<0.4) v+=0.3*(orient(site).x-orient(center).x)/1000.;
if(v>best) {best=v; selected=site;}
};
examine(center);
for(double radius:{0.46,0.83}) for(int i=0;i<32;i+=4)
examine(center+compass[i]*(radius*zone.r));
ringPoint=point; ringTick=now; ringSite=selected; goal=selected;
}
int closestNode(const Terrain& z,Vec where,bool reachable) const {
int direct=z.node(where);
if(z.stand[direct] && (!reachable || nextNode[direct]>=0)) return direct;
int best=-1; double ds=1e30;
for(int j=0;j<int(z.stand.size());++j) {
if(!z.stand[j] || (reachable && nextNode[j]<0)) continue;
double v=(z.nodePos(j)-where).sq();
if(v<ds) { ds=v; best=j; }
}
return best;
}
void chooseFiringPosition() {
bool skirmish=c->mode==M_ELIM && islandTiming==3 && now<400;
bool fieldKing=king && (kingStyle==2 || ((kingStyle==3 || kingStyle==4) && kingInv[seat]<10 &&
(kingLives[seat]==1 || (kingStyle==3 && localEnemies>=2)))) && now<475;
if(!skirmish && !fieldKing) return;
if(nearest>13700) return;
const Vec anchor=goal;
const Terrain& z=land(now);
if(now-screenTime>=10 || screenPhase!=phase(now)) {
screenTime=now; screenPhase=phase(now); screenGoal=anchor;
int start=closestNode(z,here,false);
if(start<0) return;
array<Vec,MAXP> sites{}, support{};
array<double,MAXP> supportDist{};
for(int k=0;k<n;++k) if(people[k].active) sites[k]=prediction(k,3).point();
for(int k=0;k<n;++k) if(people[k].active && people[k].enemy) {
supportDist[k]=1e8;
for(int a=0;a<n;++a) if(people[a].active && !people[a].enemy) {
double d=(sites[a]-sites[k]).len();
if(d<supportDist[k]) {supportDist[k]=d; support[k]=sites[a]-sites[k];}
}
support[k]=support[k].unit();
}
using Node=std::pair<float,int>;
std::priority_queue<Node,vector<Node>,std::greater<Node>> pending;
vector<float> distance(z.stand.size(),1e4f);
distance[start]=0; pending.push({0,start});
double best=-1e30; bool armed=obs->my_dart().st==D_HAND;
while(!pending.empty()) {
auto [walk,j]=pending.top(); pending.pop();
if(walk!=distance[j]) continue;
Vec p=z.nodePos(j); double room=z.sample(z.room,p)/1000.;
double attack=0, incoming=0, strongest=0, allyGap=100.;
for(int k=0;k<n;++k) if(people[k].active) {
Vec diff=p-sites[k]; double d=diff.len()/1000.;
if(!people[k].enemy) { allyGap=std::min(allyGap,d); continue; }
if(d>10.) continue;
bool clear=!wall(p,sites[k],now);
double ready=sat((8.-people[k].ready)/8.);
Vec axis=diff.unit();
double flankQuality=sat((supportDist[k]<7700?std::abs(axis.dot(support[k].left())):0.)*1.15);
double exposure=sat((7.6-d)/4.4)*(0.35+0.65*ready)*(clear?1.:0.13);
exposure+=sat((3.8-d)/1.8)*(ready?0.7:0.32);
incoming+=exposure; strongest=std::max(strongest,exposure);
double offset=armed?(ready>0.4?4.0:2.5):5.3;
double window=sat((8.1-d)/2.2)*sat((d+0.35)/offset);
double opening=window*(clear?1.:0.21)*(3.9+2.3*flankQuality+2.3*(1.-ready));
attack=std::max(attack,opening*people[k].confidence*std::min(1.55,attackValue(k,6)));
}
double risk=(fieldKing?4.5:3.4)*strongest+(fieldKing?4.8:3.4)*(incoming-strongest);
if(fieldKing && kingInv[seat]>8) risk*=0.52;
double v=attack*(armed?1.:0.62)-risk;
v-=2.15*std::max(0.,1.8-allyGap)+0.39*std::max(0.,std::min(13.,allyGap)-5.7);
v+=(0.85+0.64*strongest)*std::min(1.65,room);
double anchorCost=fieldKing?0.29:0.37+0.53*sat((now-210)/165.);
v-=anchorCost*(p-anchor).len()/1000.+0.18*walk;
if(skirmish && wing && now<140 && (orient(p).y-home.y)*wing<-1500) v-=2.8;
if(skirmish && now>240) v-=0.55*z.sample(z.core,p)/1000.;
if(v>best) {best=v; screenGoal=p;}
for(auto e:z.walk[j]) {
float d=walk+e.meters;
if(d<=7.5f && d<distance[e.to]) { distance[e.to]=d; pending.push({d,e.to}); }
}
}
}
goal=screenGoal;
goalWeight=fieldKing?2.6:nearest<8500?2.45:3.0;
}
static void distanceField(const Terrain& z,int target,vector<float>& field,vector<int>& parents) {
field.assign(z.stand.size(),1e4f); parents.assign(z.stand.size(),-1);
using Node=std::pair<float,int>;
std::priority_queue<Node,vector<Node>,std::greater<Node>> pq;
if(target>=0) { field[target]=0; parents[target]=target; pq.push({0,target}); }
while(!pq.empty()) {
auto [v,i]=pq.top(); pq.pop(); if(v!=field[i]) continue;
for(auto edge:z.walk[i]) {
float d=v+edge.meters;
if(d<field[edge.to]) { field[edge.to]=d; parents[edge.to]=i; pq.push({d,edge.to}); }
}
}
int stride=z.map.nx+1;
for(int y=0;y<=z.map.ny;++y) for(int x=0;x<=z.map.nx;++x) {
int j=y*stride+x; if(parents[j]>=0) continue;
for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
if(x+dx<0 || x+dx>z.map.nx || y+dy<0 || y+dy>z.map.ny) continue;
int k=j+dy*stride+dx;
if(parents[k]>=0) field[j]=std::min(field[j],field[k]+(dx&&dy?0.81f:0.58f));
}
}
}
void navigation() {
rallyActive=false;
for(const Rally& rally:rallies) if(now>=rally.start && now<rally.end) {
Vec p=rally.position;
i64 fall=cell_fall_step(*gi,cell_index(ir(p.x)),cell_index(ir(p.y)));
if(!walkable(p,now,land(now)) || (fall>=0 && fall<=now+35)) continue;
goal=p; goalWeight=4.1; rallyActive=true;
}
int f=phase(now);
const Terrain& z=terrain[f];
int target=closestNode(z,goal,false);
if(f!=navPhase || (target!=navGoal && (now-navTime>=6 || (navGoal>=0 && (z.nodePos(navGoal)-goal).sq()>1500.*1500)))) {
navPhase=f; navGoal=target; navTime=now;
distanceField(z,target,nav,nextNode);
}
navHere=z.walkDistance(nav,here); guide=(goal-here).unit();
if(navHere>100 || navGoal<0) return;
int j=closestNode(z,here,true);
if(j<0) return;
Vec cursor=z.nodePos(j);
for(int i=0;i<8 && j!=navGoal;++i) {
int next=nextNode[j]; if(next<0) break;
Vec test=z.nodePos(next), diff=test-here;
int sections=std::max(1,int(std::ceil(diff.len()/200.)));
bool clear=true;
for(int s=1;s<=sections;++s) if(!walkable(here+diff*(double(s)/sections),now,z)) { clear=false; break; }
if(!clear) break;
j=next; cursor=test;
}
if((cursor-here).sq()>130.*130) guide=(cursor-here).unit();
}
void lookForCrossing() {
if(!planLeaps || c->mode==M_CONTROL || navGoal<0 || obs->me().cd>8 ||
(obs->me().st!=S_FREE && obs->me().st!=S_THROWN)) {leapActive=false; return;}
const Terrain& z=land(now);
if(leapActive && (here-leapEnd).sq()<1150.*1150) {leapActive=false; leapTime=-100;}
if(leapPhase==navPhase && leapNav==navGoal && now-leapTime<5) return;
leapTime=now; leapPhase=navPhase; leapNav=navGoal; leapActive=false;
double ordinary=(here-goal).len()/1000.;
if(navHere<ordinary+1.55 || z.sample(z.room,here)>2150) return;
const double span=c->dash_v*c->dash_t;
double best=1.65;
auto launch=[&](Vec start,double approach) {
if(approach>0 && (!walkable(start,now+4,z) || !walkable((here+start)*0.5,now+2,z))) return;
int stride=approach>0?2:1;
for(int i=0;i<32;i+=stride) {
Vec dir=compass[i],end=start+dir*span;
if(!walkable(end,now+9,land(now+9)) || !walkable(end+dir*100.,now+12,land(now+12))) continue;
if(!pit(start+dir*(0.5*span),now+4) && !pit(start+dir*(0.75*span),now+5) &&
!pit(start+dir*(0.25*span),now+3)) continue;
double dist=z.walkDistance(nav,end);
if(dist>100) continue;
double gain=std::min(28.,navHere)-dist-approach/1000.-2.25;
gain-=1.3*sat((550.-z.sample(z.room,end))/470.);
if(gain<=best) continue;
bool clear=true;
if(z.wallsInBox(cell_index(ir(std::min(start.x,end.x)-c->body_r)),cell_index(ir(std::min(start.y,end.y)-c->body_r)),
cell_index(ir(std::max(start.x,end.x)+c->body_r)),cell_index(ir(std::max(start.y,end.y)+c->body_r)))) {
for(int h=1;h<=8;++h) {
Vec s=start+(end-start)*(h/8.);
if(circle_hits_wall(z.map,c->body_r,ir(s.x),ir(s.y))) {clear=false; break;}
}
}
if(clear) {best=gain; leapActive=true; leapStart=start; leapEnd=end;}
}
};
launch(here,0.);
for(double gap:{700.,1350.}) for(int i=0;i<32;i+=4) launch(here+compass[i]*gap,gap);
}
double missionValue(Vec p,int dt) const {
const Terrain& z=terrain[navPhase];
double progress=((here-goal).len()-(p-goal).len())/1000.;
if(navHere<100) progress=navHere-z.walkDistance(nav,p);
double v=goalWeight*std::clamp(progress,-5.,5.);
if(leapActive && (here-leapStart).sq()>320.*320 && (p-leapEnd).sq()>1250.*1250)
v+=2.75*std::clamp(((here-leapStart).len()-(p-leapStart).len())/1000.,-1.7,1.7);
if(c->mode==M_CONTROL && point>=0 && !rallyActive) {
const Point& zone=gi->points[point];
double d=(p-vec(zone.x,zone.y)).len();
bool ours=obs->owner[point]==side;
double reward=ours?(obs->taking[point]==1-side?7.:1.3):6.5;
if(ours) reward+=(6.8+0.19*obs->prog[point])*sat(zoneThreat)*sat(1.0-zoneRelief);
else if(zoneThreat>1.3 && zoneRelief<0.5 && obs->owner[point]==1-side) reward*=0.76;
if(!ours && obs->taking[point]==side) reward+=0.20*std::min<i64>(20,obs->prog[point]+dt/2);
v+=reward*sat((zone.r+210-d)/530.);
}
return v;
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
double late=c->mode==M_CONTROL?0:sat((now-c->col_start+70)/110.);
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
if(groupLearning && scenes[seen%HIST].time==seen) {
const Scene& frame=scenes[seen%HIST];
int receiver=-1; double fit=1e30, closestDistance=1e30;
array<double,6> chosen{};
for(int q=0;q<n;++q) if(gi->team[q]==side) {
const Player& target=frame.seen[q];
if(!target.alive || !target.vis) continue;
Vec delta=pos(target)-origin;
double d=delta.len();
closestDistance=std::min(closestDistance,d);
if(delta.dot(dir)<0 || d>c->range+2200) continue;
double travel=d/(0.81*c->dart_v);
array<double,6> errors{};
for(int a=0;a<6;++a) {
Vec point;
if(q==seat) point=a==5?modeledAim(origin,seen,travel):priorAim(a,seen,travel);
else {
Vec velocity=vel(target);
double lead=a==0?0.:a==1?double(c->delay):a==2?c->delay+c->throw_pre+0.5*travel:c->delay+c->throw_pre+travel;
if(a>=4 && seen>=3 && scenes[(seen-3)%HIST].time==seen-3)
velocity=(pos(target)-pos(scenes[(seen-3)%HIST].seen[q]))*(1./3);
if(a==5) lead*=0.58;
if(velocity.len()>c->run_v) velocity=velocity.unit(c->run_v);
point=pos(target)+velocity*lead;
}
errors[a]=std::abs((point-origin).dot(dir.left()));
}
double cost=*std::min_element(errors.begin(),errors.end())+d*0.035;
if(cost<fit) {fit=cost; receiver=q; chosen=errors;}
}
if(closestDistance<c->range+300) ++l.attempts[distanceBand(closestDistance)];
if(receiver>=0 && fit<1180) {
++l.shots;
for(int j=0;j<n;++j) l.receiver[j]*=0.93;
l.receiver[receiver]+=1;
for(int a=0;a<6;++a) l.aimSkill[a]=0.73*l.aimSkill[a]+0.27*std::exp(-chosen[a]/570.);
}
return;
}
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
e.enemy=!is_mate(*gi,k) && k!=seat;
const Packet& packet=radio[k];
bool recent=is_mate(*gi,k) && packet.time==now-1 && packet.run>=2;
e.active=k!=seat && (obs->p[k].alive || recent);
if(c->mode==M_CONTROL && !e.enemy) spawnGuess[k]=vec(gi->base_x[k],gi->base_y[k]);
if(!e.active) continue;
if(obs->p[k].vis) { e.observed=obs->p[k]; last[k]=e.observed; lastSeen[k]=r; }
else e.observed=hiddenPlayer(k,r);
if(recent && !e.observed.alive) {
e.observed.alive=1; e.observed.st=S_FREE; e.observed.timer=0;
e.observed.x=ir(packet.where.x); e.observed.y=ir(packet.where.y);
}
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
if(e.enemy && obs->p[k].vis) learnAim(k,r,p);
if(obs->p[k].vis && (p.st==S_SLASH || p.st==S_SLASHED) && r-learning.lastParry>c->slash_post+c->slash_pre) {
const Dart& ours=history[r%HIST].dart;
if(dart_flying(ours.st) && (pos(ours)-pos(p)).len()<c->slash_reach+2*c->dart_v) {
++learning.parries; learning.lastParry=r;
}
}
Vec target=e.enemy?here:orient(vec(gi->M().width(),gi->M().height()/2));
for(int j=0;j<n;++j) if(j!=seat && j!=k && gi->team[j]!=gi->team[k] && obs->p[j].alive && obs->p[j].vis &&
(pos(obs->p[j])-pos(p)).sq()<(target-pos(p)).sq()) target=pos(obs->p[j]);
if(e.enemy && learning.countedAt!=r && p.st==S_FREE && e.hand && p.vis) {
double d=(target-pos(p)).len();
if(d<c->range+300) ++learning.opportunities[distanceBand(d)];
learning.countedAt=r;
}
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
Vec destination=home;
if(c->mode==M_CONTROL && !gi->points.empty()) {
double best=1e30;
for(const Point& cp:gi->points) {
Vec at=vec(cp.x,cp.y);
double d=std::abs(p.y-at.y)*1.30 + (at-pos(p)).len()*0.25;
if(d<best) {best=d; destination=at;}
}
} else if(c->mode==M_KING && !e.enemy && enemyKing>=0 && obs->p[enemyKing].vis && !king) {
destination=pos(obs->p[enemyKing]);
}
Vec radial=(destination-pos(p)).unit();
array<Vec,MODES> dir={carry,Vec{},chase,side,side*(-1),chase*(-1),item,(carry+chase*0.6).unit(),smooth,radial,chase};
array<double,MODES> w={0.24,0.12,0.10,0.055,0.055,0.045,0.045,0.07,0.16,0.07,0.04};
if(c->mode==M_CONTROL && (destination-pos(p)).len()>2200) w[9]+=0.13;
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
if(recent && j==lag-1) {
Vec low=packet.where-Vec{CELL*0.5-1,CELL*0.5-1}, high=packet.where+Vec{CELL*0.5-1,CELL*0.5-1};
b.x=ir(0.58*packet.where.x+0.42*std::clamp(double(b.x),low.x,high.x));
b.y=ir(0.58*packet.where.y+0.42*std::clamp(double(b.y),low.y,high.y));
model.history[j]=b;
}
if(j==lag) model.b[0]=b;
Vec intent=dir[m];
if(recent && j>=lag-1 && (m==0 || m==7 || m==8)) {
intent=packet.velocity*(1./c->run_v);
if(intent.sq()>1) intent=intent.unit();
}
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
double cost=e.dist+1000*(1-e.confidence)+(wall(here,e.model[0].b[0].point(),now)?1800:0);
if(c->mode==M_KING && k==enemyKing && kingInv[k]<=lag+4) cost-=kingLives[k]==1?3000.:900.;
if(k==marked && e.dist<9300) cost-=1850;
if(cost<minCost) { minCost=cost; focus=k; }
}
}
}
const Body& prediction(int k,int dt,int m=0) const {
return dt<0 ? people[k].model[m].history[std::max(0,lag+dt)] : people[k].model[m].b[std::min(FUTURE,dt)];
}
void valueOpponents() {
importance.fill(1.);
for(int k=0;k<n;++k) if(people[k].active && people[k].enemy) {
Vec at=prediction(k,3).point();
if(c->mode==M_CONTROL) {
for(int i=0;i<int(gi->points.size());++i) {
const Point& z=gi->points[i];
double proximity=sat((z.r+1650-(at-vec(z.x,z.y)).len())/1900.);
double swing=obs->owner[i]==side?0.19:0.15;
if(obs->taking[i]==1-side) swing+=0.16;
if(obs->taking[i]==side) swing+=0.10;
importance[k]=std::max(importance[k],1.+swing*proximity);
}
} else {
importance[k]+=0.055*std::min<i64>(3,people[k].observed.kills);
if(ownKing>=0 && !king) {
Vec kingPos=people[ownKing].active?prediction(ownKing,2).point():here;
importance[k]+=0.27*sat((6800.-(at-kingPos).len())/4000.);
}
}
}
}
double attackValue(int k,int dt,bool kick=false) const {
if(k==ownKing) return kick?4.2:3.4;
if(k!=enemyKing) return importance[k]*(k==marked?1.32:1.);
if(kick) return 1.65;
if(kingInv[k]>dt+lag) return 0.025;
return kingLives[k]==1?2.45:kingLives[k]==2?1.65:1.24;
}
double weaponRisk(int dt) const { return king && kingInv[seat]>dt?0.03:shootRisk; }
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
return {a,end,true,st!=D_OUT};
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
if(j<0 && dart_flying(d.st)) {
for(int q=0;q<n;++q) if(q!=k && q!=seat && people[q].active && obs->p[q].vis &&
obs->p[q].st==S_SLASH && obs->p[q].timer==j+lag+1) {
Vec center=prediction(q,j+1).point(), delta=pos(d)-center;
if(delta.sq()<=c->slash_reach*c->slash_reach && delta.dot(vec(obs->p[q].ax,obs->p[q].ay))>=c->block_cos*delta.len()
&& !wall(center,pos(d),now+j)) return;
}
}
Line s=fly(d,b,a,now+j);
if(s.on && d.st==D_HAND) people[k].ready=std::min(people[k].ready,j+1);
if(j>=0 && s.on) { h.s[j]=s; any=true; }
if(j<0 && s.on) {
h.past[MAX_DELAY+j]=s;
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
if(any || std::any_of(h.past.begin(),h.past.end(),[](const Line& s){return s.on;})) threats.push_back(h);
}
void traceKingDanger() {
if(ownKing<0 || king || !people[ownKing].active) return;
for(Threat& h:threats) {
if(!h.known || h.owner==ownKing) continue;
for(int j=0;j<HORIZON;++j) {
if(!h.s[j].on || kingInv[ownKing]>j+lag) continue;
double ds=segmentSq(h.s[j].a-prediction(ownKing,j).point(),h.s[j].b-prediction(ownKing,j+1).point());
if(ds>(dartRadius+260)*(dartRadius+260)) continue;
h.kingHit=std::min(h.kingHit,j);
h.kingDanger=std::max(h.kingDanger,sat((dartRadius+260-std::sqrt(ds))/520.)/(1.+0.07*j));
}
}
}
void traceSupport() {
setupSupport.fill(0.); incomingSupport.fill(0.);
if(!coverFriends) return;
for(int u:primaryDarts) {
int owner=threats[u].owner;
const Threat& known=threats[u];
for(int k=0;k<n;++k) if(k!=owner && people[k].active && people[k].enemy && gi->team[owner]==side) {
for(int j=0;j<9;++j) if(known.s[j].on && (k!=enemyKing || kingInv[k]<=lag+j)) {
const Line& s=known.s[j];
double sq=segmentSq(s.a-prediction(k,j).point(),s.b-prediction(k,j+1).point());
if(sq<dartRadius*dartRadius)
incomingSupport[k]=std::max(incomingSupport[k],sat((dartRadius-std::sqrt(sq))/400.)/(1.+0.18*j));
}
}
}
for(int k=0;k<n;++k) if(people[k].active && people[k].enemy) {
Vec foe=prediction(k,4).point();
for(int a=0;a<n;++a) if(people[a].active && !people[a].enemy && people[a].ready<7) {
Vec ally=prediction(a,4).point(); double dist=(ally-foe).len();
if(dist<7600 && !wall(ally,foe,now))
setupSupport[k]=std::max(setupSupport[k],sat((7600.-dist)/2700.));
}
if(k!=enemyKing) importance[k]*=1.-0.24*incomingSupport[k];
}
for(Threat& h:threats) {
if(!h.known) continue;
for(int k=0;k<n;++k) if(k!=h.owner && k!=ownKing && people[k].active && !people[k].enemy &&
people[k].dist<8200) {
for(int j=0;j<9;++j) if(h.s[j].on) {
double hit=0.;
for(int m:{0,1,7}) {
const Model& model=people[k].model[m];
double ds=segmentSq(h.s[j].a-model.b[j].point(),h.s[j].b-model.b[j+1].point());
if(ds<(dartRadius+120)*(dartRadius+120))
hit+=(m==0?0.46:m==1?0.30:0.24)*sat((dartRadius+120-std::sqrt(ds))/430.);
}
bool busy=prediction(k,j).st!=S_FREE || radio[k].time==now-1 && radio[k].intent==1;
double gain=hit*(busy?0.96:0.73)/(1.+0.09*j);
if(gain>h.allyDanger) {h.allyDanger=gain; h.allyHit=j; h.allySeat=k;}
}
}
}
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
if(groupLearning) {
const Learning& l=learned[k]; int band=distanceBand(e.dist);
if(l.receiver[seat]>1.45) interest=std::max(interest,0.69);
double rate=double(4+l.attempts[band])/(28.+l.opportunities[band]);
interest*=std::clamp(rate/0.14,0.66,1.62);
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
Vec target=a==5 && localEnemies<=2 && k==focus && (m==0 || place>0.25)?modeledAim(origin,seen,distance/(0.81*c->dart_v)):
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
if(!shooter.active || shooter.dist>9900 || shooter.ready>=6) return;
const Packet& packet=radio[k];
bool announced=!shooter.enemy && packet.time==now-1 && packet.run>=2 && packet.intent==1;
if(shooter.observed.st==S_THROW || (!announced && !shooter.hand)) return;
if(shooter.enemy && shooter.occupied<0.12) return;
int first=std::max(-lag,shooter.ready);
if(shooter.observed.st!=S_FREE) first=std::max(first,int(shooter.observed.timer)-lag);
if(announced) first=std::clamp(packet.since-now,-lag,-1);
array<int,2> targets{{-1,-1}};
array<double,2> metric{{1e20,1e20}};
for(int q=0;q<n;++q) if(q!=seat && people[q].active && people[q].enemy!=shooter.enemy) {
Vec v=prediction(q,0).point()-prediction(k,0).point();
if(v.sq()>9200.*9200) continue;
double d=v.len()+(wall(prediction(k,0).point(),prediction(q,0).point(),now)?4600.:0.);
if(d<metric[0]) { metric[1]=metric[0]; targets[1]=targets[0]; metric[0]=d; targets[0]=q; }
else if(d<metric[1]) { metric[1]=d; targets[1]=q; }
}
for(int index=0;index<2;++index) {
int q=targets[index]; if(q<0) continue;
for(int sample=0;sample<(announced?1:2);++sample) {
int at=first+4*sample;
if(at+c->throw_pre>=HORIZON) continue;
Vec origin=prediction(k,at+int(c->throw_pre)).point(),target=prediction(q,at+4).point();
Vec v=target-origin;
if(v.len()>c->range+1300 || (here-origin).dot(v)<-400*v.len() || std::abs((here-origin).dot(v.unit().left()))>3100) continue;
Vec dir=v.unit(1000);
Dart d; d.st=D_OUT; d.x=ir(origin.x); d.y=ir(origin.y); d.vx=ir(dir.x); d.vy=ir(dir.y); d.left=c->range;
Threat h; h.owner=k; h.signal=at+int(c->delay)+1;
h.weight=(index?0.40:1.0)*(announced?0.83:shooter.enemy?0.15*shooter.occupied:0.22);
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
void predictFriendlySwing(int k) {
const Person& ally=people[k];
if(ally.enemy || !ally.active || ally.dist>5500) return;
const Packet& packet=radio[k];
bool announced=packet.run>=2 && packet.time==now-1 && packet.intent==2;
for(int t: {0,3,6}) {
Vec at=prediction(k,t+1).point(), target=at; double nearestTarget=1e20;
for(int j=0;j<n;++j) if(people[j].active && people[j].enemy) {
Vec p=prediction(j,t+1).point();
double d=(p-at).sq();
if(d<nearestTarget) { nearestTarget=d; target=p; }
}
if(nearestTarget>2600.*2600 && !(announced && t==0)) continue;
double weight=announced && t==0?1.:0.30;
if(t && announced) continue;
friendlySwings.push_back({at,(target-at).unit(),{},weight,k,t});
}
}
array<double,FUTURE+1> flight{};
struct Shot { Vec dir; double quality=0; int target=-1; bool spawn=false, releaseForKick=false; };
double crossing(Vec a,Vec b) const {
double radius=2*c->dart_r;
if(a.sq()<=radius*radius) return -1;
Vec delta=b-a;
double len=delta.sq();
if(len<1) return -1;
double s=sat(-a.dot(delta)/len);
return (a+delta*s).sq()<=radius*radius?s:-1.;
}
void primaryFlights() {
primaryDarts.clear();
array<bool,MAXP> represented{};
for(int u=0;u<int(threats.size());++u) {
const Threat& h=threats[u];
if(!h.known || represented[h.owner]) continue;
primaryDarts.push_back(u); represented[h.owner]=true;
}
}
void resolveTraffic() {
if(!c->clash || primaryDarts.size()<2) return;
for(int t=-lag;t<std::min(8,HORIZON);++t) {
array<Line,MAXP> flight{};
array<bool,MAXP> collided{};
for(int index:primaryDarts) {
const Threat& h=threats[index];
flight[h.owner]=t<0?h.past[MAX_DELAY+t]:h.s[t];
}
for(size_t a=0;a<primaryDarts.size();++a) {
int first=threats[primaryDarts[a]].owner;
const Line& x=flight[first];
if(!x.on || (x.homing && t>3)) continue;
for(size_t b=0;b<a;++b) {
int second=threats[primaryDarts[b]].owner;
const Line& y=flight[second];
if(!y.on || (y.homing && t>3)) continue;
if(crossing(x.a-y.a,x.b-y.b)>=0) collided[first]=collided[second]=true;
}
}
for(Threat& h:threats) {
if(!collided[h.owner]) continue;
Line& line=t<0?h.past[MAX_DELAY+t]:h.s[t];
if(!line.on) continue;
double first=2;
for(int k=0;k<n;++k) if(k!=h.owner && collided[k]) {
double at=crossing(line.a-flight[k].a,line.b-flight[k].b);
if(at>=0) first=std::min(first,at);
}
if(first>1) continue;
line.b=line.a+(line.b-line.a)*first;
for(int j=t+1;j<0;++j) h.past[MAX_DELAY+j].on=false;
for(int j=std::max(0,t+1);j<HORIZON;++j) h.s[j].on=false;
if(t<3 && people[h.owner].active) {
Vec owner=prediction(h.owner,t+1).point();
double gap=std::max(0.,(line.b-owner).len()-c->pick_r);
int pickup=t+1+int(std::ceil(gap/c->run_v));
if(gap<2800) people[h.owner].ready=std::min(people[h.owner].ready,pickup);
}
}
}
}
double clearShotDistance(Vec origin,Vec aim,double cutoff) const {
if(!c->clash) return cutoff;
for(int u:primaryDarts) {
const Threat& h=threats[u];
for(int j=int(c->throw_pre);j<HORIZON && flight[j]<cutoff;++j) {
const Line& other=h.s[j];
if(!other.on || (h.returning && j>5)) continue;
double end=std::min(flight[j+1],cutoff);
double at=crossing(origin+aim*flight[j]-other.a,origin+aim*end-other.b);
if(at<0) continue;
cutoff=flight[j]+(end-flight[j])*at; break;
}
}
return cutoff;
}
vector<Vec> interceptDirections(Vec origin) const {
vector<Vec> options;
if(!c->clash) return options;
for(int u:primaryDarts) {
const Threat& h=threats[u];
if(!people[h.owner].enemy && h.kingDanger<=0 && h.allyDanger<0.25) continue;
double closest=1e20;
for(int j=0;j<HORIZON;++j) if(h.s[j].on)
closest=std::min(closest,segmentSq(h.s[j].a-here,h.s[j].b-here));
if(closest>2400.*2400 && h.kingDanger<=0 && h.allyDanger<0.25) continue;
Vec best; double error=1e20;
for(int j=int(c->throw_pre);j<HORIZON && flight[j]<c->range;++j) if(h.s[j].on) {
Vec line=h.s[j].b-h.s[j].a;
for(double fraction:{0.,0.5,1.}) {
Vec d=h.s[j].a+line*fraction-origin;
double miss=std::abs(d.len()-flight[j]-(flight[j+1]-flight[j])*fraction);
if(miss<error) {error=miss; best=d.unit();}
}
}
if(error>2*c->dart_r-100 || best.sq()<0.5) continue;
bool unique=true; for(Vec v:options) if(v.dot(best)>0.987) unique=false;
if(unique) options.push_back(best);
if(options.size()==3) break;
}
return options;
}
void addReturnMoves(vector<Vec>& directions) const {
const Dart& d=obs->my_dart();
if(d.st!=D_BACK && d.st!=D_CALL && !(d.st==D_OUT && d.left<3900)) return;
Vec start=pos(d);
if(d.st==D_OUT) start=start+vec(d.vx,d.vy)*(d.left/1000.);
for(int k=0;k<n;++k) if(people[k].active && people[k].enemy && people[k].dist<8100) {
Vec target=prediction(k,6).point(), line=target-start;
double length=line.len(); if(length<250. || length>9000.) continue;
Vec direction=line*(1./length);
double along=std::max(length+650.,(here-start).dot(direction));
Vec offset=start+direction*along-here;
if(offset.sq()>3500.*3500 || offset.sq()<150.*150) continue;
directions.push_back(offset.unit());
}
}
void prepareEvasion(int k) {
Person& e=people[k];
int react=std::min(FUTURE-1,int(c->delay)+1);
const auto& model=learned[k];
const array<double,5> prior={0.48,0.18,0.18,0.08,0.08};
dodgeTrust[k]=groupLearning?0.72*model.dodgeMass/(model.dodgeMass+2.6):0.;
for(int u=0;u<5;++u)
dodgeWeights[k][u]=(model.dodgeCount[u]+1.4*prior[u])/(model.dodgeMass+1.4);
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
if(j<react) early=std::max(early,cover);
else {
int canStart=j+1-int(c->slash_pre);
if(c->block && canStart>=react && e.ready<=canStart && model.b[canStart].st==S_FREE) {
Vec base=model.b[canStart].point();
double sep=(from-base).len();
if(sep<=c->slash_reach+200 && !wall(base,from,now+j)) {
double chance=sat((c->slash_reach+200-sep)/420);
parry=std::max(parry,chance);
}
}
double chance=(0.50+0.17*sat(learned[k].parries/2.)-0.17*e.occupied)*parry;
for(int u=0;u<4;++u) {
const auto& ep=e.evade[m][u].point;
double ev=contact(from-ep[j],to-ep[j+1]);
evasive[u]=std::max(evasive[u],ev*(1.-chance));
}
cover*=1.-chance;
}
natural=std::max(natural,cover);
}
double average=0,least=1;
for(double q:evasive) { average+=q*0.25; least=std::min(q,least); }
double distracted=e.occupied*0.19;
double fixed=(0.44+distracted)*natural+(0.29-0.4*distracted)*average+(0.27-0.6*distracted)*least;
double fitted=dodgeWeights[k][0]*natural;
for(int i=0;i<4;++i) fitted+=dodgeWeights[k][i+1]*evasive[i];
double late=fixed+dodgeTrust[k]*(fitted-fixed);
sum+=model.w*(e.enemy?std::max(early,late):std::max(natural,average));
}
return sum;
}
double collateral(int k,Vec origin,Vec aim,double cutoff) const {
const Person& e=people[k];
double total=0;
const int modes[]={0,1,2,8};
const double weights[]={0.34,0.27,0.17,0.22};
for(int index=0;index<4;++index) {
const Model& m=e.model[modes[index]]; double risk=0;
for(int j=int(c->throw_pre);j<FUTURE && flight[j]<c->range && flight[j]<=cutoff;++j) {
Vec a=origin+aim*flight[j]-m.b[j].point();
Vec b=origin+aim*std::min(cutoff,flight[j+1])-m.b[j+1].point();
double r=dartRadius+(e.enemy?160:230)+std::min(j,10)*9;
double d2=segmentSq(a,b);
if(d2<r*r) risk=std::max(risk,sat((r-std::sqrt(d2))/390.));
}
total+=weights[index]*risk;
}
return total;
}
void considerRespawns(Vec origin,Shot& best) const {
if(c->mode!=M_CONTROL) return;
for(int k=0;k<n;++k) {
if(gi->team[k]==side || obs->p[k].alive || spawnAccuracy[k]<0.6) continue;
int due=int(obs->p[k].timer)-lag-1;
if(due>=15) continue;
Vec base=spawnGuess[k],dirToLane=orient(vec(gi->M().width()/2,orient(base).y))-base;
double range=(base-origin).len();
if(range>c->range+1100 || range<50.) continue;
int expected=2;
while(expected+1<FUTURE && flight[expected+1]<range) ++expected;
double motion=std::clamp((expected-due)*double(c->run_v),0.,1700.);
for(double lead:{0.,0.65,1.0}) {
Vec aim=(base+dirToLane.unit(motion*lead)-origin).unit();
i64 hx,hy; Vec end=origin+aim*c->range;
double cutoff=c->range;
if(seg_wall(land(now).map,ir(origin.x),ir(origin.y),ir(end.x),ir(end.y),hx,hy))
cutoff=(vec(hx,hy)-origin).len();
cutoff=clearShotDistance(origin,aim,cutoff);
double hit=0;
for(int j=std::max(int(c->throw_pre),due);j<FUTURE && flight[j]<c->range && flight[j]<=cutoff;++j) {
Vec a=origin+aim*flight[j],b=origin+aim*std::min(cutoff,flight[j+1]);
double still=std::sqrt(segmentSq(a-base,b-base));
Vec moving=base+dirToLane.unit(std::max(0,j-due)*c->run_v);
double run=std::sqrt(segmentSq(a-moving,b-moving-dirToLane.unit(j==due?0.:double(c->run_v))));
double chance=0.42*sat((dartRadius+130-still)/380.)+0.58*sat((dartRadius+130-run)/380.);
hit=std::max(hit,chance/(1.+0.11*std::max(0,j-due-1)));
}
double value=hit*spawnAccuracy[k];
if(value<=best.quality) continue;
for(int j=0;j<n;++j) if(is_mate(*gi,j) && people[j].active && people[j].dist<c->range+2300)
value-=2.6*collateral(j,origin,aim,cutoff);
if(value>best.quality) best={aim,value,k,true};
}
}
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
cutoff=clearShotDistance(origin,aim,cutoff);
if(cutoff<100) continue;
int impact=int(c->throw_pre+std::min(11.,e.dist/710.));
double v=testAim(k,origin,aim,cutoff)*e.confidence*attackValue(k,impact);
for(int q=0;q<n;++q) {
if(q==k || !people[q].active || people[q].dist>c->range+2200) continue;
Vec rel=prediction(q,0).point()-origin;
double along=rel.dot(aim);
if(along < -600 || along>cutoff+2000 || std::abs(rel.dot(aim.left()))>3400) continue;
double cover=collateral(q,origin,aim,cutoff);
v+=cover*(people[q].enemy?0.24:-2.65)*people[q].confidence*attackValue(q,impact);
}
if(cutoff<c->range-10 && cutoff>c->pick_r+200) v-=0.042;
if(v>result.quality) result={aim,v,k};
}
}
considerRespawns(origin,result);
if(royalPush && enemyKing>=0 && people[enemyKing].active &&
people[enemyKing].dist<5400 && kingInv[enemyKing]>lag+3) {
Vec enemy=prediction(enemyKing,5).point(),axis=(enemy-origin).unit();
double exposure=kickExposure(enemy,axis,now+6);
if(exposure>0.36 && !wall(origin,enemy,now)) {
for(double turn:{0.,0.45,-0.45,0.95,-0.95}) {
Vec aim=(axis+axis.left()*turn).unit();
double quality=0.39+0.19*exposure-0.065*std::abs(turn);
if(quality<=result.quality) continue;
double limit=clearShotDistance(origin,aim,c->range);
for(int k=0;k<n;++k) if(people[k].active && !people[k].enemy && people[k].dist<c->range+1800)
quality-=2.85*collateral(k,origin,aim,limit);
if(quality>result.quality) result={aim,quality,enemyKing,false,true};
}
}
}
return result;
}
double positionValue(Vec q,int dt,bool picked=false) const {
const Terrain& z=land(now+dt);
double room=z.sample(z.room,q)/1000;
double center=z.sample(z.core,q)/1000;
double late=c->mode==M_CONTROL?0:sat((now-c->col_start+75)/110.);
double v=-(0.72+0.92*late)*center + 0.9*std::min(1.7,room);
v+=(0.81+1.35*flank)*terrain[strategyPhase].sample(strategy,q);
v+=missionValue(q,dt);
if(room<0.38) v-=1.65*(0.38-room);
int cell=cell_of_point(*c,gi->M(),ir(q.x),ir(q.y),now+dt);
int wave=gi->M().wave(cell_index(ir(q.x)),cell_index(ir(q.y)));
i64 fall=wave_fall_step(*c,wave);
if(fall>=0) v-=17*sat(1-(fall-now-dt)/36.);
if(guardRim && king && now>=c->col_start+150 && fall>=0 && fall<lastFloor) {
double urgency=sat((now+dt+46.-fall)/40.);
Vec centre=vec(gi->M().width(),gi->M().height())*0.5;
double outside=std::max(0.,(q-centre).len()/1000.-2.0);
v-=urgency*(21.+3.5*outside)+19.*sat((now+dt+14.-fall)/14.);
}
bool armed=obs->my_dart().st==D_HAND || picked;
double near=100,second=100, distFocus=0;
for(int k=0;k<n;++k) {
if(!people[k].active) continue;
Vec en=prediction(k,dt).point();
double dist=(q-en).len()/1000.;
if(!people[k].enemy) {
v-=(king || k==ownKing?4.8:3.7)*std::max(0.,1.85-dist);
if(focus>=0 && dist<5.2 && people[k].ready<=dt+3) {
Vec axis=prediction(focus,dt).point()-en;
if(axis.sq()<9000.*9000 && axis.sq()>400.*400) {
Vec dir=axis.unit(),rel=q-en;
double along=rel.dot(dir), across=std::abs(rel.dot(dir.left()));
if(along>=-130 && along<axis.len()+900)
v-=(2.8+2.7*sat((2700-along)/2000.))*sat((1300-across)/780.);
}
}
continue;
}
if(dist<near) { second=near; near=dist; } else second=std::min(second,dist);
if(k==focus) distFocus=dist;
if(people[k].ready<=dt+1) v-=weaponRisk(dt)*(armed?1.55:2.65)*std::max(0.,(armed?2.55:4.65)-dist);
if(localEnemies<=1 && armed && k==focus && obs->d[k].st==D_GROUND && dist<8.0) {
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
v-=cost*kingKickRisk*danger*nearKick;
if(!armed && dist<4.6) v+=(1.7+2.3*late)*pitBehind(en,dir*(-1),now+dt)*nearKick;
}
if(royalPush && c->mode==M_KING && dist<5.9) {
Vec radial=q-en;
double proximity=sat((5.9-dist)/3.7);
if(king) v-=(8.+3.*late)*proximity*emptyChance(k,dt)*kickExposure(q,radial,now+dt);
if(k==enemyKing) {
double attack=(!armed?7.7:kingInv[k]>lag+dt?4.8:2.9)*proximity;
v+=attack*kickExposure(en,radial*(-1),now+dt);
}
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
bool airborneDash(const Body& b) const {
return b.st==S_DASH && b.timer>c->dash_post+1 && b.timer<=c->dash_post+c->dash_t;
}
void crowdStep(Body& b,const Body& before,int j,array<Vec,MAXP>& displaced,Path& path) const {
if(airborneDash(before) || j>=8) return;
Vec push{};
for(int k=0;k<n;++k) {
const Person& other=people[k];
if(!other.active || other.dist>6600 || airborneDash(prediction(k,j))) continue;
Vec center=prediction(k,j+1).point()+displaced[k];
Vec delta=b.point()-center; double ds=delta.sq();
if(ds>=4*c->body_r*c->body_r) { displaced[k]=displaced[k]*0.72; continue; }
double d=std::sqrt(ds);
Vec direction=d>1?delta*(1./d):(before.point()-prediction(k,j).point()).unit();
Vec correction=direction*((2*c->body_r-d)*(j<3?0.50:0.37));
push=push+correction; displaced[k]=displaced[k]*0.75-correction;
if(other.enemy || (other.observed.st==S_STUN && other.observed.timer>j+1)) continue;
if(pit(center-correction,now+j) && !pit(center,now+j))
path.terrainCost=std::max(path.terrainCost,15.*attackValue(k,j,true)/(1+j*0.30));
}
if(push.sq()<=1.) return;
i64 vx=ir(push.x),vy=ir(push.y);
Vec safe=b.point();
const Terrain& z=land(now+j);
if(z.wallNear[z.index(safe)]) move_body(z.map,c->body_r,b.x,b.y,vx,vy);
else { b.x+=vx; b.y+=vy; }
if(pit(b.point(),now+j) && !(before.st==S_STUN && before.timer>1)) {
path.terrainCost=std::max(path.terrainCost,(j<2?97.:48.)*kingKickRisk/(1+0.25*j));
b.x=ir(safe.x); b.y=ir(safe.y);
}
}
Path routePath(const Route& r) const {
Path path;
Body b(obs->me());
bool hand=obs->my_dart().st==D_HAND;
if(b.st==S_RECALL && r.action!=A_RECALL && (r.move.sq()>0 || r.action)) { b.st=S_FREE; b.timer=0; }
begin(b,r.action,r.aim,hand);
Vec move=r.move;
array<Vec,MAXP> displaced{};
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
if(modelContact && (localFriends || nearest<5200)) crowdStep(b,old,j,displaced,path);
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
bool lethal=pitBehind(b.point(),delta,now+hit);
strength+=(15+6*late+(k==enemyKing?39:0))*lethal;
if(k==enemyKing && kingInv[k]>lag+hit && kingInv[k]<=lag+hit+c->kick_stun) strength+=5.8;
if(b.st==S_DASH || b.st==S_RECALL || b.st==S_SLASHED || b.st==S_KICKED) strength+=2.2;
}
if(!armed && e.enemy && coverFriends) strength+=5.8*setupSupport[k]*(1.-incomingSupport[k]);
score+=strength*sat((reach+220-d)/440)*e.model[m].w;
}
if(!armed && score>0 && c->mode==M_CONTROL && point>=0 && e.enemy) {
const Body& b=e.model[0].b[hit];
const Point& zone=gi->points[point]; Vec center=vec(zone.x,zone.y);
Vec dir=(b.point()-self).unit(), slide=b.point()+dir*double(kickDisplacement[c->kick_v]);
if(!wall(b.point(),slide,now+hit)) {
double before=(b.point()-center).len(),after=(slide-center).len();
if(before<=zone.r+230 && after>=zone.r+440) score*=1.0+0.78*sat((after-zone.r)/1400.);
if(before>zone.r+650 && after<zone.r-150) score*=0.55;
}
}
result+=score*(e.enemy?e.confidence:-3.05)*attackValue(k,hit,!armed);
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
w*=people[k].confidence*attackValue(k,hit,obs->my_dart().st!=D_HAND);
if(w>best) { best=w; sum=v; }
}
Vec aim=sum.unit();
return aim.sq()>0.5?aim:(prediction(focus,0).point()-here).unit();
}
double possibleRoyalKick(const Path& path) const {
if(!royalPush || enemyKing<0 || !people[enemyKing].active || people[enemyKing].dist>5900) return 0.;
int first=int(c->throw_pre+c->throw_post+c->kick_pre);
double value=0.,weight=0.;
for(int m:{0,1,2,4,8}) {
const Model& foe=people[enemyKing].model[m];
double best=0.;
for(int j=first;j<=HORIZON;j+=2) {
if(kickProtected(foe.b[j-1])) continue;
Vec enemy=foe.b[j].point(),delta=enemy-path.p[j];
double d=delta.len();
if(d>c->kick_reach+350 || wall(path.p[j],enemy,now+j)) continue;
double leverage=kickExposure(enemy,delta,now+j);
best=std::max(best,leverage*sat((c->kick_reach+350-d)/670.)/(1.+0.13*(j-first)));
}
value+=best*foe.w; weight+=foe.w;
}
return weight>0?value/weight:0.;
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
if(r.action==A_THROW && !r.intercept) {
double need=n==2?0.29:enemies>1?0.235:0.27;
if(shot.spawn) need=0.23;
else if(shot.target>=0) {
const Person& target=people[shot.target];
if(target.ready>4) need-=n==2?0.083:0.065;
else need+=0.20*sat((target.dist-3700)/2200);
if(target.hand && learned[shot.target].parries) need+=0.13*sat((target.dist-3400)/1750.);
need-=0.075*target.occupied;
if(c->mode!=M_CONTROL && target.observed.st!=S_STUN) need+=0.12*sat((now-c->col_start)/90.);
if(shot.target==focus && target.observed.st!=S_STUN)
need+=0.15*pressure*sat((target.dist-2100)/1900);
}
value+=24*(shot.quality-(n==2?1.32:1.28)*need+0.026*pace);
if(royalPush && enemyKing>=0) {
double setup=possibleRoyalKick(path);
value+=(kingInv[enemyKing]>lag+3?24.:14.)*setup;
if(shot.releaseForKick) value-=9.*(1.-setup);
}
}
if(r.intercept) value-=8.0;
if(r.action==A_DASH) {
value-=1.85-1.1*pressure;
if(focus>=0 && people[focus].ready<7 && nearest<7900 && !hiddenFrom(focus,now)) value-=4.8;
}
int takeoff=lastFloor-int(c->dash_pre)-now;
if(takeoff>0 && takeoff<=c->dash_cd) {
if(r.action==A_DASH) value-=21.;
if((r.action==A_MELEE && takeoff<=c->slash_pre+c->slash_post) ||
(r.action==A_THROW && takeoff<=c->throw_pre+c->throw_post)) value-=18.;
if(!armed && strike && lastFloor-now<=c->kick_stun) value-=26.;
}
if(r.action==A_RECALL) {
double dist=(pos(obs->my_dart())-here).len()/1000.;
value+=std::min(6.4,1.2+0.85*dist)+1.6*(1-recovery);
if(obs->me().st==S_RECALL) value+=(c->recall_pre-obs->me().timer)*0.55;
if(focus>=0 && people[focus].hand && nearest<6500 && !wall(here,prediction(focus,0).point(),now))
value-=1.5;
}
array<Line,HORIZON> own{}, rawOwn{};
array<double,HORIZON> ownLimit{};
ownLimit.fill(1.);
array<double,MAXP> ownClashReward{};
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
rawOwn[j]=own[j]=fly(d,path.p[j+1],path.p[j],now+j);
if(own[j].on && c->clash && !primaryDarts.empty()) {
double earliest=2.; int struck=-1;
for(int u:primaryDarts) {
const Threat& h=threats[u];
if(!h.s[j].on || (h.returning && j>5)) continue;
double s=crossing(own[j].a-h.s[j].a,own[j].b-h.s[j].b);
if(s>=0 && s<earliest) { earliest=s; struck=u; }
}
if(struck>=0) {
const Threat& h=threats[struck];
Vec impact=own[j].a+(own[j].b-own[j].a)*earliest;
own[j].b=impact; ownLimit[j]=earliest;
if(people[h.owner].enemy) {
double theirs=(prediction(h.owner,j).point()-impact).len();
double ours=(path.p[j+1]-impact).len();
ownClashReward[h.owner]=4.5*sat((theirs-ours)/3700.);
} else ownClashReward[h.owner]=-2.4;
d.st=D_GROUND;
}
}
if(back) {
for(int k=0;k<n;++k) if(people[k].active) {
double hitProb=0;
double mass=0;
for(int m: {0,1,2,3,4,8}) {
const Model& model=people[k].model[m];
mass+=model.w;
double d2=segmentSq(own[j].a-model.b[j].point(),own[j].b-model.b[j+1].point());
if(d2<(dartRadius+320)*(dartRadius+320))
hitProb+=model.w*sat((dartRadius+320-std::sqrt(d2))/460);
}
returnHit[k]=std::max(returnHit[k],hitProb/(std::max(0.20,mass)*(1+0.048*j)));
}
if(d.st==D_HAND) value+=1.4*(1-j/double(HORIZON));
}
}
for(int k=0;k<n;++k) value+=returnHit[k]*(people[k].enemy?19.0:-33.0)*attackValue(k,6)+ownClashReward[k];
}
if(r.intercept) {
for(int k=0;k<n;++k) if(people[k].active && !people[k].enemy) {
const auto& m=people[k].model[0]; double risk=0.;
for(int j=0;j<HORIZON;++j) if(own[j].on) {
double ds=segmentSq(own[j].a-m.b[j].point(),own[j].b-m.b[j+1].point());
if(ds<(dartRadius+300)*(dartRadius+300)) risk=std::max(risk,sat((dartRadius+300-std::sqrt(ds))/480.));
}
value-=44.*risk*attackValue(k,5);
}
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
if(k==enemyKing && (kingLives[k]>1 || kingInv[k]>j+lag)) chance=0;
prev=std::max(prev,chance);
defeated[k][j+1]+=m.w*prev;
}
}
}
}
bool regicide=enemyKing>=0 && kingLives[enemyKing]==1;
if(regicide) value+=32.*defeated[enemyKing][HORIZON];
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
if(people[h.owner].enemy) blockReward[h.owner]+=reward*h.weight*weaponRisk(j);
if(j<=h.kingHit && h.kingDanger>0)
blockReward[h.owner]+=(kingLives[ownKing]==1?51.:25.)*h.weight*h.kingDanger;
if(j<=h.allyHit && h.allyDanger>0)
blockReward[h.owner]+=(king && kingLives[seat]>1?26.:19.)*h.weight*h.allyDanger;
}
break;
}
}
double fraction=c->clash && rawOwn[j].on?crossing(rawOwn[j].a-line.a,rawOwn[j].b-line.b):-1.;
bool clash=fraction>=0. && fraction<=ownLimit[j]+1e-6;
Vec end=clash?line.a+(line.b-line.a)*fraction:line.b;
double d2=segmentSq(line.a-path.p[j],end-path.p[j+1]);
if(clash) {
if(h.kingDanger>0 && j<h.kingHit)
blockReward[h.owner]+=(kingLives[ownKing]==1?43.:19.)*h.weight*h.kingDanger;
if(h.allyDanger>0 && j<=h.allyHit)
blockReward[h.owner]+=18.*h.weight*h.allyDanger;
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
if(regicide) risk*=1.-(king && kingLives[seat]==1?0.62:0.96)*defeated[enemyKing][j+1];
worst=std::max(worst,risk*weaponRisk(j));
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
risk*=blade?weaponRisk(x.time):kingKickRisk;
if(royalPush && king && blade) {
double boot=emptyChance(x.owner,x.time)*kickExposure(path.p[x.time+1],d,now+x.time+1);
risk+=1.9*kingKickRisk*boot*sat((c->kick_reach+380-len)/780.)*aimFactor/(1.+0.09*x.time);
}
risk*=1-0.9*defeated[x.owner][x.time];
if(regicide) risk*=1.-0.88*defeated[enemyKing][x.time+1];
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
for(const Rush& swing:friendlySwings) {
Vec d=path.p[swing.time+1]-swing.center;
double ds=d.sq();
if(ds>1870.*1870) continue;
double dist=std::sqrt(ds);
double cone=dist<c->body_r+130?1.:sat((d.dot(swing.aim)/std::max(1.,dist)-0.13)/0.40);
double severity=people[swing.owner].ready<=swing.time?43.*weaponRisk(swing.time):19.*kingKickRisk;
value-=swing.weight*severity*cone*sat((1870-dist)/540.);
}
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
int start=j-int(c->slash_pre);
const Body& source=start<0?model.history[std::max(0,lag+start)]:model.b[start];
bool cancel=source.st==S_DASH && c->dash_slash && source.timer>c->dash_post &&
source.timer<=c->dash_t+c->dash_post;
if(source.st!=S_FREE && source.st!=S_RECALL && !cancel && source.st!=S_SLASH && source.st!=S_KICK) continue;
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
double danger=sat((reach+550-std::sqrt(d2))/720)*strength/(1+0.09*j)*(blade?weaponRisk(j):kingKickRisk);
if(royalPush && king && blade) {
double lethal=kickExposure(path.p[j],d,now+j);
double boot=39.*kingKickRisk*emptyChance(k,j)*lethal*sat((reach+450-std::sqrt(d2))/720.)/(1.+0.09*j);
danger=std::max(danger,boot);
}
double dlen=std::sqrt(d2);
if(dlen>c->body_r+170 && start<int(c->delay)+4 && e.occupied<0.7) {
int seen=start-int(c->delay);
Vec observedMe=seen>0?path.p[seen]:selfAt(std::max(0,now+seen));
Vec likelyAim=(observedMe-source.point()).unit();
if(source.st==S_SLASH || source.st==S_KICK) likelyAim=vec(source.ax,source.ay)*0.001;
double cone=likelyAim.dot(d)/std::max(1.,dlen);
danger*=0.57+0.43*sat((cone-0.04)/0.56);
}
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
if(regicide) danger*=1.-0.88*defeated[enemyKing][j];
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
Game duelWorld(int model) const {
Game w(*gi,*obs);
w.live=std::shared_ptr<const Map>(gi->map,&land(now).map); w.live_fallen=phase(now);
for(int k=0;k<n;++k) {
Player& p=w.p[k];
if(k==ownKing || k==enemyKing) { p.lives=kingLives[k]; p.inv=std::max(0,kingInv[k]-(k==seat?0:lag)); }
if(k==seat) continue;
Dart& d=w.d[k]; const Player& seen=obs->p[k]; bool active=people[k].active;
for(int j=-lag;j<0;++j) {
Vec a=active?prediction(k,j,model).point():pos(seen);
Vec b=active?prediction(k,j+1,model).point():pos(seen);
if(j+lag+1==seen.timer && seen.st==S_THROW && d.st==D_HAND) {
d.st=D_OUT; d.x=ir(b.x); d.y=ir(b.y); d.vx=seen.ax; d.vy=seen.ay; d.left=c->range; d.age=0; continue;
}
if(j+lag+1==seen.timer && seen.st==S_RECALL && d.st==D_RISE) { d.st=D_CALL; d.age=0; }
if(dart_flying(d.st)) fly(d,b,a,now+j);
else if(active && d.st==D_GROUND && (pos(d)-b).sq()<c->pick_r*c->pick_r) d.st=D_HAND;
}
if(!active) continue;
const Body& b=prediction(k,0,model);
p.x=p.px=b.x; p.y=p.py=b.y; p.vx=b.vx; p.vy=b.vy; p.ax=b.ax; p.ay=b.ay;
p.st=b.st; p.timer=b.timer; p.cd=std::max<i64>(0,p.cd-lag); p.unknown=0; p.alive=1;
if(d.st==D_HAND) { d.x=p.x; d.y=p.y; }
}
return w;
}
Action sparAction(const Game& w,int k,int style,Vec seenUs,Vec speedUs) const {
const Player& p=w.p[k];
int target=-1; double nearest=1e30; Vec at=pos(p),targetPos{},targetSpeed{};
for(int q=0;q<n;++q) if(w.p[q].alive && w.p[q].team!=p.team) {
Vec site=q==seat?seenUs:pos(w.p[q]);
double distance=(site-at).len();
if(q==w.formation.king[1-p.team] && w.p[q].inv<3 && distance<7500) distance-=600;
if(distance<nearest) {nearest=distance; target=q; targetPos=site; targetSpeed=q==seat?speedUs:vel(w.p[q]);}
}
Action out; if(target<0) return out;
Vec delta=targetPos-at; double d=delta.len();
bool armed=w.d[k].st==D_HAND;
Vec aim=(delta+targetSpeed*(style==0?2.:style==1?5.5:0.)).unit();
Vec lateral=aim.left(); if(lateral.dot(vel(p))<0) lateral=lateral*(-1);
Vec move=(aim*(armed?(d>5000?1.:d<2700?-0.40:0.1):0.48)+lateral*(style==1?0.23:0.88)).unit();
if(!armed && w.d[k].st==D_GROUND && (pos(w.d[k])-at).len()<3300) move=(pos(w.d[k])-at).unit();
if(pit(at+move*(2.4*c->run_v),int(w.t)+2)) {
if(!pit(at+aim*(2.4*c->run_v),int(w.t)+2)) move=aim;
else move=(home-at).unit();
}
bool canCancel=p.st==S_DASH && p.timer>c->dash_post && p.timer<=c->dash_post+c->dash_t;
if((p.st==S_FREE || canCancel) && d<(armed?c->slash_reach:c->kick_reach)+210 &&
!wall(at,targetPos,int(w.t))) out.act=A_MELEE;
if(p.st==S_FREE && !out.act) {
if(style==1 && !p.cd && d>2150 && d<5350 && !pit(at+aim*(c->dash_t*c->dash_v),int(w.t)+6)) out.act=A_DASH;
else if(armed && d<(style==0?5400.:style==1?4100.:6800.) && !wall(at,targetPos,int(w.t)) &&
(w.p[target].inv<3 || style==1)) out.act=A_THROW;
else if(!armed && w.d[k].st==D_GROUND && (pos(w.d[k])-at).len()>3500 && d>4800) {
out.act=A_RECALL; move={};
}
}
if(p.st==S_RECALL) move={};
out.mx=ir(move.x*1000); out.my=ir(move.y*1000); out.ax=ir(aim.x*1000); out.ay=ir(aim.y*1000);
return out;
}
double duelResult(const Game& initial,const Route& r,int style) const {
Game w=initial;
array<Vec,HORIZON+1> at{},speed{};
Vec followAim=r.aim;
if(r.follow>=0) {
int hit=r.follow+int(obs->my_dart().st==D_HAND?c->slash_pre:c->kick_pre);
Path path=routePath(r);
if(hit<=HORIZON) followAim=r.parry>=0?(threats[r.parry].s[hit-1].a-path.p[hit]).unit():meleeAim(path,hit);
}
for(int j=0;j<HORIZON && !w.over;++j) {
at[j]=pos(w.p[seat]); speed[j]=vel(w.p[seat]);
int sample=j-int(c->delay);
Vec seen=sample>=0?at[sample]:selfAt(std::max(0,now+sample));
Vec observedV=sample>=0?speed[sample]:vel(history[std::max(0,now+sample)%HIST].me);
array<Action,MAXP> action{};
for(int k=0;k<n;++k) if(w.p[k].alive) {
if(k!=seat) { action[k]=sparAction(w,k,style,seen,observedV); continue; }
Action a;
Vec move=r.turn>=0 && j>=r.turn?r.after:r.move;
if(j>=5 && r.follow<j && w.p[k].st==S_FREE) a=sparAction(w,k,0,at[j],speed[j]);
if(!j) {a.act=r.action; a.ax=ir(r.aim.x*1000); a.ay=ir(r.aim.y*1000);}
if(j==r.follow) {a.act=A_MELEE; a.ax=ir(followAim.x*1000); a.ay=ir(followAim.y*1000);}
if(r.action!=A_RECALL || w.p[k].st!=S_RECALL) {a.mx=ir(move.x*1000); a.my=ir(move.y*1000);}
action[k]=a;
}
if(phase(int(w.t))!=w.live_fallen) {
w.live=std::shared_ptr<const Map>(gi->map,&land(int(w.t)).map); w.live_fallen=phase(int(w.t));
}
w.step(action.data());
}
double score=w.over?(w.winner==side?42.:w.winner==1-side?-48.:0.):0.;
for(int k=0;k<n;++k) if(initial.p[k].alive) {
const Player& p=w.p[k]; double harm=0;
bool royal=k==ownKing || k==enemyKing;
if(!p.alive) harm+=royal?17.:20.;
if(royal) harm+=(initial.p[k].lives-p.lives)*11.;
if(p.alive && p.st==S_STUN && p.timer) {
Body b(p);
for(int j=0;j<p.timer;++j) advance(b,{},int(w.t)+j);
if(pit(b.point(),int(w.t+p.timer-1))) harm+=royal?39.:16.;
else harm+=2.4*p.timer/c->kick_stun;
}
score+=(p.team==side?-1.:1.)*harm;
}
return score;
}
void refineDuel(Route& best,const array<Route,6>& choices,std::chrono::steady_clock::time_point started) const {
using namespace std::chrono;
if(steady_clock::now()-started>microseconds(4050)) return;
int count=0; while(count<6 && choices[count].value>=best.value-23.) ++count;
if(count<2) return;
array<double,6> sum{},worst{}; worst.fill(1000.);
for(int style=0;style<3;++style) {
Game world=duelWorld(style==0?0:style==1?2:8);
array<double,6> trial{};
for(int i=0;i<count;++i) {
if(steady_clock::now()-started>microseconds(6650)) return;
trial[i]=duelResult(world,choices[i],style);
}
double top=-1e30;
for(int i=0;i<count;++i) {
sum[i]+=trial[i]; worst[i]=std::min(worst[i],trial[i]);
double score=choices[i].value+0.54*(0.68*sum[i]/(style+1)+0.32*worst[i]);
if(score>top) {top=score; best=choices[i];}
}
}
}
void lastKick(Route& best) const {
if(!finalAssist || king || (c->mode!=M_ELIM && c->mode!=M_KING) || obs->me().st!=S_FREE ||
obs->my_dart().st==D_HAND || now<lastFloor-7 || now>lastFloor-2) return;
int hit=int(c->kick_pre);
int landing=now+hit-1+int(c->kick_stun);
if(landing<=lastFloor+c->dash_t || hit>HORIZON) return;
Route swing{{},{1,0},A_MELEE};
Path path=routePath(swing);
if(pit(path.p[hit],now+hit-1)) return;
for(int a=0;a<n;++a) {
if(!people[a].active || people[a].enemy || (c->mode==M_KING && a!=ownKing)) continue;
Vec target=prediction(a,hit).point(),delta=target-path.p[hit];
if(delta.len()>c->kick_reach-110 || wall(target,path.p[hit],now+hit-1)) continue;
Vec aim=delta.unit(); double hitChance=0.;
for(const Model& m:people[a].model) {
Vec d=m.b[hit].point()-path.p[hit]; double length=d.len();
if(!kickProtected(m.b[hit-1]) && length<c->kick_reach-45 &&
(length<c->body_r || d.dot(aim)>length*0.58)) hitChance+=m.w;
}
if(hitChance<0.82) continue;
bool risky=false;
for(int e=0;e<n;++e) if(people[e].active && people[e].enemy) {
Vec d=prediction(e,hit).point()-path.p[hit];
if(d.len()<c->kick_reach+450 && d.dot(aim)>d.len()*0.30) risky=true;
if(people[e].hand && (prediction(e,hit).point()-target).len()<2900 &&
(a!=ownKing || kingLives[a]==1)) risky=true;
}
if(risky) continue;
swing.aim=aim; best=swing; return;
}
}
Action decide(const Obs& o) {
available=0;
wallSlides=0; obs=&o; now=int(o.t); lag=std::min(now,int(c->delay)); seat=o.seat;
here=pos(o.me()); history[now%HIST].me=o.me(); history[now%HIST].dart=o.my_dart();
Action result;
watchKings(); watchRespawns();
if(!o.me().alive) return result;
bool newLife=previousAlive+1!=now;
if(newLife) {
for(int t=std::max(0,now-lag);t<now;++t) history[t%HIST]={o.me(),o.my_dart(),{}};
contactTime.fill(-1000); blockedRun=0; point=assigned;
}
previousAlive=now;
rememberScene();
if(groupLearning) watchReactions();
receive();
result.msg=message(o.me(),A_NONE);
bool armed=o.my_dart().st==D_HAND;
bool free=o.me().st==S_FREE || o.me().st==S_RECALL;
bool cancel=c->dash_slash && o.me().st==S_DASH && o.me().timer>c->dash_post && o.me().timer<=c->dash_t+c->dash_post;
bool canMove=free || o.me().st==S_THROW || o.me().st==S_THROWN;
if(!canMove && !cancel) {
if(groupLearning) for(int k=0;k<n;++k) if(gi->team[k]!=side && o.p[k].alive && o.p[k].vis)
learnAim(k,now-lag,o.p[k]);
history[now%HIST].action=result; return result;
}
const auto started=std::chrono::steady_clock::now();
const i64 cpuStart=thread_cpu_100ns();
trackPeople();
if(!newLife) contactObservation();
valueOpponents();
localEnemies=0; localFriends=0;
for(int k=0;k<n;++k) if(people[k].active) {
if(people[k].enemy) localEnemies+=people[k].dist<9100;
else localFriends+=people[k].dist<6000;
}
bool detail=localEnemies==1 && localFriends<=1 && nearest<8200;
openingAssignment(); objective(); chooseFiringPosition(); navigation(); lookForCrossing();
threats.clear(); rushes.clear(); friendlySwings.clear();
for(int k=0;k<n;++k) if(k!=seat) {
bool multi=people[k].active && (obs->d[k].st==D_BACK || obs->d[k].st==D_CALL || obs->d[k].st==D_RISE
|| (obs->d[k].st==D_OUT && obs->d[k].left<4000));
if(multi) {
knownDart(k,0,0.37); knownDart(k,1,0.20); knownDart(k,2,0.16);
knownDart(k,3,0.095); knownDart(k,4,0.095); knownDart(k,5,0.08);
} else knownDart(k,0,1);
}
primaryFlights(); resolveTraffic();
for(int k=0;k<n;++k) if(k!=seat && people[k].active) {
imagined(k); prepareRush(k); crossfire(k); predictFriendlySwing(k);
}
traceKingDanger(); traceSupport();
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
Route best, bestDash;
Shot shot;
vector<Vec> interceptions;
if(armed && free && (c->mode==M_CONTROL || (focus>=0 && nearest<c->range+3500) || !primaryDarts.empty())) {
flight[0]=0;
for(int j=0;j<FUTURE;++j) {
i64 speed=j<c->throw_pre ? 0 : imax(c->dart_vmin,c->dart_v-(j-c->throw_pre)*c->dart_dec);
flight[j+1]=std::min(double(c->range),flight[j]+speed);
}
for(int k=0;k<n;++k) if(people[k].active && people[k].enemy && people[k].dist<c->range+3500) prepareEvasion(k);
Vec origin=here+vel(o.me())*(c->throw_move*0.01*c->throw_pre);
shot=aimShot(origin); interceptions=interceptDirections(origin);
}
array<Route,5> beam{};
array<Route,6> duelChoices{};
int nearby=0; bool visible=true;
for(int k=0;k<n;++k) if(people[k].active) {++nearby; visible=visible&&bool(o.p[k].vis);}
bool duelWindow=exactDuels && (c->mode==M_KING || c->mode==M_ELIM) && nearest<7900 && nearby<=3 && visible;
int evaluated=0;
bool budgetSpent=false;
auto consider=[&](Vec move,int action=A_NONE,Vec aim=Vec{},int follow=-1,int parry=-1,int turn=-1,Vec after=Vec{},bool intercept=false) {
if(budgetSpent) return;
if(++evaluated%5==0) {
auto elapsed=std::chrono::steady_clock::now()-started;
i64 used=cpuStart>=0?thread_cpu_100ns()-cpuStart:0;
if(elapsed>=std::chrono::microseconds(5750) ||
(used>=53000 && elapsed>=std::chrono::microseconds(3600))) {
budgetSpent=true; return;
}
}
Route r{move,aim,action};
r.follow=follow; r.parry=parry; r.turn=turn; r.after=after; r.intercept=intercept;
r.value=evaluate(r,shot);
if(r.value>best.value) best=r;
if(duelWindow && r.value>duelChoices.back().value) {
int slot=int(duelChoices.size())-1;
for(int i=0;i<int(duelChoices.size());++i) {
const Route& old=duelChoices[i];
if(old.value<-1e19 || old.action!=r.action || (old.move-r.move).sq()>0.17) continue;
if(r.action!=A_NONE && r.action!=A_RECALL && (old.aim-r.aim).sq()>0.14) continue;
slot=i; break;
}
if(r.value>duelChoices[slot].value) {
duelChoices[slot]=r;
while(slot>0 && duelChoices[slot].value>duelChoices[slot-1].value) {
std::swap(duelChoices[slot],duelChoices[slot-1]); --slot;
}
}
}
if(action==A_DASH && follow<0 && r.value>bestDash.value) bestDash=r;
if(turn<0 && follow<0 && !intercept && (action==A_NONE || action==A_THROW)) {
for(int j=0;j<(int)beam.size();++j) {
if(beam[j].value>=r.value) continue;
for(int u=int(beam.size())-1;u>j;--u) beam[u]=beam[u-1];
beam[j]=r; break;
}
}
};
vector<Vec> dirs;
dirs.reserve(40); dirs.push_back({});
if(guardRim && king && canMove && now>=c->col_start+150) {
int fall=int(cell_fall_step(*gi,cell_index(ir(here.x)),cell_index(ir(here.y))));
if(fall>=0 && fall<lastFloor && fall-now<48) {
Vec inward=(vec(gi->M().width(),gi->M().height())*0.5-here).unit();
consider(inward);
if(free && !o.me().cd) consider(inward,A_DASH,inward);
dirs.push_back((inward+inward.left()*0.45).unit());
dirs.push_back((inward-inward.left()*0.45).unit());
}
}
for(Vec d:interceptions) {
consider({},A_THROW,d,-1,-1,-1,{},true);
consider(guide,A_THROW,d,-1,-1,-1,{},true);
}
dirs.push_back(guide); dirs.push_back((guide+guide.left()*0.36).unit());
dirs.push_back((guide-guide.left()*0.36).unit());
if(leapActive) {
Vec towards=leapStart-here;
if(towards.len()>250) dirs.push_back(towards.unit());
if(free && !o.me().cd && towards.len()<590) {
Vec direction=(leapEnd-here).unit();
consider(direction,A_DASH,direction);
}
}
addReturnMoves(dirs);
if(armed && free && !o.me().cd && c->dash_slash && c->block) {
for(int u:primaryDarts) {
const Threat& h=threats[u];
if(h.allyDanger<0.32 && h.kingDanger<0.30) continue;
for(int moved=1;moved<c->dash_t;++moved) {
int follow=int(c->dash_pre)+moved;
int frame=follow+int(c->slash_pre)-1;
if(frame>=HORIZON || !h.s[frame].on || frame>std::min(h.allyHit,h.kingHit)) continue;
Vec approach=h.s[frame].a-here;
if(approach.len()>moved*c->dash_v+c->slash_reach+650) continue;
Vec d=approach.unit(); consider(d,A_DASH,d,follow,u);
}
}
}
if(canMove && land(now).wallNear[land(now).index(here)]) consider(guide*0.52);
int stride=detail?2:4;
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
if(canMove && detail && (flank>0.18 || (now>=c->col_start && land(now).wallNear[land(now).index(here)] &&
land(now).room[land(now).index(here)]<600))) {
for(int j=0;j<32;j+=4) {
Vec d=compass[j]*0.52;
consider(d);
if(shot.target>=0) consider(d,A_THROW,shot.dir);
}
}
if((free||cancel) && (nearest<5000 || !threats.empty())) {
Route r{{},{1,0},A_MELEE};
Path p=routePath(r);
int hit=int(armed?c->slash_pre:c->kick_pre);
if(focus>=0) {
Vec main=meleeAim(p,hit);
consider({},A_MELEE,main);
if(localFriends && nearest<2900) {
consider({},A_MELEE,(main+main.left()*0.90).unit());
consider({},A_MELEE,(main-main.left()*0.90).unit());
}
}
if(armed && c->block && hit>=1 && hit<=HORIZON) for(const Threat& h:threats)
if(h.known && h.s[hit-1].on && (h.s[hit-1].a-p.p[hit]).sq()<2100.*2100) {
Vec parry=(h.s[hit-1].a-p.p[hit]).unit(); consider({},A_MELEE,parry);
if(localFriends) {
consider({},A_MELEE,(parry+parry.left()*0.30).unit());
consider({},A_MELEE,(parry-parry.left()*0.30).unit());
}
}
}
for(size_t i=0;i<dirs.size();++i) {
Vec d=dirs[i];
if(canMove || !i || (cancel && i%2==0)) consider(d);
if(free && focus>=0 && nearest<(armed?4700:3200) && detail && i) {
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
if(shot.target>=0 && (i<=1 || detail || i%2==0)) consider(d,A_THROW,shot.dir);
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
if(cancel && focus>=0 && nearest<6600) {
int remaining=int(o.me().timer-c->dash_post);
for(int delay=1;delay<remaining;++delay) consider({},A_NONE,{},delay);
}
bool crowdedDodge=localEnemies>=2 && nearest<7300 && threats.size()>=7;
if(!budgetSpent && canMove && (detail || crowdedDodge)) {
auto shortlist=beam;
int width=detail?int(shortlist.size()):3;
for(int b=0;b<width;++b) {
const Route& r=shortlist[b];
if(r.value<-1e15 || r.value<best.value-18) continue;
for(int u=0;u<32;u+=4) consider(r.move,r.action,r.aim,-1,-1,4,compass[u]);
}
}
if(free && c->recall && (o.my_dart().st==D_GROUND || o.my_dart().st==D_RISE)) {
consider({},A_RECALL);
if(o.me().st==S_RECALL && o.me().timer<HORIZON-2)
for(int i=0;i<32;i+=4) consider(compass[i],A_RECALL);
}
if(duelWindow && !budgetSpent) refineDuel(best,duelChoices,started);
if(now+c->dash_pre==lastFloor && free && !o.me().cd && bestDash.action==A_DASH) best=bestDash;
lastKick(best);
if(best.action==A_THROW && !best.intercept && !budgetSpent &&
std::chrono::steady_clock::now()-started<std::chrono::microseconds(3900) &&
(cpuStart<0 || thread_cpu_100ns()-cpuStart<45000)) {
Vec release=routePath(best).p[c->throw_pre];
Shot corrected=aimShot(release);
if(corrected.target>=0) { best.aim=corrected.dir; shot=corrected; }
}
if(best.action==A_THROW && !best.intercept && !shot.spawn) recordThrow(shot.target);
if(best.action!=A_RECALL) { result.mx=ir(best.move.x*1000); result.my=ir(best.move.y*1000); }
result.ax=ir(best.aim.x*1000); result.ay=ir(best.aim.y*1000); result.act=best.action;
result.msg=message(o.me(),best.action);
for(const Route& cand:beam) {
if(available==3 || cand.value<-1e10) break;
alternatives[available++]=cand;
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
static constexpr float W[]={-0.30260f,-0.23038f,-0.08059f,-0.01469f,-0.44451f,0.21602f,-0.36751f,0.29090f,-0.40426f,0.05798f,0.07325f,0.12626f,0.26801f,-0.39006f,-0.14877f,-0.75723f,0.28424f,-0.41793f,0.23585f,-0.18389f,0.34412f,-0.63668f,0.09904f,-0.20570f,0.05328f,0.02118f,0.18387f,0.13203f,-0.37573f,-0.15385f,-0.34342f,0.13215f,-0.02696f,-0.22805f,-0.15936f,-0.29587f,0.24780f,-0.30882f,-0.07415f,-0.02357f,-0.12223f,-0.11731f,0.19403f,0.34256f,-0.10403f,-0.32719f,-0.08660f,-0.08344f,0.07762f,0.05826f,0.21099f,-0.06658f,-0.08375f,-0.29457f,-0.06390f,-0.12585f,0.05501f,0.13997f,-0.09667f,0.12411f,-0.00094f,0.05601f,0.06180f,-0.15355f,-0.10876f,0.14389f,0.12052f,0.28210f,-0.31527f,0.37365f,0.11195f,0.41124f,-0.20285f,0.04282f,0.09925f,-0.25125f,0.18018f,-0.43767f,0.27484f,0.04483f,-0.63842f,-0.27969f,0.22998f,-0.05356f,-0.31486f,0.24950f,-0.08649f,0.40120f,-0.05647f,0.21877f,0.36833f,-0.29168f,-0.02234f,0.09768f,-0.21573f,-0.33412f,0.29877f,0.10371f,-0.03873f,-0.21091f,-0.02756f,-0.29699f,-0.09466f,-0.27441f,-0.13539f,0.09872f,-0.32088f,0.15484f,-0.14778f,0.11746f,-0.29346f,-0.16529f,0.13142f,0.16210f,-0.00558f,0.14797f,-0.10808f,-0.19708f,0.09983f,-0.38172f,0.32647f,0.12028f,-0.03839f,0.18275f,-0.13922f,0.01432f,0.25411f,0.53858f,-0.32535f,-0.26282f,0.44582f,0.42231f,-0.30144f,0.34914f,-0.07470f,-0.09041f,-0.17738f,0.14645f,0.04959f,-0.13777f,0.38766f,0.21042f,-0.15528f,0.29317f,-0.30009f,0.05483f,-0.29461f,-0.07747f,0.34239f,0.07493f,-0.27777f,-0.18347f,-0.05659f,0.20115f,0.38076f,-0.07196f,0.25376f,0.02123f,0.39522f,-0.09840f,-0.11826f,-0.47204f,-0.33676f,-0.05085f,-0.21943f,-0.06800f,-0.02654f,0.01367f,0.18394f,0.52556f,-0.12406f,0.14922f,-0.09531f,-0.18944f,-0.29663f,-0.29841f,-0.09274f,-0.22051f,-0.17982f,0.08909f,0.25261f,-0.01160f,-0.08667f,0.40420f,-0.00665f,0.47986f,0.21312f,-0.21731f,0.06008f,0.32187f,-0.06331f,-0.11885f,0.05682f,-0.14829f,-0.31607f,0.07412f,0.11309f,0.27582f,0.19923f,0.23913f,-0.30390f,0.11952f,0.21242f,0.40550f,-0.26852f,-0.26567f,-0.19336f,0.22206f,-0.18037f,-0.07184f,0.15855f,0.09739f,0.07523f,0.12135f,-0.09352f,-0.14087f,-0.13386f,0.10765f,0.21981f,0.39145f,-0.13780f,0.01855f,0.21993f,-0.01977f,-0.29225f,-0.38187f,-0.65937f,-0.08684f,-0.28027f,0.07157f,-0.13999f,0.15997f,0.67159f,0.30142f,-0.14143f,-0.32614f,-0.24226f,-0.02026f,0.06567f,0.27413f,0.05393f,-0.28087f,-0.54056f,0.32320f,-0.79083f,0.92101f,0.14705f,-0.00985f,-0.18849f,0.14378f,0.07339f,0.13331f,0.31122f,0.11310f,-0.16278f,-0.20189f,0.19009f,-0.82141f,-0.36092f,0.05256f,-0.53329f,-0.00555f,0.21771f,0.14505f,-0.37423f,0.27486f,0.01173f,0.10514f,0.01087f,-0.10816f,0.16135f,0.08717f,-0.25317f,0.03901f,-0.08115f,0.00426f,0.13999f,0.18796f,-0.24756f,-0.04665f,-0.38538f,-0.14610f,-0.18247f,0.17001f,-0.24943f,-0.00180f,0.00660f,0.09615f,0.15743f,-0.49856f,-0.18898f,-0.27609f,0.12758f,0.08313f,0.33364f,-0.04183f,-0.21270f,-0.30379f,-0.20959f,-0.31978f,-0.17083f,-0.06789f,0.12340f,-0.30981f,-0.01677f,0.00852f,0.04598f,-0.11749f,-0.30626f,-0.36969f,0.12831f,0.03617f,-0.00667f,-0.19159f,0.17813f,0.07397f,0.05442f,0.27221f,-0.11229f,-0.08193f,0.28369f,-0.20205f,0.07417f,0.15407f,-0.12957f,-0.15631f,0.47739f,-0.05853f,-0.35912f,-0.24261f,0.25492f,-0.32463f,-0.25932f,-0.02225f,0.03709f,0.03634f,0.16339f,0.32043f,-0.24794f,-0.27244f,-0.07376f,0.50417f,0.21593f,-0.01662f,-0.00296f,0.52889f,-0.13719f,0.26832f,-0.09901f,0.20576f,0.17368f,-0.20042f,-0.14656f,0.01333f,0.13718f,-0.41846f,0.13363f,-0.17304f,0.21737f,0.03215f,-0.15863f,-0.27534f,0.30152f,0.19748f,0.11577f,0.03661f,-0.31482f,-0.24356f,0.10177f,-0.09580f,-0.28640f,-0.05917f,-0.21646f,0.27333f,0.07436f,0.20934f,0.32830f,-0.37434f,-0.23394f,-0.32420f,0.06184f,-0.13956f,0.32514f,0.09259f,0.13461f,0.13332f,0.28635f,-0.16136f,0.10256f,0.01578f,0.24162f,-0.04571f,0.09734f,-0.05984f,-0.19111f,-0.05234f,-0.21428f,0.05139f,-0.08401f,0.18233f,-0.02144f,0.13040f,-0.06230f,0.21930f,0.19467f,0.13317f,-0.24615f,0.16121f,-0.02182f,-0.04813f,-0.07203f,0.27977f,-0.12132f,-0.06037f,-0.12680f,0.05768f,0.05258f,0.03962f,-0.20964f,0.18975f,-0.24287f,0.01177f,-0.11646f,0.14879f,0.31229f,-0.03068f,-0.23548f,0.25299f,-0.31393f,-0.51212f,-0.06949f,-0.04056f,0.10728f,-0.06537f,0.24154f,0.01275f,0.06398f,0.04890f,0.49057f,0.34046f,0.10013f,0.31451f,0.32839f,-0.52080f,-0.26992f,0.13662f,0.07579f,-0.13654f,0.01680f,0.19284f,-0.09772f,0.13958f,-0.10118f,-0.01851f,-0.00373f,-0.08951f,-0.24495f,0.09456f,-0.02890f,0.05847f,0.04236f,-0.07431f,0.09076f,-0.03982f,0.01007f,-0.04606f,0.09884f,-0.01978f,0.31695f,0.07840f,-0.32952f,-0.08886f,-0.26616f,-0.09854f,0.24538f,-0.01557f,0.40767f,-0.06633f,0.15725f,0.07550f,-0.12936f,-0.02323f,-0.02890f,-0.03954f,0.44742f,0.14299f,-0.22387f,-0.27255f,0.13034f,0.10223f,-0.02845f,0.13225f,-0.15553f,0.06597f,-0.21831f,-0.07110f,0.09172f,-0.21115f,-0.71455f,-0.08462f,-0.06332f,-0.19443f,-0.12853f,-0.12893f,0.36546f,-0.04604f,-0.12898f,-0.01284f,0.35692f,0.17639f,-0.01344f,0.19598f,-0.39276f,-0.20316f,-0.43548f,0.14150f,-0.34543f,-0.07498f,-1.17958f,0.22351f,-0.11626f,0.31329f,-0.23411f,-0.18216f,0.30144f,-0.15873f,0.02565f,0.06228f,0.03916f,-0.64349f,0.10153f,0.04565f,0.18127f,0.21335f,-0.36765f,0.32277f,0.00562f,-0.59065f,0.60045f,0.18315f,-0.31766f,-0.16860f,-0.00951f,-0.18601f,-0.11207f,-0.38566f,-0.25376f,-0.05097f,-0.16770f,0.21029f,-0.91889f,0.02126f,-0.11427f,-0.18603f,-0.08111f,0.18114f,0.43541f,-0.01371f,0.08403f,-0.16044f,0.29136f,-0.26083f,0.50599f,0.06621f,0.08045f,-0.43860f,0.01012f,0.19654f,0.00193f,0.24573f,0.22200f,0.08526f,-0.15510f,-0.18852f,-0.05384f,0.14189f,-0.01536f,-0.34010f,-0.29831f,0.09483f,0.08472f,0.08117f,0.17597f,-0.12886f,-0.12423f,0.40074f,-0.03966f,-0.17732f,-0.62342f,0.02910f,-0.43452f,-0.12377f,0.33911f,0.30751f,0.07231f,0.12698f,-0.10748f,-0.26304f,0.07131f,-0.29668f,-0.09115f,0.28610f,0.17174f,-0.08445f,0.05147f,-0.19662f,0.49804f,0.18339f,-0.16157f,-0.18022f,-0.00309f,0.03080f,-0.19851f,-0.07176f,-0.14915f,0.14584f,0.00054f,-0.20900f,0.06047f,0.31971f,0.02280f,-0.01843f,-0.11531f,-0.23241f,-0.32716f,-0.04239f,-0.20521f,-0.05571f,-0.14950f,-0.10784f,0.06423f,-0.16803f,0.33443f,0.19491f,-0.02520f,0.02315f,0.38839f,0.07396f,-0.10146f,0.15773f,0.03698f,-0.35811f,-0.11341f,0.11667f,0.07227f,0.02548f,-0.02647f,0.12077f,0.02676f,0.29483f,0.12067f,0.05287f,-0.15035f,-0.17284f,0.01375f,0.09167f,0.01370f,-0.00524f,0.07490f,0.03015f,-0.17201f,-0.14364f,-0.03749f,0.37936f,0.21842f,0.10590f,-0.08731f,0.14606f,-0.28960f,0.27482f,-0.14994f,-0.00836f,0.02925f,-0.22452f,0.00080f,0.10432f,0.30805f,-0.06946f,-0.00566f,-0.17683f,-0.03362f,-0.16480f,-0.06965f,-0.00844f,0.00368f,0.00189f,0.22079f,0.02738f,-0.12106f,-0.15914f,0.06455f,0.03697f,-0.10627f,-0.46429f,-0.10988f,-0.13167f,-0.01630f,-0.13764f,0.11176f,-0.15001f,0.05669f,0.03497f,-0.08666f,0.16096f,0.41602f,0.03501f,0.30078f,0.03289f,0.58094f,-0.19838f,0.84898f,-0.03553f,-0.11550f,0.02494f,0.21283f,-0.78644f,-0.59141f,0.27412f,-0.00875f,-0.03424f,-0.11457f,0.85810f,0.23208f,-0.08103f,-0.44622f,0.12669f,-0.10366f,0.01872f,0.45220f,-0.00003f,-0.41108f,-0.15846f,-0.27311f,0.32241f,-0.00544f,0.09523f,0.12509f,-0.31887f,0.55525f,-0.04469f,0.32207f,0.00945f,0.17668f,0.15266f,0.63110f,-0.04179f,0.09332f,-0.07049f,-0.16860f,0.32440f,-0.37553f,-0.22478f,0.23753f,-0.12493f,-0.17521f,0.04261f,0.20491f,0.09247f,-0.50591f,0.07809f,0.04496f,0.03048f,0.04055f,0.19155f,-0.39413f,-0.33312f,0.13888f,0.36812f,0.03466f,-0.32238f,-0.55176f,0.13308f,-0.27192f,0.04506f,-0.12044f,0.04801f,-0.15347f,0.37071f,-0.04555f,-0.03338f,0.12027f,-0.24861f,-0.09128f,0.13270f,-0.06154f,-0.13961f,-0.13125f,-0.18353f,0.06287f,-0.27898f,0.25716f,-0.11490f,0.00610f,0.05991f,0.05545f,-0.15397f,0.11096f,0.00804f,0.22010f,-0.06166f,0.18750f,-0.55734f,-0.46670f,0.02674f,0.15727f,0.34339f,-0.03745f,-0.09934f,0.13228f,0.11982f,0.09900f,0.04019f,-0.60178f,0.16744f,-0.18618f,-0.25841f,0.02685f,0.24594f,0.05184f,-0.10252f,-0.28262f,-0.05727f,0.56334f,0.03870f,0.08951f,-0.27371f,0.24420f,-0.04518f,0.18452f,-0.20488f,-0.73458f,0.22625f,0.21275f,0.39187f,0.18040f,-0.12644f,-0.07632f,0.31769f,-0.13032f,-0.06817f,-0.15731f,-0.04414f,0.38021f,-0.29590f,0.21945f,0.13496f,-0.18328f,0.01802f,0.03375f,-0.06505f,0.19976f,-0.04790f,0.05071f,-0.23306f,-0.14921f,0.02771f,-0.18507f,0.09947f,-0.16247f,0.21457f,-0.36974f,-0.17616f,0.22931f,-0.40406f,-0.00640f,-0.30220f,-0.55105f,0.21218f,0.19941f,-0.31271f,0.02820f,-0.14509f,-0.38895f,0.08067f,-0.36149f,-0.08597f,-0.11104f,0.28373f,-0.30295f,-0.33988f,-0.07589f,0.08626f,0.38714f,0.21592f,-0.09565f,0.21823f,0.03965f,-0.02811f,-0.12489f,-0.11154f,-0.08142f,0.14928f,-0.11731f,-0.06437f,0.03180f,0.20819f,-0.05339f,0.01830f,0.46869f,-0.00337f,0.09088f,0.54715f,0.51703f,0.00566f,-0.26229f,-0.15394f,0.02336f,0.27504f,0.30369f,-0.14464f,0.56572f,0.01737f,0.42603f,0.69292f,0.12090f,-0.08437f,-0.00272f,0.01574f,0.06037f,-0.25110f,0.24369f,0.30805f,-0.19173f,0.16245f,-0.39404f,0.21650f,0.87890f,-0.16370f,-0.23165f,-0.32396f,-0.01401f,0.02539f,0.10355f,-0.23278f,-0.01969f,0.20092f,0.06016f,0.07832f,0.05334f,-0.02069f,-0.05393f,0.37387f,0.04168f,0.02794f,0.07525f,-0.06467f,-0.20317f,-0.00009f,-0.04127f,-0.07116f,0.07521f,-0.06021f,-0.14239f,0.10170f,0.24578f,0.01028f,-0.08278f,0.27458f,0.12365f,-0.01903f,-0.07926f,-0.11153f,0.05351f,-0.32825f,0.10225f,-0.11244f,-0.50906f,0.01377f,0.42429f,0.28922f,0.03289f,-0.23280f,-0.00080f,-0.43183f,0.05914f,0.16820f,-0.62835f,0.01546f,-0.06660f,-0.03941f,0.14155f,0.06347f,-0.00748f,-0.09853f,-0.25622f,-0.32803f,0.07733f,-0.13979f,-0.16633f,-0.06386f,0.28237f,0.00942f,0.18858f,-0.29895f,-0.26513f,-0.12084f,0.15081f,-0.08206f,-0.13441f,0.05435f,-0.12217f,0.05357f,0.05901f,-0.06703f,0.07672f,-0.20570f,0.12667f,0.52067f,0.11155f,0.03364f,-0.44168f,-0.10188f,0.21836f,0.00970f,-0.85539f,0.05791f,-0.25183f,0.13269f,0.18130f,-0.36105f,0.09530f,0.00997f,-0.11240f,0.06670f,0.25358f,-0.18655f,-0.40623f,0.01551f,-0.03451f,-0.07652f,-0.16462f,-0.11388f,0.14865f,-0.04264f,-0.25305f,0.00426f,0.22716f,-0.53674f,-0.31410f,0.25006f,-0.01690f,0.08320f,-0.26939f,-0.44886f,-0.36554f,-0.19278f,-0.48017f,0.01090f,0.07934f,-0.26859f,0.00023f,0.18292f,-0.64712f,0.04986f,0.02657f,0.18149f,0.00731f,-0.31867f,-0.02520f,-0.10024f,-0.09845f,0.09984f,0.06122f,-0.05310f,0.37697f,0.24523f,-0.02996f,-0.11553f,0.00484f,0.10356f,-0.11209f,0.13101f,-0.09122f,0.01386f,-0.08979f,-0.44365f,-0.07604f,0.06006f,0.04829f,0.14777f,0.02805f,-0.10427f,-0.15321f,0.16287f,0.20708f,-0.13672f,-0.27933f,-0.30966f,0.03499f,-0.26088f,0.06413f,-0.11471f,0.00572f,0.16010f,0.02994f,-0.11663f,-0.28881f,-0.03256f,0.23631f,0.22935f,0.17491f,-0.34387f,0.01948f,0.31805f,0.27404f,-0.07912f,0.15331f,0.43229f,-0.29652f,-0.33091f,-0.07645f,-0.02283f,0.43096f,0.14302f,0.05511f,0.03251f,0.03205f,0.48359f,0.00037f,0.23975f,0.21670f,0.13033f,-0.07818f,0.14453f,-0.14663f,0.22497f,-0.22635f,0.30968f,0.01680f,0.04409f,0.17484f,0.10379f,-0.16880f,0.08556f,0.35584f,-0.14612f,0.28334f,0.22949f,-0.18350f,0.13076f,0.33947f,0.08513f,0.01366f,-0.10256f,0.02223f,0.04716f,-0.28318f,0.17345f,0.19298f,0.04852f,0.01452f,0.14785f,-0.07800f,0.41417f,0.18801f,-0.06729f,-0.21996f,-0.00171f,-0.19764f,-0.12565f,0.09137f,-0.03007f,0.04870f,-0.26872f,0.12702f,-0.00048f,0.05268f,-0.05555f,-0.03284f,0.20035f,0.17449f,-0.26554f,-0.00205f,-0.32132f,-0.02073f,0.08443f,-0.17056f,0.13309f,0.23183f,0.33120f,0.09620f,-0.16893f,0.11017f,0.11713f,0.28064f,-0.28512f,-0.40934f,-0.07253f,0.14124f,-0.03361f,0.15929f,-0.17884f,-0.22784f,-0.33684f,0.18789f,0.10760f,0.10189f,-0.32246f,0.12238f,-0.67953f,0.12709f,-0.05989f,-0.05519f,0.06486f,-0.05376f,-0.60551f,0.04378f,-0.69863f,0.36982f,0.18551f,-0.28177f,-0.19702f,-0.22069f,0.03176f,0.05939f,0.26211f,-0.21151f,-0.10920f,0.14864f,-0.10957f,0.21222f,-0.49315f,-0.11416f,0.25768f,-0.37786f,0.25261f,0.15270f,0.45911f,0.14443f,-0.41227f,-0.26253f,-0.28036f,0.42777f,-0.32596f,-0.12677f,0.34770f,0.20119f,-0.31122f,-0.16582f,-0.46684f,-0.10517f,0.08990f,-0.02501f,-0.23556f,0.11785f,0.29840f,-0.33645f,-0.13062f,0.19562f,-0.03337f,-0.00652f,0.19301f,0.04872f,-0.60670f,-0.22751f,-0.09624f,-0.06480f,0.09929f,0.07679f,0.18041f,0.28538f,-0.09680f,0.12042f,0.12098f,-0.10341f,0.00906f,-0.15876f,0.16762f,0.21600f,0.14424f,0.30282f,-0.14295f,0.18422f,0.06574f,-0.15894f,0.15836f,-0.03750f,0.12233f,-0.30391f,0.43652f,0.02954f,-0.18173f,0.01431f,0.41016f,-0.00101f,-0.19274f,0.08374f,0.18370f,-0.04382f,0.17590f,0.26329f,0.04463f,0.06396f,-0.13063f,-0.20058f,-0.03543f,0.22972f,0.11553f,0.04366f,-0.10762f,-0.04599f,0.14223f,0.15548f,0.07539f,0.03582f,-0.37859f,0.03860f,-0.25365f,-0.10981f,0.12096f,0.21062f,-0.16358f,0.11092f,0.28025f,0.30769f,-0.03102f,-0.06892f,-0.07347f,0.08400f,-0.10813f,-0.08691f,-0.10403f,-0.06492f,0.02876f,0.12052f,0.15319f,-0.47667f,-0.07496f,-0.02512f,-0.20735f,0.02950f,0.06513f,-0.06472f,0.14402f,-0.00953f,0.01959f,0.12178f,0.03761f,0.10334f,-0.18763f,0.00543f,0.26900f,0.19650f,-0.00046f,-0.23773f,-0.01562f,0.07190f,-0.35472f,-0.06517f,-0.08761f,-0.04857f,0.13325f,-0.03980f,-0.08249f,0.06251f,0.05336f,-0.26205f,0.18369f,-0.03601f,0.04441f,0.03978f,0.06429f,-0.03074f,0.31957f,0.06118f,0.05783f,-0.11472f,0.00712f,-0.10167f,0.11735f,0.11882f,-0.13208f,-0.17760f,0.06103f,0.26636f,-0.01032f,-0.06046f,0.14746f,-0.19677f,-0.06450f,0.11832f,0.06890f,0.10003f,0.20277f,-0.19695f,-0.08297f,-0.12930f,-0.15522f,0.12424f,0.12239f,-0.36845f,0.99201f,-0.59149f,-0.15662f,-0.28348f,-0.11337f,-0.08662f,0.67192f,-0.05400f,0.36871f,0.11686f,0.06591f,0.17939f,0.13532f,0.43358f,-0.42914f,0.13499f,0.11442f};
static constexpr float bias[]={0.05754f,0.01344f,-0.04382f,0.03562f,0.01366f,0.01467f,0.02115f,0.02048f,0.05667f,0.06089f,0.03964f,-0.07112f,-0.00390f,0.00458f,-0.03568f,0.07393f,0.05341f,0.03830f,-0.04646f,0.01111f,-0.07779f,-0.06031f,-0.09408f,0.02395f,0.03384f,0.02383f,-0.00937f,0.00185f,0.05339f,-0.02828f,-0.00698f,0.04504f};
static constexpr float U[]={0.23423f,0.78473f,0.63601f,-0.09437f,0.42064f,0.46268f,0.89620f,-0.05340f,-0.51897f,-0.13027f,0.04214f,0.10836f,0.33730f,0.33075f,0.40054f,-0.88263f,-0.41522f,0.64481f,-0.20544f,0.19120f,0.22856f,-0.21029f,0.17316f,-0.26873f,0.06634f,0.20483f,-0.13798f,0.13452f,-0.50239f,0.09839f,-0.24721f,0.14908f};
static constexpr float base[]={-0.06188f};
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
static constexpr float W[]={-0.30064f,-0.22059f,-0.07720f,-0.00556f,-0.46953f,0.22097f,-0.41283f,0.27346f,-0.57162f,0.04654f,0.07998f,0.13179f,0.29396f,-0.43090f,-0.08568f,-0.81242f,0.29866f,-0.41895f,0.26563f,-0.16773f,0.35754f,-0.59061f,0.07521f,-0.17461f,0.06973f,0.02378f,0.16027f,0.10166f,-0.38704f,-0.13349f,-0.34232f,0.13926f,-0.08678f,-0.22736f,-0.20317f,-0.34618f,0.18988f,-0.28491f,-0.05998f,-0.03766f,-0.11292f,-0.13609f,0.20667f,0.34153f,-0.11734f,-0.32463f,-0.12122f,-0.09556f,0.09324f,0.12013f,0.03125f,-0.01039f,-0.08402f,-0.35150f,-0.12263f,-0.15485f,0.05170f,0.14496f,-0.13630f,0.09579f,-0.10981f,0.08444f,-0.00018f,-0.12736f,0.02254f,0.09491f,0.08547f,0.29130f,-0.37682f,0.40463f,0.09810f,0.40447f,-0.21804f,0.02479f,0.02959f,-0.24758f,0.15432f,-0.44902f,0.13099f,0.05960f,-0.67712f,-0.24088f,0.41470f,-0.08268f,-0.33219f,0.28820f,-0.10023f,0.51985f,-0.06372f,0.15244f,0.40352f,-0.13422f,-0.06957f,0.11024f,-0.18685f,-0.34592f,0.35767f,0.09804f,-0.04461f,-0.29499f,-0.01245f,-0.35074f,-0.11405f,-0.26672f,-0.18126f,0.11144f,-0.49052f,0.15706f,-0.12485f,0.09771f,-0.28499f,-0.07841f,0.06820f,0.04829f,-0.02772f,0.13562f,-0.09955f,-0.18314f,0.06110f,-0.34741f,0.28983f,0.09670f,-0.02574f,0.23146f,-0.18859f,-0.02979f,0.32874f,0.52824f,-0.36645f,-0.29491f,0.37763f,0.41753f,-0.27874f,0.31387f,0.00183f,-0.12625f,-0.30133f,0.14441f,0.04277f,-0.12537f,0.38594f,0.24571f,-0.14121f,0.30079f,-0.26655f,0.09058f,-0.46482f,-0.04187f,0.38733f,0.24694f,-0.31845f,-0.29051f,-0.05151f,0.22750f,0.37353f,-0.08165f,0.25257f,0.02444f,0.53435f,-0.10585f,-0.08934f,-0.47704f,-0.34362f,-0.03060f,-0.16081f,-0.11854f,0.08230f,0.01154f,0.15023f,0.52807f,-0.14116f,0.11000f,-0.09961f,-0.18509f,-0.38190f,-0.30347f,-0.07698f,-0.23270f,-0.18702f,0.05745f,0.23827f,-0.03147f,-0.07660f,0.38218f,-0.02334f,0.47622f,0.22218f,-0.16431f,0.07293f,0.31957f,-0.06051f,-0.14900f,0.04554f,-0.08845f,-0.35967f,0.08350f,0.16571f,0.28322f,0.26227f,0.22288f,-0.39036f,0.13357f,0.21064f,0.40131f,-0.26152f,-0.25072f,-0.23727f,0.19426f,-0.17627f,-0.03223f,0.13454f,0.11924f,0.07198f,0.17039f,-0.08331f,-0.19133f,-0.15392f,0.09271f,0.23513f,0.42845f,-0.15273f,0.00137f,0.28010f,-0.01590f,-0.37667f,-0.21956f,-0.74054f,-0.17211f,-0.25783f,0.12062f,-0.04164f,0.12236f,0.62358f,0.24703f,-0.15597f,-0.31714f,-0.21520f,0.09470f,-0.01290f,0.33866f,0.04544f,-0.36166f,-0.54872f,0.40168f,-0.65149f,1.04422f,0.19777f,0.09652f,-0.14608f,0.18345f,-0.00367f,0.09114f,0.24775f,0.17977f,-0.22471f,-0.16958f,0.16657f,-0.87750f,-0.36065f,0.04424f,-0.56336f,-0.01051f,0.20899f,0.14422f,-0.33643f,0.28204f,-0.01020f,0.09845f,-0.00149f,-0.11162f,0.18620f,0.09254f,-0.26263f,0.00710f,-0.04474f,-0.01115f,0.11889f,0.13782f,-0.23886f,-0.05169f,-0.39512f,-0.15900f,-0.18063f,0.15221f,-0.24377f,-0.01694f,0.00504f,0.07800f,0.08483f,-0.44651f,-0.17304f,-0.24472f,0.15509f,0.02061f,0.32755f,-0.03112f,-0.27479f,-0.37352f,-0.18164f,-0.31288f,-0.20562f,-0.13203f,0.13761f,-0.35346f,0.03903f,0.00491f,0.11339f,-0.06361f,-0.35103f,-0.35137f,0.14021f,0.00076f,0.00590f,-0.16226f,0.16762f,0.04445f,0.05325f,0.30775f,-0.21030f,-0.03487f,0.37970f,-0.24293f,0.14526f,0.14159f,-0.07840f,-0.22420f,0.39837f,-0.04632f,-0.52060f,-0.22175f,0.24363f,-0.38618f,-0.26759f,-0.02985f,0.24586f,0.09981f,0.16956f,0.32785f,-0.22648f,-0.30858f,-0.03970f,0.40585f,0.23254f,-0.01432f,-0.01289f,0.51871f,-0.13364f,0.23216f,-0.12835f,0.21334f,0.13375f,-0.19900f,-0.24342f,0.01333f,0.15536f,-0.36843f,-0.05640f,-0.13842f,0.24713f,0.02385f,-0.13942f,-0.28298f,0.33628f,0.19843f,0.14408f,0.01097f,0.10109f,-0.23407f,0.06071f,0.13725f,-0.63554f,-0.04055f,-0.16490f,0.14264f,0.22057f,0.19134f,0.32204f,-0.51758f,-0.25768f,-0.36249f,0.12309f,-0.14090f,0.41904f,0.12422f,0.09257f,0.11961f,0.26562f,-0.17214f,0.10143f,-0.00028f,0.24777f,-0.05679f,0.12611f,-0.05955f,-0.20353f,-0.06210f,-0.21748f,0.03515f,-0.10978f,0.17527f,-0.01494f,0.11740f,-0.00518f,0.21374f,0.18408f,0.12087f,-0.23352f,0.14200f,-0.03530f,-0.05677f,-0.06778f,0.26977f,-0.15624f,-0.06059f,-0.06825f,0.03569f,0.10192f,0.06128f,-0.13841f,0.20723f,-0.38413f,0.02506f,-0.22466f,0.14773f,0.29597f,-0.02760f,-0.31239f,0.24650f,-0.29393f,-0.45993f,0.02664f,-0.06776f,0.13516f,-0.02458f,0.20038f,0.00904f,0.06014f,-0.00824f,0.46861f,0.33966f,0.09492f,0.31652f,0.32491f,-0.61336f,-0.27349f,0.11817f,0.02285f,-0.08776f,0.05697f,0.20143f,-0.12622f,0.14450f,-0.12914f,-0.02319f,-0.03614f,-0.07533f,-0.24657f,0.07237f,0.00390f,0.10261f,0.01330f,-0.05485f,0.05681f,-0.04849f,-0.01452f,-0.09273f,0.01449f,-0.00188f,0.31269f,0.15243f,-0.26664f,-0.08157f,-0.24514f,-0.14098f,0.22725f,-0.01214f,0.43569f,-0.08626f,0.07634f,0.09854f,-0.10500f,-0.01385f,-0.08929f,-0.02068f,0.43456f,0.17109f,-0.09025f,-0.31752f,0.10764f,0.08028f,0.00632f,0.15699f,-0.19175f,0.04248f,-0.30025f,-0.04270f,0.04675f,-0.12759f,-0.63017f,-0.06895f,-0.05576f,-0.29074f,-0.17219f,-0.22717f,0.39168f,-0.00335f,-0.14242f,0.06093f,0.35487f,0.18891f,-0.03751f,0.18008f,-0.25951f,-0.25286f,-0.45321f,0.13432f,-0.30973f,-0.08836f,-1.19473f,0.19026f,-0.19613f,0.28353f,-0.24057f,-0.14445f,0.27841f,-0.15654f,0.06063f,0.09743f,0.01865f,-0.65649f,0.01179f,0.12351f,0.16000f,0.15388f,-0.43109f,0.31801f,0.04602f,-0.59161f,0.56115f,0.25553f,-0.32641f,-0.15795f,-0.11114f,-0.10763f,-0.12475f,-0.37899f,-0.24230f,-0.05378f,-0.18477f,0.21261f,-0.96427f,-0.00471f,-0.19411f,-0.20807f,-0.06838f,0.19497f,0.44565f,-0.00496f,0.08218f,-0.18819f,0.28914f,-0.25476f,0.54371f,0.09706f,0.10769f,-0.42818f,-0.02503f,0.21087f,0.02996f,0.27678f,0.19343f,0.06407f,-0.16733f,-0.15891f,-0.07077f,0.14262f,-0.02044f,-0.34653f,-0.30274f,0.07650f,0.21947f,0.12036f,0.23003f,-0.16827f,-0.28996f,0.36555f,0.00094f,-0.13314f,-0.70874f,0.12629f,-0.37490f,-0.05533f,0.32677f,0.36212f,0.09427f,0.26458f,-0.07017f,-0.32043f,0.19088f,-0.27691f,-0.03503f,0.40095f,0.15691f,-0.09514f,0.06614f,-0.15449f,0.42565f,0.21714f,-0.16362f,-0.17962f,-0.02815f,0.02267f,-0.24754f,-0.07612f,-0.15637f,0.14993f,-0.00471f,-0.19705f,0.02773f,0.30102f,0.00483f,-0.03862f,-0.11461f,-0.23283f,-0.30915f,-0.06273f,-0.19606f,-0.07363f,-0.16672f,-0.12303f,0.07404f,-0.18150f,0.31819f,0.18687f,-0.02093f,0.00353f,0.37493f,0.05361f,-0.06372f,0.13142f,0.02796f,-0.33831f,-0.09355f,0.10568f,0.05048f,-0.00210f,-0.01700f,0.11199f,0.00599f,0.30583f,0.10280f,0.03506f,-0.13544f,-0.15298f,0.08266f,0.10509f,-0.00139f,-0.05136f,0.06574f,0.02069f,-0.18949f,-0.27486f,-0.07733f,0.35283f,0.20061f,0.09801f,-0.10559f,0.15623f,-0.31655f,0.25942f,-0.17439f,-0.01536f,0.06415f,-0.23188f,0.01958f,0.09749f,0.33296f,-0.06132f,-0.01334f,-0.19694f,0.00940f,-0.17386f,-0.07373f,-0.04274f,-0.01496f,0.00905f,0.17069f,-0.00435f,-0.13650f,-0.14080f,0.05104f,0.07107f,-0.08087f,-0.41053f,-0.03079f,-0.11093f,-0.01140f,-0.11884f,0.17833f,-0.20518f,0.06895f,0.03251f,-0.06999f,0.12899f,0.38069f,0.06178f,0.22316f,0.02116f,0.50400f,-0.12451f,0.83218f,-0.01614f,-0.03842f,0.02211f,0.17756f,-0.76452f,-0.48197f,0.20194f,-0.06869f,-0.05515f,-0.13094f,0.81289f,0.26975f,-0.15788f,-0.37909f,0.21987f,-0.10094f,0.05328f,0.42039f,-0.03337f,-0.40157f,-0.16778f,-0.32598f,0.30881f,-0.04571f,0.11935f,0.18136f,-0.18116f,0.55302f,-0.10395f,0.30098f,-0.03263f,0.04579f,0.14051f,0.68082f,-0.06765f,0.07238f,-0.03696f,-0.16794f,0.31040f,-0.28397f,-0.13466f,0.33771f,-0.07370f,-0.10406f,0.04547f,0.17954f,0.13672f,-0.51052f,0.06727f,0.09200f,0.09368f,0.00226f,0.18059f,-0.36641f,-0.28860f,0.07909f,0.44733f,0.03973f,-0.31493f,-0.61052f,0.09486f,-0.25769f,0.01233f,-0.07965f,0.02574f,-0.15089f,0.36159f,-0.04383f,-0.03767f,0.01590f,-0.16990f,-0.09849f,0.08631f,-0.10159f,-0.12234f,-0.12475f,-0.24551f,-0.02382f,-0.38832f,0.09016f,-0.13636f,0.00057f,0.11061f,-0.03547f,-0.15012f,0.13156f,-0.02235f,0.17163f,0.00456f,0.20891f,-0.57520f,-0.54913f,0.03448f,0.09842f,0.38107f,-0.04586f,-0.15200f,0.22480f,0.09236f,0.08232f,0.07501f,-0.53616f,0.19341f,-0.19520f,-0.21799f,0.07409f,0.23057f,0.12027f,-0.09918f,-0.27821f,0.00555f,0.62437f,0.06802f,0.07294f,-0.34679f,0.27243f,-0.03205f,0.11343f,-0.19906f,-0.70223f,0.24685f,0.20666f,0.33189f,0.19616f,-0.07748f,-0.03849f,0.29362f,-0.19212f,-0.07783f,-0.15274f,-0.02203f,0.34987f,-0.30906f,0.11770f,0.16456f,-0.28745f,0.06164f,0.07428f,-0.02705f,0.19073f,-0.03960f,0.04540f,-0.15435f,-0.17461f,0.05954f,-0.21854f,0.06757f,-0.12982f,0.19687f,-0.40145f,-0.19229f,0.26700f,-0.43600f,0.00544f,-0.33925f,-0.43836f,0.19564f,0.14559f,-0.31903f,-0.00835f,-0.23413f,-0.34056f,0.02627f,-0.32004f,-0.03861f,-0.08825f,0.27952f,-0.27920f,-0.21561f,-0.05101f,0.08202f,0.32445f,0.26059f,-0.05810f,0.26994f,0.06057f,-0.04288f,-0.10748f,-0.11197f,-0.07573f,0.20227f,-0.11110f,-0.02053f,0.16906f,0.25709f,-0.09725f,-0.01099f,0.49415f,0.07910f,0.10043f,0.49628f,0.29004f,0.07032f,-0.42977f,-0.08728f,-0.04235f,0.27715f,0.25228f,-0.13812f,0.43273f,0.07234f,0.48572f,0.69808f,0.06782f,-0.02992f,-0.01580f,0.10946f,0.12653f,-0.27499f,0.21087f,0.26708f,-0.17321f,0.03629f,-0.31843f,0.19346f,0.86028f,-0.34736f,-0.27933f,-0.35803f,-0.04668f,0.02150f,0.12155f,-0.23802f,-0.01251f,0.20189f,0.04591f,0.07278f,0.05263f,-0.02423f,-0.04260f,0.35172f,0.06480f,0.02809f,0.05688f,-0.03548f,-0.14109f,-0.01550f,-0.05299f,-0.14264f,0.04763f,-0.08856f,-0.14634f,0.14274f,0.22480f,0.00517f,-0.07147f,0.27430f,0.12752f,-0.03364f,-0.00842f,-0.04423f,0.12353f,-0.34090f,0.15602f,-0.08726f,-0.56305f,0.00169f,0.26196f,0.29521f,0.01732f,-0.25133f,0.01006f,-0.47656f,0.00219f,0.18373f,-0.65232f,-0.04745f,-0.12202f,-0.08472f,0.08292f,0.05483f,0.05965f,-0.18924f,-0.23396f,-0.44913f,0.14613f,-0.15618f,-0.10600f,-0.06479f,0.22561f,-0.00226f,0.21458f,-0.30305f,-0.28192f,-0.12878f,0.22006f,-0.04346f,-0.12175f,0.05308f,-0.17444f,0.08108f,0.04861f,-0.11038f,0.00397f,-0.22313f,0.17543f,0.54811f,0.11726f,0.05806f,-0.61233f,-0.10799f,0.17661f,-0.05699f,-0.85539f,0.00434f,-0.21177f,0.11427f,0.19272f,-0.44619f,0.09177f,0.02213f,-0.01377f,0.00640f,0.29259f,-0.18655f,-0.50341f,0.04559f,0.03238f,-0.09306f,-0.24307f,-0.10043f,-0.06529f,-0.02159f,-0.23287f,-0.01798f,0.22530f,-0.49851f,-0.48269f,0.25926f,0.04780f,0.20420f,-0.04348f,-0.48656f,-0.41909f,-0.04754f,-0.60211f,0.02528f,0.03839f,-0.36673f,0.02134f,0.26877f,-0.47568f,0.02961f,-0.03829f,0.15636f,0.02860f,-0.38642f,-0.01520f,-0.11256f,-0.08109f,0.09611f,0.06802f,-0.06102f,0.34871f,0.24325f,-0.02615f,-0.10202f,0.02134f,0.07486f,-0.13143f,0.14247f,-0.10826f,0.01595f,-0.06624f,-0.43779f,-0.08389f,0.06934f,0.04635f,0.12856f,0.02786f,-0.07638f,-0.15741f,0.15653f,0.23512f,-0.13173f,-0.29654f,-0.30189f,-0.00644f,-0.29243f,0.02467f,-0.05869f,-0.01769f,0.17505f,-0.04096f,-0.13387f,-0.23855f,-0.03563f,0.25791f,0.21069f,0.10733f,-0.37951f,0.00965f,0.33998f,0.30071f,-0.02597f,0.16876f,0.44261f,-0.31190f,-0.23034f,-0.17060f,0.01495f,0.41459f,0.13336f,0.06501f,-0.05378f,0.04796f,0.47284f,0.02805f,0.21630f,0.18434f,0.14269f,-0.19560f,0.16092f,-0.19584f,0.20982f,-0.19174f,0.33651f,-0.09469f,0.04288f,0.11000f,0.07571f,-0.18882f,0.13868f,0.37031f,-0.15717f,0.30858f,0.20547f,-0.18626f,0.07915f,0.35181f,-0.02365f,0.13196f,-0.08720f,-0.00947f,-0.03493f,-0.25817f,0.21549f,0.11603f,-0.00324f,0.00426f,0.12699f,-0.12589f,0.48868f,0.23629f,-0.12276f,-0.25327f,-0.01095f,-0.14399f,-0.18267f,0.07125f,-0.06461f,0.04748f,-0.28421f,0.12797f,0.00174f,0.05143f,-0.11612f,-0.02233f,0.16159f,0.10566f,-0.24331f,0.05338f,-0.35134f,-0.04864f,-0.02872f,-0.15896f,0.13682f,0.18563f,0.36308f,0.10670f,-0.13316f,0.07693f,0.13564f,0.30144f,-0.27639f,-0.47038f,-0.05322f,0.14357f,-0.06126f,0.09517f,-0.16392f,-0.26011f,-0.33072f,0.18687f,0.05800f,0.05664f,-0.34131f,0.07337f,-0.69640f,0.14257f,-0.07711f,-0.19325f,0.08883f,-0.14574f,-0.66814f,0.03097f,-0.71607f,0.36123f,0.11556f,-0.27001f,-0.22878f,-0.19065f,0.01648f,0.11652f,0.23600f,-0.23242f,-0.09282f,0.16668f,-0.09312f,0.14459f,-0.48761f,-0.15875f,0.25907f,-0.48069f,0.25408f,0.14210f,0.46297f,0.16078f,-0.45111f,-0.30240f,-0.33318f,0.42925f,-0.32475f,-0.06665f,0.35336f,0.21650f,-0.26938f,-0.20639f,-0.43650f,-0.10241f,0.10661f,-0.03218f,-0.25025f,0.11022f,0.30086f,-0.35159f,-0.13517f,0.12840f,-0.08246f,0.01245f,0.27372f,-0.00665f,-0.66578f,-0.16170f,-0.06542f,-0.13745f,0.13713f,0.08587f,0.13707f,0.32678f,-0.14220f,0.25983f,0.17840f,-0.07935f,-0.07971f,-0.06400f,0.11277f,0.19821f,0.29332f,0.33739f,-0.24977f,0.14567f,-0.06946f,-0.11467f,0.04699f,-0.07733f,0.07729f,-0.29225f,0.38662f,0.06775f,-0.17708f,0.00074f,0.37296f,-0.01112f,-0.17339f,0.08297f,0.14279f,-0.04792f,0.14364f,0.26981f,0.06675f,0.07742f,-0.13760f,-0.17891f,-0.06704f,0.20914f,0.11989f,0.03181f,-0.10224f,-0.02743f,0.07197f,0.17010f,0.04731f,0.05657f,-0.34661f,0.01454f,-0.21884f,-0.13096f,0.14069f,0.20983f,-0.14757f,0.07693f,0.37906f,0.29572f,-0.05512f,-0.09064f,-0.01873f,0.09043f,-0.12372f,-0.02118f,-0.11062f,-0.04550f,0.02765f,0.10377f,0.11487f,-0.49877f,-0.03844f,-0.01327f,-0.19465f,0.00973f,0.08467f,-0.03867f,0.17678f,-0.06869f,-0.00349f,0.12647f,0.07961f,0.08075f,-0.16817f,0.01768f,0.26450f,0.18214f,-0.01686f,-0.19667f,-0.01881f,0.04316f,-0.36591f,-0.11684f,-0.07131f,-0.05679f,0.12990f,0.03159f,-0.08713f,0.07975f,0.06150f,-0.24306f,0.16185f,-0.01093f,0.00962f,0.02520f,0.15528f,0.00150f,0.30108f,0.04472f,0.00558f,-0.09740f,-0.02392f,-0.09141f,0.09678f,0.14403f,-0.12674f,-0.15096f,0.03910f,0.23522f,-0.00563f,-0.03698f,0.14038f,-0.28865f,-0.10841f,0.11424f,0.09118f,0.10882f,0.16011f,-0.18055f,-0.08766f,-0.17988f,-0.17512f,0.16173f,0.18827f,-0.35222f,0.98050f,-0.46854f,-0.23246f,-0.28953f,-0.15869f,-0.08400f,0.64094f,-0.07456f,0.40423f,0.10822f,0.05720f,0.17222f,0.15069f,0.34705f,-0.45486f,0.12548f,0.08031f};
static constexpr float bias[]={0.05095f,0.01910f,-0.06423f,0.02944f,-0.01084f,0.01099f,0.01529f,0.00516f,0.03182f,0.05360f,0.03208f,-0.07321f,-0.01410f,-0.00830f,-0.04325f,0.06754f,0.05041f,0.02933f,-0.04599f,0.00887f,-0.08006f,-0.10269f,-0.09423f,-0.00551f,0.03170f,0.01798f,-0.01413f,-0.00185f,0.04322f,-0.02947f,-0.00815f,0.03646f};
static constexpr float U[]={0.23048f,0.89085f,0.63633f,-0.09633f,0.39721f,0.41891f,0.93395f,-0.05001f,-0.52383f,-0.12011f,0.05334f,0.08571f,0.33041f,0.28189f,0.37066f,-0.91851f,-0.38290f,0.53975f,-0.20305f,0.19033f,0.19721f,-0.23297f,0.22124f,-0.24862f,0.03103f,0.21934f,-0.12363f,0.12533f,-0.44256f,0.06988f,-0.24039f,0.11078f};
static constexpr float base[]={-0.06613f};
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
static constexpr float W[]={-0.28436f,-0.22083f,-0.11159f,-0.03420f,-0.46705f,0.19977f,-0.33967f,0.28108f,-0.39138f,0.03779f,0.07002f,0.13784f,0.24706f,-0.35574f,-0.17865f,-0.71766f,0.24540f,-0.41169f,0.24814f,-0.17633f,0.35093f,-0.66155f,0.14845f,-0.23996f,0.06684f,0.02708f,0.18327f,0.16500f,-0.35820f,-0.14768f,-0.37953f,0.11914f,-0.01901f,-0.25678f,-0.11237f,-0.28286f,0.24796f,-0.31546f,-0.12640f,-0.00527f,-0.17623f,-0.09327f,0.21366f,0.33219f,-0.13763f,-0.31202f,-0.04128f,-0.08699f,0.07562f,0.07022f,0.21015f,-0.09905f,-0.07046f,-0.30473f,-0.04915f,-0.13427f,0.05211f,0.13503f,-0.06877f,0.10600f,0.02463f,0.03316f,0.10995f,-0.15882f,-0.15605f,0.21183f,0.15332f,0.26812f,-0.32919f,0.33808f,0.14530f,0.39283f,-0.12027f,0.03863f,0.07430f,-0.23667f,0.18099f,-0.40496f,0.31703f,0.02316f,-0.54116f,-0.34257f,0.25613f,-0.00119f,-0.34746f,0.24209f,-0.19500f,0.31410f,-0.07583f,0.22015f,0.35070f,-0.30150f,0.05502f,0.08179f,-0.22813f,-0.30670f,0.25700f,0.11313f,0.00347f,-0.13596f,0.01072f,-0.22581f,-0.10891f,-0.21780f,-0.07982f,0.14172f,-0.22030f,0.11016f,-0.18730f,0.12241f,-0.28117f,-0.28834f,0.20449f,0.13744f,-0.05435f,0.15135f,-0.14861f,-0.15662f,0.14868f,-0.41138f,0.30172f,0.12600f,0.00099f,0.09508f,-0.19786f,-0.01182f,0.23590f,0.50123f,-0.25737f,-0.18176f,0.35648f,0.42493f,-0.29916f,0.35218f,-0.06645f,-0.06318f,-0.17150f,0.15011f,0.02165f,-0.15447f,0.37932f,0.15149f,-0.15331f,0.24778f,-0.26726f,0.07573f,-0.25759f,-0.10434f,0.30051f,0.03365f,-0.25286f,-0.11401f,-0.05628f,0.16815f,0.38556f,-0.10408f,0.25422f,-0.00905f,0.32101f,-0.06555f,-0.11030f,-0.45711f,-0.35909f,-0.05828f,-0.18753f,-0.08279f,-0.03156f,0.03649f,0.14649f,0.51773f,-0.13956f,0.15376f,-0.07844f,-0.22106f,-0.28813f,-0.27342f,-0.09705f,-0.23448f,-0.12134f,0.09104f,0.29451f,-0.06733f,-0.15840f,0.42423f,-0.01131f,0.46473f,0.20884f,-0.18995f,0.04991f,0.31244f,-0.06888f,-0.09718f,0.15296f,-0.04664f,-0.33921f,0.05356f,0.12855f,0.25590f,0.17560f,0.23991f,-0.29372f,0.09867f,0.20196f,0.41523f,-0.25050f,-0.31012f,-0.17931f,0.17994f,-0.15827f,-0.05046f,0.20992f,0.09995f,0.06900f,0.09788f,-0.10648f,-0.11228f,-0.10910f,0.11919f,0.19928f,0.39541f,-0.11418f,0.02376f,0.15838f,0.03258f,-0.21263f,-0.35515f,-0.68572f,-0.03950f,-0.20287f,0.03801f,-0.12770f,0.24049f,0.62383f,0.34062f,-0.17362f,-0.34821f,-0.25617f,-0.04654f,0.08668f,0.24598f,0.09530f,-0.25812f,-0.53564f,0.24543f,-0.76228f,0.86410f,0.06147f,0.02011f,-0.23558f,0.10133f,0.13251f,0.17029f,0.32286f,0.05929f,-0.11113f,-0.21888f,0.18230f,-0.84851f,-0.36346f,0.06378f,-0.60384f,0.01165f,0.19113f,0.15157f,-0.38645f,0.27709f,0.03041f,0.10406f,-0.01304f,-0.10426f,0.18213f,0.07835f,-0.25564f,0.03874f,-0.12106f,-0.00476f,0.13453f,0.21906f,-0.20449f,-0.07517f,-0.38550f,-0.13656f,-0.15658f,0.14987f,-0.24683f,0.00240f,0.00934f,0.06634f,0.19612f,-0.51150f,-0.14504f,-0.29929f,0.14494f,0.12301f,0.38234f,-0.07270f,-0.20452f,-0.28585f,-0.21510f,-0.25684f,-0.14401f,0.00175f,0.08965f,-0.30315f,-0.09437f,-0.01839f,0.04110f,-0.12002f,-0.26211f,-0.43597f,0.16044f,0.04581f,0.02188f,-0.20755f,0.13170f,0.06917f,0.05348f,0.30407f,-0.10457f,-0.05240f,0.17977f,-0.17702f,0.12707f,0.11952f,-0.05533f,-0.06105f,0.42074f,-0.10663f,-0.35405f,-0.29299f,0.30124f,-0.27128f,-0.18859f,-0.03784f,-0.03392f,0.05021f,0.11486f,0.33368f,-0.25136f,-0.21093f,0.02852f,0.42927f,0.18375f,-0.06131f,0.03402f,0.57970f,-0.18340f,0.33851f,-0.10902f,0.24937f,0.13089f,-0.20564f,-0.09059f,0.01333f,0.04829f,-0.38410f,0.02360f,-0.13322f,0.13075f,0.02166f,-0.15319f,-0.28861f,0.30102f,0.21416f,0.02459f,0.08273f,-0.40023f,-0.08781f,0.08968f,-0.12055f,-0.13343f,-0.14574f,-0.15816f,0.13733f,0.07913f,0.19395f,0.35623f,-0.15876f,-0.20754f,-0.25033f,0.02796f,-0.11614f,0.17103f,0.03946f,0.14787f,0.15576f,0.27233f,-0.13357f,0.11557f,0.02740f,0.22510f,-0.02092f,0.05350f,-0.04531f,-0.20998f,-0.05856f,-0.25449f,0.05340f,-0.07411f,0.15067f,-0.00985f,0.12729f,-0.04221f,0.18852f,0.16471f,0.11677f,-0.17842f,0.14138f,-0.03248f,-0.06906f,-0.03343f,0.26423f,-0.12463f,-0.07855f,-0.10692f,0.02825f,0.08371f,-0.04758f,-0.21522f,0.15149f,-0.20084f,0.00690f,-0.24381f,0.11449f,0.31651f,-0.06381f,-0.16289f,0.28216f,-0.28986f,-0.59396f,-0.08473f,-0.04929f,0.05656f,-0.10521f,0.15092f,0.04299f,0.12192f,0.11580f,0.42611f,0.30589f,0.12486f,0.31959f,0.29182f,-0.41671f,-0.19106f,0.17915f,0.06422f,-0.12268f,-0.00089f,0.20942f,-0.05989f,0.11834f,-0.10253f,-0.01121f,0.00105f,-0.10573f,-0.23755f,0.08340f,-0.01444f,0.04661f,0.08286f,-0.06515f,0.10653f,-0.05768f,0.01351f,-0.03810f,0.17836f,0.00383f,0.29484f,0.08197f,-0.34611f,-0.02664f,-0.24919f,-0.03960f,0.22354f,-0.04033f,0.37374f,-0.04652f,0.13414f,0.09325f,-0.17488f,-0.00773f,-0.03343f,-0.03214f,0.38628f,0.10904f,-0.21846f,-0.23823f,0.15142f,0.12126f,-0.04284f,0.10944f,-0.16494f,0.10385f,-0.20759f,0.00583f,0.12383f,-0.28472f,-0.73698f,-0.09421f,-0.03566f,-0.17976f,-0.11007f,-0.03853f,0.33240f,-0.08565f,-0.11646f,-0.07733f,0.36073f,0.16815f,-0.04861f,0.19132f,-0.41552f,-0.18656f,-0.35536f,0.04440f,-0.35851f,-0.04065f,-1.17216f,0.13261f,-0.08487f,0.21360f,-0.12025f,-0.11377f,0.35027f,-0.12918f,0.05077f,0.09913f,-0.05849f,-0.62757f,0.04705f,0.12219f,0.31091f,0.17346f,-0.32213f,0.26684f,0.08827f,-0.47653f,0.49898f,0.19175f,-0.32012f,-0.05902f,-0.12113f,-0.14594f,-0.09546f,-0.39171f,-0.29544f,-0.04772f,-0.18781f,0.19093f,-0.89062f,0.03617f,-0.11117f,-0.18122f,-0.10263f,0.17680f,0.40623f,-0.02043f,0.07346f,-0.13954f,0.28137f,-0.25377f,0.49349f,0.04493f,0.06086f,-0.43400f,0.07146f,0.17638f,-0.00861f,0.22391f,0.24679f,0.10264f,-0.13459f,-0.20380f,-0.04055f,0.12008f,0.12952f,-0.34077f,-0.30234f,-0.03106f,0.05019f,0.09892f,0.12021f,-0.26340f,-0.10023f,0.26188f,0.03094f,-0.05593f,-0.45280f,0.02299f,-0.40003f,-0.16855f,0.21029f,0.30168f,0.06535f,0.14540f,-0.02195f,-0.37363f,0.11201f,-0.38816f,0.03589f,0.33751f,0.04416f,0.05164f,0.00631f,-0.07056f,0.43968f,0.29074f,-0.16644f,-0.17016f,0.00278f,0.04617f,-0.17635f,-0.07092f,-0.14727f,0.16141f,-0.00603f,-0.20552f,0.06846f,0.31728f,0.00419f,-0.00606f,-0.11592f,-0.24498f,-0.32559f,-0.04548f,-0.18658f,-0.06616f,-0.14609f,-0.12214f,0.07200f,-0.17684f,0.32783f,0.18503f,-0.00258f,0.01163f,0.39048f,0.07152f,-0.11022f,0.13675f,0.02422f,-0.36711f,-0.13051f,0.14095f,0.06610f,-0.02055f,0.01290f,0.12624f,-0.00985f,0.28465f,0.13601f,0.06627f,-0.17220f,-0.16849f,-0.02819f,0.10011f,0.00101f,-0.01536f,0.04920f,0.04266f,-0.15547f,-0.18091f,-0.00456f,0.35313f,0.21347f,0.11911f,-0.07367f,0.12950f,-0.22297f,0.28516f,-0.15376f,-0.03484f,0.02747f,-0.22581f,0.02759f,0.07518f,0.31307f,-0.11606f,0.01373f,-0.12723f,-0.08868f,-0.12638f,-0.11876f,-0.03359f,0.03743f,-0.08304f,0.25493f,0.02093f,-0.06634f,-0.08204f,0.03326f,0.06892f,-0.07964f,-0.42459f,-0.08812f,-0.06982f,-0.07472f,-0.11976f,0.13625f,-0.06906f,-0.00663f,-0.00243f,-0.01612f,0.15401f,0.41347f,0.05238f,0.31859f,0.01141f,0.52953f,-0.22408f,0.82514f,-0.06650f,-0.12896f,0.00009f,0.23402f,-0.77546f,-0.56297f,0.33464f,0.03182f,-0.04504f,-0.14447f,0.82861f,0.26015f,-0.00623f,-0.47142f,0.14301f,-0.07713f,0.02474f,0.49032f,0.01580f,-0.44852f,-0.10520f,-0.25232f,0.33882f,-0.05752f,0.12049f,0.08240f,-0.23684f,0.52465f,-0.03721f,0.31947f,0.05849f,0.17360f,0.11668f,0.61254f,-0.06675f,0.14589f,-0.03341f,-0.12684f,0.28488f,-0.33339f,-0.26042f,0.16777f,-0.10506f,-0.17998f,0.06054f,0.26441f,0.00827f,-0.45216f,0.05282f,0.04984f,0.11143f,0.01634f,0.21293f,-0.42620f,-0.32622f,0.15617f,0.33864f,-0.00050f,-0.27561f,-0.46257f,0.14777f,-0.29565f,0.10744f,-0.17201f,0.02903f,-0.15915f,0.34437f,-0.02084f,0.01027f,0.19502f,-0.22866f,-0.07399f,0.16977f,-0.06376f,-0.18769f,-0.09214f,-0.20222f,0.12187f,-0.39936f,0.35190f,-0.13263f,0.03287f,0.01321f,0.02960f,-0.19417f,0.03215f,0.05175f,0.28434f,-0.09346f,0.20977f,-0.53845f,-0.34706f,0.00316f,0.20317f,0.30180f,-0.10334f,-0.09000f,0.08845f,0.10867f,0.09917f,0.06623f,-0.57064f,0.13178f,-0.23627f,-0.23518f,0.03278f,0.24190f,0.03009f,-0.08630f,-0.25132f,-0.02498f,0.56859f,0.03052f,0.10577f,-0.22841f,0.20252f,0.03881f,0.26010f,-0.19196f,-0.62286f,0.23234f,0.21208f,0.33171f,0.21612f,-0.13543f,-0.10559f,0.28384f,-0.12909f,-0.05384f,-0.23133f,-0.07581f,0.37487f,-0.27558f,0.19762f,0.08388f,-0.21902f,0.03676f,0.03202f,-0.09094f,0.15724f,-0.03792f,0.02998f,-0.27779f,-0.09993f,0.00342f,-0.18562f,0.08619f,-0.18897f,0.27853f,-0.31299f,-0.16967f,0.20777f,-0.41331f,-0.00411f,-0.27197f,-0.53786f,0.20272f,0.21588f,-0.30585f,-0.04275f,-0.12507f,-0.37115f,0.08547f,-0.38546f,-0.06851f,-0.07293f,0.21929f,-0.31080f,-0.45833f,-0.06534f,0.10199f,0.37606f,0.20791f,-0.09392f,0.23437f,0.06714f,-0.02179f,-0.12112f,-0.10691f,-0.10418f,0.18923f,-0.07822f,-0.07729f,0.08059f,0.20291f,0.01323f,-0.10195f,0.44877f,-0.04184f,0.04681f,0.54296f,0.44330f,-0.01576f,-0.35305f,-0.18572f,0.02170f,0.26853f,0.32942f,-0.10555f,0.61087f,0.05381f,0.41194f,0.66824f,0.11209f,-0.10476f,-0.04186f,-0.02184f,0.06620f,-0.20978f,0.24341f,0.29835f,-0.20197f,0.17936f,-0.35471f,0.21521f,0.88162f,-0.07151f,-0.21655f,-0.33393f,-0.02283f,0.03217f,0.08524f,-0.20217f,-0.02277f,0.20871f,0.04432f,0.08599f,0.05954f,-0.02704f,-0.07394f,0.39371f,0.08055f,0.00433f,0.07675f,-0.11118f,-0.14528f,-0.01095f,-0.03586f,-0.06694f,0.09260f,-0.06850f,-0.14345f,0.08517f,0.27677f,-0.01924f,-0.09841f,0.27203f,0.11971f,-0.03522f,-0.15457f,-0.08732f,0.01994f,-0.28470f,0.13603f,-0.17527f,-0.51440f,0.03877f,0.46786f,0.31389f,0.04970f,-0.24243f,-0.06279f,-0.35748f,0.03972f,0.13811f,-0.61147f,-0.00800f,-0.08441f,-0.04039f,0.13558f,0.09897f,-0.10162f,-0.04417f,-0.29912f,-0.24681f,0.06182f,-0.17960f,-0.16637f,-0.06260f,0.25271f,-0.00687f,0.09272f,-0.33623f,-0.24924f,-0.05282f,0.08461f,-0.13210f,-0.09485f,0.11751f,-0.12179f,0.07754f,0.00294f,-0.10683f,-0.00220f,-0.22079f,-0.00473f,0.50801f,0.14924f,0.05234f,-0.38886f,-0.12576f,0.16211f,-0.02026f,-0.85539f,0.07117f,-0.33977f,0.08913f,0.22602f,-0.40448f,0.10740f,-0.04445f,-0.22120f,0.00426f,0.20322f,-0.18655f,-0.38225f,0.06419f,0.02344f,-0.05911f,-0.06868f,-0.08385f,0.03934f,-0.01685f,-0.22857f,-0.01667f,0.19936f,-0.48192f,-0.18351f,0.18639f,-0.05225f,0.12185f,-0.23749f,-0.27981f,-0.18500f,-0.09810f,-0.44916f,-0.04544f,0.06394f,-0.08093f,0.07293f,0.15678f,-0.67623f,0.02650f,-0.08687f,0.15661f,0.03116f,-0.30995f,-0.03576f,-0.10144f,-0.08248f,0.08409f,0.02967f,-0.06271f,0.36486f,0.23100f,-0.01643f,-0.10347f,-0.00245f,0.10322f,-0.05986f,0.10191f,-0.10841f,-0.00294f,-0.12899f,-0.43765f,-0.06581f,0.03018f,0.10310f,0.12138f,0.04713f,-0.09189f,-0.14509f,0.15839f,0.22804f,-0.12612f,-0.25833f,-0.32107f,0.03641f,-0.26088f,0.08475f,-0.11767f,-0.01843f,0.20544f,0.04814f,-0.04575f,-0.28667f,0.02685f,0.19147f,0.17939f,0.13593f,-0.27463f,0.05308f,0.23196f,0.31864f,-0.09801f,0.20034f,0.36913f,-0.23746f,-0.36275f,-0.14740f,0.00621f,0.37917f,0.06520f,0.11010f,0.03738f,0.03290f,0.43277f,0.04726f,0.20426f,0.17839f,0.16903f,-0.05479f,0.15133f,-0.11729f,0.25220f,-0.19798f,0.31194f,-0.01121f,0.06508f,0.19134f,0.10211f,-0.16102f,0.03135f,0.30482f,-0.09065f,0.29387f,0.19287f,-0.16903f,0.11888f,0.33166f,0.13916f,-0.05869f,-0.05821f,0.01260f,0.08811f,-0.29357f,0.15685f,0.18983f,0.07050f,-0.00306f,0.14921f,-0.05979f,0.31143f,0.20731f,-0.07690f,-0.17840f,-0.00984f,-0.20099f,-0.12836f,0.03649f,-0.05512f,0.08648f,-0.24014f,0.14654f,0.04554f,0.04629f,-0.06492f,-0.04728f,0.24228f,0.17376f,-0.22250f,-0.02421f,-0.29250f,-0.00621f,0.07884f,-0.15126f,0.16943f,0.21166f,0.29781f,0.03946f,-0.14481f,0.05904f,0.14167f,0.15929f,-0.34075f,-0.34900f,-0.02071f,0.10568f,-0.00129f,0.16445f,-0.08787f,-0.22252f,-0.27066f,0.13054f,0.04213f,0.02437f,-0.26966f,0.09912f,-0.65937f,0.18230f,-0.07079f,0.07127f,-0.00114f,-0.07732f,-0.56918f,-0.03915f,-0.65199f,0.28167f,0.12261f,-0.22095f,-0.27189f,-0.22277f,-0.03460f,0.00992f,0.19495f,-0.16033f,-0.11217f,0.12173f,-0.14981f,0.23350f,-0.50052f,-0.08646f,0.22759f,-0.36989f,0.21529f,0.17149f,0.48486f,0.14852f,-0.38580f,-0.24484f,-0.27500f,0.38457f,-0.29337f,-0.15123f,0.37067f,0.22475f,-0.33564f,-0.11106f,-0.51060f,-0.06919f,0.11911f,-0.04279f,-0.20268f,0.13432f,0.32515f,-0.34723f,-0.11829f,0.13981f,-0.03718f,-0.06778f,0.24814f,0.07564f,-0.64163f,-0.26316f,0.02524f,-0.05683f,0.20566f,-0.05501f,0.07888f,0.15927f,-0.14200f,0.04758f,0.05199f,0.00847f,0.00457f,-0.12197f,0.13975f,0.12143f,0.27719f,0.21988f,-0.04821f,0.07625f,-0.00179f,-0.04281f,0.11585f,0.02050f,0.02226f,-0.23142f,0.33072f,0.02778f,-0.17251f,0.01642f,0.41878f,-0.00182f,-0.18919f,0.07355f,0.18971f,-0.06046f,0.17138f,0.27663f,0.05154f,0.05282f,-0.12419f,-0.19701f,-0.03567f,0.22277f,0.09761f,0.04103f,-0.10687f,-0.04861f,0.14625f,0.17276f,0.05757f,0.04066f,-0.37810f,0.04997f,-0.26150f,-0.10810f,0.12677f,0.19644f,-0.18037f,0.10774f,0.21213f,0.30276f,-0.00842f,-0.06846f,-0.10067f,0.06200f,-0.09433f,-0.12073f,-0.10136f,-0.06403f,0.02151f,0.10213f,0.16128f,-0.44350f,-0.04770f,-0.04611f,-0.13638f,0.04948f,0.04750f,-0.07558f,0.08505f,0.03301f,0.01035f,0.11158f,0.02749f,0.13578f,-0.20683f,-0.01521f,0.26277f,0.19534f,-0.02248f,-0.15694f,-0.03131f,0.08688f,-0.40350f,-0.04287f,-0.12071f,-0.11895f,0.08567f,-0.03926f,-0.13438f,-0.01208f,0.09301f,-0.20703f,0.11372f,-0.05434f,0.06233f,0.07218f,0.05647f,0.01357f,0.30274f,0.04934f,0.02688f,-0.20251f,0.02132f,-0.04850f,0.11665f,0.04610f,-0.09532f,-0.11658f,0.12692f,0.30690f,0.02429f,-0.10876f,0.20307f,-0.18472f,-0.01742f,0.09671f,0.06927f,0.12194f,0.23492f,-0.21611f,-0.03853f,-0.13481f,-0.18751f,0.07197f,0.07725f,-0.39400f,1.01222f,-0.58417f,-0.18621f,-0.31450f,-0.14154f,-0.11926f,0.69102f,-0.05480f,0.37755f,0.07412f,0.06391f,0.21505f,0.13909f,0.42787f,-0.44888f,0.13425f,0.09183f};
static constexpr float bias[]={0.05601f,0.02150f,-0.04421f,0.04250f,0.01344f,0.02055f,0.00941f,0.03275f,0.03477f,0.06168f,0.04776f,-0.07005f,-0.02249f,0.00897f,-0.02830f,0.05893f,0.05283f,0.02453f,-0.03878f,0.00162f,-0.07661f,-0.06053f,-0.07390f,0.00991f,0.03282f,0.02385f,0.00947f,-0.01027f,0.05082f,-0.02805f,-0.01462f,0.02234f};
static constexpr float U[]={0.12690f,0.77238f,0.50551f,-0.11206f,0.40443f,0.46050f,0.74060f,-0.03396f,-0.50146f,-0.10353f,0.06668f,0.10545f,0.23241f,0.26757f,0.34845f,-0.76373f,-0.32534f,0.56512f,-0.18618f,0.13491f,0.20104f,-0.23319f,0.15121f,-0.23239f,0.05185f,0.13307f,-0.11913f,0.08316f,-0.42276f,0.10230f,-0.17033f,0.11120f};
static constexpr float base[]={-0.06015f};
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
0.20237f,0.41760f,0.57171f,-0.45826f,-0.32827f,-0.04855f,-0.27589f,0.76240f,
0.36938f,0.17664f,0.30583f,-0.06643f,-0.30763f,0.03003f,0.41042f,0.01808f,
0.03484f,0.02016f,-0.26266f,0.05593f,0.36198f,0.45655f,0.01679f,0.40047f,
0.33284f,-0.40995f,-0.19010f,0.30155f,0.60700f,-0.42312f,0.06034f,-0.11564f,
-0.72674f,0.59798f,-0.45002f,-0.08181f,0.18765f,-0.24555f,-0.00126f,0.18916f,
0.13846f,0.08713f,-0.17131f,-0.13582f,-0.06008f,0.53628f,0.00476f,0.33621f,
-0.18876f,0.17237f,0.11410f,-0.37408f,0.06600f,0.48443f,-0.01095f,-0.49319f,
-0.17987f,0.02842f,0.05550f,0.05860f,-0.26717f,0.17433f,-0.17679f,-0.28011f,
0.19148f,-0.37690f,-0.20474f,0.31002f,-0.28763f,0.16161f,0.05172f,0.19084f,
-0.19640f,-0.29202f,0.44477f,-0.15604f,-0.02722f,0.45561f,0.30129f,-0.36882f,
-0.21713f,0.61568f,0.10346f,-0.19505f,0.18167f,0.75522f,0.90182f,-0.32740f,
0.61003f,0.11731f,0.12077f,0.06550f,0.25400f,0.14838f,0.58397f,0.04694f,
0.55812f,0.05963f,0.16600f,-0.05166f,-0.27264f,0.20785f,-0.05909f,-0.38617f,
-0.45040f,-0.01908f,-0.05078f,-0.23548f,0.04449f,1.05249f,0.40980f,-0.46394f,
0.31477f,0.06064f,-0.39312f,-0.04849f,0.00090f,0.79078f,0.85934f,0.06565f,
0.37100f,-0.35315f,0.42319f,-0.16922f,-0.19945f,-0.01520f,-0.99876f,-0.03498f,
-0.02203f,0.07629f,0.00516f,-0.04378f,0.33282f,0.38903f,-0.04656f,-0.04258f,
0.01329f,-0.10001f,0.19203f,0.10807f,-0.00112f,-0.47048f,-0.42398f,0.51179f,
0.14043f,0.01110f,0.11218f,-0.46388f,-0.42865f,0.33434f,-0.23122f,-0.02905f,
0.22614f,-0.08439f,-0.02449f,-0.40480f,0.62200f,0.18947f,0.05758f,0.04857f,
-0.08309f,-0.04378f,-0.00906f,-0.22668f,0.04775f,-0.02756f,0.03914f,0.02029f,
-0.66240f,0.09266f,0.05803f,0.05608f,0.47491f,-0.09057f,0.02844f,-0.15476f,
-0.00742f,0.61278f,-0.32326f,-0.13182f,-0.48234f,-0.12070f,0.23336f,0.00226f,
0.26026f,-0.01860f,-0.14191f,0.29070f,-0.13483f,-0.28584f,-0.10829f,-0.02272f,
0.27593f,-0.12717f,0.14535f,0.18995f,0.59683f,0.11051f,-0.22449f,0.18386f,
-0.18108f,-0.58412f,0.34494f,0.44188f,-0.06640f,0.06304f,0.19839f,0.34130f,
-0.05484f,0.39446f,-0.12176f,-0.15908f,0.34265f,0.33606f,-0.14926f,-0.30213f,
-0.19284f,0.01786f,0.09873f,0.04014f,0.57046f,-0.11427f,-0.27315f,0.09521f,
0.77560f,-0.25700f,-0.24630f,-0.20919f,-0.57921f,-0.52403f,0.21324f,-0.22566f,
-0.04984f,-0.22757f,-0.29271f,0.18740f,0.29171f,0.22396f,0.13957f,-0.16336f,
-0.51910f,-0.18294f,0.48717f,0.47799f,0.60577f,0.69022f,0.05240f,-0.54948f,
0.34851f,-0.27424f,0.30557f,-0.36749f,0.08014f,-0.50269f,-1.17559f,-0.13018f,
0.05600f,-0.87880f,0.37464f,-0.64539f,-0.12475f,-0.49784f,0.29488f,0.80104f,
0.29207f,0.02542f,0.93660f,-1.03971f,-0.15715f,0.09953f,0.50841f,0.34399f,
0.29838f,-0.26596f,-0.63036f,0.06565f,-0.68524f,-0.44315f,-0.61370f,0.78492f,
-0.17755f,-0.12054f,0.84910f,-0.12747f,-0.11500f,-0.37386f,0.28304f,0.28282f,
-0.30240f,0.85813f,0.43949f,-0.01443f,-0.18074f,-0.08308f,-0.96544f,-0.51024f,
-0.77966f,-0.71578f,-0.27262f,-0.39254f,0.46829f,0.98235f,0.77490f,-0.85033f,
0.91639f,-0.89072f,0.48915f,1.50152f,-0.44037f,-0.74453f,-0.44385f,-1.22506f,
0.02994f,-0.52053f,0.47838f,1.23142f,-0.07628f,-0.00297f,-0.91617f,-0.91117f,
-0.32995f,-0.85067f,0.20408f,0.28288f,0.95028f,-0.21469f,0.02453f,1.95683f,
-0.27654f,0.24858f,0.14552f,0.19119f,0.08368f,-1.14926f,-1.73174f,-0.76412f,
-0.18330f,-0.23826f,0.02755f,0.29845f,-0.00272f,0.33119f,0.25912f,0.08158f,
-0.74632f,-0.51241f,0.69817f,0.19253f,-0.14174f,-0.00777f,0.16842f,-0.26688f,
0.29948f,0.14834f,0.33496f,0.16848f,-0.40927f,0.32282f,-0.93819f,0.17393f,
0.22672f,-0.64574f,0.61451f,0.19521f,0.21543f,0.61995f,0.17298f,0.28859f,
0.10294f,0.82300f,1.10541f,-0.29090f,-0.08889f,1.09903f,-0.12216f,-1.20903f,
0.45630f,-0.10720f,0.59797f,0.14842f,-0.30081f,0.39925f,0.29043f,-0.75904f,
0.60780f,-0.46609f,0.22796f,-0.94644f,0.26897f,-0.19404f,-0.01756f,0.07244f,
1.03299f,-0.16878f,-0.92107f,-0.68668f,0.40878f,-0.00381f,1.49670f,0.27451f,
-0.57422f,-0.30548f,-0.57983f,1.07242f,0.67660f,-1.20206f,0.49359f,0.68363f,
-0.31206f,1.23697f,0.01356f,0.21628f,-0.27533f,0.52892f,0.18500f,-0.25447f,
0.67470f,0.07534f,-0.21295f,-0.35962f,-0.23198f,0.04122f,-1.18247f,-0.36668f,
-0.37583f,0.39652f,0.43706f,0.45153f,-0.97119f,-0.51901f,0.50371f,-0.03511f,
-0.43278f,-0.14517f,-0.09225f,-0.00642f,0.07811f,-0.09414f,0.00290f,0.05223f,
-0.01623f,0.11450f,0.28024f,0.23308f,-0.26585f,-0.20210f,0.30158f,-0.02856f,
0.01391f,-0.30341f,0.21028f,0.33511f,0.15059f,0.06329f,0.19384f,-0.17693f,
0.05189f,-0.12415f,0.22514f,-0.32930f,-0.08110f,0.13874f,0.51896f,0.24400f,
0.04599f,-0.11260f,0.17438f,-0.10298f,0.08428f,-0.02087f,0.11009f,-0.18229f,
0.29218f,-0.14654f,0.20703f,0.58151f,0.27886f,0.01129f,-0.06053f,0.18729f,
-0.46313f,0.32683f,-0.00489f,-0.00699f,0.27849f,-0.98568f,0.17717f,0.81940f,
-0.32905f,-0.44818f,0.04230f,-0.27327f,-0.16394f,-0.12334f,1.27173f,0.02736f,
-0.42692f,0.57855f,0.51238f,0.79591f,-0.24287f,-0.34670f,-0.06830f,-1.65175f,
-0.03866f,0.88142f,-0.73020f,-0.25403f,-0.29761f,0.39203f,0.08585f,0.29465f,
-0.41648f,-0.76980f,-1.01681f,-0.04936f,0.30379f,-0.46496f,-0.37356f,0.17482f,
-0.90372f,-0.33874f,-0.90077f,0.32760f,0.48878f,0.75273f,-0.16952f,-0.19733f,
0.36541f,0.54058f,-0.05958f,0.26506f,0.07865f,-0.36840f,-0.58920f,0.04422f,
0.17410f,0.37213f,0.14084f,0.24471f,-1.09256f,-0.08034f,0.29134f,-0.04518f,
-0.26443f,-0.10488f,0.05495f,0.93231f,0.38315f,0.15361f,-0.23363f,-0.09647f,
0.34255f,-0.51300f,0.03337f,-0.10448f,-0.05251f,1.06975f,0.31541f,0.37840f,
-0.79211f,0.29746f,0.81512f,0.00966f,0.42362f,0.03846f,0.84421f,-1.26520f,
-0.28328f,-0.12459f,0.28191f,-0.18257f,0.19295f,0.21756f,0.56816f,-0.33899f,
-0.30487f,-0.19384f,-0.16291f,-0.30230f,0.23333f,-0.73462f,0.00692f,0.11760f,
-0.14806f,0.22433f,-0.06287f,0.31631f,0.30935f,-0.10503f,-0.26895f,-0.33318f,
-0.02903f,0.10530f,0.05819f,0.01386f,0.37858f,0.47710f,-0.15861f,-0.32516f,
-0.09942f,0.63287f,-0.00402f,0.29540f,-0.49468f,0.31091f,0.31859f,-0.21506f,
0.38760f,-0.43166f,-0.01155f,-0.01903f,0.94545f,0.02562f,-0.30413f,-0.22993f,
-0.52507f,-0.03528f,-0.13891f,-0.43736f,0.43601f,0.73874f,0.06059f,-0.02504f,
-0.17574f,-0.31299f,-0.12792f,-0.09312f,0.10137f,0.12039f,-0.13283f,0.14903f,
0.15602f,-0.08530f,0.19359f,-0.32029f,0.42724f,-0.14734f,-0.40179f,-0.49611f,
0.40148f,-0.28703f,-0.26010f,0.05293f,-0.35163f,0.18478f,0.15973f,-0.02008f,
-0.29063f,0.42685f,0.47190f,0.18007f,0.16948f,0.23799f,-0.04767f,0.10023f,
-0.17419f,0.43503f,0.53666f,0.17363f,-0.08572f,0.22698f,-0.13907f,0.18454f,
0.61119f,-0.08194f,0.15999f,0.16015f,-0.00029f,0.09617f,-0.17328f,0.03206f,
-0.44574f,0.01999f,-0.23627f,-0.06503f,-0.12336f,0.23700f,-0.22168f,-0.34255f,
0.10940f,1.12132f,0.33018f,0.08772f,-0.64968f,-0.15998f,-0.05301f,-0.20399f,
-0.21165f,-0.42735f,-0.58845f,-0.29242f,-0.19395f,0.16499f,0.40139f,-0.08986f,
0.07285f,0.46737f,0.33987f,0.28261f,0.07864f,0.07688f,0.00526f,0.33666f,
-0.10997f,0.03605f,0.47186f,-0.22095f,0.09461f,-0.02164f,0.69928f,0.07401f,
-0.27957f,-0.01060f,0.15367f,-0.34054f,-0.07031f,-0.21190f,0.22638f,-0.23164f,
0.19965f,0.12282f,0.35161f,0.09545f,0.47757f,-0.43652f,0.15409f,0.33549f,
-0.02478f,0.07461f,-0.08258f,0.05608f,0.27070f,0.26776f,0.16757f,0.22244f,
-0.19037f,-0.16284f,-0.06861f,-0.26972f,0.20509f,0.03504f,0.23837f,-0.15296f,
0.07765f,-0.60303f,0.24944f,-0.03030f,-0.30845f,-0.08698f,0.23061f,0.28626f,
0.81249f,-0.25013f,-0.07919f,0.10264f,0.32957f,-0.02564f,-0.02592f,0.02971f,
-0.47056f,-0.24560f,0.11796f,1.00288f,-0.00200f,0.15407f,0.53723f,0.86906f,
-0.16389f,0.27761f,0.30137f,0.12870f,0.04884f,-0.70845f,0.01531f,0.47262f,
0.06244f,-0.47941f,-0.25129f,-0.07376f,0.92674f,-0.27553f,0.03045f,-0.28150f,
-0.33965f,0.01791f,-0.10065f,-0.82545f,0.23372f,0.02479f,0.19814f,-1.53707f,
-0.87489f,0.00954f,0.02962f,0.05626f,-0.24046f,-0.15211f,0.19915f,0.16115f,
0.65932f,-0.17868f,0.01359f,-0.01963f,0.38409f,0.02967f,-0.18806f,0.25290f,
0.00138f,-0.18034f,-0.05776f,0.58770f,-0.33654f,0.47372f,-0.37931f,0.08605f,
-0.16012f,-0.29567f,-0.26520f,0.26615f,-0.64119f,0.12156f,1.07586f,0.36226f,
0.30622f,-0.44582f,-0.00707f,-0.16084f,-0.47824f,0.01234f,-0.01095f,-0.41783f,
-0.62687f,0.37019f,0.17314f,0.21362f,0.27375f,0.36573f,-0.20434f,0.88860f,
-0.13730f,0.23570f,-0.03256f,-0.01062f,-0.12678f,-0.49516f,-0.19658f,-0.27186f,
-0.26210f,0.48169f,0.10091f,0.53050f,0.36682f,0.23242f,-0.32661f,0.25371f,
-0.08718f,0.34590f,0.24605f,0.17358f,-1.73662f,0.89978f,-0.27950f,0.35312f,
0.34353f,1.21220f,1.05102f,0.42502f,0.22233f,0.13021f,-0.38911f,0.28863f,
0.00751f,-0.42688f,0.10059f,0.27212f,0.38562f,0.86092f,-0.22892f,0.44201f,
-0.02772f,0.34557f,0.10637f,0.11889f,0.14477f,0.22677f,-0.45495f,0.12176f,
0.08300f,-0.21382f,-0.89620f,0.13061f,0.38512f,-0.54252f,0.36905f,-0.54268f,
0.64812f,-0.23666f,-0.97681f,0.47239f,0.24723f,0.25145f,-0.17695f,-0.19224f,
0.09317f,0.67296f,-0.24538f,0.10491f,0.03099f,0.20490f,0.90684f,0.44229f,
-1.38337f,-1.64967f,-0.31326f,-1.56659f,-0.50901f,-0.10949f,-1.21786f,-1.29882f,
0.46455f,-0.01295f,-1.25638f,-0.78721f,-0.42986f,-0.27763f,-0.28069f,0.06350f,
0.83025f,-0.19618f,-1.55001f,-1.16665f,0.37723f,0.84090f,-0.27795f,0.21922f,
0.63722f,0.17235f,0.13066f,0.17887f,-0.19957f,-1.53536f,0.38176f,-0.26748f,
0.14079f,-0.60488f,-0.01814f,0.38692f,0.97729f,-0.15649f,-1.25922f,-0.02345f,
0.39609f,-2.33024f,0.85154f,-0.50438f,0.09588f,0.65222f,0.50763f,-0.95841f,
0.01223f,0.35833f,-0.11789f,0.16975f,-0.07259f,-0.24257f,0.13413f,-0.52587f,
0.24232f,0.75408f,-0.69329f,-0.31396f,-0.33466f,0.10518f,-0.11325f,-0.04898f,
-0.30093f,-0.26697f,-0.49635f,-0.14502f,-0.21151f,-0.35062f,-0.17120f,0.02829f,
-0.19788f,0.20526f,0.30177f,-0.14313f,-0.29080f,-0.28848f,-0.31486f,-0.22115f,
0.27270f,0.09823f,0.22723f,-0.32487f,0.01466f,0.38784f,-0.11335f,-0.11421f,
0.10988f,-0.35036f,-0.04879f,-0.23768f,0.08835f,-0.25289f,0.22696f,-0.40720f,
0.04110f,-0.60744f,-0.67085f,0.21221f,0.17810f,-0.02020f,-0.35121f,-0.02070f,
-0.20925f,0.24264f,-0.35505f,-0.18724f,0.30492f,-0.00917f,0.02337f,-0.14362f,
-0.17791f,-0.44496f,-0.19098f,-0.35859f,0.13390f,-0.07682f,-0.28391f,-0.26171f,
-0.29673f,-0.15725f,0.07135f,-0.07760f,-0.06510f,-0.33937f,-0.13763f,-0.10905f,
-0.03803f,-0.04498f,0.11661f,-0.09537f,0.36042f,-0.18169f,-0.17136f,0.17892f,
0.31214f,-0.11162f,0.40545f,-0.12967f,0.07840f,0.46284f,-0.16769f,-0.36236f,
0.56875f,-0.41893f,-0.14644f,0.42735f,0.03692f,0.64339f,-0.24286f,0.28505f,
-0.03543f,0.01370f,-0.40694f,-0.11296f,0.66089f,-0.16370f,0.42584f,0.01674f,
-0.12819f,0.50136f,-0.52819f,-0.65988f,-0.04515f,-0.00539f,-0.25873f,-0.48340f,
-0.19743f,0.60871f,0.00898f,0.32903f,0.27720f,-0.17790f,-0.33094f,-0.29817f,
0.28845f,0.02749f,-0.01724f,0.13401f,-0.08398f,-0.12032f,-0.46648f,-0.21061f,
-0.00006f,0.12808f,-0.00546f,-0.18933f,0.33881f,-0.05822f,0.22585f,-0.73124f,
-0.07519f,0.18169f,-0.45113f,-0.26821f,0.12294f,0.03025f,0.03150f,-0.12376f,
0.22612f,0.18816f,-0.10086f,-0.29957f,-0.27699f,-0.18718f,0.13648f,-0.04317f,
0.38262f,0.11245f,0.02347f,-0.37965f,-0.28176f,-0.10420f,-0.09577f,-0.21812f,
0.00459f,0.16600f,-0.14312f,0.13696f,0.09899f,-0.05657f,-0.48214f,-0.38790f,
0.38471f,0.00287f,-0.38531f,0.34946f,0.12934f,0.01965f,-0.16773f,-0.46586f,
0.04981f,-0.46420f,0.16334f,-0.32196f,-0.07054f,0.29662f,-0.50358f,-0.13185f,
0.22850f,0.19996f,-0.01076f,-0.04231f,-0.01798f,-0.11169f,-0.25890f,-0.10091f,
0.02596f,0.23608f,0.68139f,-0.19707f,-0.04843f,-0.02757f,-0.13384f,-0.15993f,
-0.31281f,0.45475f,-0.09417f,0.10374f,-0.08615f,0.21661f,0.00349f,-0.19310f,
0.15594f,0.02191f,-0.12126f,0.00252f,-0.04921f,0.06632f,-0.38024f,-0.11495f,
-0.07662f,0.03639f,-0.02105f,-0.00999f,0.00725f,0.37078f,0.32370f,0.28296f,
-0.49353f,0.02502f,-0.09665f,-0.14869f,-0.13252f,0.29697f,-0.06303f,0.27648f,
0.53438f,0.37393f,0.09222f,0.59533f,-0.02809f,-0.44165f,0.08335f,-0.29617f,
-0.09294f,0.12800f,-0.10039f,0.14720f,0.68562f,-0.45512f,0.06471f,-0.00295f,
-0.64397f,-0.28303f,0.39632f,-0.21270f,-0.23732f,0.07308f,-0.09370f,0.01308f,
0.22211f,-0.27132f,-0.04521f,-0.03941f,-0.19392f,0.11907f,-0.52852f,-0.05098f,
-0.29419f,0.28185f,-0.57723f,-0.37852f,-0.29963f,0.35772f,0.38804f,0.01782f,
-0.22078f,0.35824f,-0.22326f,0.30247f,-0.22784f,-0.15586f,0.00311f,-0.09399f,
-0.17346f,-0.18502f,0.25900f,0.18160f,0.02529f,-0.13563f,0.07408f,-0.46732f,
0.06522f,0.36825f,-0.34893f,-0.05553f,0.21581f,0.00872f,0.35437f,0.23331f,
-0.35348f,-0.21846f,-0.08755f,0.26205f,-0.28108f,0.00642f,-0.36227f,0.18470f,
0.09198f,0.18090f,0.33066f,-0.20587f,-0.22532f,0.14368f,-0.01290f,-0.07223f,
0.09742f,0.31877f,-0.05144f,-0.25566f,-0.30233f,0.07528f,0.30757f,-0.22313f,
0.00898f,0.24965f,-0.42708f,0.42424f,0.33824f,-0.29517f,-0.10046f,0.07077f,
-0.37897f,0.13924f,-0.32970f,0.09888f,-0.37082f,0.06343f,0.32375f,-0.09008f,
-0.60692f,0.17794f,-0.42541f,-0.14919f,-0.01830f,-0.06557f,0.09121f,0.24832f,
0.01473f,-0.18655f,0.02096f,-0.18350f,0.15604f,-0.44110f,0.20135f,-0.41346f,
-0.57661f,0.29656f,-0.21190f,0.15886f,-0.30688f,0.11265f,-0.34582f,-0.11706f,
0.10038f,0.19762f,-0.17764f,-0.02959f,0.17544f,-0.00897f,0.32515f,-0.53196f,
0.65668f,0.19427f,0.27846f,-0.07017f,-0.36648f,-0.33712f,-0.06489f,-0.68079f,
0.34020f,-0.94520f,-0.40808f,-0.54886f,0.89652f,-0.89413f,0.06972f,-0.04250f,
0.08226f,0.38701f,-0.20215f,-0.28737f,0.51723f,0.21354f,-0.41594f,1.12214f,
0.34520f,-0.35958f,-0.36514f,0.13022f,-0.09839f,-0.12595f,0.16184f,-0.46914f,
-0.71366f,-0.45348f,-0.07495f,-0.31496f,-0.46846f,-0.20256f,-0.18901f,-0.22385f,
-0.35625f,0.12042f,-0.69201f,-0.34543f,-0.28675f,0.16077f,0.11748f,0.15968f,
0.52872f,-0.58621f,0.48727f,0.03032f,-0.02080f,0.54513f,-0.46531f,0.02904f,
0.36742f,0.07063f,-0.27107f,1.01536f,0.04087f,0.13135f,0.31778f,-0.56567f,
0.00645f,-0.03308f,0.57815f,0.04560f,1.58441f,0.43080f,0.49835f,0.10652f,
-0.02423f,-0.49191f,0.41461f,-0.51830f,-0.14470f,-0.32153f,0.38158f,-0.25272f,
-0.29820f,0.80539f,0.43326f,0.12767f,-0.20216f,0.23306f,-0.07264f,0.02172f,
1.23636f,-0.56059f,-0.39997f,-0.90714f,-0.10369f,0.26615f,-0.02880f,-0.38167f,
0.17371f,0.32895f,-0.03663f,-0.17606f,-0.31624f,-0.12451f,-0.13382f,0.34012f,
};
static constexpr float hiddenBias[]={
0.05072f,-0.15368f,-0.07996f,0.14467f,0.25482f,-0.09779f,0.04819f,-0.07938f,
0.25359f,0.06268f,-0.03946f,-0.02113f,0.28068f,-0.14165f,-0.15325f,0.10939f,
-0.00711f,-0.12116f,-0.00685f,-0.11143f,0.10424f,0.06182f,0.22926f,-0.15830f,
-0.45106f,-0.07146f,-0.04594f,-0.04024f,-0.11950f,0.15380f,0.15743f,0.04692f,
0.36594f,-0.10586f,0.17296f,0.12585f,0.22579f,-0.01619f,0.12138f,0.11016f,
-0.00714f,-0.25842f,-0.09923f,0.10789f,-0.18637f,-0.10593f,-0.20357f,0.21511f,
};
static constexpr float outputWeights[]={
-0.21488f,0.02652f,-0.19800f,-0.30519f,-0.09450f,-0.64485f,-0.03725f,-0.48655f,
-0.00238f,-0.40790f,-0.02305f,-0.73931f,-0.07024f,-0.61327f,-0.06764f,-0.36663f,
0.15659f,0.27930f,0.28241f,0.28237f,0.42163f,-0.14754f,0.53262f,-0.37196f,
-0.14454f,0.40711f,-0.21871f,0.70274f,-0.29116f,0.42625f,-0.41174f,0.11606f,
-0.00534f,-0.20704f,-0.18911f,-0.26785f,-0.40707f,-0.06496f,-0.56385f,0.04312f,
-0.24937f,0.07266f,-0.43841f,0.12934f,-0.52605f,0.00668f,-0.54424f,-0.19509f,
0.01263f,-0.14321f,0.25436f,-0.32756f,0.40586f,-0.28732f,0.45761f,-0.13240f,
0.32631f,0.27191f,0.51179f,0.37129f,0.59615f,0.38262f,0.63849f,0.37591f,
-0.20593f,-0.16516f,-0.37232f,-0.21542f,-0.52727f,-0.01674f,-0.50492f,0.18996f,
-0.18906f,-0.05364f,-0.24847f,-0.22825f,-0.21778f,-0.38030f,-0.00848f,-0.38174f,
0.35773f,-0.19465f,0.51700f,-0.41193f,0.60569f,-0.23021f,0.61638f,0.06389f,
-0.03193f,-0.00498f,-0.15371f,-0.06908f,-0.15707f,-0.36124f,-0.15027f,-0.45592f,
-0.26113f,0.22768f,-0.45963f,0.40309f,-0.64423f,0.54390f,-0.69329f,0.64139f,
0.10269f,0.15446f,0.12855f,0.23601f,0.20063f,0.38726f,0.22786f,0.53668f,
0.40648f,-0.11209f,0.49216f,-0.11192f,0.54968f,-0.03053f,0.62531f,0.02833f,
-0.07712f,-0.14279f,0.00498f,-0.20927f,0.08718f,-0.38142f,0.19347f,-0.48060f,
-0.12580f,-0.27986f,-0.17156f,-0.43199f,-0.15463f,-0.22935f,-0.24054f,-0.12694f,
-0.12992f,-0.07346f,-0.35522f,0.07765f,-0.62624f,-0.00798f,-0.68543f,-0.03873f,
0.11120f,0.42624f,0.11399f,0.50629f,0.07638f,0.03961f,0.13191f,-0.29744f,
0.03046f,0.39283f,-0.07083f,0.56612f,-0.18075f,0.40892f,-0.13743f,0.29552f,
-0.26295f,-0.34017f,-0.19798f,-0.38023f,-0.03188f,-0.17112f,0.16732f,-0.20605f,
-0.04891f,0.03311f,-0.08515f,-0.35897f,-0.15413f,-0.57010f,-0.13496f,-0.39653f,
-0.00338f,0.43042f,-0.04018f,0.41981f,-0.04146f,0.14939f,-0.03094f,0.29633f,
-0.40562f,0.14525f,-0.31343f,0.26016f,-0.19046f,0.28684f,0.02290f,0.43031f,
0.13949f,0.08915f,0.22279f,0.18849f,0.28203f,0.32513f,0.31822f,0.42638f,
0.14295f,-0.01458f,0.23190f,-0.12364f,0.37354f,-0.39706f,0.43883f,-0.40142f,
0.30847f,0.09123f,0.45275f,0.23374f,0.55355f,0.32636f,0.65728f,0.34635f,
-0.31644f,0.08618f,-0.18213f,0.45291f,-0.09401f,0.54270f,-0.06504f,0.34921f,
0.10704f,0.12719f,0.22949f,0.26746f,0.38412f,0.19233f,0.49548f,0.06279f,
-0.20942f,-0.34435f,-0.29769f,-0.40511f,-0.30844f,-0.29022f,-0.27000f,-0.31045f,
0.15767f,0.00011f,0.07944f,-0.20425f,0.10871f,-0.49995f,0.12844f,-0.28110f,
-0.01733f,-0.38133f,-0.02321f,-0.43698f,-0.08043f,-0.18902f,-0.16441f,-0.20565f,
-0.24463f,-0.01700f,-0.44910f,-0.14680f,-0.66610f,-0.23709f,-0.78200f,-0.21743f,
0.24051f,-0.10386f,0.26150f,-0.13378f,0.25045f,-0.27401f,0.04652f,-0.35052f,
-0.37454f,0.09651f,-0.54730f,0.03194f,-0.75529f,-0.06764f,-0.87507f,-0.02484f,
-0.17613f,-0.06637f,-0.34194f,-0.18219f,-0.50095f,-0.05207f,-0.57259f,0.07522f,
0.03457f,0.03142f,0.14873f,-0.09368f,0.23250f,-0.43568f,0.33369f,-0.52558f,
0.19458f,-0.06020f,0.25529f,0.17230f,0.32326f,0.35029f,0.35084f,0.21910f,
-0.24167f,0.05652f,-0.41423f,0.06008f,-0.57324f,-0.10554f,-0.54177f,-0.26088f,
-0.15049f,-0.33952f,-0.11120f,-0.49288f,-0.12321f,-0.56434f,-0.14555f,-0.55208f,
0.13190f,-0.21345f,0.35996f,-0.26611f,0.42485f,-0.18520f,0.47853f,-0.15273f,
0.00078f,-0.46402f,0.06512f,-0.78269f,0.07717f,-0.45156f,0.12203f,-0.13838f,
0.27154f,0.15332f,0.31241f,0.22320f,0.27048f,-0.00214f,0.30220f,-0.01352f,
-0.02300f,-0.13018f,-0.10075f,-0.27353f,-0.17183f,-0.09260f,-0.25729f,0.24209f,
0.12801f,0.06090f,0.32312f,0.15507f,0.41707f,0.16935f,0.43705f,0.15602f,
0.01889f,0.15548f,-0.02362f,0.45264f,0.07362f,0.44897f,0.15021f,0.29602f,
0.17039f,0.02511f,0.31974f,0.19913f,0.35597f,0.39124f,0.34079f,0.39381f,
-0.19236f,0.02187f,-0.25681f,0.47179f,-0.34620f,0.53332f,-0.45363f,0.03329f,
};
static constexpr float outputBias[]={
-0.29880f,-0.00509f,-0.19295f,-0.05245f,-0.08946f,-0.02555f,0.00916f,0.07096f,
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
int option=0;
double guidePrior=750.;
double attackDistance() const {
static const double distances[]={4100,2800,6000,3600,5500,3200};
return option==4?2400.:(option==5?6200.:distances[profile]);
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
if(option==4 && target && now.d[us].st==D_HAND && now.d[them].st!=D_HAND)
val+=220*near(gap,7000)*(c.walk.unit().x*delta.unit().x+c.walk.unit().y*delta.unit().y);
if(option==5 && c.type==A_THROW && gap>3700 && earliestArmed<5) val-=430;
if(option==6) val+=.38*(std::min({a,b,d})-(a+b+d)/3.);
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
for(int i=0;i<planner.available;++i) {
const auto& r=planner.alternatives[i];
Candidate c{{r.move.x,r.move.y},{r.aim.x,r.aim.y},r.action};
if(!blocked(c)) consider(c,guidePrior*.36/(1+i));
}
Candidate primary{{double(guide.mx),double(guide.my)},
{double(guide.ax),double(guide.ay)},int(guide.act)};
if(!blocked(primary)) consider(primary,guidePrior);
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
if(!blocked(primary) && (a.act!=guide.act || a.mx!=guide.mx || a.my!=guide.my || a.ax!=guide.ax || a.ay!=guide.ay)) {
    if(!target || gap>7200 || !ready) a=guide;
    else {
        Candidate alternative{{double(a.mx),double(a.my)},{double(a.ax),double(a.ay)},int(a.act)};
        double low=1e20, gain=0;
        for(int s=0;s<3;++s) {
            double change=trial(worlds[s],alternative,s,12)-trial(worlds[s],primary,s,12);
            low=std::min(low,change); gain+=change;
        }
        if(low < -180 || gain<450) a=guide;
    }
}
past[tick%64].action=a;
return a;
}
};
}
struct OpeningStyle {
static constexpr int N=22;
std::array<float,N> x{};
double firstGap=-1, lastGap=0, visible=0;
int ticks=0;
void observe(const dart::Obs& o) {
using namespace dart;
const auto& p=o.me(); const auto& e=o.p[1-o.seat];
++ticks;
if(!e.vis) return;
++visible;
double dx=p.x-e.x,dy=p.y-e.y,gap=std::max(1.,std::hypot(dx,dy));
dx/=gap;dy/=gap;
if(firstGap<0) firstGap=gap;
lastGap=gap;
double v=(dx*e.vx+dy*e.vy)/400.,cross=(dy*e.vx-dx*e.vy)/400.;
x[0]+=float(v); x[1]+=float(std::abs(cross));x[2]+=float(cross);
x[3]+=e.st==S_DASH;x[4]+=e.st==S_THROW;x[5]+=e.st==S_SLASH || e.st==S_KICK;
x[6]+=e.st==S_FREE && std::abs(e.vx)+std::abs(e.vy)<30;
x[7]+=o.d[1-o.seat].st!=D_HAND;x[8]+=o.my_dart().st!=D_HAND;
x[9]+=gap<4000;x[10]+=gap<7000;x[11]+=p.cd>0;
x[12]+=e.cd>0;x[13]+=e.st==S_STUN;
x[14]+=float(std::hypot(e.vx,e.vy)/450.);
}
void finish(int map) {
for(int j=0;j<15;++j) x[j]/=std::max(1.,visible);
x[15]=float(visible/std::max(1,ticks));
x[16]=float(std::clamp((firstGap-lastGap)/6000.,-1.,1.));
x[17]=float(std::min(1.,lastGap/16000.));
x[18]=map==344 || map==424;
x[19]=map==256 || map==220;
x[20]=map==416;x[21]=map==312;
}
};
struct Duelist {
OpeningStyle opening;
int terrain=0;
void activate(int id) {
defender.option=id;
static const double priors[]={750,1600,3200,260,950,1150,900,750};
defender.guidePrior=priors[id];
if(id==4) {defender.profile=1;defender.reserveBlade=false;}
if(id==5) {defender.profile=3;defender.reserveBlade=true;defender.keepBlade=true;}
if(id==6) defender.requireConsensus=true;
}
astra_planner::Bot planner;
foldback::Bot defender;
void init(const dart::GameInfo& game) {
planner.init(game);
defender.init(game);
terrain=std::count(game.M().c.begin(),game.M().c.end(),dart::C_PIT);
}
dart::Action decide(const dart::Obs& obs) {
if(obs.t<=20) opening.observe(obs);
if(obs.t==20) {
opening.finish(terrain);
int id=0;
activate(id);
}
auto proposal=planner.decide(obs);
auto action=defender.decide(obs,proposal,planner);
planner.history[obs.t%astra_planner::HIST].action=action;
planner.previousMove=astra_planner::Vec{double(action.mx),double(action.my)}.unit();
return action;
}
};
DART_MAIN(Duelist)
