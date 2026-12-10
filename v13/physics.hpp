// Extra scorer inputs in the otherwise unused slots of our 256-element encoder.
namespace contact {
using namespace dart;
struct Segment { i64 x, y, nx, ny; bool active; };

inline Segment flight(Dart& d, const GameInfo& gi, i64 ownerX, i64 ownerY) {
    Segment s{d.x,d.y,d.x,d.y,dart_flying(d.st)};
    if (!s.active) return s;
    const auto& c=gi.cfg;
    i64 length=dart_step_len(c,d);
    bool caught=false;
    if (d.st==D_OUT) {
        length=imin(length,d.left);
        s.nx+=rdiv(d.vx*length,UNIT); s.ny+=rdiv(d.vy*length,UNIT);
        d.left-=length;
    } else if (length>0) {
        i64 dx=ownerX-d.x,dy=ownerY-d.y,dist=ilen(dx,dy);
        if (dist<=length) {s.nx=ownerX; s.ny=ownerY; caught=true;}
        else {s.nx+=rdiv(dx*length,dist); s.ny+=rdiv(dy*length,dist);}
    }
    i64 hx=0,hy=0;
    bool wall=!(d.st==D_CALL && c.recall_wall) && seg_wall(gi.M(),s.x,s.y,s.nx,s.ny,hx,hy);
    if (wall) {s.nx=hx; s.ny=hy;}
    ++d.age; d.x=s.nx; d.y=s.ny;
    if (wall || caught) d.st=D_GROUND;
    else if (d.st==D_OUT && d.left<=0) {d.st=D_BACK; d.age=0;}
    return s;
}

inline void add(const GameInfo& gi,const Obs& o,float* x) {
    const auto& c=gi.cfg; const auto& me=o.me(); const auto& foe=o.p[1-o.seat];
    double phi=std::atan2(double(me.y-foe.y),double(me.x-foe.x)),cs=std::cos(phi),sn=std::sin(phi);
    auto along=[&](double dx,double dy){return (dx*cs+dy*sn);};
    auto across=[&](double dx,double dy){return (dy*cs-dx*sn);};
    x[211]=along(foe.ax,foe.ay)/UNIT; x[212]=across(foe.ax,foe.ay)/UNIT;
    x[213]=along(me.ax,me.ay)/UNIT; x[214]=across(me.ax,me.ay)/UNIT;
    x[215]=along(Game::icos_face(foe.face),Game::isin_face(foe.face))/UNIT;
    x[216]=across(Game::icos_face(foe.face),Game::isin_face(foe.face))/UNIT;
    const auto& md=o.my_dart(); Dart d=o.d[1-o.seat];
    x[217]=float(d.left)/c.range; x[218]=float(d.age)/24;
    x[219]=float(md.left)/c.range; x[220]=float(md.age)/24;
    i64 cx=gi.M().width()/2-me.x,cy=gi.M().height()/2-me.y;
    x[221]=along(cx,cy)/10000; x[222]=across(cx,cy)/10000;
    x[223]=o.me().st==S_DASH && me.timer>c.dash_post && me.timer<=c.dash_post+c.dash_t;
    Segment paths[8]{};
    i64 ox=foe.x,oy=foe.y,vx=foe.vx,vy=foe.vy;
    int delay=int(std::min(o.t,c.delay));
    for(int t=0;t<delay+8;++t) {
        move_body(gi.M(),c.body_r,ox,oy,vx,vy);
        // The release step ends at the owner's centre; the first flight is next step.
        if (d.st==D_HAND && foe.st==S_THROW && t+1==foe.timer) {
            d.st=D_OUT; d.x=ox; d.y=oy; d.vx=foe.ax; d.vy=foe.ay; d.left=c.range; d.age=0;
            continue;
        }
        auto s=flight(d,gi,ox,oy);
        if(t>=delay) paths[t-delay]=s;
    }
    const bool threat=std::any_of(paths,paths+8,[](const Segment& s){return s.active;});
    for(int k=0;k<16;++k) {
        double a=phi+k*v8::PI/8;
        i64 tx=std::lround(c.run_v*std::cos(a)),ty=std::lround(c.run_v*std::sin(a));
        i64 px=me.x,py=me.y,wx=me.vx,wy=me.vy;
        float margin=1, floor=1;
        for(int t=0;t<8;++t) {
            i64 ax=tx-wx,ay=ty-wy; cap_len(ax,ay,c.acc); wx+=ax; wy+=ay;
            i64 lx=px,ly=py;
            move_body(gi.M(),c.body_r,px,py,wx,wy);
            if(!standable(gi,px,py,o.t+t)) floor=std::min(floor,float(t)/8);
            const auto& s=paths[t];
            if(!threat || !s.active) continue;
            double dx=s.x-lx,dy=s.y-ly,ux=s.nx-px-dx,uy=s.ny-py-dy;
            double u=std::clamp(-(dx*ux+dy*uy)/std::max(1.,ux*ux+uy*uy),0.,1.);
            double sep=std::hypot(dx+u*ux,dy+u*uy)-c.dart_r-c.body_r;
            margin=std::min(margin,float(std::clamp(sep/1600.,-1.,1.)));
        }
        x[144+k]=margin; x[176+k]=floor;
    }
}
}
