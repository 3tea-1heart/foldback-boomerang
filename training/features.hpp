#include "dart.hpp"
#include <array>
#include <cmath>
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
