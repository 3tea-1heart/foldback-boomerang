// A local pressure opponent inspired by the human tests in the NeonZero thread.
#include "dart.hpp"
#include <cmath>
struct RushPractice {
    const dart::GameInfo* gi=nullptr;
    void init(const dart::GameInfo& info) { gi=&info; }
    dart::Action decide(const dart::Obs& o) {
        using namespace dart;
        const auto& p=o.me();
        const auto& e=o.p[1-o.seat];
        double dx=e.vis ? e.x+3*e.vx-p.x : gi->M().width()*.5-p.x;
        double dy=e.vis ? e.y+3*e.vy-p.y : gi->M().height()*.5-p.y;
        double gap=std::max(1.,std::hypot(dx,dy));
        dx/=gap; dy/=gap;
        Act kind=A_NONE;
        if(e.vis && gap<1450) kind=A_MELEE;
        else if(e.vis && p.cd==0 && gap<3900 && gap>1900 &&
                standable(*gi,p.x+std::lround(dx*gi->cfg.dash_v*gi->cfg.dash_t),
                              p.y+std::lround(dy*gi->cfg.dash_v*gi->cfg.dash_t),o.t+gi->cfg.dash_t))
            kind=A_DASH;
        Action a;
        a.ax=std::lround(dx*1000); a.ay=std::lround(dy*1000); a.act=kind;
        for(double angle:{0.,.72,-.72,1.35,-1.35,2.4,-2.4}) {
            double x=dx*std::cos(angle)-dy*std::sin(angle), y=dx*std::sin(angle)+dy*std::cos(angle);
            auto tx=p.x+std::lround(x*560),ty=p.y+std::lround(y*560);
            if(standable(*gi,tx,ty,o.t+3) && !circle_hits_wall(gi->M(),gi->cfg.body_r,tx,ty)) {
                a.mx=std::lround(x*1000); a.my=std::lround(y*1000); break;
            }
        }
        return a;
    }
};
DART_MAIN(RushPractice)
