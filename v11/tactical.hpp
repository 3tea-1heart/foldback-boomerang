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
