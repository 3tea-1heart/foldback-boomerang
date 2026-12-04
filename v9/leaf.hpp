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
