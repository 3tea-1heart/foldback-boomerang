// Opening observations available to the entrant. All distances and speeds are relative.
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
