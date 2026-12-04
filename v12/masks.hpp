// Both PPO and deployment use these masks and the same direction decoder.
namespace movement {
using namespace dart;
struct Choices {
    i64 dx[16],dy[16];
    uint8_t move[17]{},act[5]{},dash[16]{};
    double phi=0;
    Choices(const GameInfo& gi,const Obs& o) {
        const auto& p=o.me();const auto& e=o.p[1-o.seat];
        phi=std::atan2(double(p.y-e.y),double(p.x-e.x));
        const auto& c=gi.cfg;
        // Rotate a precomputed compass around the delayed line of sight.
        double cs=std::cos(phi),sn=std::sin(phi);
        static const auto basis=[]{
            std::array<std::pair<double,double>,16> a{};
            for(int k=0;k<16;++k)a[k]={std::cos(k*.392699081698724),std::sin(k*.392699081698724)};
            return a;
        }();
        for(int k=0;k<16;++k){
            dx[k]=std::lround(1000*(cs*basis[k].first-sn*basis[k].second));
            dy[k]=std::lround(1000*(sn*basis[k].first+cs*basis[k].second));
        }
        const bool free=p.st==S_FREE || p.st==S_RECALL;
        const bool dashReady=free && !p.cd;
        auto foot=[&](int k,bool jump){
            i64 x=p.x,y=p.y,vx=p.vx,vy=p.vy;
            i64 ux=k<0?0:dx[k],uy=k<0?0:dy[k];
            int horizon=jump ? int(c.dash_pre+c.dash_t+c.dash_post)+1 : 7;
            for(int t=0;t<horizon;++t){
                bool flight=jump && t>=c.dash_pre && t<c.dash_pre+c.dash_t;
                if(flight){vx=rdiv(ux*c.dash_v,1000);vy=rdiv(uy*c.dash_v,1000);}
                else{
                    i64 speed=!jump && t<4 ? c.run_v : 0;
                    i64 ax=rdiv(ux*speed,1000)-vx,ay=rdiv(uy*speed,1000)-vy;
                    cap_len(ax,ay,c.acc);vx+=ax;vy+=ay;
                }
                move_body(gi.M(),c.body_r,x,y,vx,vy);
                if(flight && t+1<c.dash_pre+c.dash_t)continue;
                if(!standable(gi,x,y,o.t+t))return false;
                if(flight){vx=rdiv(vx*c.run_v,c.dash_v);vy=rdiv(vy*c.run_v,c.dash_v);}
            }
            return true;
        };
        int nWalk=0,nDash=0;
        for(int i=0;i<17;++i){move[i]=!free || foot(i-1,false);nWalk+=move[i];}
        for(int i=0;i<16;++i){dash[i]=dashReady && foot(i,true);nDash+=dash[i];}
        if(!nWalk)std::fill_n(move,17,1);
        act[A_NONE]=1;act[A_THROW]=free && o.my_dart().st==D_HAND;act[A_MELEE]=free || p.st==S_DASH;
        act[A_DASH]=dashReady && nDash;
        act[A_RECALL]=free && (o.my_dart().st==D_GROUND || p.st==S_RECALL);
        if(!nDash)std::fill_n(dash,16,1); // Direction is ignored if the action is disabled.
    }
    Action decode(int mb,int kind,int aim)const {
        Action a;
        if(mb){a.mx=dx[mb-1];a.my=dy[mb-1];}
        a.act=kind;
        if(kind==A_THROW){
            double rad=phi+v8::THROW_DEG[aim]*.017453292519943;
            a.ax=std::lround(1000*std::cos(rad));a.ay=std::lround(1000*std::sin(rad));
        }else if(kind==A_MELEE || kind==A_DASH){a.ax=dx[aim];a.ay=dy[aim];}
        return a;
    }
};
}
