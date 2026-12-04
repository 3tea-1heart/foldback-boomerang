"""Export the action network to a stand-alone player and a V9 search proposal."""
from pathlib import Path
import re
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def main():
    params=np.load(HERE/"policy/weights.npz")
    blob=bytearray()
    for layer in (0,2,4):
        w=params[f"{layer}.weight"]; b=params[f"{layer}.bias"]
        scale=np.abs(w).max(axis=1).clip(1e-9,None)/127
        blob.extend(np.rint(w/scale[:,None]).clip(-127,127).astype("i1").tobytes())
        blob.extend(scale.astype("<f4").tobytes());blob.extend(b.astype("<f4").tobytes())
    acc=bits=0; chars=[]
    for value in blob:
        acc|=value<<bits; bits+=8
        if bits>=15:
            chars.append(chr(0x3400+(acc&32767)));acc>>=15;bits-=15
    if bits:chars.append(chr(0x3400+acc))
    header=(ROOT/"v8/features.hpp").read_text()
    header=re.sub(r"^#(?:include|pragma).*?$|//[^\n]*","",header,flags=re.M)
    body=r'''
namespace actionnet {
static constexpr char packed[]=R"POL(DATA)POL";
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
'''.replace("DATA","".join(chars))
    includes='#include "dart.hpp"\n#include <array>\n#include <cstring>\n#include <queue>\n#include <cmath>\n#include <algorithm>\n'
    standalone=includes+header+body+'\nDART_MAIN(actionnet::Actor)\n'
    base=(ROOT/"v9/finals/player.cpp").read_text(encoding="utf8")
    base=base.replace("namespace foldback {",includes+header+body+"\nnamespace foldback {",1)
    base=base.replace("struct Duelist {","struct Duelist {\n    actionnet::Actor policy;",1)
    base=base.replace("        planner.init(game);","        policy.init(game);\n        planner.init(game);",1)
    base=base.replace("        auto proposal=planner.decide(obs);","        defender.proposalFromNetwork=policy.decide(obs);\n        auto proposal=planner.decide(obs);",1)
    base=base.replace("    int chooseProfile(","    Action proposalFromNetwork;\n    int chooseProfile(",1)
    base=base.replace("        for(int i=0;i<planner.available;++i)", """        if(ready) {
            const Action& z=proposalFromNetwork;
            Candidate c{{double(z.mx),double(z.my)},{double(z.ax),double(z.ay)},int(z.act)};
            if(!blocked(c)) consider(c,740.);
        }
        for(int i=0;i<planner.available;++i)""",1)
    shield=standalone.replace("        return a;", """        auto footing=[&](Action move) {
            Game g(info(),o);
            int horizon=move.act==A_DASH ? int(g.cf.dash_pre+g.cf.dash_t+g.cf.dash_post)+1 : 9;
            for(int k=0;k<horizon && !g.over;++k) {
                Action pair[2]; pair[o.seat]=move;
                if(k){pair[o.seat].act=A_NONE;if(k>=5)pair[o.seat].mx=pair[o.seat].my=0;}
                g.step(pair);
            }
            return g.p[o.seat].alive || g.p[o.seat].cause!=K_FALL;
        };
        if(!footing(a)) {
            int order[17]; for(int i=0;i<17;++i)order[i]=i;
            std::stable_sort(order,order+17,[&](int l,int r){return y[l]>y[r];});
            for(int id:order) {
                Action candidate=a; candidate.act=A_NONE;
                double angle=phi+(id-1)*.392699081698724;
                candidate.mx=id?std::lround(1000*std::cos(angle)):0;
                candidate.my=id?std::lround(1000*std::sin(angle)):0;
                if(footing(candidate))return candidate;
            }
        }
        return a;""")
    for name,src in (("direct",standalone),("hybrid",base),("guarded",shield)):
        start=src.index('#include "dart.hpp"')
        src=src[:start]+re.sub(r"//[^\n]*","",src[start:])
        src="\n".join(line.strip() for line in src.splitlines() if line.strip())+"\n"
        assert len(src)<262144 and len(src.encode())<1048576,(name,len(src))
        target=HERE/"policy"/name;target.mkdir(exist_ok=True)
        (target/"player.cpp").write_text(src,encoding="utf8",newline="\n")
        print(name,len(src),len(src.encode()),flush=True)
if __name__=="__main__":main()
