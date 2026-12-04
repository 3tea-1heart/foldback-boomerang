"""Recover the original SFT checkpoint embedded by DeepSeek and test it as a search proposal."""
import argparse
import json
from pathlib import Path
import re
import struct
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parent

def unpack(s):
    acc=bits=0
    data=bytearray()
    for ch in s:
        acc|=(ord(ch)-65536)<<bits; bits+=19
        while bits>=8:
            data.append(acc&255); acc>>=8; bits-=8
    return bytes(data)

def pack(data):
    acc=bits=0
    chars=[]
    for n in data:
        acc|=n<<bits; bits+=8
        if bits>=19:
            chars.append(chr(65536+(acc&524287))); acc>>=19; bits-=19
    if bits: chars.append(chr(65536+acc))
    return "".join(chars)

def load_model(blob):
    assert blob[:5]==b"V8N1\x03"
    dims=[struct.unpack_from("<II",blob,5+8*i) for i in range(3)]
    offset=29
    matrices=[]
    for din,dout in dims:
        matrices.append(np.frombuffer(blob,"i1",din*dout,offset).reshape(dout,din))
        offset+=din*dout
    biases=[]
    for _,dout in dims:
        biases.append(np.frombuffer(blob,"<f4",dout,offset)); offset+=4*dout
    for i,(_,dout) in enumerate(dims):
        scale=np.frombuffer(blob,"<f2",dout,offset).astype("f"); offset+=2*dout
        matrices[i]=matrices[i].astype("f")*scale[:,None]
    assert 0<=len(blob)-offset<=3
    return matrices,biases

def main():
    arg=argparse.ArgumentParser()
    arg.add_argument("--base",type=Path,default=ROOT/"v8/v7_combo.cpp")
    arg.add_argument("--width",type=int,default=256)
    arg.add_argument("--out",type=Path,required=True)
    args=arg.parse_args()
    original=(ROOT/"v8/player_v8.cpp").read_text(encoding="utf8")
    encoded=original.split('R"V8W(')[1].split(')V8W"')[0]
    w,b=load_model(unpack(encoded))
    width=args.width
    # Rank neurons by downstream connection strength, then preserve their original ordering.
    k2=np.sort(np.argsort(np.linalg.norm(w[2][:86],axis=0))[-width:])
    k1=np.sort(np.argsort(np.linalg.norm(w[1][k2],axis=0))[-width:])
    layers=[(w[0][k1],b[0][k1]),(w[1][k2][:,k1],b[1][k2]),(w[2][:86,k2],b[2][:86])]
    layers_q=[]
    stream=b""
    for mat,bias in layers:
        scale=np.maximum(1.e-10,np.abs(mat).max(axis=1)/127).astype("<f4")
        q=np.rint(mat/scale[:,None]).clip(-127,127).astype("i1")
        stream+=q.tobytes()+scale.tobytes()+bias.astype("<f4").tobytes()
        layers_q.append((q*scale[:,None],bias))
    payload=pack(stream)
    assert unpack(payload)[:len(stream)]==stream
    # The packed C++ decoder is specialized to four-byte UTF-8 scalar values.
    model=r'''
namespace proposal {
static constexpr char packed[]=R"BN(DATA)BN";
struct Model {
    std::array<std::vector<float>,3> weights,bias;
    void init() {
        std::vector<unsigned char> bytes;
        unsigned long long acc=0; int bits=0;
        for(size_t k=0;k+3<sizeof(packed)-1;k+=4) {
            auto p=reinterpret_cast<const unsigned char*>(packed+k);
            unsigned value=((p[0]&7u)<<18)|((p[1]&63u)<<12)|((p[2]&63u)<<6)|(p[3]&63u);
            acc|=static_cast<unsigned long long>(value-65536u)<<bits; bits+=19;
            while(bits>=8) { bytes.push_back(acc&255u); acc>>=8; bits-=8; }
        }
        const int dims[]={256,WIDTH,WIDTH,86};
        size_t pos=0;
        for(int l=0;l<3;++l) {
            int n=dims[l],m=dims[l+1];
            auto& w=weights[l]; w.resize(n*m);
            size_t scale=pos+n*m;
            bias[l].resize(m); std::memcpy(bias[l].data(),bytes.data()+scale+4*m,4*m);
            for(int j=0;j<m;++j) {
                float s; std::memcpy(&s,bytes.data()+scale+4*j,4);
                for(int i=0;i<n;++i) {
                    int v=bytes[pos+j*n+i];
                    w[j*n+i]=(v>127?v-256:v)*s;
                }
            }
            pos=scale+8*m;
        }
    }
    void forward(const float* x,float* out) const {
        const int dims[]={256,WIDTH,WIDTH,86};
        float first[WIDTH],second[WIDTH];
        for(int l=0;l<3;++l) {
            float* y=l==0?first:(l==1?second:out);
            int n=dims[l];
            for(int j=0;j<dims[l+1];++j) {
                float a=bias[l][j];
                for(int i=0;i<n;++i) a+=x[i]*weights[l][j*n+i];
                y[j]=l==2?a:a/(1.f+std::exp(-a));
            }
            x=y;
        }
    }
};
}
'''.replace('WIDTH',str(width)).replace('DATA',payload)
    # Keep the historical search source's MIT notice intact. Only remove comments
    # from the project's feature header to fit the single-file character limit.
    features=(ROOT/"v8/features.hpp").read_text(encoding="utf8")
    features=re.sub(r"^#(?:include|pragma).*?$|//[^\n]*", "",features,flags=re.M)
    source=args.base.read_text(encoding="utf8")
    source=source.replace('namespace foldback {','namespace foldback {\n'+features+'\n'+model,1)
    source=source.replace('    int chooseProfile(','''    v8::Extractor policyFeatures;
    proposal::Model policy;
    int chooseProfile(''',1)
    source=source.replace('gi=&game; profile=chooseProfile(game);','policy.init(); policyFeatures.init(game);\n        gi=&game; profile=chooseProfile(game);',1)
    old='        for(const Candidate& c:choices) consider(c);'
    source=source.replace(old,old+'''
        if(ready && target && o.p[them].vis) {
            float x[256]={}, logit[86]={};
            policyFeatures.extract(*gi,o,x); policy.forward(x,logit);
            auto bestBin=[&](int start,int n) {
                return int(std::max_element(logit+start,logit+start+n)-(logit+start));
            };
            V axis=(here-xy(o.p[them])).unit(), normal=axis.side();
            auto turn=[&](double a){return axis*std::cos(a)+normal*std::sin(a);};
            int mb=bestBin(0,17);
            V walk=mb ? turn((mb-1)*.3926990817):V{};
            int action=bestBin(17,5);
            bool legal=(action!=A_RECALL || (canRecall && !unsafeRecall)) &&
                (action!=A_DASH || !p.cd) && (action!=A_THROW || now.d[us].st==D_HAND);
            if(legal && !(unsafeRecall && p.st==S_RECALL && !mb && action==A_NONE)) {
                V aim{};
                if(action==A_THROW) aim=turn(v8::THROW_DEG[bestBin(22,32)]*.01745329252);
                if(action==A_MELEE || action==A_DASH) aim=turn(bestBin(action==A_MELEE?54:70,16)*.3926990817);
                consider({walk,aim,action},420.);
            }
        }''')
    source=source.replace('#include "dart.hpp"','#include "dart.hpp"\n#include <cstring>\n#include <queue>',1)
    if len(source)>262144 or len(source.encode())>1048576: raise ValueError("source exceeds limit")
    args.out.parent.mkdir(exist_ok=True,parents=True)
    args.out.write_text(source,encoding="utf8",newline="\n")
    # Cross-language fixed-input check against the same quantized matrices.
    x=np.random.default_rng(921).normal(size=(12,256)).astype("f")
    y=x
    for i,(ww,bb) in enumerate(layers_q):
        y=y@ww.T+bb
        if i<2: y=y/(1+np.exp(-y))
    import tempfile,subprocess
    with tempfile.TemporaryDirectory() as temp:
        tmp=Path(temp)
        (tmp/'parity.cpp').write_text('#include <array>\n#include <vector>\n#include <cmath>\n#include <cstring>\n#include <cstdio>\n#include <fcntl.h>\n#include <io.h>\n'+model+
            '\nint main(){_setmode(_fileno(stdin),_O_BINARY);_setmode(_fileno(stdout),_O_BINARY);proposal::Model m;m.init();float x[256],y[86];while(fread(x,4,256,stdin)==256){m.forward(x,y);fwrite(y,4,86,stdout);}}',encoding='utf8')
        subprocess.run(['g++','-std=c++17','-O2','parity.cpp','-o','check.exe'],cwd=tmp,check=True)
        raw=subprocess.check_output([str(tmp/'check.exe')],input=x.tobytes(),cwd=tmp)
    err=float(np.abs(y-np.frombuffer(raw,'f').reshape(y.shape)).max())
    assert err<.002,err
    report=dict(width=width,logits_checked=y.size,max_abs_error=err,chars=len(source),bytes=len(source.encode()),
                original_codepoints=len(encoded),original_utf8_bytes=len(encoded.encode()))
    args.out.with_suffix('.json').write_text(json.dumps(report,indent=2))
    print(report)
if __name__=="__main__":
    main()
