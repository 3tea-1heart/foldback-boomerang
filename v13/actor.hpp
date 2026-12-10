namespace foldback {
using namespace dart;
// Configuration is filled by build_actor.py from the frozen NumPy checkpoint.
constexpr int width=/* WIDTH */, style=/* STYLE */;
constexpr bool floorMask=/* FLOOR_MASK */;
constexpr float mean[256]={/* MEAN */}, inv[256]={/* INV */};
constexpr char packed[]=R"FB(/* PACK */)FB";

struct Actor {
    v8::Extractor encoder;
    std::array<std::vector<float>,3> matrix,bias;
    void init(const GameInfo& gi) {
        encoder.init(gi);
        std::vector<unsigned char> bytes;
        unsigned bits=0,acc=0;
        for(size_t i=0;i+2<sizeof(packed)-1;i+=3) {
            const auto* p=reinterpret_cast<const unsigned char*>(packed+i);
            unsigned cp=((p[0]&15u)<<12)|((p[1]&63u)<<6)|(p[2]&63u);
            acc|=(cp-0x3400u)<<bits; bits+=15;
            while(bits>=8){bytes.push_back(acc&255u);bits-=8;acc>>=8;}
        }
        const int dims[]={256,width,width,86};size_t at=0;
        for(int k=0;k<3;++k) {
            int n=dims[k],m=dims[k+1];size_t scales=at+n*m;
            matrix[k].resize(n*m);bias[k].resize(m);
            std::memcpy(bias[k].data(),bytes.data()+scales+4*m,4*m);
            for(int j=0;j<m;++j) {
                float s;std::memcpy(&s,bytes.data()+scales+4*j,4);
                for(int i=0;i<n;++i) {
                    int q=bytes[at+j*n+i];matrix[k][j*n+i]=(q>127?q-256:q)*s;
                }
            }
            at=scales+8*m;
        }
    }
    static float dot(const float* a,const float* b,int n) {
        float sum=0;
#if defined(__SSE2__)
        __m128 v=_mm_setzero_ps();
        for(int i=0;i<n;i+=4) v=_mm_add_ps(v,_mm_mul_ps(_mm_loadu_ps(a+i),_mm_loadu_ps(b+i)));
        alignas(16) float t[4];_mm_store_ps(t,v);sum=(t[0]+t[1])+(t[2]+t[3]);
#else
        for(int i=0;i<n;++i)sum+=a[i]*b[i];
#endif
        return sum;
    }
    void forward(const float* x,float* out) const {
        float h1[width],h2[width]; const int dims[]={256,width,width,86};
        for(int k=0;k<3;++k) {
            float* y=k==0?h1:k==1?h2:out; int n=dims[k];
            for(int j=0;j<dims[k+1];++j) {
                float v=bias[k][j]+dot(x,matrix[k].data()+j*n,n);
                y[j]=k==2?v:v/(1+std::exp(-v));
            }
            x=y;
        }
    }
    Action decide(const Obs& o) {
        float x[256],y[86];const auto& gi=info();const auto& p=o.me();
        encoder.updateStats(o,gi);encoder.extract(gi,o,x);contact::add(gi,o,x);
        for(int k=0;k<3;++k)x[253+k]=float(k==style);
        for(int k=0;k<256;++k)x[k]=(x[k]-mean[k])*inv[k];
        forward(x,y);
        movement::Choices moves(gi,o);
        if(p.st==S_DASH && !(p.timer>gi.cfg.dash_post && p.timer<=gi.cfg.dash_t+gi.cfg.dash_post))
            moves.act[A_MELEE]=0;
        auto top=[&](int offset,int n,const uint8_t* allow) {
            int best=0;float v=-1e30f;
            for(int i=0;i<n;++i)if((!allow || allow[i]) && y[offset+i]>v){best=i;v=y[offset+i];}
            return best;
        };
        int mb=top(0,17,floorMask?moves.move:nullptr),k=top(17,5,moves.act),aim=0;
        if(k==A_THROW)aim=top(22,32,nullptr);
        if(k==A_MELEE)aim=top(54,16,nullptr);
        if(k==A_DASH)aim=top(70,16,floorMask?moves.dash:nullptr);
        return moves.decode(k==A_RECALL?0:mb,k,aim);
    }
};
}
DART_MAIN(foldback::Actor)
