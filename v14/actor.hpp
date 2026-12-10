namespace foldback {
using namespace dart;
// Configuration is filled by export.py from a frozen NumPy checkpoint.
// width = 2*m: the Z2 trunk stores only the even half of each hidden pair.
constexpr int width=/* WIDTH */, m=width/2, nrows=/* NROWS */;
constexpr int style=/* STYLE */;
constexpr bool floorMask=/* FLOOR_MASK */;
constexpr float mean[256]={/* MEAN */}, inv[256]={/* INV */};
// Mirror tables: input reflection permutation order[] and tangential sign[].
constexpr unsigned char order[256]={/* ORDER */};
constexpr signed char sign[256]={/* SIGN */};
// Readout tables: output slot -> (stored row, orientation, bias row).
constexpr unsigned char slot_row[86]={/* SLOT_ROW */};
constexpr unsigned char slot_flip[86]={/* SLOT_FLIP */};
constexpr unsigned char bias_row[86]={/* BIAS_ROW */};
constexpr char packed[]=R"FB(/* PACK */)FB";

struct Actor {
    v8::Extractor encoder;
    // Fully materialized (dequantized + Z2-expanded) weights for the dense forward.
    std::vector<float> W1, W2, W3;      // 256*width, width*width, 86*width
    std::vector<float> b1, b2, b3;      // width, width, 86
    std::vector<float> g1, bt1, g2, bt2; // m each (pair-shared LayerNorm affine)

    void init(const GameInfo& gi) {
        encoder.init(gi);
        // Unpack the 15-bit/char stream back to raw bytes.
        std::vector<unsigned char> bytes;
        unsigned bits=0, acc=0;
        for(size_t i=0;i+2<sizeof(packed)-1;i+=3) {
            const auto* p=reinterpret_cast<const unsigned char*>(packed+i);
            unsigned cp=((p[0]&15u)<<12)|((p[1]&63u)<<6)|(p[2]&63u);
            acc|=(cp-0x3400u)<<bits; bits+=15;
            while(bits>=8){bytes.push_back((unsigned char)(acc&255u));bits-=8;acc>>=8;}
        }
        const unsigned char* B=bytes.data(); size_t at=0;
        auto fr=[&](float* d,int n){std::memcpy(d,B+at,4*n);at+=4*n;};
        auto ir=[&](signed char* d,int n){std::memcpy(d,B+at,n);at+=n;};

        // Layer 1 core (m x 256), scale, bias, LayerNorm affine.
        std::vector<signed char> c1(m*256); ir(c1.data(),m*256);
        std::vector<float> s1(m); fr(s1.data(),m);
        std::vector<float> tb1(m); fr(tb1.data(),m);
        g1.resize(m); bt1.resize(m); fr(g1.data(),m); fr(bt1.data(),m);
        // Layer 2 core (m x width), scale, bias, LayerNorm affine.
        std::vector<signed char> c2(m*width); ir(c2.data(),m*width);
        std::vector<float> s2(m); fr(s2.data(),m);
        std::vector<float> tb2(m); fr(tb2.data(),m);
        g2.resize(m); bt2.resize(m); fr(g2.data(),m); fr(bt2.data(),m);
        // Readout (nrows x width), scale, bias.
        std::vector<signed char> c3(nrows*width); ir(c3.data(),nrows*width);
        std::vector<float> s3(nrows); fr(s3.data(),nrows);
        std::vector<float> hb(nrows); fr(hb.data(),nrows);

        auto dq=[&](signed char q){return int(q);};   // already two's-complement int8; keep signed value
        // Expand Z2 layer 1: even row j = core[j]; odd row j+m = core[j] mirrored.
        W1.resize(width*256);
        for(int j=0;j<m;++j){
            float sc=s1[j];
            for(int c=0;c<256;++c) W1[j*256+c]=sc*dq(c1[j*256+c]);
            for(int c=0;c<256;++c){
                int oc=order[c];
                W1[(j+m)*256+c]=sc*dq(c1[j*256+oc])*sign[c];
            }
        }
        b1.resize(width); for(int j=0;j<width;++j) b1[j]=tb1[j%m];
        // Expand Z2 layer 2 (input mirror = swap even/odd halves; tangential sign is +1).
        W2.resize(width*width);
        for(int j=0;j<m;++j){
            float sc=s2[j];
            for(int c=0;c<width;++c) W2[j*width+c]=sc*dq(c2[j*width+c]);
            for(int c=0;c<width;++c){
                int oc=(c+m)%width;
                W2[(j+m)*width+c]=sc*dq(c2[j*width+oc]);
            }
        }
        b2.resize(width); for(int j=0;j<width;++j) b2[j]=tb2[j%m];
        // Expand Z2 readout.
        W3.resize(86*width); b3.resize(86);
        for(int k=0;k<86;++k){
            int r=slot_row[k], f=slot_flip[k]; float sc=s3[r];
            const signed char* row=c3.data()+r*width;
            float* dst=W3.data()+k*width;
            if(f==0){ for(int c=0;c<width;++c) dst[c]=sc*dq(row[c]); }
            else if(f==1){ for(int c=0;c<m;++c){ dst[c]=sc*dq(row[m+c]); dst[m+c]=sc*dq(row[c]); } }
            else { for(int c=0;c<m;++c){ float hf=sc*0.5f*(dq(row[c])+dq(row[m+c])); dst[c]=dst[m+c]=hf; } }
            b3[k]=hb[bias_row[k]];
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

    // LayerNorm over the full paired vector with pair-shared affine (matches Z2LayerNorm).
    static void ln(const float* in,float* out,int n,int mp,const float* g,const float* b) {
        float mean=0,var=0;
        for(int j=0;j<n;++j)mean+=in[j]; mean/=n;
        for(int j=0;j<n;++j){float d=in[j]-mean;var+=d*d;} var/=n;
        float rstd=1.0f/std::sqrt(var+1e-5f);
        for(int j=0;j<n;++j){float y=(in[j]-mean)*rstd; out[j]=y*g[j%mp]+b[j%mp];}
    }

    void forward(const float* x,float* out) const {
        float h1[width],h2[width];
        for(int j=0;j<width;++j)h1[j]=b1[j]+dot(x,W1.data()+j*256,256);
        ln(h1,h1,width,m,g1.data(),bt1.data());
        for(int j=0;j<width;++j)h1[j]=h1[j]/(1+std::exp(-h1[j]));
        for(int j=0;j<width;++j)h2[j]=b2[j]+dot(h1,W2.data()+j*width,width);
        ln(h2,h2,width,m,g2.data(),bt2.data());
        for(int j=0;j<width;++j)h2[j]=h2[j]/(1+std::exp(-h2[j]));
        for(int j=0;j<86;++j)out[j]=b3[j]+dot(h2,W3.data()+j*width,width);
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
