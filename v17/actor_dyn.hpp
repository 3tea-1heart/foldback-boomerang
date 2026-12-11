namespace foldback {
using namespace dart;
// V17 P3: static Z2 trunk + zero-init residual-gated DynGRU memory.
// With gate=0 this reproduces the static baseline frame-by-frame.
constexpr int width=/* WIDTH */, m=width/2, nrows=/* NROWS */;
constexpr int style=/* STYLE */;
constexpr bool floorMask=/* FLOOR_MASK */;
constexpr int DYN_IN=/* DYN_IN */, DYN_HID=/* DYN_HID */, DYN3=3*DYN_HID;
constexpr float mean[256]={/* MEAN */}, inv[256]={/* INV */};
constexpr unsigned char order[256]={/* ORDER */};
constexpr signed char sign[256]={/* SIGN */};
constexpr unsigned char slot_row[86]={/* SLOT_ROW */};
constexpr unsigned char slot_flip[86]={/* SLOT_FLIP */};
constexpr unsigned char bias_row[86]={/* BIAS_ROW */};
constexpr char packed[]=R"FB(/* PACK */)FB";

struct Actor {
    v8::Extractor encoder;
    std::vector<float> W1, W2, Wh, Ws;
    std::vector<float> b1, b2, bh;
    std::vector<float> g1, bt1, g2, bt2;
    // GRU
    std::vector<float> Wih, Whh, bih, bhh, Wp, bp;
    float gate = 0.f;
    float h[DYN_HID];
    i64 last_t = -1;

    void init(const GameInfo& gi) {
        encoder.init(gi);
        std::vector<unsigned char> bytes;
        unsigned bits=0, acc=0;
        size_t i=0, n=sizeof(packed)-1;
        while(i<n) {
            unsigned char b0=(unsigned char)packed[i];
            unsigned cp; int len;
            if((b0&0xE0)==0xC0){cp=b0&0x1F;len=2;}
            else if((b0&0xF0)==0xE0){cp=b0&0x0F;len=3;}
            else {cp=b0&0x07;len=4;}
            for(int k=1;k<len;++k) cp=(cp<<6)|(((unsigned char)packed[i+k])&0x3F);
            i+=(size_t)len;
            unsigned v=(cp>=0xE000)?(cp-0x1000):(cp-0x800);
            acc=(acc<<20)|v; bits+=20;
            while(bits>=8){bits-=8; bytes.push_back((unsigned char)((acc>>bits)&0xFF)); acc&=(1u<<bits)-1;}
        }
        const unsigned char* B=bytes.data(); size_t at=0;
        auto fr=[&](float* d,int n){std::memcpy(d,B+at,4*n);at+=4*n;};
        auto ir=[&](signed char* d,int n){std::memcpy(d,B+at,n);at+=n;};
        auto dq=[&](signed char q){return int(q);};

        std::vector<signed char> c1(m*256); ir(c1.data(),m*256);
        std::vector<float> s1(m); fr(s1.data(),m);
        std::vector<float> tb1(m); fr(tb1.data(),m);
        g1.resize(m); bt1.resize(m); fr(g1.data(),m); fr(bt1.data(),m);
        std::vector<signed char> c2(m*width); ir(c2.data(),m*width);
        std::vector<float> s2(m); fr(s2.data(),m);
        std::vector<float> tb2(m); fr(tb2.data(),m);
        g2.resize(m); bt2.resize(m); fr(g2.data(),m); fr(bt2.data(),m);
        std::vector<signed char> cr(nrows*width); ir(cr.data(),nrows*width);
        std::vector<float> sr(nrows); fr(sr.data(),nrows);
        std::vector<float> hb(nrows); fr(hb.data(),nrows);
        std::vector<signed char> ck(nrows*256); ir(ck.data(),nrows*256);
        std::vector<float> sk(nrows); fr(sk.data(),nrows);

        W1.resize(width*256);
        for(int j=0;j<m;++j){float sc=s1[j];
            for(int c=0;c<256;++c) W1[j*256+c]=sc*dq(c1[j*256+c]);
            for(int c=0;c<256;++c){int oc=order[c]; W1[(j+m)*256+c]=sc*dq(c1[j*256+oc])*sign[c];}}
        b1.resize(width); for(int j=0;j<width;++j) b1[j]=tb1[j%m];
        W2.resize(width*width);
        for(int j=0;j<m;++j){float sc=s2[j];
            for(int c=0;c<width;++c) W2[j*width+c]=sc*dq(c2[j*width+c]);
            for(int c=0;c<width;++c){int oc=(c+m)%width; W2[(j+m)*width+c]=sc*dq(c2[j*width+oc]);}}
        b2.resize(width); for(int j=0;j<width;++j) b2[j]=tb2[j%m];
        Wh.resize(86*width); Ws.resize(86*256); bh.resize(86);
        for(int k=0;k<86;++k){
            int r=slot_row[k], f=slot_flip[k]; float scr=sr[r];
            const signed char* row=cr.data()+r*width;
            const signed char* skrow=ck.data()+r*256; float scs=sk[r];
            float* dh=Wh.data()+k*width; float* ds=Ws.data()+k*256;
            if(f==0){ for(int c=0;c<width;++c) dh[c]=scr*dq(row[c]);
                      for(int c=0;c<256;++c) ds[c]=scs*dq(skrow[c]); }
            else if(f==1){ for(int c=0;c<m;++c){ dh[c]=scr*dq(row[m+c]); dh[m+c]=scr*dq(row[c]); }
                      for(int c=0;c<256;++c){int oc=order[c]; ds[c]=scs*dq(skrow[oc])*sign[c];} }
            else { for(int c=0;c<m;++c){ float hf=scr*0.5f*(dq(row[c])+dq(row[m+c])); dh[c]=dh[m+c]=hf; }
                   for(int c=0;c<256;++c){int oc=order[c]; ds[c]=scs*0.5f*(dq(skrow[c])+dq(skrow[oc])*sign[c]);} }
            bh[k]=hb[bias_row[k]];
        }

        // GRU weights
        std::vector<signed char> qi(DYN3*DYN_IN); ir(qi.data(),DYN3*DYN_IN);
        std::vector<float> si(DYN3); fr(si.data(),DYN3);
        Wih.resize(DYN3*DYN_IN);
        for(int j=0;j<DYN3;++j){float sc=si[j]; for(int c=0;c<DYN_IN;++c) Wih[j*DYN_IN+c]=sc*dq(qi[j*DYN_IN+c]);}
        std::vector<signed char> qh(DYN3*DYN_HID); ir(qh.data(),DYN3*DYN_HID);
        std::vector<float> sh(DYN3); fr(sh.data(),DYN3);
        Whh.resize(DYN3*DYN_HID);
        for(int j=0;j<DYN3;++j){float sc=sh[j]; for(int c=0;c<DYN_HID;++c) Whh[j*DYN_HID+c]=sc*dq(qh[j*DYN_HID+c]);}
        bih.resize(DYN3); fr(bih.data(),DYN3);
        bhh.resize(DYN3); fr(bhh.data(),DYN3);
        std::vector<signed char> qp(86*DYN_HID); ir(qp.data(),86*DYN_HID);
        std::vector<float> sp(86); fr(sp.data(),86);
        Wp.resize(86*DYN_HID);
        for(int k=0;k<86;++k){float sc=sp[k]; for(int c=0;c<DYN_HID;++c) Wp[k*DYN_HID+c]=sc*dq(qp[k*DYN_HID+c]);}
        bp.resize(86); fr(bp.data(),86);
        fr(&gate,1);
        for(int k=0;k<DYN_HID;++k) h[k]=0.f;
        last_t=-1;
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
    static void ln(const float* in,float* out,int n,int mp,const float* g,const float* b) {
        float mean=0,var=0;
        for(int j=0;j<n;++j)mean+=in[j]; mean/=n;
        for(int j=0;j<n;++j){float d=in[j]-mean;var+=d*d;} var/=n;
        float rstd=1.0f/std::sqrt(var+1e-5f);
        for(int j=0;j<n;++j){float y=(in[j]-mean)*rstd; out[j]=y*g[j%mp]+b[j%mp];}
    }
    static void silu(float* h,int n){for(int j=0;j<n;++j)h[j]=h[j]/(1+std::exp(-h[j]));}

    void forward(const float* x,float* out) {
        float h1[width],h2[width],tmp[width];
        for(int j=0;j<width;++j)h1[j]=b1[j]+dot(x,W1.data()+j*256,256);
        ln(h1,h1,width,m,g1.data(),bt1.data()); silu(h1,width);
        for(int j=0;j<width;++j)tmp[j]=b2[j]+dot(h1,W2.data()+j*width,width);
        ln(tmp,tmp,width,m,g2.data(),bt2.data()); silu(tmp,width);
        for(int k=0;k<86;++k)out[k]=bh[k]+dot(tmp,Wh.data()+k*width,width)+dot(x,Ws.data()+k*256,256);

        // ---- DynGRU ----
        float gi[DYN3], gh[DYN3];
        for(int j=0;j<DYN3;++j){float s=bih[j]; for(int c=0;c<DYN_IN;++c) s+=x[c]*Wih[j*DYN_IN+c]; gi[j]=s;}
        for(int j=0;j<DYN3;++j){float s=bhh[j]; for(int c=0;c<DYN_HID;++c) s+=h[c]*Whh[j*DYN_HID+c]; gh[j]=s;}
        float r[DYN_HID], z[DYN_HID], nn[DYN_HID];
        for(int k=0;k<DYN_HID;++k){
            r[k]=1.0f/(1+std::exp(-(gi[k]+gh[k])));
            z[k]=1.0f/(1+std::exp(-(gi[DYN_HID+k]+gh[DYN_HID+k])));
            nn[k]=std::tanh(gi[2*DYN_HID+k] + r[k]*gh[2*DYN_HID+k]);
        }
        for(int k=0;k<DYN_HID;++k) h[k]=(1.0f-z[k])*nn[k]+z[k]*h[k];
        float g=std::tanh(gate);
        if(g!=0.f){ for(int k=0;k<86;++k){float s=bp[k]; for(int c=0;c<DYN_HID;++c) s+=h[c]*Wp[k*DYN_HID+c]; out[k]+=g*s;} }
    }

    Action decide(const Obs& o) {
        if(o.t==0 || o.t<last_t){ for(int k=0;k<DYN_HID;++k) h[k]=0.f; }  // new episode
        last_t=o.t;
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
