#include "dart.hpp"
#include <bits/stdc++.h>
/* ENCODER */
/* MASKS */
dart::Action other(const dart::GameInfo&,const dart::Obs&);
struct Model {
    int width;
    std::array<std::vector<float>,3> weights,bias;
    void load(const char* file) {
        std::ifstream in(file,std::ios::binary);
        in.read(reinterpret_cast<char*>(&width),4);
        if(width<16 || width>768)throw std::runtime_error("Bad model width");
        int cells[]={256,width,width,86};
        for(int i=0;i<3;++i) {
            weights[i].resize(cells[i]*cells[i+1]);bias[i].resize(cells[i+1]);
            in.read(reinterpret_cast<char*>(weights[i].data()),weights[i].size()*4);
            in.read(reinterpret_cast<char*>(bias[i].data()),bias[i].size()*4);
        }
        if(!in)throw std::runtime_error("Incomplete model");
    }
    void forward(const float* x,float* output) const {
        float first[768],second[768];int dim[]={256,width,width,86};
        for(int k=0;k<3;++k){
            auto* y=k==0?first:(k==1?second:output);
            for(int j=0;j<dim[k+1];++j){
                float sum=bias[k][j];
                for(int i=0;i<dim[k];++i)sum+=x[i]*weights[k][j*dim[k]+i];
                y[j]=k==2?sum:sum/(1.f+std::exp(-sum));
            }
            x=y;
        }
    }
};
int main(int argc,char** argv){
    if(argc!=7)return 2;
    std::ifstream in(argv[1]);std::ostringstream buf;buf<<in.rdbuf();
    auto map=std::make_shared<dart::Map>();if(!in || !dart::parse_map(buf.str(),*map).empty())return 3;
    int seat=std::stoi(argv[3]);auto seed=std::stoull(argv[2]);std::mt19937_64 rng(seed*17+seat+std::stoull(argv[6]));
    Model net;net.load(argv[4]);
    bool sampling=std::string(argv[5])!="-";std::ofstream trace;
    if(sampling){trace.open(argv[5],std::ios::binary);if(!trace)return 4;}
    dart::Game game(dart::Config{},map,false,seed);dart::GameInfo gi[2];
    for(int s=0;s<2;++s){
        std::istringstream wire(dart::protocol_header(game.info_for(s,10,1000)));
        if(!dart::read_info(wire,gi[s]))return 5;
    }
    v8::Extractor enc;enc.init(gi[seat]);
    while(!game.over){
        dart::Action cmd[2];dart::Obs obs[2];
        for(int s=0;s<2;++s){std::istringstream wire(dart::protocol_step(game.observe(s)));
            if(!dart::read_obs(wire,gi[s],obs[s]))return 6;}
        const auto& o=obs[seat];
        float x[256]{},y[86];enc.extract(gi[seat],o,x);net.forward(x,y);
        movement::Choices m(gi[seat],o);
        float old=0;
        auto pick=[&](int offset,int n,const uint8_t* legal){
            double top=-1e30;int choice=0;
            for(int i=0;i<n;++i)if((!legal || legal[i]) && y[offset+i]>top){top=y[offset+i];choice=i;}
            if(!sampling)return choice;
            double mass[32],total=0;
            for(int i=0;i<n;++i){mass[i]=legal && !legal[i]?0.:std::exp(y[offset+i]-top);total+=mass[i];}
            double draw=std::generate_canonical<double,53>(rng)*total;
            for(int i=0;i<n;++i){draw-=mass[i];if(draw<0){choice=i;break;}}
            old+=float(std::log(mass[choice]/total));return choice;
        };
        uint8_t b[3];b[0]=pick(0,17,m.move);b[1]=pick(17,5,m.act);b[2]=0;
        if(b[1]==dart::A_THROW)b[2]=pick(22,32,nullptr);
        if(b[1]==dart::A_MELEE)b[2]=pick(54,16,nullptr);
        if(b[1]==dart::A_DASH)b[2]=pick(70,16,m.dash);
        cmd[seat]=m.decode(b[0],b[1],b[2]);cmd[1-seat]=other(gi[1-seat],obs[1-seat]);
        if(sampling){
            trace.write(reinterpret_cast<const char*>(x),sizeof(x));
            trace.write(reinterpret_cast<const char*>(m.move),17);
            trace.write(reinterpret_cast<const char*>(m.act),5);trace.write(reinterpret_cast<const char*>(m.dash),16);
            trace.write(reinterpret_cast<const char*>(b),3);trace.write(reinterpret_cast<const char*>(&old),4);
        }
        game.step(cmd);
    }
    std::cout<<game.winner<<" "<<game.t<<" "<<game.p[seat].cause<<" "<<game.p[1-seat].cause<<"\n";
}
