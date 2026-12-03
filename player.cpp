#include "dart.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <vector>

using namespace dart;

namespace {



using FeatureRow=std::array<double,30>;
struct RelativeView {
    double x,y,dx,dy;
    double along(double a,double b) const {return a*dx+b*dy;}
    double across(double a,double b) const {return b*dx-a*dy;}
};
inline RelativeView relativeView(const dart::Obs& o) {
    const auto &e=o.p[1-o.seat],&p=o.me();
    double x=p.x-e.x,y=p.y-e.y,r=std::max(1.,std::sqrt(x*x+y*y));
    return {double(e.x),double(e.y),x/r,y/r};
}
inline FeatureRow features(const dart::GameInfo& gi,const dart::Obs& o) {
    const int them=1-o.seat;
    const auto &e=o.p[them],&p=o.me();
    auto v=relativeView(o);
    FeatureRow f{};
    int i=0;
    auto add=[&](double z){f[i++]=std::clamp(z,-4.,4.);};
    add(v.along(p.x-e.x,p.y-e.y)/6000);
    add(v.along(e.vx,e.vy)/250); add(v.across(e.vx,e.vy)/250);
    add(v.along(p.vx,p.vy)/250); add(v.across(p.vx,p.vy)/250);
    add(v.along(e.ax,e.ay)/1000); add(v.across(e.ax,e.ay)/1000);
    add(e.st==dart::S_DASH); add(e.st==dart::S_STUN); add(e.st==dart::S_FREE);
    add(e.timer/8.); add(e.cd/20.); add(p.cd/20.);
    add(o.d[them].st==dart::D_HAND); add(o.d[o.seat].st==dart::D_HAND);
    add((o.d[them].st==dart::D_GROUND || dart::dart_flying(o.d[them].st)));
    add(v.along(o.d[them].x-e.x,o.d[them].y-e.y)/3500.);
    add(v.across(o.d[them].x-e.x,o.d[them].y-e.y)/3500.);
    add(v.along(gi.M().width()/2-e.x,gi.M().height()/2-e.y)/4000.);
    add(v.across(gi.M().width()/2-e.x,gi.M().height()/2-e.y)/4000.);
    for(int j=0;j<8;++j) {
        double angle=j*0.7853981633974483, a=std::cos(angle), b=std::sin(angle);
        double dx=v.dx*a-v.dy*b,dy=v.dy*a+v.dx*b,space=0;
        for(int k=1;k<=5;++k) {
            auto x=std::lround(e.x+dx*k*420),y=std::lround(e.y+dy*k*420);
            if(!dart::standable(gi,x,y,o.t+k) || dart::circle_hits_wall(gi.M(),gi.cfg.body_r,x,y)) break;
            space+=.2;
        }
        add(space);
    }
    add(p.st==dart::S_RECALL); add(std::min(1.,double(o.t)/gi.cfg.col_start));
    return f;
}

static constexpr float inputWeights[]={
    0.202375f,0.417606f,0.571710f,-0.458262f,-0.328271f,-0.048555f,-0.275899f,0.762407f,
    0.369383f,0.176642f,0.305833f,-0.066436f,-0.307635f,0.030036f,0.410421f,0.018080f,
    0.034848f,0.020169f,-0.262668f,0.055939f,0.361986f,0.456555f,0.016791f,0.400475f,
    0.332842f,-0.409954f,-0.190105f,0.301558f,0.607006f,-0.423121f,0.060340f,-0.115646f,
    -0.726743f,0.597983f,-0.450026f,-0.081812f,0.187652f,-0.245558f,-0.001268f,0.189166f,
    0.138463f,0.087136f,-0.171315f,-0.135824f,-0.060085f,0.536286f,0.004764f,0.336215f,
    -0.188762f,0.172378f,0.114109f,-0.374087f,0.066002f,0.484437f,-0.010956f,-0.493199f,
    -0.179873f,0.028427f,0.055509f,0.058604f,-0.267177f,0.174331f,-0.176795f,-0.280111f,
    0.191488f,-0.376908f,-0.204740f,0.310029f,-0.287631f,0.161613f,0.051725f,0.190840f,
    -0.196400f,-0.292021f,0.444778f,-0.156042f,-0.027221f,0.455617f,0.301293f,-0.368829f,
    -0.217132f,0.615681f,0.103460f,-0.195056f,0.181677f,0.755224f,0.901827f,-0.327409f,
    0.610038f,0.117314f,0.120773f,0.065501f,0.254002f,0.148385f,0.583979f,0.046949f,
    0.558121f,0.059631f,0.166000f,-0.051663f,-0.272645f,0.207854f,-0.059095f,-0.386176f,
    -0.450408f,-0.019087f,-0.050781f,-0.235487f,0.044494f,1.052495f,0.409807f,-0.463942f,
    0.314778f,0.060642f,-0.393121f,-0.048496f,0.000901f,0.790786f,0.859340f,0.065651f,
    0.371008f,-0.353158f,0.423196f,-0.169228f,-0.199458f,-0.015207f,-0.998769f,-0.034989f,
    -0.022036f,0.076295f,0.005163f,-0.043789f,0.332827f,0.389038f,-0.046565f,-0.042580f,
    0.013294f,-0.100010f,0.192038f,0.108075f,-0.001120f,-0.470485f,-0.423989f,0.511792f,
    0.140436f,0.011105f,0.112185f,-0.463887f,-0.428655f,0.334348f,-0.231226f,-0.029056f,
    0.226142f,-0.084392f,-0.024490f,-0.404808f,0.622008f,0.189477f,0.057589f,0.048573f,
    -0.083093f,-0.043786f,-0.009065f,-0.226682f,0.047757f,-0.027562f,0.039144f,0.020294f,
    -0.662408f,0.092660f,0.058036f,0.056088f,0.474912f,-0.090577f,0.028445f,-0.154764f,
    -0.007429f,0.612788f,-0.323269f,-0.131822f,-0.482341f,-0.120707f,0.233363f,0.002261f,
    0.260261f,-0.018608f,-0.141918f,0.290706f,-0.134836f,-0.285846f,-0.108290f,-0.022729f,
    0.275936f,-0.127175f,0.145355f,0.189959f,0.596833f,0.110517f,-0.224490f,0.183863f,
    -0.181084f,-0.584127f,0.344941f,0.441882f,-0.066402f,0.063045f,0.198399f,0.341306f,
    -0.054847f,0.394469f,-0.121760f,-0.159088f,0.342650f,0.336068f,-0.149268f,-0.302132f,
    -0.192843f,0.017860f,0.098738f,0.040140f,0.570468f,-0.114275f,-0.273153f,0.095211f,
    0.775607f,-0.257004f,-0.246307f,-0.209198f,-0.579219f,-0.524038f,0.213243f,-0.225665f,
    -0.049847f,-0.227576f,-0.292719f,0.187401f,0.291716f,0.223968f,0.139570f,-0.163360f,
    -0.519104f,-0.182941f,0.487170f,0.477995f,0.605779f,0.690220f,0.052404f,-0.549488f,
    0.348519f,-0.274246f,0.305579f,-0.367490f,0.080146f,-0.502699f,-1.175590f,-0.130189f,
    0.056006f,-0.878809f,0.374646f,-0.645392f,-0.124752f,-0.497844f,0.294884f,0.801042f,
    0.292074f,0.025425f,0.936609f,-1.039714f,-0.157159f,0.099531f,0.508411f,0.343990f,
    0.298385f,-0.265967f,-0.630361f,0.065650f,-0.685246f,-0.443158f,-0.613704f,0.784921f,
    -0.177554f,-0.120549f,0.849104f,-0.127476f,-0.115008f,-0.373867f,0.283040f,0.282829f,
    -0.302403f,0.858132f,0.439496f,-0.014430f,-0.180748f,-0.083086f,-0.965444f,-0.510243f,
    -0.779662f,-0.715788f,-0.272626f,-0.392549f,0.468290f,0.982351f,0.774905f,-0.850336f,
    0.916394f,-0.890723f,0.489152f,1.501522f,-0.440376f,-0.744535f,-0.443852f,-1.225065f,
    0.029940f,-0.520538f,0.478388f,1.231422f,-0.076287f,-0.002974f,-0.916177f,-0.911179f,
    -0.329950f,-0.850673f,0.204081f,0.282886f,0.950282f,-0.214696f,0.024533f,1.956831f,
    -0.276541f,0.248586f,0.145520f,0.191192f,0.083686f,-1.149267f,-1.731746f,-0.764123f,
    -0.183306f,-0.238266f,0.027553f,0.298452f,-0.002726f,0.331197f,0.259127f,0.081588f,
    -0.746325f,-0.512419f,0.698179f,0.192531f,-0.141742f,-0.007777f,0.168428f,-0.266884f,
    0.299488f,0.148340f,0.334967f,0.168486f,-0.409272f,0.322826f,-0.938190f,0.173937f,
    0.226728f,-0.645743f,0.614512f,0.195219f,0.215437f,0.619959f,0.172980f,0.288592f,
    0.102945f,0.823001f,1.105415f,-0.290901f,-0.088897f,1.099035f,-0.122163f,-1.209036f,
    0.456303f,-0.107201f,0.597976f,0.148425f,-0.300814f,0.399258f,0.290438f,-0.759041f,
    0.607807f,-0.466097f,0.227963f,-0.946449f,0.268976f,-0.194045f,-0.017564f,0.072442f,
    1.032995f,-0.168783f,-0.921070f,-0.686686f,0.408780f,-0.003816f,1.496709f,0.274511f,
    -0.574222f,-0.305485f,-0.579838f,1.072428f,0.676608f,-1.202069f,0.493592f,0.683639f,
    -0.312065f,1.236971f,0.013562f,0.216283f,-0.275331f,0.528923f,0.185003f,-0.254473f,
    0.674708f,0.075341f,-0.212953f,-0.359622f,-0.231982f,0.041222f,-1.182472f,-0.366686f,
    -0.375832f,0.396526f,0.437066f,0.451539f,-0.971193f,-0.519019f,0.503718f,-0.035118f,
    -0.432788f,-0.145174f,-0.092259f,-0.006424f,0.078111f,-0.094143f,0.002906f,0.052235f,
    -0.016235f,0.114504f,0.280247f,0.233089f,-0.265853f,-0.202103f,0.301582f,-0.028566f,
    0.013913f,-0.303417f,0.210282f,0.335110f,0.150598f,0.063297f,0.193849f,-0.176934f,
    0.051895f,-0.124159f,0.225141f,-0.329309f,-0.081105f,0.138746f,0.518966f,0.244008f,
    0.045994f,-0.112601f,0.174388f,-0.102982f,0.084283f,-0.020872f,0.110091f,-0.182295f,
    0.292180f,-0.146545f,0.207038f,0.581511f,0.278860f,0.011295f,-0.060530f,0.187292f,
    -0.463133f,0.326834f,-0.004896f,-0.006990f,0.278493f,-0.985681f,0.177178f,0.819404f,
    -0.329056f,-0.448181f,0.042307f,-0.273272f,-0.163947f,-0.123344f,1.271739f,0.027367f,
    -0.426926f,0.578554f,0.512381f,0.795915f,-0.242870f,-0.346700f,-0.068302f,-1.651751f,
    -0.038663f,0.881428f,-0.730200f,-0.254034f,-0.297610f,0.392035f,0.085858f,0.294657f,
    -0.416486f,-0.769809f,-1.016816f,-0.049361f,0.303790f,-0.464967f,-0.373568f,0.174823f,
    -0.903727f,-0.338749f,-0.900773f,0.327606f,0.488781f,0.752739f,-0.169529f,-0.197333f,
    0.365417f,0.540589f,-0.059580f,0.265068f,0.078659f,-0.368406f,-0.589208f,0.044224f,
    0.174100f,0.372133f,0.140844f,0.244719f,-1.092560f,-0.080349f,0.291345f,-0.045182f,
    -0.264432f,-0.104888f,0.054959f,0.932316f,0.383156f,0.153619f,-0.233630f,-0.096479f,
    0.342558f,-0.513000f,0.033372f,-0.104481f,-0.052511f,1.069750f,0.315418f,0.378407f,
    -0.792114f,0.297467f,0.815129f,0.009661f,0.423625f,0.038464f,0.844212f,-1.265207f,
    -0.283281f,-0.124595f,0.281917f,-0.182575f,0.192956f,0.217562f,0.568169f,-0.338992f,
    -0.304871f,-0.193845f,-0.162914f,-0.302309f,0.233332f,-0.734620f,0.006923f,0.117608f,
    -0.148062f,0.224339f,-0.062874f,0.316318f,0.309359f,-0.105037f,-0.268951f,-0.333185f,
    -0.029034f,0.105307f,0.058195f,0.013867f,0.378586f,0.477108f,-0.158612f,-0.325163f,
    -0.099428f,0.632871f,-0.004021f,0.295401f,-0.494684f,0.310912f,0.318596f,-0.215064f,
    0.387601f,-0.431668f,-0.011555f,-0.019037f,0.945457f,0.025620f,-0.304132f,-0.229935f,
    -0.525074f,-0.035281f,-0.138918f,-0.437364f,0.436019f,0.738742f,0.060597f,-0.025045f,
    -0.175741f,-0.312990f,-0.127920f,-0.093121f,0.101378f,0.120399f,-0.132836f,0.149037f,
    0.156025f,-0.085301f,0.193598f,-0.320291f,0.427249f,-0.147343f,-0.401799f,-0.496112f,
    0.401485f,-0.287035f,-0.260105f,0.052939f,-0.351635f,0.184781f,0.159731f,-0.020083f,
    -0.290632f,0.426851f,0.471906f,0.180079f,0.169486f,0.237992f,-0.047677f,0.100232f,
    -0.174198f,0.435034f,0.536663f,0.173630f,-0.085729f,0.226987f,-0.139073f,0.184546f,
    0.611193f,-0.081947f,0.159998f,0.160150f,-0.000299f,0.096174f,-0.173282f,0.032069f,
    -0.445748f,0.019991f,-0.236271f,-0.065036f,-0.123366f,0.237001f,-0.221681f,-0.342552f,
    0.109402f,1.121322f,0.330182f,0.087728f,-0.649686f,-0.159986f,-0.053010f,-0.203999f,
    -0.211657f,-0.427354f,-0.588456f,-0.292427f,-0.193953f,0.164990f,0.401397f,-0.089862f,
    0.072853f,0.467372f,0.339871f,0.282613f,0.078645f,0.076881f,0.005266f,0.336663f,
    -0.109979f,0.036058f,0.471862f,-0.220952f,0.094617f,-0.021642f,0.699289f,0.074012f,
    -0.279579f,-0.010606f,0.153674f,-0.340548f,-0.070311f,-0.211907f,0.226385f,-0.231646f,
    0.199652f,0.122821f,0.351616f,0.095456f,0.477570f,-0.436527f,0.154093f,0.335499f,
    -0.024784f,0.074616f,-0.082586f,0.056088f,0.270703f,0.267762f,0.167574f,0.222443f,
    -0.190376f,-0.162843f,-0.068618f,-0.269723f,0.205093f,0.035045f,0.238371f,-0.152960f,
    0.077652f,-0.603032f,0.249447f,-0.030300f,-0.308451f,-0.086987f,0.230613f,0.286262f,
    0.812490f,-0.250130f,-0.079197f,0.102644f,0.329578f,-0.025643f,-0.025922f,0.029712f,
    -0.470569f,-0.245604f,0.117960f,1.002885f,-0.002008f,0.154072f,0.537238f,0.869066f,
    -0.163892f,0.277619f,0.301379f,0.128702f,0.048847f,-0.708452f,0.015310f,0.472624f,
    0.062440f,-0.479411f,-0.251295f,-0.073763f,0.926746f,-0.275535f,0.030457f,-0.281502f,
    -0.339656f,0.017919f,-0.100659f,-0.825459f,0.233727f,0.024795f,0.198141f,-1.537071f,
    -0.874894f,0.009542f,0.029623f,0.056261f,-0.240468f,-0.152119f,0.199158f,0.161151f,
    0.659328f,-0.178682f,0.013594f,-0.019631f,0.384090f,0.029674f,-0.188060f,0.252908f,
    0.001386f,-0.180348f,-0.057767f,0.587701f,-0.336544f,0.473720f,-0.379317f,0.086056f,
    -0.160124f,-0.295673f,-0.265203f,0.266151f,-0.641199f,0.121568f,1.075866f,0.362260f,
    0.306223f,-0.445823f,-0.007075f,-0.160840f,-0.478241f,0.012347f,-0.010952f,-0.417832f,
    -0.626879f,0.370190f,0.173147f,0.213620f,0.273751f,0.365730f,-0.204340f,0.888608f,
    -0.137301f,0.235702f,-0.032561f,-0.010622f,-0.126789f,-0.495167f,-0.196580f,-0.271863f,
    -0.262109f,0.481692f,0.100911f,0.530504f,0.366822f,0.232424f,-0.326617f,0.253713f,
    -0.087189f,0.345906f,0.246050f,0.173581f,-1.736625f,0.899788f,-0.279505f,0.353128f,
    0.343530f,1.212202f,1.051024f,0.425029f,0.222333f,0.130216f,-0.389113f,0.288630f,
    0.007515f,-0.426886f,0.100595f,0.272123f,0.385622f,0.860926f,-0.228927f,0.442018f,
    -0.027724f,0.345573f,0.106374f,0.118898f,0.144779f,0.226774f,-0.454958f,0.121766f,
    0.083000f,-0.213823f,-0.896204f,0.130613f,0.385124f,-0.542523f,0.369058f,-0.542684f,
    0.648125f,-0.236664f,-0.976819f,0.472396f,0.247237f,0.251459f,-0.176958f,-0.192246f,
    0.093170f,0.672963f,-0.245386f,0.104913f,0.030992f,0.204900f,0.906843f,0.442293f,
    -1.383376f,-1.649672f,-0.313268f,-1.566594f,-0.509017f,-0.109494f,-1.217869f,-1.298823f,
    0.464557f,-0.012953f,-1.256380f,-0.787214f,-0.429868f,-0.277632f,-0.280698f,0.063502f,
    0.830250f,-0.196183f,-1.550015f,-1.166650f,0.377231f,0.840902f,-0.277956f,0.219226f,
    0.637226f,0.172355f,0.130667f,0.178876f,-0.199572f,-1.535369f,0.381766f,-0.267489f,
    0.140795f,-0.604880f,-0.018141f,0.386926f,0.977292f,-0.156499f,-1.259225f,-0.023451f,
    0.396095f,-2.330246f,0.851547f,-0.504389f,0.095884f,0.652222f,0.507638f,-0.958412f,
    0.012239f,0.358339f,-0.117894f,0.169753f,-0.072591f,-0.242576f,0.134132f,-0.525873f,
    0.242320f,0.754085f,-0.693293f,-0.313960f,-0.334664f,0.105181f,-0.113250f,-0.048980f,
    -0.300934f,-0.266978f,-0.496353f,-0.145026f,-0.211518f,-0.350622f,-0.171207f,0.028292f,
    -0.197884f,0.205260f,0.301772f,-0.143132f,-0.290804f,-0.288481f,-0.314868f,-0.221153f,
    0.272701f,0.098235f,0.227232f,-0.324879f,0.014666f,0.387842f,-0.113358f,-0.114217f,
    0.109882f,-0.350365f,-0.048798f,-0.237686f,0.088357f,-0.252890f,0.226966f,-0.407205f,
    0.041107f,-0.607444f,-0.670857f,0.212212f,0.178101f,-0.020204f,-0.351214f,-0.020705f,
    -0.209251f,0.242644f,-0.355057f,-0.187243f,0.304920f,-0.009173f,0.023378f,-0.143625f,
    -0.177915f,-0.444960f,-0.190989f,-0.358595f,0.133908f,-0.076822f,-0.283911f,-0.261715f,
    -0.296737f,-0.157257f,0.071354f,-0.077607f,-0.065102f,-0.339377f,-0.137631f,-0.109053f,
    -0.038035f,-0.044989f,0.116612f,-0.095377f,0.360420f,-0.181694f,-0.171369f,0.178929f,
    0.312140f,-0.111624f,0.405450f,-0.129677f,0.078409f,0.462847f,-0.167691f,-0.362369f,
    0.568757f,-0.418936f,-0.146449f,0.427357f,0.036926f,0.643396f,-0.242862f,0.285056f,
    -0.035435f,0.013703f,-0.406946f,-0.112963f,0.660899f,-0.163700f,0.425842f,0.016744f,
    -0.128195f,0.501366f,-0.528191f,-0.659887f,-0.045155f,-0.005396f,-0.258732f,-0.483403f,
    -0.197437f,0.608714f,0.008987f,0.329031f,0.277201f,-0.177901f,-0.330944f,-0.298176f,
    0.288456f,0.027492f,-0.017249f,0.134016f,-0.083985f,-0.120325f,-0.466486f,-0.210616f,
    -0.000065f,0.128080f,-0.005469f,-0.189336f,0.338812f,-0.058229f,0.225854f,-0.731245f,
    -0.075192f,0.181696f,-0.451130f,-0.268212f,0.122942f,0.030257f,0.031502f,-0.123762f,
    0.226124f,0.188169f,-0.100865f,-0.299573f,-0.276990f,-0.187186f,0.136481f,-0.043179f,
    0.382621f,0.112459f,0.023471f,-0.379656f,-0.281765f,-0.104207f,-0.095776f,-0.218123f,
    0.004599f,0.166008f,-0.143124f,0.136963f,0.098991f,-0.056573f,-0.482140f,-0.387908f,
    0.384712f,0.002870f,-0.385314f,0.349469f,0.129341f,0.019658f,-0.167731f,-0.465868f,
    0.049819f,-0.464206f,0.163346f,-0.321965f,-0.070544f,0.296623f,-0.503588f,-0.131851f,
    0.228508f,0.199963f,-0.010766f,-0.042318f,-0.017988f,-0.111697f,-0.258905f,-0.100918f,
    0.025966f,0.236081f,0.681393f,-0.197070f,-0.048435f,-0.027571f,-0.133843f,-0.159931f,
    -0.312817f,0.454759f,-0.094174f,0.103742f,-0.086151f,0.216612f,0.003490f,-0.193100f,
    0.155948f,0.021918f,-0.121261f,0.002523f,-0.049219f,0.066325f,-0.380248f,-0.114955f,
    -0.076629f,0.036395f,-0.021053f,-0.009999f,0.007257f,0.370783f,0.323707f,0.282969f,
    -0.493536f,0.025027f,-0.096651f,-0.148698f,-0.132524f,0.296976f,-0.063034f,0.276486f,
    0.534382f,0.373935f,0.092227f,0.595338f,-0.028095f,-0.441656f,0.083350f,-0.296172f,
    -0.092944f,0.128004f,-0.100395f,0.147208f,0.685623f,-0.455129f,0.064719f,-0.002956f,
    -0.643979f,-0.283034f,0.396324f,-0.212709f,-0.237324f,0.073085f,-0.093700f,0.013084f,
    0.222114f,-0.271322f,-0.045218f,-0.039413f,-0.193924f,0.119070f,-0.528526f,-0.050980f,
    -0.294195f,0.281857f,-0.577235f,-0.378524f,-0.299630f,0.357722f,0.388041f,0.017821f,
    -0.220783f,0.358243f,-0.223263f,0.302477f,-0.227845f,-0.155867f,0.003119f,-0.093992f,
    -0.173469f,-0.185024f,0.259009f,0.181601f,0.025298f,-0.135633f,0.074083f,-0.467325f,
    0.065224f,0.368254f,-0.348935f,-0.055535f,0.215818f,0.008722f,0.354370f,0.233317f,
    -0.353489f,-0.218461f,-0.087559f,0.262059f,-0.281083f,0.006422f,-0.362274f,0.184706f,
    0.091986f,0.180908f,0.330665f,-0.205879f,-0.225327f,0.143688f,-0.012906f,-0.072230f,
    0.097425f,0.318773f,-0.051449f,-0.255667f,-0.302338f,0.075283f,0.307571f,-0.223138f,
    0.008982f,0.249653f,-0.427087f,0.424240f,0.338243f,-0.295175f,-0.100467f,0.070779f,
    -0.378973f,0.139247f,-0.329700f,0.098881f,-0.370820f,0.063430f,0.323750f,-0.090082f,
    -0.606924f,0.177947f,-0.425417f,-0.149197f,-0.018308f,-0.065571f,0.091215f,0.248329f,
    0.014739f,-0.186556f,0.020969f,-0.183504f,0.156040f,-0.441109f,0.201350f,-0.413467f,
    -0.576612f,0.296564f,-0.211906f,0.158864f,-0.306888f,0.112651f,-0.345829f,-0.117060f,
    0.100389f,0.197624f,-0.177642f,-0.029596f,0.175441f,-0.008970f,0.325150f,-0.531967f,
    0.656681f,0.194279f,0.278468f,-0.070176f,-0.366489f,-0.337125f,-0.064894f,-0.680794f,
    0.340205f,-0.945201f,-0.408083f,-0.548864f,0.896528f,-0.894138f,0.069727f,-0.042505f,
    0.082267f,0.387016f,-0.202159f,-0.287375f,0.517239f,0.213547f,-0.415945f,1.122145f,
    0.345208f,-0.359585f,-0.365149f,0.130229f,-0.098391f,-0.125958f,0.161847f,-0.469144f,
    -0.713667f,-0.453482f,-0.074958f,-0.314964f,-0.468468f,-0.202563f,-0.189015f,-0.223858f,
    -0.356253f,0.120429f,-0.692019f,-0.345437f,-0.286753f,0.160771f,0.117484f,0.159685f,
    0.528720f,-0.586219f,0.487270f,0.030327f,-0.020804f,0.545139f,-0.465317f,0.029045f,
    0.367423f,0.070632f,-0.271077f,1.015361f,0.040877f,0.131351f,0.317787f,-0.565676f,
    0.006457f,-0.033088f,0.578152f,0.045604f,1.584412f,0.430807f,0.498355f,0.106523f,
    -0.024233f,-0.491916f,0.414610f,-0.518307f,-0.144702f,-0.321532f,0.381586f,-0.252725f,
    -0.298202f,0.805399f,0.433267f,0.127675f,-0.202160f,0.233060f,-0.072647f,0.021726f,
    1.236367f,-0.560599f,-0.399977f,-0.907147f,-0.103694f,0.266151f,-0.028806f,-0.381672f,
    0.173717f,0.328950f,-0.036636f,-0.176062f,-0.316249f,-0.124512f,-0.133820f,0.340124f,
};
static constexpr float hiddenBias[]={
    0.050723f,-0.153689f,-0.079968f,0.144679f,0.254823f,-0.097798f,0.048199f,-0.079385f,
    0.253590f,0.062684f,-0.039462f,-0.021133f,0.280687f,-0.141657f,-0.153250f,0.109398f,
    -0.007119f,-0.121169f,-0.006855f,-0.111433f,0.104246f,0.061823f,0.229266f,-0.158308f,
    -0.451062f,-0.071464f,-0.045944f,-0.040248f,-0.119500f,0.153800f,0.157437f,0.046927f,
    0.365940f,-0.105868f,0.172961f,0.125853f,0.225795f,-0.016197f,0.121389f,0.110162f,
    -0.007142f,-0.258426f,-0.099237f,0.107897f,-0.186375f,-0.105931f,-0.203575f,0.215110f,
};
static constexpr float outputWeights[]={
    -0.214889f,0.026522f,-0.198005f,-0.305199f,-0.094500f,-0.644859f,-0.037250f,-0.486555f,
    -0.002381f,-0.407901f,-0.023058f,-0.739316f,-0.070245f,-0.613270f,-0.067648f,-0.366633f,
    0.156599f,0.279304f,0.282410f,0.282374f,0.421636f,-0.147541f,0.532629f,-0.371960f,
    -0.144548f,0.407111f,-0.218710f,0.702742f,-0.291165f,0.426254f,-0.411743f,0.116062f,
    -0.005343f,-0.207049f,-0.189116f,-0.267853f,-0.407074f,-0.064965f,-0.563851f,0.043124f,
    -0.249372f,0.072663f,-0.438418f,0.129344f,-0.526052f,0.006680f,-0.544241f,-0.195092f,
    0.012630f,-0.143215f,0.254364f,-0.327563f,0.405862f,-0.287328f,0.457612f,-0.132401f,
    0.326310f,0.271916f,0.511799f,0.371296f,0.596155f,0.382620f,0.638492f,0.375919f,
    -0.205939f,-0.165161f,-0.372329f,-0.215420f,-0.527274f,-0.016742f,-0.504922f,0.189969f,
    -0.189062f,-0.053648f,-0.248475f,-0.228259f,-0.217787f,-0.380304f,-0.008485f,-0.381743f,
    0.357733f,-0.194657f,0.517002f,-0.411932f,0.605690f,-0.230219f,0.616384f,0.063896f,
    -0.031935f,-0.004989f,-0.153717f,-0.069089f,-0.157070f,-0.361249f,-0.150278f,-0.455925f,
    -0.261139f,0.227685f,-0.459636f,0.403093f,-0.644232f,0.543902f,-0.693294f,0.641392f,
    0.102698f,0.154465f,0.128552f,0.236013f,0.200635f,0.387265f,0.227860f,0.536685f,
    0.406483f,-0.112092f,0.492167f,-0.111925f,0.549680f,-0.030537f,0.625317f,0.028339f,
    -0.077122f,-0.142799f,0.004985f,-0.209279f,0.087189f,-0.381429f,0.193479f,-0.480605f,
    -0.125809f,-0.279865f,-0.171566f,-0.431994f,-0.154634f,-0.229355f,-0.240546f,-0.126945f,
    -0.129928f,-0.073467f,-0.355227f,0.077655f,-0.626246f,-0.007984f,-0.685438f,-0.038735f,
    0.111208f,0.426247f,0.113990f,0.506294f,0.076385f,0.039614f,0.131918f,-0.297443f,
    0.030463f,0.392834f,-0.070832f,0.566124f,-0.180751f,0.408926f,-0.137432f,0.295528f,
    -0.262958f,-0.340177f,-0.197987f,-0.380237f,-0.031884f,-0.171124f,0.167323f,-0.206051f,
    -0.048914f,0.033114f,-0.085153f,-0.358976f,-0.154139f,-0.570105f,-0.134965f,-0.396532f,
    -0.003382f,0.430423f,-0.040189f,0.419812f,-0.041463f,0.149391f,-0.030943f,0.296334f,
    -0.405628f,0.145257f,-0.313437f,0.260164f,-0.190469f,0.286846f,0.022904f,0.430319f,
    0.139490f,0.089154f,0.222796f,0.188491f,0.282032f,0.325136f,0.318222f,0.426388f,
    0.142952f,-0.014583f,0.231904f,-0.123643f,0.373546f,-0.397068f,0.438837f,-0.401427f,
    0.308479f,0.091230f,0.452752f,0.233745f,0.553553f,0.326363f,0.657283f,0.346350f,
    -0.316440f,0.086185f,-0.182139f,0.452913f,-0.094015f,0.542703f,-0.065046f,0.349217f,
    0.107043f,0.127190f,0.229496f,0.267466f,0.384126f,0.192335f,0.495484f,0.062793f,
    -0.209421f,-0.344351f,-0.297696f,-0.405112f,-0.308442f,-0.290225f,-0.270006f,-0.310452f,
    0.157674f,0.000110f,0.079443f,-0.204252f,0.108710f,-0.499950f,0.128441f,-0.281109f,
    -0.017334f,-0.381332f,-0.023210f,-0.436980f,-0.080430f,-0.189022f,-0.164416f,-0.205658f,
    -0.244636f,-0.017001f,-0.449102f,-0.146801f,-0.666102f,-0.237097f,-0.782007f,-0.217439f,
    0.240514f,-0.103866f,0.261505f,-0.133783f,0.250450f,-0.274011f,0.046522f,-0.350520f,
    -0.374541f,0.096513f,-0.547302f,0.031942f,-0.755295f,-0.067645f,-0.875072f,-0.024849f,
    -0.176130f,-0.066370f,-0.341948f,-0.182195f,-0.500950f,-0.052077f,-0.572596f,0.075220f,
    0.034570f,0.031420f,0.148739f,-0.093681f,0.232508f,-0.435684f,0.333690f,-0.525584f,
    0.194586f,-0.060205f,0.255291f,0.172309f,0.323264f,0.350294f,0.350848f,0.219107f,
    -0.241676f,0.056522f,-0.414232f,0.060081f,-0.573248f,-0.105549f,-0.541773f,-0.260883f,
    -0.150492f,-0.339529f,-0.111203f,-0.492880f,-0.123213f,-0.564348f,-0.145558f,-0.552082f,
    0.131908f,-0.213453f,0.359964f,-0.266112f,0.424858f,-0.185200f,0.478533f,-0.152730f,
    0.000783f,-0.464021f,0.065122f,-0.782690f,0.077173f,-0.451568f,0.122035f,-0.138383f,
    0.271540f,0.153323f,0.312416f,0.223205f,0.270480f,-0.002148f,0.302208f,-0.013525f,
    -0.023003f,-0.130182f,-0.100757f,-0.273538f,-0.171836f,-0.092609f,-0.257296f,0.242091f,
    0.128016f,0.060907f,0.323126f,0.155073f,0.417072f,0.169355f,0.437050f,0.156021f,
    0.018898f,0.155485f,-0.023629f,0.452648f,0.073629f,0.448975f,0.150216f,0.296021f,
    0.170390f,0.025114f,0.319746f,0.199136f,0.355972f,0.391241f,0.340796f,0.393816f,
    -0.192363f,0.021870f,-0.256818f,0.471790f,-0.346206f,0.533325f,-0.453630f,0.033297f,
};
static constexpr float outputBias[]={
    -0.298800f,-0.005091f,-0.192957f,-0.052451f,-0.089469f,-0.025554f,0.009168f,0.070964f,
};

struct V {
    double x = 0, y = 0;
    V operator+(V b) const { return {x+b.x,y+b.y}; }
    V operator-(V b) const { return {x-b.x,y-b.y}; }
    V operator*(double k) const { return {x*k,y*k}; }
    double length() const { return std::sqrt(x*x+y*y); }
    V unit() const { double n=length(); return n>0.1 ? *this*(1/n) : V{}; }
    V side() const { return {-y,x}; }
};
V xy(const Player& p) { return {double(p.x),double(p.y)}; }
V xy(const Dart& d) { return {double(d.x),double(d.y)}; }
V velocity(const Player& p) { return {double(p.vx),double(p.vy)}; }
double dist(V a,V b) { return (a-b).length(); }
double near(double distance,double radius) { return std::max(0.,1.-distance/radius); }
Action command(V movement,int type=A_NONE,V aim={}) {
    Action a;
    movement=movement.unit()*1100; aim=aim.unit()*1100;
    a.mx=std::lround(movement.x); a.my=std::lround(movement.y);
    a.act=type; a.ax=std::lround(aim.x); a.ay=std::lround(aim.y);
    return a;
}

struct Frame { Player body; Dart disc; Action action; };
struct Candidate { V walk, aim; int type=A_NONE; };
struct Bot {
    // Selection among tactical profiles is fixed before the match.
    int opening=0;
    static int selectOpening(const GameInfo& game) {
        const auto& terrain=game.M().c;
        switch(std::count(terrain.begin(),terrain.end(),C_PIT)) {
            case 424: return 1; // twinlakes
            case 344: return 1; // yinyang
            case 256: return 7; // stonecircle
            case 416: return 4; // skybridge
            case 220: return 0; // ruins
            case 312: return 0; // icefloes
            default: return 0;
        }
    }
    bool openingDone=false;
    // Some arenas reward good cover; the thin ice map punishes an optimistic single forecast.
    bool scoreCover=false, requireConsensus=false;
    int profile=0;
    int chooseProfile(const GameInfo& game) const {
        const auto& tiles=game.M().c;
        switch(std::count(tiles.begin(),tiles.end(),C_PIT)) {
            case 424: return 4; // twinlakes
            case 344: return 4; // yinyang
            case 256: return 3; // stonecircle
            case 416: return 2; // skybridge
            case 220: return 5; // ruins
            case 312: return 0; // icefloes
            default: return 0;
        }
    }
    std::array<V,5> forecasts{};
    struct MotionGuess {
        std::array<V,3> expert;
        int group=0, stamp=-1;
    };
    MotionGuess pending[32][4]{};
    double meanError[4][4][3]{};
    int samples[4][4]{};
    V residual[4][4]{};
    bool learned=false;
    // A prediction is scored only when the matching delayed observation arrives.
    // All measurements live inside this match and are indexed by time and motion class.
    void calibrate(const Obs& o) {
        int delay=int(gi->cfg.delay);
        const Player& e=o.p[them];
        V real=xy(e);
        int group=e.st==S_DASH ? 2:(e.st==S_FREE ? (velocity(e).length()>100 ? 1:0):3);
        for(int n=0;n<4;++n) {
            int due=tick-delay-4*n;
            if(due>=0) {
                const auto& old=pending[due%32][n];
                if(old.stamp==due) {
                    int family=old.group;
                    int count=++samples[family][n];
                    double alpha=1./std::min(18,count);
                    for(int k=0;k<3;++k) {
                        double& loss=meanError[family][n][k];
                        loss+=alpha*(std::min(3800.,dist(real,old.expert[k]))-loss);
                    }
                    V error=real-old.expert[0];
                    double len=error.length();
                    if(len>1900) error=error*(1900./len);
                    residual[family][n]=residual[family][n]*(1-alpha)+error*alpha;
                }
            }
            auto& next=pending[tick%32][n];
            next.stamp=tick; next.group=group; next.expert[0]=forecasts[n+1];
            next.expert[1]=real; next.expert[2]=real;
            V v=velocity(e);
            int horizon=delay+4*n;
            for(int j=0;j<horizon;++j) {
                V nextPos=next.expert[1]+v;
                if(!ground(nextPos,tick-delay+j)) break;
                next.expert[1]=nextPos;
                if(e.st==S_DASH && j>=e.timer-gi->cfg.dash_post-1) v=v.unit()*gi->cfg.run_v;
                if(e.st==S_STUN) v=v*(gi->cfg.kick_keep*.001);
            }
            int count=samples[group][n];
            if(count<3) continue;
            double total=0;
            V estimate{};
            double scale=280+80*n;
            for(int k=0;k<3;++k) {
                double w=(k==0?5.:1.)*std::exp(-meanError[group][n][k]/scale);
                estimate=estimate+next.expert[k]*w;
                total+=w;
            }
            double trust=std::min(1.,count/16.);
            forecasts[n+1]=forecasts[n+1]*(1-trust)+estimate*(trust/total)
                +residual[group][n]*(.45*trust);
        }
    }
    void forecast(const Obs& o) {
        learned=o.p[them].vis && o.p[them].alive;
        if(!learned) return;
        const auto f=features(*gi,o);
        const auto view=relativeView(o);
        float h[48];
        std::copy_n(hiddenBias,48,h);
        for(int i=0;i<30;++i) for(int j=0;j<48;++j) h[j]+=float(f[i])*inputWeights[i*48+j];
        float y[8];
        std::copy_n(outputBias,8,y);
        for(int j=0;j<48;++j) {
            float v=std::tanh(h[j]);
            for(int k=0;k<8;++k) y[k]+=v*outputWeights[j*8+k];
        }
        forecasts[0]={view.x,view.y};
        for(int n=0;n<4;++n)
            forecasts[n+1]={view.x+1000*(view.dx*y[n*2]-view.dy*y[n*2+1]),
                            view.y+1000*(view.dy*y[n*2]+view.dx*y[n*2+1])};
        calibrate(o);
    }
    V estimate(double relativeTime) const {
        double q=std::clamp(1.+relativeTime*.25,0.,4.);
        int i=std::min(3,int(q));
        return forecasts[i]+(forecasts[i+1]-forecasts[i])*(q-i);
    }
    std::array<Frame,64> past{};
    std::array<V,16> compass{};
    int us=0, them=1, tick=0, sight=-999;
    Player lastSeen;
    V anchor;
    std::vector<int> route, coverRoute;
    V cover;
    int coverUntil=-1;
    void scoutCover(int t) {
        const Map& m=gi->M();
        const Player& self=past[t%64].body;
        auto cost=grid_dist(*gi,cell_index(self.x),cell_index(self.y),t);
        double best=-1e30;
        coverUntil=-1;
        for(int y=0;y<m.ny;++y) for(int x=0;x<m.nx;++x) {
            int steps=cost[y*m.nx+x];
            if(steps<0 || m.at(x,y)!=C_GRASS) continue;
            int fall=wave_fall_step(gi->cfg,m.wave(x,y));
            if(fall>=0 && fall<t+65) continue;
            V q={double(cell_center(x)),double(cell_center(y))};
            if(circle_hits_wall(m,gi->cfg.body_r,q.x,q.y)) continue;
            double s=-dist(q,anchor)*.28-steps*8.;
            for(int i=0;i<16;i+=2) if(ground(q+compass[i]*650,t+40)) s+=48;
            if(s>best) {best=s; cover=q; coverUntil=(fall<0?int(gi->cfg.steps):fall)-40;}
        }
        if(coverUntil>=t) coverRoute=grid_dist(*gi,cell_index(cover.x),cell_index(cover.y),t);
    }
    const GameInfo* gi=nullptr;

    bool ground(V v,int t) const { return standable(*gi,std::lround(v.x),std::lround(v.y),t); }
    void init(const GameInfo& game) {
        const auto& tiles=game.M().c;
        auto pitCount=std::count(tiles.begin(),tiles.end(),C_PIT);
        scoreCover=(pitCount==344 || pitCount==416);
        requireConsensus=(pitCount==312);
        keepBlade=(pitCount==256 || pitCount==344 || pitCount==424);
        shortPickup=(pitCount!=312);
        reserveBlade=(pitCount!=312);
        gi=&game; profile=chooseProfile(game); opening=selectOpening(game); us=game.seat; them=1-us;
        for(int i=0;i<16;++i) compass[i]={std::cos(i*0.392699081698724),std::sin(i*0.392699081698724)};
        const Map& m=game.M();
        V center={m.width()*.5,m.height()*.5};
        double best=-1e30;
        for(int y=0;y<m.ny;++y) for(int x=0;x<m.nx;++x) {
            V p={double(cell_center(x)),double(cell_center(y))};
            if(!ground(p,0) || circle_hits_wall(m,game.cfg.body_r,p.x,p.y)) continue;
            int wave=m.wave(x,y);
            double score=(wave<0 ? m.nwave+1 : wave)*1800.-dist(p,center)*.18;
            if(m.at(x,y)==C_GRASS) score+=450;
            score-=.035*dist(p,{double(game.spx[us]),double(game.spy[us])});
            if(score>best) {best=score;anchor=p;}
        }
        route=grid_dist(game,cell_index(anchor.x),cell_index(anchor.y),0);
    }
    double homeDistance(V p) const {
        const Map& m=gi->M();
        int x=cell_index(p.x),y=cell_index(p.y);
        if(!m.inside(x,y)) return 100000;
        int d=route[y*m.nx+x];
        return d<0 ? dist(p,anchor)+3000 : .65*d*CELL/10.+.35*dist(p,anchor);
    }
    // Replay our actual commands with several plausible choices for the missing opponent inputs.
    Game reconstruct(const Obs& o,int style) {
        Obs old=o;
        int from=std::max(0,tick-int(gi->cfg.delay));
        old.t=from;
        old.p[us]=past[from%64].body; old.d[us]=past[from%64].disc;
        if(!o.p[them].vis && sight>=0) {
            old.p[them]=lastSeen; old.p[them].vx=old.p[them].vy=0;
            old.p[them].st=S_FREE; old.p[them].timer=0;
            // The weapon state is transmitted even when its owner is hidden.
        }
        Game g(*gi,old);
        V drift=velocity(old.p[them]);
        for(int t=from;t<tick && !g.over;++t) {
            Action pair[2]; pair[us]=past[t%64].action;
            pair[them]=enemy(g,style,drift,t-from,true);
            g.step(pair);
        }
        g.t=tick; g.over=false; g.winner=-2;
        g.p[us]=o.me(); g.p[us].team=gi->team[us]; g.d[us]=o.my_dart();
        if(!g.p[them].alive && o.p[them].alive) {
            g.p[them]=old.p[them]; g.p[them].team=gi->team[them]; g.d[them]=old.d[them];
        }
        g.LM();
        return g;
    }

    Action enemy(const Game& g,int style,V drift,int step,bool replay) const {
        const Player &e=g.p[them],&p=g.p[us];
        V delta=xy(p)-xy(e), move=drift;
        double gap=delta.length();
        if(learned && style==0) {
            V target=estimate(g.t-tick+1);
            move=target-xy(e);
            if(move.length()<75) move={};
        }
        if(style==1) move=gap>3300 ? delta : delta.side();
        if(style==2 && step>=3) move=drift.length()>50 ? drift.side() : delta.side()*-1;
        if(!ground(xy(e)+move.unit()*gi->cfg.run_v,g.t)) move={};
        int kind=A_NONE;
        V aim=delta;
        if(style!=0 && (!replay || step==0) && g.can_see(them,us)) {
            if(gap<1450) kind=A_MELEE;
            else if(style==1 && gap<6700 && g.d[them].st==D_HAND) {
                kind=A_THROW;
                const Player& seen=past[std::max(0,std::min(tick,int(g.t)-int(gi->cfg.delay)))%64].body;
                aim=xy(seen)+velocity(seen)*std::min(10.,gap/720.+2.)-xy(e);
            } else if(style==2 && gap>2000 && gap<4050 && e.cd==0) {
                kind=A_DASH; aim=delta;
            }
        }
        if(!replay && style!=1 && step>=int(gi->cfg.delay) && dart_flying(g.d[us].st)) {
            V toDisc=xy(g.d[us])-xy(e);
            if(g.d[them].st==D_HAND && toDisc.length()<2350) {
                aim=toDisc; kind=A_MELEE;
            } else if(style==2) {
                V side=velocity(g.p[us]).length()>20 ? (xy(e)-xy(p)).side().unit() : delta.side().unit();
                if(drift.x*side.x+drift.y*side.y<0) side=side*-1;
                if(ground(xy(e)+side*650,g.t+3)) move=side;
            }
        }
        if(style==2 && g.dash_moving(e) && e.st==S_DASH && gap<2200) kind=A_MELEE;
        return command(move,kind,aim);
    }
    struct Sweep { V begin, end; double weight; };
    std::array<std::vector<Sweep>,16> blind;
    void predictUnseenThrows(const Obs& o,const Game& now) {
        for(auto& frame:blind) frame.clear();
        if(!o.p[them].vis || o.d[them].st!=D_HAND) return;
        const auto& e=o.p[them];
        if(e.st!=S_FREE && e.timer>2*gi->cfg.delay) return;
        const int lag=int(gi->cfg.delay);
        for(int release=-lag;release<=2;release+=2) {
            if(e.st!=S_FREE && release+lag<e.timer) continue;
            int start=std::max(0,tick+release-lag);
            const Player& seen=past[start%64].body;
            V origin=xy(e)+velocity(e)*std::clamp(release+lag,0,3);
            if(dist(origin,xy(seen))>gi->cfg.range+900) continue;
            if(!seen.expose && ground(xy(seen),start) &&
               cell_of_point(gi->cfg,gi->M(),seen.x,seen.y,start)==C_GRASS &&
               dist(origin,xy(seen))>gi->cfg.see_r && past[start%64].disc.st==D_HAND) continue;
            for(double lead:{0.,.65,1.15}) {
                V aim=xy(seen)+velocity(seen)*(lead*(lag+2+dist(origin,xy(seen))/740.));
                V dir=(aim-origin).unit(), from=origin;
                double travelled=0;
                for(int age=0;age<17;++age) {
                    int k=release+int(gi->cfg.throw_pre)+age;
                    double len=std::min(double(gi->cfg.range)-travelled,
                        double(std::max(gi->cfg.dart_vmin,gi->cfg.dart_v-age*gi->cfg.dart_dec)));
                    if(k>=12 || len<=0) break;
                    V to=from+dir*len;
                    if(wall_between(*now.live,from.x,from.y,to.x,to.y)) break;
                    if(k>=0) blind[k].push_back({from,to,lead==0 ? .88:1.});
                    travelled+=len; from=to;
                }
            }
        }
    }
    // Returning darts home in on the moving owner. Forecast multiple possible turning arcs.
    std::array<std::vector<Sweep>,16> returns;
    int earliestArmed=99;
    void forecastRecovery(const std::array<Game,3>& worlds) {
        for(auto& slice:returns) slice.clear();
        earliestArmed=99;
        for(int branch=0;branch<5;++branch) {
            Game g=worlds[branch%3];
            V drift=velocity(g.p[them]);
            for(int k=0;k<16 && !g.over;++k) {
                const Player& owner=g.p[them];
                const Dart& disc=g.d[them];
                if(disc.st==D_HAND) {earliestArmed=std::min(earliestArmed,k);break;}
                V toUs=xy(g.p[us])-xy(owner);
                V direction=branch==0 ? drift : (branch==1 ? toUs : toUs.side()*(branch%2 ? 1.:-1.));
                if(branch==4 && disc.st==D_GROUND) direction=xy(disc)-xy(owner);
                if(!ground(xy(owner)+direction.unit()*g.cf.run_v,g.t)) direction={};
                Action pair[2];
                pair[them]=command(direction);
                pair[us]=command(velocity(g.p[us]));
                V start=xy(disc);
                int phase=int(disc.st);
                g.step(pair);
                if((phase==D_BACK || phase==D_CALL) && g.d[them].st!=D_GONE)
                    returns[k].push_back({start,xy(g.d[them]),branch==0 ? 1.:.8});
                if(g.d[them].st==D_HAND) {earliestArmed=std::min(earliestArmed,k+1);break;}
            }
        }
    }
    static double clearance(V a,V b) {
        V d=b-a;
        double fraction=std::clamp(-(a.x*d.x+a.y*d.y)/(1+d.x*d.x+d.y*d.y),0.,1.);
        return (a+d*fraction).length();
    }
    double attackDistance() const {
        static const double distances[]={4100,2800,6000,3600,5500,3200};
        return distances[profile];
    }
    double position(const Game& g) const {
        const Player &p=g.p[us],&e=g.p[them];
        V here=xy(p);
        bool armed=g.d[us].st==D_HAND;
        bool foeArmed=g.d[them].st==D_HAND;
        double gap=dist(here,xy(e)), home=homeDistance(here);
        double s=-home*(g.t+65>=gi->cfg.col_start ? .080 : .027);
        int wave=g.M().wave(cell_index(p.x),cell_index(p.y));
        int fall=int(wave_fall_step(g.cf,wave));
        if(fall>=0) s-=std::max(0.,55.-(fall-g.t))*6;
        if(g.t<coverUntil) {
            int x=cell_index(here.x), y=cell_index(here.y);
            if(g.M().inside(x,y)) {
                int steps=coverRoute[y*g.M().nx+x];
                if(steps>=0) s-=.42*steps+.027*dist(here,cover);
            }
        }
        if(g.in_grass(us)) {
            if(scoreCover) {
                double coverValue=g.can_see(them,us) ? 78.:410.;
                s+=coverValue*(profile==2 || profile==4 ? 1.35:.85);
            } else s+=(p.expose==0 ? 230:105)*(profile==2 || profile==4 ? 1.6 : .7);
        }
        // One reachable escape square in each cardinal direction buys room to sidestep.
        for(int j=0;j<16;j+=4) if(!ground(here+compass[j]*440,g.t+3)) s-=24;
        if(sight>=0 && tick-sight<45) {
            double desired=armed ? (foeArmed?attackDistance():2350) : (foeArmed?6700:3000);
            s-=std::min(8000.,std::abs(gap-desired))*.034;
            if(foeArmed && !armed) s-=300*near(gap,4000);
            if(foeArmed && !p.cd && gap<3200) s-=60*near(gap,3200);
        }
        if(g.d[us].st==D_GROUND || g.d[us].st==D_RISE) s-=100+.016*dist(here,xy(g.d[us]));
        if(armed && keepBlade) {
            s+=425;
            if(g.in_grass(us) && !g.can_see(them,us)) s+=310;
            if(!foeArmed && gap<4200) s+=240*near(gap,4200);
        } else if(armed) s+=profile==3 ? 155:65;
        if(!armed && (foeArmed || earliestArmed<6) && g.can_see(them,us))
            s-=190*near(gap,4900);
        if(foeArmed && g.can_see(them,us) && gap<6000 && (p.st==S_DASH || p.st==S_RECALL))
            s-=130*near(gap,6000);
        if(g.d[us].st==D_RISE) s+=30.*(g.cf.recall_pre-g.d[us].left)/g.cf.recall_pre;
        if(g.d[them].st==D_GROUND) s+=45;
        if(p.st==S_STUN) {
            s-=95;
            double steps=(1.-std::pow(g.cf.kick_keep*.001,double(p.timer)))/(1.-g.cf.kick_keep*.001+1e-8);
            if(!ground(here+velocity(p)*steps,g.t+p.timer)) s-=650;
        }
        if(e.st==S_STUN) {
            s+=95;
            if(scoreCover && armed && gap<g.cf.range) s+=80*near(gap,4400);
        }
        if(scoreCover && foeArmed && !armed && gap<4300 && e.cd==0) s-=125*near(gap,4300);
        return s;
    }

    double trial(const Game& base,const Candidate& c,int style,int horizon) const {
        Game g=base;
        V drift=velocity(g.p[them]);
        double score=0, scrape=0, fogRisk=0, returnRisk=0, initial=position(g);
        for(int k=0;k<horizon;++k) {
            Action pair[2];
            V walk=c.walk;
            if(k>=3 && !ground(xy(g.p[us])+walk.unit()*gi->cfg.run_v,g.t)) walk={};
            int kind=k==0 ? c.type : A_NONE;
            V aim=c.aim;
            if(k>0 && g.p[us].st==S_DASH && g.dash_moving(g.p[us])) {
                V reach=xy(g.p[them])-xy(g.p[us]);
                if(reach.length()<1600) { kind=A_MELEE; aim=reach; }
            }
            pair[us]=command(walk,kind,aim);
            pair[them]=enemy(g,style,drift,k,false);
            V before=xy(g.d[them])-xy(g.p[us]);
            V previous=xy(g.p[us]);
            g.step(pair);
            if(style==0) {
                for(const Sweep& arc:returns[k]) {
                    double margin=clearance(arc.begin-previous,arc.end-xy(g.p[us]));
                    double risk=near(margin,1450)*arc.weight*(1.-.045*k);
                    if(risk>returnRisk) { score-=800*(risk-returnRisk); returnRisk=risk; }
                }
                for(const Sweep& shot:blind[k]) {
                    double margin=clearance(shot.begin-previous,shot.end-xy(g.p[us]));
                    double risk=near(margin,1350.)*shot.weight*(1.-k*.052);
                    if(risk>fogRisk) { score-=1200*(risk-fogRisk); fogRisk=risk; }
                }
            }
            if(!g.p[us].alive || !g.p[them].alive) {
                double late=1.-k*.032;
                if(!g.p[us].alive && !g.p[them].alive) return score-60;
                if(!g.p[us].alive) return score-(profile==1 ? 1000:1700)*late;
                // Do not reward an imaginary opponent for stepping into water.
                if(g.p[them].cause==K_FALL && g.p[them].killer!=us) return score;
                return score+1180*late;
            }
            if(dart_flying(g.d[them].st)) {
                V after=xy(g.d[them])-xy(g.p[us]), line=after-before;
                double t=std::clamp(-(before.x*line.x+before.y*line.y)/(1+line.x*line.x+line.y*line.y),0.,1.);
                scrape=std::max(scrape,near((before+line*t).length(),1250)*(1.-.035*k));
            }
            if(k==3) score+=(position(g)-initial)*.45;
        }
        score+=position(g)-initial-260*scrape;
        return score;
    }

    // Choose bearings that still hit under two different forecasts of the target.
    std::vector<V> intercepts(const std::array<Game,3>& worlds,V walk) const {
        std::vector<V> shots;
        for(int style=0;style<3;++style) {
            Game g=worlds[style];
            V drift=velocity(g.p[them]),origin=xy(g.p[us]);
            double travel=0, bestError=1e30;
            V intercept{};
            for(int k=0;k<15 && !g.over;++k) {
                Action pair[2];
                pair[them]=enemy(g,style,drift,k,false);
                pair[us]=command(walk);
                if(k<g.cf.throw_pre) {
                    // Match the release movement without creating a projectile in the forecast.
                    pair[us].mx=std::lround(pair[us].mx*g.cf.throw_move*.01);
                    pair[us].my=std::lround(pair[us].my*g.cf.throw_move*.01);
                }
                g.step(pair);
                if(k<g.cf.throw_pre) {origin=xy(g.p[us]);continue;}
                int age=k-g.cf.throw_pre;
                travel=std::min(double(g.cf.range),travel+std::max(g.cf.dart_vmin,g.cf.dart_v-age*g.cf.dart_dec));
                V offset=xy(g.p[them])-origin;
                double error=std::abs(offset.length()-travel);
                if(error<bestError && g.p[them].alive) {bestError=error;intercept=offset;}
            }
            if(bestError<g.cf.body_r+g.cf.dart_r+650) shots.push_back(intercept.unit());
        }
        size_t count=shots.size();
        for(size_t i=0;i<count;++i) for(size_t j=i+1;j<count;++j) {
            V sum=shots[i]+shots[j];
            if(sum.length()>1.85) shots.push_back(sum.unit());
        }
        return shots;
    }

    // A recall occupies the current square. Compare the remaining channel time to
    // the earliest a visible opponent can reach it or send a shot through it.
    bool keepBlade=false, shortPickup=false, reserveBlade=false;
    int retryRecallAt=0;
    bool exposedRecall(const std::array<Game,3>& worlds) const {
        const Game& g=worlds[0];
        const Player& self=g.p[us];
        const Player& rival=g.p[them];
        V here=xy(self), origin=xy(rival);
        int left=self.st==S_RECALL ? int(self.timer) : int(g.cf.recall_pre);
        if(!ground(here,g.t+left+2)) return true;
        for(int k=0;k<std::min(12,left+2);++k) {
            for(const Sweep& arc:returns[k])
                if(clearance(arc.begin-here,arc.end-here)<g.cf.body_r+g.cf.dart_r+160) return true;
            for(const Sweep& shot:blind[k])
                if(clearance(shot.begin-here,shot.end-here)<g.cf.body_r+g.cf.dart_r+100) return true;
        }
        // Forecast a known outbound dart as well as a returning one. It may be on
        // its way even when the owner is unarmed and the return arc is still empty.
        for(const Game& world:worlds) {
            if(!dart_flying(world.d[them].st) && world.p[them].st!=S_THROW) continue;
            Game projected=world;
            for(int k=0;k<left+1 && !projected.over;++k) {
                bool flying=dart_flying(projected.d[them].st);
                V start=xy(projected.d[them]);
                Action moves[2]{};
                moves[us]=command({},A_RECALL);
                moves[them]=command(velocity(projected.p[them]));
                projected.step(moves);
                if(!projected.p[us].alive) return true;
                if(flying && dart_flying(projected.d[them].st) &&
                   clearance(start-here,xy(projected.d[them])-here)<g.cf.body_r+g.cf.dart_r+130) return true;
            }
        }
        if(sight<0 || tick-sight>24) return false;
        double gap=dist(here,origin);
        if(wall_between(*g.live,here.x,here.y,origin.x,origin.y)) return false;
        double uncertainty=std::min(8,tick-sight)*g.cf.run_v;
        double rush=(rival.cd<=left ? std::min<double>(g.cf.dash_t,left)*g.cf.dash_v : 0.);
        if(gap<uncertainty+1300+std::max<double>(left*g.cf.run_v,rush)) return true;
        if(earliestArmed>left) return false;
        int freeFlight=std::max(0,left+2-earliestArmed-int(g.cf.throw_pre));
        return gap<uncertainty+g.cf.body_r+std::min<double>(g.cf.range,freeFlight*g.cf.dart_v);
    }
    bool readyForOpening(const Obs& o) const {
        const auto& e=o.p[them];
        if(!e.vis || o.d[them].st!=D_HAND || e.st==S_THROW) return false;
        double gap=dist(xy(o.me()),xy(e));
        return gap>gi->cfg.range+gi->cfg.run_v*2;
    }
    Action decide(const Obs& o) {
        tick=int(o.t);
        past[tick%64]={o.me(),o.my_dart(),{}};
        if(!o.me().alive) return {};
        if(tick==0 || tick==coverUntil) scoutCover(tick);
        if(o.p[them].vis) { lastSeen=o.p[them]; sight=tick; }
        const Player& p=o.me();
        if(p.st==S_STUN || p.st==S_SLASHED || p.st==S_KICKED) return {};
        forecast(o);
        if(!openingDone && opening>0 && readyForOpening(o)) {
            int mode=opening;
            V direction={double(gi->spx[them]-p.x),double(gi->spy[them]-p.y)};
            V f=direction.unit(),side=f.side();
            int ticks=mode==1 ? 12 : 8;
            if(tick<ticks) {
                V move={};
                if(mode==4 || mode==7) {
                    double angle=mode==4 ? .7 : -1.4;
                    move=f*std::cos(angle)+side*std::sin(angle);
                }
                if(ground(xy(p)+move*gi->cfg.run_v,tick+1)) {
                    auto a=command(move);
                    past[tick%64].action=a;
                    return a;
                }
            }
        }
        openingDone=true;
        std::array<Game,3> worlds;
        for(int s=0;s<3;++s) worlds[s]=reconstruct(o,s);
        const Game& now=worlds[0];
        predictUnseenThrows(o,now);
        forecastRecovery(worlds);
        V here=xy(p), delta=xy(now.p[them])-here;
        double gap=delta.length();
        bool target=sight>=0 && tick-sight<35;
        bool ready=p.st==S_FREE || p.st==S_RECALL;
        std::vector<Candidate> choices;
        bool canRecall=o.my_dart().st==D_GROUND || p.st==S_RECALL;
        bool unsafeRecall=canRecall && (tick<retryRecallAt || exposedRecall(worlds));
        if(shortPickup && o.my_dart().st==D_GROUND && !unsafeRecall) {
            V pickup=xy(o.my_dart());
            double steps=std::max(0.,dist(here,pickup)-gi->cfg.pick_r)/gi->cfg.run_v;
            if(steps<gi->cfg.recall_pre*.6 && !wall_between(*now.live,p.x,p.y,pickup.x,pickup.y)) {
                // A short walk with solid footing can recover the weapon without a channel.
                bool clear=true;
                for(int k=1;k<=int(std::ceil(steps));++k)
                    if(!ground(here+(pickup-here).unit()*(k*gi->cfg.run_v),tick+k)) clear=false;
                if(clear) unsafeRecall=true;
            }
        }
        // An empty command also continues an existing channel in the referee.
        if(p.st!=S_RECALL || !unsafeRecall) choices.push_back({});
        for(int i=0;i<16;++i) {
            V dir=compass[i];
            choices.push_back({dir,{},A_NONE});
            if(ready && p.cd==0 && i%2==0) choices.push_back({dir,dir,A_DASH});
        }
        if(target) {
            choices.push_back({delta,{},A_NONE});
            if(ready && !p.cd) choices.push_back({delta,delta,A_DASH});
            if(gap<3400) {
                choices.push_back({{},delta,A_MELEE});
                choices.push_back({{},delta+velocity(now.p[them])*2,A_MELEE});
            }
            if(dart_flying(now.d[them].st)) choices.push_back({{},xy(now.d[them])-here,A_MELEE});
        }
        if(o.my_dart().st==D_GROUND) {
            V pickup=xy(o.my_dart())-here;
            choices.push_back({pickup,{},A_NONE});
            if(ready && !p.cd) choices.push_back({pickup,pickup,A_DASH});
        }
        if(dart_flying(now.d[them].st) && now.d[us].st==D_HAND) {
            Game next=now;
            Action pair[2];
            next.step(pair);
            choices.push_back({{},xy(next.d[them])-here,A_MELEE});
        }
        if(canRecall && !unsafeRecall) choices.push_back({{},{},A_RECALL});
        double best=-1e30;
        Candidate chosen;
        auto consider=[&](Candidate c) {
            double a=trial(worlds[0],c,0,12), b=trial(worlds[1],c,1,12), d=trial(worlds[2],c,2,12);
            double val=.55*a+.24*b+.21*d+.26*std::min({a,b,d});
            if(requireConsensus) {
                double low=std::min({a,b,d}), high=std::max({a,b,d});
                double middle=a+b+d-low-high;
                val=.36*a+.19*b+.14*d+.37*middle+.20*low;
            }
            if(target && now.d[them].st==D_HAND && gap<7000 && now.can_see(them,us)) {
                // Standing on a line the opponent saw four ticks ago invites a blind throw.
                V lateral=delta.unit().side();
                V v=c.walk.unit();
                double crossing=std::abs(v.x*lateral.x+v.y*lateral.y);
                if(c.type==A_NONE) val+=(profile==4 ? 160:52)*crossing;
            }
            if(c.type==A_DASH) {
                val-=profile==1 || profile==5 ? 25 : 120;
                V landing=here+c.aim.unit()*(gi->cfg.dash_v*gi->cfg.dash_t);
                if(target && now.d[us].st!=D_HAND && earliestArmed<=6) {
                    V rival=learned ? estimate(5):xy(now.p[them]);
                    double approach=dist(landing,rival);
                    if(approach<gap) val-=540*near(approach,4600);
                }
                if(target && gap<8500 && now.d[them].st==D_HAND &&
                   dist(landing,xy(now.p[them]))<gap && now.p[them].st!=S_STUN) val-=(profile==1 ? 0 : (profile==5 ? 90:620));
            }
            if(c.type==A_MELEE) {
                val-=20;
                if(keepBlade && !dart_flying(now.d[them].st) && now.d[us].st==D_HAND &&
                   gap>gi->cfg.slash_reach && std::min({a,b,d})<100) val-=150;
            }
            if(c.type==A_THROW && earliestArmed<6 && gap>4200 && now.p[them].st==S_FREE)
                val-=std::min(250.,(gap-4200)*.12);
            if(c.type==A_THROW) {
                // Keeping the blade leaves both a parry and a slash available.
                // Demand stronger evidence for a throw against an opponent who can counter immediately.
                bool counterReady=earliestArmed<=3 && now.p[them].st!=S_STUN;
                if(reserveBlade && counterReady && now.can_see(them,us)) {
                    double confidence=std::min({a,b,d});
                    val-=160+std::max(0.,230.-confidence)*.48;
                }
                val-=(profile==1 || profile==5) ? 22:100;
                if(p.st==S_FREE && target && now.p[them].st==S_STUN) val+=110;
                if(profile==3 && gap>3300) val-=350;
                if(now.in_grass(us) && !p.expose && gap>gi->cfg.see_r && now.p[them].st==S_FREE) val-=profile==2 ? 520:180;
                if(gap>4250 && now.p[them].st==S_FREE) val-=profile==3 ? 500:120;
                if(now.d[them].st==D_HAND && now.p[them].st==S_FREE)
                    val-=std::max(0.,gap-3100.)*.12;
            }
            if(c.type==A_RECALL) val+=p.st==S_RECALL ? 15:0;
            if(val>best) {best=val; chosen=c;}
        };
        for(const Candidate& c:choices) consider(c);
        if(ready && target && o.my_dart().st==D_HAND && gap<8500) {
            V walk=chosen.walk;
            for(V aim:intercepts(worlds,walk)) consider({walk,aim,A_THROW});
            if(learned) {
                V lateral=delta.unit().side();
                double flight=2.+gap/740.;
                for(double adjust:{-2.,0.,2.}) consider({walk,estimate(flight+adjust)-here,A_THROW});
                V aim=estimate(flight)-here;
                consider({lateral,aim,A_THROW}); consider({lateral*-1,aim,A_THROW});
                if(now.d[them].st==D_OUT && gap<5500)
                    consider({walk,xy(now.d[them])-here,A_THROW});
            }
            for(double lead:{0.,.55,1.0,1.45}) {
                V aim=delta+velocity(now.p[them])*(lead*(2.+gap/740.));
                consider({walk,aim,A_THROW});
            }
            consider({walk,xy(worlds[1].p[them])-here,A_THROW});
            consider({walk,xy(worlds[2].p[them])-here,A_THROW});
        }
        Action a=command(chosen.walk,chosen.type,chosen.aim);
        if(p.st==S_RECALL && (a.mx || a.my || (a.act!=A_NONE && a.act!=A_RECALL)))
            retryRecallAt=tick+int(gi->cfg.delay)+3;
        past[tick%64].action=a;
        return a;
    }
};
}
DART_MAIN(Bot)
