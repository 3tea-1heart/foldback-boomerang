"""Let the tactical search override the official finalist only with supporting rollouts."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from build import build,replace

source=build("team",None,0,False)
old="if(option==7 && !blocked(primary)) a=guide;"
# The generator compacts whitespace on large exports, but leaves expressions intact.
new='''if(!blocked(primary) && (a.act!=guide.act || a.mx!=guide.mx || a.my!=guide.my || a.ax!=guide.ax || a.ay!=guide.ay)) {
    if(!target || gap>7200 || !ready) a=guide;
    else {
        Candidate alternative{{double(a.mx),double(a.my)},{double(a.ax),double(a.ay)},int(a.act)};
        double low=1e20, gain=0;
        for(int s=0;s<3;++s) {
            double change=trial(worlds[s],alternative,s,12)-trial(worlds[s],primary,s,12);
            low=std::min(low,change); gain+=change;
        }
        if(low < -180 || gain<450) a=guide;
    }
}'''
out=Path(sys.argv[1]); out.parent.mkdir(exist_ok=True,parents=True)
out.write_text(replace(source,old,new),encoding='utf8',newline='\n')
