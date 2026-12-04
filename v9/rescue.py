"""Add a short referee rescue search to a trained candidate."""
from pathlib import Path
import sys

source=Path(sys.argv[1]).read_text(encoding="utf8")
anchor="        if(p.st==S_RECALL && (a.mx || a.my"
assert source.count(anchor)==1
guard='''        // Recheck the selected action when immediate physical contact is plausible.
        if(target && ready && (gap<3600 || dart_flying(now.d[them].st))) {
            auto survive=[&](const Action& first) {
                int safe=0, total=0;
                for(int style=0;style<3;++style) {
                    Game g=worlds[style];
                    V drift=velocity(g.p[them]);
                    int k=0;
                    for(;k<6 && !g.over && g.p[us].alive;++k) {
                        Action pair[2];
                        pair[us]=first;
                        if(k) {pair[us].act=A_NONE;pair[us].ax=0;pair[us].ay=0;}
                        pair[them]=enemy(g,style,drift,k,false);
                        g.step(pair);
                    }
                    safe+=g.p[us].alive;
                    total+=g.p[us].alive?6:k;
                }
                return safe*100+total;
            };
            int value=survive(a);
            if(value<200) {
                auto check=[&](Action next) {
                    if(unsafeRecall && (next.act==A_RECALL ||
                        (p.st==S_RECALL && next.act==A_NONE && !next.mx && !next.my))) return;
                    int score=survive(next);
                    if(score>value) {value=score;a=next;}
                };
                check(guide);
                if(value<300 && dart_flying(now.d[them].st))
                    check(command({},A_MELEE,xy(now.d[them])-here));
                for(int j=0;j<16 && value<300;j+=2) {
                    check(command(compass[j]));
                    if(p.cd==0 && value<300) check(command(compass[j],A_DASH,compass[j]));
                }
            }
        }
'''
Path(sys.argv[2]).write_text(source.replace(anchor,guard+anchor),encoding="utf8",newline="\n")
