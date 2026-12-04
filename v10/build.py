"""Assemble an official route planner, our original search/value experts, and an opening policy."""
import argparse
import re
from pathlib import Path
HERE=Path(__file__).resolve().parent
ROOT=HERE.parent
OPTIONS=8

def replace(s,old,new):
    if s.count(old)!=1: raise ValueError(old[:140])
    return s.replace(old,new)

def build(planner,selector,arm,trainer):
    base=(ROOT/"v9/finals/player.cpp").read_text(encoding="utf8")
    if planner=="team":
        head=base[:base.index('#include "dart.hpp"')]
        head=head.replace("Astra qualifier","Astra team finalist").replace("/boomerang/bots/","/boomerang-team/bots/")
        other=(ROOT/"official/boomerang-team/bots/gpt-6.2-astra/player.cpp").read_text(encoding="utf-8-sig")
        other=replace(other,"namespace {","namespace astra_planner {")
        other=replace(other,"struct Bot {","struct Bot {\n    array<Route,3> alternatives{};\n    int available=0;")
        other=replace(other,"Action decide(const Obs& o) {","Action decide(const Obs& o) {\n        available=0;")
        other=replace(other,"        previousMove=best.move;","""        for(const Route& cand:beam) {
            if(available==3 || cand.value<-1e10) break;
            alternatives[available++]=cand;
        }
        previousMove=best.move;""")
        base=head+other.split("DART_MAIN(Bot)")[0]+base[base.index('#include "dart.hpp"',base.index('namespace astra_planner')):]
    base=replace(base,"    double attackDistance() const {","    int option=0;\n    double guidePrior=750.;\n    double attackDistance() const {")
    base=replace(base,"return distances[profile];","return option==4?2400.:(option==5?6200.:distances[profile]);")
    base=base.replace("consider(c,750.0*.36/(1+i))","consider(c,guidePrior*.36/(1+i))")
    base=base.replace("consider(primary,750.0)","consider(primary,guidePrior)")
    base=replace(base,"        past[tick%64].action=a;","""        if(option==7 && !blocked(primary)) a=guide;
        past[tick%64].action=a;""")
    base=replace(base,"            val+=prior;","""            if(option==4 && target && now.d[us].st==D_HAND && now.d[them].st!=D_HAND)
                val+=220*near(gap,7000)*(c.walk.unit().x*delta.unit().x+c.walk.unit().y*delta.unit().y);
            if(option==5 && c.type==A_THROW && gap>3700 && earliestArmed<5) val-=430;
            if(option==6) val+=.38*(std::min({a,b,d})-(a+b+d)/3.);
            val+=prior;""")
    setup='''    OpeningStyle opening;
    int terrain=0;
    void activate(int id) {
        defender.option=id;
        static const double priors[]={750,1600,3200,260,950,1150,900,750};
        defender.guidePrior=priors[id];
        if(id==4) {defender.profile=1;defender.reserveBlade=false;}
        if(id==5) {defender.profile=3;defender.reserveBlade=true;defender.keepBlade=true;}
        if(id==6) defender.requireConsensus=true;
    }
'''
    source=(HERE/"style.hpp").read_text()
    if trainer:
        source+='\n#include <cstdlib>\n#include <cstdio>\n'
        decide='''int id=std::atoi(std::getenv("BOOM_OPTION")?std::getenv("BOOM_OPTION"):"0");
            std::printf("STYLE"); for(float v:opening.x) std::printf(" %.6f",v); std::printf("\\n");'''
    elif selector:
        source+=selector.read_text(); decide='int id=chooseExpert(opening.x,terrain);'
    else: decide=f'int id={arm};'
    base=replace(base,"struct Duelist {",source+'\nstruct Duelist {\n'+setup)
    base=replace(base,"        defender.init(game);","        defender.init(game);\n        terrain=std::count(game.M().c.begin(),game.M().c.end(),dart::C_PIT);")
    base=replace(base,"        auto proposal=planner.decide(obs);","""        if(obs.t<=20) opening.observe(obs);
        if(obs.t==20) {
            opening.finish(terrain);
            """+decide+"""
            activate(id);
        }
        auto proposal=planner.decide(obs);""")
    # Preserve the opening MIT license and compact our numeric value tables.
    if len(base)>250000:
        first=base.index('#include "dart.hpp"')
        body=base[first:]
        body=re.sub(r'(-?\d+\.\d{5})\d+f',r'\1f',body)
        body=re.sub(r'//[^\n]*','',body)
        body=re.sub(r'/\*.*?\*/','',body,flags=re.S)
        body='\n'.join(line.strip() for line in body.splitlines() if line.strip())+'\n'
        base=base[:first]+body
    assert len(base)<=262144,len(base)
    return base

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("output",type=Path);p.add_argument("--planner",choices=("team","qualifier"),default="team")
    p.add_argument("--selector",type=Path);p.add_argument("--arm",type=int,choices=range(OPTIONS),default=0)
    p.add_argument("--trainer",action="store_true")
    a=p.parse_args(); a.output.parent.mkdir(parents=True,exist_ok=True)
    a.output.write_text(build(a.planner,a.selector,a.arm,a.trainer),encoding="utf8",newline="\n")
