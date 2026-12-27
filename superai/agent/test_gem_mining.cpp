// Public observations in, Arena action ids or requests out. No native map.
#include "strategy.hpp"
#include <iostream>
#include <stdexcept>
namespace {
using std::string;
using std::to_string;
using Batch=std::vector<string>;
void check(bool ok,const char* message) {
    if(!ok) throw std::runtime_error(message);
}
struct Row {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=0,ox=50,y=40,d=1,mined=0,gx=3,rich=450,hp=100,cap=8;
    bool moving=false,offer=true,ore=true,dock=true,enemy=false,occupied=false;
    bool missing=false,hidden=false,infected=false;
    int wall=0,dockOffset=0,destination=-1;
    string mission="Harvest",actor="harv";
    Row(){bot.gemPolicy=bot.minerGuard=bot.battlePolicy=bot.traceGems=true;}
    string pos(int x,int dy=0) const {
        return R"("x":)"+to_string(ox+d*x)+R"(,"y":)"+to_string(y+dy);
    }
    Batch step(int x=0) {
        string terrain;
        for(int k=-3;k<=gx+1;++k) {
            if(k==gx && missing) continue;
            bool gem=k==gx;
            if(!terrain.empty()) terrain+=",";
            terrain+="{"+pos(k)+R"(,"kind":)"+(gem || (ore && k==-3)?"5":"0")+
                R"(,"ore":)"+to_string(gem?rich:(k==-3?225:0))+
                (gem?R"(,"gems":true)":"")+
                (k==1 && wall==1?R"(,"obstructed":true)":"")+
                (k==1 && wall==2?R"(,"passable":1)":"")+
                R"(,"height":)"+to_string(wall==3 && k>=1?4:0)+
                R"(,"zones":[1,)"+to_string(wall==4 && k>=1?2:1)+"]}";
        }
        string actions;
        for(int k:{-3,gx}) if(k<0 || offer) {
            if(!actions.empty()) actions+=",";
            actions+=R"({"id":")"+string(k>0?"gem":"ore")+to_string(tick)+
                R"(","kind":"harvest","unit":")"+actor+R"(",)"+pos(k)+"}";
        }
        string extra=occupied?R"(,{"id":"other","type":"HARV","category":"vehicle","cargo":10,)"+pos(gx)+"}":"";
        string ref=dock?R"(,{"id":"ref","type":"NAREFN","category":"building","x":)"+
            to_string(ox-4+dockOffset)+R"(,"y":)"+to_string(y-2)+"}":"";
        string sight=(hidden || missing)?R"(, "exploredTerrain":[{)"+pos(gx)+
            R"(,"cells":")"+(hidden?"5":"l")+R"("}])":"";
        string row=R"({"tick":)"+to_string(tick++)+R"(,"maxOrdersPerStep":)"+to_string(cap)+
            R"(,"economy":{"credits":1000},"rally":[90,40],"buildings":[{"id":"yard","type":"NACNST","category":"building",)"+
            pos(-2,-5)+"}"+ref+R"(],"units":[{"id":")"+actor+
            R"(","type":"HARV","category":"vehicle",)"+pos(x)+R"(,"cargo":)"+to_string(mined)+
            R"(,"health":)"+to_string(hp)+R"(,"mission":")"+mission+
            R"(","capabilities":["march","enter"],"moving":)"+(moving?"true":"false")+
            R"(,"destinationX":)"+to_string(destination)+R"(,"destinationY":)"+to_string(y)+
            R"(,"parasite":)"+(infected?"true":"false")+"}"+extra+R"(],"enemies":[)"+
            (enemy?R"({"id":"tank","type":"HTNK","category":"vehicle",)"+pos(gx+6)+"}":"")+
            R"(],"actions":[)"+actions+R"(],"terrain":[)"+terrain+"]"+sight+"}";
        auto v=ra_arena::detail::parser(row).run();
        return bot.act(v,cache,{0,0,0,1});
    }
};
void preference() {
    Row legacy;legacy.bot.gemPolicy=false;
    check(legacy.step().empty() && legacy.bot.gemStats.visible==1,"diagnostics do not steer legacy miner");
    for(int side:{1,-1}) for(int offset:{8,70,200,492}) {
        Row r;r.d=side;r.ox=offset;r.y=offset-2;r.moving=true;
        check(r.step()==Batch{"gem0"} && r.bot.gemStats.diversions==1,"prefer nearby rich gems over equal ore");
        r.actor="fresh";
        check(r.step(1).empty(),"do not repeat successful command");
    }
    Row marginal;marginal.rich=50;marginal.moving=true;
    check(marginal.step().empty(),"keep current run for a single remaining bale");
    Row distant;distant.gx=19;
    check(distant.step().empty(),"ore wins on time against a distant small patch");
    Row scarce;scarce.ore=false;scarce.gx=19;scarce.offer=false;
    check(scarce.step()==Batch{"r:0:march:harv:68:40"},"go farther when local supplies run out");
    Row passing;passing.gx=1;passing.dockOffset=-36;passing.destination=75;passing.moving=true;
    check(passing.step()==Batch{"gem0"},"already beside gems on a long native detour");
    Row again;again.gx=1;again.dockOffset=-36;again.destination=51;again.moving=true;
    check(again.step().empty(),"no interruption when the engine already chose gems");
    Row farWall;farWall.gx=1;farWall.dockOffset=-36;farWall.destination=75;farWall.moving=true;farWall.wall=4;
    check(farWall.step().empty(),"long detour must respect different vehicle zones");
}
void staging() {
    Row r;r.gx=4;r.offer=false;
    check(r.step()==Batch{"r:0:march:harv:53:40"} && r.bot.gemStats.stages==1,"move beside a visible patch");
    r.moving=true;r.mission="Move";r.actor="new";
    check(r.step(2).empty(),"no order spam during staging");
    r.actor="changed";r.offer=true;r.moving=false;r.mission="Guard";
    check(r.step(3)==Batch{"gem2"} && r.bot.gemStats.orders==1,"reacquire a fresh legal offer");
    Row dry;dry.offer=false;
    check(dry.step().size()==1,"start before depletion");
    dry.offer=true;dry.rich=0;
    check(dry.step(2).empty(),"abandon depleted target despite stale offer");
    Row brief;brief.mined=10;brief.step();brief.mined=0;brief.missing=true;brief.offer=false;
    check(brief.step()==Batch{"r:1:march:harv:52:40"},"short visible sampling hole permits a survey move");
    Row old;old.mined=10;old.step();old.missing=true;
    for(int i=0;i<17;i++) old.step();
    old.mined=0;
    check(old.step().empty(),"expired sample cannot generate a trip");
}
void safety() {
    for(int i=1;i<=4;++i) {Row r;r.wall=i;check(r.step().empty(),"blocked route");}
    Row stuck;stuck.ore=false;stuck.wall=4;
    for(int i=0;i<24;++i) check(stuck.step().empty(),"idle rescue cannot reissue a rejected route");
    Row occupied;occupied.ore=false;occupied.occupied=true;
    for(int i=0;i<24;++i) check(occupied.step().empty(),"idle rescue cannot bypass a reservation");
    Row changed;changed.offer=false;changed.gx=2;
    check(changed.step().size()==1,"stage on free corridor");
    changed.offer=true;changed.wall=1;changed.gx=2;changed.mission="Guard";
    check(changed.step(0).empty(),"no stale order after staging route changes");
    for(string m:{"Enter","Unload","Attack","Repair"}) {Row r;r.mission=m;check(r.step().empty(),"do not interrupt mission");}
    Row hidden;hidden.hidden=true;check(hidden.step().empty(),"reject shrouded cell");
    Row danger;danger.enemy=true;check(danger.step().empty(),"unsafe field");
    Row dry;dry.rich=0;check(dry.step().empty(),"depleted field");
    Row queue;queue.occupied=true;check(queue.step().empty(),"avoid occupied patch");
    Row hurt;hurt.hp=60;check(hurt.step().empty(),"injured miner");
    Row virus;virus.infected=true;check(virus.step().empty(),"infected miner");
    Row homeless;homeless.dock=false;check(homeless.step().empty(),"no completed dock");
    Row cap;cap.cap=3;check(cap.step().empty(),"leave emergency action headroom");
    Row full;full.mined=39;check(full.step().empty(),"protect delivery");
    Row unknown;unknown.mined=-1;check(unknown.step().empty(),"require known empty hold");
}
void evidence() {
    Row r;r.mined=1;r.step(3);r.mined=3;r.actor="changed";r.step(3);
    check(r.bot.gemStats.onGems==1 && r.bot.gemStats.gemPickups==2,"stationary gem bales");
    r.rich=0;r.mined=4;r.step(3);
    check(r.bot.gemStats.onGems==0 && r.bot.gemStats.gemPickups==1,"last bale depletes tile");
    r.mined=6;r.step(-3);
    check(r.bot.gemStats.onOre==1 && !r.bot.gemStats.orePickups,"no position jump attribution");
    r.mined=7;r.step(-3);
    check(r.bot.gemStats.orePickups==1 && !r.bot.gemStats.gemPickups,"stationary ore bale");
}
void scout() {
    const string one=R"({"id":"D1","type":"DOG","category":"infantry","x":51,"y":49,"capabilities":["march"]})";
    const string two=R"({"id":"D2","type":"DOG","category":"infantry","x":62,"y":52,"capabilities":["march"]})";
    auto run=[&](int dogs,bool enabled,bool danger=false,bool seen=false,int tick=0) {
        Strategy bot;
        bot.gemScout=enabled;
        bot.gemPolicy=bot.minerGuard=true;
        ra_arena::MatchCache cache;
        string input=R"({"tick":)"+to_string(tick)+R"(,"maxOrdersPerStep":8,"rally":[100,100],"units":[)"+
            one+(dogs>1?","+two:"")+R"(],"buildings":[{"id":"yard","category":"building","type":"NACNST","x":50,"y":50}],"exploredTerrain":[{"x":50,"y":50,"cells":"gggg"}],"terrain":[)"+
            (seen?R"({"x":53,"y":54,"kind":5,"gems":true,"ore":450})":"")+R"(],"enemies":[)"+
            (danger?R"({"x":53,"y":51,"id":"foe","type":"HTNK","category":"vehicle"})":"")+"]}";
        auto view=ra_arena::detail::parser(input).run();
        return bot.act(view,cache,{0,0,0,1});
    };
    auto local=run(2,true),remote=run(2,false);
    check(local.size()==2 && remote.size()==2 && local.front().starts_with("r:0:march:D1:") &&
          local.front()!=remote.front(),"spare scout surveys locally");
    check(run(1,true)==run(1,false),"preserve lone scout");
    check(run(2,true,true)==run(2,false,true),"do not redirect a defender");
    check(run(2,true,false,true)==remote,"stop when nearby gems are known");
    check(run(2,true,false,false,240)==run(2,false,false,false,240),"early survey only");
}
}
int main() {
    try {preference();staging();safety();evidence();scout();}
    catch(const std::exception& e){std::cerr<<"FAILED "<<e.what()<<'\n';return 1;}
    std::cout<<"Gem selection, active trips, staging, safety and telemetry passed\n";
}
