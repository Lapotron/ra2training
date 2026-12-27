// Offline public observations through the normal Strategy::act entry point.
#include "strategy.hpp"
#include <iostream>
#include <stdexcept>

namespace {
using Batch=std::vector<std::string>;
using std::string;
void check(bool ok,const char* what) {
    if(!ok) throw std::runtime_error(what);
}
string mobile(string id,string type,int x,int hp=100,string extra="",string category="vehicle") {
    return R"({"id":")"+id+R"(","type":")"+type+R"(","category":")"+category+
        R"(","x":)"+std::to_string(x)+R"(,"y":40,"health":)"+std::to_string(hp)+extra+"}";
}
string truck(string id="t",int x=60,int cargo=0,int hp=100,string mission="Harvest",string extra="") {
    return mobile(id,"HARV",x,hp,R"(,"mission":")"+mission+R"(","cargo":)"+std::to_string(cargo)+
                            R"(,"capabilities":["march","enter"])"+extra);
}
string offer(string id,string actor,string kind,int x) {
    return R"({"id":")"+id+R"(","unit":")"+actor+R"(","kind":")"+kind+
        R"(","x":)"+std::to_string(x)+R"(,"y":40})";
}
string attack(string actor) {
    return R"({"id":"fire-)"+actor+R"(","unit":")"+actor+R"(","target":"e","kind":"attack"})";
}
const string base=R"({"id":"yard","type":"NACNST","category":"building","x":40,"y":40})";
const string ref=R"({"id":"ref","type":"NAREFN","category":"building","x":42,"y":39})";
const string danger=mobile("e","MTNK",64);
const string out=offer("retreat","t","move",55);
struct Scene {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=0;
    Scene(){ bot.minerGuard=true; }
    Batch step(string own,string foes="",string actions="",int cap=8,string terrain="",string docks=ref,string production="") {
        string row=R"({"tick":)"+std::to_string(tick++)+R"(,"maxOrdersPerStep":)"+std::to_string(cap)+
            R"(,"economy":{"credits":1000},"rally":[90,40],"buildings":[)"+base+
            (docks.empty()?"":","+docks)+R"(],"units":[)"+own+R"(],"enemies":[)"+foes+
            R"(],"actions":[)"+actions+R"(],"terrain":[)"+terrain+R"(],"production":[)"+production+"]}";
        auto view=ra_arena::detail::parser(row).run();
        auto result=bot.act(view,cache,{0,0,0,1});
        check(int(result.size())<=cap,"order limit");
        return result;
    }
};

void eastern_dock() {
    const string choices=R"({"id":"east","kind":"place","type":"NAREFN","category":"building","x":47,"y":49},
         {"id":"south","kind":"place","type":"NAREFN","category":"building","x":49,"y":47})";
    const string ore=R"({"x":50,"y":50,"kind":5,"ore":100,"passable":2})";
    const string ready=R"({"type":"NAREFN","state":"ready","category":"building"})";
    Scene g;
    check(g.step("","",choices,8,ore,"",ready)==Batch{"south"},"legacy placement");
    g.bot.fieldDocks=true;
    const string bad=R"(,{"x":54,"y":48,"kind":5,"ore":0,"gems":true},
        {"x":54,"y":46,"kind":5,"ore":20,"obstructed":true},
        {"x":55,"y":46,"kind":5,"ore":20,"passable":1})";
    check(g.step("","",choices,8,ore+bad,"",ready)==Batch{"east"},"only value mineable ore from east dock");
}
void barracks_exit() {
    const string choices=R"({"id":"front","kind":"place","type":"NAHAND","category":"building","x":45,"y":40},
        {"id":"open","kind":"place","type":"NAHAND","category":"building","x":40,"y":45})";
    string yard;
    for(int x=38;x<=43;++x) for(int y=47;y<=50;++y) {
        if(!yard.empty()) yard+=",";
        yard+=R"({"x":)"+std::to_string(x)+R"(,"y":)"+std::to_string(y)+R"(,"passable":1,"kind":0})";
    }
    const string ready=R"({"type":"NAHAND","state":"ready","category":"building"})";
    Scene legacy,screen;
    screen.bot.humanTech=screen.bot.humanCover=screen.bot.humanBunker=true;
    check(legacy.step("","",choices,8,yard,"",ready)==Batch{"front"},"legacy front barracks");
    check(screen.step("","",choices,8,yard,"",ready)==Batch{"open"},"bunker needs walkable barracks exit");
}
void evade_and_recover() {
    Scene g;
    g.bot.minerGuard=false;
    check(g.step(truck(),danger,out).empty(),"opt in only");
    g.bot.minerGuard=true;
    check(g.step(truck(),danger,offer("wrong","t","move",63)+","+out)==Batch{"retreat"},"move away");
    check(g.step(truck("x",58),danger,out).empty(),"cooldown and stale offer");
    string job=offer("safe","new","harvest",54);
    for(int i=0;i<3;++i) check(g.step(truck("new",57,0,100,"Guard"),"",job).empty(),"brief safety hold");
    check(g.step(truck("new",57,0,100,"Guard"),"",job)==Batch{"safe"},"fresh harvest after retreat");
    check(g.bot.minerAlerts==1 && g.bot.minerEscapes==1 && g.bot.minerResumes==1,"incident counters");
    check(g.step(truck("new",57),"",job).empty(),"active native harvesting");
    Scene loaded;
    check(loaded.step(truck("t",60,7),danger,out)==Batch{"r:0:enter:t:ref"},"return cargo");
    check(loaded.step(truck("t",59,7,90,"Enter"),danger,out).empty(),"protect dock approach");
    check(loaded.step(truck("t",58,7,80,"Unload"),danger,out).empty(),"protect unloading");
    Scene unsafe;
    check(unsafe.step(truck("t",60,6),mobile("e","HTNK",56),out,8,"",ref).empty(),"no move toward danger");
    Scene retreat;
    check(retreat.step(truck("t",60,6,80,"Harvest",R"(,"moving":true,"destinationX":46,"destinationY":40)"),
          danger,out).empty(),"already moving to safety");
}
void observe_and_respond() {
    Scene g;
    string escort=mobile("support","HTK",56,100,R"(,"capabilities":["guard_target"])");
    check(g.step(truck()+","+escort,mobile("e","DOG",61,100,"","infantry"),out).empty(),"no scout alarm");
    check(g.step(truck("m",59,0,80)+","+escort,"",offer("hide","m","move",54))==
          Batch{"hide","r:1:guard_target:support:m"},"damage alone and visible friendly target");
    check(g.step(truck("other",38,0,30),"",offer("bad","other","move",39)).empty(),"no inherited damage");
    Scene air;
    air.bot.targetRules=true;
    string jet=mobile("e","JUMPJET",63,100,"","infantry");
    string units=truck()+","+mobile("aa","HTK",60)+","+mobile("tank","HTNK",60);
    check(air.step(units,jet,out+","+attack("aa")+","+attack("tank"))==
          Batch{"retreat","fire-aa"} && air.bot.escortsSent==1,"match anti-air weapon");
    Scene guard;
    string group=truck(), options=out;
    for(string id:{"a","b","c"}) {group+=","+mobile(id,"HTNK",60);options+=","+attack(id);}
    guard.step(group,danger,options);
    check(guard.bot.escortsSent==1,"mobilize at most one tank");
    Scene budget;
    string power=R"({"id":"power","type":"NAPOWR","kind":"produce","category":"building"})";
    check(budget.step(truck(),danger,out+","+power,3)==Batch{"power"},"reserve economy slots");
    Scene march;
    string terrain=R"({"x":55,"y":40,"kind":1,"passable":2},{"x":54,"y":40,"kind":1,"passable":0})";
    check(march.step(truck(),danger,"",8,terrain)==Batch{"r:0:march:t:55:40"},"sampled safe fallback");
}
void restore_work() {
    Scene g;
    string idle=truck("t",60,0,90,"Guard");
    string terrain=R"({"x":55,"y":40,"kind":5,"ore":0},{"x":52,"y":40,"kind":5,"ore":600},)"
                   R"({"x":53,"y":40,"kind":1,"passable":2})";
    string bad=offer("empty","t","harvest",55);
    for(int i=0;i<5;++i) check(g.step(idle,"",bad,8,terrain).empty(),"give native mining time");
    check(g.step(idle,"",bad,8,terrain)==Batch{"r:5:march:t:53:40"},"stage at a live patch");
    check(g.bot.minerResumes==0,"staging is not harvesting");
    for(int x:{58,56,54}) check(g.step(truck("x",x,0,90,"Move",R"(,"moving":true)")).empty(),
                              "do not interrupt recovery move");
    check(g.step(truck("new",53,0,90,"Guard"),"",offer("cut","new","harvest",52),8,terrain)==
          Batch{"cut"} && g.bot.minerResumes==1,"request fresh ore at destination");
    Scene stranded;
    for(int i=0;i<20;++i) check(stranded.step(truck(),"",bad,8,terrain,"").empty(),"no dock");
    Scene stalled;
    for(int i=0;i<18;++i) check(stalled.step(truck(),"",bad).empty(),"do not reset active harvesting");
    check(stalled.step(truck(),"",offer("live","t","harvest",55))==Batch{"live"},"restart after stall");
}
void battle_response() {
    Scene stock;
    string drone=mobile("e","DRON",71);
    check(stock.step(truck(),drone,out).empty(),"stock keeps old drone reaction distance");
    Scene defense;
    defense.bot.battlePolicy=true;
    string armor=mobile("a","HTNK",63);
    check(defense.step(truck()+","+armor,drone,out+","+attack("a"))==Batch{"retreat","fire-a"} &&
          defense.bot.escortsSent==1,"intercept drone before contact and flee");
    Scene escort;
    escort.bot.battlePolicy=true;
    string aa=mobile("aa","HTK",55,100,R"(,"capabilities":["guard_target"])");
    string approach=mobile("e","MTNK",69);
    check(escort.step(truck()+","+aa,approach,out)==Batch{"r:0:guard_target:aa:t"} &&
          !escort.bot.minerEscapes,"call nearby support while still producing");
    string guarding=mobile("z","HTK",56,100,R"(,"mission":"Area_Guard","capabilities":["guard_target"])");
    check(escort.step(truck("m")+","+guarding,approach).empty() &&
          escort.bot.escortsSent==1,"keep a local support guard without stale identifiers");
    Scene flank;
    flank.bot.battlePolicy=true;
    flank.step(truck()+","+mobile("far","HTNK",75),drone,out+","+attack("far"));
    check(!flank.bot.escortsSent,"do not peel away distant attackers");
    Scene infantry;
    infantry.bot.battlePolicy=true;
    auto idle=mobile("e","E2",63,100,"","infantry");
    infantry.step(truck()+","+aa,idle,out);
    check(!infantry.bot.escortsSent && !infantry.bot.minerEscapes,"passive miner gun handles a lone rifle");
    Scene blind;
    blind.bot.battlePolicy=true;
    blind.step(truck());
    auto running=truck("other",61,0,85,"Harvest",R"(,"moving":true)");
    check(blind.step(running,"",offer("home","other","move",55)).empty() &&
          !blind.bot.escortsSent,"avoid repeated blind redirects of a moving miner");
    Scene cargo;
    cargo.bot.battlePolicy=true;
    check(cargo.step(truck("t",60,8),drone,out)==Batch{"r:0:enter:t:ref"},"deliver carried ore away from drone");
    check(cargo.step(truck("u",59,8,80,"Enter"),danger).empty(),"preserve dock handshake during raid");
}
void battle_recovery() {
    Scene work;
    work.bot.battlePolicy=true;
    string stuck=truck("t",60,0,80,"Move",R"(,"moving":true,"destinationX":52,"destinationY":40)");
    string ore=offer("ore","t","harvest",57);
    for(int i=0;i<12;++i) check(work.step(stuck,"",ore).empty(),"give movement time");
    check(work.step(stuck,"",ore)==Batch{"ore"},"recover a motionless truck with stale movement state");
    for(int i=0;i<9;++i) check(work.step(stuck,"",ore).empty(),"no rapid harvest retries");
    Scene loaded;
    loaded.bot.battlePolicy=true;
    for(int i=0;i<12;++i) loaded.step(truck("t",60,3));
    check(loaded.step(truck("t",60,4)).empty(),"fresh cargo resets idle evidence");
    for(int i=0;i<11;++i) loaded.step(truck("t",60,4));
    check(loaded.step(truck("t",60,4))==Batch{"r:24:enter:t:ref"},"cash in stalled partial load");
    Scene blocked;
    blocked.bot.battlePolicy=true;
    for(int i=0;i<5;++i)
        check(blocked.step(truck("t",73,3,100,"Guard"),mobile("e","HTNK",57)).empty(),
              "no return through an observed armor line");
}
}
int main() {
    try {
        eastern_dock();
        barracks_exit();
        evade_and_recover();
        observe_and_respond();
        restore_work();
        battle_response();
        battle_recovery();
        std::cout<<"Miner guard checks passed\n";
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
