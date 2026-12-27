#include "strategy.hpp"
#include <iostream>
#include <stdexcept>

namespace {
using S=std::string;
using Batch=std::vector<S>;
void check(bool x,const char* reason) {if(!x) {std::cerr<<reason<<std::endl; throw std::runtime_error(reason);}}
S tank(S id,int x,int y=40,int hp=100,S extra="") {
    return R"({"type":"HTNK","category":"vehicle","id":")"+id+R"(","x":)"+std::to_string(x)+
        R"(,"y":)"+std::to_string(y)+R"(,"health":)"+std::to_string(hp)+
        R"(,"capabilities":["attack_march","march","stop"])"+extra+"}";
}
const S group=tank("a",46)+","+tank("b",47)+","+tank("c",48);
const S base=R"({"type":"GACNST","id":"Y","category":"building","x":94,"y":40})";
const S victim=R"({"type":"MTNK","id":"E","category":"vehicle","x":52,"y":40})";
const S foe=R"({"type":"MTNK","id":"F","category":"vehicle","x":53,"y":40})";
const S house=R"({"type":"NACNST","id":"yard","category":"building","x":40,"y":40},{"type":"NAWEAP","id":"factory","category":"building","x":42,"y":40},{"type":"NAREFN","id":"ref","category":"building","x":41,"y":41})";
S hit(S u,S e) {
    return R"({"kind":"attack","unit":")"+u+R"(","id":")"+u+e+R"(","target":")"+e+R"("})";
}
struct Game{
    Strategy bot;
    ra_arena::MatchCache cache;
    int time=0;
    Game(){bot.squads=true;bot.opening="R431";}
    Batch act(S units,S enemy=base,S offers="",int cap=8,int posture=0,int objective=0,S buildings=house){
        auto row=R"({"tick":)"+std::to_string(time++)+R"(,"maxOrdersPerStep":)"+std::to_string(cap)+
            R"(,"economy":{"credits":2300},"rally":[80,80],"exploredTerrain":[],"buildings":[)"+buildings+
            R"(],"units":[)"+units+R"(],"enemies":[)"+enemy+R"(],"actions":[)"+offers+"]}";
        auto view=ra_arena::detail::parser(row).run();
        return bot.act(view,cache,{0,0,objective,posture});
    }
};
void fieldColumn() {
    Game column;
    column.bot.fieldPolicy=column.bot.battlePolicy=column.bot.decisionPolicy=true;
    Game split=column, recall=column, danger=column, patient=column, timer=column;
    S four=group+","+tank("d",49);
    check(column.act(group).empty() && column.bot.squadPhase=="assemble","factory can reinforce a clear route");
    check(column.act(four).size()==4 && column.bot.squadPhase=="advance","release a supported four-tank wave");
    check(patient.act(four,base,"",8,1).empty(),"patient plan requests a fifth gun");
    check(patient.act(four+","+tank("e",48,41),base,"",8,1).size()==5,"release larger patient group");
    for(int i=0;i<48;++i) timer.act(group);
    check(timer.bot.squadPhase=="assemble" && timer.act(group).size()==3,"do not wait forever for reinforcements");
    split.act(four);
    S divided=tank("a",58)+","+tank("b",68);
    auto orders=split.act(divided);
    check(split.bot.squadPhase=="advance" && orders.size()==2 &&
          orders[0].find(":a:62:")!=S::npos && orders[1].find(":b:63:")!=S::npos,
          "temporary terrain split pulls both units to a local meeting point");
    auto delayed=split;
    orders=split.act(tank("a",62)+","+tank("b",64));
    check(split.bot.squadReady==2 && split.bot.squadPhase=="advance" &&
          orders.size()==2 && orders[0].starts_with("r:2:march:a:9"),"reunited survivors resume the crossing");
    for(int i=0;i<10;++i) delayed.act(divided);
    check(delayed.bot.squadPhase=="regroup","bounded rendezvous on a blocked path");
    S front=tank("a",58)+","+tank("b",59)+","+tank("c",60)+","+tank("d",61);
    recall.act(front);
    for(int i=0;i<16;++i) recall.act(front,base,"",8,2);
    check(recall.bot.squadPhase=="advance","healthy column tolerates a short defensive request");
    S engaged=tank("a",58,40,100,R"(,"target":"Z","targetInRange":true)")+
              ","+tank("b",59)+","+tank("c",60)+","+tank("d",61);
    const S threat=R"({"type":"MTNK","id":"Z","category":"vehicle","x":63,"y":40})";
    orders=recall.act(engaged,threat,"",8,2);
    check(recall.bot.squadPhase=="regroup" && orders.size()==3 &&
          std::none_of(orders.begin(),orders.end(),[](S o){return o.find(":a:")!=S::npos;}),
          "retain live supporting fire during ordered withdrawal");
    danger.act(four);
    danger.act(divided,victim);
    check(danger.bot.squadPhase=="defend","base emergency overrides local rendezvous");
}
void drones() {
    const S sick=R"(,"parasite":true)";
    const S ready=R"(,"weaponReady":true)";
    const S victimTank=tank("v",50,40,10,sick);
    const S gun=tank("g",46,40,100,ready);
    const S force=R"({"kind":"force_attack","id":"finish","unit":"g","target":"v","x":50,"y":40})";
    const S drone=R"({"id":"new","type":"DRON","category":"vehicle","x":49,"y":40,"health":20})";
    auto has=[](const Batch& a,S order){return std::find(a.begin(),a.end(),order)!=a.end();};
    Game legacy;
    legacy.bot.battlePolicy=legacy.bot.decisionPolicy=true;
    check(!has(legacy.act(gun+","+victimTank,base,force),"finish"),"friendly fire disabled by default");
    Game g=legacy;
    g.bot.dronePolicy=true;
    auto a=g.act(gun+","+victimTank,base,force);
    check(a==Batch{"finish"} && g.bot.droneInfected==1 && g.bot.droneFinishes==1 &&
          g.bot.squadCore==1,"single authorized shot on isolated dying tank");
    const auto held=tank("g",46,40,100,R"(,"mission":"Attack","target":"v")");
    check(g.act(held+","+victimTank,base,force).empty(),"preserve existing shot");
    check(has(g.act(held+","+tank("v",50,40,10)),"r:3:stop:g"),"stop firing when cured");
    for(const auto& target:{tank("v",50,40,5), tank("v",50,40,20,sick),
                           tank("v",50,40,5,sick+R"(,"occupants":1)"),
                           tank("v",50,40,5,sick+R"(,"passengers":["rider"])"),
                           tank("v",50,40,5,sick+R"(,"cargo":5)"),
                           tank("v",50,40,5,R"(,"parasite":false)"),
                           tank("v",50,40,5,R"(,"parasite":1)")}) {
        check(!has(g.act(gun+","+target,base,force),"finish"),"unsafe friendly target");
    }
    for(S offer:{"",R"({"kind":"force_attack","id":"finish","unit":"g","x":50,"y":40})",
                   R"({"kind":"force_attack","id":"finish","unit":"g","target":"v","x":49,"y":40})",
                   R"({"kind":"force_attack","id":"finish","unit":"g","target":"old"})",
                   R"({"kind":"attack","id":"finish","unit":"g","target":"v"})"}) {
        check(!has(g.act(gun+","+victimTank,base,offer),"finish"),"no blind or stale fire");
    }
    check(!has(g.act(tank("g",46,40,40,ready)+","+victimTank,base,force),"finish"),"protect damaged shooter");
    check(!has(g.act(tank("g",46,40,100)+","+victimTank,base,force),"finish"),"require ready gun");
    const S empty=tank("g",46,40,100,ready+R"(,"ammo":0,"maxAmmo":4)");
    check(!has(g.act(empty+","+victimTank,base,force),"finish"),"never use empty gun to finish");
    check(!has(g.act(empty,drone,hit("g","new")),"gnew"),"never divert empty gun to drone");
    const S nearby=tank("b",49);
    const S move=R"({"kind":"move","id":"isolate","unit":"v","x":54,"y":40})";
    a=g.act(gun+","+victimTank+","+nearby,base,force+","+move);
    check(a==Batch{"isolate"} && g.bot.droneIsolations==1 && g.bot.squadReady==2,
          "separate before blast, no competing regroup or launch");
    a=g.act(gun+","+tank("v",50,40,90,sick)+","+nearby,base,force+","+move);
    check(a==Batch{"isolate"} && g.bot.squadReady==2,"infected tank cannot supply third gun");
    const S ifv=R"({"id":"i","type":"FV","category":"vehicle","mode":"repair","x":54,"y":40})";
    const S repair=R"({"kind":"repair_vehicle","id":"heal","unit":"i","target":"v","x":50,"y":40})";
    a=g.act(gun+","+victimTank+","+ifv,base,force+","+repair);
    check(a==Batch{"heal"} && g.bot.droneRepairs==1 && !g.bot.droneFinishes,"prefer actual repair");
    const S depot=R"(,{"type":"NADEPT","category":"building","id":"d","online":true,"x":51,"y":40})";
    const S canEnter=R"({"id":"v","type":"HTNK","category":"vehicle","x":50,"y":40,"health":10,"parasite":true,"capabilities":["enter"]})";
    a=g.act(gun+","+canEnter,base,force,8,0,0,house+depot);
    check(a==Batch{"r:"+std::to_string(g.time-1)+":enter:v:d"} && g.bot.droneRepairs==1,
          "powered service depot for damaged vehicle");
    const S truck=R"({"id":"m","type":"HARV","category":"vehicle","x":49,"y":41,"health":10,"parasite":true})";
    const S dog=R"({"id":"dog","type":"DOG","category":"infantry","x":48,"y":40})";
    const S aa=R"({"id":"aa","type":"NAFLAK","category":"building","x":48,"y":40})";
    a=g.act(gun+","+truck+","+dog+","+aa,drone,hit("dog","new")+","+hit("aa","new")+","+hit("g","new"));
    check(has(a,"gnew") && !has(a,"dognew") && !has(a,"aanew") &&
          g.bot.droneInterceptions==1 && !g.bot.droneFinishes,"cover miner with compatible attack");
    a=g.act(gun+","+victimTank+","+ifv,drone,force+","+repair+","+hit("g","new"),2);
    check(a==Batch{"gnew","heal"} && g.bot.droneInterceptions==1 && g.bot.droneRepairs==1,
          "protect the repair pair from a visible released drone");
    check(!has(g.act(gun,base,hit("g","new")),"gnew") && !g.bot.droneInterceptions,
          "no stale drone alias");
    S hostile=R"({"id":"v","type":"MTNK","category":"vehicle","x":49,"y":40,"health":10})";
    check(has(g.act(gun,hostile,hit("g","v")+","+force),"gv") && !g.bot.droneFinishes,
          "ordinary attack on a visible wounded enemy tank");
}
}
int main(){
    fieldColumn();
    drones();
    Game rally;
    auto a=rally.act(tank("a",47)+","+tank("b",63)+","+tank("c",72));
    check(rally.bot.squadPhase=="assemble" && rally.bot.squadReady==1,"no global count launch");
    check(a.size()==2,"reserve tank stays at assembly");
    a=rally.act(group);
    check(rally.bot.squadPhase=="advance" && a.size()==3,"three together");
    for(const auto& id:a) check(id.starts_with("r:1:march:") && id.find(":9")!=S::npos,"common destination");
    a=rally.act(tank("a",58)+","+tank("b",60)+","+tank("c",59)+","+tank("d",46));
    check(a.size()==3 && rally.bot.squadReady==3,"reinforcement does not drip into battle");
    a=rally.act(tank("a",61)+","+tank("b",62)+","+tank("d",46)+","+tank("e",47));
    check(a.size()==4 && rally.bot.squadReady==2 && a[2].find(":d:63:")!=S::npos,
          "rear pair moves to join the advancing group");
    a=rally.act(tank("a",61,40,100,R"(,"target":"E","canFireAtTarget":true)"),
        R"({"id":"E","type":"MTNK","category":"vehicle","x":65,"y":40})",hit("a","E"));
    check(rally.bot.squadPhase=="regroup" && a.size()==1 && a.front().starts_with("r:4:march:"),
          "lone survivor breaks contact");
    Game hold;
    hold.bot.opening="R451";
    hold.act(group,base,"",8,2);
    check(hold.bot.squadPhase=="assemble","defensive posture waits for strength");
    Game protect;
    a=protect.act(group,victim+","+foe,hit("a","E")+","+hit("b","F")+","+hit("b","E")+","+hit("c","E"));
    check(protect.bot.squadPhase=="defend" && a==Batch{"aE","bE","cE"},"focus on shared legal threat");
    a=protect.act(group,base,hit("b","E"));
    check(std::find(a.begin(),a.end(),"bE")==a.end(),"drop vanished contact");
    Game bounded;
    check(bounded.act(group,base,"",1).size()==1,"respect cap without fallback");
    Game siege;
    S goal=R"({"type":"GAWEAP","id":"Y","category":"building","x":60,"y":40})";
    S screen=R"({"type":"E1","id":"I","category":"infantry","x":58,"y":40})";
    a=siege.act(group,goal+","+screen,hit("a","Y")+","+hit("b","Y")+","+hit("c","Y")+","+hit("c","I"));
    check(a==Batch{"aY","bY","cY"},"coordinated building assault at approach");
    Game solo;
    a=solo.act(group,goal,hit("c","Y"));
    check(std::find(a.begin(),a.end(),"cY")==a.end(),"one long-range offer cannot split the squad");
    Game catchup;
    catchup.act(group);
    a=catchup.act(tank("a",54)+","+tank("b",55)+","+tank("c",54,41)+","+tank("d",63,40,15));
    check(std::any_of(a.begin(),a.end(),[](S id){return id.starts_with("r:1:march:d:");}),"wounded return first");
    Game watch;
    watch.bot.contactGuard=true;
    a=watch.act(tank("a",55)+","+tank("b",56)+","+tank("c",57),
        R"({"id":"M","type":"MGTK","category":"vehicle","x":59,"y":40})",
        hit("a","M")+","+hit("b","M"));
    check(watch.bot.squadPhase=="assemble" && a.size()>=2,"busy guards cannot authorize a lone attack");
    Game economy;
    const S buy=R"({"kind":"produce","type":"HARV","category":"vehicle","id":"miner"},{"kind":"produce","type":"HTNK","category":"vehicle","id":"rhino"})";
    const S truck=R"({"id":"T","type":"HARV","x":39,"y":40})";
    economy.bot.armorStart=true;
    check(economy.act(truck,base,buy)==Batch{"miner"},"protect income recovery");
    check(economy.act(truck+R"(,{"id":"Q","type":"HARV","x":42,"y":39})",base,buy)==Batch{"rhino"},
          "can prioritize second tank after two miners");
    // Same opening and observation. The ordinary mechanized wave gate waits
    // for six tanks on R604 even when a healthy three-tank column is ready.
    Game old, attack, stage, fallback;
    for(auto* g:{&old,&attack,&stage,&fallback}) g->bot.opening="R604";
    for(auto* g:{&attack,&stage,&fallback}) g->bot.decisionPolicy=true;
    check(old.act(group).empty() && old.bot.squadPhase=="assemble","legacy opening remains unchanged");
    a=attack.act(group);
    check(a.size()==3 && attack.bot.squadPhase=="advance","attack releases a supported early column");
    check(stage.act(group,base,"",8,1).empty() && stage.bot.squadPhase=="assemble","patient staging");
    a=stage.act(group+","+tank("d",47,41),base,"",8,1);
    check(a.size()==4 && stage.bot.squadPhase=="advance","patient column releases at four");
    const S front=tank("a",58)+","+tank("b",59)+","+tank("c",60);
    for(int i=1;i<8;++i) attack.act(front);
    for(int i=0;i<8;++i) {
        a=attack.act(front,base,"",8,2);
        check(attack.bot.squadPhase=="advance" && a.size()==3 &&
              std::all_of(a.begin(),a.end(),[](S x){return x.find(":9")!=S::npos;}),
              "one defensive sample cannot reverse an intact column");
    }
    for(int i=0;i<8;++i) attack.act(front);
    for(int i=0;i<8;++i) attack.act(front,base,"",8,2);
    check(attack.bot.squadPhase=="advance","separated defensive samples do not accumulate");
    a=attack.act(front,base,"",8,2);
    check(attack.bot.squadPhase=="regroup" && a.size()==3 &&
          std::all_of(a.begin(),a.end(),[](S x){return x.starts_with("r:32:march:") && x.find(":9")==S::npos;}),
          "second consecutive defensive sample recalls the whole column");
    for(int i=1;i<8;++i) attack.act(front,base,"",8,2);
    check(attack.act(group).size()==3 && attack.bot.squadPhase=="advance",
          "release after one interval without extending the withdrawal timer");
    a=attack.act(group,victim,hit("a","E")+","+hit("b","E")+","+hit("c","E"),8,2,1);
    check(attack.bot.squadPhase=="defend" && a==Batch{"aE","bE","cE"},"emergency overrides recall");
    Game homeGuard, danger, loss;
    for(auto* g:{&homeGuard,&danger,&loss}) g->bot.decisionPolicy=true;
    for(int i=0;i<16;++i)
        check(homeGuard.act(group,base,"",8,2).empty(),"hold healthy reserves without needless marches");
    check(homeGuard.act(group).size()==3 && homeGuard.bot.squadPhase=="advance",
          "a hold at home does not put the next attack on cooldown");
    danger.act(group);
    loss.act(group);
    for(int i=1;i<8;++i) {danger.act(front); loss.act(front);}
    const S heavy=R"({"type":"MTNK","id":"Z1","x":61,"y":40},{"type":"MTNK","id":"Z2","x":62,"y":40},{"type":"MTNK","id":"Z3","x":63,"y":40},{"type":"MTNK","id":"Z4","x":64,"y":40})";
    danger.act(front,heavy,"",8,2);
    check(danger.bot.squadPhase=="regroup","superior local opposition allows immediate recall");
    loss.act(tank("a",58)+","+tank("b",59)+","+tank("c",60,40,35),base,"",8,2);
    check(loss.bot.squadPhase=="regroup","a damaged and depleted frontline may withdraw immediately");
    check(fallback.act(group,base,"",1).empty() && fallback.bot.squadPhase=="assemble",
          "a single order slot cannot launch the first tank alone");
    fallback.act(tank("a",46)+","+tank("b",47)+","+tank("c",48,40,40));
    check(fallback.bot.squadPhase=="assemble","wounded tank cannot supply the third gun");
    Game patient;
    patient.bot.decisionPolicy=true;
    for(int i=0;i<80;++i) patient.act(group,base,"",8,1);
    check(patient.bot.squadPhase=="assemble","bounded wait holds");
    check(patient.act(group,base,"",8,1).size()==3 && patient.bot.squadPhase=="advance",
          "bounded wait releases a supported column");
    const S choice=R"({"id":"B","type":"GAWEAP","category":"building","x":64,"y":40},{"id":"M","type":"CMIN","category":"vehicle","x":64,"y":41},{"id":"T","type":"MTNK","category":"vehicle","x":64,"y":39},{"id":"A","type":"SHAD","category":"vehicle","x":60,"y":43})";
    S options;
    for(S from:{"a","b","c"}) for(S to:{"A","B","M","T"}) options+=(options.empty()?"":S(","))+hit(from,to);
    for(int objective=0;objective<3;objective++){
        Game alternative;
        alternative.bot.decisionPolicy=true;
        S expected=S(1,"BMT"[objective]);
        a=alternative.act(front,choice,options,8,0,objective);
        check(a==Batch{"a"+expected,"b"+expected,"c"+expected},"concentrate all guns on selected legal objective");
    }
    Game hidden;
    hidden.bot.decisionPolicy=true;
    a=hidden.act(front,base,options,8,0,1);
    check(a.size()==3 && std::all_of(a.begin(),a.end(),[](S x){return x.starts_with("r:0:march:");}),
          "expired contacts and unsupported offers do not produce attacks");
    Game isolated;
    isolated.bot.decisionPolicy=true;
    a=isolated.act(group,goal,hit("c","Y"));
    check(std::find(a.begin(),a.end(),"cY")==a.end(),"no lone pursuit on policy attack");
    const S weak=R"({"id":"W","type":"MTNK","category":"vehicle","health":20,"x":63,"y":40})";
    const S strong=R"({"id":"S","type":"MTNK","category":"vehicle","health":100,"x":62,"y":40})";
    const S factory=R"({"id":"P","type":"GAWEAP","category":"building","health":100,"x":72,"y":40})";
    Game finish, lock, town, defendGate, reserve, pursuit;
    for(auto* g:{&finish,&lock,&town,&defendGate,&reserve,&pursuit}) {
        g->bot.decisionPolicy=true; g->bot.battlePolicy=true;
    }
    S guns;
    for(S from:{"a","b","c"}) for(S to:{"S","W","P"}) guns+=(guns.empty()?"":S(","))+hit(from,to);
    a=finish.act(front,weak+","+strong+","+factory,guns);
    check(a==Batch{"aW","bW","cW"},"finish the damaged tank before a remote factory");
    a=finish.act(front,factory,guns);
    check(a==Batch{"aP","bP","cP"},"resume a supported siege once the screen is gone");
    const S locked=tank("a",58,40,100,R"(,"target":"W","targetInRange":true)")+
                   ","+tank("b",59)+","+tank("c",60);
    a=lock.act(locked,weak+","+factory,hit("a","P")+","+hit("b","P")+","+hit("c","P"));
    check(a==Batch{"bP","cP"},"preserve a live shot while the supported pair attacks");
    a=lock.act(locked,weak+","+factory,hit("a","P")+","+hit("b","P"));
    check(std::find(a.begin(),a.end(),"bP")==a.end(),"a busy gun cannot authorize a solo charge");
    const S reserves=tank("d",46)+","+tank("e",47);
    town.act(front);
    a=town.act(front+","+reserves,base+","+victim,hit("d","E")+","+hit("e","E"));
    check(town.bot.squadPhase=="advance" && std::find(a.begin(),a.end(),"dE")!=a.end() &&
          std::find(a.begin(),a.end(),"eE")!=a.end(),"local pair handles a covered raid");
    a=town.act(front+","+reserves,base+","+victim+","+foe);
    check(town.bot.squadPhase=="defend","uncovered additional intruder recalls the column");
    defendGate.act(front);
    a=defendGate.act(front+","+reserves,base+R"(,{"id":"R","type":"ENGINEER","category":"infantry","x":46,"y":39})",
                     hit("d","R")+","+hit("e","R"));
    check(defendGate.bot.squadPhase=="defend","engineer emergency still recalls");
    a=reserve.act(tank("d",46,40,35),R"({"id":"M","type":"HARV","category":"vehicle","x":48,"y":40})",hit("d","M"));
    check(a==Batch{"dM"},"damaged reserve can fire locally");
    a=reserve.act(tank("d",44,40,35),victim,hit("d","E"));
    check(a.empty(),"damaged reserve does not pursue");
    a=pursuit.act(group,foe,hit("a","F"));
    check(std::find(a.begin(),a.end(),"aF")==a.end(),"no unsupported pursuit beyond the local firing band");
    std::cout<<"Tank squad checks passed\n";
}
