// Offline observations, using production Strategy::act and public offers only.
#include "strategy.hpp"
#include <iostream>
#include <stdexcept>

namespace {
using S=std::string;
using Batch=std::vector<S>;
void check(bool ok,const char* why) {if(!ok) throw std::runtime_error(why);}
S object(S id,S type,int x,S kind="infantry",S extra="") {
    return R"({"id":")"+id+R"(","type":")"+type+R"(","category":")"+kind+
        R"(","x":)"+std::to_string(x)+R"(,"y":42)"+extra+"}";
}
S fire(S actor,S target) {
    return R"({"kind":"attack","id":")"+actor+"-"+target+
        R"(","unit":")"+actor+R"(","target":")"+target+R"("})";
}
const S site=object("yard","NACNST",42,"building")+","+object("factory","NAWEAP",64,"building");
const S dog=object("dog","DOG",61);
const S rifle=object("rifle","E2",61);
const S tech=object("eng","SENGINEER",63);
const S mind=object("mind","YURI",62);
struct Game {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=300;
    explicit Game(bool use=true) {bot.interceptPolicy=use;bot.targetRules=true;}
    Batch step(S own,S foes,S actions,int cap=8,S buildings=site) {
        S line=R"({"maxOrdersPerStep":)"+std::to_string(cap)+R"(,"tick":)"+std::to_string(tick++)+
            R"(,"economy":{"credits":450},"rally":[80,60],"buildings":[)"+buildings+
            R"(],"units":[)"+own+R"(],"enemies":[)"+foes+R"(],"actions":[)"+actions+"]}";
        auto view=ra_arena::detail::parser(line).run();
        auto result=bot.act(view,cache,{0,0,0,1});
        check(int(result.size())<=cap,"action limit");
        return result;
    }
};
void capture() {
    auto offers=fire("dog","mind")+","+fire("dog","eng");
    Game old(false),guard;
    check(old.step(dog,mind+","+tech,offers)==Batch{"dog-mind"},"stock preference preserved");
    check(guard.step(dog,mind+","+tech,offers)==Batch{"dog-eng"} &&
          guard.bot.interceptCapture==1,"protect remote factory before another infantry target");
    check(guard.step(dog,"",offers).empty() && guard.bot.interceptCapture==0,"ignore stale aliases");
    check(guard.step(dog,tech,"").empty(),"no offered shot");
    auto current=object("dog","DOG",61,"infantry",R"(,"moving":true,"target":"eng")");
    check(guard.step(current,tech+","+mind,offers).empty() &&
          guard.bot.interceptCapture==0,"retain existing pursuit without resending");
    for(S type:{"ENGINEER","YENGINEER","TANY","GHOST","IVAN"}) {
        Game g;
        check(g.step(rifle,object("e",type,63),fire("rifle","e"))==Batch{"rifle-e"} &&
              g.bot.interceptCapture==1,"counter visible saboteur with close rifle");
    }
    Game hidden;
    hidden.step(rifle,tech,fire("rifle","eng"),8,object("yard","NACNST",42,"building"));
    check(hidden.bot.interceptCapture==0,"no capture response without a threatened structure");
    Game jobs;
    jobs.step(dog,tech,fire("dog","eng"),3);
    check(jobs.bot.interceptCapture==0,"keep economy slots");
}
void control() {
    auto tank=object("tank","HTNK",66,"vehicle");
    Game g;
    check(g.step(tank+","+dog,mind,fire("dog","mind"))==Batch{"dog-mind"} &&
          g.bot.interceptControl==1,"dog counters controller threatening armor");
    check(g.step(tank+","+dog,"","").empty() && g.bot.interceptControl==0,
          "do not report an earlier order on later observations");
    Game priority;
    auto turret=object("gun","NALASR",64,"building");
    auto orders=priority.step(tank+","+dog,mind,fire("dog","mind")+","+fire("gun","mind"),8,site+","+turret);
    check(!orders.empty() && orders.front()=="gun-mind" && priority.bot.interceptControl==1,
          "prefer local turret without issuing a second intercept");
    Game busy;
    auto focused=object("rifle","E2",61,"infantry",R"(,"target":"other","canFireAtTarget":true)");
    check(busy.step(focused,tech,fire("rifle","eng")).empty() &&
          !busy.bot.interceptCapture,"preserve a different active shot");
    Game unguarded;
    unguarded.step(dog,mind,fire("dog","mind"));
    check(!unguarded.bot.interceptControl,"a regular Yuri cannot capture a building");
    Game prime;
    prime.step(dog,object("e","YURIPR",62),fire("dog","e"));
    check(!prime.bot.interceptControl,"no incompatible dog attack on Yuri Prime");
    prime.step(rifle,object("e","YURIPR",62),fire("rifle","e"));
    check(prime.bot.interceptControl==1,"building mind control is a threat");
    Game distant;
    distant.step(object("rifle","E2",50),tech,fire("rifle","eng"));
    check(!distant.bot.interceptCapture,"no distant pursuit order");
    Game squad;
    squad.step(tank+","+object("miner","HARV",63,"vehicle"),tech,fire("tank","eng")+","+fire("miner","eng"));
    check(!squad.bot.interceptCapture,"do not requisition tanks or miners");
}
}
int main() {
    try {capture();control();std::cout<<"Interception checks passed\n";}
    catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
