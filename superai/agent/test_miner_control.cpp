#ifndef ICE_ECONOMY
#define ICE_ECONOMY
#endif
#ifndef ICE_MINERS_ONLY
#define ICE_MINERS_ONLY
#endif
#include "strategy_v2.hpp"
#include <iostream>

namespace {
using Orders=std::vector<std::string>;

void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
const std::string ref=R"({"id":"r1","type":"NAREFN","category":"building","x":35,"y":40})";
const std::string ore=R"({"kind":5,"x":43,"y":40,"ore":750},{"kind":5,"x":40,"y":43,"gems":true,"ore":750})";
const std::string offers=R"({"kind":"harvest","id":"ore","unit":"u1","x":43,"y":40},{"kind":"harvest","id":"gems","unit":"u1","x":40,"y":43})";

std::string truck(std::string mission="Guard",int cargo=0,bool canEnter=true,int id=1) {
    return "{\"id\":\"u"+std::to_string(id)+R"(","type":"HARV","category":"vehicle","y":40,"x":)"+
        std::to_string(39+id)+",\"mission\":\""+mission+"\",\"cargo\":"+std::to_string(cargo)+
        (canEnter?",\"capabilities\":[\"enter\"]}":"}");
}
struct Game {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=0;
    Orders step(const std::string& units,const std::string& actions=offers,
                const std::string& ground=ore,const std::string& refs=ref,const std::string& extra="") {
        std::string json="{\"tick\":"+std::to_string(tick++)+
            ",\"rally\":[80,80],\"maxOrdersPerStep\":8,\"units\":["+units+"],\"buildings\":["+refs+
            "],\"terrain\":["+ground+"],\"actions\":["+actions+"]"+extra+"}";
        auto view=ra_arena::detail::parser(json).run();
        std::array<float,64> x{};
        std::array<float,24> mask{};
        std::array<int,4> action{};
        bot.prepare(view,cache,x,mask,action);
        return bot.act(view,cache,action);
    }
    void idle(const std::string& units,int ticks=4) {
        for(int i=0;i<ticks;++i) check(step(units).empty(),"intervened before grace period");
    }
};
void jobs() {
    Game preferred;
    preferred.idle(truck());
    check(preferred.step(truck())==Orders{"gems"},"missed nearby gems");
    preferred.idle(truck(),12);
    Game cargo;
    auto loaded=truck("Guard",12);
    cargo.idle(loaded);
    check(cargo.step(loaded)==Orders{"r:4:enter:u1:r1"},"failed to deliver idle cargo");
    Game incapable;
    auto disabled=truck("Guard",12,false);
    incapable.idle(disabled);
    check(incapable.step(disabled).empty(),"missing enter capability");
    Game stalled;
    stalled.idle(truck("Harvest"),32);
    check(stalled.step(truck("Harvest"))==Orders{"gems"},"failed to reroute stalled worker");
    Game busy;
    for(int i=0;i<50;++i) check(busy.step(truck("Harvest",i%15)).empty(),"disturbed a productive miner");
    busy.idle(truck("Unload",6),60);
}

void safety() {
    Game threatened;
    threatened.idle(truck());
    check(threatened.step(truck(),offers,ore,ref,
        R"(,"enemies":[{"type":"HTNK","category":"vehicle","x":39,"y":48}])")==Orders{"ore"},
        "failed to avoid visible enemy");
    Game fog;
    fog.idle(truck());
    check(fog.step(truck(),offers,ore,ref,
        R"(,"exploredTerrain":[{"x":40,"y":43,"cells":"5"}])")==Orders{"ore"},
        "used fogged resource");
    Game depleted;
    depleted.idle(truck());
    check(depleted.step(truck(),offers,R"({"kind":5,"x":43,"y":40,"ore":0})").empty(),
          "used depleted resource");
    Game staging;
    staging.idle(truck());
    check(staging.step(truck(),R"({"kind":"move","unit":"u1","id":"advance","x":45,"y":40})",
        R"({"kind":5,"x":48,"y":40,"ore":500})")==Orders{"advance"},"no route toward ore");
    Game conflict;
    auto both=truck()+","+truck("Guard",0,true,2);
    conflict.idle(both);
    check(conflict.step(both,offers+R"(,{"kind":"harvest","id":"same","unit":"u2","x":40,"y":43})")
          ==Orders{"gems"},"double-booked deposit");
    Game working;
    check(working.step(truck("Harvest"),R"({"kind":"attack","unit":"u1","target":"e1","id":"attack"})",
          ore,ref,R"(,"enemies":[{"id":"e1","type":"E1","category":"infantry","x":42,"y":40}])").empty(),
          "retasked a working miner to combat");
}

void protectShipments() {
    std::string armored=R"(,"enemies":[{"id":"e1","type":"HTNK","category":"vehicle","x":44,"y":40}])";
    std::string moves=R"({"kind":"move","unit":"u1","id":"close","x":43,"y":40},
        {"kind":"move","unit":"u1","id":"evade","x":35,"y":40})";
    std::string farDock=R"({"id":"r2","type":"NAREFN","category":"building","x":24,"y":39})";
    std::string cargo=R"({"id":"u1","type":"HARV","category":"vehicle","x":40,"y":40,
        "mission":"Harvest","cargo":8,"moving":true,"health":65,"destinationX":43,"destinationY":40,
        "capabilities":["enter"]})";
    Game cashOut;
    check(cashOut.step(cargo,moves,ore,ref+","+farDock,armored)==Orders{"r:0:enter:u1:r2"},
          "partial cargo was not diverted to a safe refinery");
    check(cashOut.step(cargo,moves,ore,ref+","+farDock,armored).empty(),"repeated escape order");
    Game evade;
    check(evade.step(cargo,moves,ore,ref,armored)==Orders{"evade"},"entered an exposed dock");
    Game retreating;
    auto away=cargo;
    away.replace(away.find("43"),2,"35");
    check(retreating.step(away,moves,ore,ref,armored).empty(),"overrode an existing retreat");
    Game docking;
    check(docking.step(truck("Unload",5),moves,ore,ref,armored).empty(),"broke unload sequence");
    Game orphan;
    check(orphan.step(truck("Harvest"),moves,ore,"",armored)==Orders{"evade"},
          "worker stranded after losing refinery");
}
}

int main() {
    jobs();
    safety();
    protectShipments();
    std::cout<<"miner control tests passed\n";
}
