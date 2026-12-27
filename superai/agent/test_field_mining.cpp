// Offline public SDK observations. No game resources, actor or matches.
#ifndef FIELD_MINING
#define FIELD_MINING
#endif
#include "strategy.hpp"
#include <iostream>

namespace {
using Batch=std::vector<std::string>;
void check(bool value,const char* message) {
    if (!value) throw std::runtime_error(message);
}
const std::string ref=R"({"id":"u9","type":"NAREFN","category":"building","x":35,"y":39})";
const std::string other=R"({"id":"u8","type":"NAREFN","category":"building","x":22,"y":39})";
const std::string ore=R"({"kind":5,"x":43,"y":40,"ore":750},{"kind":5,"x":40,"y":43,"gems":true,"ore":750})";
const std::string harvest=R"({"kind":"harvest","id":"ore","unit":"u1","x":43,"y":40},{"kind":"harvest","id":"gem","unit":"u1","x":40,"y":43})";
const std::string moves=R"({"unit":"u1","kind":"move","id":"east","x":45,"y":40},{"unit":"u1","kind":"move","id":"west","x":35,"y":40})";
const std::string tank=R"(,"enemies":[{"id":"e1","type":"MTNK","category":"vehicle","x":44,"y":40}])";

std::string truck(std::string mission="Guard", int cargo=0, int x=40,int id=1,
                  std::string extra=R"(,"capabilities":["enter"])") {
    return "{\"type\":\"HARV\",\"category\":\"vehicle\",\"id\":\"u"+std::to_string(id)+
        "\",\"x\":"+std::to_string(x)+",\"y\":40,\"mission\":\""+mission+
        "\",\"cargo\":"+std::to_string(cargo)+extra+"}";
}

struct Game {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=0;
    Game() {bot.opening="R351";}
    Batch step(const std::string& trucks,const std::string& offers=harvest,
               const std::string& ground=ore,const std::string& refs=ref,
               const std::string& extra="",int cap=8) {
        auto text="{\"tick\":"+std::to_string(tick++)+",\"maxOrdersPerStep\":"+std::to_string(cap)+
            ",\"rally\":[80,80],\"units\":["+trucks+"],\"buildings\":["+refs+"],\"terrain\":["+
            ground+"],\"actions\":["+offers+"]"+extra+"}";
        auto view=ra_arena::detail::parser(text).run();
        return bot.act(view,cache,{});
    }
    void quiet(const std::string& trucks,int n=4) {
        while (n-->0) check(step(trucks).empty(),"premature miner order");
    }
};

void native() {
    Game game;
    for (int i=0;i<40;++i)
        check(game.step(truck("Harvest",i)).empty(),"broke native loading");
    game.quiet(truck("Enter",40,38),10);
    game.quiet(truck("Unload",40,38),20);
    game.quiet(truck("Unload",0,38),5);
    check(game.bot.minedTrips==1 && game.bot.reroutes==0,"dock trip accounting");
    Game ret;
    const auto cargo=truck("Harvest",40,40,1,R"(,"moving":true,"destinationX":38,"destinationY":40,"capabilities":["enter"])");
    ret.quiet(cargo,15);
    Game gap;
    gap.quiet(truck(),3);
    gap.step("");
    gap.quiet(truck());
    check(gap.step(truck())==Batch{"gem"},"failed restart after missing truck");
}
void stalls() {
    Game game;
    game.quiet(truck("Harvest"),14);
    check(game.step(truck("Harvest"))==Batch{"gem"},"stuck Harvest");
    game.quiet(truck("Harvest"),7);
    check(game.bot.reroutes==1,"order spam");
    Game loaded;
    auto u=truck("Guard",16);
    loaded.quiet(u);
    check(loaded.step(u,harvest,ore,ref+","+other)==Batch{"r:4:enter:u1:u9"},"loaded miner delivery");
    check(loaded.step(u,harvest,ore,ref+","+other,
          R"(,"orderResults":[{"index":0,"tick":4,"status":"refused"}])").empty(),"refusal spam");
    loaded.quiet(u,6);
    check(loaded.step(u,harvest,ore,ref+","+other)==Batch{"r:12:enter:u1:u8"},"blocked dock fallback");
    check(loaded.bot.mineRefused==1 && loaded.bot.mineReturns==2,"receipt accounting");
    Game queue;
    const auto two=u+","+truck("Enter",40,41,2,R"(,"moving":true,"destinationX":38,"destinationY":40)");
    queue.quiet(two);
    check(queue.step(two,harvest,ore,ref+","+other)==Batch{"r:4:enter:u1:u8"},"blind docking collision");
    Game disabled;
    auto no=truck("Guard",12,40,1,"");
    disabled.quiet(no,8);
    Game orphan;
    orphan.quiet(u);
    check(orphan.step(u,harvest,ore,"").empty(),"enter without a refinery");
}
void resources() {
    Game depleted;
    depleted.quiet(truck());
    check(depleted.step(truck(),harvest,R"({"kind":5,"x":43,"y":40,"ore":0})").empty(),"depleted ore");
    Game fog;
    fog.quiet(truck());
    check(fog.step(truck(),harvest,ore,ref,R"(,"exploredTerrain":[{"x":40,"y":43,"cells":"5"}])")==Batch{"ore"},"fogged gems");
    Game cliff;
    cliff.quiet(truck());
    const auto ground=R"({"kind":0,"x":40,"y":40,"height":7},
      {"kind":5,"x":40,"y":43,"gems":true,"height":10},
      {"kind":5,"x":43,"y":40,"height":7})";
    check(cliff.step(truck(),harvest,ground)==Batch{"ore"},"cliff route");
    Game reroute;
    auto moving=truck("Harvest",0,40,1,R"(,"moving":true,"destinationX":50,"destinationY":40)");
    reroute.quiet(moving,3);
    check(reroute.step(moving,harvest,ore+R"(,{"kind":5,"x":50,"y":40,"ore":0})")==Batch{"gem"},"stale target");
    Game stage;
    stage.quiet(truck());
    check(stage.step(truck(),moves,R"({"kind":5,"x":52,"y":40,"ore":400})")==Batch{"east"},"stage via legal move");
    const auto marching=truck("Guard",0,40,1,R"(,"capabilities":["march"])");
    const auto approach=R"({"kind":5,"x":52,"y":40,"ore":400},{"kind":0,"x":51,"y":40,"passable":2})";
    Game fallback;
    fallback.quiet(marching);
    check(fallback.step(marching,"",approach)==Batch{"r:4:march:u1:51:40"},"no orders available fallback");
    Game hidden;
    hidden.quiet(marching);
    check(hidden.step(marching,"",approach,ref,R"(,"exploredTerrain":[{"x":51,"y":40,"cells":"0"}])").empty(),
          "selected fogged staging waypoint");
    Game noMarch;
    noMarch.quiet(truck());
    check(noMarch.step(truck(),"",approach).empty(),"march without capability");
    Game reserve;
    const auto two=truck()+","+truck("Guard",0,41,2);
    reserve.quiet(two);
    const auto shared=harvest+R"(,{"unit":"u2","id":"alsoGem","kind":"harvest","x":40,"y":43})";
    check(reserve.step(two,shared)==Batch{"gem"},"same ore twice");
    Game cap;
    cap.quiet(two);
    check(cap.step(two,shared+R"(,{"unit":"u2","id":"alsoOre","kind":"harvest","x":43,"y":40})",ore,ref,"",1)==Batch{"gem"},"cap exceeded");
}
void longRoutes() {
    const auto far=R"(,"moving":true,"destinationX":78,"destinationY":40)";
    auto outbound=truck("Harvest",0,40,1,far);
    Game shorter;
    for (int x=37;x<40;++x)
        check(shorter.step(truck("Harvest",0,x,1,far)).empty(),"premature route change");
    check(shorter.step(outbound)==Batch{"gem"},"missed stable distant empty route");
    check(shorter.bot.mineShortcuts==1,"shortcut not counted");
    shorter.quiet(outbound,10);
    check(shorter.bot.reroutes==1,"oscillated between nearby deposits");
    Game safer;
    safer.quiet(outbound,3);
    check(safer.step(outbound,harvest,ore,ref,
        R"(,"enemies":[{"id":"e1","type":"MTNK","category":"vehicle","x":40,"y":50}])")==Batch{"ore"},
        "preferred exposed gems to safer offered ore");
    Game loaded;
    loaded.quiet(truck("Harvest",12,40,1,far),10);
    Game local;
    local.quiet(truck("Harvest",0,40,1,R"(,"moving":true,"destinationX":54,"destinationY":40)"),10);
    Game unoffered;
    unoffered.quiet(outbound,3);
    check(unoffered.step(outbound,moves).empty(),"replaced productive trip with staging move");
    Game poor;
    poor.quiet(outbound,3);
    check(poor.step(outbound,harvest,R"({"kind":5,"x":43,"y":40,"ore":25})").empty(),
        "diverted for almost exhausted patch");
    Game alternate;
    alternate.quiet(outbound,3);
    check(alternate.step(outbound,harvest,ore,ref+
        R"(,{"id":"u8","type":"NAREFN","category":"building","x":74,"y":39})").empty(),
        "ignored alternate return dock at distant field");
    Game marginal;
    auto distant=truck("Harvest",0,52,1,R"(,"moving":true,"destinationX":65,"destinationY":40)");
    marginal.quiet(distant,3);
    check(marginal.step(distant,R"({"kind":"harvest","id":"poor","unit":"u1","x":55,"y":40})",
        R"({"kind":5,"x":55,"y":40,"ore":250},{"kind":5,"x":65,"y":40,"ore":700,"gems":true})").empty(),
        "preferred low-value ore over efficient gem run");
}
void refineryPlacement() {
    Game game;
    const std::string yard=R"({"id":"cy","type":"NACNST","category":"building","x":40,"y":40})";
    const std::string sites=R"({"kind":"place","category":"building","type":"NAREFN","id":"left","x":33,"y":40},
        {"kind":"place","category":"building","type":"NAREFN","id":"right","x":48,"y":40})";
    const std::string cells=R"({"kind":5,"passable":1,"gems":true,"ore":800,"x":36,"y":41},
        {"kind":5,"passable":2,"obstructed":true,"gems":true,"ore":800,"x":36,"y":42},
        {"kind":5,"passable":3,"gems":true,"ore":0,"x":36,"y":43},
        {"kind":5,"passable":3,"ore":500,"x":53,"y":42})";
    auto work=R"(,"production":[{"type":"NAREFN","category":"building","state":"ready"}])";
    check(game.step("",sites,cells,yard,work)==Batch{"right"},"ignored tracked access or accepted depleted ore");
}
#ifdef FIELD_INCOME
void exhaustedFields() {
    const std::string far=R"({"kind":5,"x":85,"y":40,"passable":2,"ore":500})";
    const std::string offer=R"({"kind":"harvest","id":"remote","unit":"u1","x":85,"y":40})";
    const std::string dry=R"({"kind":0,"x":43,"y":40,"passable":2})";
    const auto empty=truck("Harvest",0,40,1,R"(,"moving":true,"destinationX":43,"destinationY":40)");
    Game exhausted;
    exhausted.quiet(empty,3);
    check(exhausted.step(empty,offer,dry+","+far)==Batch{"remote"},"changed terrain missed distant ore");
    Game blocked;
    blocked.quiet(truck());
    check(blocked.step(truck(),harvest+","+offer,ore+","+far)==Batch{"gem"},"ignored nearby ore");
    blocked.quiet(truck(),7);
    check(blocked.step(truck(),harvest+","+offer,ore+","+far)==Batch{"ore"},"failed to avoid blocked gem patch");
    Game retry;
    retry.quiet(truck());
    check(retry.step(truck(),harvest,ore)==Batch{"gem"},"missing first attempt");
    retry.quiet(truck(),7);
    check(retry.step(truck(),offer,R"({"kind":5,"x":40,"y":43,"ore":600},)"+far)==Batch{"remote"},
          "unoffered patch hid an available remote order");
    Game threat;
    threat.quiet(truck());
    check(threat.step(truck(),offer,far,ref,
        R"(,"enemies":[{"id":"e1","type":"MTNK","category":"vehicle","x":50,"y":40}])").empty(),
        "route through an enemy column");
    const auto march=truck("Guard",0,40,1,R"(,"capabilities":["march"])");
    const std::string exit=R"({"kind":0,"x":46,"y":40,"passable":2})";
    const std::string fog=R"(,"exploredTerrain":[{"x":85,"y":40,"cells":"5"}])";
    Game survey;
    for (int i=0;i<4;++i) check(survey.step(march,offer,far).empty(),"premature survey dispatch");
    check(survey.step(march,offer,exit,ref,fog)==Batch{"r:4:march:u1:46:40"},"survey must stage on sampled land");
    Game unseen;
    for (int i=0;i<4;++i) check(unseen.step(march,offer,far,ref,fog).empty(),"used fogged sample");
    check(unseen.step(march,offer,exit,ref,fog).empty(),"invented a hidden deposit");
    Game gone;
    for (int i=0;i<4;++i) gone.step(march,offer,far);
    check(gone.step(march,offer,exit+R"(,{"kind":5,"x":85,"y":40,"ore":0})").empty(),
          "retained exhausted survey");
    Game unsupported;
    for (int i=0;i<4;++i) unsupported.step(truck(),offer,far);
    check(unsupported.step(truck(),"",exit,ref,fog).empty(),"invented a march capability");
}
#endif
void danger() {
    Game evade;
    check(evade.step(truck("Harvest",8),moves,ore,ref,tank)==Batch{"west"},"unsafe dock");
    check(evade.step(truck("Harvest",8),moves,ore,ref,tank).empty(),"repeated dodge");
    Game cash;
    check(cash.step(truck("Harvest",8),moves,ore,ref+","+other,tank)==Batch{"r:0:enter:u1:u8"},"safe cargo diversion");
    Game working;
    check(working.step(truck("Harvest"),R"({"kind":"attack","unit":"u1","id":"attack","target":"e1"})",ore,ref,
        R"(,"enemies":[{"id":"e1","type":"E1","category":"infantry","x":42,"y":40}])").empty(),"miner fought infantry");
    Game dock;
    check(dock.step(truck("Unload",40,38),moves,ore,ref,tank).empty(),"unload interrupted");
}
}
int main() {
    native();
    stalls();
    resources();
    longRoutes();
    refineryPlacement();
    danger();
#ifdef FIELD_INCOME
    exhaustedFields();
#endif
    std::cout<<"Field mining tests passed\n";
}
