#ifndef FIELD_SALVAGE
#define FIELD_SALVAGE
#endif
#include "strategy.hpp"
#include <iostream>

namespace {
using Batch=std::vector<std::string>;
void check(bool value,const char* message) {
    if (!value) throw std::runtime_error(message);
}
bool issued(const Batch& orders,const std::string& key) {
    return std::find(orders.begin(),orders.end(),key)!=orders.end();
}
std::string building(std::string id,std::string type,int x=80,int y=80) {
    return R"({"id":")"+id+R"(","type":")"+type+R"(","category":"building","x":)"+
        std::to_string(x)+R"(,"y":)"+std::to_string(y)+"}";
}
const std::string engineer=R"({"id":"eng","type":"SENGINEER","category":"infantry","x":79,"y":80})";
const std::string capture=R"({"id":"take","kind":"capture","unit":"eng","target":"foe","x":80,"y":80})";
const std::string offers=R"({"id":"wrong","kind":"sell","unit":"foe"},{"id":"sale","kind":"sell","unit":"ours"})";
const std::string factory=building("ours","GAWEAP");

struct Game {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=0;
    std::string base=building("cy","NACNST",40,40)+","+building("foe","NAWEAP",42,40)+
        ","+building("power","NAPOWR",43,42)+","+building("ore","NAREFN",40,44)+
        ","+building("barracks","NAHAND",41,43);
    Game() {bot.opening="R595";step();}
    Batch step(std::string extra="",std::string actions="",std::string foes="",
               std::string results="",std::string work="",std::string units="",std::string neutral="") {
        auto text=R"({"tick":)"+std::to_string(tick++)+R"(,"maxOrdersPerStep":8,"rally":[60,60],)"+
            R"("economy":{"credits":1000,"powerOutput":220,"powerDrain":120},"buildings":[)"+
            base+(extra.empty()?"":","+extra)+R"(],"units":[)"+units+R"(],"enemies":[)"+foes+
            R"(],"orderResults":[)"+results+R"(],"production":[)"+work+R"(],"neutralBuildings":[)"+
            neutral+R"(],"actions":[)"+actions+"]}";
        auto view=ra_arena::detail::parser(text).run();
        return bot.act(view,cache,{0,0,0,1});
    }
    void attempt(std::string type="GAWEAP",bool neutral=false) {
        // The former enemy alias belongs to a home factory AFTER the capture.
        auto saved=base;
        base.replace(base.find("foe"),3,"old");
        auto enemy=building("foe",type);
        auto batch=step("",capture,neutral?"":enemy,"","",engineer,neutral?enemy:"");
        base=saved;
        check(issued(batch,"take"),"expected a legal engineer order");
    }
};

void ownership() {
    Game g;
    g.attempt();
    check(g.step("","",building("enemy2","GAWEAP")).empty(),"enemy retained ownership");
    check(g.step(factory,R"({"id":"wrong","kind":"sell","unit":"foe"})").empty(),"reused enemy alias");
    auto sale=g.step(building("next","GAWEAP"),R"({"id":"fresh","kind":"sell","unit":"next","type":"GAWEAP"})");
    check(sale==Batch{"fresh"},"use the fresh sale candidate only");
    for (int i=0;i<7;++i) check(g.step(factory,offers).empty(),"duplicated sale without refusal");

    Game stale;
    stale.attempt();
    stale.step();
    check(stale.step(factory,offers).empty(),"unobserved gap cannot imply transfer");
    Game lost;
    lost.attempt();
    lost.step(factory);
    lost.step("","",building("enemy2","GAWEAP"));
    check(lost.step(factory,offers).empty(),"recapture requires a new order");
    Game wrong;
    wrong.attempt();
    check(wrong.step(building("ours","GAWEAP",81),offers).empty(),"different cell");
    Game changed;
    changed.attempt();
    check(changed.step(building("ours","GAPILE"),offers).empty(),"different type");
    Game untouched;
    untouched.step("","",building("enemy2","GAWEAP"));
    check(untouched.step(factory,offers).empty(),"mere sight is not a capture order");
}

void protection() {
    for (auto type:{"GACNST","GATECH","GAOREP","CAOILD","GAWEAT","NANRCT","NAIRON","GAPOWR"}) {
        Game g;
        g.attempt(type);
        check(g.step(building("ours",type),offers).empty(),"protected building");
    }
    Game neutral;
    neutral.attempt("CAOILD",true);
    check(neutral.step(building("ours","CAOILD"),offers).empty(),"neutral oil");
    Game only;
    only.base=building("cy","NACNST",40,40)+","+building("foe","NAPOWR",43,42);
    only.attempt();
    check(only.step(factory,offers).empty(),"last factory");
    Game busy;
    busy.attempt();
    check(busy.step(factory,offers,"","",R"({"category":"vehicle","type":"HTNK","progress":45})").empty(),
          "protect active production");
    check(busy.step(factory,offers)==Batch{"sale"},"release after production finishes");
    Game refinery;
    refinery.attempt("GAREFN");
    check(refinery.step(building("ours","GAREFN"),offers,"","","",
          R"({"id":"truck","category":"vehicle","type":"HARV","x":82,"y":82})").empty(),
          "do not sell in use ore dropoff");
}

void refusals() {
    Game failed;
    failed.attempt();
    check(failed.step(factory,offers,"",R"({"tick":1,"index":0,"status":"refused"})").empty(),"capture refused");
    Game retry;
    retry.attempt();
    check(retry.step(factory,offers,"",R"({"tick":1,"index":1,"status":"refused"})")==Batch{"sale"},
          "unrelated refusal");
    check(retry.step(factory,offers,"",R"({"tick":2,"index":0,"status":"refused"})").empty(),"retry cooldown");
    retry.step(factory);
    retry.step(factory);
    check(retry.step(factory,offers)==Batch{"sale"},"retry on explicit refusal");
    retry.step(factory,offers,"",R"({"tick":6,"index":0,"status":"refused"})");
    for (int i=0;i<7;++i) check(retry.step(factory,offers).empty(),"no further retries");
}
}

int main() {
    try {
        ownership();
        protection();
        refusals();
        std::cout<<"Field salvage passed\n";
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
