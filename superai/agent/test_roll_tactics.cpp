#include "strategy.hpp"
#include <iostream>
using Text=std::string;
using Orders=std::vector<std::string>;

static void require(bool ok, const char* msg) {
    if(!ok) throw std::runtime_error(msg);
}

static Text unit(Text id,Text code,int x,int y,Text category="infantry",Text extra="") {
    return R"({"id":")"+id+R"(","type":")"+code+R"(","x":)"+std::to_string(x)+
        R"(,"y":)"+std::to_string(y)+R"(,"category":")"+category+"\""+extra+"}";
}
static Text tank(Text id="t",Text code="HTNK",Text extra="") {
    return unit(id,code,40,60,"vehicle",R"(,"capabilities":["move","march","attack_march"])"+extra);
}
static Text tile(int x,int y=60,int mask=3) {
    return R"({"x":)"+std::to_string(x)+R"(,"y":)"+std::to_string(y)+
        R"(,"kind":0,"passable":)"+std::to_string(mask)+"}";
}
const Text lane=tile(41)+","+tile(42)+","+tile(43);
const Text gi=unit("a","E1",42,60, "infantry", R"(,"deployed":true)");
const Text shot=R"({"kind":"attack","id":"shoot","unit":"t","target":"a"})";

struct Game {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=0;
    Game() {
        bot.squads=bot.battlePolicy=bot.decisionPolicy=bot.contactGuard=true;
        step("","","","");
    }
    Orders step(Text actors=tank(),Text enemies=gi,Text path=lane,Text actions=shot,Text results="") {
        Text data=R"({"tick":)"+std::to_string(tick++)+R"(,"maxOrdersPerStep":8,"economy":{},)"
            R"("rally":[90,60],"buildings":[{"type":"NACNST","id":"cy","category":"building","x":36,"y":60}],)"
            R"("units":[)"+actors+R"(],"enemies":[)"+enemies+R"(],"terrain":[)"+path+
            R"(],"actions":[)"+actions+R"(],"orderResults":[)"+results+"]}";
        auto v=ra_arena::detail::parser(data).run();
        return bot.act(v,cache,{0,0,0,1});
    }
};

int main() {
    Game g;
    require(g.step()==Orders{"r:1:move:t:43:60"},"cross a lone deployed GI instead of shooting");
    auto moving=tank("next","HTNK",R"(,"moving":true,"destinationX":43,"destinationY":60)");
    require(g.step(moving,gi,lane,R"({"id":"cancel","kind":"attack","unit":"next","target":"a"})").empty(),
            "do not cancel in-flight crossing when aliases change");
    require(g.bot.rollOrders==1,"no duplicate move");
    Game line;
    require(line.step(tank(),gi+","+unit("b","E2",43,60),lane+","+tile(44))==
            Orders{"r:1:move:t:44:60"},"drive beyond both infantry");
    require(Game().step(tank("t","APOC"),unit("a","E1",41,61),tile(41,61)+","+tile(42,62))==
            Orders{"r:1:move:t:42:62"},"diagonal crossing");
    Game pair;
    pair.step(tank()+","+unit("other","HTNK",39,60,"vehicle",R"(,"capabilities":["move","march"])"));
    require(pair.bot.rollOrders==1,"reserve one tank only");
    auto avoid=[](Text actors, Text enemies, Text path, const char* message){
        Game game;
        game.step(actors,enemies,path);
        require(!game.bot.rollOrders,message);
    };
    for(Text type:{"GGI","SHK","BRUTE","DESO","TANY","YURI","IVAN","TERROR","UNKNOWN"})
        avoid(tank(),gi+","+unit("b",type,45,60),lane,"dangerous infantry nearby");
    for(Text type:{"DRON","MTNK","MGTK","TNKD"})
        avoid(tank(),gi+","+unit("b",type,49,60,"vehicle"),lane,"armor nearby");
    avoid(tank(),gi+","+unit("p","GAPILL",48,60,"building"),lane,"turret");
    avoid(tank()+","+unit("b","E2",43,60),gi,lane,"friendly blocking exit");
    avoid(tank(),gi,tile(41)+","+tile(42),"missing exit");
    avoid(tank(),gi,tile(41)+","+tile(42)+","+tile(43,60,1),"impassable exit");
    avoid(tank("t","HTNK",R"(,"health":45)"),gi,lane,"wounded");
    avoid(tank("t","HTNK",R"(,"parasite":true)"),gi,lane,"infested");
    avoid(tank("t","HARV"),gi,lane,"never send miners");
    Game refused;
    refused.step();
    refused.step(tank(),gi,lane,shot,R"({"tick":1,"index":0,"status":"refused"})");
    for(int k=0;k<10;++k) refused.step();
    require(refused.bot.rollOrders==1,"avoid repeating a rejected exit");
    Game old;
    old.bot.rollPolicy=false;
    old.step();
    require(old.bot.rollOrders==0,"paired reference has no charge");
    std::cout<<"Rolling infantry checks passed\n";
}
