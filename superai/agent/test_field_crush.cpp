#ifndef FIELD_CRUSH
#define FIELD_CRUSH
#endif
#ifndef FIELD_COMBAT
#define FIELD_COMBAT
#endif
#ifndef FIELD_DETECTION
#define FIELD_DETECTION
#endif
#include "strategy.hpp"
#include <iostream>

namespace {
using Batch=std::vector<std::string>;
void check(bool condition,const char* message) {
    if (!condition) throw std::runtime_error(message);
}
std::string unit(std::string id,std::string type,int x,int y,std::string cat,std::string fields="") {
    return R"({"id":")"+id+R"(","type":")"+type+R"(","x":)"+std::to_string(x)+
        R"(,"y":)"+std::to_string(y)+R"(,"category":")"+cat+"\""+fields+"}";
}
std::string tank(std::string type="HTNK",int x=40,std::string fields="") {
    return unit("t",type,x,60,"vehicle",R"(,"capabilities":["move"])"+fields);
}
std::string tile(int x,int y=60,int mask=3,std::string fields="") {
    return R"({"x":)"+std::to_string(x)+R"(,"y":)"+std::to_string(y)+
        R"(,"kind":0,"passable":)"+std::to_string(mask)+fields+"}";
}
const auto gi=unit("a","E1",42,60,"infantry",R"(,"deployed":true)");
const auto cluster=gi+","+unit("b","E2",42,61,"infantry");
const auto miner=unit("truck","HARV",44,62,"vehicle");
const auto path=tile(41)+","+tile(42)+","+tile(43);
const std::string fire=R"({"id":"fire","kind":"attack","unit":"t","target":"a"})";
const std::string plant=R"({"id":"plant","kind":"produce","type":"NAPOWR","category":"building"})";

struct Game {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=0;
    Game() {bot.opening="R595"; step("","");}
    Batch step(std::string own,std::string foes,std::string terrain=path,std::string actions="",
               std::string results="",int cap=8,std::string fog="") {
        auto text=R"({"tick":)"+std::to_string(tick++)+R"(,"maxOrdersPerStep":)"+std::to_string(cap)+
            R"(,"economy":{"credits":2000},"rally":[74,60],"buildings":[)"
            R"({"id":"cy","type":"NACNST","category":"building","x":36,"y":60}],"units":[)"+
            own+R"(],"enemies":[)"+foes+R"(],"terrain":[)"+terrain+R"(],"exploredTerrain":[)"+
            fog+R"(],"actions":[)"+actions+R"(],"orderResults":[)"+results+"]}";
        auto view=ra_arena::detail::parser(text).run();
        auto orders=bot.act(view,cache,{0,0,0,1});
        check(int(orders.size())<=cap,"action cap");
        return orders;
    }
};

void crossing() {
    auto orders=Game().step(tank(),cluster,path,fire+","+plant);
    check(orders==Batch{"plant","r:1:move:t:43:60"},"production then one crossing instead of firing");
    orders=Game().step(tank("APOC")+","+miner,gi);
    check(orders==Batch{"r:1:move:t:43:60"},"Apocalypse protects nearby miner");
    auto march=unit("t","HTNK",40,60,"vehicle",R"(,"capabilities":["march"])");
    orders=Game().step(march,unit("a","INIT",41,61,"infantry")+","+unit("b","E2",42,62,"infantry"),
                       tile(41,61)+","+tile(42,62)+","+tile(43,63));
    check(orders==Batch{"r:1:march:t:43:63"},"cross diagonal group to free exit");
    check(Game().step(tank(),gi,path,fire)==Batch{"fire"},"isolated GI away from miners");
    check(Game().step(tank(),cluster,path,plant,"",1)==Batch{"plant"},"production uses final slot");
    check(Game().step(tank()+","+unit("wing","HTNK",39,60,"vehicle",R"(,"capabilities":["move"])"),
                      cluster).size()==1,"avoid sending a second tank");
}

void safety() {
    for (auto type:{"GGI","SHK","TANY","BRUTE","DESO","CLEG","BORIS","IVAN","YURI","TERROR"}) {
        auto danger=unit("c",type,43,61,"infantry",R"(,"deployed":true)");
        check(Game().step(tank(),cluster+","+danger).empty(),"special infantry near landing");
    }
    for (auto type:{"HARV","MTNK","MGTK","DRON"}) {
        auto danger=unit("c",type,48,61,"vehicle");
        check(Game().step(tank(),cluster+","+danger).empty(),"vehicle near landing");
    }
    auto defense=unit("p","GAPILL",48,60,"building");
    check(Game().step(tank(),cluster+","+defense).empty(),"armed defense");
    check(Game().step(tank(),cluster+","+unit("c","E2",43,62,"infantry",R"(,"veterancy":2)")).empty(),
          "elite infantry");
    auto mob=cluster;
    for (int i=0;i<3;++i) mob+=","+unit("x"+std::to_string(i),"E1",45+i,60,"infantry");
    check(Game().step(tank(),mob).empty(),"unsafe numbers");
    check(Game().step(tank("HTNK",40,R"(,"health":50)"),cluster).empty(),"injured tank");
    check(Game().step(tank("HARV"),cluster).empty(),"do not use a miner");
    check(Game().step(unit("t","HTNK",40,60,"vehicle"),cluster).empty(),"missing movement capability");
    auto mirage=unit("m","MGTK",45,60,"vehicle");
    auto counter=R"({"id":"counter","kind":"attack","unit":"t","target":"m"})";
    check(Game().step(tank(),cluster+","+mirage,path,counter)==Batch{"counter"},"keep Mirage response");
}

void terrain() {
    check(Game().step(tank(),cluster,tile(43)).empty(),"unsampled corridor");
    for (const auto& end:{tile(43,60,1),tile(43,60,3,R"(,"obstructed":true)"),
                          tile(43,60,3,R"(,"bridgeDeck":2)"),tile(43,60,3,R"(,"object":"TREE")")})
        check(Game().step(tank(),cluster,tile(41)+","+tile(42)+","+end).empty(),"unclear exit");
    auto blocker=unit("ally","HARV",43,60,"vehicle");
    check(Game().step(tank()+","+blocker,cluster).empty(),"friendly on exit");
    check(Game().step(tank(),cluster,path,"","",8,R"({"x":41,"y":60,"cells":"gg0"})").empty(),
          "fog at exit");
}

void persistence() {
    Game g;
    check(g.step(tank(),cluster).size()==1,"start crossing");
    auto moving=tank("HTNK",41,R"(,"moving":true,"destinationX":43,"destinationY":60)");
    check(g.step(moving,cluster,path,fire).empty(),"do not interrupt crossing with cannon");
    check(g.step(tank(),cluster,path,fire)==Batch{"fire"},"resume ordinary control on stall");
    Game refused;
    refused.step(tank(),cluster);
    check(refused.step(tank(),cluster,path,"",R"({"tick":1,"index":0,"status":"refused"})").empty(),
          "no immediate retry");
    for (int i=0;i<12;++i)
        check(refused.step(tank(),cluster).empty(),"do not retry a refused lane during avoidance");
}
}

int main() {
    try {
        crossing();
        safety();
        terrain();
        persistence();
        std::cout<<"Field crush passed\n";
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
