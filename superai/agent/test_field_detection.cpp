#ifndef FIELD_DETECTION
#define FIELD_DETECTION
#endif
#ifndef FIELD_COMBAT
#define FIELD_COMBAT
#endif
#include "strategy.hpp"
#include <iostream>

namespace {
using Batch=std::vector<std::string>;
void check(bool pass,const char* error) {
    if (!pass) throw std::runtime_error(error);
}
std::string tank(std::string id,int x,std::string type="HTNK",std::string state="") {
    return R"({"category":"vehicle","id":")"+id+R"(","type":")"+type+R"(","x":)"+
           std::to_string(x)+R"(,"y":60)"+state+"}";
}
std::string offer(std::string unit,std::string target="m") {
    return R"({"kind":"attack","id":")"+unit+"-"+target+R"(","unit":")"+unit+
           R"(","target":")"+target+R"("})";
}
const std::string recovery=R"({"kind":"produce","id":"recover","type":"NAPOWR","category":"building"})";
const std::string mirage=tank("m",45,"MGTK");
struct Game {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=0;
    Game() {bot.opening="R595"; step("","","");}
    Batch step(std::string own,std::string enemy,std::string actions,int cap=8) {
        std::string text=R"({"tick":)"+std::to_string(tick++)+R"(,"maxOrdersPerStep":)"+
            std::to_string(cap)+R"(,"rally":[70,60],"economy":{"credits":3000},)"
            R"("buildings":[{"id":"yard","type":"NACNST","category":"building","x":40,"y":60}],)"
            R"("units":[)"+own+R"(],"enemies":[)"+enemy+R"(],"actions":[)"+actions+"]}";
        auto view=ra_arena::detail::parser(text).run();
        auto orders=bot.act(view,cache,{0,0,0,1});
        check(int(orders.size())<=cap,"order limit");
        return orders;
    }
};

void visible_only() {
    Game g;
    auto own=tank("r",40);
    auto options=recovery+","+offer("r");
    check(g.step(own,mirage,options)==Batch{"r-m","recover"},"respond before production");
    check(g.step(own,"",options)==Batch{"recover"},"hidden unit with stale candidate");
    check(g.step(own,mirage,recovery)==Batch{"recover"},"missing attack offer");
    check(g.step(own,tank("m",45,"MTNK"),options).front()=="recover","reused alias");
    check(g.step(own,tank("m",89,"MGTK"),options)==Batch{"recover"},"distant lure");
    check(g.step(own,mirage,options,1)==Batch{"recover"},"reserve economy at low cap");
    auto busy=tank("r",40,"HTNK",R"(,"target":"m","targetInRange":true)");
    check(g.step(busy,mirage,options)==Batch{"recover"},"do not reset an ongoing volley");
}

void priorities() {
    Game g;
    auto own=tank("r",40)+","+tank("a",41,"APOC")+","+tank("h",42);
    auto choices=offer("r")+","+offer("a")+","+offer("h")+","+recovery;
    auto batch=g.step(own,mirage,choices);
    check(batch.size()>=3 && batch[0]=="a-m" && batch[1]=="h-m" && batch[2]=="recover",
          "prioritize Apocalypse and avoid a third early shot");
    batch=g.step(own,mirage,choices,4);
    check(batch.size()>=2 && batch[0]=="a-m" && batch[1]=="recover","reserve three orders");
    auto ore=tank("miner",65,"HARV")+","+tank("guard",61)+","+tank("def",40);
    auto foes=mirage+","+tank("second",62,"MGTK");
    batch=g.step(ore,foes,offer("def")+","+offer("guard","second")+","+recovery);
    check(batch.size()>=2 && batch[0]=="guard-second" && batch[1]=="recover",
          "cover a miner under direct threat");
    batch=g.step(tank("r",40),mirage+","+tank("x",41,"MTNK"),
                 offer("r","x")+","+offer("r")+","+recovery,3);
    check(batch==Batch{"recover","r-m"},"regular field combat prioritizes close Mirage");
}

void scouts() {
    Game g;
    auto own=R"({"id":"d","type":"DOG","category":"infantry","x":43,"y":60})";
    auto base=R"(,{"id":"base","type":"GACNST","category":"building","x":110,"y":60})";
    auto dogs=R"({"kind":"produce","id":"dog","type":"DOG","category":"infantry"})";
    check(g.step(own,mirage+base,dogs).empty(),"no dog as a Mirage detector or anti-tank unit");
}
}

int main() {
    try {
        visible_only();
        priorities();
        scouts();
        std::cout<<"Field detection passed\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
