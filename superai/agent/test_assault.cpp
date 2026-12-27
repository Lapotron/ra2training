#ifndef FIELD_ASSAULT
#define FIELD_ASSAULT
#endif
#ifndef FIELD_COMBAT
#define FIELD_COMBAT
#endif
#include "strategy.hpp"
#include <iostream>

namespace {
using Orders=std::vector<std::string>;
void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(message);
}
bool has(const Orders& orders,std::string_view token) {
    for (auto& id:orders) if (id.find(token)!=std::string::npos) return true;
    return false;
}
const std::string base=R"({"id":"base","category":"building","type":"GACNST","x":135,"y":80})";
const std::string attack=R"({"id":"a","category":"vehicle","type":"MTNK","x":58,"y":80},
{"id":"b","category":"vehicle","type":"MTNK","x":60,"y":81})";
const std::string defense=R"({"id":"a","category":"vehicle","type":"MTNK","x":130,"y":80},
{"id":"b","category":"vehicle","type":"MTNK","x":131,"y":81},
{"id":"c","category":"vehicle","type":"MTNK","x":130,"y":81},
{"id":"d","category":"vehicle","type":"MTNK","x":130,"y":82})";

struct Scenario {
    Strategy bot;
    ra_arena::MatchCache cache;
    Scenario() {bot.opening="R591"; act(0,1,"",32);}
    Orders act(int tick,int stance=1,const std::string& enemies=base,int pos=35) {
        std::string units;
        for(int i=0;i<3;++i) {
            if(i) units+=",";
            units+=R"({"type":"HTNK","id":"u)"+std::to_string(i)+
                R"(","x":)"+std::to_string(pos+i)+R"(,"y":80,"category":"vehicle","capabilities":["march","attack_march"]})";
        }
        std::string view=R"({"tick":)"+std::to_string(tick)+R"(,"rally":[80,80],"maxOrdersPerStep":6,
            "buildings":[{"id":"b1","category":"building","type":"NACNST","x":32,"y":80}],
            "economy":{"credits":1800},"units":[)"+units+R"(],"enemies":[)"+enemies+R"(],"exploredTerrain":[]})";
        auto obs=ra_arena::detail::parser(view).run();
        return bot.act(obs,cache,{0,0,0,stance});
    }
};
void test() {
    Scenario group;
    check(!has(group.act(300),":133:78"),"ignored hold timing");
#ifdef FIELD_RESERVE
    check(!has(group.act(310,0),":133:78"),"sent an early small group away from the miners");
    auto intercept=group.act(330,1,attack+","+base,55);
    check(has(intercept,"attack_march:u0:58:80"),"ignored the incoming wave");
    Scenario patient;
    check(has(patient.act(1100,0),":133:78"),"failed to release a late group");
#else
    check(has(group.act(310),":133:78"),"missed weak objective");
    const std::string miner=R"({"id":"m","category":"vehicle","type":"CMIN","x":112,"y":67})";
    check(has(group.act(320,1,miner,50),":133:78"),"abandoned a recent building for a miner");
    auto intercept=group.act(330,1,attack+","+base,55);
    check(has(intercept,"attack_march:u0:58:80") && !has(intercept,":133:78"),"let armor pass column");
    check(!has(group.act(340,0),":133:78"),"relaunched immediately after losing sight of raid");
    Scenario rush;
    check(has(rush.act(310,0),":133:78"),"attack order delayed");
    check(has(rush.act(340,0,attack+","+base,110),":133:78"),"recalled the entire deep strike");
    Scenario cautious;
    check(!has(cautious.act(310,2),":133:78"),"ignored defensive intent");
    check(!has(cautious.act(320,0,base+","+defense),":133:78"),"ran three tanks into four defenders");
    check(!has(cautious.act(330,0,miner),":133:78"),"stale building triggered a new raid");
#endif
}
}

int main() {
    try {
        test();
        std::cout<<"Assault tests passed\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
