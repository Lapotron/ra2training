#ifndef FIELD_COMBAT
#define FIELD_COMBAT
#endif
#ifndef FIELD_RECON
#define FIELD_RECON
#endif
#include "strategy.hpp"
#include <iostream>
#include <stdexcept>

namespace {
using Orders=std::vector<std::string>;
void check(bool pass,const char* msg) { if (!pass) throw std::runtime_error(msg); }
bool has(const Orders& orders,const std::string& token) {
    return std::any_of(orders.begin(),orders.end(),[&](auto& a){return a.find(token)!=std::string::npos;});
}
struct Probe {
    Strategy actor;
    ra_arena::MatchCache cache;
    Probe() { actor.opening="R330"; }
    Orders run(int tick,int x=125,int y=84,bool moving=false,int cap=8) {
        std::string data=R"({"tick":)"+std::to_string(tick)+R"(,"maxOrdersPerStep":)"+std::to_string(cap)+
            R"(,"rally":[90,90],"economy":{"credits":1100},"exploredTerrain":[)"
            R"({"x":119,"y":87,"cells":"2"},{"x":119,"y":81,"cells":"0"}],)"
            R"("buildings":[{"id":"yard","type":"NACNST","category":"building","x":130,"y":84}],)"
            R"("units":[{"id":"a","type":"DOG","category":"infantry","x":123,"y":86,"capabilities":["march"]},)"
            R"({"id":"b)"+std::to_string(tick)+R"(","type":"DOG","category":"infantry","x":)"+
            std::to_string(x)+R"(,"y":)"+std::to_string(y)+R"(,"moving":)"+(moving?"true":"false")+
            R"(,"capabilities":["march"]}],"actions":[],"enemies":[]})";
        auto view=ra_arena::detail::parser(data).run();
        auto out=actor.act(view,cache,{0,0,0,0});
        check(int(out.size())<=cap,"order cap exceeded");
        return out;
    }
};
void roles() {
    Probe p;
    auto first=p.run(0);
    check(has(first,"march:a:50:96") && has(first,"march:b0:50:84"),"lost distinct scout lanes");
    for (int i=1;i<8;++i) check(!has(p.run(i),"march:b"),"repeated stationary march");
    auto exit=p.run(8,125,84,true);
    check(has(exit,"march:b8:119:81"),"failed to route a stalled scout through explored land");
    check(!has(p.run(9,122,82,true),"march:b"),"interrupted a moving scout");
    auto resumed=p.run(16,119,81);
    check(has(resumed,"march:b16:") && !has(resumed,"march:b16:50:84"),"retried blocked endpoint");
    Probe cap;
    check(cap.run(0,125,84,false,1).size()==1,"cap not respected");
    check(has(cap.run(1),"march:b1:50:84"),"recorded an unsent march");
}
void blockage() {
    Probe p;
    int moves=0, repeats=0;
    for (int i=0;i<108;++i) {
        auto out=p.run(i);
        if (!has(out,"march:b")) continue;
        ++moves;
        check(!has(out,":119:87"),"known water selected");
        if (has(out,":50:84")) ++repeats;
    }
    check(moves>=3 && moves<=9 && repeats==1,"blocked endpoint command flood");
}
}
int main() {
    try {
        roles(); blockage();
        std::cout<<"Field scout tests passed\n";
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n'; return 1;}
}
