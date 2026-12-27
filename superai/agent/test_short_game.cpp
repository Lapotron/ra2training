#include "short_game.hpp"
#include <cassert>
#include <iostream>

namespace {
using V = ra_arena::Value;
using Orders = std::vector<std::string>;

V view(int frame, std::string type="NAPOWR", std::string key="", int credits=200) {
    std::string fields=R"("units":[],"production":[],"superweapons":[],"allies":[],"maxOrdersPerStep":2)";
    std::string building=R"({"id":"u1","category":"building","type":")"+type+R"("})";
    std::string sale=R"({"unit":"u1","category":"building","type":")"+type+
        R"(","kind":"sell","id":"s)"+std::to_string(frame)+R"("})";
    auto inject = [&](std::string before, std::string after) {
        fields.replace(fields.find(before),before.size(),after);
    };
    if (key=="unit") inject(R"("units":[])",R"("units":[{"type":"SMCV"}])");
    if (key=="ally") inject(R"("allies":[])",R"("allies":[{"id":1}])");
    if (key=="queue") inject(R"("production":[])",R"("production":[{"type":"HTNK"}])");
    if (key=="weapon") inject(R"("superweapons":[])",R"("superweapons":[{"type":"NukeSpecial"}])");
    if (key=="offer") sale+=R"(,{"id":"a","kind":"produce","type":"HARV"})";
    if (key=="attack") sale+=R"(,{"id":"a","kind":"attack"})";
    if (key=="construction") building.insert(building.size()-1,R"(,"underConstruction":true)");
    if (key=="busy") building.insert(building.size()-1,R"(,"targetInRange":true)");
    if (key=="missing") sale.clear();
    if (key=="many") building+=","+building+","+building;
    if (key=="duplicate") building+=","+building;
    if (key=="two") {
        building+=R"(,{"id":"u2","category":"building","type":"NARADR"})";
        sale+=R"(,{"unit":"u2","category":"building","type":"NARADR","kind":"sell","id":"b"})";
    }
    auto line=R"({"frame":)"+std::to_string(frame)+R"(,"economy":{"credits":)"+
              std::to_string(credits)+"},"+fields+R"(,"buildings":[)"+building+R"(],"actions":[)"+sale+"]}";
    return ra_arena::detail::parser(line).run();
}
}
int main(){
    for(auto key:{"unit","ally","queue","weapon","offer","attack","busy","missing","many","duplicate","construction"}){
        ShortGame ending;
        for(int i=0;i<=40;i++) assert(ending.tick(view(i*16,"NAPOWR",key)).empty());
    }
    for(auto type:{"NAWEAP","NAHAND","NACNST","NAMISL","NAIRON","GACNST","UNKNOWN"}){
        ShortGame ending;
        for(int i=0;i<=40;i++) assert(ending.tick(view(i*16,type,"",0)).empty());
    }
    ShortGame normal;
    for(int i=0;i<30;i++) assert(normal.tick(view(i*16)).empty());
    assert(normal.tick(view(480))==Orders{"s480"});
    assert(normal.tick(view(496)).empty());
    ShortGame two;
    for(int i=0;i<30;i++) assert(two.tick(view(i*16,"NAPOWR","two")).empty());
    assert((two.tick(view(480,"NAPOWR","two"))==Orders{"s480","b"}));
    for (auto reason:{"gap","income","queue"}) {
        ShortGame restart;
        for (int i=0;i<30;i++) assert(restart.tick(view(i*16)).empty());
        if(std::string_view(reason)!="gap")
            assert(restart.tick(view(480,"NAPOWR",reason,400)).empty());
        assert(restart.tick(view(496)).empty());
    }
    std::cout<<"Short Game guard passed\n";
}
