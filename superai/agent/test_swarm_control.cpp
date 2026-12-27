#ifndef ICE_ECONOMY
#define ICE_ECONOMY
#define ICE_MINERS_ONLY
#endif
#ifndef ICE_SWARM
#define ICE_SWARM
#endif
#include "strategy_v2.hpp"
#include <iostream>

namespace {
using Orders=std::vector<std::string>;
void check(bool pass,const char* msg) { if (!pass) throw std::runtime_error(msg); }
bool has(const Orders& orders,const std::string& token) {
    return std::any_of(orders.begin(),orders.end(),[&](auto& s){return s.find(token)!=std::string::npos;});
}
struct Probe {
    Strategy player;
    ra_arena::MatchCache cache;
    std::array<float,64> x{};
    std::array<float,24> mask{};
    std::array<int,4> choice{};
    Probe() { player.opening="R591"; run(0,{}); }
    Orders run(int tick,std::vector<int> positions,int stance=-1,int target=-1,
               std::string foes="",std::string actions="",int cap=128,int firstHp=100) {
        std::string body=R"({"tick":)"+std::to_string(tick)+R"(,"maxOrdersPerStep":)"+std::to_string(cap)+
            R"(,"rally":[80,80],"exploredTerrain":[],"economy":{"credits":900},)"
            R"("buildings":[{"type":"NACNST","category":"building","x":32,"y":80}],"units":[)";
        for(size_t i=0;i<positions.size();++i) {
            if(i) body+=",";
            body+=R"({"id":"u)"+std::to_string(i)+R"(","category":"vehicle","type":"HTNK","x":)"+
                std::to_string(positions[i])+R"(,"y":80,"health":)"+std::to_string(i?100:firstHp)+
                R"(,"capabilities":["march","attack_march"]})";
        }
        body+=R"(],"enemies":[{"id":"base","type":"GACNST","category":"building","x":135,"y":80},)"
            R"({"id":"m","type":"CMIN","category":"vehicle","x":112,"y":68})"+foes+
            R"(],"actions":[)"+actions+"]}";
        auto view=ra_arena::detail::parser(body).run();
        player.prepare(view,cache,x,mask,choice);
        if(stance>=0) choice[2]=stance;
        if(target>=0) choice[3]=target;
        int offset=0;
        for(int i=0;i<4;++i){
            check(mask.at(offset+choice[i])==1,"masked head choice");
            offset+=std::array{8,8,3,5}[i];
        }
        auto orders=player.act(view,cache,choice);
        check(orders.size()<=size_t(cap),"over order cap");
        return orders;
    }
};

void readiness() {
    Probe p;
    p.run(120,{34,34,80,80});
    check(!p.mask[16],"fragmented group launched");
    auto push=p.run(152,{34,35,36,37,38},0,1);
    check(p.mask[17] && p.mask[19] && p.mask[20],"no policy choices");
    check(push.size()==5 && has(push,"u0:110:66"),"did not attack selected resource location");
    auto moving=p.run(220,{92,93,94,95,34});
    check(!p.mask[17] && p.choice[2]==0,"dropped assault in transit");
    check(!has(moving,"u4:11"),"isolated replacement fed into battle");
    auto regroup=p.run(221,{94});
    check(p.choice[2]==1 && has(regroup,"march:u0:32:80"),"stranded survivor did not withdraw");
    Probe patient;
    for(int tick:{240,272,304}) patient.run(tick,{34,35,36,37,38},1);
    patient.run(336,{34,35,36,37,38});
    check(patient.choice[2]==0 && !patient.mask[17],"idle group sat at home");
}
void focus() {
    const std::string enemies=R"(,{"id":"e","type":"MTNK","category":"vehicle","x":55,"y":80},)"
        R"({"id":"f","type":"MTNK","category":"vehicle","x":56,"y":80})";
    std::string actions;
    for(int i=0;i<6;i++) for(std::string enemy:{"e","f","base"}) {
        if(!actions.empty()) actions+=",";
        auto id=std::to_string(i);
        actions+=R"({"id":")"+enemy+id+R"(","unit":"u)"+id+R"(","kind":"attack","target":")"+enemy+R"("})";
    }
    Probe p;
    auto volley=p.run(192,{51,52,51,52,51,52},0,0,enemies,actions);
    check(volley==Orders({"e0","e1","e2","e3","f4","f5"}),"failed volley allocation");
    auto capped=p.run(193,{51,52,51,52,51,52},-1,-1,enemies,actions,2);
    check(capped==Orders({"e0","e1"}),"order cap or stale action");
    auto hurt=p.run(194,{51,52,51,52,51,52},-1,-1,enemies,actions,128,10);
    check(has(hurt,"march:u0:32:80"),"damaged frontline tank failed to pull back");
}
void protect() {
    Probe p;
    auto defend=p.run(240,{34,35},-1,-1,
        R"(,{"id":"eng","type":"ENGINEER","category":"infantry","x":36,"y":80},)"
        R"({"id":"r","type":"MTNK","category":"vehicle","x":38,"y":80})",
        R"({"id":"block","unit":"u0","kind":"attack","target":"eng"})");
    check(p.choice[2]==2 && has(defend,"block"),"failed to protect yard");
    Probe tank;
    auto air=tank.run(240,{34},-1,-1,R"(,{"id":"jet","type":"ORCA","category":"aircraft","x":35,"y":80})",
        R"({"id":"bad","unit":"u0","kind":"attack","target":"jet"})");
    check(!has(air,"bad") && !tank.mask[21],"tank chased unsupported air target");
}
}
int main(){
    try {
    readiness(); focus(); protect();
    std::cout<<"Swarm controller tests passed\n";
    } catch(const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
