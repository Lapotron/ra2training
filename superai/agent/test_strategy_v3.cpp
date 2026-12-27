#ifndef ICE_TACTICS_V3
#define ICE_TACTICS_V3
#endif
#include "strategy_v2.hpp"
#include <iostream>

namespace {
using V=ra_arena::Value;
using Orders=std::vector<std::string>;
struct Test {
    Strategy player;
    ra_arena::MatchCache cache;
    std::array<float,64> x{};
    std::array<float,24> mask{};
    std::array<int,4> action{};
    Test() { player.opening="R591"; }
    Orders run(int tick,const std::string& body,int build=-1,int stance=-1,int target=-1) {
        auto view=ra_arena::detail::parser("{\"tick\":"+std::to_string(tick)+
            R"(,"maxOrdersPerStep":16,"exploredTerrain":[],"rally":[80,80],)"+body+"}").run();
        player.prepare(view,cache,x,mask,action);
        int base=0;
        for (int h=0;h<4;h++) {
            if (!mask.at(base+action[h])) throw std::runtime_error("masked expert action");
            base+=std::array{8,8,3,5}[h];
        }
        if (build>=0) action[0]=build;
        if (stance>=0) action[2]=stance;
        if (target>=0) action[3]=target;
        return player.act(view,cache,action);
    }
};

void check(bool good,const char* what) {
    if (!good) throw std::runtime_error(what);
}

std::string army(int tanks,int miners=4,bool yard=true) {
    std::string body=R"("buildings":[{"type":"NAPOWR","category":"building","x":32,"y":80},
             {"type":"NAREFN","category":"building"},{"type":"NAREFN","category":"building"},
             {"type":"NAHAND","category":"building"},{"type":"NAWEAP","category":"building"})";
    if (yard) body+=R"(,{"type":"NACNST","category":"building","x":32,"y":80})";
    body+=R"(],"units":[)";
    for(int i=0;i<tanks+miners;i++) {
        if(i) body+=",";
        body+=R"({"id":"u)"+std::to_string(i)+R"(","category":"vehicle","x":37,"y":80,"capabilities":["march"],"type":)";
        body+=i<tanks?R"("HTNK"})":R"("HARV"})";
    }
    return body+R"(],"enemies":[{"type":"GACNST","category":"building","x":144,"y":80},
                                {"type":"CMIN","category":"vehicle","x":126,"y":72}])";
}

void coherentAttack() {
    Test t;
    t.run(320,army(2));
    check(!t.mask[16] && t.action[2]==1,"weak army launched");
    auto orders=t.run(360,army(7),-1,0,1);
    check(t.mask[16] && t.mask[17] && t.mask[19] && t.mask[20],"no choice of assault or target");
    check(orders.at(0)=="r:360:march:u0:124:70","target not used");
    t.run(528,army(5,4,false));
    check(t.mask[16] && !t.mask[17] && t.action[2]==0 && t.x[15]==1,"attack abandoned before arrival");
    t.run(680,army(2,4,false));
    check(t.mask[17] && !t.mask[16],"yard loss forced a weak assault");
}

void economicChoices() {
    Test t;
    auto offers=army(5)+R"(,"economy":{"credits":2500,"powerOutput":210,"powerDrain":100},
        "actions":[{"kind":"produce","category":"building","type":"NAWEAP","id":"factory"},
                   {"kind":"produce","category":"building","type":"NARADR","id":"radar"}])";
    t.run(480,offers,0);
    check(t.mask[0] && t.mask[4] && t.mask[5],"no saving or expansion choice");
    t.run(481,offers);
    check(t.mask[0] && !t.mask[5],"repeated no-op");
    auto after=t.run(512,offers,5);
    check(after.at(0)=="radar" && t.player.effective[0],"chosen building not ordered");
    Test broke;
    auto loss=army(1,0)+R"(,"economy":{"credits":0},"actions":[
        {"kind":"produce","category":"vehicle","type":"HARV","id":"miner"},
        {"kind":"produce","category":"vehicle","type":"HTNK","id":"tank"},
        {"kind":"sell","unit":"b","type":"NAREFN","id":"extra"},
        {"kind":"sell","unit":"c","type":"NACNST","id":"yard"}])";
    auto initial=broke.run(720,loss);
    check(initial.at(0)=="miner" && !broke.mask[10],"lost last miner");
    auto recovered=broke.run(744,loss);
    check(recovered.at(0)=="extra" && recovered.at(1)=="miner","failed economic recovery");
    check(broke.run(745,loss).at(0)=="miner","repeated sale");
}

void scoutRerouting() {
    Test t;
    std::string dog=R"("buildings":[{"type":"NACNST","x":135,"y":73,"category":"building"}],
        "units":[{"type":"DOG","id":"u1","x":128,"y":74,"category":"infantry","capabilities":["march"]}])";
    auto initial=t.run(128,dog).at(0);
    for (int tick=129;tick<135;++tick) t.run(tick,dog);
    auto detour=t.run(135,dog).at(0);
    check(initial.substr(6)!=detour.substr(6),"stalled scout retries same route indefinitely");
}
}
int main() {
    coherentAttack();
    economicChoices();
    scoutRerouting();
    std::cout << "v3 strategy tests passed\n";
}
