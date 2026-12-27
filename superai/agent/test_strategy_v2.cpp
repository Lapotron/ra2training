#include "strategy_v2.hpp"
#include <iostream>

namespace {
using V=ra_arena::Value;
using Orders=std::vector<std::string>;
void check(bool condition) {
    if (!condition) throw std::runtime_error("v2 strategy assertion failed");
}

struct Fixture {
    Strategy player;
    ra_arena::MatchCache cache;
    std::array<int,4> action{};
    std::array<float,24> mask{};
    std::array<float,64> extra{};
    Fixture() {
        player.variants={"DDDEEE","DDDEEE","DDDEEE","R591","R341","R595"};
        player.splitDistance=38;
    }
    void prepare(const V& v) {
        player.prepare(v,cache,extra,mask,action);
        constexpr int offsets[]={0,8,16,19,24};
        for (int i=0;i<4;++i) check(mask.at(offsets[i]+action[i])==1);
    }
    Orders step(const V& v) { prepare(v); return player.act(v,cache,action); }
};

void openingAndMemory() {
    Fixture f;
    auto start=ra_arena::detail::parser(R"({
      "tick":0,"rally":[100,100],"maxOrdersPerStep":3,
      "players":[{"country":"YuriCountry","own":false}],
      "units":[{"type":"SMCV","id":"u1","category":"vehicle","x":48,"y":87}],
      "actions":[{"kind":"deploy","id":"deploy","unit":"u1"}],
      "enemies":[{"type":"YACNST","category":"building","x":145,"y":95}]
    })").run();
    check(f.step(start)==Orders{"deploy"});
    check(f.player.context==5 && f.player.opening=="R595");
    check(f.extra[0]==1 && f.extra[16]==1 && f.action[3]==0);
    auto sighting=ra_arena::detail::parser(R"({
      "tick":8,"rally":[100,100],
      "enemies":[{"type":"SMIN","category":"vehicle","x":125,"y":99}]
    })").run();
    f.step(sighting);
    check(f.extra[16]==1 && f.extra[20]==1 && f.extra[63]==1);
    check(f.extra[17]==97.f/128 && f.extra[21]==77.f/128);
    auto cleared=ra_arena::detail::parser(R"({
      "tick":16,"rally":[100,100],"exploredTerrain":[{"x":145,"y":95,"cells":"g"}]
    })").run();
    f.step(cleared);
    check(f.extra[16]==0 && f.extra[20]==1);
}

void productionAndControl() {
    Fixture f;
    f.player.opening="R595";
    auto offers=ra_arena::detail::parser(R"({
      "tick":320,"maxOrdersPerStep":3,"rally":[90,90],"economy":{"credits":8500,"powerOutput":500,"powerDrain":300},
      "buildings":[{"type":"NACNST","category":"building","x":35,"y":87},
                   {"type":"NAPOWR","category":"building"},{"type":"NAHAND","category":"building"},
                   {"type":"NAWEAP","category":"building"},{"type":"NAREFN","category":"building"}],
      "units":[{"type":"HARV"},{"type":"HARV"},{"type":"HARV"},{"type":"HTNK"},{"type":"HTNK"}],
      "actions":[{"kind":"produce","category":"building","type":"NAREFN","id":"refinery"},
                 {"kind":"produce","category":"building","type":"NARADR","id":"radar"},
                 {"kind":"produce","category":"vehicle","type":"HTNK","id":"tank"},
                 {"kind":"produce","category":"vehicle","type":"HARV","id":"miner"}]
    })").run();
    f.prepare(offers);
    check(f.mask[2] && f.mask[5] && f.mask[9] && f.mask[10] && !f.mask[0] && !f.mask[8]);
    check(f.mask[16] && f.mask[17] && !f.mask[18]);
    f.action[0]=5;
    f.action[1]=2;
    check(f.player.act(offers,f.cache,f.action)==Orders{"radar","tank"});
    check(f.player.effective[0] && f.player.effective[1]);
    auto busy=ra_arena::detail::parser(R"({
      "tick":328,"maxOrdersPerStep":3,"rally":[90,90],"production":[{"type":"NARADR","category":"building","progress":60}],
      "actions":[{"kind":"produce","category":"building","type":"NAPOWR","id":"power"}]
    })").run();
    f.prepare(busy);
    check(f.mask[0] && !f.mask[1] && f.extra[41]==1 && f.extra[46]==1);
    auto violation=f.action;
    violation[0]=1;
    bool rejected=false;
    try { f.player.act(busy,f.cache,violation); } catch (const std::logic_error&) { rejected=true; }
    check(rejected);
    check(f.player.act(busy,f.cache,f.action).empty());
}

void shortRush() {
    Fixture f;
    auto view=ra_arena::detail::parser(R"({
      "tick":0,"rally":[80,80],"maxOrdersPerStep":1,
      "buildings":[{"type":"NACNST","category":"building","x":62,"y":80}],
      "actions":[{"kind":"produce","category":"building","type":"NAPOWR","id":"power"},
                 {"kind":"produce","category":"building","type":"NAREFN","id":"refinery"}]
    })").run();
    check(f.step(view)==Orders{"power"});
    check(f.player.context==0 && !f.extra[0]);
}
}
int main() {
    openingAndMemory();
    productionAndControl();
    shortRush();
    std::cout << "v2 strategy tests passed\n";
}
