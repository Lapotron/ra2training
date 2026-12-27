#include "strategy.hpp"
#include <cassert>
#include <iostream>

namespace {
using V = ra_arena::Value;
V parse(std::string_view data) {
    return ra_arena::detail::parser(data).run();
}
using Orders = std::vector<std::string>;
using Intent = std::array<int,4>;
constexpr Intent rush{0,0,0,0};
const ra_arena::MatchCache cache;

void openings() {
    Strategy bot;
    const auto start=parse(R"({
        "tick":0,"rally":[70,70],"maxOrdersPerStep":3,
        "units":[{"type":"SMCV","id":"u1","category":"vehicle","x":53,"y":80}],
        "actions":[{"kind":"deploy","unit":"u1","id":"open"}]
    })");
    assert(bot.act(start,cache,rush)==Orders{"open"});
    const auto deployed=parse(R"({
        "tick":1,"rally":[70,70],"maxOrdersPerStep":3,
        "buildings":[{"type":"NACNST","id":"u2","category":"building","x":52,"y":79}],
        "actions":[{"kind":"produce","id":"power","type":"NAPOWR","category":"building"},
                   {"kind":"repair","unit":"u2","category":"building","id":"repair"}],
        "economy":{"credits":9000}
    })");
    assert((bot.act(deployed,cache,rush)==Orders{"power","repair"}));
    const auto newAlias=parse(R"({
        "tick":2,"rally":[70,70],"maxOrdersPerStep":1,
        "buildings":[{"type":"NACNST","id":"u3","category":"building","x":52,"y":79}],
        "production":[{"type":"NAPOWR","category":"building","state":"building","progress":80}],
        "actions":[{"kind":"produce","id":"duplicate","type":"NAPOWR","category":"building"}]
    })");
    assert(bot.act(newAlias,cache,rush).empty());
}

void replanSite() {
    Strategy bot;
    auto place=[&](int tick) {
        auto view=parse(std::string(R"({
            "rally":[70,70],"maxOrdersPerStep":3,
            "buildings":[{"type":"NACNST","id":"u1","category":"building","x":52,"y":79}],
            "terrain":[{"x":40,"y":76,"kind":5,"gems":true}],
            "production":[{"type":"NAREFN","category":"building","state":"ready","progress":100}],
            "actions":[{"kind":"place","id":"far","type":"NAREFN","category":"building","x":56,"y":79},
                       {"kind":"place","id":"near","type":"NAREFN","category":"building","x":44,"y":75}],
            "orderResults":[{"tick":6,"index":0,"status":"refused","reason":"engine_validation"}],
            "tick":)") + std::to_string(tick) + "}");
        return bot.act(view,cache,rush);
    };
    assert(place(6)==Orders{"near"});
    assert(place(7)==Orders{"far"});
}

void factionsAndStyles() {
    const auto allied=parse(R"({
        "tick":10,"rally":[70,70],"maxOrdersPerStep":3,
        "buildings":[{"type":"GACNST","id":"u1","category":"building","x":52,"y":79},
                     {"type":"GAPOWR","id":"u2","category":"building","x":54,"y":80}],
        "economy":{"credits":8000,"powerOutput":200,"powerDrain":10},
        "actions":[{"kind":"produce","id":"refinery","type":"GAREFN","category":"building"},
                   {"kind":"produce","id":"barracks","type":"GAPILE","category":"building"}]
    })");
    Strategy rushBot,growBot;
    assert(rushBot.act(allied,cache,rushBot.teacher(allied,cache,0))==Orders{"barracks"});
    assert(growBot.act(allied,cache,growBot.teacher(allied,cache,1))==Orders{"refinery"});
    const auto yuri=parse(R"({
        "tick":10,"rally":[70,70],"maxOrdersPerStep":3,
        "buildings":[{"type":"YACNST","id":"u1","category":"building","x":52,"y":79}],
        "units":[{"type":"SMIN","id":"u2","category":"vehicle","x":50,"y":83}],
        "actions":[{"kind":"deploy","id":"mine","unit":"u2","category":"vehicle"},
                   {"kind":"produce","id":"reactor","type":"YAPOWR","category":"building"}]
    })");
    assert((Strategy{}.act(yuri,cache,rush)==Orders{"mine","reactor"}));
}

void combat() {
    Strategy bot;
    const auto contacts=parse(R"({
        "tick":8,"rally":[70,70],"maxOrdersPerStep":1,
        "units":[{"type":"HTNK","id":"u1","category":"vehicle","x":60,"y":70}],
        "enemies":[{"type":"ZEP","id":"e1","category":"aircraft","x":65,"y":70},
                   {"type":"HTNK","id":"e2","category":"vehicle","x":64,"y":69},
                   {"type":"E2","id":"e3","category":"infantry","x":64,"y":70}],
        "actions":[{"kind":"attack","id":"infantry","unit":"u1","target":"e3"},
                   {"kind":"attack","id":"armor","unit":"u1","target":"e2"}]
    })");
    auto defense=bot.teacher(contacts,cache,0);
    assert((defense==Intent{0,1,2,2}));
    assert(bot.act(contacts,cache,defense)==Orders{"armor"});
    const auto scout=parse(R"({
        "tick":9,"rally":[70,70],"maxOrdersPerStep":2,"exploredTerrain":[],
        "units":[{"type":"DOG","id":"u8","category":"infantry","x":60,"y":70,"capabilities":["march"]},
                 {"type":"HTNK","id":"u9","category":"vehicle","x":61,"y":70}]
    })");
    assert(bot.act(scout,cache,rush)==Orders{"r:9:march:u8:80:70"});
    const auto redirected=parse(R"({
        "tick":10,"rally":[70,70],"maxOrdersPerStep":2,"exploredTerrain":[],
        "orderResults":[{"tick":9,"index":0,"status":"refused","reason":"engine_validation"}],
        "units":[{"type":"DOG","id":"u10","category":"infantry","x":60,"y":70,"capabilities":["march"]}]
    })");
    auto next=bot.act(redirected,cache,rush);
    assert(next.size()==1 && next[0].starts_with("r:10:march:u10:") && next[0]!="r:10:march:u10:80:70");
}

void engineerCapture() {
    const auto contacts=parse(R"({
        "tick":55,"rally":[70,70],"maxOrdersPerStep":2,
        "units":[{"type":"SENGINEER","id":"u1","category":"infantry","x":60,"y":70},
                 {"type":"SENGINEER","id":"u2","category":"infantry","x":61,"y":70}],
        "enemies":[{"type":"GACNST","id":"e1","category":"building","x":65,"y":70},
                   {"type":"GAREFN","id":"e2","category":"building","x":64,"y":69}],
        "actions":[{"kind":"capture","id":"u1ref","unit":"u1","target":"e2","x":64,"y":69},
                   {"kind":"capture","id":"u1yard","unit":"u1","target":"e1","x":65,"y":70},
                   {"kind":"capture","id":"u2ref","unit":"u2","target":"e2","x":64,"y":69},
                   {"kind":"capture","id":"u2yard","unit":"u2","target":"e1","x":65,"y":70}]
    })");
    assert((Strategy{}.act(contacts,cache,rush)==Orders{"u1yard","u2ref"}));
}

void secureEconomyAfterCapture() {
    Strategy bot;
    const auto start=parse(R"({
        "tick":0,"rally":[70,70],"maxOrdersPerStep":3,
        "units":[{"type":"SMCV","id":"u1","category":"vehicle","x":52,"y":80}]
    })");
    bot.act(start,cache,rush);
    const auto captured=parse(R"({
        "tick":120,"rally":[70,70],"maxOrdersPerStep":3,
        "buildings":[{"type":"NACNST","id":"u2","category":"building","x":51,"y":79},
                     {"type":"GACNST","id":"u3","category":"building","x":82,"y":60}],
        "enemies":[{"type":"GAPILE","id":"e4","category":"building","x":86,"y":61}],
        "economy":{"credits":5000},
        "terrain":[{"x":79,"y":61,"kind":5,"gems":true}],
        "production":[{"type":"NAREFN","category":"building","state":"ready","progress":100}],
        "actions":[{"kind":"place","id":"danger","type":"NAREFN","category":"building","x":78,"y":58},
                   {"kind":"place","id":"safe","type":"NAREFN","category":"building","x":54,"y":75},
                   {"kind":"produce","id":"gun","type":"NALASR","category":"defense"}]
    })");
    assert((bot.act(captured,cache,rush)==Orders{"safe","gun"}));
}
}

int main() {
    openings();
    replanSite();
    factionsAndStyles();
    combat();
    engineerCapture();
    secureEconomyAfterCapture();
    std::cout << "strategy tests passed\n";
}
