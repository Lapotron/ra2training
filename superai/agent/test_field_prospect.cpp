// Compiled with the exact same flags as the research actor.
#include "strategy.hpp"
#include <sstream>
#include <iostream>

namespace {
using Batch=std::vector<std::string>;
using S=std::string;
void check(bool x, const char* what) {if(!x)throw std::runtime_error(what);}
struct Game {
    Strategy actor;
    ra_arena::MatchCache cache;
    int tick=0;
    std::ostringstream csv;
    Game(){actor.prospect=true; actor.opening="R351";}
    Batch step(S mission="Guard", int x=40, int cargo=0, S extra="", S terrain="", S actions="", S end="") {
        auto json=S("{\"tick\":")+std::to_string(tick)+",\"frame\":"+std::to_string(16*tick)+
            R"(,"rally":[80,80],"maxOrdersPerStep":8,"buildings":[{"id":"base","category":"building","type":"NAREFN","x":35,"y":39}],"units":[{"type":"HARV","category":"vehicle","id":"u1","capabilities":["march","enter"],"y":40,"x":)"+
            std::to_string(x)+",\"mission\":\""+mission+"\",\"cargo\":"+std::to_string(cargo)+extra+
            "}],\"terrain\":["+terrain+"],\"actions\":["+actions+"]"+end+"}";
        ++tick;
        auto view=ra_arena::detail::parser(json).run();
        Batch commands=actor.act(view, cache,{});
        actor.logMiners(view,csv);
        return commands;
    }
};
const S here=R"({"x":40,"y":40,"kind":0,"height":5,"passable":2})";
const S ore=R"({"kind":5,"x":41,"y":40,"height":5,"ore":175})";
const S gem=R"({"kind":5,"x":40,"y":43,"height":5,"ore":350,"gems":true})";
const S offers=R"({"kind":"harvest","unit":"u1","id":"gold","x":41,"y":40},{"kind":"harvest","unit":"u1","id":"gem","x":40,"y":43})";
const S high=R"({"kind":5,"x":40,"y":43,"height":9,"ore":350,"gems":true})";
const S rich=here+","+ore+","+gem;
const S go=R"(,"moving":true,"destinationX":40,"destinationY":43)";
}
int main() {
    Game g;
    check(g.step("Guard",40,0,"",rich,offers)==Batch{"gem"},"missed valuable patch");
    check(g.step("Guard",40,0,"",rich,offers).empty(),"repeated harvest order");
    check(g.csv.str().find(",1,40,43,350,1,2,1,0")!=S::npos,"missing gem telemetry");
    Game old; old.actor.prospect=false;
    check(old.step("Guard",40,0,"",rich,offers).empty(),"baseline behavior changed");
    Game near;
    check(near.step("Guard",40,0,"",here+","+ore+","+high,offers)==Batch{"gold"},"cliff");
    Game cliff;
    cliff.step("Harvest",40,0,go,here+","+ore+","+high,offers);
    check(cliff.step("Harvest",40,0,go,here+","+ore+","+high,offers)==Batch{"gold"},"cliff detour");
    Game far;
    const S empty=R"({"kind":5,"x":40,"y":43,"height":5,"ore":0,"gems":true})";
    check(far.step("Guard",40,0,"",here+","+ore+","+empty,offers)==Batch{"gold"},"depleted gem");
    Game blocked;
    auto path=R"({"kind":5,"x":47,"y":40,"ore":225},{"kind":0,"x":44,"y":40,"passable":2})";
    check(blocked.step("Guard",40,0,"",path)==Batch{"r:0:march:u1:44:40"},"staging");
    blocked.step("Move",42,0,R"(,"moving":true)",path);
    blocked.step("Guard",44,0,"",path);
    check(blocked.step("Guard",44,0,"",path,R"({"kind":"harvest","unit":"u1","x":47,"y":40,"id":"arrived"})")==Batch{"arrived"},"staging handoff");
    Game loaded;
    for(int i=0;i<13;++i) check(loaded.step("Harvest",40,i,"",rich,offers).empty(),"broke loading");
    for(int i=0;i<22;++i) check(loaded.step("Unload",38,40,"",rich,offers).empty(),"unloading");
    loaded.step("Unload",38,0,"",rich,offers);
    check(loaded.actor.minedTrips==1,"delivery");
    Game still;
    for(int i=0;i<8;++i) check(still.step("Harvest",40,0,"",rich,offers).empty(),"interrupted harvest");
    check(still.step("Harvest",40,0,"",rich,offers)==Batch{"gem"},"no idle recovery");
    std::cout<<"Prospecting checks passed\n";
}
