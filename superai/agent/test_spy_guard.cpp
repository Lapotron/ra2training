#include "strategy.hpp"
#include <iostream>

namespace {
using S=std::string;
using Batch=std::vector<S>;
void check(bool ok, const char* why){ if(!ok){ std::cerr<<why<<std::endl; throw std::runtime_error(why); } }
const S DOG=R"({"type":"DOG","category":"infantry","id":"K","x":43,"y":40,"capabilities":["guard_target","march"]})";
const S SPY=R"({"type":"SPY","category":"infantry","id":"S","x":44,"y":40})";
const S HIT=R"({"kind":"attack","id":"bite","target":"S","unit":"K"})";
const S BUY=R"({"kind":"produce","id":"dog","category":"infantry","type":"DOG"})";
const S HOUSE=R"({"id":"yard","type":"NACNST","category":"building","x":40,"y":40},{"id":"ref","type":"NAREFN","category":"building","x":41,"y":41},{"id":"fac","type":"NAWEAP","category":"building","x":46,"y":40},{"id":"b","type":"NAHAND","category":"building","x":38,"y":41})";
struct Game {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=450;
    Game(){bot.opening="R351";bot.spyGuard=true;}
    Batch step(S dog=DOG,S enemies="",S orders="",S country="Americans",int credits=1400,S queue="") {
        S line=R"({"tick":)"+std::to_string(tick++)+R"(,"maxOrdersPerStep":8,"rally":[80,80],"economy":{"credits":)"+
           std::to_string(credits)+R"(},"players":[{"country":")"+country+R"(","own":false}],"buildings":[)"+HOUSE+
           R"(],"units":[)"+dog+R"(],"enemies":[)"+enemies+R"(],"production":[)"+queue+R"(],"actions":[)"+orders+"]}";
        auto view=ra_arena::detail::parser(line).run();
        return bot.act(view,cache,{0,0,0,1});
    }
};
}
int main(){
    Game active;
    check(active.step()==Batch{ra_arena::request::guard_target(450,"K","fac")},"post dog at high-value cluster");
    check(active.step().empty(),"throttle guard order");
    check(active.step(DOG,SPY,HIT)==Batch{"bite"},"current legal spy intercept");
    check(active.step(DOG,"",HIT).empty(),"ignore stale contact");
    Game unarmed;
    check(unarmed.step(DOG,SPY)==Batch{ra_arena::request::guard_target(450,"K","fac")},"no made-up attack");
    Game attack;
    auto chase=DOG.substr(0,DOG.size()-1)+R"(,"target":"in-progress","mission":"Attack"})";
    check(attack.step(chase).empty(),"do not interrupt chase");
    Game hidden;
    auto area=DOG.substr(0,DOG.size()-1)+R"(,"mission":"Area_Guard"})";
    check(hidden.step(area)==Batch{ra_arena::request::guard_target(450,"K","fac")},"assign post on native area guard");
    for(int i=0;i<50;++i) check(hidden.step(area).empty(),"allow continuing area guard");
    Game no;
    no.step(DOG,"","","Arabs");
    check(no.bot.guardPosts==0,"don't divert scout against Soviet opening");
    Game old;
    old.bot.spyGuard=false;
    old.step();
    check(old.bot.guardPosts==0,"feature switch");
    const S army=R"({"type":"HTNK"},{"type":"HTNK"},{"type":"HARV"},{"type":"HARV"})";
    Game buy;
    buy.step(army,"",BUY,"Americans",110);
    check(buy.bot.guardDogs==0,"protect cash");
    buy.step(army,"",BUY,"Americans",1700,R"({"category":"infantry","type":"E2"})");
    check(buy.bot.guardDogs==0,"busy infantry lane");
    buy.step(army,"",BUY,"Americans",1700);
    check(buy.bot.guardDogs==1,"replace missing sentry");
    buy.step(army,"",BUY);
    check(buy.bot.guardDogs==1,"replacement cooldown");
    buy.tick+=150;
    buy.step(army,"",BUY);
    check(buy.bot.guardDogs==1,"cap discretionary spending");
    Game early;
    early.tick=133;
    early.step(army,"",BUY);
    check(early.bot.guardDogs==0 && early.bot.guardPosts==0,"leave early scout alone");
    std::cout<<"Spy guard checks passed\n";
}
