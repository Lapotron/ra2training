#ifndef FIELD_COMBAT
#define FIELD_COMBAT
#endif
#include "strategy.hpp"
#include <iostream>

namespace {
using Orders=std::vector<std::string>;
void check(bool pass,const char* msg) { if (!pass) throw std::runtime_error(msg); }
bool has(const Orders& orders,const std::string& token) {
    return std::any_of(orders.begin(),orders.end(),[&](auto& s){return s.find(token)!=std::string::npos;});
}
struct Probe {
    Strategy bot;
    ra_arena::MatchCache cache;
    Probe() { bot.opening="R591"; run(0,{}); }
    Orders run(int tick,std::vector<int> xs,std::string foes="",std::string actions="",
               std::string support="",int stance=0,int cap=128,int hp=100,std::string terrain="") {
        std::string data=R"({"tick":)"+std::to_string(tick)+R"(,"maxOrdersPerStep":)"+std::to_string(cap)+
            R"(,"rally":[80,80],"exploredTerrain":[)"+terrain+R"(],"economy":{"credits":900},)"
            R"("buildings":[{"id":"yard","type":"NACNST","category":"building","x":32,"y":80}],"units":[)";
        for (size_t i=0;i<xs.size();++i) {
            if (i) data+=",";
            data+=R"({"id":"u)"+std::to_string(i)+R"(","type":"HTNK","category":"vehicle","x":)"+
                std::to_string(xs[i])+R"(,"y":80,"health":)"+std::to_string(i?100:hp)+
                R"(,"capabilities":["march","attack_march"]})";
        }
        if (!support.empty()) data+=(xs.empty()?"":",")+support;
        data+=R"(],"enemies":[{"id":"base","type":"GACNST","category":"building","x":135,"y":80})"+
            foes+R"(],"actions":[)"+actions+"]}";
        auto view=ra_arena::detail::parser(data).run();
        auto out=bot.act(view,cache,{0,0,0,stance});
        check(out.size()<=size_t(cap),"over cap");
        return out;
    }
};
void assemble() {
    Probe p;
    auto split=p.run(230,{34,35,60,60});
    check(!has(split,":133:"),"split tank wave launched");
    auto launch=p.run(250,{34,35,36,37,38});
    check(launch.size()==5 && has(launch,"march:u0:133:78"),"group failed to launch");
    auto reinforce=p.run(281,{84,83,82,85,34});
    check(has(reinforce,"march:u4:40:80"),"lone replacement ran into battle");
    auto hurt=p.run(300,{84,83,82,85},"","","",0,128,12);
    check(has(hurt,"march:u0:32:80"),"damaged tank failed to retreat");
    auto survivor=p.run(301,{84});
    check(has(survivor,"march:u0:32:80"),"survivor failed to retreat");
    Probe delay;
    auto hold=delay.run(240,{34,35,36,37},"","","",1);
    check(!has(hold,":133:"),"ignored hold posture");
    auto go=delay.run(320,{34,35,36,37},"","","",1);
    check(has(go,":133:"),"ready group idled");
    Probe detour;
    auto water=detour.run(240,{34,35,36,37},"","","",0,128,100,R"({"x":133,"y":78,"cells":"2"})");
    check(!has(water,"march:u0:133:78") && has(water,"march:u0:"),"known water endpoint");
}
void protect() {
    Probe p;
    auto intercept=p.run(240,{34,35},
        R"(,{"id":"e","type":"ENGINEER","category":"infantry","x":38,"y":80})",
        R"({"id":"block","kind":"attack","unit":"u0","target":"e"})");
    check(has(intercept,"block"),"ignored engineer threat");
    auto air=p.run(251,{34},
        R"(,{"id":"jet","type":"ORCA","category":"aircraft","x":38,"y":80})",
        R"({"id":"bad","kind":"attack","unit":"u0","target":"jet"},)"
        R"({"id":"flak","kind":"attack","unit":"aa","target":"jet"})",
        R"({"id":"aa","type":"HTK","category":"vehicle","x":36,"y":80})");
    check(!has(air,"bad") && has(air,"flak"),"unsupported air intercept");
    auto guards=p.run(252,{51,55},
        R"(,{"id":"raid","type":"MTNK","category":"vehicle","x":61,"y":80})",
        R"({"id":"truck","kind":"attack","unit":"m","target":"raid"})",
        R"({"id":"m","type":"HARV","category":"vehicle","x":60,"y":80,"capabilities":["march"]})");
    check(!has(guards,"truck") && !has(guards,":m:") && has(guards,":61:80"),"miner escort missing");
}
void focus() {
    Probe p;
    const std::string enemies=R"(,{"id":"e","type":"MTNK","category":"vehicle","x":55,"y":80},)"
        R"({"id":"f","type":"MTNK","category":"vehicle","x":56,"y":80})";
    std::string actions;
    for(int i=0;i<6;i++) for(std::string enemy:{"e","f","base"}) {
        if(!actions.empty()) actions+=",";
        auto id=std::to_string(i);
        actions+=R"({"id":")"+enemy+id+R"(","unit":"u)"+id+R"(","kind":"attack","target":")"+enemy+R"("})";
    }
    auto volley=p.run(192,{51,52,51,52,51,52},enemies,actions);
    check(volley==Orders({"e0","e1","e2","e3","f4","f5"}),"poor target distribution");
    auto capped=p.run(193,{51,52,51,52,51,52},enemies,actions,"",0,2);
    check(capped==Orders({"e0","e1"}),"order cap or stale action");
    auto empty=p.run(194,{51,52,51,52,51,52});
    check(!has(empty,"e0"),"retained stale action");
    std::string heavy;
    for (int i=0;i<13;++i)
        heavy+=R"(,{"id":"z)"+std::to_string(i)+R"(","type":"MTNK","category":"vehicle","x":85,"y":80})";
    auto breakOff=p.run(201,{80,81,82,81,82,80},heavy);
    check(has(breakOff,"march:u0:32:80"),"continued into overwhelming armor");
    auto recovery=p.run(202,{80,81,82,81,82,80});
    check(has(recovery,"march:u0:32:80"),"turned around immediately on lost contact");
}
void stalled() {
    Probe scout;
    int moves=0, captures=0;
    bool detour=false;
    for(int i=0;i<40;++i) {
        const std::string dog=R"({"id":"d","type":"DOG","category":"infantry","x":33,"y":80,"capabilities":["march"]})";
        const std::string eng=R"({"id":"eng","type":"SENGINEER","category":"infantry","x":34,"y":80,"capabilities":["march"]})";
        auto orders=scout.run(80+i,{},"",
            R"({"id":"take","kind":"capture","unit":"eng","target":"base","x":135,"y":80})",dog+","+eng);
        if(has(orders,"march:d:")) {
            ++moves;
            detour|=!has(orders,"march:d:135:80");
        }
        captures+=has(orders,"take");
        check(!has(orders,"march:eng:"),"capture overwritten during cooldown");
    }
    check(moves>1 && moves<=6 && detour,"scout repeatedly ordered to a blocked destination");
    check(captures>=2 && captures<=4,"stalled engineer command flood");
}
void otherOpening() {
    Probe p;
    p.bot.opening="DDDEEE";
    auto rush=p.run(70,{36});
    check(has(rush,"attack_march:u0:133:78"),"nonmechanized opening unexpectedly changed");
}
}

int main() {
    try {
        assemble(); protect(); focus(); stalled(); otherOpening();
        std::cout<<"Field combat tests passed\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
