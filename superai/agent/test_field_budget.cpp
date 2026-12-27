#ifndef FIELD_BUDGET
#define FIELD_BUDGET
#endif
#if defined(FIELD_INCOME) && !defined(FIELD_RESEARCH)
// Exercise both runtime settings in the ordinary income test executable.
#define FIELD_RESEARCH
#endif
#include "features.hpp"
#include "strategy.hpp"
#include <iostream>

namespace {
using Batch=std::vector<std::string>;
void check(bool value,const char* message) {
    if (!value) throw std::runtime_error(message);
}
bool issued(const Batch& orders,const std::string& key) {
    return std::find(orders.begin(),orders.end(),key)!=orders.end();
}
const std::string core=R"({"id":"cy","type":"NACNST","category":"building","x":40,"y":40,"health":47},
{"id":"p","type":"NAPOWR","category":"building"},
{"id":"r","type":"NAREFN","category":"building"},
{"id":"b","type":"NAHAND","category":"building"},
{"id":"w","type":"NAWEAP","category":"building"})";
const std::string radar=R"(,{"id":"rad","type":"NARADR","category":"building"})";
const std::string offers=R"({"kind":"produce","type":"HTNK","id":"tank","category":"vehicle"},
{"kind":"produce","type":"HARV","id":"truck","category":"vehicle"},
{"kind":"produce","type":"NATECH","id":"lab","category":"building"},
{"kind":"produce","type":"NAPOWR","id":"plant","category":"building"},
{"kind":"produce","type":"NAWEAP","id":"factory","category":"building"},
{"kind":"produce","type":"NAFLAK","id":"flak","category":"defense"},
{"kind":"repair","id":"fix","unit":"cy"})";

struct Game {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=240;
    int economy=2;
    Game() {bot.opening="R595";}
    Batch step(int funds,int miners=5,int tanks=5,const std::string& jobs="",
               const std::string& extra="",int power=180,const std::string& foes="",
               const std::string& buildings=core+radar) {
        std::string units;
        for(int i=0;i<miners+tanks;++i) {
            if(i) units+=",";
            units+="{\"type\":\""+std::string(i<miners?"HARV":"HTNK")+
                "\",\"category\":\"vehicle\",\"id\":\"u"+std::to_string(i)+"\",\"x\":41,\"y\":42}";
        }
        auto text="{\"tick\":"+std::to_string(tick++)+",\"maxOrdersPerStep\":8,\"economy\":{\"credits\":"+
            std::to_string(funds)+",\"powerOutput\":"+std::to_string(power+200)+",\"powerDrain\":200},"+
            "\"rally\":[80,80],\"units\":["+units+"],\"buildings\":["+buildings+"],\"production\":["+
            jobs+"],\"actions\":["+offers+extra+"],\"enemies\":["+foes+"]}";
        auto view=ra_arena::detail::parser(text).run();
        const auto mask=policy::Observation(view).mask;
        check(mask[0] && mask[1] && mask[2],"missing economy support");
        return bot.act(view,cache,{economy,0,0,1});
    }
};

void funds() {
    Game game;
    auto row=game.step(80,5,5,R"({"category":"vehicle","type":"HTNK","progress":80,"queued":1})");
    check(row.empty() && game.bot.account()[1]==1080,"low cash must include outstanding work");
    auto next=game.step(1080,5,5,R"({"category":"vehicle","type":"HTNK","progress":90})");
    auto report=game.bot.account();
    check(report[0]==1080 && report[1]==90 && report[2]>0 && report[2]<=5*430,"deposit estimate");
    check(!issued(next,"lab"),"unaffordable tech");
    auto lab=Game().step(2280);
#ifdef FIELD_RESERVE
    check(!issued(lab,"lab") && issued(lab,"tank"),"keep armor funded");
    Game stressed;
    for (int i=0;i<24;++i) stressed.step(100);
    check(!issued(stressed.step(3300),"lab"),"delay tech after a cash shortage");
    for (int i=0;i<80;++i) stressed.step(3300);
    check(issued(stressed.step(3300),"lab"),"resume tech after recovery");
#else
#ifdef FIELD_INCOME
    check(!issued(lab,"lab") && issued(lab,"tank"),"keep armor funded");
#else
    check(issued(lab,"lab") && !issued(lab,"tank") && !issued(lab,"fix"),"same-step spending");
#endif
#endif
    auto rich=Game().step(4400);
    check(issued(rich,"lab") && issued(rich,"tank") && issued(rich,"fix"),"use surplus for tech and army");
    auto low=Game().step(6000,5,5,"","",-15);
    check(issued(low,"plant") && !issued(low,"lab"),"power before expansion");
    auto attacked=Game().step(6000,5,5,"","",180,
        R"({"id":"e1","type":"ORCA","category":"aircraft","x":42,"y":41})");
    check(!issued(attacked,"lab") && issued(attacked,"flak"),"air attack should delay tech");
}

void recovery() {
    Game game;
    auto broke=game.step(25,0,0);
    check(issued(broke,"truck") && !issued(broke,"tank"),"restart mining first");
    const std::string jobs=R"({"category":"building","type":"NATECH","progress":70})";
    const std::string extra=R"(,{"id":"cancelTech","type":"NATECH","kind":"cancel","category":"building"},
        {"id":"cancelMiner","type":"HARV","kind":"cancel","category":"vehicle"},
        {"id":"sellFactory","type":"NAWEAP","kind":"sell","unit":"w"})";
    int refunds=0;
    for(int i=0;i<28;++i) {
        auto row=game.step(0,0,1,jobs,extra);
        if (issued(row,"cancelTech")) ++refunds;
        check(!issued(row,"cancelMiner") && !issued(row,"sellFactory"),"protected production");
    }
    check(refunds==1 && game.bot.account()[4]==1,"only one release per dry period");
    Game bounded;
    bounded.step(10,0,0);
    bounded.step(1600,0,0);
    check(bounded.bot.account()[2]==0,"no expected revenue without trucks");
}
#ifdef FIELD_INCOME
#ifdef FIELD_RESEARCH
void economyChoices() {
    const std::string second=R"(,{"id":"r2","category":"building","type":"NAREFN"})";
    const std::string radarOffer=R"(,{"kind":"produce","category":"building","id":"newradar","type":"NARADR"})";
    const std::string jets=R"({"id":"e","type":"ORCA","category":"aircraft","x":42,"y":41})";
    const std::string pending=R"({"category":"building","type":"NAREFN","progress":70})";
    auto make=[](int economy,bool controlled=true) {
        Game game;
        game.economy=economy;
        game.bot.policyControl=controlled;
        return game;
    };
    for(int e:{0,1,2}) {
        for(int n:{0,1,2,3,4}) {
            auto order=make(e).step(1700,2,n,"","",180,"",core+second);
            auto legacy=make(e,false).step(1700,2,n,"","",180,"",core+second);
#ifdef FIELD_ARMOR_FIRST
            const int floor=4;
#else
            const int floor=2;
#endif
            const int release=std::max(floor,e==1?2:e==2?3:4);
            check(issued(order,"truck")==bool(n>=release) && issued(order,"tank")==bool(n<release),
                  "policy did not select the funded third miner window");
            check(issued(legacy,"truck")==bool(n>=floor),"changed policy-disabled opening");
        }
        auto rescue=make(e).step(1400,1,0,"","",180,"",core+second);
        check(issued(rescue,"truck"),"blocked replacement miner");
        auto coming=make(e).step(3400,2,4,pending,"",180,"",core+second);
        check(!issued(coming,"truck"),"duplicated refinery truck");
        auto air=make(e).step(4200,3,3,"",radarOffer,180,jets,core+second);
        check(issued(air,"newradar") && issued(air,"flak"),"delayed air defense");
        auto underAttack=make(e).step(1700,2,2,"","",180,jets,core+second);
        check(!issued(underAttack,"truck") && issued(underAttack,"tank"),"ignored attack");
    }
#ifndef FIELD_ARMOR_FIRST
    auto bounded=make(0);
    check(issued(bounded.step(1700,2,2),"tank"),"armor intent lost the early wave");
    bounded.tick+=95;
    check(issued(bounded.step(1700,2,2),"truck"),"third miner indefinitely postponed");
#endif
#ifndef FIELD_RADAR_RESERVE
    // A lean sweep can fund the next tank before the radar choice.
#ifdef FIELD_SWEEP
    constexpr int tight=2250;
#else
    constexpr int tight=1500;
#endif
    auto tech=make(2).step(tight,3,3,"",radarOffer,180,"",core+second);
    auto armor=make(0).step(tight,3,3,"",radarOffer,180,"",core+second);
    check(issued(tech,"newradar") && !issued(armor,"newradar") && issued(armor,"tank"),
          "technology and armor intents had no radar timing choice");
    auto funded=make(0).step(4200,3,3,"",radarOffer,180,"",core+second);
    check(issued(funded,"newradar") && issued(funded,"tank"),"held affordable radar and armor");
#endif
}
#endif
void refineryBudget() {
#ifdef FIELD_RADAR_RESERVE
    const std::string radarOffer=R"(,{"kind":"produce","category":"building","id":"newradar","type":"NARADR"})";
    auto early=Game().step(3200,3,4,"",radarOffer,10,"",core);
    check(!issued(early,"plant") && !issued(early,"newradar"),"wait for initial armor before radar power");
    auto low=Game().step(1700,3,6,"",radarOffer,100,"",core);
    check(!issued(low,"newradar") && issued(low,"tank"),"reserve a tank alongside the new radar");
    auto ready=Game().step(2300,3,6,"",radarOffer,100,"",core);
    check(issued(ready,"newradar") && issued(ready,"tank"),"resume radar after funding");
    auto deficit=Game().step(1200,3,2,"",radarOffer,-10,"",core);
    check(issued(deficit,"plant"),"never delay actual power recovery");
#endif
    const std::string ref=R"(,{"kind":"produce","category":"building","id":"dock","type":"NAREFN"})";
    const std::string second=R"(,{"id":"r2","category":"building","type":"NAREFN"})";
    Game opening;
    auto first=opening.step(4500,1,0,"",ref);
    check(issued(first,"dock") && issued(first,"tank") && !issued(first,"truck"),
          "fund the first Rhino instead of duplicating the refinery truck");
    auto pending=opening.step(3300,1,1,R"({"category":"building","type":"NAREFN","progress":80})",ref);
    check(!issued(pending,"truck") && !issued(pending,"dock"),"double expansion during construction");
    auto placed=opening.step(4500,1,1,"",ref,180,"",core+radar+second);
    check(!issued(placed,"truck"),"free truck still exiting");
    auto strong=Game().step(8000,4,7,"",ref,180,"",core+radar+second);
    check(!issued(strong,"dock"),"third refinery without a queue at the dock");
    auto poor=Game().step(2150,1,0,"",ref);
    check(!issued(poor,"dock"),"second refinery without armor funding");
    auto restart=Game().step(1400,2,2,"",ref,180,"",core+radar+second);
#ifdef FIELD_ARMOR_FIRST
    check(!issued(restart,"truck") && issued(restart,"tank"),"protect initial armor while both miners work");
    auto expansion=Game().step(1400,2,4,"",ref,180,"",core+radar+second);
    check(issued(expansion,"truck") && !issued(expansion,"tank"),"third miner after four Rhinos");
    auto rescue=Game().step(1400,1,0,"",ref,180,"",core+radar+second);
    check(issued(rescue,"truck"),"replace lost truck before armor");
#else
    check(issued(restart,"truck") && !issued(restart,"tank"),"third miner after funding two tanks");
#endif
}
#endif
}

int main() {
    try {
        funds();
        recovery();
#ifdef FIELD_INCOME
        refineryBudget();
#ifdef FIELD_RESEARCH
        economyChoices();
#endif
#endif
        std::cout<<"Field budget passed\n";
    } catch (const std::exception& e) { std::cerr<<e.what()<<'\n'; return 1; }
}
