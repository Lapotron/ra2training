// Compare index sharing against independent Strategy::act forks.
// For a pre-change timing control compile the same source with
// /DINTENT_REFERENCE and the original headers, then use --bench split.
#include "features.hpp"
#include "intent_trace.hpp"
#include <chrono>
#include <filesystem>
#include <functional>
#include <iostream>
#include <optional>
#include <sstream>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#endif

namespace {
using Clock=std::chrono::steady_clock;
using Batch=std::vector<std::string>;
using Choice=std::array<int,4>;
using Views=std::vector<ra_arena::Value>;

void require(bool ok) {
    if(!ok) throw std::runtime_error("inconsistent strategy orders or actor credit");
}
Views fixtures(int tanks,int contacts) {
    Views views;
    for(int t=0;t<48;++t) {
        std::ostringstream s,actions;
        s<<R"({"maxOrdersPerStep":16,"rally":[80,80],"exploredTerrain":[],"tick":)"<<t
         <<R"(,"frame":)"<<16*t<<R"(,"economy":{"credits":)"<<((t%7)*800+150)
         <<R"(,"powerOutput":500},"buildings":[)"
         <<R"({"id":"y","type":"NACNST","category":"building","x":40,"y":40},)"
         <<R"({"id":"w","type":"NAWEAP","category":"building","x":42,"y":40},)"
         <<R"({"id":"r","type":"NAREFN","category":"building","x":41,"y":40}],)"
         <<R"("units":[{"id":"h1","type":"HARV","x":46,"y":40,"health":100},)"
         <<R"({"id":"h2","type":"HARV","x":44,"y":40,"health":100})";
        for(int i=0;i<tanks;++i) {
            s<<R"(,{"id":"t)"<<i<<R"(","type":"HTNK","category":"vehicle","x":)"
             <<46+(i%4)+(t%20)<<R"(,"y":)"<<40+i/4<<R"(,"health":)"<<(t%7==i?32:100)
             <<R"(,"capabilities":["attack_march","march","stop"]})";
        }
        s<<R"(],"enemies":[)";
        const int count=t%11==0?0:contacts;
        for(int j=0;j<count;++j) {
            if(j) s<<',';
            const char* type=j==0?"GACNST":j==1?"CMIN":j%3?"MTNK":"MGTK";
            s<<R"({"id":"e)"<<j<<R"(","type":")"<<type<<R"(","category":")"
             <<(j?"vehicle":"building")<<R"(","x":)"<<57+(j%5)<<R"(,"y":)"<<40+j/5
             <<R"(,"health":)"<<(j%5==t%5?25:100)<<"}";
            for(int i=0;i<tanks;++i) actions<<R"(,{"id":"a)"<<i<<'_'<<j
                <<R"(","kind":"attack","unit":"t)"<<i<<R"(","target":"e)"<<j<<R"("})";
        }
        s<<R"(],"actions":[{"id":"A","type":"HTNK","kind":"produce","category":"vehicle"},)"
         <<R"({"id":"B","type":"HTK","kind":"produce","category":"vehicle"},)"
         <<R"({"id":"P","type":"NAPOWR","kind":"produce","category":"building"})"
         <<actions.str()<<"]}";
        views.push_back(ra_arena::detail::parser(s.str()).run());
    }
    return views;
}
struct Result {
    std::string commands,credits;
    double micros=0;
    double cycles=0;
};
double threadCycles() {
#ifdef _WIN32
    ULONG64 cycles=0;
    if(QueryThreadCycleTime(GetCurrentThread(),&cycles)) return double(cycles);
#endif
    return 0;
}
Result exercise(const Views& views, bool shared, bool reference, bool battle, int rounds) {
    const auto name="trace-index-"+std::to_string(Clock::now().time_since_epoch().count())+".csv";
    auto path=std::filesystem::temp_directory_path()/name;
    ra_arena::MatchCache cache;
    policy::Mask mask;
    mask.fill(1);
    std::ostringstream log,expected;
    expected<<"tick,frame,a0,a1,a2,a3,active\n";
    double micros=0,cycles=0;
    for(int loop=0;loop<rounds;++loop) {
        Strategy brain;
        brain.opening="R604";
        brain.moneyPolicy=brain.decisionPolicy=brain.battlePolicy=battle;
        brain.minerGuard=brain.contactGuard=brain.squads=battle;
        std::optional<IntentTrace> recorder;
        auto& trace=recorder.emplace();
        if(!reference) trace.open(path.string());
        Choice intent{};
        std::vector<std::pair<Choice,Strategy>> branches;
        int active=0;
        const auto begin=Clock::now();
        const double startCycles=threadCycles();
        int t=0;
        for(const auto& v:views) {
            if(t%8==0) {
                intent={t/8%3,(t/8+1)%3,(t/8+2)%3,t/8%3};
                active=0;
                if(reference) {
                    branches.clear();
                    for(int h=0;h<4;++h) for(int j=0;j<3;++j) if(j!=intent[h]) {
                        auto other=intent;
                        other[h]=j;
                        branches.emplace_back(other,brain);
                    }
                } else trace.begin(brain,intent,mask,t);
            }
            const bool sale=t%17==0;
            Batch actual;
            if(reference) {
                actual=brain.act(v,cache,intent);
                int i=0;
                for(auto& [other,copy]:branches) {
                    auto out=copy.act(v,cache,other);
                    if(!sale && actual!=out) active|=1<<(i/2);
                    ++i;
                }
                expected<<t<<','<<16*t;
                for(int a:intent) expected<<','<<a;
                expected<<','<<active<<'\n';
#ifndef INTENT_REFERENCE
            } else if(shared) {
                auto turn=trace.callback(v,cache);
                actual=turn.act(brain,intent);
                turn.observe(actual,sale);
#else
            } else if(shared) {
                throw std::logic_error("no shared callback in the baseline");
#endif
            } else {
                actual=brain.act(v,cache,intent);
                trace.observe(v,cache,actual,sale);
            }
            if(loop==0) {
                for(auto& command:actual) log<<command<<',';
                log<<'\n';
            }
            ++t;
        }
        cycles+=threadCycles()-startCycles;
        micros+=std::chrono::duration<double,std::micro>(Clock::now()-begin).count();
        recorder.reset();
        if(!reference && loop+1!=rounds) std::filesystem::remove(path);
    }
    if(reference) return {log.str(),expected.str(),micros};
    std::ifstream file(path,std::ios::binary);
    std::ostringstream str;
    str<<file.rdbuf();
    file.close();
    std::filesystem::remove(path);
    return {log.str(),str.str(),micros/(rounds*views.size()),cycles/(rounds*views.size())};
}
}

int main(int argc,char** argv) {
    bool bench=argc==3 && std::string(argv[1])=="--bench";
    bool shared=bench && std::string(argv[2])=="shared";
    for(auto [size,contacts]:std::array<std::pair<int,int>,3>{{{2,2},{8,8},{16,18}}}) {
        const auto views=fixtures(size,contacts);
        for(bool battle:{false,true}) {
            Result ref=exercise(views,false,true,battle,1);
            for(bool mode:{false,true}) {
#ifdef INTENT_REFERENCE
                if(mode) continue;
#endif
                auto trial=exercise(views,mode,false,battle,1);
                require(ref.commands==trial.commands && ref.credits==trial.credits);
            }
            if(bench) {
                auto trial=exercise(views,shared,false,battle,8);
                require(ref.commands==trial.commands && ref.credits==trial.credits);
                std::cout<<size<<','<<contacts<<','<<battle<<','<<trial.micros<<','
                         <<std::hash<std::string>{}(trial.commands)<<','
                         <<std::hash<std::string>{}(trial.credits)<<','<<trial.cycles<<"\n";
            }
        }
    }
    if(!bench) std::cout<<"Intent index tests passed\n";
}
