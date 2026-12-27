// Public view fixtures. Run in a disposable build directory.
#include "strategy.hpp"
#include <iostream>
#include <stdexcept>
#include <sstream>

using std::string;
using std::to_string;

namespace {
void check(bool ok,const char* what) {
    if(!ok) throw std::runtime_error(what);
}
struct Scene {
    int x,y,dx,dy;
    string pos(int u,int v) const {
        return R"("x":)"+to_string(x+u)+R"(,"y":)"+to_string(y+v);
    }
    auto view(string name,bool deposit,bool fog=false,bool altered=false) const {
        string rows;
        for(int k=-4;k<=4;++k) {
            if(!rows.empty()) rows+=",";
            rows+="{"+pos(-4,k)+R"(,"cells":")"+(k==-4 && altered?"igggggggg":"ggggggggg")+R"("})";
        }
        string terrain;
        if(deposit) {
            rows+=",{"+pos(dx,dy)+R"(,"cells":")"+(fog?"5":"l")+R"("})";
            terrain="{"+pos(dx,dy)+R"(,"kind":5,"ore":450,"gems":true})";
        }
        auto input=R"({"frame":0,"tick":0,"maxOrdersPerStep":12,"matchInfo":{"effectiveFrame":0,"revision":1,"typeRules":[],"map":{"name":")"+name+
            R"(","width":120,"height":160}},"rally":[140,140],"exploredTerrain":[)"+rows+
            R"(],"terrain":[)"+terrain+R"(],"buildings":[{"type":"NACNST","id":"Y","category":"building",)"+pos(0,0)+
            R"(}],"units":[{"id":"spotter","category":"infantry","type":"DOG","capabilities":["march"],)"+pos(1,-1)+
            R"(},{"id":"other","category":"infantry","type":"DOG","capabilities":["march"],)"+pos(8,3)+"}]}";
        return ra_arena::detail::parser(input).run();
    }
    void test() const {
        string survey="practice-map.survey";
        for(bool fog:{true,false}) {
            Strategy first;
            first.mapPolicy();
            auto src=view("test",true,fog);
            ra_arena::MatchCache known;
            check(known.apply(src),"bad fixture info");
            first.act(src,known,{0,0,0,1});
            std::ofstream log,stream(survey);
            first.mapReport(log,stream,0);
            stream.close();
            for(int i=0;i<3;++i) {
                auto obs=view(i==1?"unseen":"test",false,false,i==2);
                ra_arena::MatchCache cache;
                check(cache.apply(obs),"bad second map info");
                Strategy next;
                next.mapPolicy(survey);
                auto orders=next.act(obs,cache,{0,0,0,1});
                if(i==0 && !fog) {
                    check(next.mapSurveys==1,"scout should recall the observed vein");
                    check(!orders.empty() && orders.front()=="r:0:march:spotter:"+to_string(x+dx)+":"+to_string(y+dy),
                          "reflected scouting target");
                } else check(!next.mapSurveys,"hidden deposit, unfamiliar map or conflicting terrain leaked");
                check(!next.mapDispatches,"never mine from a previous match");
            }
        }
    }
};
}

int main() {
    for(int a:{82,145,186}) for(auto [dx,dy]:std::vector<std::pair<int,int>>{{13,0},{-13,0},{0,13},{0,-13}})
        Scene{a,a+3,dx,dy}.test();
    std::cout<<"Translated and rotated surveys, fog, identity and terrain mismatch checks passed.\n";
}
