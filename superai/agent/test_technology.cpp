#define ICE_ECONOMY
#include "strategy_v2.hpp"
#include <iostream>
using namespace std;
struct Game {
    Strategy p;
    ra_arena::MatchCache cache;
    array<int,4> a{};
    array<float,24> legal{};
    array<float,64> x{};
    Game() {p.opening="R595";}
    vector<string> run(int tick,int miners,int tanks,int credits,int power,bool radar,bool lab,int refs=2,string extra="",string enemy="") {
        string state=R"({"rally":[100,100],"maxOrdersPerStep":20,"tick":)"+to_string(tick)+
            R"(,"economy":{"credits":)"+to_string(credits)+R"(,"powerOutput":)"+to_string(power)+
            R"(},"units":[)";
        for(int i=0;i<miners+tanks;i++) {
            if(i)state+=',';
            state+=string(R"({"x":40,"y":80,"category":"vehicle","type":")")+(i<miners?"HARV":"HTNK")+"\"}";
        }
        state+="],\"enemies\":["+enemy+R"(],"buildings":[{"type":"NACNST","x":39,"y":82})";
        vector<string> types{"NAPOWR","NAHAND","NAWEAP"};
        for(int i=0;i<refs;i++)types.push_back("NAREFN");
        if(radar) types.push_back("NARADR");
        if(lab) types.push_back("NATECH");
        for(auto& t: types) state+=R"(,{"category":"building","type":")"+t+"\"}";
        state+=R"(],"actions":[)";
        for(string t:{"NAPOWR","NAREFN","NAWEAP","NARADR","NATECH","NANRCT","HTNK","HARV","APOC","NAIRON","NAMISL","NAINDP","ZEP"}) {
            if(state.back()!='[')state+=',';
            state+=R"({"kind":"produce","type":")"+t+R"(","id":")"+t+R"(","category":")"+
                    (t.starts_with("NA")?"building":"vehicle")+"\"}";
        }
        state+=extra+"]}";
        auto view=ra_arena::detail::parser(state).run();
        p.prepare(view,cache,x,legal,a);
        for(int i=0;i<4;i++) if(!legal[array<int,4>{0,8,16,19}[i]+a[i]]) throw runtime_error("Illegal teacher");
        return p.act(view,cache,a);
    }
};
void check(bool condition,const char* reason) {if(!condition) throw runtime_error(reason);}
int main() {
    Game g;
    g.run(500,4,3,1400,100,false,false);
    check(g.legal[5] && g.legal[0],"Radar and reserve");
    g.run(608,4,3,1400,100,false,false);
    check(g.legal[5] && !g.legal[0],"End indefinite postponement");
    g.run(704,4,4,1500,50,true,false);
    check(g.legal[1] && !g.legal[6],"Prepare power for lab");
    g.run(760,4,4,1500,150,true,false);
    check(g.legal[6] && g.legal[0],"Lab opportunity");
    g.run(832,5,4,1600,50,true,true);
    check(g.legal[7] && g.legal[12],"Reactor and APOC");
    g.run(880,1,3,900,50,true,true);
    check(g.legal[9] && !g.legal[10] && !g.legal[7],"Replace a lost miner first");
    string sales=R"(,{"kind":"sell","id":"lab","unit":"u3","type":"NATECH"},{"kind":"sell","id":"lastFactory","unit":"u4","type":"NAWEAP"})";
    auto includes=[](const vector<string>& orders,string id) {
        return find(orders.begin(),orders.end(),id)!=orders.end();
    };
    auto first=g.run(920,2,3,10,-40,true,true,0,sales);
    check(g.a[0]==2 && g.a[1]==0 && !includes(first,"lab"),"Restore lost refinery before low power");
    auto rescue=g.run(950,2,3,0,-40,true,true,0,sales);
    check(includes(rescue,"lab") && !includes(rescue,"lastFactory"),"Prefer selling lab to removing core");
    auto next=g.run(951,2,3,0,-40,true,true,0,sales);
    check(!includes(next,"lab"),"Give refunds time");
    auto cancel=g.run(1020,0,3,0,-40,true,true,1,sales+R"(,{"kind":"cancel","id":"refund","type":"APOC","category":"vehicle"})");
    check(includes(cancel,"refund") && !includes(cancel,"lab"),"Cancel optional spending before sale");
    g.run(1030,0,3,500,0,true,true,1,sales);
    check(g.a[1]==1 && g.a[0]==0,"Prioritize last missing miner");
    Game siege;
    auto curtain=siege.run(1100,5,4,2300,1800,true,true);
    check(includes(curtain,"NAIRON") && !includes(curtain,"ZEP"),"Protect tanks before industry and scout before air attack");
    string yard=R"({"id":"e1","category":"building","x":160,"y":120,"type":"GACNST"})";
    auto rich=siege.run(1190,5,4,5400,1800,true,true,2,"",yard);
    check(includes(rich,"NAMISL") && includes(rich,"ZEP"),"Long-range siege");
    auto another=siege.run(1200,5,4,5400,1800,true,true,2,"",yard);
    check(!includes(another,"ZEP"),"Do not chain expensive airship orders");
    Game antiair;
    auto defended=antiair.run(1100,5,4,2300,1800,true,true,2,"",
        yard+R"(,{"id":"e2","category":"building","x":162,"y":120,"type":"NASAM"})");
    check(!includes(defended,"ZEP"),"Avoid attacking anti-air with lone Kirov");
    cout<<"Economy and technology tests passed\n";
}
