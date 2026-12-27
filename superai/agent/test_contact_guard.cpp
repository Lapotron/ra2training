// Offline public observation tests. No match or private engine state.
#include "strategy.hpp"
#include <iostream>
#include <stdexcept>

namespace {
using Batch=std::vector<std::string>;
using std::string;
void check(bool ok,const char* what) {
    if (!ok) throw std::runtime_error(what);
}
string unit(string id,string type,int x,string extra="",string cat="vehicle") {
    return R"({"id":")"+id+R"(","type":")"+type+R"(","category":")"+cat+
           R"(","x":)"+std::to_string(x)+R"(,"y":60)"+extra+"}";
}
string fire(string id,string actor,string target="m",string kind="force_attack") {
    return R"({"id":")"+id+R"(","kind":")"+kind+R"(","unit":")"+actor+
           R"(","target":")"+target+R"("})";
}
struct Scene {
    Strategy player;
    ra_arena::MatchCache cache;
    int tick=0;
    Scene(){player.contactGuard=true;}
    Batch step(string own,string enemies,string actions,int cap=8,string allies="") {
        string text=R"({"tick":)"+std::to_string(tick++)+R"(,"maxOrdersPerStep":)"+
            std::to_string(cap)+R"(,"rally":[70,60],"economy":{"credits":3000},)"
            R"("buildings":[{"id":"yard","type":"NACNST","category":"building","x":40,"y":60}],)"
            R"("units":[)"+own+R"(],"enemies":[)"+enemies+R"(],"allies":[)"+allies+
            R"(],"actions":[)"+actions+"]}";
        auto view=ra_arena::detail::parser(text).run();
        auto result=player.act(view,cache,{0,0,0,1});
        check(int(result.size())<=cap,"order limit");
        return result;
    }
};

const string mirage=unit("m","MGTK",45);
const string tank=unit("r","HTNK",40);
const string candidate=fire("hit","r");
const string recovery=R"({"kind":"produce","id":"power","type":"NAPOWR","category":"building"})";

void visible_only() {
    Scene scene;
    scene.player.contactGuard=false;
    check(scene.step(tank,mirage,candidate).empty(),"opt-in only");
    scene.player.contactGuard=true;
    check(scene.step(tank,mirage,candidate)==Batch{"hit"},"visible target");
    check(scene.step(tank,"",candidate).empty(),"lost contact");
    check(scene.step(tank,unit("m","MTNK",45),candidate).empty(),"alias reused");
    check(scene.step(tank,mirage,"").empty(),"no offer");
    check(scene.step(tank,mirage,R"({"kind":"force_attack","unit":"r","x":45,"y":60,"id":"cell"})").empty(),
          "do not fire at terrain");
    check(scene.step(tank,mirage,fire("bad","r","yard")).empty(),"friendly target");
    check(scene.step(tank,mirage,candidate,8,unit("ally","HTNK",45)).empty(),"ally on target cell");
    check(scene.step(tank,unit("m","MGTK",48),candidate).empty(),"no long chase");
    check(scene.step(unit("r","HTNK",40,R"(,"health":25)"),mirage,candidate).empty(),"fragile tank");
    check(scene.step(unit("r","DOG",42,"","infantry"),mirage,candidate).empty(),"no dog vs armor");
    check(scene.step(unit("r","HARV",42),mirage,candidate).empty(),"keep mining");
}

void object_offer_coordinates() {
    Scene scene;
    // NativeView.Filter gives both cell and object attacks the public kind
    // force_attack. Only the latter includes the projected enemy alias.
    const string cell=R"({"id":"a0_0","kind":"force_attack","unit":"r","x":45,"y":60})";
    const string object=R"({"id":"a0_1","kind":"force_attack","unit":"r","x":45,"y":60,"target":"m"})";
    check(scene.step(tank,mirage,cell+","+object)==Batch{"a0_1"},"choose only the exact object ID");
    check(scene.step(tank,mirage,cell).empty(),"cell without an alias");
    check(scene.step(tank,unit("new","MGTK",45),object).empty(),"same cell, different alias");
    check(scene.step(tank,unit("m","MGTK",46),object).empty(),"stale X after movement");
    const string wrongY=R"({"id":"other","kind":"force_attack","unit":"r","x":45,"y":61,"target":"m"})";
    check(scene.step(tank,mirage,wrongY).empty(),"mismatched Y");
    const string partial=R"({"id":"partial","kind":"force_attack","unit":"r","y":60,"target":"m"})";
    check(scene.step(tank,mirage,partial).empty(),"partial coordinates");
    check(scene.step(tank,"",object).empty(),"no remaining contact");
    check(scene.step(tank,mirage,object,8,unit("friend","MTNK",45)).empty(),"friendly in the cell");
    const string updated=R"({"id":"a8_1","kind":"force_attack","unit":"r","x":46,"y":60,"target":"m"})";
    check(scene.step(tank,unit("m","MGTK",46),object+","+updated)==Batch{"a8_1"},"fresh coordinates");
}

void reserve_and_focus() {
    Scene scene;
    string guns=tank+","+unit("a","APOC",41)+","+unit("b","HTNK",42);
    string hits=candidate+","+fire("a-hit","a")+","+fire("b-hit","b");
    check(scene.step(guns,mirage,hits+","+recovery)==Batch{"a-hit","b-hit","power"},"focus and reserve");
    check(scene.step(guns,mirage,hits+","+recovery,4)==Batch{"a-hit","power"},"leave three slots");
    check(scene.step(guns,mirage,hits+","+recovery,3)==Batch{"power"},"base priority");
    auto normal=fire("normal","r","m","attack");
    check(scene.step(tank,mirage,candidate+","+normal)==Batch{"normal"},"prefer normal order");
    auto aiming=unit("a","APOC",41,R"(,"target":"m","canFireAtTarget":true)");
    check(scene.step(aiming+","+tank,mirage,hits)==Batch{"hit"},"no reset for firing Apocalypse");
    string low=unit("m","MGTK",45,R"(,"health":20)");
    check(scene.step(aiming+","+tank,low,hits).empty(),"do not overkill");
    string pair=unit("x","HTNK",65)+","+unit("miner","HARV",66)+","+tank;
    check(scene.step(pair,mirage+","+unit("z","MGTK",61),candidate+","+fire("protect","x","z"))==
          Batch{"protect"},"defend miners");
    check(scene.step(unit("r","SUB",42,"","naval"),unit("m","BSUB",45,"","naval"),candidate)==
          Batch{"hit"},"revealed submarine");
    check(scene.step(unit("r","DOG",43,"","infantry"),unit("m","SPY",45,"","infantry"),candidate)==
          Batch{"hit"},"exposed spy");
}
}
int main() {
    try {
        visible_only();
        object_offer_coordinates();
        reserve_and_focus();
        std::cout<<"Contact guard passed\n";
    } catch(const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
