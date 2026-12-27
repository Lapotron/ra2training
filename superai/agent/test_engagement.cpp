#include "strategy.hpp"
#include <iostream>
#include <stdexcept>

namespace {
using S=std::string;
using B=std::vector<S>;
void expect(bool b, const char* why) {
    if(!b) {std::cerr<<why<<std::endl; throw std::runtime_error(why);}
}
S object(S id,S type,S category,int x,S extra="") {
    return R"({"id":")"+id+R"(","type":")"+type+R"(","category":")"+category+
           R"(","y":40,"x":)"+std::to_string(x)+extra+"}";
}
const S yard=object("yard","NACNST","building",40);
const S dog=object("u","DOG","infantry",42,R"(,"capabilities":["march","stop"])");
const S rhino=object("u","HTNK","vehicle",42,R"(,"capabilities":["march","stop"])");
const S jet=object("e","JUMPJET","infantry",45);
const S helo=object("e","SHAD","vehicle",45);
const S ground=object("e","E1","infantry",45);
const S base=object("e","GAWEAP","building",45);
const S attack=R"({"kind":"attack","unit":"u","target":"e","id":"hit"})";
B play(S u,S e,S orders=attack,bool squad=false,bool cover=false) {
    Strategy bot;
    ra_arena::MatchCache cache;
    bot.targetRules=true;
    bot.squads=squad;
    bot.humanTech=bot.humanCover=cover;
    bot.opening="R431";
    auto row=R"({"tick":0,"rally":[80,80],"exploredTerrain":[],"maxOrdersPerStep":8,"buildings":[)"+
        yard+R"(],"units":[)"+u+R"(],"enemies":[)"+e+R"(],"actions":[)"+orders+"]}";
    auto v=ra_arena::detail::parser(row).run();
    return bot.act(v,cache,{0,0,0,1});
}
bool sends(B batch,S action) {return std::find(batch.begin(),batch.end(),action)!=batch.end();}
}
int main(){
    using namespace ra_arena::request;
    expect(play(dog,ground)==B{"hit"},"dog still bites hostile infantry");
    for(auto enemy:{jet,helo,base,object("e","BRUTE","infantry",45),object("e","HTNK","vehicle",45)}) {
        auto q=play(dog,enemy);
        expect(!sends(q,"hit") && !sends(q,march(0,"u",45,40)) &&
              !sends(q,attack_march(0,"u",45,40)),"dog neither bites nor chases invalid contacts");
    }
    for(auto enemy:{jet,helo,object("e","ORCA","aircraft",45),object("e","DISK","vehicle",45)}) {
        auto q=play(rhino,enemy);
        expect(!sends(q,"hit") && !sends(q,march(0,"u",45,40)),"ground tank ignores flyer");
        expect(play(object("u","HTK","vehicle",42),enemy)==B{"hit"},"flak track defends");
        expect(play(object("u","APOC","vehicle",42),enemy,attack,true)==B{"hit"},"Apocalypse covers group");
    }
    expect(play(object("u","GGI","infantry",42),jet).empty(),"mobile GGI cannot shoot air");
    expect(play(object("u","GGI","infantry",42,R"(,"deployed":true)"),jet)==B{"hit"},"deployed GGI");
    expect(play(object("u","NAFLAK","building",42),ground).empty(),"AA emplacement cannot attack infantry");
    expect(play(object("u","MIND","vehicle",42),base).empty(),"no mind control of normal factories");
    expect(play(rhino,base)==B{"hit"},"ground target retained");
    expect(play(rhino,object("e","SCHP","vehicle",45,R"(,"deployed":true)"))==B{"hit"},"deployed siege helicopter");
    S chasing=object("u","HTNK","vehicle",42,R"(,"capabilities":["march","stop"],"moving":true,"target":"e")");
    expect(play(chasing,helo)==B{stop(0,"u")},"break impossible pursuit");
    auto mixed=play(rhino,helo+","+object("g","MTNK","vehicle",47),attack+
        R"(,{"kind":"attack","unit":"u","target":"g","id":"ground"})");
    expect(mixed==B{"ground"},"nearer flyer does not mask eligible ground enemy");
    S screen=object("u","DRON","vehicle",42)+","+object("v","DRON","vehicle",41);
    S column=object("e","HTNK","vehicle",44)+","+object("f","HTNK","vehicle",45);
    S offers=attack+R"(,{"kind":"attack","unit":"u","target":"f","id":"uf"},
        {"kind":"attack","unit":"v","target":"e","id":"ve"},
        {"kind":"attack","unit":"v","target":"f","id":"vf"})";
    expect(play(screen,column,offers,false,true)==B{"hit","vf"},"screen assigns distinct tanks");
    expect(!sends(play(screen,base,attack,false,true),"hit"),"screen never attacks buildings");
    expect(!sends(play(screen,jet,attack,false,true),"hit"),"screen never attacks flyers");
    std::cout<<"Unit engagement checks passed\n";
}
