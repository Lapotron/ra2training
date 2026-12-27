#include "strategy.hpp"
#include <iostream>
#include <sstream>
#include <stdexcept>
namespace {
using S=std::string;
using Orders=std::vector<S>;
void expect(bool b,const char* s) {if(!b) {std::cerr<<s<<std::endl;throw std::runtime_error(s);}}
bool sent(const Orders& out, S id) {return std::find(out.begin(),out.end(),id)!=out.end();}
struct Game {
    Strategy bot;
    ra_arena::MatchCache cache;
    int tick=416;
    S last,enemies;
    int composition=0;
    bool escorts=false, radar=true, minerOffered=true;
    S garrison, firstTank;
    S bunkerView, soldiers;
    bool bunkerOffers=false;
    Game() {bot.opening="R604";bot.moneyTeacher=true;bot.traceMoney=true;}
    void policy(int choice) {
        bot.moneyTeacher=false;
        bot.moneyPolicy=true;
        bot.decisionPolicy=true;
        composition=choice;
        escorts=true;
    }
    Orders run(int credits,int miners,int tanks,int power=250,S queue="",int refs=1,int wars=1,
            bool lab=true,int waiting=0,bool owned=false,int plan=1,bool missingBarracks=false) {
        S units, buildings, actions;
        auto append=[](S& dst,S value){if(!dst.empty())dst+=",";dst+=value;};
        auto unit=[&](S type,bool b,S more="") {
            auto& dst=b?buildings:units;
            append(dst,R"({"id":")"+type+std::to_string(dst.size())+R"(","type":")"+type+
                   R"(","x":40,"y":40,"category":")"+(b?"building":"vehicle")+"\""+more+"}");
        };
        for(S type:{"NACNST","NAPOWR"}) unit(type,true);
        if(!bunkerView.empty()) append(buildings,bunkerView);
        if(!soldiers.empty()) append(units,soldiers);
        if(bunkerOffers) {
            append(actions,R"({"kind":"produce","type":"NABNKR","category":"defense","id":"NABNKR"})");
            append(actions,R"({"kind":"produce","type":"E2","category":"infantry","id":"E2"})");
        }
        if(radar) unit("NARADR",true);
        if(!missingBarracks) unit("NAHAND",true);
        if(lab) unit("NATECH",true);
        if(owned) unit("NAINDP",true);
        for(int i=0;i<wars;++i) unit("NAWEAP",true);
        for(int i=0;i<refs;++i) unit("NAREFN",true);
        for(int i=0;i<tanks;++i) unit("HTNK",false,i==0?firstTank:"");
        if(!garrison.empty()) unit(garrison,false,bot.transportPolicy?
                R"(,"capacity":5,"occupants":0,"passengers":[])":"");
        if(bot.transportPolicy)
            append(actions,R"({"kind":"produce","type":"SENGINEER","category":"infantry","id":"SENGINEER"})");
        if(bot.humanCover)
            append(actions,R"({"kind":"produce","type":"DRON","category":"vehicle","id":"DRON"})");
        for(int i=0;i<miners;++i)
            unit("HARV",false,i<waiting?R"(,"mission":"Enter","cargo":12)":R"(,"moving":true)");
        if(refs) append(actions,R"({"kind":"sell","type":"NAREFN","category":"building","id":"spare-dock","unit":"r"})");
        for(S code:{"NAPOWR","NAREFN","NAWEAP","NANRCT","NAINDP","NATECH","HTNK","APOC","HARV","NAHAND","NARADR","HTK","DESO"}) {
            if(code=="NARADR" && radar) continue;
            if(code=="HARV" && !minerOffered) continue;
            if((code=="HTK" || code=="DESO") && !escorts) continue;
            if(code=="DESO" && !radar) continue;
            S lane=code.starts_with("NA")?"building":code=="DESO"?"infantry":"vehicle";
            append(actions,R"({"id":")"+code+R"(","kind":"produce","type":")"+code+R"(","category":")"+lane+"\"}");
        }
        S line=R"({"maxOrdersPerStep":8,"tick":)"+std::to_string(tick++)+
            R"(,"rally":[80,80],"economy":{"credits":)"+std::to_string(credits)+
            R"(,"powerOutput":)"+std::to_string(power)+R"(,"powerDrain":0},"units":[)"+units+
            R"(],"enemies":[)"+enemies+R"(],"buildings":[)"+buildings+
            R"(],"actions":[)"+actions+R"(],"production":[)"+queue+"]}";
        auto view=ra_arena::detail::parser(line).run();
        auto out=bot.act(view,cache,{plan,composition,0,1});
        std::ostringstream log;bot.cashRecord(view,out,log);last=log.str();
        return out;
    }
};
void warmFactory(Game& game) {
    // 32 busy ticks leave precisely 30 when the third tank exits. Neither
    // the high-cash shortcut nor a prior technology hold can qualify here.
    for(int i=0;i<32;++i)
        game.run(2100,4,2,65,R"({"type":"HTNK","category":"vehicle","progress":80})");
}
void industrySavings() {
    Game power;
    warmFactory(power);
    // At 2167, APOC + its reserve fits but a reactor + its reserve does not.
    // A quiet vehicle lane must not erase the reason for saving.
    for(int i=0;i<35;++i)
        expect(power.run(2167,4,3,65).empty(),"save for power instead of optional armor");
    expect(power.run(2299,4,3,65).empty(),"reactor reserve");
    auto reactor=power.run(2300,4,3,65);
    expect(sent(reactor,"NANRCT") && !sent(reactor,"NAINDP"),"reactor at exact reserve");
    Game plant;
    warmFactory(plant);
    expect(plant.run(3499,4,3,200).empty(),"plant reserve");
    expect(sent(plant.run(3500,4,3,200),"NAINDP"),"plant at exact cash and power");
    Game bounded;
    warmFactory(bounded);
    for(int i=0;i<85;++i)
        expect(bounded.run(1600,4,3,200).empty(),"bounded industrial hold");
    expect(sent(bounded.run(1600,4,3,200),"HTNK"),"resume armor on timeout");
    Game forced;
    warmFactory(forced);
    expect(forced.run(2167,4,3,200).empty(),"start save before attack");
    forced.enemies=R"({"type":"MTNK","category":"vehicle","x":44,"y":41,"id":"e1"},)"
                   R"({"type":"MTNK","category":"vehicle","x":45,"y":41,"id":"e2"})";
    auto response=forced.run(3500,4,3,200);
    expect(sent(response,"HTNK") && !sent(response,"NAINDP"),"defend immediately under pressure");
    forced.enemies.clear();
    expect(!sent(forced.run(3500,4,3,200),"NAINDP"),"pressure clears stale work evidence");
}
void learnedOrders() {
    const S jet=R"({"type":"ORCA","category":"aircraft","id":"fly","x":90,"y":40})";
    const S foot=R"({"type":"E1","category":"infantry","id":"a","x":82,"y":41},)"
                 R"({"type":"GGI","category":"infantry","id":"b","x":83,"y":40})";
    Game armor;
    armor.policy(0);
    armor.enemies=foot+","+jet;
    auto opening=[&](Game copy,int choice,int plan=0,int credits=2400) {
        copy.composition=choice;
        return copy.run(credits,2,2,150,"",2,1,false,0,false,plan);
    };
    expect(opening(armor,0)==Orders{"HTNK"},"armor priority");
    expect(opening(armor,1)==Orders{"HTK"},"visible aircraft justify mobile AA");
    expect(opening(armor,2)==Orders{"DESO","HTNK"},"infantry counter plus affordable armor");
    expect(opening(armor,1,1)==Orders{"HARV"},"growth retains vehicle lane");
    Game old=armor;
    old.bot.decisionPolicy=false;
    expect(opening(old,1)==opening(old,0) && opening(old,2)==opening(old,0),"off by default");
    Game blind=armor;
    blind.enemies.clear();
    expect(opening(blind,1)==Orders{"HTNK"} && opening(blind,2)==Orders{"HTNK"},"no speculative escorts");
    Game limited=armor;
    limited.escorts=false;
    expect(opening(limited,1)==Orders{"HTNK"} && opening(limited,2)==Orders{"HTNK"},"require real offers");
    limited=armor;
    limited.garrison="HTK";
    expect(opening(limited,1)==Orders{"HTNK"},"no duplicate mobile flak");
    limited.garrison="DESO";
    expect(opening(limited,2)==Orders{"HTNK"},"no duplicate infantry counter");
    expect(opening(armor,1,0,1699)==Orders{"HTNK"},"do not use tank reserve for flak");
    expect(opening(armor,1,0,1700)==Orders{"HTK"},"flak only at full reserve");
    expect(opening(armor,2,0,1300)==Orders{"HTNK"},"preserve cash for armor");
    Game early=blind;
    early.radar=false;
    early.enemies=foot;
    expect(opening(early,2)==Orders{"HTK"},"early flak against observed infantry before radar");
    expect(opening(early,1)==Orders{"HTNK"},"ground sighting does not trigger AA");
    expect(opening(early,0,2)==Orders{"NARADR","HTNK"},"fund radar plus armor from two busy miners");
    auto third=[](Game copy,int plan,int credits) {
        return copy.run(credits,2,1,150,"",2,1,false,0,false,plan);
    };
    expect(third(blind,0,2600)==Orders{"HTNK"} && third(blind,1,2600)==Orders{"HARV"},
           "growth may choose third truck with first Rhino out");
    expect(third(blind,1,2599)==Orders{"HTNK"} && third(old,1,2600)==Orders{"HTNK"},
           "no early growth without reserve or opt in");
    Game defense=armor;
    defense.enemies+=R"(,{"type":"MTNK","category":"vehicle","id":"t","x":61,"y":40})";
    expect(opening(defense,2)==Orders{"HTNK"} && third(defense,1,3800)==Orders{"HTNK"},
           "nearby ground pressure overrides optional escorts and growth");
    defense.enemies=R"({"type":"ORCA","category":"aircraft","id":"fly","x":45,"y":40})";
    expect(sent(opening(defense,0),"HTK"),"immediate AA remains mandatory");
    Game commitment=armor;
    commitment.composition=1;
    expect(commitment.run(2300,2,2,150,R"({"type":"NATECH","category":"building","progress":50})",2,1,false)==
           Orders{"HTNK"},"protect committed construction money");
    expect(commitment.run(4000,2,2,150,R"({"type":"HTNK","category":"vehicle","progress":60})",2,1,false).empty(),
           "respect busy vehicle lane");
    expect(commitment.run(2400,0,2)==Orders{"HARV"},"replacement before optional escort");
    Game patrol=armor;
    patrol.composition=1;
    expect(patrol.run(2500,2,2,150,"",2,1,false,0,false,0)==Orders{"HTK"},"first escort");
    patrol.enemies.clear();
    expect(patrol.run(2500,2,2,150,"",2,1,false,0,false,0)==Orders{"HTNK"},"no repeat when order pending");
    patrol.tick+=80;
    expect(patrol.run(2500,2,2,150,"",2,1,false,0,false,0)==Orders{"HTNK"},"stale sightings expire");
    Game industry;
    industry.policy(1);
    industry.enemies=jet;
    warmFactory(industry);
    expect(industry.run(3499,4,3,200,"",1,1,true,0,false,2).empty(),"do not consume plant reserve");
}
void fieldBudget() {
    Game field;
    field.policy(0);
    field.radar=false;
    auto play=[](Game& game,int credits,int miners,int tanks,int plan=2,S queue="") {
        return game.run(credits,miners,tanks,15,queue,2,1,false,0,false,plan);
    };
    Game baseline=field;
    expect(!baseline.bot.fieldBudgetPolicy && play(baseline,1700,2,2)==Orders{"HARV"},
           "legacy growth at the observed two-tank budget");
    field.bot.fieldBudgetPolicy=true;
    Game opening=field;
    expect(play(opening,1700,2,2)==Orders{"HTNK"},"protect third tank on tech intent");
    expect(play(opening,1800,2,3,1)==Orders{"HTNK"},"protect fourth tank on growth intent");
    expect(play(opening,1900,2,4)==Orders{"HARV"},"resume third miner with four sound tanks");
    expect(!sent(play(opening,1900,2,4),"HARV"),"no repeated miner request");
    Game active=field;
    expect(play(active,2000,2,5,0)==Orders{"HARV"},"armor plan still needs sustained income");
    expect(play(active,1500,3,5)==Orders{"HTNK"},"avoid stalling for speculative power");
    expect(play(active,1800,3,5)==Orders{"NAPOWR","HTNK"},"parallel grid and tank at full reserve");
    Game damage=field;
    damage.firstTank=R"(,"health":44)";
    expect(play(damage,1900,2,4)==Orders{"HTNK"},"do not count a crippled tank");
    damage.firstTank=R"(,"parasite":true)";
    expect(play(damage,1900,2,4)==Orders{"HTNK"},"do not count an infested tank");
    Game raid=field;
    raid.enemies=R"({"type":"ORCA","category":"aircraft","id":"fly","x":45,"y":40})";
    expect(sent(play(raid,2000,2,2),"HTK"),"immediate anti-air takes precedence");
    expect(play(raid,2000,0,2)==Orders{"HARV"},"zero miners still overrides defense");
    Game jobs=field;
    expect(play(jobs,1800,1,2)==Orders{"HARV"},"do not neglect the second miner");
    expect(play(jobs,1800,2,3,2,R"({"type":"HTNK","category":"vehicle","progress":70})").empty(),
           "reserve the lane while a tank is in production");
    expect(play(jobs,100,2,3).empty(),"no unfunded tank");
    Game loss=field;
    play(loss,100,3,7,0);
    expect(play(loss,4000,3,4)==Orders{"HTNK"},"rebuild after armor loss away from base");
    expect(play(loss,4000,3,5,1)==Orders{"HTNK"},"hold off fourth miner during recovery");
    loss.tick+=48;
    expect(play(loss,4000,3,5)==Orders{"NAPOWR","HTNK"},"bounded recovery");
    expect(play(loss,2500,3,6,1)==Orders{"HTNK"},"fourth miner needs a full replacement reserve");
    expect(play(loss,2600,3,6,1)==Orders{"HARV"},"reinvest after squad recovery");
}
void bunkerScreen() {
    Game opening;
    opening.policy(0);
    opening.bot.humanTech=opening.bot.humanCover=true;
    opening.bunkerOffers=true;
    auto play=[](Game& g,int credits=1100,int miners=3,S queue=""){
        return g.run(credits,miners,0,165,queue,1,1,false);
    };
    Game old=opening;
    expect(play(old)==Orders{"DRON"},"cover unchanged despite available bunker");
    opening.bot.humanBunker=true;
    Game thin=opening;
    expect(play(thin,1099)==Orders{"DRON"},"require cash for all five plus reserve");
    Game scarce=opening;
    expect(play(scarce,2100,2)==Orders{"HARV"},"third miner before bunker");
    Game blocked=opening;
    expect(!sent(play(blocked,1300,3,R"({"type":"DOG","category":"infantry","progress":50})"),
                 "NABNKR"),"do not strand a bunker when recruitment is blocked");
    Game active=opening;
    expect(play(active)==Orders{"NABNKR","E2"},"price-matched bunker and first conscript");
    expect(play(active,600).empty(),"do not repeat orders during feedback");
    const S building=R"({"id":"b1","type":"NABNKR","category":"building","x":42,"y":42)";
    active.bunkerView=building+R"(,"occupants":0,"capacity":5})";
    for(int i=1;i<=5;++i) {
        active.tick+=6;
        auto q=play(active,600);
        expect(!sent(q,"NABNKR") && sent(q,"E2")==bool(i<5),"one bunker and at most five conscripts");
    }
    active.bunkerView=building+R"(,"occupants":3,"capacity":5})";
    expect(active.run(1775,3,0,65)==Orders{"APOC"},"staffed cover preserves first heavy tank");
    active.bunkerView.clear();
    expect(!sent(play(active),"NABNKR"),"no replacement bunker after loss");
    Game post=opening;
    post.bunkerOffers=false;
    post.bunkerView=building+R"(,"occupants":2,"capacity":5})";
    auto foot=[](S id,S type,S extra=""){
        return R"({"id":")"+id+R"(","category":"infantry","type":")"+type+
            R"(","x":41,"y":41,"capabilities":["garrison"])"+extra+"}";
    };
    post.soldiers=foot("u1","SENGINEER")+","+foot("u2","E2")+","+foot("u3","E2")+","+foot("u4","E2");
    auto sends=[](Orders out) {
        Orders g;
        for(auto& id:out) if(id.find(":garrison:")!=S::npos) g.push_back(id);
        return g;
    };
    Game fresh=post;
    expect(sends(play(fresh,0))==Orders{"r:416:garrison:u2:b1","r:416:garrison:u3:b1"},
           "only two local conscripts, never an engineer");
    expect(sends(play(fresh,0)).empty(),"entry retry cooldown");
    int retries=0;
    for(int i=0;i<128;++i) retries+=int(sends(play(fresh,0)).size());
    expect(retries==8,"bound unproductive garrison attempts at ten");
    fresh.bunkerView=building+R"(,"occupants":3,"capacity":5})";
    expect(sends(play(fresh,0)).size()==2,"new residents restore two orders");
    fresh.bunkerView=building+R"(,"occupants":5,"capacity":5})";
    expect(sends(play(fresh,0)).empty(),"never order into a full bunker");
    Game moving=post;
    moving.bunkerView=building+R"(,"occupants":3,"capacity":5})";
    moving.soldiers+=","+foot("u5","E2",R"(,"mission":"Capture","moving":true,"destinationX":42,"destinationY":42)");
    Game arriving=moving;
    arriving.soldiers+=","+foot("u6","E2",R"(,"mission":"Move","moving":true,"destinationX":42,"destinationY":42)");
    expect(sends(play(arriving,0)).empty(),"do not overfill while two conscripts are approaching");
    expect(sends(play(moving,0))==Orders{"r:416:garrison:u2:b1"},"account for conscripts en route");
    for(S extra:{R"(,"occupants":5,"capacity":5})",R"(,"occupants":0,"capacity":5,"health":25})",
                R"(,"underConstruction":true})","}"}) {
        Game unsafe=post;
        unsafe.bunkerView=building+extra;
        expect(sends(play(unsafe,0)).empty(),"require healthy bunker and public free capacity");
    }
    post.bot.humanCover=false;
    expect(sends(play(post,0)).empty(),"requires human cover");
}
void thirdMiner() {
    Game early;
    early.policy(2);
    early.radar=false;
    early.enemies=R"({"type":"E1","category":"infantry","id":"a","x":82,"y":41},)"
                  R"({"type":"GGI","category":"infantry","id":"b","x":83,"y":40})";
    auto play=[](Game& g,int credits,int plan=2,S queue="",int waiting=0) {
        return g.run(credits,2,2,15,queue,2,1,false,waiting,false,plan);
    };
    Game copy=early;
    expect(play(copy,1700)==Orders{"HARV"},"tech funds third miner before optional flak");
    expect(!sent(play(copy,1700),"HARV"),"no duplicate miner after request");
    copy=early;
    expect(play(copy,1700,0)==Orders{"HTK"},"armor choice retains escort option");
    copy=early;
    copy.bot.decisionPolicy=false;
    expect(play(copy,1700)==Orders{"HTNK"},"default tech path unchanged");
    copy=early;
    expect(play(copy,2699)==Orders{"HARV"},"power must leave 700 free after miner");
    copy=early;
    expect(play(copy,2700)==Orders{"HARV","NAPOWR"},"power before radar with budget for both");
    const S pending=R"({"type":"HARV","category":"vehicle","progress":50})";
    copy=early;
    expect(play(copy,2000,2,pending)==Orders{"NAPOWR"},"count existing miner commitment once");
    expect(play(copy,2000,2,pending).empty(),"no power retry spam");
    copy=early;
    expect(play(copy,1500)==Orders{"HTNK"},"no income evidence to justify waiting");
    play(early,300);
    for(int plan:{1,2}) {
        copy=early;
        expect(play(copy,1300,plan).empty(),"hold with real income at lower bound");
        for(int i=0;i<28;++i)
            expect(play(copy,1300,0).empty(),"brief commitment survives new policy samples");
        expect(play(copy,1699,0,"",1).empty(),"wait for actual deposit while docking");
        expect(play(copy,1700,0)==Orders{"HARV"},"pay in full after the observed deposit");
    }
    copy=early;
    for(int i=0;i<36;++i) expect(play(copy,1600).empty(),"short near-cash hold");
    for(int i=0;i<8;++i) expect(play(copy,1600)==Orders{"HTNK"},"timeout and cooldown resume armor");
    copy=early;
    expect(play(copy,1299)==Orders{"HTNK"},"do not wait across a large cash deficit");
    copy=early;
    copy.minerOffered=false;
    expect(play(copy,1500)==Orders{"HTNK"},"do not wait without a legal miner offer");
    copy=early;
    expect(play(copy,1500).empty(),"begin planned wait");
    copy.enemies=R"({"type":"MTNK","category":"vehicle","x":45,"y":40,"id":"tank"})";
    expect(play(copy,1500)==Orders{"HTNK"},"cancel commitment on raid");
    copy.enemies.clear();
    expect(play(copy,1500)==Orders{"HTNK"},"do not immediately rearm interrupted hold");
}
}
int main(){
    industrySavings();
    learnedOrders();
    thirdMiner();
    fieldBudget();
    bunkerScreen();
    Game normal;
    auto first=normal.run(4500,1,0,50,"",1,1,false);
    expect(sent(first,"NAREFN") && sent(first,"HTNK") && !sent(first,"HARV"),"truck included with second refinery");
    expect(Game().run(120,4,4).empty(),"do not open debt at low cash");
    auto debt=Game().run(3900,4,4,220,R"({"type":"HTNK","category":"vehicle","progress":40,"queued":1})");
    expect(!sent(debt,"NAINDP") && !sent(debt,"NAWEAP"),"account for unfinished queue");
    auto scarce=Game().run(2050,3,4,200,"",2,1,false);
    expect(!sent(scarce,"NATECH") && !sent(scarce,"NAWEAP"),"hold reserve before lab");
    Game factory;
    expect(sent(factory.run(5700,5,5),"NAINDP"),"plant available on a sustained economy");
    expect(!sent(factory.run(5700,5,5,250,"",1,1,true,0,true),"NAINDP"),"no duplicate plant");
    expect(sent(Game().run(5700,5,5,140),"NANRCT"),"cover the extra power before industry");
    Game late; late.tick=2700;
    expect(!sent(late.run(5700,5,5),"NAINDP"),"avoid plant too close to draw");
    Game dock;
    for(int i=0;i<5;++i) {
        auto q=dock.run(4300,5,5,180,"",1,1,false,2);
        expect(sent(q,"NAREFN")==bool(i==4),"wait for sustained dock contention");
    }
    Game spare;
    for(int i=0;i<64;++i) {
        auto q=spare.run(5100,5,5,250,R"({"type":"HTNK","category":"vehicle","progress":85})",2,1,true,0,true);
        expect(sent(q,"NAWEAP")==bool(i==59),"extra factory needs sustained production and cooldown");
    }
    Game policy;policy.bot.moneyTeacher=false;policy.bot.moneyPolicy=true;
    expect(sent(policy.run(2450,2,2,150,"",2,1,false,0,false,1),"HARV"),"growth choice");
    expect(sent(policy.run(2450,2,2,150,"",2,1,false,0,false,0),"HTNK"),"armor choice");
    Game lost;
    for(int i=0;i<13;++i) {
        auto q=lost.run(569,0,2,150,"",2,1,false,0,false,1,true);
        expect(sent(q,"spare-dock")==bool(i==12) && !sent(q,"NAHAND"),"mobilize spare dock before barracks");
    }
    expect(lost.run(1569,0,2,150,"",1,1,false,0,false,1,true)==Orders{"HARV"},"replacement first");
    expect(Game().run(1350,3,4,180,"",1,1,false).empty(),"temporarily save for lab");
    Game coached;
    coached.policy(0);
    coached.bot.humanTech=true;
    coached.radar=false;
    auto start=coached.run(4600,1,0,65,"",1,1,false);
    expect(sent(start,"HARV") && sent(start,"NAPOWR") && !sent(start,"NAREFN"),"paid miner and power");
    coached.tick+=40;
    auto expand=coached.run(3100,2,0,215,"",1,1,false);
    expect(sent(expand,"HARV") && sent(expand,"NARADR"),"second paid miner and radar");
    coached.radar=true;
    expect(sent(coached.run(2200,3,0,165,"",1,1,false),"NATECH"),"uncontested early lab");
    expect(sent(coached.run(2000,3,0,65),"APOC"),"first heavy tank");
    coached.enemies=R"({"id":"a","type":"HTNK","category":"vehicle","x":45,"y":40,"health":100})";
    expect(sent(coached.run(2200,3,0,165,"",1,1,false),"HTNK"),"early rush interrupts tech");
    coached.enemies.clear();
    expect(sent(coached.run(2200,3,0,165,"",1,1,false),"HTNK"),"do not restart failed opening");
    Game cover;
    cover.policy(0);
    cover.bot.humanTech=cover.bot.humanCover=true;
    expect(sent(cover.run(1100,3,0,165,"",1,1,false),"DRON"),"cheap first defender while saving");
    cover.garrison="DRON";
    expect(sent(cover.run(600,3,0,165,"",1,1,false),"DRON"),"second defender");
    expect(cover.run(2100,3,0,165,"",1,1,false)==Orders{"NATECH"},"lab instead of a third drone");
    expect(cover.run(1775,3,0,65)==Orders{"APOC"},"commit heavy unit with escort");
    Game raid;
    raid.policy(1);
    raid.bot.transportPolicy=true;
    raid.garrison="HTK";
    auto play=[&](int cash) {return raid.run(cash,4,4,250,"",1,1,true,0,true,0);};
    expect(!sent(play(4800),"SENGINEER"),"transport needs a visible objective");
    raid.enemies=R"({"id":"y","category":"building","x":67,"y":42,"type":"GACNST"})";
    expect(!sent(play(1800),"SENGINEER"),"no speculative spending near the reserve");
    expect(sent(play(4800),"SENGINEER"),"recruit for a safe existing transport");
    expect(!sent(play(4800),"SENGINEER"),"recruitment cooldown");
    std::cout<<"Budget and industry checks passed\n";
}
