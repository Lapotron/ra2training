#pragma once

#include "ra_arena_bot.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <map>
#include <set>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

// Each instance belongs to one seat for one match. The policy changes priorities,
// while this controller keeps the economy and per-unit orders running between decisions.
struct Strategy {
    // Optional curriculum policy, supplied by the opening optimizer.
    std::string opening;
    std::string distant;
    int splitDistance=0;
    // Three opposing factions, two approach lengths. No scenario identifiers.
    std::array<std::string,6> variants{};
    int context=-1;
    std::array<int,4> effective{}; // Whether each selected action contributed an order.
    bool adaptive() const {return !variants.front().empty();}
private:
    using V = ra_arena::Value;
    using S = std::string_view;
    using Intent = std::array<int,4>;
    using Cache = ra_arena::MatchCache;
    struct Point {
        int x = -1, y = -1;
        bool valid() const { return x >= 0 && y >= 0 && x < 512 && y < 512; }
        bool operator==(const Point&) const = default;
    };
    static int num(const V& v, int fallback=0) { return static_cast<int>(v.integer(fallback)); }
    static Point pos(const V& u) { return {num(u["x"],-1),num(u["y"],-1)}; }
    static int d2(Point a, Point b) {
        int x = a.x-b.x, y = a.y-b.y;
        return x*x+y*y;
    }
    static int dist(Point a, Point b) { return static_cast<int>(std::sqrt(d2(a,b))); }
    static Point approach(Point a, Point b, int amount) {
        int len = std::max(1,dist(a,b));
        if (len <= amount) return b;
        return {a.x+(b.x-a.x)*amount/len, a.y+(b.y-a.y)*amount/len};
    }
    static bool oneof(S s, std::initializer_list<S> options) {
        return std::find(options.begin(),options.end(),s) != options.end();
    }
    static bool miner(S t) { return oneof(t,{"HARV","CMIN","SMIN"}); }
    static bool yard(S t) { return oneof(t,{"NACNST","GACNST","YACNST"}); }
    static bool barracks(S t) { return oneof(t,{"NAHAND","GAPILE","YABRCK"}); }
    static bool factory(S t) { return oneof(t,{"NAWEAP","GAWEAP","YAWEAP"}); }
    static bool refinery(S t) { return oneof(t,{"NAREFN","GAREFN","YAREFN"}); }
    static bool mcv(S t) { return oneof(t,{"SMCV","AMCV","PCV"}); }
    static bool scout(S t) { return oneof(t,{"DOG","ADOG"}); }
    static bool engineer(S t) { return oneof(t,{"ENGINEER","SENGINEER","YENGINEER"}); }
    static bool antiAir(S t) { return oneof(t,{"HTK","FLAKT","FV","GGI","YTNK","BFRT"}); }
    static bool air(S t) { return oneof(t,{"ZEP","ORCA","BEAG","DISK","JUMPJET","SCHP","HIND","ASW","BPLN"}); }
    static bool armor(S t) { return oneof(t,{"HTNK","MTNK","LTNK","APOC","MGTK","SREF","MIND","DISK","ZEP","V3"}); }
    static bool armedDefense(S t) {
        return oneof(t,{"NALASR","TESLA","GAPILL","ATESLA","GTGCAN","YAGGUN","YAPSYT","YABNKR","NAFLAK","NASAM"});
    }
    static bool valuable(S t) {
        return yard(t) || factory(t) || oneof(t,{"NAMISL","GAWEAT","YAPPET","NAIRON","YAGNTC","NATECH","GATECH","YATECH"});
    }
    static bool capable(const V& u, S kind) {
        for (const auto& c : u["capabilities"].array()) if (c.string()==kind) return true;
        return false;
    }
    struct Unit {
        const V* raw;
        S id,type,category;
        Point p;
        int hp;
        explicit Unit(const V& u) : raw(&u),id(u["id"].string()),type(u["type"].string()),
            category(u["category"].string()),p(pos(u)),hp(num(u["health"],100)) {}
        bool building() const { return category=="building"; }
        bool aerial() const { return air(type) || category=="aircraft"; }
        bool fighter() const { return !building() && !miner(type) && !mcv(type) && !engineer(type) && type!="SPY"; }
    };
    struct Faction {
        S power, barracks, refinery, factory, radar, lab, tank, miner, dog, basic, aa, flak, pill, sam, special;
    };
    static constexpr Faction soviet{"NAPOWR","NAHAND","NAREFN","NAWEAP","NARADR","NATECH","HTNK","HARV","DOG","E2","HTK","FLAKT","NALASR","NAFLAK","NAMISL"};
    static constexpr Faction allied{"GAPOWR","GAPILE","GAREFN","GAWEAP","GAAIRC","GATECH","MTNK","CMIN","ADOG","E1","FV","GGI","GAPILL","NASAM","GAWEAT"};
    static constexpr Faction yuri{"YAPOWR","YABRCK","YAREFN","YAWEAP","NAPSIS","YATECH","LTNK","SMIN","","INIT","YTNK","INIT","YAGGUN","YAGGUN","YAPPET"};
    Faction f = soviet;
    bool identified=false;
    Point home, center, lastBase;
    int lastContact = -1000, waveUntil = -1, dogOrders = 0;
    Point lastMine, lastArmy;
    int mineTick=-1000, armyTick=-1000, lastPolicy=0, threatCount=0, lastPosture=-1000;
    int baseRank=-1, lastTarget=-1000;
    Intent previous{0,0,1,3};
    std::array<S,8> structures{}, reinforcements{};
    std::array<float,24> legal{};
    bool shortRush=false;
    int nearbyArmor=0, enemyArmor=0;

    int lastAir = -500, lastScout = -500, engineerOrders = 0;
    int collisionTick = -1;
    size_t trained=0;
    bool mechanized() const {return opening.size()==4 && opening[0]=='R';}
    int strength() const {return opening[2]=='0'?12:opening[2]-'0';}
    Point rejectedSite;
    std::map<int,Point> pendingSites;
    std::map<int,Point> pendingMoves;
    std::map<std::pair<int,int>,int> avoid;

    // Current aliases and candidate IDs never survive the callback.
    struct Orders {
        std::vector<std::string> out;
        std::set<S> actors, lanes;
        int cap, bytes = 80;
        explicit Orders(const V& view) : cap(std::clamp(num(view["maxOrdersPerStep"],1),1,128)) {}
        bool add(S id, S actor={}, S lane={}) {
            if (id.empty() || id=="wait" || int(out.size())>=cap || bytes+int(id.size())+3>16384 ||
                (!actor.empty() && actors.contains(actor)) || (!lane.empty() && lanes.contains(lane))) return false;
            if (!actor.empty()) actors.insert(actor);
            if (!lane.empty()) lanes.insert(lane);
            bytes += int(id.size())+3;
            out.emplace_back(id);
            return true;
        }
        bool push(const V& a) {
            S unit = a["unit"].string();
            return add(a["id"].string(),unit,unit.empty()?a["category"].string():S{});
        }
    };
    struct State {
        const V& view;
        int tick, credits, power;
        std::vector<Unit> own, foes;
        std::map<S,int> count;
        std::map<S,const V*> produce, deploy;
        std::map<S,std::vector<const V*>> attacks;
        std::map<S,const Unit*> enemies;
        std::set<S> busy;
        int tanks=0, aa=0, combat=0, planes=0, infantry=0, enemyInf=0, yards=0;
        explicit State(const V& v) : view(v),tick(num(v["tick"])),credits(num(v["economy"]["credits"])),
            power(num(v["economy"]["powerOutput"])-num(v["economy"]["powerDrain"])) {
            for (const auto& u : v["units"].array()) own.emplace_back(u);
            for (const auto& b : v["buildings"].array()) own.emplace_back(b);
            for (const auto& u : own) {
                ++count[u.type];
                yards+=yard(u.type);
                tanks += armor(u.type);
                aa += antiAir(u.type);
                combat += u.fighter() && !scout(u.type);
                infantry += u.category=="infantry" && !scout(u.type) && !engineer(u.type);
            }
            for (const auto& e : v["enemies"].array()) foes.emplace_back(e);
            for (const auto& e : foes) {
                enemies[e.id] = &e;
                planes += e.aerial();
                enemyInf += e.category=="infantry";
            }
            for (const auto& q : v["production"].array()) busy.insert(q["category"].string());
            for (const auto& a : v["actions"].array()) {
                S k = a["kind"].string();
                if (k=="produce") produce[a["type"].string()] = &a;
                if (k=="deploy") deploy[a["unit"].string()] = &a;
                if (k=="attack") attacks[a["unit"].string()].push_back(&a);
            }
        }
    };

    // References point into this one view, and are released by act().
    std::optional<State> prepared;
    const Unit* danger=nullptr;
#ifdef ICE_ECONOMY
#include "miner_control.hpp"
#ifndef ICE_MINERS_ONLY
#include "technology.hpp"
#endif
#ifdef ICE_SWARM
#include "swarm_control.hpp"
#endif
#endif

    void locate(const V& view, const Cache& cache) {
        for (const auto& player : view["players"].array()) if (player["own"].boolean()) {
            S country = player["country"].string();
            if (country=="YuriCountry") f = yuri;
            else if (oneof(country,{"Americans","Alliance","British","French","Germans"})) f = allied;
        }
        for (S group : {"units","buildings"}) for (const auto& u : view[group].array()) {
            S t=u["type"].string();
            if (!home.valid()) home=pos(u);
            if (!mcv(t) && !yard(t)) continue;
            if (identified) continue; // An engineer can acquire a foreign construction yard.
            identified=true;
            if (!lastBase.valid() && !num(view["tick"])) home=pos(u);
            f = t=="AMCV" || t=="GACNST" ? allied : t=="PCV" || t=="YACNST" ? yuri : soviet;
        }
        const auto& map = cache.info()["map"];
        const int middle = (num(map["width"])+num(map["height"]))/2;
        center={num(view["rally"][std::size_t{0}],middle),num(view["rally"][std::size_t{1}],middle)};
        if (middle>0 && d2(center,{middle,middle})>225) center={middle,middle};
        if (!home.valid()) home=center;
    }

    // Sample unknown perimeter cells and an interior frontier. For long routes
    // send the lead dog along the longest axis and the second along a diagonal.
    // No map, seat, opponent spawn or engine state is consulted.
    // Unknown terrain stays unknown until a scout actually reveals it.
    Point search(const V& view, const Cache& cache, int scoutIndex) const {
        const auto& map=cache.info()["map"];
        int w=num(map["width"]), h=num(map["height"]);
        int dx=center.x-home.x, dy=center.y-home.y;
        if (dx==0 && dy==0) dx=16;
        const int tick=num(view["tick"]), step=tick/65;
        Point best=center;
        int score=-100000;
        for (int i=0;i<32;++i) {
            int k = i%8;
            double angle = ((k+1)/2)*(k%2 ? 1 : -1)*0.785398163;
            double radius = std::array<double,4>{1.0,0.61,1.31,0.31}[i/8];
            int x = int(std::round(radius*(dx*std::cos(angle)-dy*std::sin(angle))));
            int y = int(std::round(radius*(dy*std::cos(angle)+dx*std::sin(angle))));
            Point p{center.x+x,center.y+y};
            // A second scout checks a reflection across the longer approach
            // axis. Cross-map spawns need not be exact 180-degree rotations.
            if (i==2 && (mechanized() ? scoutIndex==0 : scoutIndex==1)) {
                int longest=std::max(std::abs(dx),std::abs(dy));
                int reach=w>0 ? std::min(longest+8,w/2) : longest;
                if (mechanized()) reach=std::min(reach,std::max(18,longest+3));
                if (std::abs(dx)>=std::abs(dy)) p={center.x+(dx>0?reach:-reach),home.y};
                else p={home.x,center.y+(dy>0?reach:-reach)};
            }
            if (!p.valid() || d2(p,home)<100) continue;
            if (w>0 && h>0 && (std::abs(p.x-p.y)>w-10 || p.x+p.y<=w+14 || p.x+p.y>w+2*h-20)) continue;
            if (auto it=avoid.find({p.x,p.y}); it!=avoid.end() && it->second>tick) continue;
            auto land=ra_arena::explored_cell_at(view,p.x,p.y);
            if (land.kind==2) continue;
            int v=(land.kind<0 ? 1000 : 0) - i*3;
            if (mechanized()) {
                if (i==2 && scoutIndex==0) v+=200;
                if (i==0 && scoutIndex==1) v+=200;
                if (i==1 && scoutIndex==2) v+=200;
                // Keep exploring after a failed route, including diagonal spawns.
                if (step>=5 && i==(step+scoutIndex*7)%24) v+=280;
            }
            if (scoutIndex>0 && k==3-scoutIndex) v+=27;
            if (step>3 && i==((step-4)+scoutIndex*3)%32) v+=130;
            if (v>score) { score=v; best=p; }
        }
        return best;
    }

    void feedback(const State& s) {
        for (const V& receipt : s.view["orderResults"].array()) {
            if (receipt["status"].string()!="refused" || num(receipt["tick"])!=s.tick-1) continue;
            auto it=pendingSites.find(num(receipt["index"]));
            if (it!=pendingSites.end()) { rejectedSite=it->second; collisionTick=s.tick; }
            auto move=pendingMoves.find(num(receipt["index"]));
            if (move!=pendingMoves.end()) {
                auto p=move->second;
                avoid[{p.x,p.y}]=s.tick+90;
            }
        }
        pendingSites.clear();
        pendingMoves.clear();
    }

    void place(State& s, Orders& orders, Point front) {
        std::map<S,std::pair<int,const V*>> best;
        std::vector<std::pair<Point,int>> ore;
        for (const auto& a : s.view["actions"].array()) {
            if (a["kind"].string()!="place") continue;
            S t=a["type"].string(), lane=a["category"].string();
            Point p=pos(a);
            int value=0;
            if (refinery(t)) {
                if (ore.empty()) for (const auto& c : s.view["terrain"].array())
                    if (num(c["kind"])==5) ore.emplace_back(pos(c),c["gems"].boolean()?3:1);
#ifdef ICE_ECONOMY
                Point dock{p.x+3,p.y+1};
#else
                Point dock{p.x+1,p.y+3};
#endif
                for (const auto& [cell,weight] : ore) value += weight*std::max(0,170-d2(cell,dock));
                for (const auto& b : s.own) if (refinery(b.type)) value-=std::max(0,100-d2(p,b.p))*3;
            }
            if (factory(t) || lane=="defense" || t==f.barracks || (!opening.empty() && t==f.power && s.tick<60)) value-=dist(p,front)*(lane=="defense"?26:9);
            else if (!refinery(t)) value-=dist(p,home)*7+std::max(0,dist(home,front)-dist(p,front))*4;
            if (lane!="defense" && d2(home,p)>22*22) value-=200000;
            if (!opening.empty() && !mechanized() && lane=="defense" && d2(p,home)>22*22) value+=50000;
            // Keep the southern loading and exit cells clear of new buildings.
            for (const auto& b : s.own) if (factory(b.type) || refinery(b.type)) {
                Point exit{b.p.x+1,b.p.y+4};
#ifdef ICE_ECONOMY
                if (refinery(b.type)) exit={b.p.x+3,b.p.y+1};
#endif
                if (d2(p,exit)<=6) value-=600;
            }
            if (p==rejectedSite && s.tick-collisionTick<4) value-=1000000;
            auto& choice=best[lane];
            if (!choice.second || value>choice.first) choice={value,&a};
        }
        for (const auto& [lane,choice] : best) {
            int idx=int(orders.out.size());
            if (orders.push(*choice.second)) pendingSites[idx]=pos(*choice.second);
        }
    }

    // Choice indices are stable, independent of the order of the offers in a view.
    // Singleton masks execute automatically. Never use a guessed action ID.
    bool offered(const State& s, S type) const {
        auto it=s.produce.find(type);
        return !type.empty() && it!=s.produce.end() &&
               !s.busy.contains((*it->second)["category"].string());
    }
    void candidates(State& s, Intent& expert) {
        auto& n=s.count;
        int miners=n[f.miner], refs=n[f.refinery], factories=n[f.factory];
        int radar=n[f.radar]+n["AMRADR"], lab=n[f.lab];
        bool airThreat=s.tick-lastAir<100;
        int mode=mechanized()?opening[3]-'0':1;
        int goal=mechanized()?std::clamp(opening[1]-'0',3,6):4;
        bool dangerNow=threatCount>0, tech=mode>=2;
        bool spare=s.credits>=1600 && miners>=3;
        bool early=s.tanks<2 && s.tick<480;
        S advanced=(!n["NANRCT"] && s.power<160)?S("NANRCT"):
                   !n[f.special]?f.special:!n["NAIRON"]?S("NAIRON"):S{};
        structures={"",f.power,f.refinery,f.barracks,f.factory,f.radar,f.lab,advanced};
        reinforcements={"",f.miner,f.tank,f.aa,"APOC","V3","DESO",f.flak};
        auto add=[&](int h, int id, bool condition=true) {
            S t=h ? reinforcements[id] : structures[id];
            if (!condition || !offered(s,t)) return;
            legal[h*8+id]=1;
            if (!expert[h]) expert[h]=id;
        };
        if (!shortRush) {
            // Protect the essential build order. Economy and tech choices open
            // once the bootstrapping sequence has at least one refinery.
            if (!n[f.power] || s.power<0) add(0,1);
            else if (!refs) add(0,2);
            else if (!n[f.barracks]) add(0,3);
            else if (!factories) add(0,4);
            else {
                if (s.power<20 && s.credits>=330) add(0,1);
                if (refs<2 && (miners<3 || spare)) add(0,2);
                if (s.power<50 && s.credits>950 && miners>=3) add(0,1);
                if (!early && !dangerNow && miners>=3) {
                    if (tech && !radar && s.credits>950) add(0,5);
                    if (factories<2 && s.credits>=2450 && miners>=4) add(0,4);
                    if (!radar && s.credits>1400 && (mode>=1 || airThreat || s.tanks>=5)) add(0,5);
                    if (radar && !lab && s.credits>1600 && (tech || s.tanks>=6)) add(0,6);
                    if (refs<3 && spare && miners<goal && s.credits>=2200) add(0,2);
                    if (factories<3 && s.credits>=3600 && miners>=5) add(0,4);
                    if (lab && s.credits>=2450) add(0,7);
                }
                if (airThreat && !radar && s.credits>=600) add(0,5);
            }
            if (refs && factories) {
                // Keep a vehicle lane working even on a cash trough. A refinery
                // under construction already comes with one miner.
                int incoming=0;
                for (const auto& q:s.view["production"].array())
                    if (refinery(q["type"].string())) ++incoming;
                if (expert[0]==2) ++incoming;
                if (miners<2) add(1,1);
                if (airThreat && s.aa<2 && s.tanks>=1) add(1,3);
                if (!dangerNow && miners+incoming<goal &&
                    (miners+incoming<3 || (miners<4 && s.tanks>=1) || (s.tanks>=4 && spare))) add(1,1);
                if (lab && n["APOC"]*3<s.tanks && s.credits>950) add(1,4);
                if (mode==5 && s.tanks>=4 && n["V3"]<2 && !dangerNow) add(1,5);
                if (miners>0 || !legal[9]) add(1,2);
                // Keep optional spending on support behind the basic armour wave.
                if (miners>=3 && s.tanks>=3) {
                    if (miners+incoming<goal && !dangerNow && s.credits>=950) add(1,1);
                    if ((airThreat || s.enemyInf>=4) && s.aa<2) add(1,3);
                    if (lab && s.credits>950 && n["APOC"]*2<s.tanks) add(1,4);
                    if (radar && !dangerNow && n["V3"]<2 && s.tanks>=5 && spare) add(1,5);
                }
            }
            if (miners>=2 && (s.tanks>=1 || dangerNow) && s.credits>350) {
                if (n["DESO"]<(s.enemyInf>=5?3:1) && (s.enemyInf>0 || spare)) add(1,6);
                if (airThreat && s.aa<3) add(1,7);
            }
        }
        if (!expert[0]) legal[0]=1;
        if (!expert[1]) legal[8]=1;
    }

    void production(State& s, Orders& orders, Intent intent) {
        auto& n=s.count;
        auto make=[&](S code) {
            if (!offered(s,code) || !orders.push(*s.produce.at(code))) return false;
            if (scout(code)) { ++dogOrders; lastScout=s.tick; }
            if (engineer(code)) ++engineerOrders;
            return true;
        };
        for (const auto& a:s.view["actions"].array()) if (a["kind"].string()=="resume") orders.push(a);
        if (shortRush) {
            if (!n[f.power] || s.power<0) make(f.power);
            if (!n[f.barracks]) make(f.barracks);
            if (!n[f.refinery]) make(f.refinery);
            if (!trained && opening[0]=='B') ++trained;
            if (trained<opening.size()) {
                auto c=opening[trained];
                if (make(c=='D'?"DOG":c=='E'?"SENGINEER":"E2")) ++trained;
            }
            if (s.yards>=2 && n[f.pill]<3) make(f.pill);
            if (threatCount && n[f.pill]<2 && s.credits>500) make(f.pill);
            return;
        }
        if (intent[0]) effective[0]=make(structures.at(intent[0]));
        if (intent[1]) effective[1]=make(reinforcements.at(intent[1]));
#if defined(ICE_ECONOMY) && !defined(ICE_MINERS_ONLY)
        if(stoppedIncome>=0) return;
#endif
        // Dedicated scouting and emergency defences use spare lanes only.
        if (!lastBase.valid() && n[f.dog]<2 && s.tick-lastScout>14 &&
            (dogOrders<2 || (dogOrders<5 && s.tick-lastScout>=125 && s.credits>600))) make(f.dog);
        if (s.credits>=350 && s.tick-lastAir<100 && n[f.sam]<2) make(f.sam);
        if (s.credits>=350 && threatCount && s.enemyInf>=2 && n[f.pill]<2) make(f.pill);
        if (s.credits>=400 && s.yards>=2 && n[f.pill]<3) make(f.pill);
        if (s.credits>500 && !n[f.factory] && threatCount && s.infantry<5) make(f.basic);
        if (s.credits>800 && s.tanks>=2 && engineerOrders<2 && !threatCount) {
            for (const auto& b:s.view["neutralBuildings"].array())
                if (b["type"].string()=="CAOILD" && dist(home,pos(b))<40 && !n["SENGINEER"]) {
                    make("SENGINEER");
                    break;
                }
        }
    }

    static int importance(const Unit& enemy, int objective) {
        S t=enemy.type;
        if (enemy.building()) {
            if (yard(t)) return objective==0?190:125;
            if (factory(t)) return objective==0?165:116;
            if (barracks(t)) return 113;
            if (refinery(t)) return objective==1?180:108;
            if (armedDefense(t)) return 133;
            if (valuable(t)) return 118;
            if (oneof(t,{"NAPOWR","GAPOWR","YAPOWR","NANRCT"})) return 89;
            return 62;
        }
        if (miner(t)) return objective==1?176:55;
        if (mcv(t)) return 192;
        if (oneof(t,{"YURI","YURIPR","MIND","SREF","DESO","BORIS","TANY","CLEG","IVAN"})) return 204;
        if (armor(t) || enemy.aerial()) return objective==2?181:136;
        if (engineer(t)) return 156;
        return objective==2?115:76;
    }

    void superweapons(const State& s, Orders& orders, Point target) const {
        for (const auto& sw : s.view["superweapons"].array()) {
            S type=sw["type"].string();
            Point aim=target;
            if (type=="IronCurtainSpecial") {
                int best=-1;
#ifdef ICE_ECONOMY
                // Protect an engaged group, including escorts defending the
                // mines. Prefer the largest group inside the actual 3x3 area.
                for (const auto& u:s.own) if (armor(u.type) && !u.aerial()) {
                    bool engaged=false;
                    for(const auto& e:s.foes) if(!e.aerial() && d2(u.p,e.p)<=100 &&
                        (armor(e.type) || armedDefense(e.type) || valuable(e.type) || e.fighter())) engaged=true;
                    if(!engaged) continue;
                    int protection=0;
                    for(const auto& v:s.own) if(d2(u.p,v.p)<=2)
                        protection+=armor(v.type) && !v.aerial()?2:v.category=="infantry"?-4:0;
                    for(const auto& e:s.foes) if(d2(u.p,e.p)<=2 && armor(e.type)) protection-=3;
                    if(protection>best) {aim=u.p;best=protection;}
                }
                if(best<2) continue;
#else
                for (const auto& u : s.own) if (armor(u.type) && d2(u.p,target)<196) {
                    int cluster=0;
                    for (const auto& v : s.own) cluster+=armor(v.type) && d2(u.p,v.p)<6;
                    if (cluster>best) { aim=u.p; best=cluster; }
                }
                if (best<1) continue;
#endif
            } else if (oneof(type,{"NukeSpecial","LightningStormSpecial","PsychicDominatorSpecial","GeneticConverterSpecial"})) {
                int best=0;
                for (const auto& e : s.foes) {
                    if (d2(home,e.p)<196) continue;
                    int score=0;
                    for (const auto& other : s.foes)
                        if (d2(e.p,other.p)<30) score+=importance(other,0);
#ifdef ICE_ECONOMY
                    for(const auto& u:s.own) if(d2(e.p,u.p)<=64) score-=u.building()?1000:180;
#endif
                    if (score>best) { best=score; aim=e.p; }
                }
                if (!best) continue;
            } else if (!oneof(type,{"AmericanParaDropSpecial","ParaDropSpecial","SpyPlaneSpecial","PsychicRevealSpecial"})) continue;
            if (sw["target"].string()=="cell" && aim.valid()) {
                orders.add(ra_arena::request::superweapon(s.tick,type,aim.x,aim.y));
                return;
            }
        }
    }

    void capture(const State& s, Orders& orders, Point goal) {
        std::set<S> assigned;
        for (const auto& u : s.own) if (engineer(u.type)) {
            const auto& raw=*u.raw;
            const V* candidate=nullptr;
            int best=-100000;
            for (const auto& a : s.view["actions"].array()) {
                if (a["kind"].string()!="capture" || a["unit"].string()!=u.id) continue;
                S target=a["target"].string();
                int score=-1;
                if (auto it=s.enemies.find(target); it!=s.enemies.end()) {
                    S t=it->second->type;
                    score=yard(t)?400:factory(t)?320:barracks(t)?310:refinery(t)?280:valuable(t)?240:145;
                    if (opening.starts_with("B") && barracks(t)) score=480;
                } else for (const auto& b : s.view["neutralBuildings"].array()) {
                    if (b["id"].string()==target && b["type"].string()=="CAOILD") score=190;
                }
                if (score<0) continue;
                score-=dist(u.p,pos(a))*2;
                if (assigned.contains(target)) score-=250;
                if (score>best) { best=score; candidate=&a; }
            }
            if (candidate) {
                assigned.insert((*candidate)["target"].string());
                if (raw["mission"].string()!="Capture" || !raw["moving"].boolean() || s.tick%15==0)
                    orders.push(*candidate);
            } else if (goal.valid() && !raw["moving"].boolean() && capable(raw,"march") &&
                       s.view["exploredTerrain"].is_array()) {
                int index=int(orders.out.size());
                if (orders.add(ra_arena::request::march(s.tick,u.id,goal.x,goal.y),u.id))
                    pendingMoves[index]=goal;
            }
        }
    }

#ifdef ICE_TACTICS_V3
#include "strategy_v3.hpp"
#endif

    void fight(State& s, Orders& orders, const Cache& cache, Intent intent, Point target) {
        int index=0, scoutIndex=0;
        Point gather=approach(home,target,intent[2]==2?4:mechanized()?8:10);
        int objective=intent[3]<=2?intent[3]:0;
        for (const auto& u : s.own) {
#ifdef ICE_ECONOMY
            if (miner(u.type)) continue;
#endif
            if ((!u.fighter() && !u.building() && !miner(u.type)) || orders.actors.contains(u.id)) continue;
            const auto& raw=*u.raw;
#if defined(ICE_ECONOMY) && !defined(ICE_MINERS_ONLY)
            if (u.type=="ZEP") {
                const V* preferred=nullptr;
                S victim;
                int best=-100000;
                for(const auto* a:s.attacks[u.id]) {
                    auto it=s.enemies.find((*a)["target"].string());
                    if(it==s.enemies.end()) continue;
                    const Unit& e=*it->second;
                    if(!e.building()) continue;
                    int rank=importance(e,0)*3-dist(u.p,e.p);
                    if(oneof(e.type,{"NASAM","NAFLAK","YAGGUN"})) rank+=225;
                    if(rank>best){best=rank;preferred=a;victim=e.id;}
                }
                if(preferred) {
                    if(raw["target"].string()!=victim) orders.push(*preferred);
                } else if(lastBase.valid() && !raw["moving"].boolean() && capable(raw,"march") &&
                          (s.view["exploredTerrain"].is_array() ||
                           ra_arena::cell_sample(s.view,lastBase.x,lastBase.y))) {
                    orders.add(ra_arena::request::march(s.tick,u.id,lastBase.x,lastBase.y),u.id);
                }
                continue;
            }
#endif
            const bool dog=scout(u.type), plane=u.category=="aircraft";
            if (plane && (raw["reloading"].boolean() || num(raw["ammo"],1)==0)) continue;
            const bool defender=danger && (d2(home,u.p)<28*28 || intent[2]==2);
            const bool retreat=armor(u.type) && u.hp<=25 && dist(home,u.p)>14 && !defender &&
                               (s.tanks>1 || s.yards>0) && intent[2]!=0;
            const bool push=!retreat && (s.tick<=waveUntil || plane || dog);
            Point goal=retreat ? home : defender ? danger->p : push ? target : gather;
            if (dog && !defender && !lastBase.valid()) goal=search(s.view,cache,scoutIndex++%3);
#ifdef ICE_TACTICS_V3
            if (mechanized() && dog && !defender && !lastBase.valid()) goal=scoutRoute(s,u,goal);
#endif
            if (!defender && !dog && !retreat && push && u.type=="V3") goal=approach(target,home,12);
            const V* strike=nullptr;
            const Unit* victim=nullptr;
            int best=-100000;
            S current=raw["target"].string();
            if (auto it=s.attacks.find(u.id); !retreat && it!=s.attacks.end()) for (const auto* a : it->second) {
                auto found=s.enemies.find((*a)["target"].string());
                if (found==s.enemies.end()) continue;
                const Unit& e=*found->second;
                int range=dist(u.p,e.p);
                if (miner(u.type) && (range>5 || e.category!="infantry")) continue;
                if (dog && e.category!="infantry") continue;
                if (range>10 && !(push || defender || u.building())) continue;
                if (range>10 && dist(e.p,goal)>14 && !plane) continue;
                if (dog && range>(opening.empty()?6:11)) continue;
                int score=importance(e,objective) + (100-e.hp)/2 - std::min(range,20)*4;
                if (range<=6 || current==e.id && raw["targetInRange"].boolean()) score+=100;
                if (current==e.id) score+=26;
                if (antiAir(u.type) && e.aerial()) score+=200;
                if (e.category=="infantry" && armor(u.type)) score-=42;
                if (mechanized() && armor(u.type)) {
                    if (push && !defender && objective==0 && (yard(e.type) || factory(e.type))) score+=240;
                    if (push && !defender && objective==1 && (miner(e.type) || refinery(e.type))) score+=220;
                    if (push && !defender && objective==2 && e.fighter()) score+=190;
                    if (range<=8 && oneof(e.type,{"MIND","YURI","YURIPR","SREF","CLEG"})) score+=360;
#ifdef ICE_TACTICS_V3
                    if (!coverAssault(u,e,range,goal,push && !defender,score)) continue;
#else
                    if (push && !defender && e.category=="infantry" && dist(u.p,goal)>7) continue;
#endif
                    if (range<=7 && armor(e.type)) score+=220;
                    if (range<=7 && e.type=="GGI") score+=80;
                }
                if (e.category=="infantry" && (dog || u.type=="DESO" || u.type=="HTK")) score+=100;
                if (defender && !e.building() && dist(e.p,home)<=14) score+=85;
                if (score>best) { best=score; strike=a; victim=&e; }
            }
            if (strike) {
                if ((current!=victim->id || (!raw["moving"].boolean() && !raw["targetInRange"].boolean() && s.tick%8==0))
                    && orders.push(*strike) && !dog && !u.building() && !miner(u.type) && !defender) {
                    if (dist(u.p,victim->p)>10) effective[2]=1;
                    if (intent[3]<=2) effective[3]=1;
                }
                continue;
            }
            if (u.building() || miner(u.type) || plane || !goal.valid()) continue;
            if (!retreat && raw["canFireAtTarget"].boolean() && !current.empty()) continue;
            int slot=index++%9;
            if (!dog && !defender && dist(goal,u.p)>7) {
                goal.x+=2*(slot%3-1);
                goal.y+=2*(slot/3-1);
            }
            if (!goal.valid() || d2(u.p,goal)<=(push || defender?1:9)) continue;
            if (auto it=avoid.find({goal.x,goal.y}); it!=avoid.end() && it->second>s.tick)
                goal=approach(goal,center,4);
            const bool walking=raw["moving"].boolean();
            Point dest{num(raw["destinationX"],-1),num(raw["destinationY"],-1)};
            if (walking && ((dest.valid() && d2(dest,goal)<=16) || (s.tick+index)%10!=0)) continue;
            if (!walking && dest.valid() && d2(dest,goal)<=16 && s.tick%5!=0) continue;
            if (!s.view["exploredTerrain"].is_array() && !ra_arena::cell_sample(s.view,goal.x,goal.y)) continue;
            int idx=int(orders.out.size());
            if (!retreat && !dog && !(mechanized() && push && armor(u.type)) && capable(raw,"attack_march"))
                orders.add(ra_arena::request::attack_march(s.tick,u.id,goal.x,goal.y),u.id);
            else if (capable(raw,"march"))
                orders.add(ra_arena::request::march(s.tick,u.id,goal.x,goal.y),u.id);
            if (idx<int(orders.out.size())) {
                pendingMoves[idx]=goal;
                if (!dog && !defender && !retreat) {
                    effective[2]=1;
                    if (push || gather!=home) effective[3]=1;
                }
            }
        }
    }

    void observe(State& s) {
        nearbyArmor=enemyArmor=threatCount=0;
        danger=nullptr;
        for (const auto& u:s.own) if (armor(u.type) && dist(home,u.p)<18) ++nearbyArmor;
        int rank=-1, mine=-1, mobile=-1;
        Point base, resource, army;
        for (const auto& e:s.foes) {
            if (e.aerial()) lastAir=s.tick;
            if (armor(e.type)) ++enemyArmor;
            if (e.fighter() && d2(e.p,home)<18*18) {
                ++threatCount;
                if (!danger || d2(e.p,home)<d2(danger->p,home)) danger=&e;
            }
            if (e.building() || mcv(e.type)) {
                int score=importance(e,0);
                if (score>rank) { rank=score; base=e.p; }
            }
            if (miner(e.type) || refinery(e.type)) {
                int score=(miner(e.type)?200:130)-dist(home,e.p);
                if (score>mine || !resource.valid()) { mine=score; resource=e.p; }
            }
            if (e.fighter()) {
                int score=importance(e,2)-2*dist(e.p,home);
                if (score>mobile || !army.valid()) { mobile=score; army=e.p; }
            }
        }
        auto gone=[&](Point p,int seen,int ttl){
            return p.valid() && (s.tick-seen>ttl || ra_arena::explored_cell_at(s.view,p.x,p.y).visible);
        };
        // A passing miner or a scout should never erase the enemy yard.
        if (gone(lastBase,lastContact,600)) {lastBase={}; baseRank=-1;}
        if (base.valid() && rank>=baseRank) {lastBase=base; lastContact=s.tick; baseRank=rank;}
        if (resource.valid()) {lastMine=resource; mineTick=s.tick;}
        else if (gone(lastMine,mineTick,48)) lastMine={};
        if (army.valid()) {lastArmy=army; armyTick=s.tick;}
        else if (gone(lastArmy,armyTick,24)) lastArmy={};
    }

    void tactics(State& s,Intent& expert) {
        bool openingAttack=!mechanized() && !opening.empty() && s.tick<460;
        int threshold=mechanized()?std::clamp(strength(),3,7):3;
        bool ready=s.tanks>=threshold || s.combat>=10 || !s.yards ||
                   (s.tick>1100 && s.tanks>=3) || (s.tick>800 && !s.count[f.miner] && s.credits<150);
        bool threatened=threatCount>=2 && nearbyArmor<=threatCount;
        bool attack=ready || openingAttack || (previous[2]==0 && s.tick<=waveUntil);
        bool tacticalTick=s.tick%8==0 && (s.combat>0 || s.count["SENGINEER"]);
        // Commit the assault long enough to traverse a large map. Urgent base
        // defence and invalid contact memory may interrupt a commitment.
        bool choose=tacticalTick && (s.tick-lastPosture>=(previous[2]==0?160:40) ||
                                     (threatened && previous[2]!=2));
        if (openingAttack || (s.tick>100 && !s.yards && s.combat)) expert[2]=0;
        else if (!s.combat) expert[2]=1;
        else if (!choose) expert[2]=previous[2];
        else {
            lastPosture=s.tick;
            bool launch=s.tanks>=2 || s.combat>=5 || ready;
            legal[16]=float(launch && (!threatened || ready));
            legal[17]=1;
            legal[18]=float(threatCount || lastArmy.valid());
            expert[2]=threatened ? 2 : (attack && legal[16]) ? 0 : 1;
        }
        legal[16+expert[2]]=1;
        std::array<bool,5> present={lastBase.valid(),lastMine.valid(),lastArmy.valid(),
                                    !lastBase.valid(),threatCount>0};
        bool invalid=!present[previous[3]];
        if (!invalid && !(tacticalTick && (choose || s.tick-lastTarget>=48))) {
            expert[3]=previous[3];
        } else {
            lastTarget=s.tick;
            expert[3]=threatened?4:lastBase.valid()?0:lastMine.valid()?1:3;
            if (tacticalTick && !openingAttack)
                for (int i=0;i<5;++i) legal[19+i]=float(present[i]);
        }
        legal[19+expert[3]]=1;
    }

    void features(State& s,std::array<float,64>& x) {
        x.fill(0);
        x[0]=float(mechanized());
        if (mechanized()) {
            x[1]=float(opening[1]-'0')/8;
            x[2]=float(strength())/12;
            x[3]=float(opening[3]-'0')/5;
        } else {
            x[1]=float(std::count(opening.begin(),opening.end(),'D'))/8;
            x[2]=float(std::count(opening.begin(),opening.end(),'E'))/8;
            x[3]=float(opening.starts_with("B"));
        }
        x[4]=float(dist(home,center))/100;
        x[5]=float(s.power)/500;
        x[6]=float(threatCount)/8;
        x[7]=float(nearbyArmor)/8;
        x[8]=float(enemyArmor)/8;
        x[9]=float(s.combat-enemyArmor-s.enemyInf-s.planes)/10;
        x[10]=float(s.aa)/5;
        x[11]=float(s.planes)/5;
        x[12]=float(s.count[f.refinery])/3;
        x[13]=float(s.count[f.radar]);
        x[14]=float(s.count[f.barracks]);
        x[15]=float(s.tick<=waveUntil);
        auto contact=[&](int i,Point p,int age) {
            if (!p.valid()) return;
            x[i]=1;
            x[i+1]=float(p.x-home.x)/128;
            x[i+2]=float(p.y-home.y)/128;
            x[i+3]=float(std::min(600,age))/600;
        };
        contact(16,lastBase,s.tick-lastContact);
        contact(20,lastMine,s.tick-mineTick);
        contact(24,lastArmy,s.tick-armyTick);
        for (const auto& q:s.view["production"].array()) {
            auto c=q["category"].string();
            int i=c=="building"?0:c=="vehicle"?1:c=="infantry"?2:3;
            x[28+i]=.1f+float(num(q["progress"]))/100;
            x[32+i]+=float(1+num(q["queued"]))/4;
        }
        x[36+previous[0]]=1;
        x[44+previous[1]]=1;
        x[52+previous[2]]=1;
        x[55+previous[3]]=1;
        x[60]=float(effective[0]+effective[1])*.5f;
        x[61]=float(effective[2]+effective[3])*.5f;
        Point aim=lastBase.valid()?lastBase:center;
        for (int i=1;i<=8;++i) {
            Point p{home.x+(aim.x-home.x)*i/8,home.y+(aim.y-home.y)*i/8};
            int k=ra_arena::explored_cell_at(s.view,p.x,p.y).kind;
            if (k>=0) x[62]+=k==2?-.125f:.125f;
        }
        x[63]=float(s.tick-lastPolicy)/8;
        lastPolicy=s.tick;
    }
public:
    void prepare(const V& view,const Cache& cache,std::array<float,64>& extra,
                 std::array<float,24>& mask,Intent& expert) {
        locate(view,cache);
        State& s=prepared.emplace(view);
        if (s.tick==0 && adaptive()) {
            int faction=0;
            for (const auto& p : view["players"].array()) if(!p["own"].boolean()) {
                S country=p["country"].string();
                if (country=="YuriCountry") faction=2;
                else if(oneof(country,{"Arabs","Russians","Africans","Confederation"})) faction=1;
            }
            context=faction+(d2(home,center)>splitDistance*splitDistance?3:0);
            opening=variants.at(context);
        }
        if (s.tick==0 && !distant.empty() && d2(home,center)>splitDistance*splitDistance) opening=distant;
        feedback(s);
        observe(s);
        shortRush=!mechanized() && !opening.empty() && s.tick<460 && trained<opening.size();
        legal.fill(0);
        expert.fill(0);
        candidates(s,expert);
#if defined(ICE_ECONOMY) && !defined(ICE_MINERS_ONLY)
        if (!shortRush && f.miner=="HARV") planEconomy(s,expert);
#endif
#ifdef ICE_SWARM
        if (mechanized()) swarmTactics(s,expert);
        else
#endif
#ifdef ICE_TACTICS_V3
        if (mechanized()) {
            adaptProduction(s,expert);
            planManeuver(s,expert);
        } else
#endif
        tactics(s,expert);
        mask=legal;
        if (s.tick%8==0 || std::count(mask.begin(),mask.end(),1.f)>4) features(s,extra);
    }

    std::vector<std::string> act(const V& view,const Cache& cache,Intent intent) {
        if (!prepared || &prepared->view!=&view) throw std::logic_error("call prepare on this view first");
        State& s=*prepared;
        constexpr int offsets[]={0,8,16,19,24};
        for (int i=0;i<4;++i)
            if (intent[i]<0 || intent[i]>=offsets[i+1]-offsets[i] || !legal[offsets[i]+intent[i]])
                throw std::logic_error("unavailable policy action");
        effective.fill(0);
        Orders orders(view);
        Point target;
        switch (intent[3]) {
            case 0: target=lastBase; break;
            case 1: target=lastMine; break;
            case 2: target=lastArmy; break;
            case 3: target=search(view,cache,0); break;
            case 4: target=danger?danger->p:home; break;
        }
        if (!target.valid()) target=search(view,cache,0);
#ifdef ICE_SWARM
        if (mechanized()) swarmLaunch(s,intent,target);
        else
#endif
#ifdef ICE_TACTICS_V3
        if (mechanized()) beginManeuver(s,intent,target);
        else
#endif
        if (intent[2]==0) {
            if (previous[2]!=0 || s.tick==lastPosture) waveUntil=s.tick+159;
        } else waveUntil=-1;
        for (const auto& u : s.own) if (mcv(u.type) || u.type=="SMIN") {
            if (auto it=s.deploy.find(u.id); it!=s.deploy.end()) orders.push(*it->second);
            else if (mcv(u.type) && s.tick>8 && s.tick%12==0 && capable(*u.raw,"march")) {
                Point p=approach(u.p,center,4);
                orders.add(ra_arena::request::march(s.tick,u.id,p.x,p.y),u.id);
            }
        }
        if (!view["production"].array().empty()) place(s,orders,danger?danger->p:target);
#ifdef ICE_ECONOMY
        manageMiners(s,orders);
#ifndef ICE_MINERS_ONLY
        fundRecovery(s,orders);
#endif
#endif
#ifdef ICE_TACTICS_V3
        if (mechanized()) restoreIncome(s,orders);
#endif
        production(s,orders,intent);
#if defined(ICE_ECONOMY) && !defined(ICE_MINERS_ONLY)
        rememberSavings(s,intent);
#endif
#if defined(ICE_ECONOMY) && !defined(ICE_MINERS_ONLY)
        if(stoppedIncome<0)
#endif
        for (const auto& a : view["actions"].array()) if (a["kind"].string()=="repair" && s.credits>120) orders.push(a);
        superweapons(s,orders,target);
        auto before=orders.out.size();
        capture(s,orders,target);
        if (orders.out.size()!=before) effective[3]=1;
#ifdef ICE_SWARM
        if (mechanized()) swarmFight(s,orders,cache,intent,target);
#endif
        fight(s,orders,cache,intent,target);
        if (intent[0]) previous[0]=intent[0];
        if (intent[1]) previous[1]=intent[1];
        previous[2]=intent[2];
        previous[3]=intent[3];
        danger=nullptr;
        prepared.reset();
        return orders.out;
    }
};
