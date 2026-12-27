#pragma once

#include "ra_arena_bot.hpp"
#include "terrain_lookup.hpp"
#ifdef FIELD_SWEEP
#include "sweep_plan.hpp"
#endif
#ifdef WARP_TACTICS
#include "warp_tactics.hpp"
#endif
#include <algorithm>
#include <array>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <map>
#include <set>
#include <string>
#include <string_view>
#include <vector>

// Each instance belongs to one seat for one match. The policy changes priorities,
// while this controller keeps the economy and per-unit orders running between decisions.
struct Strategy {
    // Optional curriculum policy, supplied by the opening optimizer.
    std::string opening;
    bool fieldDocks=false;
    bool gemPolicy=false;
    std::string distant;
    int splitDistance=0;
    // Three opposing factions, two approach lengths. No scenario identifiers.
    std::array<std::string,6> variants{};
    int context=-1;
#ifdef FIELD_RESEARCH
    bool prospect=false,policyControl=false;
#endif
    bool adaptive() const {return !variants.front().empty();}
private:
    friend class IntentTrace;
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
    static bool scout(S t) { return oneof(t,{"DOG","ADOG","YDOG","YADOG"}); }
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
    int lastAir = -500, lastScout = -500, engineerOrders = 0;
    int collisionTick = -1;
    size_t trained=0;
    bool mechanized() const {return opening.size()==4 && opening[0]=='R';}
    int strength() const {return opening[2]=='0'?12:opening[2]-'0';}
#ifdef FIELD_SWEEP
    int sweepBegin=-1;
    sweep::Plan sweepChoice{};
    bool leanBudget=false;
#endif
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
    struct UnitTotals {
        int tanks=0, aa=0, combat=0, planes=0, infantry=0, enemyInf=0, yards=0;
    };
    // Only valid during the callback that supplied view. The enemies index
    // points into foes, so do not copy or relocate this storage.
    struct ObservationIndex : UnitTotals {
        const V& view;
        int tick, credits, power;
        std::vector<Unit> own, foes;
        std::map<S,int> count;
        std::map<S,const V*> produce, deploy;
        std::map<S,std::vector<const V*>> attacks;
        std::map<S,const Unit*> enemies;
        std::set<S> busy;
        ObservationIndex(const ObservationIndex&)=delete;
        ObservationIndex& operator=(const ObservationIndex&)=delete;
        explicit ObservationIndex(const V& v) : view(v),tick(num(v["tick"])),credits(num(v["economy"]["credits"])),
            power(num(v["economy"]["powerOutput"])-num(v["economy"]["powerDrain"])) {
            own.reserve(v["units"].array().size()+v["buildings"].array().size());
            foes.reserve(v["enemies"].array().size());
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
    struct State : UnitTotals {
        const V& view;
        int tick, credits, power;
        const std::vector<Unit>& own;
        const std::vector<Unit>& foes;
        // Some production policies look up missing keys with operator[].
        // Keep those insertions local to one policy and one callback.
        std::map<S,int>& count;
        const std::map<S,const V*>& produce;
        const std::map<S,const V*>& deploy;
        const std::map<S,std::vector<const V*>>& attacks;
        const std::map<S,const Unit*>& enemies;
        const std::set<S>& busy;
        State(const ObservationIndex& o, std::map<S,int>& local)
            : UnitTotals(o),view(o.view),tick(o.tick),credits(o.credits),power(o.power),
              own(o.own),foes(o.foes),count(local),produce(o.produce),deploy(o.deploy),
              attacks(o.attacks),enemies(o.enemies),busy(o.busy) {}
    };

#include "map_memory.hpp"

    void locate(const V& view, const Cache& cache) {
        for (const auto& player : view["players"].array()) if (player["own"].boolean()) {
            S country = player["country"].string();
            if (country=="YuriCountry") f = yuri;
            else if (oneof(country,{"Americans","Alliance","British","French","Germans"})) f = allied;
        }
        if(!identified || !home.valid()) for (S group : {"units","buildings"}) for (const auto& u : view[group].array()) {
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

    // Hypothesize rotational symmetry first, then inspect the flanks and interior.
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
            if (i==2 && scoutIndex==1) {
                int longest=std::max(std::abs(dx),std::abs(dy));
                int reach=w>0 ? std::min(longest+8,w/2) : longest;
                if (std::abs(dx)>=std::abs(dy)) p={center.x+(dx>0?reach:-reach),home.y};
                else p={home.x,center.y+(dy>0?reach:-reach)};
            }
            if (!p.valid() || d2(p,home)<100) continue;
            if (w>0 && h>0 && (std::abs(p.x-p.y)>w-10 || p.x+p.y<=w+14 || p.x+p.y>w+2*h-20)) continue;
            if (auto it=avoid.find({p.x,p.y}); it!=avoid.end() && it->second>tick) continue;
            auto land=ra_arena::explored_cell_at(view,p.x,p.y);
            if (land.kind==2) continue;
            int v=(land.kind<0 ? 1000 : 0) - i*3;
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

#include "gem_placement.hpp"

    void place(State& s, Orders& orders, Point front) {
        TerrainLookup ground(s.view);
        std::unique_ptr<GemPlacement> fields;
        bool dockGeometry=fieldDocks;
#ifdef FIELD_MINING
        dockGeometry|=mechanized();
#endif
        std::map<S,std::pair<int,const V*>> best;
        std::vector<std::pair<Point,int>> ore;
        bool sampled=false;
        for (const auto& a : s.view["actions"].array()) {
            if (a["kind"].string()!="place") continue;
            S t=a["type"].string(), lane=a["category"].string();
            Point p=pos(a);
            int value=0;
            if (refinery(t)) {
                if (gemPolicy && t=="NAREFN") {
                    // Only rank the ready building's current legal offers.
                    if (!fields) fields=std::make_unique<GemPlacement>(s,ground,battlePolicy,atlas.get());
                    value=fields->score(p);
                } else {
                    if (!sampled) {
                        sampled=true;
                        for (const auto& c : s.view["terrain"].array()) {
                            if (num(c["kind"])!=5) continue;
                            // Passability is a movement-class bit mask. Bit 1 is tracked.
                            if (dockGeometry && (num(c["ore"],1)<=0 || c["obstructed"].boolean()
                                || !(num(c["passable"],2)&2))) continue;
                            ore.emplace_back(pos(c),c["gems"].boolean()?3:1);
                        }
                    }
                    Point dock{p.x+1,p.y+3};
                    // Use the same eastern loading cell as the War Miner's return order.
                    if (dockGeometry && t=="NAREFN") dock={p.x+3,p.y+1};
                    for (const auto& [cell,weight] : ore) value += weight*std::max(0,170-d2(cell,dock));
                }
                for (const auto& b : s.own) if (refinery(b.type)) value-=std::max(0,100-d2(p,b.p))*3;
            }
            if (factory(t) || lane=="defense" || t==f.barracks || (!opening.empty() && t==f.power && s.tick<60)) value-=dist(p,front)*(lane=="defense"?26:9);
            else if (!refinery(t)) value-=dist(p,home)*7+std::max(0,dist(home,front)-dist(p,front))*4;
            if(humanBunker && t=="NAHAND") {
                // Count public open cells in the discharge area. A building
                // footprint can fit on the edge of an isolated patch.
                int space=0;
                for(int dy=2;dy<=5;++dy) for(int dx=-2;dx<=3;++dx) {
                    const auto* c=ground.sample(p.x+dx,p.y+dy);
                    if(c && !(*c)["obstructed"].boolean() && (num((*c)["passable"])&1)
                            && num((*c)["kind"])!=5) space+=dy==2?2:1;
                }
                value+=space*12-30*std::max(0,dist(p,home)-5);
            }
            if(humanBunker && t=="NABNKR") {
                // A short path from the barracks matters while infantry are
                // exposed. Keep the position on the forward side of the base.
                value-=50*std::max(0,dist(home,p)-7);
                int walk=32;
                for(const auto& b:s.own) if(b.building() && b.p.valid()) {
                    // Avoid an entrance sandwiched between the barracks and
                    // a refinery. A legal footprint alone can leave no approach.
                    value-=10*std::max(0,16-d2(b.p,p));
                    if(b.type==f.barracks) walk=std::min(walk,dist(b.p,p));
                }
                value-=24*std::max(0,walk-6);
                // Prefer the side where the recruits have actually emerged.
                // The yard and barracks can otherwise form a wall between them.
                int entrants=0, sumX=0, sumY=0;
                for(const auto& u:s.own) if(u.type=="E2" && u.p.valid() && !u.building() &&
                                             d2(home,u.p)<=14*14 && entrants<5) {
                    value-=6*std::min(144,d2(p,u.p));
                    sumX+=u.p.x; sumY+=u.p.y;
                    ++entrants;
                }
                if(entrants) {
                    // Penalize sites behind a building from the recruits' side.
                    // Only a short local ray, measured on the visible candidates.
                    Point from{(sumX+entrants/2)/entrants,(sumY+entrants/2)/entrants};
                    int steps=std::max(std::abs(p.x-from.x),std::abs(p.y-from.y));
                    for(const auto& b:s.own) if(b.building() && b.p.valid()) {
                        int span=(refinery(b.type)||factory(b.type)||yard(b.type))?3:2;
                        for(int i=1;i<steps && i<=14;++i) {
                            Point q{(from.x*(steps-i)+p.x*i+steps/2)/steps,
                                    (from.y*(steps-i)+p.y*i+steps/2)/steps};
                            if(q.x>=b.p.x && q.y>=b.p.y && q.x<b.p.x+span && q.y<b.p.y+span) {
                                value-=950; break;
                            }
                        }
                    }
                }
            }
            if (lane!="defense" && d2(home,p)>22*22) value-=200000;
            if (!opening.empty() && !mechanized() && lane=="defense" && d2(p,home)>22*22) value+=50000;
            // Leave clearance at the factory exit or the observed refinery dock.
            for (const auto& b : s.own) if (factory(b.type) || refinery(b.type)) {
                Point exit{b.p.x+1,b.p.y+4};
                if (dockGeometry && b.type=="NAREFN") exit={b.p.x+3,b.p.y+1};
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

    void production(State& s, Orders& orders, Intent intent, int threats) {
        auto& n=s.count;
        const bool psi=f.tank=="LTNK", american=f.tank=="MTNK";
        const bool grow=intent[0]==1, tech=intent[0]==2;
        const bool close=d2(home,center)<30*30;
        const bool captured=s.yards>=2;
        const bool airDanger=s.planes>0 || s.tick-lastAir<125;
        const bool antiInf=intent[1]==2 || s.enemyInf>=4;
        int miners=n[f.miner]+(psi?n[f.refinery]:0);
        int war=n[f.factory], refs=n[f.refinery], radar=n[f.radar]+n["AMRADR"];
        auto make=[&](S code) {
            auto it=s.produce.find(code);
            if (it==s.produce.end()) return false;
            S lane=(*it->second)["category"].string();
            if (s.busy.contains(lane)) return false;
            bool ok=orders.push(*it->second);
            if (ok && scout(code)) { ++dogOrders; lastScout=s.tick; }
            if (ok && engineer(code)) ++engineerOrders;
            return ok;
        };
        for (const auto& a : s.view["actions"].array()) if (a["kind"].string()=="resume") orders.push(a);
        const bool canAfford=s.credits>=1300 || (miners>=3 && s.credits>=550);
        if (!n[f.power] || s.power<0) make(f.power);
        if (mechanized() && f.tank=="HTNK") {
            const int goal=std::clamp(opening[1]-'0' + (adaptive() && grow?1:0),1,8);
            int mode=opening[3]-'0';
            if(adaptive() && tech && mode<2 && miners>=3) mode=2;
            if (!refs) make(f.refinery);
            if (!n[f.barracks]) make(f.barracks);
            if (!war) make(f.factory);
            if (dogOrders<2 && s.tick-lastScout>=14 && !lastBase.valid()) make(f.dog);
            if (!war || !refs) return;
            // Protect the first group from being displaced by optional
            // refinery trucks. Yield to recovery and a present air threat.
            if(armorStart && miners>=2 && n["HTNK"]+n["APOC"]<3 && !airDanger &&
               s.credits>=650 && s.power>=0) make(f.tank);
            if(adaptive()){
                // An early factory exit must stay available for the first wave.
                // Hold a small garrison even when the mobile column attacks.
                if (miners>=3 && (airDanger || intent[1]==1) && s.aa<2 && s.tanks>=2) make(f.aa);
                if (threats && s.enemyInf>0 && n["DESO"]<2 && s.credits>=350) make("DESO");
                if (radar && antiInf && n["DESO"]<3 && s.tanks>0 && s.credits>500) make("DESO");
                if (n[f.lab] && s.tanks>=2 && n["APOC"]*2<s.tanks && tech) make("APOC");
            }
            if(mode>=3) {
                if (s.power<25) make(f.power);
                if (refs<2 || (miners<goal && refs<3 && s.credits>1750)) make(f.refinery);
                if (miners<goal && (miners<4 || (s.tanks>2 && s.credits>=950))) make(f.miner);
                if (radar && n["DESO"]<3 && s.credits>300) make("DESO");
                if (!radar && miners>=3 && s.credits>550) make(f.radar);
                if (n[f.pill]<1 && s.enemyInf>=2 && s.tanks>=1) make(f.pill);
                if (radar && n[f.sam]<2 && s.tanks>=2 && (airDanger || s.credits>850)) make(f.sam);
                if (s.planes && s.aa<2) make(f.aa);
                if (radar && s.tanks>=2 && !n[f.lab] && s.credits>850) make(f.lab);
                if (n[f.lab] && !n["NANRCT"] && s.credits>900) make("NANRCT");
                if (n[f.lab] && !n[f.special] && s.credits>850) make(f.special);
                if (radar && s.tanks>=2 && n["TESLA"]<3 && s.credits>900) make("TESLA");
                if (war<3 && s.credits>2400 && miners>=4) make(f.factory);
                if (mode>=4 && n[f.lab]) make("APOC");
                if (mode==5 && radar && n["V3"]<4 && n["HTNK"]>=3) make("V3");
                make(f.tank);
                return;
            }
            if (s.power<20 && goal>2) make(f.power);
            if (miners<goal && refs<goal/2+1 && (s.credits>1250 || miners<=1)) make(f.refinery);
            if (miners<goal && (s.credits>=1200 || miners<=1 || (!threats && s.tanks>=3))) make(f.miner);
            if (war<3 && miners>=3 && s.credits>2200 && s.tanks>=2) make(f.factory);
            if (mode>=1 && !radar && miners>=3 && s.credits>900 && s.tanks>=2) make(f.radar);
            if (mode>=2 && radar && !n[f.lab] && s.tanks>=4 && canAfford) make(f.lab);
            if (n[f.lab] && s.credits>=1400 && !n["NAIRON"]) make("NAIRON");
            if (n[f.lab] && s.power<80) make(f.power);
            if (n[f.lab] && s.credits>2300 && !n[f.special]) make(f.special);
            if (airDanger && n[f.sam]<2 && s.credits>400) make(f.sam);
            if (airDanger && s.aa<2) make(f.aa);
            if (mode>=1 && n["DESO"]<3 && s.credits>=400) make("DESO");
            if (mode>=2 && n["APOC"]*3<s.tanks) make("APOC");
            if (threats && n[f.pill]<2 && s.credits>350) make(f.pill);
            make(f.tank);
            return;
        }
        if (!opening.empty() && f.tank=="HTNK" && s.tick<460) {
            if(!n[f.barracks]) make(f.barracks);
            if(!refs) make(f.refinery);
            if(trained<opening.size()) {
                if(opening[0]=='B' && !trained) ++trained;
                auto c=opening[trained];
                if(make(c=='D'?"DOG":c=='E'?"SENGINEER":"E2")) ++trained;
                if(s.yards>=2 && n[f.pill]<3) make(f.pill);
                if(threats && n[f.pill]<2 && s.credits>500) make(f.pill);
                return;
            }
        }
        if (!refs && (grow || !close || (!n[f.barracks] && s.credits<5000))) make(f.refinery);
        if (!n[f.barracks]) make(f.barracks);
        if (!refs) make(f.refinery);
        if (!war) make(f.factory);
        if (war && n[f.barracks] && refs) {
            if (s.power<20 && s.credits>=400) make(f.power);
            if (refs<2 && (s.credits>650 || miners==0)) make(f.refinery);
            if (grow && refs<3 && miners<5 && canAfford) make(f.refinery);
            if (canAfford && (tech || american || antiInf || war>=2) && !radar) {
                if (american) make("AMRADR");
                make(f.radar);
            }
            if (tech && radar && !n[f.lab] && canAfford) make(f.lab);
            if (war<2 && s.credits>2000 && miners>=3) make(f.factory);
            if (miners<4 && refs<3 && canAfford) make(f.refinery);
            if (radar && !n[f.lab] && (s.credits>=2100 || miners>=4 && canAfford)) make(f.lab);
            if (war<4 && s.credits>=2700 && miners>=4) make(f.factory);
            if (s.credits>=2000 && n[f.lab] && !n[f.special]) make(f.special);
            if (s.credits>=1900 && n[f.lab] && !n["NAIRON"]) make("NAIRON");
            if (s.credits>3900 && s.power<150) make(f.power);
        }
        if (captured && n[f.pill]<2 && s.credits>400) make(f.pill);
        if (airDanger && n[f.sam]<std::min(4,1+s.planes) && s.credits>=400) make(f.sam);
        if (threats && s.credits>380 && n[f.pill]<2) make(f.pill);
        const int targetMiners=grow?6:tech?5:4;
        if (!miners || (!close && miners<2 && !threats) || (grow && miners<3 && !threats) ||
            (miners<targetMiners && s.tanks>=miners*2 && !threats && s.credits<3000)) make(f.miner);
        if (s.aa<std::min(7,1+s.planes) && (airDanger || (intent[1]==1 && s.tanks>=2))) make(f.aa);
        if (psi && s.tanks>=2 && n["DISK"]<6) make("DISK");
        if (american && s.tanks>=3 && n["SREF"]*2<s.tanks) make("SREF");
        if (tech && s.tanks>=3 && n["APOC"]*3<s.tanks) make("APOC");
        if (tech && s.tanks>=3 && n["ZEP"]<2 && s.credits>2200) make("ZEP");
        if (antiInf && s.tanks>=4 && n[f.aa]*6<s.tanks) make(f.aa);
        if (!make(f.tank) && !war && refs && s.credits>500 && s.infantry<5) make(f.basic);
        if (american && s.credits>1700 && n["ORCA"]+n["BEAG"]<4) {
            if (!make("BEAG")) make("ORCA");
        }
        const bool needScout=!lastBase.valid() && s.tick-lastScout>=15 && dogOrders<(close?1:2);
        if (needScout && n[f.dog]<2) make(f.dog);
        // On short approaches a scout can open the way to a capture before
        // the enemy has a perimeter. Cap the initial expense even on failure.
        if (opening.empty() && close && !grow && s.tick<135 && s.credits>4500 && engineerOrders<2) {
            if (engineerOrders==1 && s.enemyInf>=2 && dogOrders<3) make(f.dog);
            if (!make(psi?"YENGINEER":american?"ENGINEER":"SENGINEER")) make("ENGINEER");
        }
        if (airDanger && s.aa<3 && s.credits>200) make(f.flak);
        if (s.credits>=350 && n["DESO"]<(antiInf ? 4:1) && s.tanks>0) make("DESO");
        if (psi && n["YURI"]<3 && s.tanks>=2 && s.credits>700) make("YURI");
        if (threats && s.credits>550 && n[f.dog]<2 && s.enemyInf>0 && s.tick-lastScout>15) make(f.dog);
        if ((s.credits>1900 || threats || psi && !lastBase.valid()) && s.infantry<(threats?11:close?3:1) &&
            (war || s.infantry<2) && s.credits>130) make(f.basic);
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
                for (const auto& u : s.own) if (armor(u.type) && d2(u.p,target)<196) {
                    int cluster=0;
                    for (const auto& v : s.own) cluster+=armor(v.type) && d2(u.p,v.p)<6;
                    if (cluster>best) { aim=u.p; best=cluster; }
                }
                if (best<1) continue;
            } else if (oneof(type,{"NukeSpecial","LightningStormSpecial","PsychicDominatorSpecial","GeneticConverterSpecial"})) {
                int best=0;
                for (const auto& e : s.foes) {
                    if (d2(home,e.p)<196) continue;
                    int score=0;
                    for (const auto& other : s.foes)
                        if (d2(e.p,other.p)<30) score+=importance(other,0);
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
            bool pending=false;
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
#ifdef FIELD_COMBAT
                if (mechanized() && !captureReady(s,u,pos(a))) {pending=true;continue;}
#endif
                score-=dist(u.p,pos(a))*2;
                if (assigned.contains(target)) score-=250;
                if (score>best) { best=score; candidate=&a; }
            }
            if (candidate) {
                assigned.insert((*candidate)["target"].string());
                if (raw["mission"].string()!="Capture" || !raw["moving"].boolean() || s.tick%15==0) {
                    if (orders.push(*candidate)) {
#ifdef FIELD_SALVAGE
                        rememberSeizure(s,*candidate,int(orders.out.size())-1);
#endif
#ifdef FIELD_COMBAT
                        if (mechanized()) {
                            auto& a=progress(s,u,3,pos(*candidate));
                            a.last=s.tick;
                            ++a.tries;
                        }
#endif
                    }
                }
            } else if (!pending && goal.valid() && !raw["moving"].boolean() && capable(raw,"march") &&
                       s.view["exploredTerrain"].is_array()) {
                int index=int(orders.out.size());
                if (orders.add(ra_arena::request::march(s.tick,u.id,goal.x,goal.y),u.id))
                    pendingMoves[index]=goal;
            }
        }
    }

    void fight(State& s, Orders& orders, const Cache& cache, Intent intent, Point target, const Unit* danger) {
        int index=0, scoutIndex=0;
        Point gather=approach(home,target,mechanized()?7:10);
        const bool safe=filterTargets();
        std::set<S> droneTargets;
        const Unit *ground=nullptr, *foot=nullptr;
        if(safe && danger) for(const auto& e:s.foes) {
            if(!e.p.valid() || flying(e) || d2(e.p,home)>=18*18 ||
               (!e.fighter() && !engineer(e.type) && e.type!="SPY")) continue;
            if(!ground || d2(home,e.p)<d2(home,ground->p)) ground=&e;
            if(e.category=="infantry" && (!foot || d2(home,e.p)<d2(home,foot->p))) foot=&e;
        }
        for (const auto& u : s.own) {
#ifdef FIELD_MINING
            if (mechanized() && miner(u.type)) continue;
#endif
            if ((!u.fighter() && !u.building() && !miner(u.type)) || orders.actors.contains(u.id)) continue;
            const auto& raw=*u.raw;
            const bool dog=scout(u.type), plane=u.category=="aircraft";
            if (plane && (raw["reloading"].boolean() || num(raw["ammo"],1)==0)) continue;
            const Unit* threat=danger;
            if(safe && danger && !compatible(u,*danger)) threat=dog?foot:ground;
            const bool defender=threat && (!safe || compatible(u,*threat)) &&
                (d2(home,u.p)<28*28 || intent[3]==2 && d2(u.p,threat->p)<d2(u.p,target));
            const bool push=s.tick<=waveUntil || plane || dog || d2(u.p,home)>24*24;
            Point goal=defender ? threat->p : push ? target : gather;
            if (dog && !defender && !lastBase.valid()) goal=search(s.view,cache,scoutIndex++%3);
            if (safe && dog && !defender && lastBase.valid()) goal=dogPost();
            const V* strike=nullptr;
            const Unit* victim=nullptr;
            int best=-100000;
            S current=raw["target"].string();
            if (auto it=s.attacks.find(u.id); it!=s.attacks.end()) for (const auto* a : it->second) {
                auto found=s.enemies.find((*a)["target"].string());
                if (found==s.enemies.end()) continue;
                const Unit& e=*found->second;
                if(safe && !compatible(u,e)) continue;
                if(humanCover && u.type=="DRON" && (e.building() || flying(e) || e.type=="DRON")) continue;
                int range=dist(u.p,e.p);
                if (miner(u.type) && (range>5 || e.category!="infantry")) continue;
                if (dog && e.category!="infantry") continue;
                if (range>10 && !(push || defender || u.building())) continue;
                if (range>10 && dist(e.p,goal)>14 && !plane) continue;
                if (dog && range>(opening.empty()?6:11)) continue;
                int score=importance(e,intent[2]) + (100-e.hp)/2 - std::min(range,20)*4;
                if(humanCover && u.type=="DRON") {
                    if(lineTank(e) || e.type=="BFRT" || e.type=="SREF") score+=320;
                    if(droneTargets.contains(e.id)) score-=400;
                }
                if (range<=6 || current==e.id && raw["targetInRange"].boolean()) score+=100;
                if (current==e.id) score+=26;
                if (safe ? airWeapon(u) && flying(e) : antiAir(u.type) && e.aerial()) score+=200;
                if (e.category=="infantry" && armor(u.type)) score-=42;
                if (mechanized() && armor(u.type)) {
                    if (push && !defender && (yard(e.type) || factory(e.type))) score+=290;
                    if (push && !defender && e.category=="infantry" && dist(u.p,goal)>7) continue;
                    if (range<=7 && armor(e.type)) score+=180;
                    if (range<=7 && e.type=="GGI") score+=80;
                }
                if (e.category=="infantry" && (dog || u.type=="DESO" || u.type=="HTK")) score+=100;
                if (defender && !e.building() && dist(e.p,home)<=14) score+=85;
                if (score>best) { best=score; strike=a; victim=&e; }
            }
            if (strike) {
                if(humanCover && u.type=="DRON") droneTargets.insert(victim->id);
                if (current!=victim->id || (!raw["moving"].boolean() && !raw["targetInRange"].boolean() && s.tick%8==0))
                    orders.push(*strike);
                continue;
            }
            if (u.building() || miner(u.type) || plane || !goal.valid()) continue;
            if (raw["canFireAtTarget"].boolean() && !current.empty()) continue;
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
            if (!dog && !(mechanized() && push && armor(u.type)) && capable(raw,"attack_march"))
                orders.add(ra_arena::request::attack_march(s.tick,u.id,goal.x,goal.y),u.id);
            else if (capable(raw,"march"))
                orders.add(ra_arena::request::march(s.tick,u.id,goal.x,goal.y),u.id);
            if (idx<int(orders.out.size())) pendingMoves[idx]=goal;
        }
    }

#include "engagement.hpp"
#include "miner_guard.hpp"
#include "economy.hpp"
#ifdef FIELD_MINING
#include "field_mining.hpp"
#endif
#ifdef WARP_TACTICS
#include "warp_plan.hpp"
#endif
#ifdef FIELD_COMBAT
#include "field_combat.hpp"
#endif
#ifdef FIELD_BUDGET
#include "field_budget.hpp"
#endif
#ifdef FIELD_SALVAGE
#include "field_salvage.hpp"
#endif
#ifdef FIELD_DETECTION
#include "field_detection.hpp"
#endif
#include "spy_guard.hpp"
#include "contact_guard.hpp"
#include "intercept_policy.hpp"
#include "roll_tactics.hpp"
#include "squad.hpp"
#include "micro_teacher.hpp"
#include "transport_policy.hpp"
public:
    bool contactGuard=false;
    bool minerGuard=false;
    Intent teacher(const V& view, const Cache& cache, int style) {
        locate(view,cache);
        int near=0, infantry=0, flyers=0, tanks=0, rifles=0;
        bool harvester=false;
        for (const auto& e : view["enemies"].array()) {
            Unit enemy(e);
            near+=enemy.fighter() && d2(home,enemy.p)<=17*17;
            infantry+=enemy.category=="infantry";
            flyers+=enemy.aerial();
            harvester|=miner(enemy.type);
        }
        for (const auto& u : view["units"].array()) {
            S t=u["type"].string();
            tanks+=armor(t);
            rifles+=u["category"].string()=="infantry" && !scout(t);
        }
        int tick=num(view["tick"]);
        int economy=near>=3 ? 0 : style;
        int composition=flyers || tick-lastAir<80 ? 1 : infantry>=4 ? 2 : 0;
        int objective=near>=2?2:harvester && style==1 && tick<700?1:0;
        bool close=d2(home,center)<30*30;
        int threshold=close?(style==0?2:style==1?5:4):(style==0?5:style==1?8:6);
        int posture=near>=2?2:tanks>=threshold || rifles>=7 || tick>(close?450:850) ? 0:1;
        return {economy,composition,objective,posture};
    }

    std::vector<std::string> act(const V& view, const Cache& cache, Intent intent, MicroLog* micro=nullptr) {
        ObservationIndex observed(view);
        return actIndexed(observed,observed.count,cache,intent,micro);
    }
private:
    std::vector<std::string> actIndexed(const ObservationIndex& observed,std::map<S,int>& counts,
                                         const Cache& cache,Intent intent,MicroLog* micro=nullptr) {
        const auto& view=observed.view;
        locate(view,cache);
        State s(observed,counts);
        if(atlas) atlas->observe(s,cache);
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
        Orders orders(view);
        feedback(s);
        MicroPlan microPlan;
        if(micro || microWeights) planMicro(s,orders,microPlan,micro!=nullptr);
        runMicro(0,s,orders,microPlan);
        runMicro(1,s,orders,microPlan);
#ifdef FIELD_SALVAGE
        if (sellSeized(s,orders)) {
#ifdef FIELD_BUDGET
            lastSale=s.tick;
#endif
        }
#endif
        runMicro(2,s,orders,microPlan);
#ifdef FIELD_DETECTION
        if(!contactGuard && mechanized() && f.tank=="HTNK") detect(s,orders);
#endif
        if(minerGuard) defendMiners(s,orders);
        runMicro(3,s,orders,microPlan);
        if(microPlan.collect) micro->stage(microPlan.row);
#ifdef FIELD_SWEEP
        if (mechanized() && f.tank=="HTNK") {
            // Select once at the two-tank window used for calibration. The
            // remaining orders use the current visible state, never a map ID.
            int armorCount=s.count[f.tank]+s.count["APOC"];
            if (sweepBegin<0 && armorCount>=2) {
                sweepBegin=s.tick;
                sweepChoice=sweep::select(armorCount,s.count[f.miner],s.count[f.lab]>0);
            }
            if (sweepBegin>=0) {
#ifdef FIELD_RESEARCH
                if(!policyControl)
#endif
                    intent[2]=2-sweepChoice.goal;
                leanBudget=sweepChoice.lean && s.count[f.miner]>=2 && s.credits<2600;
            }
        }
#endif
        Point target=lastBase;
        int score=-100000, threats=0;
        const Unit* danger=nullptr;
        for (const auto& e : s.foes) {
            if (filterTargets()?flying(e):e.aerial()) lastAir=s.tick;
            if (e.fighter() && d2(e.p,home)<18*18) {
                ++threats;
                if (!danger || d2(e.p,home)<d2(danger->p,home)) danger=&e;
            }
            if (!e.building() && !mcv(e.type) && !miner(e.type)) continue;
            int rank=importance(e,intent[2]);
            if (rank>score) { target=e.p; score=rank; }
        }
        if (score>=0) { lastBase=target; lastContact=s.tick; }
        else if (lastBase.valid() && (s.tick-lastContact>180 ||
                 ra_arena::explored_cell_at(view,lastBase.x,lastBase.y).visible)) lastBase=target={};
        if (!target.valid()) target=search(view,cache,0);
#ifdef WARP_TACTICS
        if (mechanized() && f.tank=="HTNK") {
            const auto previous=intent[2];
            tactics(s,target,intent);
            // Re-rank visible strategic targets with the newly selected goal.
            // Keep the remembered contact or exploration waypoint if none are visible.
            if (previous!=intent[2] && score>=0) {
                int best=-100000;
                for (const auto& e:s.foes) {
                    if (!e.building() && !mcv(e.type) && !miner(e.type)) continue;
                    int rank=importance(e,intent[2]);
                    if (rank>best) { best=rank; target=e.p; }
                }
                if (best>=0) lastBase=target;
            }
        }
#endif
        if (mechanized()) {
            int needed=strength();
            if(adaptive()) {
                if(intent[3]==0) needed=std::max(3,needed-2);
                if(intent[3]==2 || threats>=3) needed+=3;
                if(s.tick>950 && s.credits<100 && !s.count[f.miner]) needed=1;
            }
            if(s.tanks>=needed || s.tick>1850 || !s.yards) waveUntil=s.tick+95;
        } else {
            if (!opening.empty() && s.tick<460) waveUntil=s.tick+10;
            if (intent[3]==0 || s.tanks>=8 || s.combat>=13 || s.yards>=2 || s.tick>950) waveUntil=s.tick+55;
        }
        for (const auto& u : s.own) if (mcv(u.type) || u.type=="SMIN") {
            if (auto it=s.deploy.find(u.id); it!=s.deploy.end()) orders.push(*it->second);
            else if (mcv(u.type) && s.tick>8 && s.tick%12==0 && capable(*u.raw,"march")) {
                Point p=approach(u.p,center,4);
                orders.add(ra_arena::request::march(s.tick,u.id,p.x,p.y),u.id);
            }
        }
        if (!view["production"].array().empty()) place(s,orders,danger?danger->p:target);
        if(traceMoney || moneyTeacher || moneyPolicy) balance(s,cache,intent[0]);
        if((moneyTeacher || moneyPolicy) && f.tank=="HTNK") spend(s,orders,intent,cache);
        else
#ifdef FIELD_BUDGET
        if (mechanized() && f.tank=="HTNK") fieldBudget(s,orders,intent,threats,cache);
        else
#endif
        {
            production(s,orders,intent,threats);
            for (const auto& a : view["actions"].array()) if (a["kind"].string()=="repair" && s.credits>120) orders.push(a);
        }
#ifdef FIELD_MINING
        if(!minerGuard && mechanized() && f.tank=="HTNK") fieldMine(s,orders);
#endif
        superweapons(s,orders,target);
        if(spyGuard) watchBase(s,orders);
        if(gemScout && !danger && f.tank=="HTNK") surveyHome(s,cache,orders);
        if(humanBunker) garrisonBunker(s,orders);
        if(transportPolicy) {
            transportRaid(s,orders);
            // Keep one empty carrier near the barracks during recruitment.
            // Defense, existing shots, miner escorts and the actual raid win.
            if(s.tick<=holdRaidTrack && !threats && !transportMission.truck.valid()) {
                for(const auto& u:s.own) if(u.type=="HTK" && u.hp>=70 && !orders.actors.contains(u.id) &&
                   raidManifest(*u.raw) && !num((*u.raw)["occupants"]) && !(*u.raw)["moving"].boolean() &&
                   !(*u.raw)["parasite"].boolean() && !(*u.raw)["canFireAtTarget"].boolean() &&
                   std::any_of(s.own.begin(),s.own.end(),[&](const Unit& b) {
                       return b.type=="NAHAND" && d2(u.p,b.p)<=25;
                   })) {
                    orders.actors.insert(u.id);
                    break;
                }
            }
        }
        capture(s,orders,target);
        if(filterTargets()) preventChase(s,orders);
        if(squads) {
            coverColumn(s,orders);
            coordinate(s,orders,intent,target);
        }
#ifdef FIELD_COMBAT
        if(mechanized() && f.tank=="HTNK") fieldFight(s,orders,cache,intent,target,danger);
        else
#endif
        fight(s,orders,cache,intent,target,danger);
        return orders.out;
    }
public:
#ifdef FIELD_BUDGET
    std::array<long long,5> account() const {
        return {cashBefore,committed,forecast,saves,refunds};
    }
#endif
};
