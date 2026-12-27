// Included inside Strategy. A miner's location and condition can persist for
// one observation. Aliases and offers are only valid in the current callback.
public:
    int minerAlerts=0, minerEscapes=0, escortsSent=0, minerResumes=0;
private:
    struct MinerWatch {
        Point p;
        int health=100, cargo=0, danger=-100, sent=-100, idle=0, retry=0, fixed=0;
        bool chrono=false, returning=false;
        Point gem;
        int claimUntil=-1, surveyAfter=0, resource=0;
        bool staged=false;
    };
    std::vector<MinerWatch> lastMiners;
#include "gem_mining.hpp"
    int guardTick=-2, lastEscort=-100;
    static int minerThreat(const Unit& e) {
        if(!e.p.valid() || e.hp<=0 || e.id.empty()) return 0;
        if(e.type=="GTGCAN") return 15;
        if(oneof(e.type,{"V3","DRED","CARRIER"})) return 13;
        if(oneof(e.type,{"ATESLA","TESLA","YAPSYT","SREF","MIND","SCHP"})) return 9;
        if(armor(e.type) || oneof(e.type,{"DRON","TNKD","YTNK","DESO","SHK","CLEG",
            "YURI","YURIPR","GGI","BORIS","BFRT","FV","ORCA","BEAG","SHAD","HIND",
            "JUMPJET","LUNR","HORNET","BPLN","YAGGUN"})) return 7;
        if(oneof(e.type,{"BRUTE","TANY","HTK","NALASR","GAPILL","YABNKR"})) return 5;
        // War Miners can fight back against light infantry while harvesting.
        return oneof(e.type,{"E1","E2","INIT","FLAKT","GHOST"}) ? 4 : 0;
    }

    void defendMiners(const State& s,Orders& orders) {
        int now=s.tick;
        if(now==guardTick) return;
        if(now!=guardTick+1) {lastMiners.clear();lastEscort=-100;gemMemory.clear();}
        guardTick=now;
        TerrainLookup land(s.view);
        gemStats={};
        if(traceGems || (gemPolicy && now%4==0)) surveyGems(s,land);
        // Keep the work bounded even in a large team battle. An ambiguous
        // crossing loses its damage history rather than guessing an identity.
        constexpr int limit=24;
        std::array<const Unit*,limit> trucks{};
        std::array<bool,limit> used{};
        std::vector<const Unit*> docks;
        int count=0;
        for(const Unit& u:s.own) {
            if(!u.p.valid() || u.hp<=0 || u.id.empty()) continue;
            if(count<limit && oneof(u.type,{"HARV","CMIN"}) && !u.building()) trucks[count++]=&u;
            if(oneof(u.type,{"NAREFN","GAREFN"}) && u.building() &&
               !(*u.raw)["underConstruction"].boolean() &&
               !oneof((*u.raw)["mission"].string(),{"Construction","Selling","Sell","Deconstruction"}))
                docks.push_back(&u);
        }
        if(!count) {lastMiners.clear();return;}
        struct Risk { const Unit* unit; int range; };
        std::vector<Risk> risks;
        for(const auto& e:s.foes) if(int r=minerThreat(e)) {
            // A drone can reach the miner between two callbacks. Leave
            // enough room to turn and accelerate before the contact.
            if(battlePolicy && e.type=="DRON") r=12;
            risks.push_back({&e,r});
        }
        auto clearance=[&](Point p,const Unit** nearest=nullptr) {
            int margin=144;
            for(auto [e,r]:risks) {
                int safety=d2(p,e->p)-r*r;
                if(safety<margin) {margin=safety;if(nearest) *nearest=e;}
            }
            return margin;
        };
        std::vector<MinerWatch> next;
        next.reserve(count);
        const Unit *victim=nullptr,*raider=nullptr;
        int priority=-1, issued=0, terrainScans=0;
        auto clearRoute=[&](Point start,Point end,int risk) {
            if(!battlePolicy || risks.empty()) return true;
            // Screen the proposed direction against current public contacts.
            // This is a short corridor check, not a prediction of native pathing.
            int length=std::min(24,dist(start,end));
            for(int offset=2;offset<length;offset+=2)
                if(clearance(approach(start,end,offset))<=std::min(0,risk)) return false;
            return true;
        };
        auto room=[&](){return int(orders.out.size())+3<orders.cap;};
        std::set<std::pair<int,int>> reserved;
        int searches=0;
        auto visible=[&](Point p) {
            auto cell=land.explored(p.x,p.y);
            return cell.kind<0 || cell.visible;
        };
        auto deposit=[&](const V& c) {
            return num(c["kind"],-1)==5 && num(c["ore"],1)>0 &&
                   !c["obstructed"].boolean() && (num(c["passable"],2)&2);
        };
        for(int i=0;i<count;++i) {
            const Unit& u=*trucks[i];
            const V& raw=*u.raw;
            const S mission=raw["mission"].string();
            int cargo=num(raw["cargo"],-1);
            bool chrono=u.type=="CMIN", moving=raw["moving"].boolean();
            Point dest{num(raw["destinationX"],-1),num(raw["destinationY"],-1)};
            int match=-1, best=10;
            for(int j=0;j<int(lastMiners.size());++j) {
                const auto& old=lastMiners[j];
                if(used[j] || old.chrono!=chrono) continue;
                int delta=d2(u.p,old.p);
                if(delta && cargo!=old.cargo) continue;
                if(delta<best) {best=delta;match=j;}
                else if(delta==best) match=-1;
            }
            auto& w=next.emplace_back();
            if(match>=0) {w=lastMiners[match];used[match]=true;}
            if(traceGems && !chrono) countBales(land,w,u,cargo,match>=0);
            bool hit=match>=0 && u.hp<w.health;
            w.idle=(!moving && w.p==u.p && cargo==w.cargo)?w.idle+1:0;
            if(battlePolicy) w.fixed=(w.p==u.p && cargo==w.cargo)?w.fixed+1:0;
            w.p=u.p;w.health=u.hp;w.cargo=cargo;w.chrono=chrono;
            const Unit* enemy=nullptr;
            int risk=clearance(u.p,&enemy);
            if(risk>0) enemy=nullptr;
            bool alarm=hit || enemy;
            // Nearby support can engage before a vulnerable miner actually
            // needs to retreat. No position is extrapolated into the fog.
            const Unit* intercept=enemy;
            if(battlePolicy && !intercept) {
                int closest=1000;
                for(auto [e,r]:risks) {
                    if(r<7 || e->building()) continue;
                    int distance=d2(u.p,e->p);
                    if(distance<closest && distance<=(r+3)*(r+3)) {
                        intercept=e;
                        closest=distance;
                    }
                }
            }
            if(alarm) {
                if(now-w.danger>3) ++minerAlerts;
                w.danger=now;
            }
            if((!battlePolicy && alarm) || (battlePolicy && intercept &&
               (hit || minerThreat(*intercept)>4 || chrono || u.hp<65))) {
                int urgency=(hit?150:0)+(enemy?50:0)+(100-u.hp)+(cargo>0?15:0)-std::min(risk,0);
                if(battlePolicy && intercept->type=="DRON") urgency+=160;
                if(urgency>priority) {priority=urgency;victim=&u;raider=intercept;}
            }
            if(orders.actors.contains(u.id)) continue;
            // Never interrupt an unload or a native docking handshake. Do
            // not let fight() turn the truck's passive fire into a pursuit.
            orders.actors.insert(u.id);
            bool jam=battlePolicy && w.fixed>=12 && (mission=="Move" || mission=="Harvest");
            bool stalled=jam || (mission=="Harvest" && !moving && w.idle>=18);
            if(gemPolicy && !chrono) {
                bool protectedState=alarm || intercept || now-w.danger<=3 || u.hp<65 ||
                    cargo!=0 || raw["parasite"].boolean() || docks.empty() ||
                    !oneof(mission,{"Harvest","Guard","Stop","Sleep","None","Area_Guard","Move"});
                if(protectedState || w.claimUntil<now) {w.gem={};w.staged=false;}
                if(!protectedState && room() && issued<2 && now>=w.surveyAfter && now>=w.retry &&
                   (!moving || mission=="Harvest" || w.staged) && searches<2 &&
                   (!w.gem.valid() || w.staged || stalled)) {
                    ++searches;
                    auto plan=pickGems(s,land,u,w,docks,clearance,clearRoute,reserved);
                    // A dry pocket may have no harvest offers. Move an idle,
                    // empty miner toward a recently surveyed safe patch. Do
                    // not infer a harvest command from a stored coordinate.
                    if(atlas && !plan.patch.valid() && !w.staged && !moving && now-w.sent>=7 &&
                       (stalled || (mission!="Harvest" && w.idle>=5)) && capable(raw,"march") &&
                       atlas->safe(u.p)) {
                        Point patch,pad;
                        int high=0;
                        atlas->flood(u.p,30,[&](Point p,int cost) {
                            const auto& tile=atlas->tiles[MapMemory::id(p)];
                            int age=now-tile.stamp;
                            if(!tile.value || age>=96 || cost<4 || reserved.contains({p.x,p.y}) ||
                               clearance(p)<=0 || !clearRoute(u.p,p,1)) return;
                            auto vision=land.explored(p.x,p.y);
                            if(vision.visible) if(auto* c=land.sample(p.x,p.y))
                                if(!mineral(c) || (*c)["obstructed"].boolean() ||
                                   !(*c)["object"].string().empty()) return;
                            int back=1000;
                            for(const auto* dock:docks) {
                                Point out{dock->p.x+4,dock->p.y+1};
                                if(out.valid() && clearance(out)>0 && clearRoute(p,out,1))
                                    back=std::min(back,dist(p,out));
                            }
                            if(back>30) return;
                            int rank=(tile.gem?2:1)*(96-age)*(120+std::min(280,tile.value))/(30+cost+back);
                            if(rank<=high) return;
                            for(Point near: {Point{p.x+1,p.y},Point{p.x-1,p.y},Point{p.x,p.y+1},Point{p.x,p.y-1}}) {
                                if(!atlas->linked(p,near) || atlas->tiles[MapMemory::id(near)].value ||
                                   reserved.contains({near.x,near.y}) || clearance(near)<=0 ||
                                   !clearRoute(u.p,near,1)) continue;
                                if(auto it=avoid.find({near.x,near.y});it!=avoid.end() && it->second>now) continue;
                                patch=p;pad=near;high=rank;
                                break;
                            }
                        });
                        if(patch.valid()) {
                            orders.actors.erase(u.id);
                            int index=int(orders.out.size());
                            if(orders.add(ra_arena::request::march(now,u.id,pad.x,pad.y),u.id)) {
                                pendingMoves[index]=pad;
                                reserved.emplace(patch.x,patch.y);reserved.emplace(pad.x,pad.y);
                                w.sent=now;w.returning=true;w.idle=w.fixed=0;w.retry=now+5;
                                ++mapDispatches;++issued;
                                continue;
                            }
                            orders.actors.insert(u.id);
                        }
                    }
                    if(plan.patch.valid()) {
                        orders.actors.erase(u.id);
                        bool sent=plan.action ? orders.push(*plan.action) : orders.add(
                            ra_arena::request::march(now,u.id,plan.pad.x,plan.pad.y),u.id);
                        if(!sent) {orders.actors.insert(u.id);continue;}
                        reserved.emplace(plan.patch.x,plan.patch.y);
                        reserved.emplace(plan.pad.x,plan.pad.y);
                        w.gem=plan.patch;w.claimUntil=now+28;w.staged=!plan.action;
                        w.sent=now;w.returning=w.staged;w.idle=w.fixed=0;
                        w.surveyAfter=now+(w.staged?1:6);
                        ++issued;
                        gemStats.orders+=plan.action!=nullptr;
                        gemStats.stages+=w.staged;
                        gemStats.diversions+=mission=="Harvest" && moving;
                        continue;
                    }
                }
            }
            if(mission=="Unload" || mission=="Enter" || (mission=="Harvest" && !alarm && !stalled)) {
                w.returning=false;continue;
            }
            bool rescue=!alarm && now-w.danger>3 && (!moving || jam) && now>=w.retry && !docks.empty() &&
                (w.returning || stalled || (w.idle>=(battlePolicy?3:5) &&
                 oneof(mission,{"Guard","Stop","Sleep","None","Area_Guard"})));
            if((!alarm && !rescue) || !room() || issued>=2 || now-w.sent<4) continue;
            if(alarm && !hit && enemy && minerThreat(*enemy)<=4 && !chrono && u.hp>=65) continue;
            // Damage with no visible attacker gives no reliable escape
            // direction. Keep moving empty trucks at work, not in a loop
            // of increasingly expensive retreats to the construction yard.
            if(battlePolicy && hit && !enemy && !intercept && cargo==0 && moving && !jam) continue;
            if(alarm && moving && dest.valid() && (enemy ?
               clearance(approach(u.p,dest,4))>risk+5 : d2(dest,home)<d2(u.p,home))) continue;
            // Prefer delivery over dropping the harvest mission. Dock is
            // relative to the public refinery anchor, not its blocked center.
            const Unit* refineryTarget=nullptr;
            Point goal;
            int cost=100000;
            if(cargo>0 && capable(raw,"enter")) for(const Unit* b:docks) {
                Point p{b->p.x+3,b->p.y+1};
                if(!p.valid() || reserved.contains({p.x,p.y}) || clearance(p)<=0) continue;
                if(!clearRoute(u.p,p,risk)) continue;
                if(enemy && clearance(approach(u.p,p,3))<=risk) continue;
                if(d2(u.p,p)<cost) {cost=d2(u.p,p);goal=p;refineryTarget=b;}
            }
            const V* choice=nullptr;
            if(!refineryTarget && (alarm || cargo==0)) {
                int score=-100000;
                for(const auto& a:s.view["actions"].array()) {
                    if(a["unit"].string()!=u.id || a["kind"].string()!=(alarm?"move":"harvest")) continue;
                    Point p=pos(a);
                    if(!p.valid() || reserved.contains({p.x,p.y})) continue;
                    int safe=clearance(p);
                    if(alarm) {
                        if(enemy ? (safe<=risk+5 || clearance(approach(u.p,p,2))<risk)
                                 : d2(p,home)>=d2(u.p,home)) continue;
                    } else {
                        if(safe<=0 || clearance(approach(u.p,p,3))<=0 || !visible(p) ||
                           !clearRoute(u.p,p,risk)) continue;
                        auto* cell=land.sample(p.x,p.y);
                        if(cell && !deposit(*cell)) continue;
                        // A rejected gem must not come back through the
                        // older distance-only fallback after a stall.
                        if(gemPolicy && !chrono && (!cell || (*cell)["gems"].boolean() ||
                           !(*cell)["object"].string().empty())) continue;
                    }
                    int rank=alarm ? 2*safe-dist(p,home) : -dist(u.p,p)*4-dist(p,home);
                    if(rank>score) {choice=&a;goal=p;score=rank;}
                }
            }
            // If the move candidate budget ran out, retreat only to a
            // currently sampled, clear, tracked-vehicle cell.
            if(alarm && !goal.valid() && capable(raw,"march") && terrainScans<2) {
                ++terrainScans;
                int score=-100000;
                for(const auto& c:s.view["terrain"].array()) {
                    Point p=pos(c);
                    if(!p.valid() || d2(p,u.p)>64 || d2(p,u.p)<9 || c["obstructed"].boolean() ||
                       !(num(c["passable"])&2) || num(c["kind"])==2 || reserved.contains({p.x,p.y}) ||
                       !visible(p)) continue;
                    int safe=clearance(p);
                    if(enemy ? (safe<=risk+5 || clearance(approach(u.p,p,2))<risk)
                             : d2(p,home)>=d2(u.p,home)) continue;
                    int rank=2*safe-dist(p,home);
                    if(rank>score) {score=rank;goal=p;}
                }
            }
            // Harvest offers exist only in eight directions at distances
            // 1, 3 and 5. A fleeing truck can finish outside that pattern.
            // Stage by an observed patch, then wait for a fresh legal offer.
            if(rescue && !goal.valid() && cargo==0 && capable(raw,"march")) {
                if(terrainScans>=2) continue;
                ++terrainScans;
                int bestRoute=100000;
                Point patch;
                for(const auto& c:s.view["terrain"].array()) {
                    if(!deposit(c)) continue;
                    if(gemPolicy && !chrono && (c["gems"].boolean() || !c["object"].string().empty())) continue;
                    Point p=pos(c);
                    if(!p.valid() || !visible(p) || d2(u.p,p)>24*24 || clearance(p)<=0) continue;
                    int distance=dist(u.p,p);
                    if(distance<2 || clearance(approach(u.p,p,distance/2))<=0 ||
                       !clearRoute(u.p,p,risk)) continue;
                    int route=2*distance+dist(home,p);
                    if(route<bestRoute) {patch=p;bestRoute=route;}
                }
                if(patch.valid()) {
                    int length=d2(u.p,patch);
                    for(int dx:{-1,0,1}) for(int dy:{-1,0,1}) {
                        if(!dx && !dy) continue;
                        Point p{patch.x+dx,patch.y+dy};
                        if(!p.valid() || !visible(p) || d2(u.p,p)>=length ||
                           reserved.contains({p.x,p.y}) || clearance(p)<=0) continue;
                        auto* cell=land.sample(p.x,p.y);
                        if(!cell || (*cell)["obstructed"].boolean() || !(num((*cell)["passable"])&2) ||
                           num((*cell)["kind"])==2 || num((*cell)["kind"])==5) continue;
                        goal=p;length=d2(u.p,p);
                    }
                }
            }
            if(!goal.valid()) {
                if(rescue) w.retry=now+5;
                continue;
            }
            orders.actors.erase(u.id);
            bool sent=choice?orders.push(*choice):orders.add(refineryTarget?
                ra_arena::request::enter(now,u.id,refineryTarget->id):
                ra_arena::request::march(now,u.id,goal.x,goal.y),u.id);
            if(!sent) {orders.actors.insert(u.id);continue;}
            reserved.emplace(goal.x,goal.y);
            w.sent=now; w.returning=!refineryTarget && (alarm || !choice);
            if(battlePolicy && rescue) {w.fixed=w.idle=0;w.retry=now+10;}
            ++issued;
            if(alarm) ++minerEscapes;
            else if(choice || refineryTarget) ++minerResumes;
        }
        lastMiners.swap(next);
        if(!victim || !room()) return;
        // One incident at a time. Prefer nearby support over tanks. Existing
        // shots need no new order. Never retask a distant assault column.
        struct Help {const Unit* unit; const V* shot; int rank; bool held,tank;};
        std::vector<Help> help;
        for(const auto& u:s.own) {
            if(!u.p.valid() || u.id.empty() || u.hp<35 || orders.actors.contains(u.id)) continue;
            bool tank=oneof(u.type,{"HTNK","APOC","MTNK","MGTK","LTNK","TNKD"});
            if(!tank && !oneof(u.type,{"HTK","FLAKT","GGI","FV","YTNK","E1","E2","DESO","SHK",
                    "NALASR","GAPILL","NAFLAK","NASAM","YAGGUN","ATESLA","TESLA"})) continue;
            int range=d2(u.p,victim->p);
            if(range>(battlePolicy?(tank?100:225):(tank?64:144))) continue;
            const auto& raw=*u.raw;
            bool held=false;
            const V* shot=nullptr;
            if(raider) {
                if(!compatible(u,*raider) || (flying(*raider) && !airWeapon(u))) continue;
                held=raw["target"].string()==raider->id &&
                    (raw["targetInRange"].boolean() || raw["moving"].boolean() || raw["canFireAtTarget"].boolean());
                if(battlePolicy && tank && !held && squadCommittedUntil>=now &&
                   squadCenter.valid() && d2(u.p,squadCenter)<=36) continue;
                int reach=battlePolicy && !u.building() && !raider->building()?
                    (tank?100:144):(tank?49:100);
                if(!held && d2(u.p,raider->p)<=reach) {
                    auto it=s.attacks.find(u.id);
                    if(it!=s.attacks.end()) for(auto* a:it->second)
                        if((*a)["target"].string()==raider->id) {shot=a;break;}
                }
            }
            if(!held && (raw["targetInRange"].boolean() || raw["canFireAtTarget"].boolean())) continue;
            if(!held && !shot) {
                if(tank || u.building() || !capable(raw,"guard_target")) continue;
                if(battlePolicy && now-lastEscort<8 &&
                   oneof(raw["mission"].string(),{"Area_Guard","AreaGuard","Guard_Area"})) held=true;
                else if(now-lastEscort<8) continue;
            }
            int rank=(held?500:shot?300:0)+(tank?0:45)-range;
            help.push_back({&u,shot,rank,held,tank});
        }
        std::stable_sort(help.begin(),help.end(),[](const Help& a,const Help& b){return a.rank>b.rank;});
        int responders=0,tanks=0;
        for(const auto& a:help) {
            if(responders>=(raider?2:1) || !room()) break;
            if(a.tank && tanks) continue;
            if(a.held) orders.actors.insert(a.unit->id);
            else {
                bool sent=a.shot?orders.push(*a.shot):orders.add(
                    ra_arena::request::guard_target(now,a.unit->id,victim->id),a.unit->id);
                if(!sent) continue;
                ++escortsSent;
                if(!a.shot) lastEscort=now;
            }
            ++responders;tanks+=a.tank;
        }
    }
public:
