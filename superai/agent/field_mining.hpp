// Included inside Strategy. Remember public positions, never an action ID,
// unit alias or pointer from a previous observation.
private:
    using FieldCell = std::pair<int,int>;
    static FieldCell fieldKey(Point p) {return {p.x,p.y};}
    static Point fieldPad(const Unit& b) {return {b.p.x+3,b.p.y+1};}
    static bool fieldTruck(const Unit& u) {
        return u.type=="HARV" && u.category=="vehicle" && !u.id.empty() && u.p.valid();
    }
    static bool fieldRef(const Unit& b) {
        return b.building() && oneof(b.type,{"NAREFN","GAREFN"}) && !b.id.empty() &&
            fieldPad(b).valid() && !(*b.raw)["underConstruction"].boolean() &&
            !oneof((*b.raw)["mission"].string(),{"Construction","Sell","Selling","Deconstruction"});
    }
    static Point fieldDest(const V& v) {
        return {num(v["destinationX"],-1),num(v["destinationY"],-1)};
    }
    struct FieldTrack {
#ifdef FIELD_RESEARCH
        int serial=0,action=0,delivered=0,issuedOre=-1,issuedGems=-1;
        bool staged=false;
#endif
        Point pos, goal, observedDest;
        int cargo=-1, unchanged=0, destinationAge=0, cooldown=0, evasive=0, retry=0;
        bool unloading=false;
#ifdef FIELD_INCOME
        Point failed;
        int avoidUntil=-1;
#endif
    };
    int fieldTick=-2;
#ifdef FIELD_RESEARCH
    int nextSerial=0;
#endif
    std::vector<FieldTrack> fieldHistory;
    std::map<FieldCell,int> fieldReserved;
    std::map<int,Point> fieldPending;
#ifdef FIELD_INCOME
    // Survey coordinates can guide exploration. Only a fresh offer can harvest.
    std::map<FieldCell,int> fieldSurvey;
#endif

    // Only positional continuity matters. Match an unmoved truck first. A
    // nearby moving one inherits cooldown only when the match is unambiguous.
    FieldTrack fieldObserve(const Unit& u, int tick, std::vector<bool>& taken) {
        const auto& v=*u.raw;
        int cargo=num(v["cargo"],-1);
        Point dest=fieldDest(v);
        FieldTrack now;
        int best=10, index=-1;
        for (int i=0;i<int(fieldHistory.size());++i) {
            if (taken[i]) continue;
            const auto& old=fieldHistory[i];
            int d=d2(old.pos,u.p);
            if (d>9 || (d && cargo!=old.cargo)) continue;
            if (d<best) {best=d;index=i;}
            else if (d==best) index=-1;
        }
        if (index>=0) {
            taken[index]=true;
            now=fieldHistory[index];
            now.unchanged=(best==0 && cargo==now.cargo)?now.unchanged+1:0;
            now.destinationAge=dest.valid() && dest==now.observedDest && cargo==now.cargo
                ? now.destinationAge+1:0;
            if (!best && now.unloading && now.cargo>0 && cargo==0) ++minedTrips;
            if (cargo!=now.cargo) {now.retry=0;now.goal={};now.cooldown=tick;}
        }
#ifdef FIELD_RESEARCH
        if (!now.serial) now.serial=++nextSerial;
        now.delivered=(!best && now.unloading && now.cargo>0 && cargo==0)?now.cargo:0;
        now.action=0; now.issuedOre=now.issuedGems=-1;
        if(cargo!=now.cargo) now.staged=false;
#endif
        now.pos=u.p; now.cargo=cargo; now.observedDest=dest;
        now.unloading=v["mission"].string()=="Unload";
        return now;
    }

    // Stationary Harvest is productive while bales are arriving. Enter and
    // Unload own the dock handshake, including a short queue at the entrance.
    static int fieldGrace(S mission, bool moving) {
        if (mission=="Enter") return 26;
        if (moving) return 17;
        if (mission=="Harvest") return 14;
        if (oneof(mission,{"Guard","Sleep","Area_Guard","None","Stop"})) return 4;
        return 10;
    }

public:
    std::int64_t minedTrips=0;  // observed Unload with positive cargo -> zero
    int reroutes=0, mineEscapes=0, mineReturns=0, mineRefused=0, mineShortcuts=0;
#ifdef FIELD_RESEARCH
#include "field_prospect.hpp"
#endif
    int activeMiners(const State& s) const {
        int count=0;
        for (const Unit& u:s.own) if (fieldTruck(u)) {
            bool stuck=false;
            if (fieldTick==s.tick || fieldTick==s.tick-1) {
                for (const auto& w:fieldHistory) if (w.pos==u.p &&
                    num((*u.raw)["cargo"],-1)==w.cargo && !w.unloading && w.unchanged>=26)
                    stuck=true;
            }
            count+=!stuck;
        }
        return count;
    }

private:
    void fieldMine(State& s, Orders& orders) {
        int t=s.tick;
        if (t==fieldTick) return;
        if (t!=fieldTick+1) {
            fieldHistory.clear(); fieldPending.clear(); fieldReserved.clear();
#ifdef FIELD_INCOME
            fieldSurvey.clear();
#endif
        }
        fieldTick=t;
        for (const V& r:s.view["orderResults"].array()) {
            if (num(r["tick"],-2)!=t-1 || r["status"].string()!="refused") continue;
            auto it=fieldPending.find(num(r["index"],-1));
            if (it!=fieldPending.end()) {
                ++mineRefused;
                fieldReserved[fieldKey(it->second)]=t+24;
            }
        }
        fieldPending.clear();
        std::erase_if(fieldReserved,[t](const auto& a){return a.second<=t;});
        std::vector<const Unit*> trucks,refs;
        std::set<FieldCell> occupied,docks;
        for (const Unit& u:s.own) {
            if (fieldRef(u)) refs.push_back(&u);
            if (!u.building()) occupied.insert(fieldKey(u.p));
            if (!fieldTruck(u)) continue;
            trucks.push_back(&u);
            Point dest=fieldDest(*u.raw);
            if (dest.valid() && (*u.raw)["moving"].boolean()) occupied.insert(fieldKey(dest));
        }
        if (trucks.empty()) {fieldHistory.clear();return;}
        std::vector<FieldTrack> next;
        std::vector<bool> taken(fieldHistory.size());
        for (const Unit* u:trucks) {
            next.push_back(fieldObserve(*u,t,taken));
            const auto& v=*u->raw;
            if (oneof(v["mission"].string(),{"Unload","Enter"}))
                for (auto b:refs) if (d2(u->p,fieldPad(*b))<=4 ||
                        fieldDest(v)==fieldPad(*b) || v["target"].string()==b->id)
                    docks.insert(fieldKey(fieldPad(*b)));
        }
        fieldHistory.swap(next);

        // Only threats currently visible to this player. Anti-air emplacements
        // and scouts are not reasons to abandon a deposit.
        std::vector<Point> threats;
        for (const auto& e:s.foes) if (e.p.valid() &&
            (armor(e.type) || oneof(e.type,{"TESLA","ATESLA","GTGCAN","GAPRIS","YAPSYT",
              "YURI","YURIPR","DESO","GGI","SHK","CLEG","DRON","BORIS","TANY","ORCA","BEAG","SCHP"})))
            threats.push_back(e.p);
        auto clearance=[&](Point p) {
            int d=144;
            for (Point e:threats) d=std::min(d,d2(e,p));
            return d;
        };
        auto freeCell=[&](Point p) {
            return p.valid() && !occupied.contains(fieldKey(p)) && !fieldReserved.contains(fieldKey(p));
        };
        // Terrain is a large per-tick sample. Index it lazily, only for miners
        // that need a choice. Never treat remembered exploration as live ore.
        std::vector<const V*> deposits;
        bool scanned=false;
        TerrainLookup tiles(s.view);
        auto live=[&](Point p) {
            auto seen=tiles.explored(p.x,p.y);
            return seen.kind<0 || seen.visible;
        };
        auto sample=[&](Point p)->const V* {
            return tiles.sample(p.x,p.y);
        };
#ifdef FIELD_INCOME
        auto accessible=[](const V& c) {
            return num(c["kind"],-1)==5 && num(c["ore"],1)>0 &&
                !c["obstructed"].boolean() && (num(c["passable"],2)&2);
        };
        // Amortize survey work across observations. A patch seen by a passing
        // scout is a lead for an empty truck even after it leaves sight.
        bool surveyChecked=false;
        auto checkSurvey=[&](bool discover) {
            std::erase_if(fieldSurvey,[t](auto& a){return t-a.second>180;});
            for (const auto& c:s.view["terrain"].array()) {
                Point p=pos(c);
                if (!p.valid()) continue;
                if (accessible(c)) {
                    if (discover && live(p)) fieldSurvey[fieldKey(p)]=t;
                } else if (auto it=fieldSurvey.find(fieldKey(p)); it!=fieldSurvey.end() && live(p))
                    fieldSurvey.erase(it);
            }
            surveyChecked=true;
        };
        if (t%16==0) checkSurvey(true);
        auto safeLeg=[&](Point a,Point b) {
            int length=d2(a,b);
            if (!length) return clearance(a)>25;
            for (Point e:threats) {
                int along=std::clamp((e.x-a.x)*(b.x-a.x)+(e.y-a.y)*(b.y-a.y),0,length);
                Point foot{a.x+(b.x-a.x)*along/length,a.y+(b.y-a.y)*along/length};
                if (d2(foot,e)<=25) return false;
            }
            return true;
        };
#endif
        for (size_t i=0;i<trucks.size();++i) {
            if (int(orders.out.size())>=orders.cap) break;
            const Unit& u=*trucks[i];
            auto& w=fieldHistory[i];
            const V& v=*u.raw;
            S mission=v["mission"].string();
            if (w.unloading || orders.actors.contains(u.id) || w.cargo<0) continue;
            const bool moving=v["moving"].boolean();
            const Point dest=w.observedDest;
            int risk=clearance(u.p);
            bool escaping=risk<=(u.hp<=80?64:25) && t>=w.evasive;
            if (moving && dest.valid() && clearance(approach(u.p,dest,4))>risk+6) escaping=false;
            bool idle=w.unchanged>=fieldGrace(mission,moving);
#ifdef FIELD_RESEARCH
            if (prospect) {
                if (!escaping && !v["target"].string().empty() &&
                    !oneof(mission,{"Enter","Unload","Harvest"}) && v["canFireAtTarget"].boolean()) continue;
                // The player reports sixteen simulation frames per callback.
                // Allow a short loading pause. Don't delay a free truck by a
                // further four observations after the engine stops its job.
                if (!moving && oneof(mission,{"Guard","Sleep","Area_Guard","Stop","None"})) idle=true;
                if ((mission=="Move" || mission=="Harvest") && w.unchanged>=(w.cargo>0?12:8)) idle=true;
                if (w.staged && !moving && !w.cargo && w.goal.valid() &&
                    d2(w.goal,u.p)<=50 && w.unchanged>0) {
                    idle=true;
                    if (t<w.cooldown) w.cooldown=t;
                    fieldReserved.erase(fieldKey(w.goal));
                    w.staged=false;
                }
            }
#endif
            if (!escaping && t<w.cooldown) continue;
#ifdef FIELD_INCOME
            if (mission=="Enter" && !idle) continue;
#else
            if (mission=="Enter" && (!idle || !w.cargo)) continue;
#endif
            bool unsafe=false, stale=false;
            int oldTrip=0, oldValue=0;
            // A loaded War Miner can report Harvest while returning to a
            // refinery. Only inspect empty outbound trips with a stable goal.
            if (mission=="Harvest" && w.cargo==0 && dest.valid() && d2(u.p,dest)>9 &&
                w.destinationAge>=3 && w.destinationAge%5==3) {
                unsafe=clearance(dest)<=36;
                const auto* cell=sample(dest);
                stale=cell && live(dest) && num((*cell)["kind"])==5 && num((*cell)["ore"],1)<=0;
                // A native long scan can send an empty truck past a local
                // field. Compare the remaining outbound leg plus return to
                // the closest ready refinery, including newly built ones.
                // Never replace a productive mission with a staging order.
                if (!idle && !escaping && !unsafe && !stale && moving && !w.retry &&
                    !refs.empty() && d2(u.p,dest)>=12*12) {
                    int back=1000;
                    for (auto b:refs) back=std::min(back,dist(dest,fieldPad(*b)));
                    if (back>=22) {
                        oldTrip=8+dist(u.p,dest)+back;
                        // Unknown or unobserved distant ore may be gems.
                        oldValue=cell && live(dest) && num((*cell)["kind"])==5 &&
                            !(*cell)["gems"].boolean() ? 65:115;
                    }
                }
            }
#ifdef FIELD_INCOME
            if (!w.cargo && mission=="Harvest" && dest.valid() && w.destinationAge>=3 &&
                (w.unchanged==3 || w.destinationAge%5==3)) {
                const V* c=sample(dest);
                if (c && live(dest) && !accessible(*c) &&
                    (num((*c)["kind"])==5 || d2(u.p,dest)<=9 || idle)) {stale=true;oldTrip=0;}
            }
#ifdef FIELD_RESEARCH
            // Empty outbound legs can be inefficient even on short routes.
            // Only change a productive trip if an offered alternative is
            // considerably better or a sampled cliff blocks the direct path.
            bool cliff=false;
            if (prospect && !idle && !w.cargo && !escaping && !unsafe && !stale &&
                mission=="Harvest" && moving && !w.retry && !refs.empty() && dest.valid() &&
                d2(u.p,dest)>4 && w.destinationAge>0 && w.destinationAge%4==1) {
                auto here=sample(u.p), there=sample(dest);
                if(there && live(dest) && accessible(*there)) {
                    int a=here?num((*here)["height"],-1):-1, b=num((*there)["height"],-1);
                    int rise=a>=0 && b>=0 ? std::abs(a-b):0;
                    cliff=rise>2;
                    int back=1000;
                    for(auto pad:refs) back=std::min(back,dist(dest,fieldPad(*pad)));
                    oldTrip=8+dist(u.p,dest)+back+8*rise;
                    oldValue=prospectValue(*there);
                }
            }
#endif
            // An accepted command without displacement or loading is a
            // failed route. Avoid the surrounding patch only for this truck.
            if (idle && !w.cargo && w.retry && w.goal.valid() && w.unchanged>=8) {
                w.failed=w.goal;
                w.avoidUntil=t+64;
                w.goal={};
            }
#endif
            if (!idle && !escaping && !unsafe && !stale && !oldTrip) continue;
            if (idle && w.goal.valid() && w.unchanged>=16 && w.retry)
                fieldReserved[fieldKey(w.goal)]=t+18;

            auto record=[&](Point goal, int hold) {
#ifdef FIELD_RESEARCH
                w.action=escaping ? 4 : w.cargo>0 ? 3 : 1;
                w.staged=false;
#endif
                fieldPending[int(orders.out.size())-1]=goal;
                fieldReserved[fieldKey(goal)]=t+hold;
                w.goal=goal;
                w.cooldown=t+8+std::min(w.retry,3)*5;
                ++w.retry; ++reroutes;
                if (escaping) {w.evasive=t+10; ++mineEscapes;}
            };
            if (w.cargo>0 && capable(v,"enter")) {
                const Unit* best=nullptr;
                int cost=100000;
                for (const Unit* b:refs) {
                    Point p=fieldPad(*b);
                    if (docks.contains(fieldKey(p)) || fieldReserved.contains(fieldKey(p))) continue;
                    if (mission=="Enter" && d2(u.p,p)<=4) continue;
                    int safety=clearance(p), first=clearance(approach(u.p,p,4));
                    if (safety<=36 || (escaping && first<=risk) || (!escaping && first<=25)) continue;
                    int c=dist(u.p,p)+std::max(0,100-safety)+(w.goal==p?30:0);
                    if (c<cost) {cost=c;best=b;}
                }
                if (best && orders.add(ra_arena::request::enter(t,u.id,best->id),u.id)) {
                    record(fieldPad(*best),10);
                    ++mineReturns;
                    continue;
                }
            }
            if (escaping) {
                const V* exit=nullptr;
                int best=-100000;
                for (const auto& a:s.view["actions"].array()) {
                    if (a["kind"].string()!="move" || a["unit"].string()!=u.id) continue;
                    Point p=pos(a);
                    if (!freeCell(p) || !live(p) || clearance(p)<=risk+6 ||
                        clearance(approach(u.p,p,2))<risk) continue;
                    int route=home.valid()?dist(home,p):100;
                    for (auto b:refs) route=std::min(route,dist(p,fieldPad(*b)));
                    int score=clearance(p)-route;
                    if (score>best) {best=score;exit=&a;}
                }
                if (exit && orders.push(*exit)) record(pos(*exit),7);
                else w.evasive=t+4;
                continue;
            }
            // A blocked cargo return keeps its load. Avoid erasing docking
            // state with stop/guard. A second refinery can admit it later.
            if (w.cargo>0 || refs.empty()) {w.cooldown=t+4;continue;}
            std::map<FieldCell,const V*> harvest;
            for (const auto& a:s.view["actions"].array())
                if (a["unit"].string()==u.id && a["kind"].string()=="harvest")
                    harvest[fieldKey(pos(a))]=&a;
            if (oldTrip && harvest.empty()
#ifdef FIELD_RESEARCH
                    && !cliff
#endif
               ) continue;
            if (!scanned) {
                for (const auto& c:s.view["terrain"].array()) {
                    if (num(c["kind"],-1)!=5 || num(c["ore"],1)<=0 ||
                        c["obstructed"].boolean() || !(num(c["passable"],2)&2)) continue;
                    Point p=pos(c);
                    if (p.valid() && live(p)) deposits.push_back(&c);
                }
                scanned=true;
            }
            const V* origin=sample(u.p);
            int height=origin?num((*origin)["height"],-1):-1;
            Point patch;
            const V* choice=nullptr;
            int best=0;
#ifdef FIELD_INCOME
            auto viable=[&](Point p) {
                return freeCell(p) && clearance(p)>36 &&
                    (w.avoidUntil<=t || d2(w.failed,p)>9) && safeLeg(u.p,p);
            };
#endif
            for (const V* cell:deposits) {
                Point p=pos(*cell);
#ifdef FIELD_INCOME
                if (!viable(p) || (oldTrip && d2(u.p,p)>32*32)) continue;
#else
                if (!freeCell(p) || d2(u.p,p)>32*32 || clearance(p)<=36) continue;
#endif
                auto it=harvest.find(fieldKey(p));
                if (oldTrip && ((it==harvest.end()
#ifdef FIELD_RESEARCH
                    && !cliff
#endif
                    ) || clearance(p)<81 ||
                    num((*cell)["ore"],0)<100)) continue;
                int outbound=dist(u.p,p), back=1000;
                if (clearance(approach(u.p,p,std::max(1,outbound/2)))<=25) continue;
                for (auto b:refs) {
                    Point pad=fieldPad(*b);
                    if (clearance(pad)<=25) continue;
#ifdef FIELD_INCOME
                    if (!safeLeg(p,pad)) continue;
#endif
                    if (oldTrip && (clearance(pad)<64 ||
                        clearance(approach(p,pad,dist(p,pad)/2))<64)) continue;
                    back=std::min(back,dist(p,pad));
                }
                if (back==1000) continue;
                int value=(*cell)["gems"].boolean()?100:50;
                value+=std::clamp(num((*cell)["ore"]),0,1000)/50;
#ifdef FIELD_SWEEP
                if (leanBudget) value=60;  // Prefer a shorter safe deposit cycle.
#endif
#ifdef FIELD_RESEARCH
                if(prospect) value=prospectValue(*cell);
#endif
                int h=num((*cell)["height"],-1);
                // A height difference can imply a long trip around a cliff.
                // Zone IDs depend on sampling gaps and are deliberately unused.
                int detour=height>=0 && h>=0 ? 8*std::abs(height-h):0;
                int trip=8+outbound+back+detour;
                // Require a strictly shorter route and at least 50% better
                // estimated yield per trip time. Never chase a marginal gain.
#ifdef FIELD_RESEARCH
                if(prospect) {
                    if (detour>=24 && !idle) continue;
                    if (oldTrip && (p==dest || 4*value*oldTrip<5*oldValue*(trip+(it==harvest.end()?7:0)))) continue;
                } else
#endif
                if (oldTrip && (trip+8>=oldTrip || 2*value*oldTrip<3*oldValue*trip)) continue;
                int score=100*value/(trip+(it==harvest.end()?7:0));
                score-=std::max(0,100-clearance(p))+(p==w.goal?110:0);
#ifdef FIELD_INCOME
                // A nearby unoffered deposit must not starve a usable order.
                if (!oldTrip && it!=harvest.end()) {
#ifdef FIELD_RESEARCH
                    if(prospect) score+=35; else
#endif
                    score+=1000;
                }
#endif
                if (score>best) {best=score;patch=p;choice=it==harvest.end()?nullptr:it->second;}
            }
            if (choice && orders.push(*choice)) {
                record(patch,10);
#ifdef FIELD_RESEARCH
                if (auto c=sample(patch)) {
                    w.issuedOre=num((*c)["ore"],-1);
                    w.issuedGems=int((*c)["gems"].boolean());
                }
#endif
                if (oldTrip) ++mineShortcuts;
                continue;
            }
            if (oldTrip
#ifdef FIELD_RESEARCH
                && (!cliff || !patch.valid())
#endif
            ) continue;
#ifdef FIELD_INCOME
            if (!patch.valid() && !fieldSurvey.empty()) {
                if (!surveyChecked) checkSurvey(false);
                int route=100000;
                for (const auto& [cell,seen]:fieldSurvey) {
                    Point p{cell.first,cell.second};
                    int age=t-seen;
                    if (d2(u.p,p)<=9 || !viable(p)) continue;
                    for (const Unit* b:refs) {
                        Point pad=fieldPad(*b);
                        int cost=dist(u.p,p)+dist(p,pad)+age/6;
                        if (cost<route && clearance(pad)>25 && safeLeg(p,pad)) {patch=p;route=cost;}
                    }
                }
            }
#endif
            if (!patch.valid()) {w.cooldown=t+5;continue;}
#ifdef FIELD_RESEARCH
            if(prospect && capable(v,"march")) {
                // Arena offers harvest targets only at eight directions at
                // offsets 1, 3 and 5. Approach a visible, free cell aligned
                // with the deposit, then ask for a fresh harvest offer.
                Point align;
                int cost=100000;
                for (const auto& c:s.view["terrain"].array()) {
                    Point p=pos(c);
                    if(!offerAlignment(p,patch) || !freeCell(p) || !live(p) ||
                        c["obstructed"].boolean() || !(num(c["passable"],0)&2) ||
                        num(c["kind"],-1)<0 || num(c["kind"])==2 || num(c["kind"])==5 ||
                        clearance(p)<=36 || !safeLeg(u.p,p) || !safeLeg(p,patch)) continue;
                    int h=num(c["height"],-1);
                    int score=dist(u.p,p)+dist(p,patch)*2;
                    if(height>=0 && h>=0) score+=8*std::abs(height-h);
                    if(score<cost) {cost=score;align=p;}
                }
                if(align.valid() && orders.add(ra_arena::request::march(t,u.id,align.x,align.y),u.id)) {
                    record(patch,10);
                    w.staged=true; w.action=2;
                    fieldPending[int(orders.out.size())-1]=align;
                    occupied.insert(fieldKey(align));
                    fieldReserved[fieldKey(align)]=t+6;
                    continue;
                }
            }
#endif
            // Harvest is candidate-only. Move to a legal nearby staging
            // point and wait for a fresh offer on arrival.
            const V* stage=nullptr;
            int remaining=d2(u.p,patch);
            for (const auto& a:s.view["actions"].array()) {
                if (a["unit"].string()!=u.id || a["kind"].string()!="move") continue;
                Point p=pos(a);
                if (!freeCell(p) || !live(p) || p==patch || clearance(p)<=36) continue;
#ifdef FIELD_INCOME
                if (!safeLeg(u.p,p)) continue;
#endif
                if (d2(p,patch)<remaining) {remaining=d2(p,patch);stage=&a;}
            }
            if (stage && orders.push(*stage)) {
                record(patch,4);
#ifdef FIELD_RESEARCH
                w.staged=prospect; w.action=2;
#endif
                occupied.insert(fieldKey(pos(*stage)));
                continue;
            }
            // Late in a busy match the candidate budget may be exhausted.
            // A typed march to a sampled, unoccupied neighbour is legal even
            // when no move ID is offered. Harvest itself always requires an ID.
            Point staging;
            if (capable(v,"march") && d2(u.p,patch)>4) {
                int rank=100000;
                for (const auto& c:s.view["terrain"].array()) {
                    Point p=pos(c);
#ifdef FIELD_INCOME
                    if (d2(p,patch)>=remaining || p==patch || !freeCell(p) || !safeLeg(u.p,p)) continue;
#else
                    if (d2(p,patch)>4 || d2(p,patch)>=remaining || !freeCell(p)) continue;
#endif
                    int kind=num(c["kind"],-1);
#ifdef FIELD_INCOME
                    if (kind==2) continue;
#endif
                    if (kind<0 || kind==5 || c["obstructed"].boolean() ||
                        !(num(c["passable"],0)&2) || !live(p) || clearance(p)<=36) continue;
                    if (clearance(approach(u.p,p,3))<=25) continue;
                    int h=num(c["height"],-1);
                    int cost=dist(u.p,p)+3*d2(p,patch);
                    if (height>=0 && h>=0) cost+=8*std::abs(height-h);
                    if (cost<rank) {rank=cost;staging=p;}
                }
            }
            if (staging.valid() &&
                orders.add(ra_arena::request::march(t,u.id,staging.x,staging.y),u.id)) {
                record(patch,6);
#ifdef FIELD_RESEARCH
                w.staged=prospect; w.action=2;
#endif
#ifdef FIELD_INCOME
                fieldPending[int(orders.out.size())-1]=staging;
#endif
                occupied.insert(fieldKey(staging));
                fieldReserved[fieldKey(staging)]=t+6;
            } else w.cooldown=t+5;
        }
    }
