// Included inside Strategy, after State. This controller intervenes on a
// stalled shipment or idle truck. The native harvest cycle owns moving,
// collecting and unloading miners.
private:
    using MineCell=std::pair<int,int>;
    static MineCell mineCell(Point p) { return {p.x,p.y}; }
    // Stock refinery entry offset from the observed building's anchor.
    static Point oreDock(const Unit& b) { return {b.p.x+3,b.p.y+1}; }
    struct MineWatch {
        int seen=-2, changed=0, cargo=-1, next=0, retries=0;
        Point lastGoal;
    };
    // Aliases and action IDs are only valid in one observation. Watch a
    // stationary truck by cell, resetting on a gap, motion or cargo change.
    std::map<MineCell,MineWatch> idleMiners;
    std::map<MineCell,int> reservedMines;
    std::map<MineCell,int> escapeCooldown;

    static bool truck(const Unit& u) {
        return u.category=="vehicle" && (u.type=="HARV" || u.type=="CMIN");
    }
    static bool refineryReady(const Unit& b) {
        const auto& raw=*b.raw;
        return b.building() && (b.type=="NAREFN" || b.type=="GAREFN") &&
               b.p.valid() && !b.id.empty() && !raw["underConstruction"].boolean() &&
               !oneof(raw["mission"].string(),{"Construction","Selling","Sell","Deconstruction"});
    }
    static int oreRisk(const State& s,Point p) {
        int penalty=0;
        for (const Unit& e:s.foes) {
            if ((!e.fighter() || scout(e.type)) && !armedDefense(e.type)) continue;
            int d=d2(p,e.p);
            if (d<=36) return 10000;
            if (d<121) penalty+=121-d;
        }
        return penalty;
    }

    // A truck can keep moving and collecting while under fire. A stationary
    // watchdog alone misses those losses. Check only currently visible threats
    // and never task a miner to fight. Keep moves short so it can resume work.
    bool redirectMiner(const Unit& u,const State& s,Orders& orders,
                       const std::vector<const Unit*>& refineries,
                       std::set<MineCell>& occupied,const std::set<MineCell>& docks) {
        const V& raw=*u.raw;
        S mission=raw["mission"].string();
        if (mission=="Unload" || orders.actors.contains(u.id) ||
            escapeCooldown.contains(mineCell(u.p))) return false;
        if (mission=="Enter") {
            if (u.hp>70) return false;
            for (const auto* b:refineries) if (dist(u.p,oreDock(*b))<=2) return false;
        }
        std::vector<Point> threats;
        int nearest=10000;
        for (const auto& e:s.foes) {
            int distance=d2(u.p,e.p);
            if (distance>15*15 || !e.p.valid()) continue;
            bool heavy=armor(e.type) || armedDefense(e.type) ||
                oneof(e.type,{"YURI","YURIPR","DESO","GGI","SHK","CLEG","BORIS","TANY"});
            if (!heavy && (u.hp>80 || !e.fighter() || scout(e.type))) continue;
            threats.push_back(e.p);
            nearest=std::min(nearest,distance);
        }
        int radius=u.hp<=85?8:5;
        if (nearest>radius*radius) return false;
        auto clearance=[&](Point p) {
            int d=16*16;
            for (Point e:threats) d=std::min(d,d2(p,e));
            return d;
        };
        Point dest{num(raw["destinationX"],-1),num(raw["destinationY"],-1)};
        if (raw["moving"].boolean() &&
            (mission=="Move" || (dest.valid() && clearance(approach(u.p,dest,4))>nearest+8)))
            return false;

        // Prefer banking a partial load to a *safer* refinery. Do not send
        // another truck across a contested dock, or through nearby attackers.
        int cargo=num(raw["cargo"],-1);
        if (cargo>0 && capable(raw,"enter")) {
            const Unit* best=nullptr;
            int cost=10000;
            for (const auto* b:refineries) {
                Point pad=oreDock(*b);
                if (docks.contains(mineCell(b->p)) || reservedMines.contains(mineCell(b->p)) ||
                    oreRisk(s,pad)>0 || (u.type!="CMIN" && clearance(approach(u.p,pad,4))<=nearest)) continue;
                int d=dist(u.p,pad);
                if (d<cost) {cost=d;best=b;}
            }
            if (best && orders.add(ra_arena::request::enter(s.tick,u.id,best->id),u.id)) {
                reservedMines[mineCell(best->p)]=s.tick+12;
                escapeCooldown[mineCell(u.p)]=s.tick+12;
                return true;
            }
        }
        // Only use nearby movement offers. Prefer greater separation, then a
        // short route back to the refinery or, after its loss, the home base.
        const V* best=nullptr;
        int score=-100000;
        for (const auto& a:s.view["actions"].array()) {
            if (a["unit"].string()!=u.id || a["kind"].string()!="move") continue;
            Point p=pos(a);
            if (!p.valid() || occupied.contains(mineCell(p)) || reservedMines.contains(mineCell(p))) continue;
            int d=clearance(p);
            if (d<=nearest+4 || clearance(approach(u.p,p,2))<nearest) continue;
            int route=refineries.empty()?dist(p,home):1000;
            for (auto* b:refineries) route=std::min(route,dist(p,oreDock(*b)));
            int rank=std::min(d,100)-2*route;
            if (rank>score) {score=rank;best=&a;}
        }
        if (!best || !orders.push(*best)) return false;
        Point p=pos(*best);
        occupied.insert(mineCell(p));
        escapeCooldown[mineCell(u.p)]=s.tick+10;
        escapeCooldown[mineCell(p)]=s.tick+6;
        reservedMines[mineCell(p)]=s.tick+6;
        return true;
    }

public:
    void manageMiners(State& s,Orders& orders) {
        std::erase_if(idleMiners,[&](const auto& v){return v.second.seen<s.tick-1;});
        std::erase_if(reservedMines,[&](const auto& v){return v.second<=s.tick;});
        std::erase_if(escapeCooldown,[&](const auto& v){return v.second<=s.tick;});
        std::vector<const Unit*> refineries, idle;
        std::set<MineCell> occupied;
        for (const auto& u:s.own) {
            if (refineryReady(u)) refineries.push_back(&u);
            if (!truck(u) || !u.p.valid() || u.id.empty()) continue;
            const V& raw=*u.raw;
            occupied.insert(mineCell(u.p));
            Point dest{num(raw["destinationX"],-1),num(raw["destinationY"],-1)};
            if (dest.valid() && raw["moving"].boolean()) occupied.insert(mineCell(dest));
            auto& w=idleMiners[mineCell(u.p)];
            int cargo=num(raw["cargo"],-1);
            if (w.seen!=s.tick-1 || cargo!=w.cargo) {
                w=MineWatch{};
                w.changed=s.tick;
                w.cargo=cargo;
            }
            w.seen=s.tick;
            if (s.tick<w.next || orders.actors.contains(u.id)) continue;
            S mission=raw["mission"].string();
            if (mission=="Unload") continue;  // never break the dock handshake
            bool inactive=oneof(mission,{"Guard","Area_Guard","Sleep","None","Stop"});
            int grace=inactive?4:mission=="Enter"?48:mission=="Harvest"?32:20;
            if (raw["moving"].boolean()) grace=std::max(grace,40);
            if (s.tick-w.changed>=grace) idle.push_back(&u);
        }
        if (idle.empty() && s.foes.empty()) return;
        std::set<MineCell> docks;
        for (const Unit* b:refineries) {
            for (const auto& u:s.own) if (truck(u)) {
                const V& raw=*u.raw;
                if (raw["mission"].string()=="Unload" && dist(u.p,oreDock(*b))<=2) docks.insert(mineCell(b->p));
                if (raw["mission"].string()=="Enter" && raw["target"].string()==b->id)
                    docks.insert(mineCell(b->p));
            }
        }
        if (!s.foes.empty()) {
            for (const Unit& u:s.own) if (truck(u) && !u.id.empty() && u.p.valid() &&
                redirectMiner(u,s,orders,refineries,occupied,docks))
                idleMiners.at(mineCell(u.p)).next=s.tick+10;
        }
        if (idle.empty() || refineries.empty()) return;
        // Index the current visible samples only when there is a decision.
        // Explored terrain in fog can never supply a resource or movement order.
        std::map<MineCell,const V*> ore;
        for (const auto& c:s.view["terrain"].array()) {
            if (num(c["kind"],-1)!=5 || num(c["ore"],1)<=0 || c["obstructed"].boolean()) continue;
            Point p=pos(c);
            if (!p.valid() || occupied.contains(mineCell(p))) continue;
            auto seen=ra_arena::explored_cell_at(s.view,p.x,p.y);
            if (seen.kind>=0 && !seen.visible) continue;
            ore[mineCell(p)]=&c;
        }
        for (const Unit* truckUnit:idle) {
            const Unit& u=*truckUnit;
            if (orders.actors.contains(u.id)) continue;
            auto& w=idleMiners.at(mineCell(u.p));
            auto reserve=[&](Point p) {
                w.lastGoal=p;
                w.next=s.tick+16+std::min(w.retries,3)*8;
                ++w.retries;
                reservedMines[mineCell(p)]=s.tick+12;
            };
            auto delay=[&](){w.next=s.tick+8;};
            if (w.cargo>0) {
                // Enter is capability-gated. The refinery's current radio
                // handshake still decides admission. Back off after a refusal.
                const Unit* best=nullptr;
                int cost=100000;
                for (const Unit* b:refineries) {
                    MineCell key=mineCell(b->p);
                    if (docks.contains(key) || reservedMines.contains(key)) continue;
                    int distance=dist(u.p,oreDock(*b));
                    if ((*u.raw)["mission"].string()=="Enter" && distance<=2) continue;
                    int risk=oreRisk(s,oreDock(*b));
                    if (risk>=10000 && distance>2) continue;
                    int score=distance+risk+(b->p==w.lastGoal?30:0);
                    if (score<cost) {best=b; cost=score;}
                }
                if (best && capable(*u.raw,"enter") &&
                    orders.add(ra_arena::request::enter(s.tick,u.id,best->id),u.id)) {
                    docks.insert(mineCell(best->p));
                    reserve(best->p);
                } else delay();
                continue;
            }
            if ((*u.raw)["mission"].string()=="Enter" || w.cargo<0) {delay();continue;}
            const V* pick=nullptr;
            Point patch;
            int score=-100000;
            auto yield=[&](Point p,const V& cell,int toOre) {
                int toDock=1000;
                for (const auto* b:refineries) toDock=std::min(toDock,dist(p,oreDock(*b)));
                // Prefer gems within a reasonable round trip. A distant field
                // under visible fire should lose even to a small safe deposit.
                int value=cell["gems"].boolean()?80:40;
                value+=std::clamp(num(cell["ore"]),0,1200)/60;
                return value*100/(6+toOre+(u.type=="CMIN"?1:toDock)) -
                       oreRisk(s,p) - (p==w.lastGoal?120:0);
            };
            // Harvest has no parameterized request. Use offered IDs only.
            for (const auto& a:s.view["actions"].array()) {
                if (a["unit"].string()!=u.id || a["kind"].string()!="harvest") continue;
                Point p=pos(a);
                auto it=ore.find(mineCell(p));
                if (it==ore.end() || reservedMines.contains(it->first)) continue;
                int rank=yield(p,*it->second,dist(u.p,p));
                if (rank>score) {score=rank;pick=&a;patch=p;}
            }
            if (pick && score>0) {
                if (orders.push(*pick)) reserve(patch);
                continue;
            }
            // Offers cover a few directions within five cells. Move toward a
            // sampled deposit via a legal move ID, then look for a new harvest
            // offer after arrival. Never march a miner into unexplored terrain.
            score=0;
            pick=nullptr;
            for (const auto& [cell,raw]:ore) {
                Point p{cell.first,cell.second};
                if (reservedMines.contains(cell) || d2(u.p,p)>32*32) continue;
                int rank=yield(p,*raw,dist(u.p,p));
                if (rank>score) {score=rank;patch=p;}
            }
            if (score<=0) {delay();continue;}
            int best=d2(u.p,patch);
            for (const auto& a:s.view["actions"].array()) {
                if (a["unit"].string()!=u.id || a["kind"].string()!="move") continue;
                Point p=pos(a);
                if (!p.valid() || p==patch || occupied.contains(mineCell(p)) ||
                    reservedMines.contains(mineCell(p)) || oreRisk(s,p)>0) continue;
                int distance=d2(p,patch);
                if (distance<best) {pick=&a;best=distance;}
            }
            if (pick && orders.push(*pick)) {
                occupied.insert(mineCell(pos(*pick)));
                reserve(patch);
                // Let the truck take the deposit as soon as it arrives.
                reservedMines[mineCell(patch)]=s.tick+4;
            } else delay();
        }
    }
private:
