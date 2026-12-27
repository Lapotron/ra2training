// Included inside Strategy by field_combat.hpp. A normal Move crosses the
// infantry's cell. Attack-move may stop to fire before making contact.
private:
    int crushTick=-100;
    Point crushExit;

    static bool crushableFoot(const Unit& e) {
        // Conservative stock allowlist. A deployed GI is still crushable,
        // a deployed Guardian GI isn't. Avoid either stance of GGI.
        return e.category=="infantry" && oneof(e.type,{"E1","E2","FLAKT","INIT"}) &&
               num((*e.raw)["veterancy"])<2 && !(*e.raw)["parasite"].boolean();
    }

    bool crushLane(const State& s,Point start,Point step,int length) const {
        std::array<Point,4> path;
        for (int i=0;i<length;++i) {
            Point p{start.x+(i+1)*step.x,start.y+(i+1)*step.y};
            if (!p.valid()) return false;
            auto seen=ra_arena::explored_cell_at(s.view,p.x,p.y);
            if (seen.kind>=0 && !seen.visible) return false;
            for (const auto& u:s.own) if (u.p==p && !u.aerial()) return false;
            for (S key:{"allies","neutralBuildings"})
                for (const auto& u:s.view[key].array()) if (pos(u)==p) return false;
            path[i]=p;
        }
        // The live sample carries the Track bit, terrain objects and static
        // obstructions. Explored ground alone cannot confirm a crossing.
        int found=0;
        for (const auto& c:s.view["terrain"].array()) {
            Point p=pos(c);
            for (int i=0;i<length;++i) if (p==path[i]) {
                if (!(num(c["passable"])&2) || c["obstructed"].boolean() ||
                    num(c["bridgeDeck"]) || !c["object"].string().empty()) return false;
                found|=1<<i;
                if (found==(1<<length)-1) return true;
            }
        }
        return false;
    }

    const Unit* fieldCrush(const State& s,Orders& orders,const std::vector<const Unit*>& group,
                           const Unit* raid) {
        if (!s.enemyInf || s.tick<fieldRecover || (raid && !crushableFoot(*raid))) return nullptr;
        // Don't cancel a crossing with an attack order on the next callback.
        // Only current movement and destination identify the maneuver.
        if (s.tick-crushTick<8) {
            if (s.tick-crushTick<=4) for (const Unit* u:group) {
                const V& raw=*u->raw;
                if (!oneof(u->type,{"HTNK","APOC"}) || u->hp<55 || !raw["moving"].boolean() ||
                    num(raw["destinationX"],-1)!=crushExit.x || num(raw["destinationY"],-1)!=crushExit.y ||
                    d2(u->p,crushExit)>32) continue;
                for (const auto& e:s.foes)
                    if (e.p.valid() && d2(e.p,crushExit)<=10*10 && !crushableFoot(e)) return nullptr;
                return u;
            }
            return nullptr;
        }
        if (int(orders.out.size())+1>=orders.cap) return nullptr;
        const Unit* best=nullptr;
        int score=0, length=0;
        Point step, exit;
        for (auto* u:group) {
            if (!oneof(u->type,{"HTNK","APOC"}) || u->hp<70 || u->category!="vehicle" ||
                (!capable(*u->raw,"move") && !capable(*u->raw,"march"))) continue;
            for (const auto& victim:s.foes) {
                if (!crushableFoot(victim) || !victim.p.valid()) continue;
                int dx=victim.p.x-u->p.x,dy=victim.p.y-u->p.y;
                int n=std::max(std::abs(dx),std::abs(dy));
                // Short cardinal or diagonal lanes through cell centers.
                if (!n || n>3 || (dx && dy && std::abs(dx)!=std::abs(dy))) continue;
                Point dir{dx/n,dy/n}, end{victim.p.x+dir.x,victim.p.y+dir.y};
                if (!end.valid() || (d2(u->p,home)<=17*17 && d2(end,home)>17*17)) continue;
                if (raid && d2(victim.p,raid->p)>6*6) continue;
                auto blocked=avoid.find({end.x,end.y});
                if (blocked!=avoid.end() && blocked->second>s.tick) continue;
                int cluster=0, hostiles=0;
                bool unsafe=false, mine=false;
                for (const auto& e:s.foes) {
                    if (!e.p.valid()) continue;
                    int range=std::min({d2(e.p,u->p),d2(e.p,end),d2(e.p,victim.p)});
                    if (e.p==end || (armedDefense(e.type) && range<=15*15)) {unsafe=true; break;}
                    if (range>9*9 || e.building()) continue;
                    if (!crushableFoot(e) || ++hostiles>4) {unsafe=true; break;}
                    cluster+=d2(victim.p,e.p)<=4;
                }
                if (unsafe) continue;
                for (const auto& a:s.own) if (miner(a.type) && a.p.valid() && d2(victim.p,a.p)<=6*6)
                    {mine=true;break;}
                if (!mine && cluster<2) continue;
                int rank=200*int(mine)+30*cluster-20*n+u->hp;
                if (rank>score) {score=rank;best=u;step=dir;length=n+1;exit=end;}
            }
        }
        if (!best || !crushLane(s,best->p,step,length)) return nullptr;
        int index=int(orders.out.size());
        auto cmd=capable(*best->raw,"move")
            ? ra_arena::request::move(s.tick,best->id,exit.x,exit.y)
            : ra_arena::request::march(s.tick,best->id,exit.x,exit.y);
        if (!orders.add(cmd,best->id)) return nullptr;
        pendingMoves[index]=crushExit=exit;
        crushTick=s.tick;
        return best;
    }
