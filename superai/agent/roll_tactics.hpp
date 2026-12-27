// Inside Strategy. Use a literal Move beyond the last infantry cell. AttackMove
// stops to fire. Only the exit coordinate and callback number persist.
private:
#include "roll_values.hpp"
    int rollTick=-100;
    Point rollExit;
    static int footIndex(const Unit& e) {
        if (e.category!="infantry" || e.id.empty() || e.hp<=0 || !e.p.valid() ||
            num((*e.raw)["veterancy"])>=2 || (*e.raw)["parasite"].boolean()) return -1;
        // Opponent deploy state may be unavailable. Exclude both stances of
        // Guardian GIs and every unfamiliar or crush-resistant infantry type.
        return e.type=="E1"?0:e.type=="E2"?1:e.type=="INIT"?2:e.type=="FLAKT"?3:-1;
    }

    static bool rollThreat(const State& s, Point start, Point exit) {
        int nearby=0;
        for (const auto& e:s.foes) {
            if (!e.p.valid() || e.hp<=0) continue;
            const int r=std::min(d2(e.p,start),d2(e.p,exit));
            if (e.building()) {
                if (armedDefense(e.type) && r<=15*15) return true;
                if (r<=4 || (num((*e.raw)["occupants"])>0 && r<=100)) return true;
            } else if (r<=100 && (footIndex(e)<0 || ++nearby>5)) return true;
        }
        return false;
    }

    static bool clearTrack(const State& s, TerrainLookup& terrain, Point start, Point step, int length) {
        int zone=-1;
        for (int i=1; i<=length; ++i) {
            Point p{start.x+i*step.x,start.y+i*step.y};
            if (!p.valid()) return false;
            const auto* tile=terrain.sample(p.x,p.y);
            if (!tile || !(num((*tile)["passable"])&2) || (*tile)["obstructed"].boolean()
                || num((*tile)["bridgeDeck"]) || !(*tile)["object"].string().empty()
                || !(*tile)["overlay"].string().empty()) return false;
            const auto seen=terrain.explored(p.x,p.y);
            if (seen.kind>=0 && !seen.visible) return false;
            const auto& zones=(*tile)["zones"].array();
            if (zones.size()>1) {
                int z=num(zones[1],-1);
                if (zone>=0 && z!=zone) return false;
                zone=z;
            }
            for (const auto& a:s.own) if (!a.aerial() && a.p==p) return false;
            for (S key:{"allies","neutralBuildings"})
                for (const auto& a:s.view[key].array()) if (pos(a)==p) return false;
            for (const auto& e:s.foes) if (e.p==p && (i==length || footIndex(e)<0)) return false;
        }
        return true;
    }

    void rollInfantry(const State& s, Orders& orders, const std::vector<const Unit*>& tanks,
                      bool retreat, const Unit* raid) {
        if (!battlePolicy || !rollPolicy || retreat) return;
        const int age=s.tick-rollTick;
        if (age<7) {
            // Reidentify by the observed destination. Never retain a unit alias.
            for (auto* u:tanks) {
                const auto& raw=*u->raw;
                if (u->hp<55 || infestedTank(*u) || !oneof(u->type,{"HTNK","APOC"}) ||
                    d2(u->p,rollExit)>50 || u->p==rollExit ||
                    !(raw["moving"].boolean() || raw["mission"].string()=="Move") ||
                    num(raw["destinationX"],-1)!=rollExit.x || num(raw["destinationY"],-1)!=rollExit.y)
                    continue;
                if (!rollThreat(s,u->p,rollExit)) orders.actors.insert(u->id);
                return;
            }
            if (age<4) return;
        }
        if (!s.enemyInf || int(orders.out.size())>=orders.cap) return;
        const Unit* best=nullptr;
        int rank=0;
        Point goal;
        TerrainLookup terrain(s.view);
        for (auto* u:tanks) {
            const auto& raw=*u->raw;
            if (u->hp<70 || u->category!="vehicle" || !oneof(u->type,{"HTNK","APOC"}) ||
                infestedTank(*u) || orders.actors.contains(u->id) ||
                (!capable(raw,"move") && !capable(raw,"march"))) continue;
            // At most eight candidate rays per tank. Group nearby infantry
            // into cells once, scoring only the first contiguous run per ray.
            int cells[8][5]{};
            int around=0;
            static constexpr Point dirs[]={{1,0},{1,1},{0,1},{-1,1},{-1,0},{-1,-1},{0,-1},{1,-1}};
            for (const auto& e:s.foes) {
                int index=footIndex(e);
                if(index<0) continue;
                int dx=e.p.x-u->p.x,dy=e.p.y-u->p.y,n=std::max(std::abs(dx),std::abs(dy));
                if (n==0 || n>5) continue;
                ++around;
                if (dx && dy && std::abs(dx)!=std::abs(dy)) continue;
                int dir=dx>0?(dy>0?1:dy<0?7:0):dx<0?(dy>0?3:dy<0?5:4):(dy>0?2:6);
                cells[dir][n-1]=1+index;
            }
            if (!around) continue;
            for(int j=0;j<8;++j) {
                int n=1;
                while (n<=4 && !cells[j][n-1]) ++n;
                if (n>4) continue;
                int depth=1;
                while (n+depth<=5 && cells[j][n+depth-1]) ++depth;
                if (depth>3 || n+depth>5) continue;
                Point dir=dirs[j];
                Point end{u->p.x+dir.x*(n+depth),u->p.y+dir.y*(n+depth)};
                if (!end.valid() || (raid && d2(end,raid->p)>64)) continue;
                auto rejected=avoid.find({end.x,end.y});
                if (rejected!=avoid.end() && rejected->second>s.tick) continue;
                int width=std::clamp(around-depth+1,1,4-depth);
                int gain=rollValues[u->type=="APOC"][cells[j][n-1]-1][n-1][depth-1][width-1][j%2];
                if (gain<150 || gain+u->hp<=rank || rollThreat(s,u->p,end) ||
                    !clearTrack(s,terrain,u->p,dir,n+depth)) continue;
                best=u; goal=end; rank=gain+u->hp;
            }
        }
        if (!best) return;
        auto cmd=capable(*best->raw,"move")
            ? ra_arena::request::move(s.tick,best->id,goal.x,goal.y)
            : ra_arena::request::march(s.tick,best->id,goal.x,goal.y);
        int i=int(orders.out.size());
        if (orders.add(cmd,best->id)) {
            pendingMoves[i]=rollExit=goal;
            rollTick=s.tick;
            ++rollOrders;
        }
    }
public:
    bool rollPolicy=true;
    int rollOrders=0;
    void logRoll(std::ostream& log, int tick, int frame) const {
        if (rollTick==tick) log<<frame<<','<<rollExit.x<<','<<rollExit.y<<'\n'<<std::flush;
    }
private:
