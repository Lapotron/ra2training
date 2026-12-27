// Inside Strategy. Store only public coordinates, nominal bales and observation
// time. Unit aliases and candidate identifiers live for just one callback.
public:
    bool traceGems=false,gemScout=false;
    struct GemStats {
        int visible=0,reachable=0,orders=0,stages=0,diversions=0;
        int onGems=0,onOre=0,gemPickups=0,orePickups=0;
    } gemStats;
private:
    struct SurveyedGem {Point p;int tick,bales;};
    std::vector<SurveyedGem> gemMemory;
    Point surveyPoint;
    int surveyUntil=-1,surveyStops=0,surveySent=-10;
    // Keep one scout searching for the enemy. A spare dog checks unexplored
    // cells around the yard before normal scouting resumes. No new unit buys.
    void surveyHome(const State& s,const Cache& cache,Orders& orders) {
        if(s.tick>=240 || lastBase.valid() || !home.valid() || !s.view["exploredTerrain"].is_array()) return;
        if(int(orders.out.size())+3>=orders.cap) return;
        const Unit* dog=nullptr;
        int free=0;
        for(const auto& u:s.own) if(scout(u.type) && u.hp>=70 && u.p.valid() && !u.id.empty() &&
                !orders.actors.contains(u.id) && capable(*u.raw,"march") &&
                (*u.raw)["target"].string().empty()) {
            ++free;
            if(!dog || d2(u.p,home)<d2(dog->p,home)) dog=&u;
        }
        if(free<2 || !dog || d2(dog->p,home)>22*22) return;
        for(const auto& g:gemMemory) if(d2(g.p,home)<=18*18) return;
        for(const auto& e:s.foes) if(e.p.valid() &&
            (d2(e.p,dog->p)<14*14 || d2(e.p,home)<23*23)) return;
        TerrainLookup land(s.view);
        // Reserve a fourth, reachable frontier if the initial sweep failed.
        // after sight covers the current point, or a short route times out.
        if(!surveyPoint.valid() || s.tick>=surveyUntil ||
           (surveyStops>3 ? d2(dog->p,surveyPoint)<=4 : land.explored(surveyPoint.x,surveyPoint.y).kind>=0) ||
           (avoid.contains({surveyPoint.x,surveyPoint.y}) &&
            avoid.at({surveyPoint.x,surveyPoint.y})>s.tick)) {
            if(surveyStops>=(atlas?4:3)) return;
            int best=-100000;
            surveyPoint={};
            const auto& map=cache.info()["map"];
            int w=num(map["width"]),h=num(map["height"]);
            // Check the public map boundary and the amount of unobserved
            // ground around each possible stop. Unknown deposits add no bonus.
            for(int i=0;i<16;++i) {
                double a=i*0.392699081698724;
                Point p{home.x+int(std::round(14*std::cos(a))),home.y+int(std::round(14*std::sin(a)))};
                if(!p.valid() || land.explored(p.x,p.y).kind>=0) continue;
                if(w && h && (std::abs(p.x-p.y)>w-6 || p.x+p.y<=w+6 || p.x+p.y>w+2*h-8)) continue;
                if(auto it=avoid.find({p.x,p.y});it!=avoid.end() && it->second>s.tick) continue;
                int unknown=0;
                for(int dx:{-4,-2,0,2,4}) for(int dy:{-4,-2,0,2,4})
                    unknown+=land.explored(p.x+dx,p.y+dy).kind<0;
                int score=unknown*5-dist(p,dog->p)*3+dist(p,center);
                if(score>best) {best=score;surveyPoint=p;}
            }
            if(atlas) {
                Point next=atlas->scouting(home,dog->p,!surveyPoint.valid() || surveyStops>=3);
                if(next.valid() && (!avoid.contains({next.x,next.y}) || avoid.at({next.x,next.y})<=s.tick)) {
                    surveyPoint=next;
                    ++mapSurveys;
                }
            }
            if(!surveyPoint.valid()) {surveyStops=atlas?4:3;return;}
            ++surveyStops;surveyUntil=s.tick+28;surveySent=-10;
        }
        const auto& raw=*dog->raw;
        Point current{num(raw["destinationX"],-1),num(raw["destinationY"],-1)};
        if(s.tick-surveySent<4 || (raw["moving"].boolean() && current.valid() && d2(surveyPoint,current)<=4)) {
            orders.actors.insert(dog->id);
            return;
        }
        const int index=int(orders.out.size());
        if(orders.add(ra_arena::request::march(s.tick,dog->id,surveyPoint.x,surveyPoint.y),dog->id)) {
            pendingMoves[index]=surveyPoint;
            surveySent=s.tick;
        }
    }
    static int mineral(const V* c) {
        if(!c || num((*c)["kind"],-1)!=5 || num((*c)["ore"],1)<=0) return 0;
        return (*c)["gems"].boolean()?2:1;
    }
    static bool inSight(TerrainLookup& land,Point p) {
        auto cell=land.explored(p.x,p.y);
        return cell.kind<0 || cell.visible;
    }
    // A survey may be truncated. A positive observation expires after 16
    // callbacks. A fresh, depleted sample supersedes it immediately.
    void surveyGems(const State& s,TerrainLookup& land) {
        const bool update=gemPolicy && s.tick%4==0;
        std::vector<SurveyedGem> current;
        for(const auto& c:s.view["terrain"].array()) {
            if(!c["gems"].boolean() || mineral(&c)!=2) continue;
            Point p=pos(c);
            if(!p.valid() || !inSight(land,p)) continue;
            ++gemStats.visible;
            if(update && !c["obstructed"].boolean() && (num(c["passable"],2)&2))
                current.push_back({p,s.tick,std::clamp(num(c["ore"],200)/50,1,40)});
        }
        if(!update) return;
        for(auto g:gemMemory) if(s.tick-g.tick<=16 && !land.sample(g.p.x,g.p.y)
                && land.explored(g.p.x,g.p.y).visible) current.push_back(g);
        gemMemory.swap(current);
    }
    void countBales(TerrainLookup& land,MinerWatch& w,const Unit& u,int cargo,bool matched) {
        int kind=inSight(land,u.p)?mineral(land.sample(u.p.x,u.p.y)):0;
        gemStats.onGems+=kind==2;
        gemStats.onOre+=kind==1;
        // Consecutive, unambiguous stationary observations only. The last
        // bale can consume the cell, hence use its prior classification.
        if(matched && u.p==w.p && w.cargo>=0 && cargo>w.cargo && cargo<=40) {
            if(w.resource==2) gemStats.gemPickups+=cargo-w.cargo;
            if(w.resource==1) gemStats.orePickups+=cargo-w.cargo;
        }
        w.resource=kind;
    }
    struct GemOrder {Point patch,pad;const V* action=nullptr;};
    template<class Safety,class Route>
    GemOrder pickGems(const State& s,TerrainLookup& land,const Unit& u,MinerWatch& w,
                      const std::vector<const Unit*>& docks,Safety& clearance,Route& clearRoute,
                      const std::set<std::pair<int,int>>& reserved) {
        constexpr int radius=28, stride=2*radius+3, origin=(radius+1)*(stride+1);
        const auto& raw=*u.raw;
        const bool moving=raw["moving"].boolean();
        const Point dest{num(raw["destinationX"],-1),num(raw["destinationY"],-1)};
        const int now=s.tick;
        w.surveyAfter=now+(w.staged?1:4);
        if(!moving && raw["mission"].string()=="Harvest" && w.idle<12 &&
           mineral(land.sample(u.p.x,u.p.y))) return {};
        if(!w.staged && moving && dest.valid() &&
           mineral(land.sample(dest.x,dest.y))==2) return {};
        // Arena offers eight directions at radii 1, 3 and 5. Index all of
        // this truck's current offers once, even for a dense gem field.
        std::array<const V*,121> offers{};
        auto slot=[&](Point p) {
            int dx=p.x-u.p.x,dy=p.y-u.p.y;
            return std::abs(dx)>5 || std::abs(dy)>5?-1:60+dx+11*dy;
        };
        for(const auto& a:s.view["actions"].array())
            if(a["unit"].string()==u.id && a["kind"].string()=="harvest") {
                int index=slot(pos(a));
                if(index>=0) offers[index]=&a;
            }
        auto offered=[&](Point p)->const V* {
            int index=slot(p);
            return index<0?nullptr:offers[index];
        };
        auto adjacent=[&](Point p,const V* c) {
            if(!c || d2(p,u.p)>2 || !(*c)["object"].string().empty()) return false;
            auto* under=land.sample(u.p.x,u.p.y);
            if(under) {
                const auto& lhs=(*under)["zones"].array();
                const auto& rhs=(*c)["zones"].array();
                if(lhs.size()>1 && rhs.size()>1 && num(lhs[1])>0 && num(rhs[1])>0 &&
                   num(lhs[1])!=num(rhs[1])) return false;
                int h=num((*under)["height"],-1),k=num((*c)["height"],-1);
                if(h>=0 && k>=0 && std::abs(h-k)>1) return false;
            }
            if(d2(p,u.p)==2) {
                auto shut=[&](int x,int y) {
                    const auto* tile=land.sample(x,y);
                    return tile && ((*tile)["obstructed"].boolean() || !(num((*tile)["passable"],2)&2));
                };
                if(shut(p.x,u.p.y) && shut(u.p.x,p.y)) return false;
            }
            return true;
        };
        auto claimed=[&](Point p) {
            if(reserved.contains({p.x,p.y})) return true;
            for(const auto& old:lastMiners)
                if(old.gem==p && old.claimUntil>=now && w.gem!=p && old.cargo==0) return true;
            for(const auto& truck:s.own) if(&truck!=&u && miner(truck.type)) {
                if(truck.p==p) return true;
                const auto& data=*truck.raw;
                if(data["moving"].boolean() && num(data["destinationX"],-1)==p.x &&
                   num(data["destinationY"],-1)==p.y) return true;
            }
            return false;
        };
        if(w.staged && w.gem.valid()) {
            // Reacquire the host's harvest capability even if the truck was
            // snapped to a slightly different staging cell by native pathing.
            auto p=w.gem;
            auto* c=land.sample(p.x,p.y);
            if((c && (mineral(c)!=2 || (*c)["obstructed"].boolean() || !(num((*c)["passable"],2)&2)))
               || !inSight(land,p) || clearance(p)<=0 || !clearRoute(u.p,p,1) || claimed(p)) {
                w.gem={};w.staged=false;
            } else {
                if(adjacent(p,c)) if(const V* a=offered(p)) {
                    ++gemStats.reachable;
                    return {p,p,a};
                }
                if((moving && w.fixed<10) || now-w.sent<3) return {};
                w.staged=false;w.gem={};
                w.surveyAfter=now+12;
                return {};
            }
        }
        if(now-w.sent<4) return {};
        // A long native route around a ridge can run straight through a gem
        // field. The outward leg has already been paid for. At adjacency,
        // a fresh host offer can outlive the surrounding terrain samples.
        if(moving && dest.valid() && d2(u.p,dest)>64) {
            const V* nearest=nullptr;
            Point patch;
            int bestValue=0;
            for(const V* action:offers) {
                if(!action) continue;
                Point p=pos(*action);
                if(!p.valid() || d2(u.p,p)>2 || claimed(p) || clearance(p)<=0 || !inSight(land,p)) continue;
                auto* c=land.sample(p.x,p.y);
                if(mineral(c)!=2 || (*c)["obstructed"].boolean() || !(num((*c)["passable"],2)&2) ||
                   !adjacent(p,c)) continue;
                int value=num((*c)["ore"],200);
                if(value<100 || value<=bestValue) continue;
                bool delivery=false;
                for(const auto* b:docks) {
                    Point pad{b->p.x+4,b->p.y+1};
                    if(pad.valid() && clearance(pad)>0 && clearRoute(p,pad,1)) {delivery=true;break;}
                }
                if(delivery) {nearest=action;patch=p;bestValue=value;}
            }
            if(nearest) {++gemStats.reachable;return {patch,patch,nearest};}
        }
        if(gemMemory.empty()) return {};
        bool nearby=false;
        for(auto g:gemMemory) if(d2(g.p,u.p)<=radius*radius) {nearby=true;break;}
        if(!nearby) return {};

        // One flood for every ore and gem candidate. Coordinates are relative
        // to the truck. Only visible, traversable cells participate. Missing
        // terrain samples may describe a corridor, never a fresh deposit.
        struct Cell {
            int distance=-1,zone=-1,height=-1,bales=0;
            bool gem=false,live=false,open=false;
        };
        std::array<Cell,stride*stride> cells{};
        std::array<int,1+2*radius*(radius+1)> queue;
        auto index=[&](Point p){return origin+p.x-u.p.x+stride*(p.y-u.p.y);};
        auto point=[&](int i){return Point{u.p.x+i%stride-radius-1,u.p.y+i/stride-radius-1};};
        auto sample=[&](int i) {
            auto& t=cells[i];
            Point p=point(i);
            if(!p.valid() || clearance(p)<=0) return;
            auto sight=land.explored(p.x,p.y);
            if(sight.kind>=0 && !sight.visible) return;
            auto* c=land.sample(p.x,p.y);
            int kind=c?num((*c)["kind"],-1):sight.kind;
            bool road=kind==0 || kind==1 || kind==5 || kind==6 || kind==7 || kind==8;
            if(c) {
                if(!(num((*c)["passable"],road?2:0)&2) || (*c)["obstructed"].boolean()
                        || !(*c)["object"].string().empty()) return;
                t.live=true;
                t.height=num((*c)["height"],-1);
                const auto& zones=(*c)["zones"].array();
                if(zones.size()>1) t.zone=num(zones[1],-1);
                if(mineral(c)) {
                    t.gem=(*c)["gems"].boolean();
                    t.bales=std::clamp(num((*c)["ore"],t.gem?200:100)/(t.gem?50:25),1,40);
                }
            } else if(!sight.visible || !road) return;
            t.open=true;
        };
        sample(origin);
        cells[origin].distance=0;
        queue[0]=origin;
        int end=1;
        for(int read=0;read<end;++read) {
            int i=queue[read];
            const auto& a=cells[i];
            if(a.distance>=radius) continue;
            for(int j:{i+1,i-1,i+stride,i-stride}) {
                auto& b=cells[j];
                if(b.distance==-1) {sample(j);b.distance=-2;}
                if(!b.open || b.distance>=0 ||
                   (a.zone>0 && b.zone>0 && a.zone!=b.zone) ||
                   (a.height>=0 && b.height>=0 && std::abs(a.height-b.height)>1)) continue;
                b.distance=a.distance+1;
                queue[end++]=j;
            }
        }
        for(auto g:gemMemory) if(d2(g.p,u.p)<=radius*radius && now-g.tick<=16) {
            auto& t=cells[index(g.p)];
            if(t.distance>0 && !t.live) {
                t.gem=true;
                t.bales=std::max(1,g.bales-(now-g.tick)/4);
            }
        }
        // Rank expected payload per trip. A cluster can fill part or all
        // of a 40-bale hold. Remaining capacity is valued at ordinary ore.
        // Compare against a nearby ordinary run before diverting a miner.
        int normal=0, best=0;
        GemOrder plan;
        for(int read=1;read<end;++read) {
            int i=queue[read];
            const auto& t=cells[i];
            if(!t.bales) continue;
            Point p=point(i);
            int back=10000;
            for(const auto* dockBuilding:docks) {
                Point pad{dockBuilding->p.x+4,dockBuilding->p.y+1};
                if(!pad.valid() || clearance(pad)<=0 || !clearRoute(p,pad,1)) continue;
                int cost=dist(p,pad)+1;
                if(d2(u.p,pad)<=4) cost=std::max(cost,t.distance-1);
                back=std::min(back,cost);
            }
            if(back>radius && (back==10000 || t.distance>5 || !t.live)) continue;
            int trip=30+t.distance+back;
            if(!t.gem) {
                normal=std::max(normal,100000/trip);
                continue;
            }
            if(claimed(p) || !clearRoute(u.p,p,1)) continue;
            const V* a=t.live?offered(p):nullptr;
            Point pad=p;
            if(!a) {
                if(!capable(raw,"march") || t.distance<=1) continue;
                int closest=t.distance;
                for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx) {
                    int j=i+dx+dy*stride;
                    const auto& m=cells[j];
                    if(!m.live || m.distance<=0 || m.distance>=closest ||
                       (m.zone>0 && t.zone>0 && m.zone!=t.zone) ||
                       (m.height>=0 && t.height>=0 && std::abs(m.height-t.height)>1) ||
                       m.bales || claimed(point(j)) || !clearRoute(u.p,point(j),1)) continue;
                    pad=point(j);closest=m.distance;
                }
                if(pad==p) continue;
                trip+=2;
            }
            ++gemStats.reachable;
            int rich=0;
            for(int dy=-2;dy<=2;++dy) for(int dx=-2;dx<=2;++dx) {
                int j=i+dx+dy*stride;
                if(j<0 || j>=int(cells.size()) || std::abs(j%stride-i%stride)>2) continue;
                auto& m=cells[j];
                if(m.distance>=0 && m.gem) rich+=m.bales;
            }
            for(const auto& nearbyTruck:s.own) if(&nearbyTruck!=&u && miner(nearbyTruck.type) &&
                 d2(p,nearbyTruck.p)<=4) {rich-=10;trip+=3;}
            if(rich<=0) continue;
            int score=(100000+2500*std::min(40,rich))/trip;
            if(!t.live) score=score*9/10;
            if(score>best) {best=score;plan={p,pad,a};}
        }
        // Require a clear advantage before cancelling a native ore run.
        if(best*100<normal*(moving?110:104)) return {};
        return plan;
    }
