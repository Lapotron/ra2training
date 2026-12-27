// Included in Strategy after State. Observation history is shared by the
// intent counterfactuals of ONE seat, never by rival seats or branch decisions.
// A previous game's survey is a scouting prior, never evidence for an action.
    struct MapMemory {
        struct Tile {
            int kind=-1,lit=-1,stamp=-10000,value=0,zone=0,height=-1;
            int blocked=-1,risk=-1,prior=-1,hint=0;
            bool gem=false,reported=false;
        };
        static constexpr int stride=512;
        std::vector<Tile> tiles=std::vector<Tile>(stride*stride);
        std::vector<int> discovered,changes,prospects;
        int tick=-1,width=0,height=0,visible=0,matched=0,conflicts=0;
        std::uint64_t key=0;
        bool written=false;
        std::string file;
        static int id(Point p) {return p.y*stride+p.x;}
        static Point at(int i) {return {i%stride,i/stride};}
        static bool ground(int k) {return k==0 || k==1 || k==5 || k==6 || k==7 || k==8;}
        static std::uint64_t label(S name) {
            std::uint64_t hash=14695981039346656037ULL;
            for(unsigned char c:name) {hash^=c;hash*=1099511628211ULL;}
            return name.empty()?0:hash;
        }
        bool recognized() const {return matched>=24 && conflicts==0;}
        void load() {
            if(file.empty() || !key || width<=0 || height<=0) return;
            std::ifstream src(file);
            if(!src) throw std::runtime_error("cannot open map survey");
            std::uint64_t name;
            int w,h,x,y,k,worth;
            std::string magic;
            if(!(src>>magic) || magic!="RA2SURVEY1") throw std::runtime_error("invalid map survey");
            while(src>>name>>w>>h>>x>>y>>k>>worth) {
                if(name!=key || w!=width || h!=height) continue;
                if(!Point{x,y}.valid() || k<0 || k>11 || worth<0 || worth>2)
                    throw std::runtime_error("bad map tile");
                auto& a=tiles[id({x,y})];
                a.prior=k;a.hint=worth;
                if(worth) prospects.push_back(id({x,y}));
            }
            if(!src.eof()) throw std::runtime_error("incomplete map survey");
        }
        void reveal(Point p,int kind,bool light) {
            if(!p.valid() || kind<0 || kind>11) return;
            auto& a=tiles[id(p)];
            if(a.kind<0) {
                discovered.push_back(id(p));
                changes.push_back(id(p));
                if(a.prior>=0) {
                    if(kind==a.prior) ++matched;
                    else ++conflicts;
                }
            }
            a.kind=kind;
            if(light && a.lit!=tick) {a.lit=tick;++visible;}
        }
        void observe(const State& s,const Cache& cache) {
            if(s.tick==tick) return;
            if(tick<0) {
                const auto& m=cache.info()["map"];
                key=label(m["name"].string());
                width=num(m["width"]);height=num(m["height"]);
                load();
            }
            tick=s.tick;
            // Refresh recent firing arcs independently of the terrain cadence.
            for(const auto& e:s.foes) {
                int r=minerThreat(e);
                if(!r || !e.p.valid()) continue;
                if(e.type=="DRON") r=12;
                int end=tick+(e.building()?36:5);
                for(int y=std::max(0,e.p.y-r);y<=std::min(511,e.p.y+r);++y)
                    for(int x=std::max(0,e.p.x-r);x<=std::min(511,e.p.x+r);++x)
                        if(d2(e.p,{x,y})<=r*r) {
                            auto& a=tiles[id({x,y})];
                            a.risk=std::max(a.risk,end);
                        }
            }
            if(tick%4 && !discovered.empty()) return;
            visible=0;
            const auto& rows=s.view["exploredTerrain"];
            for(const auto& row:rows.array()) {
                int x=num(row["x"],-1),y=num(row["y"],-1);
                for(char c:row["cells"].string()) {
                    auto cell=ra_arena::decode_explored_cell(c);
                    reveal({x++,y},cell.kind,cell.visible);
                }
            }
            for(const auto& c:s.view["terrain"].array()) {
                Point p=pos(c);
                if(!p.valid()) continue;
                auto& a=tiles[id(p)];
                int k=num(c["kind"],-1);
                if(!rows.is_array()) reveal(p,k,true);
                if(a.lit!=tick || k<0) continue;
                a.stamp=tick;
                a.value=k==5?std::clamp(num(c["ore"]),0,2000):0;
                a.gem=a.value && c["gems"].boolean();
                if(a.value && !a.reported) {changes.push_back(id(p));a.reported=true;}
                a.blocked=(!(num(c["passable"],ground(k)?2:0)&2) || c["obstructed"].boolean() ||
                           !c["object"].string().empty())?tick+7:-1;
                a.height=num(c["height"],-1);
                const auto& zones=c["zones"].array();
                a.zone=zones.size()>1?num(zones[1]):0;
            }
        }
        void publish(std::ostream& out) {
            if(!written) {out<<"RA2SURVEY1\n";written=true;}
            for(int i:changes) {
                auto p=at(i);
                const auto& t=tiles[i];
                out<<key<<' '<<width<<' '<<height<<' '<<p.x<<' '<<p.y<<' '<<t.kind<<' '
                   <<(t.gem?2:t.value?1:0)<<'\n';
            }
            if(!changes.empty()) out.flush();
            changes.clear();
        }
        bool safe(Point p) const {
            if(!p.valid()) return false;
            const auto& t=tiles[id(p)];
            return ground(t.kind) && t.blocked<tick && t.risk<tick;
        }
        bool linked(Point p,Point q) const {
            if(!safe(q)) return false;
            const auto &a=tiles[id(p)], &b=tiles[id(q)];
            return (!a.zone || !b.zone || a.zone==b.zone) &&
                (a.height<0 || b.height<0 || std::abs(a.height-b.height)<=1);
        }
        // One flood per group. Bound the search by the L1 ball instead of
        // invoking the engine or building a separate path per candidate.
        template<class Visit>
        void flood(Point source,int radius,Visit visit) const {
            if(!source.valid() || radius<1 || radius>32) return;
            constexpr int side=67, origin=33*side+33;
            std::array<unsigned char,side*side> seen{};
            std::array<int,1+2*32*33> queue;
            int read=0,end=1;
            seen[origin]=1;queue[0]=origin;
            for(int cost=0;read<end;++cost) {
                int stop=end;
                while(read<stop) {
                    int n=queue[read++];
                    Point p{source.x+n%side-33,source.y+n/side-33};
                    if(cost) visit(p,cost);
                    if(cost==radius) continue;
                    for(int j:{n+1,n-1,n+side,n-side}) {
                        if(seen[j]) continue;
                        Point q{source.x+j%side-33,source.y+j/side-33};
                        if(!linked(p,q)) continue;
                        seen[j]=1;queue[end++]=j;
                    }
                }
            }
        }
        Point scouting(Point home,Point dog,bool edge) const {
            Point best;
            int high=0;
            // Remembered deposits can only draw a scout, never a miner.
            if(recognized()) for(int i:prospects) {
                const auto& tile=tiles[i];
                Point p=at(i);
                if(tile.hint!=2 || tile.kind>=0 || tile.risk>=tick || d2(home,p)>26*26) continue;
                int score=tile.hint*80-dist(p,dog)*3-dist(p,home);
                if(score>high) {best=p;high=score;}
            }
            if(best.valid() || !edge) return best;
            // Explore the reachable edge, prioritizing extensions of an
            // observed vein. Exclude already surveyed dead ends.
            flood(dog,22,[&](Point p,int cost) {
                if(cost<=4 || d2(home,p)>22*22) return;
                int unseen=0, rich=0;
                for(int dy:{-4,-2,0,2,4}) for(int dx:{-4,-2,0,2,4}) {
                    Point q{p.x+dx,p.y+dy};
                    if(!q.valid() || (width>0 && height>0 &&
                       (std::abs(q.x-q.y)>width-2 || q.x+q.y<=width || q.x+q.y>width+2*height-2))) continue;
                    const auto& t=tiles[id(q)];
                    unseen+=t.kind<0;
                    if(t.value && tick-t.stamp<=32) rich+=t.gem?4:1;
                }
                if(unseen<4) return;
                int score=unseen*7+std::min(4,rich)*12-cost*2;
                if(score>high) {high=score;best=p;}
            });
            return best;
        }
        Point flank(Point from,Point objective) const {
            if(!from.valid() || !objective.valid() || d2(from,objective)<18*18) return {};
            bool obstruction=false;
            for(int i=2;i<=14;++i) {
                Point p=approach(from,objective,i);
                const auto& t=tiles[id(p)];
                if(t.risk>=tick || (t.kind>=0 && !safe(p)) ||
                   (t.kind<0 && recognized() && t.prior>=0 && !ground(t.prior))) {obstruction=true;break;}
            }
            if(!obstruction) return {};
            int best=-100000;
            Point via;
            flood(from,16,[&](Point p,int cost) {
                if(cost<6 || d2(from,p)<25) return;
                int progress=dist(from,objective)-dist(p,objective);
                if(progress<3) return;
                int space=0;
                for(int dy=-1;dy<=1;++dy) for(int dx=-1;dx<=1;++dx)
                    space+=safe({p.x+dx,p.y+dy});
                if(space<5) return;
                int score=progress*10+space*6-cost*4;
                if(score>best) {best=score;via=p;}
            });
            return via;
        }
    };
    std::shared_ptr<MapMemory> atlas;
    Point columnVia,viaGoal;
    int nextRoute=-1;
public:
    int mapFlanks=0,mapDispatches=0,mapSurveys=0;
    void mapPolicy(const std::string& prior="") {
        atlas=std::make_shared<MapMemory>();
        atlas->file=prior;
        gemScout=gemPolicy=minerGuard=true;
    }
    void mapReport(std::ofstream& log,std::ofstream& survey,int frame) {
        if(!atlas) throw std::runtime_error("map log requires --map-policy");
        if(log.is_open()) log<<frame<<','<<atlas->discovered.size()<<','<<atlas->visible<<','
                   <<atlas->recognized()<<','<<atlas->matched<<','<<atlas->conflicts<<','
                   <<mapSurveys<<','<<mapDispatches<<','<<mapFlanks<<'\n';
        if(survey.is_open()) atlas->publish(survey);
    }
private:
