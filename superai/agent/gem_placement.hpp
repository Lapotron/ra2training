// Included inside Strategy. One local survey per ready Soviet refinery.
// Only the present player's live terrain samples and contacts participate.
    struct GemPlacement {
        static constexpr int reach=14;
        struct Tile {
            enum {Danger=-2, Blocked=-1, Unknown=0, Open=1};
            int state=Unknown, height=-1, zone=0, worth=0, seen=0;
            bool live=false;
        };
        std::vector<Tile> grid;
        int left=512, top=512, width=0, stamp=0;
        const State& s;

        int index(Point p) const {return (p.y-top)*width+p.x-left;}

        GemPlacement(const State& state,TerrainLookup& ground,bool battle,const MapMemory* atlas=nullptr):s(state) {
            // Cache only the bounding box of the offered queueing cells and
            // their short hauling routes. No full-map scan per candidate.
            int right=-1, bottom=-1;
            for(const auto& a:s.view["actions"].array()) {
                if(a["kind"].string()!="place" || a["type"].string()!="NAREFN") continue;
                Point p=pos(a);
                if(!p.valid()) continue;
                left=std::min(left,p.x+4-reach); right=std::max(right,p.x+4+reach);
                top=std::min(top,p.y+1-reach); bottom=std::max(bottom,p.y+1+reach);
            }
            if(right<left) return;
            width=right-left+1;
            grid.resize(width*(bottom-top+1));
            // Fill holes in the current samples with an explicitly discounted
            // route and resource estimate from this match. Never assume a
            // previously unseen tile is clear, or a remembered dock is usable.
            if(atlas) for(int y=std::max(0,top);y<=std::min(511,bottom);++y)
                for(int x=std::max(0,left);x<=std::min(511,right);++x) {
                    Point p{x,y};
                    if(!atlas->safe(p)) continue;
                    const auto& old=atlas->tiles[MapMemory::id(p)];
                    auto& cell=grid[index(p)];
                    cell.state=Tile::Open;cell.height=old.height;cell.zone=old.zone;
                    int age=s.tick-old.stamp;
                    if(age>=0 && age<96)
                        cell.worth=std::min(old.value,old.gem?480:240)*(96-age)/128;
                }
            for(const auto& c:s.view["terrain"].array()) {
                Point q=pos(c);
                if(!q.valid() || q.x<left || q.y<top || q.x>right || q.y>bottom) continue;
                auto sight=ground.explored(q.x,q.y);
                if(sight.kind>=0 && !sight.visible) continue;
                auto& t=grid[index(q)];
                t.live=true;
                t.worth=0; // A live depletion supersedes the remembered value.
                int k=num(c["kind"],-1);
                // Arena can omit the passability extension in a large view.
                // In that case use only known ground, never holes in sight.
                bool basic=k==0 || k==1 || k==5 || k==6 || k==7 || k==8;
                if(!(num(c["passable"],basic?2:0)&2) || c["obstructed"].boolean() ||
                   !c["object"].string().empty()) {t.state=Tile::Blocked;continue;}
                t.state=Tile::Open;
                t.height=num(c["height"],-1);
                const auto& zones=c["zones"].array();
                if(zones.size()>1) t.zone=num(zones[1]); // Crusher, current view only
                if(k==5) {
                    // 'ore' is remaining nominal credits, already including
                    // gem value. Cap useful volume at a short mining horizon.
                    int cap=c["gems"].boolean()?480:240;
                    t.worth=std::clamp(num(c["ore"],cap),0,cap);
                }
            }
            // Avoid exposed queues as well as routes through visible fire.
            for(const auto& e:s.foes) if(int r=minerThreat(e)) {
                if(battle && e.type=="DRON") r=12;
                for(int y=std::max(top,e.p.y-r);y<=std::min(bottom,e.p.y+r);++y)
                    for(int x=std::max(left,e.p.x-r);x<=std::min(right,e.p.x+r);++x)
                        if(d2(e.p,{x,y})<=r*r) grid[index({x,y})].state=Tile::Danger;
            }
        }

        static bool linked(const Tile& a,const Tile& b) {
            return b.state==Tile::Open &&
                   (a.zone<=0 || b.zone<=0 || a.zone==b.zone) &&
                   (a.height<0 || b.height<0 || std::abs(a.height-b.height)<=1);
        }

        int score(Point p) {
            // NAREFN has a 4x3 foundation. Its dock is (+3,+1) and the
            // waiting miner approaches from (+4,+1) outside that footprint.
            Point pad{p.x+4,p.y+1};
            if(!p.valid() || !pad.valid() || grid.empty()) return -24000;
            int start=index(pad);
            const auto& dock=grid[start-1];
            auto& entry=grid[start];
            if(entry.state==Tile::Danger || dock.state==Tile::Danger) return -24000;
            if(entry.state==Tile::Blocked || dock.state==Tile::Blocked) return -18000;
            if(entry.state!=Tile::Open || dock.state!=Tile::Open || !entry.live || !dock.live) return -8000;
            if(!linked(dock,entry)) return -18000;

            ++stamp;
            // Never path through the proposed building or count deposits it
            // would cover. A fresh stamp makes all other offers independent.
            for(int dy=-1;dy<=1;++dy) for(int dx=-4;dx<0;++dx)
                grid[start+dy*width+dx].seen=stamp;
            std::array<int,1+2*reach*(reach+1)> queue; // exact L1 ball bound
            std::array<int,4> best{};
            int read=0, end=1, exits=0;
            entry.seen=stamp;
            queue[0]=start;
            for(int steps=0;read<end;++steps) {
                int stop=end;
                while(read<stop) {
                    int here=queue[read++];
                    const auto& t=grid[here];
                    // Short harvest overhead plus outward and return legs.
                    // Diminishing returns from huge fields prevent hundreds
                    // of low-value tiles outweighing the best local patches.
                    if(t.worth>0) {
                        int rate=t.worth*48/(9+steps*2);
                        for(int& b:best) if(rate>b) std::swap(rate,b);
                    }
                    if(steps==reach) continue;
                    for(int next:{here-1,here+1,here-width,here+width}) {
                        auto& cell=grid[next];
                        if(cell.seen==stamp || !linked(t,cell)) continue;
                        cell.seen=stamp;
                        queue[end++]=next;
                    }
                }
                if(!steps) exits=end-1;
            }
            if(exits==0) return -15000;
            int value=best[0]*2+best[1]+best[2]+best[3];
            // A single-file choke reduces expected throughput even when
            // the deposit itself is rich. Keep it usable if nothing is safer.
            if(exits==1) value=value*2/3-180;
            if(exits==2) value-=180;
            for(const auto& u:s.own) {
                if(!u.p.valid()) continue;
                if(miner(u.type) && d2(u.p,pad)<=4) value-=175;
                if(!refinery(u.type) && !factory(u.type)) continue;
                Point exit=refinery(u.type)?Point{u.p.x+4,u.p.y+1}:Point{u.p.x+1,u.p.y+4};
                if(exit.x>=p.x && exit.x<p.x+4 && exit.y>=p.y && exit.y<p.y+3) return -14000;
                if(d2(exit,pad)<=4) value-=1800;
            }
            return value;
        }
    };
