// Included inside Strategy. Track each search role by observed cell only.
// A march can be accepted even when the scout never leaves its starting cell.
struct Recon {
    Point at, sent, blocked;
    int seen=-100, since=-100, last=-100, until=-1, attempts=0;
};
std::array<Recon,3> recon{};

void fieldScout(const State& s,Orders& orders,const Cache& cache,const Unit& u,Point goal,int role) {
    if (!goal.valid() || !capable(*u.raw,"march")) return;
    auto& r=recon[role];
    if (s.tick-r.seen>12 || d2(u.p,r.at)>64) r=Recon{};
    r.seen=s.tick;
    if (u.p!=r.at) {
        r.at=u.p;
        r.since=s.tick;
        r.attempts=0;
    }
    const bool stuck=s.tick-r.since>=8;
    if (!stuck && (*u.raw)["moving"].boolean()) return;
    if (s.tick-r.last<(r.attempts>=3?18:8)) return;
    const auto& map=cache.info()["map"];
    int w=num(map["width"]),h=num(map["height"]);
    auto usable=[&](Point p,bool explored) {
        if (!p.valid() || d2(p,u.p)<=4 || (r.until>s.tick && p==r.blocked)) return false;
        if (w>0 && h>0 && (std::abs(p.x-p.y)>w-2 || p.x+p.y<=w || p.x+p.y>w+2*h-2)) return false;
        if (auto it=avoid.find({p.x,p.y}); it!=avoid.end() && it->second>s.tick) return false;
        auto land=ra_arena::explored_cell_at(s.view,p.x,p.y);
        if (land.kind==2 || (explored && land.kind<0)) return false;
        for (const auto& b:s.own) if (b.building() && d2(p,b.p)<=4) return false;
        if (s.view["exploredTerrain"].is_array()) return true;
        auto sample=ra_arena::cell_sample(s.view,p.x,p.y);
        return sample && sample->live_kind!=2 && !sample->object_name;
    };
    if (stuck && r.attempts==1 && d2(r.sent,u.p)>100) {
        r.blocked=r.sent;
        r.until=s.tick+100;
    }
    Point next=goal;
    if (!usable(next,false)) {
        // Probe either side of the same lane before trying a different one.
        int dx=goal.x-u.p.x,dy=goal.y-u.p.y;
        int sign=dx*(center.y-goal.y)-dy*(center.x-goal.x)>=0?1:-1;
        int scale=std::max(1,dist(goal,u.p));
        int span=std::clamp(scale/10,4,8);
        next={};
        for (int side:{sign,-sign}) {
            Point p{goal.x+(dx-side*dy)*span/scale,goal.y+(dy+side*dx)*span/scale};
            if (usable(p,false)) { next=p; break; }
        }
    }
    if (stuck || !next.valid()) {
        // Leave the congested exit first. Prefer known dry ground and alternate
        // flanks on subsequent attempts, even if the moving flag stays set.
        Point via=approach(u.p,goal,6);
        int dx=via.x-u.p.x,dy=via.y-u.p.y;
        int sign=(r.attempts+role)%2?1:-1;
        Point detour;
        for (bool known:{true,false}) {
            for (int offset:{sign,-sign,2*sign,-2*sign,0}) {
                Point p{via.x-offset*dy/2,via.y+offset*dx/2};
                if (p!=r.sent && usable(p,known)) {detour=p; break;}
            }
            if (detour.valid()) break;
        }
        if (detour.valid()) next=detour;
        else if (next==r.sent) return;
    }
    if (!next.valid()) return;
    const int index=int(orders.out.size());
    if (orders.add(ra_arena::request::march(s.tick,u.id,next.x,next.y),u.id)) {
        pendingMoves[index]=next;
        r.sent=next;
        r.last=s.tick;
        ++r.attempts;
    }
}
