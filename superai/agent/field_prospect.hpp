// Included within Strategy. All prices here come from the stock public rules.
// One bale of gems pays twice as much, but a nearly depleted cell also adds
// travel between loads. Discount short deposits without discarding them.
static int prospectValue(const V& cell) {
    const bool gem=cell["gems"].boolean();
    const int bales=std::clamp(num(cell["ore"],gem?200:100)/(gem?50:25),1,8);
    return (gem?2:1)*(38+3*bales);
}
static bool offerAlignment(Point p, Point target) {
    int dx=std::abs(p.x-target.x), dy=std::abs(p.y-target.y);
    int n=std::max(dx,dy);
    return (n==1 || n==3 || n==5) && (!dx || !dy || dx==dy);
}

// These local serial numbers are matched by observed position. They never
// identify a player, entity or offer in a future command.
template<class Stream> void logMiners(const V& view,Stream& log) const {
    if(num(view["tick"])!=fieldTick) return;
    size_t i=0;
    int refs=0;
    for(const auto& b:view["buildings"].array()) refs+=fieldRef(Unit(b));
    for(const auto& v:view["units"].array()) {
        const Unit u(v);
        if(!fieldTruck(u)) continue;
        if (i>=fieldHistory.size()) return;
        const auto& w=fieldHistory[i++];
        int offerCount=0;
        for(const auto& a:view["actions"].array())
            if(a["unit"].string()==u.id && a["kind"].string()=="harvest") ++offerCount;
        log<<fieldTick<<','<<num(view["frame"])<<','<<w.serial<<','<<w.pos.x<<','<<w.pos.y<<','
           <<w.cargo<<','<<v["mission"].string()<<','<<int(v["moving"].boolean())<<','
           <<w.observedDest.x<<','<<w.observedDest.y<<','<<w.unchanged<<','<<w.action<<','
           <<w.goal.x<<','<<w.goal.y<<','<<w.issuedOre<<','<<w.issuedGems<<','<<offerCount<<','
           <<refs<<','<<w.delivered<<'\n';
    }
    log.flush();
}
