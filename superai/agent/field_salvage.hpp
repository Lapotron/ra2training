// Included inside Strategy. Only a building's cell, type and order timing
// survive the callback. A fresh sell offer must identify the current owner.
private:
    struct Seizure {
        Point cell;
        std::string type;
        int issued, index, seen;
        int acquired=-1, sold=-1, saleIndex=-1;
        bool retry=false;
    };
    std::vector<Seizure> seizures;

    void rememberSeizure(const State& s,const V& action,int orderIndex=-1) {
        if (action["kind"].string()!="capture") return;
        auto it=s.enemies.find(action["target"].string());
        if (it==s.enemies.end()) return; // In particular, never mark neutral oil.
        const auto& b=*it->second;
        if (!b.building() || !b.p.valid() || b.type.empty() || b.id.empty()) return;
        for (const auto& u:s.own) if (u.building() && u.p==b.p) return;
        for (const auto& n:s.view["neutralBuildings"].array())
            if (pos(n)==b.p || n["id"].string()==b.id) return;
        for (auto& r:seizures) if (r.cell==b.p) {
            if (r.issued!=s.tick) r={b.p,std::string(b.type),s.tick,orderIndex,s.tick};
            return;
        }
        if (seizures.size()<16)
            seizures.push_back({b.p,std::string(b.type),s.tick,orderIndex,s.tick});
    }

    bool expendable(const State& s,const Unit& b) const {
        // Explicit allowlist. Preserve yards, labs, superweapons, reactors,
        // income tech, neutral assets and any unknown building types.
        const S t=b.type;
        const bool plant=oneof(t,{"GAPOWR","NAPOWR"});
        if (!factory(t) && !barracks(t) && !refinery(t) && !plant && !armedDefense(t)) return false;
        if (!home.valid() || b.hp<=0 || (*b.raw)["underConstruction"].boolean()) return false;
        // Arena describes work by lane, without a reliable producer alias.
        if ((factory(t) && s.busy.contains("vehicle")) ||
            (barracks(t) && s.busy.contains("infantry")) ||
            (plant && s.power<180)) return false;
        bool backup=false, guarded=false;
        for (const auto& u:s.own) {
            if (!u.p.valid() || u.hp<=0) continue;
            if (d2(u.p,b.p)<=10*10) {
                if (refinery(t) && miner(u.type)) return false;
                if (u.fighter() && !scout(u.type)) guarded=true;
            }
            if (!u.building() || u.p==b.p || d2(home,u.p)>22*22 ||
                (*u.raw)["underConstruction"].boolean()) continue;
            if (u.type==t || (factory(t) && u.type==f.factory) ||
                (barracks(t) && u.type==f.barracks) ||
                (refinery(t) && u.type==f.refinery) ||
                (plant && u.type==f.power)) backup=true;
        }
        const bool remote=d2(b.p,home)>22*22;
        if (!backup && !armedDefense(t)) return false;
        if (!remote) return backup && s.credits<500 && b.hp<50;
        if (!guarded || b.hp<60) return true;
        for (const auto& e:s.foes) if (e.p.valid() && d2(e.p,b.p)<=12*12 &&
            (e.fighter() || armedDefense(e.type) || engineer(e.type))) return true;
        return false;
    }

    bool sellSeized(State& s,Orders& orders) {
        bool issued=false;
        auto refused=[&](int tick,int index) {
            for (const auto& receipt:s.view["orderResults"].array()) {
                if (num(receipt["tick"],-1)==tick && receipt["status"].string()=="refused" &&
                    (index<0 || num(receipt["index"],-1)==index)) return true;
            }
            return false;
        };
        std::erase_if(seizures,[&](Seizure& r) {
            // Require uninterrupted observation from the capture order to the
            // ownership transition. A later rebuild at that cell is unrelated.
            if (r.seen!=s.tick-1 || s.tick-r.issued>120 ||
                (r.issued==s.tick-1 && refused(r.issued,r.index))) return true;
            r.seen=s.tick;
            for (const auto& n:s.view["neutralBuildings"].array()) if (pos(n)==r.cell) return true;
            const Unit* ours=nullptr;
            for (const auto& u:s.own) if (u.building() && u.p==r.cell) {
                if (ours || u.type!=r.type || u.id.empty()) return true;
                ours=&u;
            }
            for (const auto& e:s.foes) if (e.building() && e.p==r.cell)
                return ours || r.acquired>=0 || e.type!=r.type;
            if (!ours) return true;
            if (r.acquired<0) r.acquired=s.tick;
            if (s.tick-r.acquired>16) return true;
            if (r.sold>=0) {
                // Silence or an accepted order is final, even if the building
                // is still visible during its sale animation.
                if (s.tick==r.sold+1) {
                    if (!refused(r.sold,r.saleIndex)) return true;
                    r.retry=true;
                }
                if (!r.retry || s.tick-r.sold<4) return false;
            }
            if (issued || !expendable(s,*ours)) return false;
            for (const auto& a:s.view["actions"].array()) {
                if (a["kind"].string()!="sell" || a["unit"].string()!=ours->id ||
                    (!a["type"].string().empty() && a["type"].string()!=ours->type)) continue;
                int index=int(orders.out.size());
                if (!orders.push(a)) continue;
                issued=true;
                if (r.retry) return true; // At most one retry per acquisition.
                r.sold=s.tick;
                r.saleIndex=index;
                break;
            }
            return false;
        });
        return issued;
    }
