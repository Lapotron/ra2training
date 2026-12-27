// Included inside Strategy. Protect nearby assets with a local support gun
// or dog. Never borrow a miner or a member of the armored column.
public:
    bool interceptPolicy=false;
    int interceptCapture=0, interceptControl=0;
private:
    void interceptThreats(const State& s,Orders& orders) {
        interceptCapture=interceptControl=0;
        struct Contact {const Unit* foe; int value; bool psychic, covered;};
        std::map<S,Contact> danger;
        for(const auto& e:s.foes) {
            const bool psychic=oneof(e.type,{"YURI","YURIPR"});
            if(!psychic && !engineer(e.type) && !oneof(e.type,{"GHOST","TANY","IVAN"})) continue;
            if(e.category!="infantry" || !e.p.valid() || e.id.empty() || e.hp<=0 || flying(e)) continue;
            int value=0;
            for(const auto& b:s.own) {
                if(!b.p.valid() || b.hp<=0 || b.id.empty() || b.id==e.id) continue;
                int r=d2(e.p,b.p);
                if(r>64) continue;
                if(b.building()) {
                    if(e.type=="YURI" || (*b.raw)["underConstruction"].boolean() ||
                       oneof((*b.raw)["mission"].string(),{"Sell","Selling","Deconstruction"})) continue;
                    bool key=yard(b.type) || factory(b.type);
                    if(!key && !refinery(b.type) && !barracks(b.type) && !valuable(b.type) &&
                       !oneof(b.type,{"NAINDP","NANRCT","NAPOWR","NARADR"})) continue;
                    value=std::max(value,(key?135:100)-r);
                } else if(psychic && (armor(b.type) || mcv(b.type)) && !flying(b)) {
                    // MindControl and SuperMindControl both have range 7.
                    value=std::max(value,95-r);
                }
            }
            if(value) danger.emplace(e.id,Contact{&e,value,psychic,false});
        }
        if(danger.empty()) return;
        // Preserve an ongoing interception. One responder to the same
        // contact is enough for this guard; squad focus remains independent.
        auto reach=[](const Unit& u) {
            if(scout(u.type)) return 5;
            if(oneof(u.type,{"E1","E2"})) return 4;
            if(oneof(u.type,{"HTK","FLAKT","NALASR","GAPILL"})) return 5;
            if(u.type=="DESO" && !(*u.raw)["deployed"].boolean()) return 6;
            return u.type=="TESLA"?7:0;
        };
        for(const auto& u:s.own) {
            const V& raw=*u.raw;
            auto it=danger.find(raw["target"].string());
            int limit=reach(u);
            if(it==danger.end() || !limit || u.id.empty() || u.hp<=0 || !u.p.valid() ||
               !compatible(u,*it->second.foe) || d2(u.p,it->second.foe->p)>limit*limit) continue;
            if(raw["targetInRange"].boolean() || raw["canFireAtTarget"].boolean() ||
               raw["moving"].boolean()) {
                orders.actors.insert(u.id);
                it->second.covered=true;
            }
        }
        const V* best=nullptr;
        int rank=-1;
        bool psychic=false;
        for(const auto& u:s.own) {
            const int limit=reach(u);
            if(!limit || u.hp<=0 || !u.p.valid() || u.id.empty() || orders.actors.contains(u.id)) continue;
            const V& raw=*u.raw;
            if(raw["underConstruction"].boolean() || (u.type=="TESLA" && s.power<0)) continue;
            auto offers=s.attacks.find(u.id);
            if(offers==s.attacks.end()) continue;
            for(const V* a:offers->second) {
                auto it=danger.find((*a)["target"].string());
                if(it==danger.end() || it->second.covered || (*a)["id"].string().empty()) continue;
                const Unit& e=*it->second.foe;
                int r=d2(u.p,e.p);
                if(r>limit*limit || !compatible(u,e)) continue;
                // Dogs are immune to psychic capture, but never send one
                // running across the firing lane of a commando.
                if(scout(u.type) && oneof(e.type,{"GHOST","TANY"}) && r>2) continue;
                if(raw["targetInRange"].boolean() || raw["canFireAtTarget"].boolean()) {
                    orders.actors.insert(u.id);
                    break;
                }
                if(!raw["weaponReady"].boolean(true)) continue;
                int score=4*it->second.value-r+(u.building()?64:scout(u.type)?50:0);
                if(score>rank) {rank=score;best=a;psychic=it->second.psychic;}
            }
        }
        if(best && int(orders.out.size())+3<orders.cap && orders.push(*best)) {
            if(psychic) ++interceptControl;
            else ++interceptCapture;
        }
    }
