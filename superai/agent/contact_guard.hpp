// Included inside Strategy. A firing Mirage can stay disguised to a human
// seat. React only to this observation's enemy contacts and offered actions.
private:
    void guardContacts(const State& s, Orders& orders, bool allowTanks=true) {
        struct Shot {
            const Unit* gun;
            const V* offer; // null means preserve a current attack
            int rank, damage;
            bool tank;
        };
        struct Focus {
            const Unit* target;
            int priority, remaining;
            std::vector<Shot> shots;
        };
        std::map<S,Focus> targets;
        for (const auto& e:s.foes) {
            if (e.id.empty() || !e.p.valid() || e.hp<=0 || e.building() || e.aerial()) continue;
            bool mirage=e.type=="MGTK", spy=e.type=="SPY";
            if (!mirage && !spy && !oneof(e.type,{"SUB","BSUB","DLPH","SQD"}) &&
                !(*e.raw)["cloaked"].boolean()) continue;
            bool guarded=home.valid() && d2(home,e.p)<=16*16;
            bool ore=false, occupied=false;
            for (const auto& u:s.own) if (u.p.valid()) {
                if (u.p==e.p || u.id==e.id) occupied=true;
                if (miner(u.type) && d2(u.p,e.p)<=8*8) ore=true;
            }
            // No shot into an occupied friendly square, even if force-fire is offered.
            for (const auto& a:s.view["allies"].array())
                if (pos(a)==e.p || a["id"].string()==e.id) occupied=true;
            if (occupied) continue;
            int priority=(ore?300:0)+(guarded?150:0)+(mirage?120:0)+100-e.hp;
            // Visible health is a percentage rounded down to buckets of five.
            int hp=mirage?2*std::min(e.hp+4,100):spy?std::min(e.hp+4,100):1000;
            targets.emplace(e.id,Focus{&e,priority,hp,{}});
        }
        if (targets.empty()) return;

        // NativeView.TargetAction exports both a target alias and its cell.
        // Cell-only force fire shares the public name but has no alias. Keep
        // the original object offer ID and check both coordinates if present.
        std::map<S,std::vector<const V*>> forced;
        for (const auto& a:s.view["actions"].array()) {
            if (a["kind"].string()!="force_attack") continue;
            auto it=targets.find(a["target"].string());
            if (it==targets.end()) continue;
            const auto p=it->second.target->p;
            if ((!a["x"].is_null() || !a["y"].is_null()) &&
                (a["x"].integer(-1)!=p.x || a["y"].integer(-1)!=p.y)) continue;
            forced[a["unit"].string()].push_back(&a);
        }

        for (const auto& u:s.own) {
            if (u.id.empty() || !u.p.valid() || u.hp<=0 || orders.actors.contains(u.id)) continue;
            const bool tank=oneof(u.type,{"HTNK","APOC","MTNK","LTNK","TNKD","MGTK"});
            const bool naval=oneof(u.type,{"SUB","BSUB","DLPH","DEST","SQD"});
            const bool gun=oneof(u.type,{"TESLA","NALASR","GAPILL","ATESLA"});
            const bool foot=oneof(u.type,{"E1","E2","GGI","INIT","DESO","DOG","ADOG"});
            if (tank ? (!allowTanks || u.hp<30) : (!gun && !foot && !naval)) continue;
            auto& raw=*u.raw;
            if (u.type=="DESO" && raw["deployed"].boolean()) continue;
            auto add=[&](S id,const V* offer) {
                auto it=targets.find(id);
                if (it==targets.end()) return;
                const auto& e=*it->second.target;
                if(!compatible(u,e)) return;
                if ((scout(u.type) && e.type!="SPY") || (tank && e.type=="SPY")) return;
                int range=tank?7:gun?8:naval?7:scout(u.type)?4:u.type=="DESO"?6:4;
                int dist2=d2(u.p,e.p);
                if (dist2>range*range || (tank && dist2>36 && u.hp<55)) return;
                int hit=u.type=="APOC"?150:u.type=="HTNK"?67:u.type=="TESLA"?170:
                        tank?48:gun?25:scout(u.type)?100:u.type=="DESO"?25:8;
                // Keep a firing unit on target. Otherwise prefer ready, close
                // guns and ordinary attacks over duplicate force-target offers.
                int rank=(offer?0:2000)+(raw["weaponReady"].boolean(true)?250:0)
                        +(tank && dist2>36?-180:0)+hit-dist2;
                if (offer && (*offer)["kind"].string()=="force_attack") --rank;
                it->second.shots.push_back({&u,offer,rank,hit,tank});
            };
            if (raw["targetInRange"].boolean() || raw["canFireAtTarget"].boolean())
                add(raw["target"].string(),nullptr);
            if (auto it=s.attacks.find(u.id);it!=s.attacks.end())
                for (const auto* a:it->second) add((*a)["target"].string(),a);
            if (auto it=forced.find(u.id);it!=forced.end())
                for (const auto* a:it->second) add((*a)["target"].string(),a);
        }
        Focus* focus=nullptr;
        for (auto& [id,t]:targets) if (!t.shots.empty() && (!focus || t.priority>focus->priority)) focus=&t;
        if (!focus) return;
        std::stable_sort(focus->shots.begin(),focus->shots.end(),
                         [](const Shot& a,const Shot& b){return a.rank>b.rank;});
        int tanks=0,total=0;
        for (const auto& shot:focus->shots) {
            if (shot.tank && tanks>=2) continue;
            if (orders.actors.contains(shot.gun->id)) continue;
            if (!shot.offer) orders.actors.insert(shot.gun->id);
            else if (int(orders.out.size())+3>=orders.cap || !orders.push(*shot.offer)) continue;
            tanks+=shot.tank;
            focus->remaining-=shot.damage;
            if (++total>=3 || focus->remaining<=0) break;
        }
    }
