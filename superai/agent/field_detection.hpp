// Included inside Strategy. Arena's contacts.rs checks the house's disguise
// counter. DOG can recognize disguises for its own targeting but does not
// add to that counter. The stock radius provider, NAPSIS, needs Yuri tech.
private:
    void detect(State& s,Orders& orders) {
        // MGTK can disappear before the next observation. Let a few nearby
        // guns react before production, while reserving orders for the base.
        int room=std::min(3,orders.cap-int(orders.out.size())-3);
        if (room<=0) return;
        struct Shot { const V* offer; int score, damage; };
        struct Contact { int urgency, remaining; std::vector<Shot> shots; };
        std::map<S,Contact> contacts;
        for (const auto& e:s.foes) {
            if (e.type!="MGTK" || !e.p.valid() || e.hp<=0 || e.id.empty()) continue;
            bool mine=false;
            for (const auto& u:s.own)
                if (miner(u.type) && u.p.valid() && d2(e.p,u.p)<=8*8) { mine=true; break; }
            int urgency=(mine?250:0)+(d2(e.p,home)<=16*16?120:0)+100-e.hp;
            contacts.emplace(e.id,Contact{urgency,e.hp*2,{}});
        }
        if (contacts.empty()) return;

        for (const auto& u:s.own) {
            if (!oneof(u.type,{"HTNK","APOC"}) || u.hp<30 || !u.p.valid() ||
                u.id.empty() || orders.actors.contains(u.id)) continue;
            // Estimated damage vs 200 HP light armor. Stock
            // 120mm does 90 x .75, 120mmx fires a 2 x 100 x .75 burst.
            const int damage=u.type=="APOC"?150:67;
            const auto& raw=*u.raw;
            auto aimed=contacts.find(raw["target"].string());
            if (aimed!=contacts.end() && (raw["targetInRange"].boolean() ||
                raw["canFireAtTarget"].boolean() || raw["moving"].boolean())) {
                aimed->second.remaining-=damage;
                continue;
            }
            auto candidates=s.attacks.find(u.id);
            if (candidates==s.attacks.end()) continue;
            for (const auto* a:candidates->second) {
                auto it=contacts.find((*a)["target"].string());
                if (it==contacts.end()) continue;
                const Unit& e=*s.enemies.at(it->first);
                int distance=d2(u.p,e.p);
                // Both Soviet guns reach 5.75 cells. Close the short gap
                // against a 7-cell Mirage, never chase it across the map.
                if (distance>7*7 || (distance>6*6 && u.hp<55)) continue;
                it->second.shots.push_back({a,(distance<=6*6?100:0)+damage-distance,damage});
            }
        }
        // Pick the most urgent reachable contact. Limit reassignments to
        // one target per observation. All IDs here are observation-local.
        Contact* focus=nullptr;
        for (auto& [id,c]:contacts) if (c.remaining>0 && !c.shots.empty() &&
            (!focus || c.urgency>focus->urgency)) focus=&c;
        if (!focus) return;
        std::stable_sort(focus->shots.begin(),focus->shots.end(),
            [](const Shot& a,const Shot& b){ return a.score>b.score; });
        for (const auto& shot:focus->shots) if (orders.push(*shot.offer)) {
            focus->remaining-=shot.damage;
            if (--room<=0 || focus->remaining<=0) break;
        }
    }
