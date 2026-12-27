// Optional within Strategy, after field_combat's target and strength helpers.
// Keep only a sighted building position, readiness and brief timing history.
private:
    Point assaultGoal;
    int assaultSeen=-1, assaultReady=-1, assaultHold=-1;

    void assaultPlan(const State& s,Intent intent,Point anchor,int near,int local,
                     bool desperate,const Unit*& raid,int& raiders,Point& target,
                     bool& crisis,bool& pushing) {
        if (desperate) return;
        // A column can pass us just outside the old 17-cell defense radius.
        // Intercept in our half of the approach. Do not turn a force already
        // engaging the enemy base around because of a single distant contact.
        const Unit* spear=nullptr;
        int count=0, nearest=35;
        for (const Unit& e:s.foes) {
            if (!e.p.valid() || e.aerial() || e.building() ||
                    (!armor(e.type) && !fieldPriority(e.type))) continue;
            int d=dist(home,e.p);
            if (d>34) continue;
            ++count;
            if (d<nearest) {spear=&e; nearest=d;}
        }
        if (spear && (count>=2 || nearest<=18) && dist(home,anchor)<=42 &&
            (nearest<=22 || dist(anchor,spear->p)<=24 || dist(home,anchor)<17)) {
            if (!raid || !engineer(raid->type)) raid=spear;
            raiders=std::max(raiders,count);
            crisis=true;
            assaultHold=s.tick+15;
            fieldUntil=-1;
            fieldReady=-1;
        }
        if (crisis || s.tick<assaultHold || s.tick<fieldRecover) {
            pushing=false;
            assaultReady=-1;
            assaultGoal={};
            return;
        }

        // A previously scouted objective remains a hypothesis for a limited
        // time. Never query a hidden building or retain its alias.
        bool sighted=false;
        const Unit* aim=nullptr;
        int best=-100000, resistance=0;
        for (const Unit& b:s.foes) {
            if (!b.p.valid() || !b.building() ||
                    !(yard(b.type) || factory(b.type) || refinery(b.type))) continue;
            sighted|=b.p==assaultGoal;
            int defense=0;
            for (const Unit& e:s.foes)
                if (e.p.valid() && d2(e.p,b.p)<=11*11) defense+=fieldPower(e);
            int rank=importance(b,intent[2])-dist(anchor,b.p)-5*defense+(100-b.hp);
            if (b.p==assaultGoal && pushing) rank+=65;
            if (rank>best) {best=rank; aim=&b; resistance=defense;}
        }
        if (sighted) assaultSeen=s.tick;
        bool stale=assaultGoal.valid() && !sighted &&
            (s.tick-assaultSeen>170 ||
             ra_arena::explored_cell_at(s.view,assaultGoal.x,assaultGoal.y).visible);
        if (stale) assaultGoal={};
        if (aim && (!pushing || !assaultGoal.valid() || sighted)) target=aim->p;
        else if (pushing && assaultGoal.valid()) target=assaultGoal;
        // A weak, visible production cluster justifies a smaller early wave.
        // Fully defensive posture retains the original readiness threshold.
        bool opportunity=aim && near>=3 && local>=11 && resistance<=local &&
            intent[3]!=2 && dist(home,anchor)<=16 && dist(home,aim->p)>34;
        if (!opportunity) assaultReady=-1;
        else if (assaultReady<0) assaultReady=s.tick;
        if (opportunity && !pushing && (intent[3]==0 || s.tick-assaultReady>=8)) {
            fieldUntil=s.tick+std::clamp(dist(anchor,target)*2+85,130,360);
            pushing=true;
        }
        if (!pushing) assaultGoal={};
        else if (aim && target==aim->p) {
            assaultGoal=target;
            assaultSeen=s.tick;
        }
    }
