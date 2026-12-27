// Included inside Strategy. A disguised spy can be absent from Arena's contact
// list. The dog's native AreaGuard can still use its own DetectDisguise rule.
// Reserve a guard from observed positions, never from a previous unit alias.
private:
    bool alliedRisk=false;
    int spyAlarm=-10000, lastWatchBuy=-10000;
    std::array<int,2> watchSince{-10000,-10000};
    std::array<Point,2> lastWatchPos{},lastStation{};
    std::array<int,2> lastWatchTick{-10000,-10000};
    static int spyValue(S t) {
        if (refinery(t)) return 8;
        if (factory(t) || oneof(t,{"GATECH","NATECH","YATECH"})) return 11;
        if (oneof(t,{"NAMISL","NAIRON","NANRCT","NAHAND","GAPILE","YABRCK"})) return 6;
        if (oneof(t,{"NAPOWR","GAPOWR","NARADR","GAAIRC","AMRADR"})) return 3;
        return 0;
    }

    void interceptSpy(const State& s, Orders& orders) {
        for (const auto& p : s.view["players"].array()) {
            if(!p["own"].boolean() && oneof(p["country"].string(),
               {"Americans","Alliance","British","French","Germans"})) alliedRisk=true;
        }
        for (const Unit& e:s.foes) {
            if (oneof(e.type,{"GATECH","GAPILE","GACNST","GAAIRC","AMRADR"})) alliedRisk=true;
            if (e.type!="SPY" || e.category!="infantry" || e.id.empty() || e.hp<=0 || !e.p.valid()) continue;
            spyAlarm=s.tick;
            // Only take a current legal shot against a confirmed contact at
            // a protected building. Keep armor and harvesters on their jobs.
            if (!std::any_of(s.own.begin(),s.own.end(),[&](const Unit& b) {
                return b.building() && b.p.valid() && spyValue(b.type) && d2(e.p,b.p)<=14*14;
            })) continue;
            int best=1000;
            const V* hit=nullptr;
            for (const Unit& u : s.own) {
                if (!u.p.valid() || u.hp<=0 || u.id.empty() || orders.actors.contains(u.id)) continue;
                bool dog=scout(u.type);
                if (!dog && !oneof(u.type,{"E2","E1","DESO","HTK","FLAKT","NALASR","GAPILL","TESLA"})) continue;
                int dist2=d2(e.p,u.p);
                if (dist2>(dog?9*9:6*6)) continue;
                if ((*u.raw)["target"].string()==e.id &&
                    ((*u.raw)["canFireAtTarget"].boolean() || (*u.raw)["targetInRange"].boolean() ||
                     (*u.raw)["moving"].boolean())) {
                    orders.actors.insert(u.id);
                    hit=nullptr;
                    break;
                }
                auto it=s.attacks.find(u.id);
                if (it==s.attacks.end()) continue;
                for(const V* a:it->second) {
                    if((*a)["target"].string()!=e.id) continue;
                    int score=dist2+(dog?0:20);
                    if(score<best){ best=score;hit=a; }
                }
            }
            if (hit && orders.push(*hit)) {
                ++spyIntercepts;
            }
        }
    }

    void watchBase(State& s, Orders& orders) {
        const bool alert=s.tick-spyAlarm<180;
        // Send out the first scout. Keep the next one on a home post while
        // it is still close enough, instead of paying for an extra sentry.
        if(!alert && !(alliedRisk && (s.tick>=400 || (s.tick>=135 && dogOrders>=2)))) return;
        std::vector<const Unit*> assets;
        for (const Unit& b:s.own) if (b.building() && b.p.valid() && b.hp>0 && !b.id.empty() &&
            spyValue(b.type)>0 && !(*b.raw)["underConstruction"].boolean() &&
            !oneof((*b.raw)["mission"].string(),{"Sell","Selling","Deconstruction"})) assets.push_back(&b);
        if(assets.empty()) return;

        int staffed=0;
        const int desired=(alert || (s.count[f.lab] && s.credits>=1600))?2:1;
        for(int post=0; post<desired && !assets.empty(); ++post) {
            const Unit* anchor=nullptr;
            int best=-1;
            for(const Unit* a:assets) {
                int value=3*spyValue(a->type);
                for(const Unit* b:assets) if(a!=b && d2(a->p,b->p)<=7*7) value+=spyValue(b->type);
                if(value>best || (value==best && anchor && spyValue(a->type)>spyValue(anchor->type))) {
                    best=value;anchor=a;
                }
            }
            const Unit* dog=nullptr;
            int nearest=alert?24*24:14*14;
            for(const Unit& u:s.own) {
                if(!scout(u.type) || !u.p.valid() || u.hp<=0 || u.id.empty() || orders.actors.contains(u.id)) continue;
                int delta=d2(anchor->p,u.p);
                if (delta<=nearest && (capable(*u.raw,"guard_target") || capable(*u.raw,"guard_cell") ||
                    capable(*u.raw,"guard") || oneof((*u.raw)["mission"].string(),{"Area_Guard","AreaGuard"}))) {
                    dog=&u;
                    nearest=delta;
                }
            }
            if(!dog) break;
            ++staffed;
            const auto& raw=*dog->raw;
            // A dog that has already acquired a hostile must finish its bite.
            // Keep automatic guard scans running between player callbacks.
            bool occupied=(!raw["target"].string().empty() && raw["target"].string()!=anchor->id) ||
                raw["canFireAtTarget"].boolean() || raw["mission"].string()=="Attack";
            bool guarding=oneof(raw["mission"].string(),{"Area_Guard","AreaGuard","Guard_Area","Area Guard","Guard Area"});
            // Freshly trained dogs already have Area_Guard, centered on the
            // barracks exit. Give a new sentry its specific post once.
            bool assigned=lastWatchTick[post]+1==s.tick && d2(lastWatchPos[post],dog->p)<=16 &&
                          lastStation[post]==anchor->p;
            lastWatchPos[post]=dog->p;
            lastWatchTick[post]=s.tick;
            if(!occupied && (!assigned || !guarding) && s.tick-watchSince[post]>=24) {
                std::string command;
                if(capable(raw,"guard_target")) command=ra_arena::request::guard_target(s.tick,dog->id,anchor->id);
                else if(capable(raw,"guard_cell")) command=ra_arena::request::guard_cell(s.tick,dog->id,anchor->p.x,anchor->p.y);
                else if(capable(raw,"guard") && nearest<=7*7) command=ra_arena::request::guard(s.tick,dog->id);
                if(orders.add(command,dog->id)) {
                    ++guardPosts;
                    watchSince[post]=s.tick;
                    lastStation[post]=anchor->p;
                }
            }
            orders.actors.insert(dog->id);
            std::erase_if(assets,[&](const Unit* b){return d2(b->p,anchor->p)<=8*8;});
        }
        // Preserve the original scout and tank opening. A replacement is a
        // single $200 purchase only after production has used its own lanes.
        if(staffed>=desired || (!alert && (s.tick<400 || guardDogs>=1)) ||
           s.tick-lastWatchBuy<90 || s.count[f.dog]>=3 ||
           s.busy.contains("infantry") || orders.lanes.contains("infantry") ||
           s.credits<(alert?450:1150) || (!alert && (s.tanks<2 || s.count[f.miner]<2)) ||
           !s.count[f.barracks] || !s.count[f.refinery] || !s.count[f.factory]) return;
        auto buy=s.produce.find(f.dog);
        if(buy!=s.produce.end() && (*buy->second)["category"].string()=="infantry" &&
           orders.push(*buy->second)) { lastWatchBuy=s.tick; ++guardDogs; }
    }

public:
    bool spyGuard=false;
    int guardPosts=0, spyIntercepts=0, guardDogs=0;
