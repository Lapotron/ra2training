// Included inside Strategy. Arena exposes the parasite bit on our own
// objects only. Never infer it from a damaged enemy, a disappearance or a
// previous tick's alias. Treat a released drone as a new visible contact.
public:
    bool dronePolicy=false;
    int droneInfected=0, droneRepairs=0, droneIsolations=0;
    int droneFinishes=0, droneInterceptions=0;
private:
    bool watchFriendlyShot=false;
    static bool infestedTank(const Unit& u) {
        return u.category=="vehicle" && lineTank(u) && (*u.raw)["parasite"].boolean();
    }
    static bool droneGun(const Unit& u) {
        const auto& raw=*u.raw;
        if(raw["parasite"].boolean() || raw["reloading"].boolean() || num(raw["ammo"],1)<=0) return false;
        if(u.building()) return oneof(u.type,{"TESLA","NALASR","ATESLA","GAPILL"}) &&
                                 raw["online"].boolean(true) && !raw["underConstruction"].boolean();
        return lineTank(u) || oneof(u.type,{"E1","E2","HTK","FLAKT","SHK","GGI","INIT"});
    }
    static bool objectOffer(const V& a,const Unit& target) {
        return !a["id"].string().empty() && a["target"].string()==target.id &&
            ((a["x"].is_null() && a["y"].is_null()) || pos(a)==target.p);
    }
    static bool criticalTank(const Unit& u) {
        const auto& v=*u.raw;
        return infestedTank(u) && u.hp<=10 && !num(v["occupants"]) && !num(v["cargo"]) &&
               !num(v["passengerSizeUsed"]) && v["passengers"].array().empty();
    }

    // A drone can reappear alive at host loss or during repair. Reacquire
    // only from the current enemy list and preserve existing close shots.
    void interceptDrone(const State& s,Orders& orders,const Unit& drone) {
        if(drone.category!="vehicle" || !drone.p.valid() || drone.hp<=0 ||
           drone.id.empty() || flying(drone)) return;
        bool threatened=false;
        for(const auto& u:s.own) if((lineTank(u) || miner(u.type) || u.type=="FV") &&
                                    u.p.valid() && u.hp>0 && d2(u.p,drone.p)<=64) {
            threatened=true;
            break;
        }
        if(!threatened) return;
        struct Shot {const Unit* gun; const V* offer; int rank;};
        std::vector<Shot> shots;
        for(const auto& u:s.own) {
            if(!u.p.valid() || u.hp<=0 || u.id.empty() || u.id==drone.id ||
               orders.actors.contains(u.id) || !droneGun(u)) continue;
            int distance=d2(u.p,drone.p);
            const auto& raw=*u.raw;
            if(raw["target"].string()==drone.id &&
               (raw["targetInRange"].boolean() || raw["canFireAtTarget"].boolean())) {
                shots.push_back({&u,nullptr,1000});
                continue;
            }
            int reach=u.building() || u.type=="APOC"?6:lineTank(u)?5:4;
            if(distance>reach*reach) continue;
            auto it=s.attacks.find(u.id);
            if(it==s.attacks.end()) continue;
            for(auto* a:it->second) if(objectOffer(*a,drone)) {
                int score=(raw["weaponReady"].boolean(true)?200:0)+(lineTank(u)?50:0)-distance;
                shots.push_back({&u,a,score});
                break;
            }
        }
        std::stable_sort(shots.begin(),shots.end(),[](Shot a,Shot b){return a.rank>b.rank;});
        int guns=0;
        for(auto shot:shots) {
            if(!shot.offer) orders.actors.insert(shot.gun->id);
            else if(orders.push(*shot.offer)) ++droneInterceptions;
            else continue;
            if(++guns>=(drone.hp<=25?1:2)) break;
        }
    }
    bool repairInfested(const State& s,Orders& orders,const Unit& tank) {
        const auto& raw=*tank.raw;
        if(raw["mission"].string()=="Enter") return true;
        if(tank.hp>=100) return false;
        for(const auto& a:s.view["actions"].array()) {
            if(a["kind"].string()!="repair_vehicle" || !objectOffer(a,tank)) continue;
            for(const auto& u:s.own) if(u.id==a["unit"].string() && u.type=="FV" &&
                    u.hp>0 && u.p.valid() && d2(u.p,tank.p)<=64 &&
                    !(*u.raw)["parasite"].boolean() && !orders.actors.contains(u.id)) {
                if((*u.raw)["target"].string()==tank.id) orders.actors.insert(u.id);
                else if(orders.push(a)) ++droneRepairs;
                return true;
            }
        }
        if(!capable(raw,"enter") || s.credits<=0 || s.power<0) return false;
        const Unit* depot=nullptr;
        int radius=tank.hp<=10?3:8;
        int best=radius*radius+1;
        for(const auto& u:s.own) if(u.building() && oneof(u.type,{"NADEPT","GADEPT"}) &&
                u.p.valid() && !u.id.empty() && u.hp>0 && (*u.raw)["online"].boolean() &&
                !(*u.raw)["underConstruction"].boolean() && d2(u.p,tank.p)<best) {
            depot=&u;
            best=d2(u.p,tank.p);
        }
        if(!depot) return false;
        if(raw["target"].string()!=depot->id &&
           orders.add(ra_arena::request::enter(s.tick,tank.id,depot->id),tank.id)) ++droneRepairs;
        return true;
    }
    static int clearance(const State& s,const Unit& tank,Point p) {
        int gap=49;
        for(const auto& u:s.own) if(&u!=&tank && u.p.valid() && u.hp>0)
            gap=std::min(gap,d2(p,u.p));
        for(const auto& v:s.view["allies"].array()) if(pos(v).valid())
            gap=std::min(gap,d2(p,pos(v)));
        return gap;
    }
    bool finishInfested(const State& s,Orders& orders,const Unit& tank) {
        // A shell can suppress a bite without killing the parasite. Reserve
        // this for a single lethal hit on a critically damaged, empty tank
        // away from friendly traffic. Never substitute ground fire.
        if(!criticalTank(tank)) return false;
        for(const auto& gun:s.own) if(lineTank(gun) && (*gun.raw)["target"].string()==tank.id &&
                                        (*gun.raw)["mission"].string()=="Attack") {
            orders.actors.insert(gun.id);
            return true;
        }
        const V* shot=nullptr;
        for(const auto& a:s.view["actions"].array()) {
            if(a["kind"].string()!="force_attack" || !objectOffer(a,tank)) continue;
            for(const auto& gun:s.own) {
                if(gun.id!=a["unit"].string() || gun.id.empty() || gun.id==tank.id ||
                   !lineTank(gun) || !oneof(gun.type,{"HTNK","MTNK","LTNK"}) ||
                   gun.hp<45 || !droneGun(gun) || orders.actors.contains(gun.id)) continue;
                const auto& raw=*gun.raw;
                if(!shot && d2(gun.p,tank.p)<=25 && raw["weaponReady"].boolean() &&
                   !raw["targetInRange"].boolean() && !raw["canFireAtTarget"].boolean() &&
                   capable(raw,"stop")) shot=&a;
            }
        }
        if(!shot || !orders.push(*shot)) return false;
        ++droneFinishes;
        watchFriendlyShot=true;
        return true;
    }
    void handleDrones(const State& s,Orders& orders) {
        droneInfected=droneRepairs=droneIsolations=droneFinishes=droneInterceptions=0;
        if(watchFriendlyShot) {
            watchFriendlyShot=false;
            for(const auto& gun:s.own) if(lineTank(gun)) {
                const auto& raw=*gun.raw;
                S id=raw["target"].string();
                if(id.empty() || raw["mission"].string()!="Attack" || s.enemies.contains(id)) continue;
                // A repair may have ejected the parasite since the last order.
                for(const auto& u:s.own) if(u.id==id && lineTank(u)) {
                    watchFriendlyShot=true;
                    if((!criticalTank(u) || clearance(s,u,u.p)<9) && capable(raw,"stop"))
                        orders.add(ra_arena::request::stop(s.tick,gun.id),gun.id);
                }
            }
        }
        for(const auto& e:s.foes) if(e.type=="DRON") interceptDrone(s,orders,e);
        for(const auto& tank:s.own) if(infestedTank(tank)) {
            ++droneInfected;
            if(!orders.actors.contains(tank.id) && !repairInfested(s,orders,tank)) {
                const int gap=clearance(s,tank,tank.p);
                const auto& raw=*tank.raw;
                bool moving=raw["moving"].boolean();
                Point dest{num(raw["destinationX"],-1),num(raw["destinationY"],-1)};
                bool leaving=moving && dest.valid() && clearance(s,tank,dest)>gap;
                const bool firing=!moving && gap>=9 && finishInfested(s,orders,tank);
                if(!leaving && !firing) {
                    const V* move=nullptr;
                    int best=gap;
                    if(gap<16) for(const auto& a:s.view["actions"].array()) {
                        if(a["kind"].string()!="move" || a["unit"].string()!=tank.id) continue;
                        Point q=pos(a);
                        if(!q.valid() || d2(q,tank.p)>49) continue;
                        int space=clearance(s,tank,q);
                        if(space>best) {move=&a;best=space;}
                    }
                    if(move && orders.push(*move)) ++droneIsolations;
                    else if(moving && capable(raw,"stop") &&
                            orders.add(ra_arena::request::stop(s.tick,tank.id),tank.id)) ++droneIsolations;
                }
            }
            // Do not let squad regroup, a miner alarm or fight() take this
            // vehicle back through the column while the parasite is present.
            orders.actors.insert(tank.id);
        }
    }
