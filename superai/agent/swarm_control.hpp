// Included inside Strategy for the opt-in mechanized controller. Keep only
// coordinates and time between views. Never persist unit aliases or candidates.
private:
    struct Swarm {
        Point center, guard;
        int readySince=-1, recoverUntil=-1, escort=0, near=0;
        bool desperate=false, armoredWave=false;
    } swarm;

    static bool swarmMember(const Unit& u) {
        return u.fighter() && !u.aerial() && !scout(u.type) && u.p.valid();
    }

    static bool spearhead(const Unit& u) {
        return swarmMember(u) && armor(u.type) && u.type!="V3" && u.hp>30;
    }

    static bool swarmThreat(const Unit& e) {
        return (e.fighter() && !scout(e.type)) || engineer(e.type);
    }

    void swarmTactics(State& s, Intent& expert) {
        int core=0, localThreats=0, nearest=1000, support=0;
        swarm.guard={};
        // Use a compact group as the anchor. Prefer the previous front over
        // newly produced units on a tie. A detached scout cannot move it.
        int best=-100000;
        Point anchor;
        for (const auto& u:s.own) {
            if (!swarmMember(u)) continue;
            if (!spearhead(u)) { ++support; continue; }
            ++core;
            int count=0;
            for (const auto& other:s.own)
                count+=spearhead(other) && d2(other.p,u.p)<=12*12;
            int rank=count*100-std::min(80,dist(u.p,swarm.center.valid()?swarm.center:home));
            if (rank>best) { best=rank; anchor=u.p; swarm.near=count; }
        }
        if (!core) swarm.near=0;
        swarm.center=anchor.valid()?anchor:home;
        int frontPower=0;
        for (const auto& e:s.foes) {
            if (!e.p.valid() || !swarmThreat(e)) continue;
            if (armor(e.type) && !e.aerial() && dist(e.p,swarm.center)<=13) ++frontPower;
            int reach=dist(e.p,home);
            // Protect working miners too. Distant ore fields do not justify
            // recalling the entire main group.
            if (reach>18 && reach<=36) {
                for (const auto& u:s.own)
                    if (miner(u.type) && d2(u.p,e.p)<=8*8) { reach=17; break; }
            }
            if (reach>18 || (e.aerial() && !s.aa && !s.count["APOC"])) continue;
            ++localThreats;
            int rank=reach-(engineer(e.type)?9:armor(e.type)?4:0);
            if (rank<nearest) { nearest=rank; swarm.guard=e.p; }
        }
        swarm.escort=localThreats?std::min(4,localThreats+1):0;
        swarm.desperate=s.tick>300 && ((!s.yards && !s.count[f.factory]) ||
            (!s.count[f.miner] && s.credits<100 && s.tick>1050));
        const bool crisis=localThreats>=2 && nearbyArmor<=localThreats;
        const bool pushing=s.combat>0 && previous[2]==0 && s.tick<=waveUntil;
        const bool away=dist(home,swarm.center)>18;
        const bool collapse=pushing && !swarm.desperate &&
            ((swarm.armoredWave && core<2) || (away && frontPower>=swarm.near+3));
        if (collapse) swarm.recoverUntil=s.tick+32;
        const int route=lastBase.valid()?dist(home,lastBase):2*dist(home,center);
        const int minimum=std::clamp(2+route/50,3,5);
        const bool assembled=swarm.near>=minimum || (swarm.near>=3 && (support>=3 || s.tick>=640)) ||
            (s.tick>=880 && swarm.near>=2 && support>=2) || (core==0 && support>=8);
        const bool ready=s.combat && (swarm.desperate ||
            (assembled && !crisis && s.tick>=swarm.recoverUntil));
        if (!ready) swarm.readySince=-1;
        else if (swarm.readySince<0) swarm.readySince=s.tick;
        const int waiting=ready?s.tick-swarm.readySince:0;
        const bool committed=pushing && !collapse && (!crisis || away);
        const bool opportunity=s.tick%8==0 && s.combat>0 && !committed &&
            (previous[2]==0 || s.tick-lastPosture>=32 || (crisis && previous[2]!=2));
        expert[2]=committed?0:(crisis || (previous[2]==2 && localThreats))?2:1;
        if (opportunity) {
            lastPosture=s.tick;
            // Reserve genuine timing choices until a group has waited more
            // than two evaluation windows with no reason to stand down.
            bool advance=ready && (swarm.desperate || (waiting>=80 && !localThreats));
            legal[16]=float(ready);
            legal[17]=float(!advance);
            legal[18]=float(!advance && localThreats);
            bool pressure=core>=std::clamp(strength(),minimum,6) || waiting>=32;
            expert[2]=advance?0:crisis?2:ready && pressure?0:1;
        }
        legal[16+expert[2]]=1;
        // Keep independent network heads mutually compatible. An offensive
        // order cannot choose the home base or chase an unengageable aircraft.
        const bool intercept=lastArmy.valid() && (!legal[16] || dist(lastArmy,home)>18);
        bool reachable=intercept;
        for (const auto& e:s.foes) if (e.p==lastArmy && e.aerial() && !s.aa && !s.count["APOC"])
            reachable=false;
        std::array<bool,5> valid={lastBase.valid(),lastMine.valid(),reachable,
                                  !lastBase.valid(),bool(danger && swarm.guard.valid() && !legal[16])};
        const bool choose=s.tick%8==0 && s.combat && (opportunity || s.tick-lastTarget>=56);
        if (!choose && valid.at(previous[3])) expert[3]=previous[3];
        else {
            lastTarget=s.tick;
            expert[3]=valid[4] && crisis?4:valid[0]?0:valid[1]?1:valid[2]?2:3;
            if (choose) for (int i=0;i<5;i++) legal[19+i]=float(valid[i]);
        }
        legal[19+expert[3]]=1;
    }

    void swarmLaunch(const State& s, Intent intent, Point target) {
        if (intent[2]!=0) { waveUntil=-1; return; }
        if (previous[2]!=0 || s.tick==lastPosture) {
            swarm.armoredWave=swarm.near>=2;
            int travel=std::clamp(dist(swarm.center,target)*2+72,120,352);
            waveUntil=s.tick+((travel+7)/8)*8-1;
            swarm.readySince=-1;
        }
    }

    // Only current Arena attack candidates can become firing orders. The
    // public range, when reported in cells, helps avoid distant bait orders.
    const V* swarmStrike(const State& s,const Cache& cache,const Unit& u,Point goal,int objective,
                         bool pushing,bool defending,const std::map<S,int>& assigned,const Unit*& victim) const {
        auto attacks=s.attacks.find(u.id);
        if (attacks==s.attacks.end()) return nullptr;
        const V* rule=cache.type(u.type);
        const int reported=rule?num((*rule)["primaryRange"]):0;
        int reach=reported>0 && reported<=24?reported:u.type=="V3"?16:armor(u.type)?6:5;
        const V* strike=nullptr;
        int best=-100000;
        for (const auto* a:attacks->second) {
            auto it=s.enemies.find((*a)["target"].string());
            if (it==s.enemies.end()) continue;
            const auto& e=*it->second;
            const int range=dist(u.p,e.p);
            const bool current=(*u.raw)["target"].string()==e.id;
            const bool firing=current && (*u.raw)["targetInRange"].boolean();
            if (e.aerial() && !antiAir(u.type) && u.type!="APOC" && !firing) continue;
            const bool close=firing || range<=reach+1;
            const bool lethal=oneof(e.type,{"MIND","YURI","YURIPR","SREF","CLEG","GGI","BORIS","DESO"});
            if (!close && (range>reach+5 || (!pushing && !defending && range>reach+2))) continue;
            if (!close && !lethal && dist(e.p,goal)>12 && !armor(e.type)) continue;
            if (armor(u.type) && e.category=="infantry" && !lethal && pushing && !defending &&
                dist(u.p,goal)>9 && !firing) continue;
            int score=importance(e,objective)-range*5+(100-e.hp);
            if (current) score+=35;
            if (close) score+=105;
            if (lethal && range<=10) score+=310;
            if (armor(e.type) && close) score+=215;
            if (armedDefense(e.type) && range<=reach+3) score+=185;
            if (e.aerial() && antiAir(u.type)) score+=330;
            if (defending && swarmThreat(e)) score+=engineer(e.type)?270:140;
            if (pushing && !defending) {
                if (objective==0 && (yard(e.type)||factory(e.type))) score+=155;
                if (objective==1 && (miner(e.type)||refinery(e.type))) score+=215;
                if (objective==2 && e.fighter()) score+=125;
            }
            if (auto focus=assigned.find(e.id); focus!=assigned.end()) {
                // Concentrate fire up to a health-scaled volley, then split.
                int shots=e.building()?9:e.category=="infantry"?2:std::max(1,(e.hp+24)/25);
                score+=focus->second<shots?110:-290;
            }
            if (score>best) { best=score; strike=a; victim=&e; }
        }
        return strike;
    }

    void swarmFight(const State& s,Orders& orders,const Cache& cache,Intent intent,Point target) {
        const bool pushing=intent[2]==0 && s.tick<=waveUntil;
        const int objective=intent[3]<=2?intent[3]:0;
        const Point gather=approach(home,target,9);
        std::map<S,int> assigned;
        std::vector<const Unit*> group;
        for (const auto& u:s.own) if (swarmMember(u) && !orders.actors.contains(u.id)) group.push_back(&u);
        if (swarm.guard.valid()) std::stable_sort(group.begin(),group.end(),[&](auto a,auto b){
            return d2(a->p,swarm.guard)<d2(b->p,swarm.guard);
        });
        int guards=0, slot=0;
        for (auto member:group) {
            const auto& u=*member;
            const auto& raw=*u.raw;
            const bool guard=swarm.guard.valid() && (intent[2]==2 ||
                (guards<swarm.escort && dist(u.p,swarm.guard)<24));
            if (guard) ++guards;
            const bool retreat=!guard && !swarm.desperate &&
                ((u.hp<27 && dist(u.p,home)>12) || s.tick<swarm.recoverUntil);
            const bool lagging=pushing && swarm.near>0 && dist(u.p,swarm.center)>18 && !swarm.desperate;
            int friends=0;
            if (lagging) for (auto ally:group)
                friends+=d2(u.p,ally->p)<12*12 && spearhead(*ally);
            bool wait=lagging && friends<2 && dist(u.p,home)<16 && dist(swarm.center,home)>28;
            bool advance=pushing && !guard && !retreat && !wait;
            Point goal=guard?swarm.guard:retreat?home:!advance?gather:
                lagging?swarm.center:u.type=="V3"?approach(target,home,12):target;
            const Unit* victim=nullptr;
            const V* attack=retreat?nullptr:swarmStrike(s,cache,u,goal,objective,advance,guard,assigned,victim);
            if (attack) {
                if (raw["target"].string()==victim->id &&
                    (raw["targetInRange"].boolean() || raw["moving"].boolean() || s.tick%8!=0))
                    ++assigned[victim->id];
                else if (orders.push(*attack)) {
                    ++assigned[victim->id];
                    if (!guard && advance && intent[3]<=2) effective[3]=1;
                    if (!guard && advance && dist(u.p,victim->p)>8) effective[2]=1;
                }
            } else {
                int place=slot++%9;
                if (!guard && !retreat && dist(u.p,goal)>7) {
                    Point spread{goal.x+2*(place%3-1),goal.y+2*(place/3-1)};
                    if (spread.valid()) goal=spread;
                }
                Point dest{num(raw["destinationX"],-1),num(raw["destinationY"],-1)};
                bool moving=raw["moving"].boolean();
                bool change=!moving || (!dest.valid() || d2(dest,goal)>25);
                bool far=d2(u.p,goal)>(advance || guard?4:16);
                bool redirect=moving && change && (retreat || guard || !advance);
                if (goal.valid() && change && (far || redirect) && (!moving || redirect || (s.tick+slot)%8==0)) {
                    auto blocked=avoid.find({goal.x,goal.y});
                    if ((blocked!=avoid.end() && blocked->second>s.tick) ||
                        ra_arena::explored_cell_at(s.view,goal.x,goal.y).kind==2)
                        goal=approach(goal,center,5);
                    if (s.view["exploredTerrain"].is_array() || ra_arena::cell_sample(s.view,goal.x,goal.y)) {
                        int index=int(orders.out.size());
                        if (!retreat && !wait && capable(raw,"attack_march"))
                            orders.add(ra_arena::request::attack_march(s.tick,u.id,goal.x,goal.y),u.id);
                        else if (capable(raw,"march"))
                            orders.add(ra_arena::request::march(s.tick,u.id,goal.x,goal.y),u.id);
                        if (index<int(orders.out.size())) {
                            pendingMoves[index]=goal;
                            if (!guard && !retreat && !wait) {
                                effective[2]=1;
                                if (!lagging) effective[3]=1;
                            }
                        }
                    }
                }
            }
            // Reserve the unit on deliberate hold or continuing attack too.
            // The existing fallback still handles dogs, planes, miners and buildings.
            orders.actors.insert(u.id);
        }
    }
