// Optional extension included inside Strategy by strategy_v2.hpp when
// ICE_TACTICS_V3 is defined. Same observations, action indices and wire format.
// Only mechanized openings use these alternatives. All fields are per match.

    int buildAfter=0, incomeLost=-1, lastSale=-1000;
    struct ScoutProgress {
        Point start;
        int since=-1, seen=-1;
    };
    std::map<std::string,ScoutProgress,std::less<>> scoutProgress;

    Point scoutRoute(const State& s,const Unit& scoutUnit,Point goal) {
        auto& watch=scoutProgress[std::string(scoutUnit.id)];
        // Even an accepted march into unexplored cells can be unreachable.
        // An alias is only a key for tracking our own scout's movement. Commands
        // below always use the current view and the observed position.
        if (watch.seen!=s.tick-1 || !watch.start.valid() || d2(scoutUnit.p,watch.start)>=4) {
            watch.start=scoutUnit.p;
            watch.since=s.tick;
        }
        watch.seen=s.tick;
        int stalled=s.tick-watch.since;
        if (stalled<7 || dist(scoutUnit.p,goal)<5) return goal;
        Point via=approach(scoutUnit.p,goal,std::min(24,dist(scoutUnit.p,goal)/2));
        int side=(stalled/7)%2?1:-1;
        int offset=4+2*((stalled/14)%4);
        if (std::abs(goal.x-scoutUnit.p.x)>std::abs(goal.y-scoutUnit.p.y)) via.y+=side*offset;
        else via.x+=side*offset;
        if (via.valid() && ra_arena::explored_cell_at(s.view,via.x,via.y).kind!=2) return via;
        return approach(scoutUnit.p,center,10);
    }

    void adaptProduction(State& s,Intent& expert) {
        auto& n=s.count;
        int miners=n[f.miner], refs=n[f.refinery], factories=n[f.factory];
        int core=n[f.tank]+n["APOC"], funds=s.credits;
        bool airThreat=s.tick-lastAir<100;
        bool bootstrap=!n[f.power] || s.power<0 || !n[f.barracks] || !refs || !factories;
        if ((!miners || !refs) && funds<300 && s.tick>260) {
            if (incomeLost<0) incomeLost=s.tick;
        } else incomeLost=-1;
        if (bootstrap) return;

        // Keep the building lane available to the policy between mandatory
        // builds. Action 0 reserves cash for a short interval, which avoids a
        // stream of identical no-ops and lets an expensive unit finish first.
        std::fill_n(legal.begin(),8,0.f);
        expert[0]=0;
        auto add=[&](int id,bool allowed,bool preferred=true) {
            if (!allowed || !offered(s,structures[id])) return;
            legal[id]=1;
            if (preferred && !expert[0]) expert[0]=id;
        };
        bool canBuild=s.tick>=buildAfter;
        bool rich=funds>=2600 && miners>=4;
        bool canTech=miners>=3 && (core>=4 || rich) && !threatCount;
        bool wantTech=opening[3]>='2';
        bool basicPower=s.power<20 && funds>=450;
        bool expansion=refs<2 && (funds>=1300 || miners<=1);
        add(2,expansion);
        add(1,basicPower);
        if (canBuild) {
            add(1,s.power<55 && funds>=1100 && canTech, s.power<30);
            add(4,factories<2 && canTech && funds>=1800,rich && core>=5);
            add(5,!n[f.radar] && ((canTech && funds>=1100) || (airThreat && funds>=650)),
                  airThreat || (wantTech && funds>=1450) || rich);
            add(2,refs<3 && miners<5 && core>=3 && !threatCount && funds>=1700,miners<4 && funds>=2050);
            add(6,n[f.radar] && !n[f.lab] && canTech && core>=5 && funds>=1750,
                  (wantTech && funds>=2150) || rich);
            add(7,n[f.lab] && canTech && funds>=2350,rich);
        }
        if (!expansion && !basicPower) legal[0]=1;
        if (std::none_of(legal.begin(),legal.begin()+8,[](float x){return x!=0;})) legal[0]=1;

        // A large visible infantry group in the far enemy base is not an air
        // raid. Reserve scarce credits for income and a coherent armour group.
        auto disable=[&](int i) { legal[8+i]=0; };
        if (!airThreat && (core<5 || !threatCount || s.aa>0)) disable(3);
        if (!airThreat) disable(7);
        if (core<5 || funds<1300 || n["V3"]>=1) disable(5);
        if (!threatCount && (core<4 || funds<900 || n["DESO"]>=1)) disable(6);
        if (funds<1000 || core<4) disable(4);
        bool refineryPending=expert[0]==2;
        for (const auto& q:s.view["production"].array()) refineryPending|=refinery(q["type"].string());
        if (miners<4 && !refineryPending && !threatCount && offered(s,f.miner)) {
            legal[9]=1;
            if (miners<3 || (core>=2 && funds>=750)) expert[1]=1;
        }
        if (!miners && legal[9]) {
            std::fill(legal.begin()+8,legal.begin()+16,0.f);
            legal[9]=1;
            expert[1]=1;
        }
        if (miners>=4 && core<5 && legal[10]) disable(1);
        if (expert[1]==0 || !legal[8+expert[1]]) {
            expert[1]=0;
            for (int i:{2,1,3,4,5,6,7}) if (legal[8+i]) { expert[1]=i; break; }
        }
        legal[8]=float(!expert[1]);
    }

    // Loss of the last refinery or miner can strand a stalled unit or tech
    // queue indefinitely. Recover committed credits first, then sell one
    // redundant building at a time, only when replacement income is possible.
    void restoreIncome(State& s,Orders& orders) {
        if (incomeLost<0 || s.tick-incomeLost<24 || s.tick-lastSale<40) return;
        auto& n=s.count;
        if (!n[f.refinery] ? !s.yards : (!n[f.factory] && !s.yards)) return;
        for (const auto& a:s.view["actions"].array()) {
            if (a["kind"].string()!="cancel") continue;
            S t=a["type"].string();
            if (t.empty() || t==f.power || t==f.refinery || t==f.miner || t==f.factory) continue;
            if (orders.push(a)) {lastSale=s.tick; return;}
        }
        const V* best=nullptr;
        int bestValue=0;
        for (const auto& a:s.view["actions"].array()) {
            if (a["kind"].string()!="sell" || a["unit"].string().empty()) continue;
            S t=a["type"].string();
            int value=(t==f.factory && n[t]>1)?5:(t==f.refinery && n[t]>1)?4:
                      t==f.lab?3:t==f.radar?2:(t==f.barracks && n[t]>1)?1:0;
            if (value>bestValue) {best=&a;bestValue=value;}
        }
        if (best && orders.push(*best)) lastSale=s.tick;
    }

    void planManeuver(State& s,Intent& expert) {
        auto& n=s.count;
        int core=n[f.tank]+n["APOC"];
        int range=lastBase.valid()?dist(home,lastBase):2*dist(home,center);
        bool emergency=threatCount>=2 && nearbyArmor<=threatCount;
        bool stranded=s.tick>300 && ((!s.yards && !n[f.factory]) ||
                       (incomeLost>=0 && s.tick-incomeLost>160 && s.credits<100));
        bool tactical=s.tick%8==0 && s.combat>0;
        bool pushing=previous[2]==0 && s.tick<=waveUntil;
        bool eligible=tactical && (previous[2]==0 ? !pushing :
                      (s.tick-lastPosture>=40 || (emergency && previous[2]!=2)));
        // Minimum launch strength grows with the distance and visible armour.
        // If production is gone, surviving forces may make one final attack.
        int minimum=std::clamp(3+range/40,4,7);
        int desired=std::clamp(std::max({minimum+1, strength(), enemyArmor+2}),5,10);
        bool launch=stranded || (core>=minimum && !emergency &&
                      (lastBase.valid() || lastMine.valid() || core>=desired));
        expert[2]=s.combat?previous[2]:1;
        if (eligible) {
            lastPosture=s.tick;
            legal[16]=float(launch);
            legal[17]=1;
            legal[18]=float(threatCount || (lastArmy.valid() && dist(home,lastArmy)<35));
            expert[2]=emergency ? 2 : (launch && (stranded || core>=desired)) ? 0 : 1;
        }
        legal[16+expert[2]]=1;

        // Keep the target and posture compatible even when the network samples
        // the two arguments independently. Reconsider a locked target only on
        // launch, contact loss or when the fighting front has changed.
        bool offensive=legal[16]!=0;
        bool intercept=lastArmy.valid() && (!offensive || dist(lastArmy,home)>20 || stranded);
        std::array<bool,5> present={lastBase.valid(),lastMine.valid(),intercept,
                                   !lastBase.valid(),threatCount>0 && !offensive};
        bool invalid=!present[previous[3]];
        bool select=tactical && (invalid || (eligible && offensive) ||
                    (s.tick-lastTarget>=80 && (offensive || threatCount>0)));
        if (!invalid && !select) expert[3]=previous[3];
        else {
            lastTarget=s.tick;
            expert[3]=(emergency && present[4])?4:lastBase.valid()?0:lastMine.valid()?1:3;
            if (select) {
                for (int i=0;i<5;i++) legal[19+i]=float(present[i]);
                if (offensive && present[2] && enemyArmor>=core && dist(lastArmy,home)<range/2)
                    expert[3]=2;
            }
        }
        legal[19+expert[3]]=1;
    }

    void beginManeuver(const State& s,Intent intent,Point target) {
        if (!intent[0] && std::count(legal.begin(),legal.begin()+8,1.f)>1) buildAfter=s.tick+32;
        if (intent[2]!=0) waveUntil=-1;
        else if (previous[2]!=0 || s.tick==lastPosture) {
            // Include transit and combat time, then reopen a real choice.
            int duration=std::clamp(dist(home,target)*2+72,160,352);
            waveUntil=s.tick+((duration+7)/8)*8-1;
        }
    }

    static bool coverAssault(const Unit& u,const Unit& e,int range,Point goal,bool push,int& score) {
        bool lethalInf=oneof(e.type,{"YURI","YURIPR","GGI","CLEG","DESO","SHK","BORIS","TANY"});
        if (push && e.category=="infantry" && dist(u.p,goal)>7 && !(lethalInf && range<=8)) return false;
        // Win the close fight before pathing through it to a distant factory.
        // Units in the same engagement favor the same damaged threats.
        if (range<=8 && (armor(e.type) || lethalInf || armedDefense(e.type))) {
            score+=200+std::clamp(100-e.hp,0,100);
            if (range<=6) score+=90;
        }
        return true;
    }
