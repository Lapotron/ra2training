// Included inside Strategy. Retain the original heads and index layout.
// Reevaluate prerequisites from the player's own view every decision.
private:
    int reserveUntil=-1, radarReady=-1, labReady=-1, replacementReady=-1;
    bool maySave=false, incomeEstablished=false;
    int stoppedIncome=-1, lastRefund=-1000;
    int advancedSince=-1, airshipSince=-1, lastAirship=-10000;
    S wantedTech;
    void fundRecovery(State& s, Orders& orders) {
        if(stoppedIncome<0 || s.tick-stoppedIncome<24 || s.tick-lastRefund<40 || s.credits>=80) return;
        auto& n=s.count;
        if(!s.yards && !(n[f.refinery] && n[f.factory])) return;
        // A queued purchase with no income never completes. Cancel optional
        // spending before considering a sale, then wait for the refund.
        const V* refund=nullptr;
        int best=0;
        for(const auto& a:s.view["actions"].array()) {
            S k=a["kind"].string(), t=a["type"].string();
            int rank=0;
            if(k=="cancel" && oneof(t,{"NAINDP","NAMISL","NAIRON","NATECH","NARADR",
                                      "HTNK","APOC","HTK","V3","DESO","FLAKT","NAFLAK"})) {
                rank=9;
                for(const auto& q:s.view["production"].array())
                    if(q["type"].string()==t && num(q["progress"])>=95) rank=0;
            }
            if(k=="sell" && !a["unit"].string().empty()) {
                if (t==f.factory && n[t]>1) rank=6;
                else if(t==f.refinery && n[t]>1) rank=5;
                else if(t=="NAINDP" && n[t]) rank=4;
                else if(t==f.lab && n[t]) rank=3;
                else if(t==f.radar && n[t]) rank=2;
            }
            if(rank>best) {best=rank;refund=&a;}
        }
        if(refund && orders.push(*refund)) lastRefund=s.tick;
    }

    void planEconomy(State& s,Intent& expert) {
        auto& n=s.count;
        const int funds=s.credits, mines=n[f.miner], refs=n[f.refinery];
        const int core=n[f.tank]+n["APOC"];
        const bool radar=n[f.radar]!=0, lab=n[f.lab]!=0;
        const bool underAttack=threatCount>0 && nearbyArmor<=threatCount+1;
        const bool pressure=threatCount>1 || (threatCount && nearbyArmor==0);
        const bool priority=mechanized() && opening[3]>='2';
        const bool air=s.tick-lastAir<100;
        bool buildingMiner=false,buildingRef=false;
        for (const auto& q:s.view["production"].array()) {
            auto t=q["type"].string();
            buildingMiner|=t==f.miner;
            buildingRef|=t==f.refinery;
        }
        maySave=false;
        // Keep a single affordable recovery lane if an attack destroyed income.
        // Do not tie up the last credits with support units or another factory.
        auto only=[&](int h,int id) {
            auto begin=legal.begin()+8*h;
            std::fill_n(begin,8,0.f);
            begin[id]=1;
            expert[h]=id;
        };
        if(mines && refs) incomeEstablished=true;
        if(incomeEstablished && (!refs || !mines)) {
            if(stoppedIncome<0) stoppedIncome=s.tick;
            // A new refinery comes with a truck. Rebuild the missing half
            // first, even with a power deficit or after loss of the barracks.
            only(0,0);
            only(1,0);
            if (!buildingRef && (!refs || (!n[f.factory] && !buildingMiner))) {
                if(offered(s,f.refinery)) only(0,2);
                else if(!n[f.power] && !n["NANRCT"] && offered(s,f.power)) only(0,1);
            } else if (refs && !buildingRef && !buildingMiner && offered(s,f.miner)) only(1,1);
            return;
        }
        stoppedIncome=-1;
        if (!n[f.factory] || !refs || !n[f.barracks] || (!n[f.power] && !n["NANRCT"]) || s.power<0) return;
        const bool needMiner=mines+(buildingRef?1:0)<(refs>=2?4:3);
        const bool recover=needMiner && !buildingMiner && !buildingRef &&
            (mines<=1 || (!underAttack && (mines<3 || core>=2)));
        auto remember=[&](int& since,bool ready) {
            if(!ready) since=-1;
            else if(since<0) since=s.tick;
        };
        remember(replacementReady,recover);
        if (recover && offered(s,f.miner)) {
            legal[9]=1;
            expert[1]=1;
            if(mines<=1 || s.tick-replacementReady>=24) only(1,1);
        }
        if(mines<=1) {
            if(!buildingRef && (mines==0 || funds<1700)) only(0,0);
            if(!mines && !legal[9]) only(1,0);
            return;
        }

        const bool safe=!underAttack && mines>=3 && core>=2;
        const bool stable=safe && (mines>=4 || funds>=2300);
        const bool wantRadar=!radar && ((safe && funds>=750) || (air && funds>=600));
        const bool wantLab=radar && !lab && stable && (core>=3 || funds>=2800)
            && funds>=(priority?950:1300);
        remember(radarReady,wantRadar);
        remember(labReady,wantLab);
        only(0,0);
        const bool powerShort=s.power<20 || (wantRadar && s.power<50) ||
            (wantLab && s.power<100);
        auto offer=[&](int id,bool condition) {
            if (!condition || !offered(s,structures[id])) return;
            legal[id]=1;
            if(!expert[0]) expert[0]=id;
        };
        // Iron Curtain and silo share the defense queue, while reactor and
        // industry use construction. Only select a current Arena offer.
        const bool expansion=refs<2 && (mines<3 || funds>=1550) && !pressure && !buildingMiner;
        const bool reactor=lab && !n["NANRCT"] && s.power<220 && funds>=950 &&
            !underAttack && offered(s,"NANRCT");
        structures[7]="";
        if (reactor) structures[7]="NANRCT";
        else if (lab && s.power>=200 && stable && core>=3) {
            const bool siege=lastBase.valid() && dist(home,lastBase)>35;
            if(siege && funds>=4200 && !n["NAMISL"] && offered(s,"NAMISL")) structures[7]="NAMISL";
            else if(!n["NAIRON"] && funds>=1500 && offered(s,"NAIRON")) structures[7]="NAIRON";
            else if(!n["NAINDP"] && funds>=2100 && mines>=5 && offered(s,"NAINDP")) structures[7]="NAINDP";
        }
        // Keep the time budget across brief cash troughs. It can only force
        // an order that is currently safe, currently offered and powered.
        if(!lab || !n[f.miner] || (!wantedTech.empty() && n[wantedTech])) {
            wantedTech={};advancedSince=-1;
        }
        if(!structures[7].empty() && wantedTech!=structures[7]) {
            wantedTech=structures[7];advancedSince=s.tick;
        }
        if (reactor && s.power<100) offer(7,true);
        offer(1,!reactor && powerShort && funds>=400);
        offer(2,expansion && !(legal[9] && !legal[10] && recover));
        offer(5,wantRadar && s.power>=50);
        offer(6,wantLab && s.power>=100);
        offer(7,!structures[7].empty() && core>=3);
        offer(2,safe && refs<3 && mines<5 && core>=3 && funds>=1750);
        offer(4,stable && n[f.factory]<2 && core>=4 && funds>=2400);
        if (legal[7] && advancedSince>=0 && s.tick-advancedSince>=64) {
            only(0,7);
        } else if(expert[0]) {
            const bool overdue=(legal[5] && s.tick-radarReady>=96) ||
                               (legal[6] && s.tick-labReady>=120);
            // The policy can postpone a purchase for 32 decisions. Persistent
            // low power and a long tech backlog end this optional hold.
            maySave=!powerShort && !expansion && !overdue && funds<3000;
            if(maySave && s.tick<reserveUntil) {only(0,0);maySave=false;}
            else legal[0]=float(maySave);
        }

        // A refinery in progress already supplies a truck. Avoid paying twice.
        if ((buildingRef || (expert[0]==2 && !legal[0])) && mines>=2 && legal[10]) legal[9]=0;
        if (stable && !buildingRef && !buildingMiner && mines<5 && !threatCount &&
            core>=3 && funds>=1250 && offered(s,f.miner) && expert[0]!=2) legal[9]=1;
        if (lab && core>=3 && mines>=4 && !pressure && funds>=1450 && n["APOC"]*3<core &&
            offered(s,"APOC")) {
            legal[12]=1;
            expert[1]=4;
        }
        // Kirovs fill the siege role only after scouting a useful target.
        // Leave index 5 as V3 in all other states. Never trade a replacement
        // miner or the first anti-air vehicle for an airship.
        bool defended=false;
        for(const auto& e:s.foes)
            if((antiAir(e.type) || oneof(e.type,{"NASAM","NAFLAK","YAGGUN","APOC"}))
                    && d2(lastBase,e.p)<=18*18) defended=true;
        const bool siegeAir=lab && stable && !defended && !pressure && lastBase.valid()
            && core>=4 && mines>=4 && !n["ZEP"] && funds>=2100 && legal[10] &&
            !(air && s.aa<2) && offered(s,"ZEP") && s.tick-lastAirship>=500;
        if(siegeAir) {
            if(airshipSince<0) airshipSince=s.tick;
            reinforcements[5]="ZEP";
            legal[13]=1;
            expert[1]=5;
            if(s.tick-airshipSince>=80) only(1,5);
        } else if(!lab || defended || n["ZEP"]) airshipSince=-1;
        if (pressure && core<3 && legal[10] && mines>=2 && !air) only(1,2);
        if (!legal[8+expert[1]]) {
            expert[1]=0;
            for(int id:{2,1,3,4,5,6,7}) if(legal[8+id]) {expert[1]=id;break;}
        }
        legal[8]=float(!expert[1]);
    }

    void rememberSavings(const State& s,Intent intent) {
        if(intent[1]==5 && reinforcements[5]=="ZEP" && effective[1]) {
            lastAirship=s.tick;
            airshipSince=-1;
        }
        if (maySave && !intent[0] && legal[0]) {
            reserveUntil=s.tick+32;
            effective[0]=1;
        }
        if(intent[0]) reserveUntil=-1;
        maySave=false;
    }
