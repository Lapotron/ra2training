// Replan one order at a time against current legal offers. The price estimate
// is for the remaining work on the queue, not the full cost of every item.
private:
    int moneyTick=-2, cashBefore=0, lastSale=-500, drySince=-1, lastRepair=-500;
    std::map<std::string,int,std::less<>> priorWork;
    double receiptsPerTick=0.;
    int forecast=0, committed=0, saves=0, refunds=0;
#ifdef FIELD_INCOME
    int refineryAt=-1000, priorRefs=0;
#ifdef FIELD_RESEARCH
    int thirdMinerReady=-1;
#endif
#endif
#ifdef FIELD_SALVAGE
    int lastEngineer=-1000;
#endif
#ifdef FIELD_RESERVE
    std::array<int,10> fundingHistory{};
    int fundingSlot=0;
    bool cashPressure(const State& s) {
        if (s.tick%8==0) {
            fundingHistory[fundingSlot]=s.credits<200;
            fundingSlot=(fundingSlot+1)%int(fundingHistory.size());
        }
        return std::count(fundingHistory.begin(),fundingHistory.end(),1)>=3;
    }
#endif

    static int fieldPrice(const Cache& cache,S item) {
        if (auto row=cache.type(item)) {
            int actual=num((*row)["price"]);
            if (actual>0 && actual<50000) return actual;
        }
        // Unknown options are never invented. These reserves only apply when
        // an actual offer lacks a price in the public match metadata.
        if (oneof(item,{"NAPOWR","NAHAND","NALASR"})) return 600;
        if (oneof(item,{"NAWEAP","NAREFN","NATECH","ZEP"})) return 2000;
        if (item=="HTNK") return 900;
        if (item=="HARV") return 1400;
        if (item=="APOC") return 1750;
        if (item=="DOG") return 200;
        if (item=="SENGINEER") return 500;
        if (item=="E2") return 100;
        if (item=="DESO") return 600;
        if (item=="NAMISL") return 5000;
        if (item=="NAIRON") return 2500;
        return 1000;
    }

    void fieldBudget(State& s, Orders& orders, Intent intent, int threats, const Cache& cache) {
        auto& n=s.count;
        int mines=n[f.miner], plants=n[f.power]+n["NANRCT"], refs=n[f.refinery], factories=n[f.factory];
        int armorCount=n[f.tank]+n["APOC"];
        bool lab=n[f.lab]>0, radar=n[f.radar]>0;
        int active=mines;
#ifdef FIELD_MINING
        active=activeMiners(s);
#endif
        // Reconstruct cash receipts conservatively from changes in credits
        // and the progress of continuing orders. Ignore refunds and cap spikes.
        int paid=0;
        std::map<std::string,int,std::less<>> work;
        committed=0;
        for(const auto& q:s.view["production"].array()) {
            auto code=q["type"].string();
            auto price=fieldPrice(cache,code);
            int progress=std::clamp(num(q["progress"]),0,100);
            int cost=(price*(100-progress)+99)/100;
            if(q["state"].string()=="ready") cost=0;
            if(auto old=priorWork.find(code);old!=priorWork.end()) paid+=std::max(0,old->second-cost);
            work[std::string(code)]=cost;
            committed+=cost+price*std::clamp(num(q["queued"]),0,8);
        }
        if (s.tick==moneyTick+1) {
            int deposit=std::clamp(s.credits-cashBefore+paid,0,1600);
            receiptsPerTick*=.983;
            if(s.tick-lastSale>5) receiptsPerTick+=.017*deposit;
        } else receiptsPerTick=0.;
        cashBefore=s.credits; moneyTick=s.tick; priorWork=std::move(work);
        forecast=refs?std::min(int(receiptsPerTick*45),active*430):0;
        int free=s.credits+forecast-committed;
#ifdef FIELD_RESERVE
        const bool starved=cashPressure(s);
        // Do not rely on a forecast to pay for a discretionary building when
        // prior production has spent several recent samples waiting for income.
        if(starved) free-=forecast*3/4;
#endif
        int reserve=active<2?100:250;
        bool refComing=priorWork.contains(f.refinery), truckComing=priorWork.contains(f.miner);
#ifdef FIELD_INCOME
        // Allow the free truck time to exit a new refinery before ordering another.
        if(refs>priorRefs && priorRefs>0) refineryAt=s.tick;
        priorRefs=refs;
        const bool exiting=refs && s.tick-refineryAt<5;
#endif
        int due=mines+refComing+truckComing;
        bool crippled=(!refs || !mines) && s.tick>200;
        if(!crippled || s.credits>250) drySince=-1;
        else if(drySince<0) drySince=s.tick;

        if(drySince>=0 && s.tick-drySince>=18 && s.tick-lastSale>32) {
            // When income has stopped, release one commitment then replan.
            // Protect the last sources of power, production and ore delivery.
            const V* best=nullptr;
            int value=0;
            for(const auto& a:s.view["actions"].array()) {
                auto k=a["kind"].string(), t=a["type"].string();
                int rank=0;
                if(k=="cancel" && !oneof(t,{f.miner,f.refinery,f.power,f.factory})) rank=10;
                if(k=="sell" && !a["unit"].string().empty()) {
                    if(t==f.factory && factories>1) rank=9;
                    if(t==f.refinery && refs>1) rank=8;
                    if(t==f.lab && lab) rank=7;
                    if(t==f.radar && radar && !lab) rank=6;
                    if(t==f.power && plants>1 && s.power>=150) rank=5;
                }
                if(rank>value) {value=rank;best=&a;}
            }
            if(best && orders.push(*best)) {lastSale=s.tick;++refunds;return;}
        }
        // Recheck capacity and the shared purse after every accepted request.
        auto buy=[&](S item,bool urgent=false) {
            auto it=s.produce.find(item);
            if(it==s.produce.end()) return false;
            const auto& offer=*it->second;
            S lane=offer["category"].string();
            if(s.busy.contains(lane) || orders.lanes.contains(lane)) return false;
            int cost=fieldPrice(cache,item);
            if(!urgent && (free<cost+reserve || s.credits<100)) {++saves;return false;}
            if(!orders.push(offer)) return false;
            free-=cost;
            if(scout(item)){++dogOrders;lastScout=s.tick;}
            if(engineer(item)) ++engineerOrders;
            return true;
        };
        for(const auto& a:s.view["actions"].array())
            if(a["kind"].string()=="resume" && s.credits>0) orders.push(a);

        bool growing=intent[0]==1, technical=intent[0]==2;
        int closeArmor=0, hostileArmor=0, infantry=0, flyers=0;
        for(const auto& u:s.own) if(armor(u.type) && d2(u.p,home)<20*20) ++closeArmor;
        for(const auto& e:s.foes) if(d2(e.p,home)<=32*32) {
            hostileArmor+=armor(e.type);
            infantry+=e.category=="infantry" && !scout(e.type);
            flyers+=e.aerial();
        }
        bool pressure=threats>1 || hostileArmor>closeArmor || flyers>0;
        if(!plants) buy(f.power,true);
        if(!refs && !refComing) buy(f.refinery,true);
        if(!n[f.barracks]) buy(f.barracks,true);
#ifdef FIELD_INCOME
        if(!factories && !mines && refs==1 && !refComing && !exiting && s.tick>220)
            buy(f.refinery,true);
#else
        if(!factories && !mines && refs && !refComing && s.tick>220) buy(f.refinery,true);
#endif
        if(!factories && refs) buy(f.factory,true);
        if(refs && factories && !mines && !truckComing && !refComing
#ifdef FIELD_INCOME
                && !exiting
#endif
        ) buy(f.miner,true);
        if(n[f.barracks] && !lastBase.valid() && s.tick-lastScout>=28 && dogOrders<2 && s.credits>=650)
            buy(f.dog);
        if(!refs || !factories || !mines) return;
        if(s.power<0) buy(f.power,true);
#ifdef FIELD_INCOME
        // Change one decision between the two matched controllers. This
        // affects expansion with two working trucks, never a replacement.
#ifdef FIELD_ARMOR_FIRST
        const int thirdTruckAfter=(mines==2 && active==2)?4:2;
#else
        constexpr int thirdTruckAfter=2;
#endif
#endif
#ifdef FIELD_SWEEP
        // The selected economy arm gives armor first use of the vehicle
        // lane. Keep emergency AA and replacement miners available.
        if(leanBudget && !pressure && active>=2 && !truckComing
#ifdef FIELD_INCOME
                // A bare two-truck economy can otherwise spend every free
                // vehicle slot on armor until the first ore field runs dry.
                && (active>=3 || armorCount<thirdTruckAfter)
#endif
        )
            buy(f.tank,committed==0 || free>=250);
#endif

        // A refinery supplies its own truck. Do not start a second truck
        // during that build unless we can pay for both and defend the base.
        int goal=std::clamp(opening[1]-'0'+int(growing),4,7);
        if(active+1<mines) goal=std::min(goal,mines);
#ifdef FIELD_INCOME
        // Fund a first tank alongside the refinery truck. A pending structure
        // and its free vehicle count against the same economy goal.
        bool committedRef=refComing || exiting;
        bool reserveArmor=armorCount<thirdTruckAfter || (mines>=3 && armorCount<4);
#ifdef FIELD_RESEARCH
        if(policyControl) {
            // At two working miners the growth, tech and armor choices wait
            // for two, three and four tanks respectively. Never relax a
            // stricter opening or wait indefinitely for replacement armor.
            if(mines!=2 || active!=2 || committedRef || truckComing) thirdMinerReady=-1;
            else if(armorCount>=thirdTruckAfter) {
                if(thirdMinerReady<0) thirdMinerReady=s.tick;
                if(s.tick-thirdMinerReady<96 && s.produce.contains(f.tank))
                    reserveArmor|=armorCount<(growing?2:technical?3:4);
            }
        }
#endif
        if(refs==1 && !pressure && !committedRef && !truckComing && due<4 &&
                free>=fieldPrice(cache,f.refinery)+fieldPrice(cache,f.tank)+reserve) {
            if(buy(f.refinery)) {++due;committedRef=true;}
        }
        if(!committedRef && !truckComing && due<3 && (!pressure || mines<=1)) {
            if((mines<2 || !reserveArmor) &&
               buy(f.miner,mines<2 || (active==2 && free>=900 && armorCount>=thirdTruckAfter))) ++due;
        }
#else
        if(refs<2 && due<4 && !pressure && s.credits>=1400) {
            if(buy(f.refinery, mines<=1)) ++due;
        }
        if(due<3 && (!pressure || mines<=1)) {
            if(buy(f.miner, mines<=1 || (free>=650 && active>=1))) ++due;
        }
#endif
        if((flyers || (s.tick-lastAir<80 && armorCount>=3)) && s.aa<(flyers>=3?2:1))
            buy(f.aa,flyers && s.credits>=300);
        if(infantry>=3 && !n["DESO"] && radar) buy("DESO");
        if(infantry>=2 && !n[f.pill] && closeArmor<3 && s.credits>550) buy(f.pill);
#ifdef FIELD_INCOME
        if(!pressure && !committedRef && !truckComing && !reserveArmor &&
                due<goal && active==mines && free>=fieldPrice(cache,f.miner)+fieldPrice(cache,f.tank)+reserve) {
            int waiting=0;
            for(const auto& u:s.own) if(miner(u.type) && num((*u.raw)["cargo"])>0 &&
                !(*u.raw)["moving"].boolean() && (*u.raw)["mission"].string()=="Enter") ++waiting;
            if(refs==2 && waiting>=2 && active>=5 && armorCount>=6 && s.power>=50 && free>=4200)
                buy(f.refinery);
            else buy(f.miner);
        }
#else
        if(!pressure && due<goal && (armorCount>=2 || due<3) &&
                (due<4 || free>=2400) && !refComing) {
            if(refs<3 && due>=4 && free>=3300) buy(f.refinery);
            else buy(f.miner);
        }
#endif
        bool secure=active>=3 && !pressure && armorCount>=3;
        bool seekTech=technical || opening[3]>='2' || armorCount>=5;
        bool wantRadar=!radar && (secure || (active>=2 && flyers));
        bool wantLab=radar && !lab && secure && (seekTech || free>3500) && armorCount>=4;
#ifdef FIELD_RESEARCH
        // With a small garrison a discretionary radar can use the next
        // tank payment. Keep the original response to enemy contact.
        if(policyControl && wantRadar && !technical && !threats && !hostileArmor && !infantry &&
                !flyers && s.tick-lastAir>=80 && armorCount<(growing?4:5) &&
                free-forecast < fieldPrice(cache,f.radar)+fieldPrice(cache,f.tank)+reserve)
            wantRadar=false;
#endif
#ifdef FIELD_INCOME
        if(free<fieldPrice(cache,f.lab)+fieldPrice(cache,f.tank)+reserve) wantLab=false;
#endif
#ifdef FIELD_RESERVE
        // Keep enough of the shared purse for the next armor payment.
        bool surplus=!starved || s.credits>=3500;
        if (!surplus || free<fieldPrice(cache,f.lab)+fieldPrice(cache,f.tank))
            wantLab=false;
        if (!surplus) secure=false;
#endif
        int headroom=wantLab?100:wantRadar?50:25;
#ifdef FIELD_RADAR_RESERVE
        // Our first radar tends to coincide with the third miner. Count
        // cash in hand after accepted orders. A forecast cannot pay both.
        const int package=fieldPrice(cache,f.radar)+fieldPrice(cache,f.tank)+
                          (s.power<50 ? fieldPrice(cache,f.power) : 0);
        const bool waitRadar=!radar && !flyers && (armorCount<6 || free-forecast<package);
        if(waitRadar) {wantRadar=false;headroom=0;}
#endif
        if(lab && !n["NANRCT"] && secure && s.power<210) buy("NANRCT");
        else if(s.power<headroom && (secure || s.power<15)) buy(f.power);
        if(wantRadar && s.power>=50) buy(f.radar);
        if(wantLab && s.power>=100) buy(f.lab);
        if(secure && active>=4 && factories<2 && free>=3600) buy(f.factory);
        if(lab && secure && s.power>=180) {
            if(!n["NAIRON"] && armorCount>=5) buy("NAIRON");
            if(!n[f.special] && armorCount>=6 && free>=6000) buy(f.special);
        }
        if(lab && armorCount>=3 && n["APOC"]*3<armorCount && (technical || free>=2550)) buy("APOC");
        if(armorCount>=5 && radar && !n["V3"] && !pressure && lastBase.valid()) buy("V3");
        // Keep one armor queue working through normal harvest payment gaps,
        // but do not pile fresh debt on top of depleted construction lanes.
        bool needArmor=pressure || armorCount<4 || (active>=3 && free>=200);
        const bool additionalWork=free<s.credits+forecast-committed;
        bool bridge=free>=250 || (committed==0 && active>=2);
        buy(f.tank,needArmor && bridge && (!additionalWork || pressure || free>=reserve+650));
#ifdef FIELD_SALVAGE
        // Support a visible capture opportunity with a single engineer.
        if(!pressure && active>=2 && armorCount>=3 && n[f.barracks] && !n["SENGINEER"] &&
                s.tick-lastEngineer>=120 && engineerOrders<3 && free>=1250) {
            for(const auto& e:s.foes) {
                if(!e.building() || !(yard(e.type) || factory(e.type) || refinery(e.type) ||
                    barracks(e.type) || valuable(e.type))) continue;
                int escort=0, risk=0;
                for(const auto& u:s.own) if(armor(u.type) && d2(u.p,e.p)<=20*20) ++escort;
                for(const auto& u:s.foes) if((u.fighter() || armedDefense(u.type)) &&
                    d2(u.p,e.p)<=12*12) ++risk;
                if(escort>=2 && risk<escort && buy("SENGINEER")) {lastEngineer=s.tick;break;}
            }
        }
#endif
        if(radar && active>=3 && n["DESO"]<2 && (infantry || intent[1]==2) && armorCount>=2)
            buy("DESO");
        if(flyers && !n[f.sam] && !s.aa && s.power>=50) buy(f.sam);
        if(s.tick-lastRepair>=16 && free>reserve+100 && s.credits>300) {
            const V* best=nullptr;
            int rank=-1;
            for(const auto& a:s.view["actions"].array()) if(a["kind"].string()=="repair")
                for(const auto& b:s.own) if(b.id==a["unit"].string() && b.building() && b.hp<78 &&
                        !(*b.raw)["repairing"].boolean()) {
                    int value=100-b.hp+(yard(b.type)?180:factory(b.type)||refinery(b.type)?110:0);
                    if(value>rank){best=&a;rank=value;}
                }
            if(best && orders.push(*best)) lastRepair=s.tick;
        }
    }
