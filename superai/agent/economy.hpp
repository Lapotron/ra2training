// One purse across all production lanes. Uses player-visible deliveries,
// unfinished orders, public prices and the current list of legal requests.
public:
    bool moneyTeacher=false, moneyPolicy=false, traceMoney=false;
    bool decisionPolicy=false, fieldBudgetPolicy=false, humanTech=false, humanCover=false;
    bool humanBunker=false;
private:
    int bunkerOrder=-1, bunkerRecruits=0, nextRecruit=-1, nextGarrison=-1;
    int bunkerHigh=0, bunkerAttempts=0;
    bool bunkerApproach=false;
    bool bunkerSeen=false;
    bool bunkerEnabled() const {
        return humanBunker && humanTech && humanCover && decisionPolicy && moneyPolicy &&
               !moneyTeacher && f.tank=="HTNK";
    }
    // Each offer and alias belongs to this observation. A conscript given a
    // garrison order carries the Capture mission while approaching the door.
    void garrisonBunker(const State& s,Orders& orders) {
        if(!bunkerEnabled()) return;
        for(const auto& b:s.own) if(b.type=="NABNKR" && b.building() && b.p.valid() &&
                !b.id.empty() && b.hp>25 && d2(home,b.p)<=16*16) {
            const auto& raw=*b.raw;
            int cap=num(raw["capacity"]), inside=num(raw["occupants"],-1);
            if(cap!=5 || inside<0 || inside>cap || raw["underConstruction"].boolean() ||
               oneof(raw["mission"].string(),{"Sell","Selling","Deconstruction"})) continue;
            // Do not spend orders indefinitely on a blocked or unreachable door.
            // Only new residents renew the budget. Store no aliases across views.
            if(inside>bunkerHigh) {bunkerHigh=inside; bunkerAttempts=0;}
            if(inside==cap || bunkerAttempts>=10) return;
            int room=cap-inside;
            std::vector<const Unit*> ready;
            for(const auto& u:s.own) if(u.type=="E2" && u.category=="infantry" &&
                    !u.id.empty() && u.hp>0 && u.p.valid() && d2(u.p,b.p)<=14*14) {
                const auto& v=*u.raw;
                S mission=v["mission"].string();
                Point dest{num(v["destinationX"],-1),num(v["destinationY"],-1)};
                if((mission=="Capture" && (!dest.valid() || d2(dest,b.p)<=9)) ||
                   (mission=="Move" && v["moving"].boolean() && dest==b.p)) {
                    --room;
                    orders.actors.insert(u.id);
                    continue;
                }
                if(orders.actors.contains(u.id) || !capable(v,"garrison") ||
                   oneof(mission,{"Capture","Enter","Attack","Unload"}) ||
                   v["targetInRange"].boolean() || v["canFireAtTarget"].boolean()) continue;
                ready.push_back(&u);
            }
            if(s.tick<nextGarrison || room<=0) return;
            std::stable_sort(ready.begin(),ready.end(),[&](auto a,auto c){
                return d2(a->p,b.p)<d2(c->p,b.p);
            });
            // An admitted capture order can return straight to Guard when
            // there is no route. Try one short approach on observed ground.
            if(!inside && !bunkerApproach && bunkerAttempts>=4 && !ready.empty()) {
                bunkerApproach=true;
                Point path;
                int best=10000;
                for(const auto& c:s.view["terrain"].array()) {
                    Point p=pos(c);
                    if(!p.valid() || !(num(c["passable"])&1) || c["obstructed"].boolean() ||
                       d2(p,b.p)>10 || (p.x>=b.p.x && p.x<=b.p.x+1 && p.y>=b.p.y && p.y<=b.p.y+1)) continue;
                    int value=d2(p,b.p)*3+d2(p,ready.front()->p);
                    if(value<best) {best=value;path=p;}
                }
                int moved=0;
                if(path.valid()) for(auto u:ready) {
                    if(moved>=2 || int(orders.out.size())+2>=orders.cap) break;
                    if(capable(*u->raw,"march") && d2(u->p,path)>1 &&
                       orders.add(ra_arena::request::march(s.tick,u->id,path.x,path.y),u->id)) ++moved;
                }
                if(moved) {nextGarrison=s.tick+12;return;}
            }
            if(!ready.empty()) std::rotate(ready.begin(),ready.begin()+bunkerAttempts%ready.size(),ready.end());
            room=std::min({room,2,10-bunkerAttempts});
            for(auto u:ready) {
                if(!room || int(orders.out.size())+2>=orders.cap) break;
                if(orders.add(ra_arena::request::garrison(s.tick,u->id,b.id),u->id)) {
                    --room;
                    ++bunkerAttempts;
                    nextGarrison=s.tick+(bunkerAttempts>4?12:4);
                }
            }
            return;
        }
    }
    struct Bank {
        int due=0, income=0, free=0, trucks=0, armor=0, refs=0, wars=0, plants=0;
        int labs=0, radar=0, queuePct=0, vehiclePct=0, waiting=0, busy=0;
        bool truckComing=false, refComing=false, plantOffer=false;
        int expert=-1, decision=0, equivalent=-1;
        std::string building,vehicle;
    } bank;
    int lastFunds=0, bankTick=-2, nextRef=-1, nextFactory=-1, nextTruck=-1;
    int lastRefs=0, backupSince=-1, vehicleWork=0, idleTicks=0;
    int brokeSince=-1, lastRecovery=-1000, savingSince=-1;
    int escortAir=-1000, escortFoot=-1000, lastEscortOrder=-1000;
    int nextRaidPurchase=0, holdRaidTrack=-1;
    int thirdUntil=-1, nextThirdWait=-1, nextGrid=-1;
    int lastFieldArmor=-1, replenishUntil=-1;
    bool openingBroken=false;
    int lastTechThreat=-1000;
    int earlyDroneOrders=0;
    bool savingIndustry=false;
    double revenue=0;
    std::map<std::string,int,std::less<>> remaining;
    int listCost(const Cache& cache,S item) const {
        if(auto rule=cache.type(item)) {
            int cost=num((*rule)["price"]);
            if(cost>0 && cost<50000) return cost;
        }
        if(oneof(item,{"NAPOWR","NALASR","NAHAND"})) return 600;
        if(oneof(item,{"NAREFN","NAWEAP","NATECH"})) return 2000;
        if(oneof(item,{"NAINDP","NAIRON"})) return 2500;
        if(item=="NARADR") return 1000;
        if(item=="HARV") return 1400;
        if(item=="HTNK") return 900;
        if(item=="DRON") return 500;
        if(item=="HTK") return 500;
        if(item=="SENGINEER") return 500;
        if(item=="APOC") return 1750;
        if(item=="DOG") return 200;
        if(bunkerEnabled() && item=="NABNKR") return 500;
        if(bunkerEnabled() && item=="E2") return 100;
        if(item=="NAMISL") return 5000;
        return 1000;
    }
    void balance(const State& s,const Cache& cache,int decision) {
        bank={};
        bank.decision=decision;
        auto count=[&](S type) {auto it=s.count.find(type);return it==s.count.end()?0:it->second;};
        bank.refs=count(f.refinery); bank.wars=count(f.factory); bank.plants=count("NAINDP");
        bank.trucks=count(f.miner); bank.armor=count(f.tank)+count("APOC");
        bank.labs=count(f.lab); bank.radar=count(f.radar);
        bank.plantOffer=s.produce.contains("NAINDP");
        for(const Unit& u:s.own) if(u.type==f.miner) {
            const V& raw=*u.raw;
            bool loaded=num(raw["cargo"])>0;
            bank.busy+=loaded || raw["moving"].boolean() || raw["mission"].string()=="Harvest";
            bank.waiting+=loaded && !raw["moving"].boolean() && raw["mission"].string()=="Enter";
        }
        if(bank.waiting<2) backupSince=-1;
        else if(backupSince<0) backupSince=s.tick;
        if(lastRefs && bank.refs>lastRefs) nextTruck=std::max(nextTruck,s.tick+8);
        lastRefs=bank.refs;
        std::map<std::string,int,std::less<>> work;
        int paid=0;
        for(const auto& q:s.view["production"].array()) {
            S code=q["type"].string(), lane=q["category"].string(), state=q["state"].string();
            int price=listCost(cache,code), pct=std::clamp(num(q["progress"]),0,100);
            // A queued-only row has no current head. "ready" is already paid.
            int debt=(state=="queued" || state=="ready")?0:(price*(100-pct)+99)/100;
            bank.due+=debt+price*std::clamp(num(q["queued"]),0,99);
            if(state!="queued") {
                if(auto it=remaining.find(code);it!=remaining.end()) paid+=std::max(0,it->second-debt);
                work[std::string(code)]=debt;
                if(lane=="building" || lane=="construction") {
                    bank.building=code;bank.queuePct=pct;
                }
                if(lane=="vehicle") {bank.vehicle=code;bank.vehiclePct=pct;}
            }
            bank.truckComing|=code==f.miner;
            bank.refComing|=code==f.refinery;
        }
        remaining=std::move(work);
        if(bankTick+1!=s.tick) revenue=0;
        else revenue=.98*revenue+.02*std::clamp(s.credits-lastFunds+paid,0,1200);
        bankTick=s.tick; lastFunds=s.credits;
        bank.income=bank.refs?std::min(int(revenue*30),bank.busy*275):0;
        bank.free=s.credits-bank.due;
        vehicleWork=std::clamp(vehicleWork+(bank.vehicle.empty()?-2:1),0,90);
        idleTicks=bank.trucks && !bank.busy?idleTicks+1:0;
    }

    void spend(const State& s,Orders& orders,Intent intent,const Cache& cache) {
        const auto& b=bank;
        auto count=[&](S type){auto it=s.count.find(type);return it==s.count.end()?0:it->second;};
        int enemy=0, infantry=0, airRaid=0;
        for(const auto& e:s.foes) if(e.p.valid() && d2(home,e.p)<=22*22 && !scout(e.type)) {
            enemy+=e.fighter() || engineer(e.type);
            infantry+=e.category=="infantry" && !flying(e);
            airRaid+=flying(e);
        }
        const int trucks=b.trucks+int(b.refComing)+int(b.truckComing);
        const bool pressure=enemy>=2 || (enemy && b.armor<3);
        // Keep only short-lived evidence, never an enemy alias. A barracks,
        // scout dog or lone spy is not a reason to spend on an escort.
        const bool decision=decisionPolicy && !moneyTeacher;
        bool approachThreat=false;
        if(decision) {
            int foot=0;
            for(const auto& e:s.foes) {
                if(!e.p.valid() || e.hp<=0 || scout(e.type)) continue;
                if(d2(home,e.p)<=32*32 && (e.fighter() || engineer(e.type))) approachThreat=true;
                if(flying(e) && !oneof(e.type,{"SPYP","PDPLANE","CMISL","V3ROCKET","DMISL"}))
                    escortAir=s.tick;
                if(e.category=="infantry" && e.fighter() && !flying(e)) ++foot;
            }
            if(foot>=2) escortFoot=s.tick;
        }
        const bool stable=decision && !pressure && !approachThreat && b.armor>=1 &&
            b.busy>=2 && b.trucks>=2;
        const bool secure=stable && !b.waiting;
        // Restoration of a lost harvester, power and immediate defense still
        // come first. Count usable tanks as the squad does, excluding disabled
        // vehicles. One build cycle of cover follows a drop in owned armor.
        const bool field=fieldBudgetPolicy && decision;
        // The human demonstration is a build preference. No replay times,
        // opponent choices, locations or entity identifiers enter the policy.
        const bool coached=humanTech && decision;
        if(coached && (pressure || approachThreat || airRaid)) {
            lastTechThreat=s.tick;
            if(!b.labs) openingBroken=true;
        }
        const bool quiet=coached && !openingBroken && s.tick-lastTechThreat>60 &&
            s.tick<790 && !b.labs && !b.plants && idleTicks<14;
        const bool bunker=bunkerEnabled();
        bool bunkerPending=false, bunkerPresent=false;
        int residents=0;
        if(bunker) {
            for(const auto& u:s.own) if(u.type=="NABNKR" && u.building()) {
                bunkerSeen=true;
                if(u.hp<=25 || !u.p.valid() || d2(home,u.p)>16*16) continue;
                bunkerPresent=true;
                residents+=num((*u.raw)["occupants"]);
            }
            for(const auto& q:s.view["production"].array())
                bunkerPending|=q["type"].string()=="NABNKR";
        }
        int fit=b.armor;
        if(field) {
            if(b.armor<lastFieldArmor) replenishUntil=s.tick+48;
            lastFieldArmor=b.armor;
            for(const Unit& u:s.own) if((u.type==f.tank || u.type=="APOC") &&
               (u.hp<45 || (*u.raw)["parasite"].boolean())) --fit;
        }
        const bool rebuild=field && (fit<4 || (fit<6 && (approachThreat || s.tick<replenishUntil)));
        const bool expansion=!field || (!rebuild && !approachThreat && s.tick>=replenishUntil);
        // Only prepare a raid with a visible, valuable and currently
        // undefended objective. Leave a tank replacement and a cash buffer.
        bool raidWindow=false, rideReady=false;
        if(transportPolicy && expansion && secure && b.trucks>=3 && b.armor>=3 && b.free>=2300 &&
           !airRaid && s.tick-escortAir>72 && s.tick>=nextRaidPurchase &&
           !transportMission.truck.valid() && count("NAHAND") && !count("SENGINEER") &&
           !count("ENGINEER") && !count("YENGINEER") && s.produce.contains("SENGINEER")) {
            for(const auto& u:s.own) if(u.type=="HTK" && u.hp>=70 && !orders.actors.contains(u.id) &&
                    raidManifest(*u.raw) && !num((*u.raw)["occupants"]) && !(*u.raw)["moving"].boolean() &&
                    !(*u.raw)["parasite"].boolean() && !(*u.raw)["canFireAtTarget"].boolean()) {
                for(const auto& barr:s.own) if(barr.type=="NAHAND" && d2(u.p,barr.p)<=25)
                    rideReady=true;
            }
            for(const auto& e:s.foes) {
                if(!e.building() || !e.p.valid() || e.hp<=0 || raidValue(e.type)<3 ||
                   d2(home,e.p)<144 || d2(home,e.p)>48*48) continue;
                if(std::none_of(s.foes.begin(),s.foes.end(),[&](const Unit& v) {
                    return raidDanger(v) && (d2(v.p,e.p)<=64 || raidLane(home,e.p,v.p));
                })) {raidWindow=true;break;}
            }
        }
        // A single truck docking is exactly the delivery a pending order
        // needs. Break the commitment on danger, lost income or dock backup.
        if(rebuild || !stable || b.waiting>=2 || b.armor<2 || trucks!=2 || !b.refs || !b.wars ||
           s.power<0 || !s.produce.contains(f.miner) || s.busy.contains("vehicle"))
            thirdUntil=-1;
        // If the last miner died, fund a replacement before any discretionary
        // order. A fresh refinery and a queued truck are already replacements.
        const bool lostIncome=!b.trucks && b.refs && b.wars && !b.truckComing && !b.refComing;
        if(!lostIncome) brokeSince=-1;
        else {
            savingIndustry=false; savingSince=-1;
            if(brokeSince<0) brokeSince=s.tick;
            auto quote=listCost(cache,f.miner)*(b.plants?3:4)/4;
            auto minerOffer=s.produce.find(f.miner);
            if(b.free>=quote && minerOffer!=s.produce.end() &&
               !s.busy.contains((*minerOffer->second)["category"].string())) {
                orders.push(*minerOffer->second);
            } else if(b.free<quote && s.tick-brokeSince>=12 && s.tick-lastRecovery>=20) {
                const V* choice=nullptr;
                int best=0;
                for(const auto& a:s.view["actions"].array()) {
                    auto k=a["kind"].string(), t=a["type"].string();
                    int rank=0;
                    if(k=="cancel" && oneof(t,{"NAINDP","NATECH","NAMISL","NAIRON","NARADR"})) rank=6;
                    if(k=="sell" && !a["unit"].string().empty() && a["category"].string()=="building") {
                        if(t==f.factory && b.wars>1) rank=5;
                        if(t==f.refinery && b.refs>1) rank=4;
                        if(oneof(t,{"NAIRON","NAMISL"}) && count(t)) rank=3;
                        if(t==f.lab && b.labs) rank=2;
                        if(t==f.radar && b.radar && !b.labs) rank=1;
                    }
                    if(rank>best) {choice=&a;best=rank;}
                }
                if(choice && orders.push(*choice)) lastRecovery=s.tick;
            }
            return;
        }
        const bool growingRoom=!pressure && !b.refComing && !b.truckComing && s.tick>=nextTruck;
        const bool reservePower=s.power>=200;
        // Deliberately idling the vehicle lane drains vehicleWork. Retain its
        // evidence only during this bounded industrial saving period. Recheck
        // affordability, safety and economic strength on every observation.
        const bool industrial=b.labs && b.refs && b.wars && !b.plants && !pressure && b.armor>=3 &&
            b.trucks>=4 && b.busy>=3 && s.tick<2300 && (vehicleWork>=30 || b.free>=5300 || savingIndustry);
        const bool radarReady=!b.radar && b.trucks>=3 && b.armor>=2;
        const bool labReady=b.radar && !b.labs && b.trucks>=3 && b.armor>=3;
        // Accumulate enough for one real project. A bounded wait and a
        // defensive override keep the vehicle line from starving forever.
        bool saveTech=expansion && (!field || fit>=6) && (industrial || labReady || radarReady) && !pressure &&
                      b.armor>=3 && b.busy>=2 && b.building.empty();
        if(!saveTech) savingSince=-1;
        else if(savingSince<0) savingSince=s.tick;
        if(saveTech && s.tick-savingSince>=85) {
            saveTech=false;
            if(s.tick-savingSince>=117) savingSince=s.tick;
        }
        const int goal=mechanized()?std::clamp(opening[1]-'0',4,6):5;
        int teacher=0;
        if(!pressure && (trucks<=1 || (growingRoom && trucks<3 && b.armor>=2))) teacher=1;
        else if(saveTech || (!pressure && (industrial || radarReady || labReady) && b.free>=1400)) teacher=2;
        else if(!pressure && trucks<goal && b.armor>=3 && b.free>=1700) teacher=1;
        else if(!pressure && b.labs && b.armor>=4 && b.free>=2400) teacher=2;
        struct Proposal {
            std::array<const V*,6> offers{};
            int n=0;
        };
        auto propose=[&](int plan) {
            Proposal p;
            int available=b.free;
            auto buy=[&](S code,int reserve=300,int bridge=0) {
                auto it=s.produce.find(code);
                if(it==s.produce.end() || p.n>=int(p.offers.size()) ||
                   int(orders.out.size())+p.n>=orders.cap) return false;
                auto lane=(*it->second)["category"].string();
                if(lane.empty() || orders.lanes.contains(lane) || s.busy.contains(lane)) return false;
                for(int j=0;j<p.n;++j) if((*p.offers[j])["category"].string()==lane) return false;
                int price=listCost(cache,code);
                if(b.plants && lane=="vehicle") price=price*3/4;
                if(b.plants && code==f.refinery) price=1650;
                // No projected ore may finance expansion. A modest bridge is
                // only for one urgent replacement or an immediately useful unit.
                if(available+std::min(bridge,b.income)<price+reserve) return false;
                p.offers[p.n++]=it->second;
                available-=price;
                return true;
            };
            if(!count(f.power) && !count("NANRCT")) buy(f.power,0);
            else if(s.power<0) {
                if(!b.labs || !buy("NANRCT",0)) buy(f.power,0);
            }
            if(quiet && !count(f.barracks)) buy(f.barracks,0);
            if(!b.refs) buy(f.refinery,0);
            if(!count(f.barracks)) buy(f.barracks,0);
            if(!b.wars && b.refs && count(f.barracks)) buy(f.factory,150);
            if(dogOrders<2 && s.tick-lastScout>=14 && !lastBase.valid() && available>=1300) buy(f.dog,500);
            if(!b.refs || !b.wars || s.power<0) return p;

            // Experiment from the verified Iraq mirror. Use the factory for
            // two paid miners, power up before radar and save for the lab.
            // A stalled dock, enemy approach or expired opening yields control.
            if(quiet && b.trucks && b.waiting<2) {
                if(trucks<3 && growingRoom) buy(f.miner,100);
                if(!b.radar) {
                    if(s.power<150 && s.tick>=nextGrid) buy(f.power,100);
                    else if(s.power>=150 && trucks>=2) buy(f.radar,150);
                } else if(s.power<100) {
                    if(s.tick>=nextGrid) buy(f.power,100);
                } else if(trucks>=3) buy(f.lab,humanCover?50:150);
                // Exchange the two-drone screen for a single staffed bunker.
                // Commit its whole cost from free cash before the first order.
                // Keep the vehicle lane independent and never buy a second.
                if(bunker && !earlyDroneOrders && b.radar && b.trucks>=3 && b.busy>=2 &&
                   !b.armor && count(f.barracks)) {
                    bool staffing=bunkerPresent || bunkerPending ||
                        (!bunkerSeen && bunkerOrder>=0 && s.tick-bunkerOrder<12);
                    if(!staffing && !bunkerSeen && bunkerOrder<0 && s.produce.contains("E2") &&
                       !s.busy.contains("infantry") && !orders.lanes.contains("infantry") &&
                       int(orders.out.size())+p.n+2<=orders.cap)
                        staffing=buy("NABNKR",100+5*listCost(cache,"E2"));
                    if(staffing) {
                        if(bunkerRecruits<5 && count("E2")+residents<5 && s.tick>=nextRecruit)
                            buy("E2",75);
                        return p;
                    }
                }
                // The player cancelled two Rhinos for two cheaper defenders.
                // Spend only on offered units. The actor never queues a cancellation.
                if(humanCover && trucks>=3 && b.radar && !b.armor) {
                    if(earlyDroneOrders<2 && count("DRON")<2 && buy("DRON",0)) return p;
                    if(count("DRON")) return p;
                }
                // Only surplus money can fund cover while the lab is being financed.
                if(trucks>=3 && b.radar && b.armor<2)
                    buy(f.tank,b.building==f.lab?200:listCost(cache,f.lab)+200);
                return p;
            }

            // Replacing a lost truck is cheaper than another refinery. A
            // refinery already under construction includes a free truck.
            bool secondRef=growingRoom && b.refs==1 && b.trucks==1 && s.power>=50 &&
                s.tick>=nextRef && available>=3700 && buy(f.refinery,1500);
            if(!secondRef && trucks<2 && s.tick>=nextTruck && !b.refComing && !b.truckComing)
                buy(f.miner,0,400);
            if(!trucks) return p;
            if(airRaid && s.aa<2) buy(f.aa,50,350);
            // Hold a short gap for the first heavy tank if we still have a
            // screen, working harvesters and no close threat. Fall back to
            // the normal line on danger, lack of income or a missing offer.
            if(humanCover && b.labs && !b.armor && !pressure && !airRaid && b.busy>=2 &&
               b.trucks>=3 && (count("DRON") || residents>0) && s.produce.contains("APOC") && s.tick<700) {
                if(buy("APOC",0) || (b.income>0 && available>=800)) return p;
            }
            if(coached && b.labs && !pressure && !approachThreat && trucks>=2 && b.busy>=2) {
                // Expand after the tech transition. Keep a defensive unit
                // affordable instead of saving the entire purse for industry.
                if(trucks<4 && growingRoom && b.armor>=1) buy(f.miner,600);
                if(!b.plants && !count("NANRCT") && s.power<200 && b.armor>=1)
                    buy("NANRCT",900);
                if(!b.plants && b.plantOffer && s.power>=200 && b.armor>=2 &&
                   b.trucks>=3 && s.tick<2300) buy("NAINDP",900);
                if(b.armor<2 || plan==2 || count("APOC")*2<b.armor)
                    buy("APOC",150);
            }
            // With the first Rhino out, a safe two-truck opening may choose
            // to fund its third truck ahead of the second Rhino. Ring-fence
            // the next tank's full price and a cash buffer, without ore credit.
            const int reserveTank=decision ? listCost(cache,f.tank)+300 : 0;
            if(!rebuild && secure && growingRoom && plan==1 && b.armor==1 && trucks==2)
                buy(f.miner,reserveTank);
            if(pressure || b.armor<2 || rebuild) buy(f.tank,0,550);
            if(infantry>=3 && !count("DESO") && b.radar) buy("DESO",150);
            if(pressure && infantry>=2 && !count(f.pill) && s.power>=0) buy(f.pill,250);
            // Do not spend the replacement tank's money while its production
            // lane is occupied. Local AA is still useful during a rebuild.
            if(b.armor>=2 && airRaid && rebuild && !count(f.sam) && s.power>=50) buy(f.sam,300);
            if(rebuild) return p;

            // Wait for actual sustained unloading contention. No extra factory
            // for an economy that cannot keep its present vehicle lane busy.
            if(!pressure && b.refs==1 && b.trucks>=4 && backupSince>=0 &&
               s.tick-backupSince>=4 && s.tick>=nextRef && growingRoom && s.power>=50 &&
               b.armor>=3 && available>=3500) buy(f.refinery,1350);
            // A technology choice must buy its prerequisites. When two
            // miners cannot sustain the powered radar path, take the third
            // before discretionary escorts. Preserve an affordable radar.
            bool tech=plan==2;
            bool thirdOrdered=false;
            if(stable && b.armor>=2 && growingRoom && trucks==2 && !b.labs && !b.plants &&
               s.produce.contains(f.miner) && !s.busy.contains("vehicle") &&
               !orders.lanes.contains("vehicle") && int(orders.out.size())+p.n<orders.cap) {
                const bool needIncome=(tech && !b.radar &&
                    (s.power<50 || available<listCost(cache,f.radar)+reserveTank)) ||
                    (field && fit>=5);
                const int target=listCost(cache,f.miner)+300;
                if(secure && (plan==1 || needIncome) && s.tick>=nextThirdWait && !p.n &&
                   available>=target-400 && available<target && b.income>0) {
                    // Commit across policy samples for less than one Rhino
                    // build. Anticipated ore can justify waiting, never buying.
                    thirdUntil=s.tick+36;
                    nextThirdWait=s.tick+120;
                }
                if(s.tick<thirdUntil && (p.n || available<target-400)) thirdUntil=-1;
                if(s.tick<thirdUntil && available<target) return p;
                if((secure && needIncome) || s.tick<thirdUntil) {
                    thirdOrdered=buy(f.miner,300);
                    thirdUntil=-1;
                }
            }
            // Further harvesters need more than a single tank's worth of
            // savings. Keep two functioning miners even during a skirmish.
            const bool canGrow=!field || trucks<2 || (expansion &&
                (trucks==2 || (fit>=6 && !b.waiting && available>=listCost(cache,f.miner)+reserveTank)));
            if(plan==1 && canGrow && growingRoom && !secondRef && trucks<goal && idleTicks<10 &&
               (b.armor>=2 || trucks<2) && b.busy>=std::max(1,b.trucks-1)) buy(f.miner,300);
            bool holdIndustry=tech && saveTech && industrial;
            const int gridReserve=field?reserveTank:700;
            if(expansion && secure && tech && !b.radar && b.trucks==2 && b.armor>=2 &&
               (thirdOrdered || b.truckComing) && s.power<50 && s.tick>=nextGrid)
                buy(f.power,gridReserve);
            if(expansion && secure && tech && !b.radar && b.armor>=2 && trucks==2 && s.power>=50)
                buy(f.radar,reserveTank);
            if(expansion && !pressure && (tech || available>=3600)) {
                if(industrial) {
                    if(!reservePower && !count("NANRCT")) {
                        if(buy("NANRCT",1300)) holdIndustry=false;
                    } else if(reservePower && b.plantOffer && buy("NAINDP",1000)) holdIndustry=false;
                } else if(radarReady || labReady) {
                    int drain=radarReady?50:100;
                    if(s.power<drain) buy(f.power,gridReserve);
                    else buy(radarReady?f.radar:f.lab,field?reserveTank:800);
                }
            }
            if(tech && !holdIndustry && b.labs && b.armor>=3 && count("APOC")*3<b.armor) buy("APOC",400);
            if(b.armor>=2 && airRaid && !count(f.sam) && s.power>=50) buy(f.sam,300);
            if(expansion && !pressure && b.wars==1 && !industrial && b.busy>=4 && b.armor>=5 &&
               s.tick>=nextFactory && vehicleWork>=60 && s.power>=25 &&
               available>=4750) buy(f.factory,2500);
            if(expansion && b.labs && !pressure && b.armor>=5 && s.power>=150 && available>=5000) {
                if(!count("NAIRON")) buy("NAIRON",1800);
                else if(!count(f.special)) buy(f.special,2000);
            }
            // Substitute a single Flak Track for a routine Rhino, or use
            // the infantry lane for a Desolator. Keep all forced defense,
            // growth and technology reservations ahead of this choice.
            if(secure && b.armor>=2 && !saveTech && !industrial && s.tick-lastEscortOrder>=48) {
                if(intent[1]==1 && s.tick-escortAir<72 && !s.aa && !count("APOC"))
                    buy(f.aa,reserveTank);
                if(intent[1]==2 && s.tick-escortFoot<48 && !count("DESO")) {
                    if(b.radar && s.produce.contains("DESO")) buy("DESO",reserveTank);
                    else if(!count(f.aa)) buy(f.aa,reserveTank);
                }
            }
            if(raidWindow && !saveTech && !industrial && !holdIndustry && available>=2300) {
                if(rideReady) buy("SENGINEER",1800);
                else if(!count("HTK") && intent[1]==1) buy("HTK",1800);
            }
            if(!holdIndustry && !(tech && saveTech && p.n==0)) buy(f.tank,b.armor<4?0:100,450);
            return p;
        };
        const int selected=moneyTeacher?teacher:intent[0];
        savingIndustry=selected==2 && saveTech && industrial;
        auto chosen=propose(selected);
        if(traceMoney && s.tick%8==0 && moneyTeacher) {
            int mask=1<<selected;
            for(int i=0;i<3;++i) if(i!=selected) {
                auto alt=propose(i);
                bool equal=alt.n==chosen.n;
                for(int j=0;equal && j<chosen.n;++j)
                    equal=std::find(alt.offers.begin(),alt.offers.begin()+alt.n,chosen.offers[j])!=
                          alt.offers.begin()+alt.n;
                if(equal) mask|=1<<i;
            }
            if(mask!=7) {bank.expert=teacher;bank.equivalent=mask;}
        }
        for(int i=0;i<chosen.n;++i) {
            const auto& offer=*chosen.offers[i];
            if(!orders.push(offer)) {bank.expert=bank.equivalent=-1;continue;}
            auto code=offer["type"].string();
            if(bunker && code=="NABNKR") bunkerOrder=s.tick;
            if(bunker && code=="E2") {++bunkerRecruits;nextRecruit=s.tick+3;}
            if(humanCover && code=="DRON") ++earlyDroneOrders;
            if(decision && (code==f.aa || code=="DESO")) lastEscortOrder=s.tick;
            if(transportPolicy && code=="SENGINEER") {
                nextRaidPurchase=s.tick+180;
                holdRaidTrack=s.tick+24;
            }
            if(decision && code==f.miner) nextTruck=s.tick+8;
            if(decision && code==f.power) nextGrid=s.tick+24;
            if(scout(code)) {++dogOrders;lastScout=s.tick;}
            if(code==f.refinery) {nextRef=s.tick+140;nextTruck=s.tick+10;}
            if(code==f.factory) nextFactory=s.tick+180;
        }
        for(const auto& a:s.view["actions"].array()) {
            if(a["kind"].string()=="resume" && s.credits>0) orders.push(a);
            if(a["kind"].string()=="repair" && b.free>700 && chosen.n==0) orders.push(a);
        }
    }
public:
    template<class Stream>
    void cashRecord(const V& v,const std::vector<std::string>& out,Stream& stream) const {
        S structure,unit;
        for(const auto& a:v["actions"].array()) {
            if(a["kind"].string()!="produce" || std::find(out.begin(),out.end(),a["id"].string())==out.end()) continue;
            auto lane=a["category"].string();
            if(lane=="building" || lane=="construction") structure=a["type"].string();
            if(lane=="vehicle" || (lane=="infantry" && unit.empty())) unit=a["type"].string();
        }
        auto& b=bank;
        stream<<num(v["frame"])<<','<<lastFunds<<','<<num(v["economy"]["powerOutput"])-num(v["economy"]["powerDrain"])
              <<','<<b.refs<<','<<b.wars<<','<<b.trucks<<','<<b.armor<<','<<b.plants<<','<<b.radar<<','<<b.labs
              <<','<<b.due<<','<<b.income<<','<<b.free<<','<<b.building<<','<<b.queuePct<<','<<b.vehicle
              <<','<<b.vehiclePct<<','<<structure<<','<<unit<<','<<int(b.plantOffer)<<','<<b.expert<<','
              <<b.decision<<','<<b.equivalent<<'\n';
        stream.flush();
    }
