// Included inside Strategy. Only positions, observed cargo transitions and
// timing survive a callback. IDs, passenger aliases and offers never do.
public:
    bool transportPolicy=false;
    enum TransportAction {Wait=0,BoardEngineer=1,BoardEscort=2,Drive=3,Unload=4,Capture=5};
    struct TransportTick {
        std::array<float,32> x{};
        int action=Wait;              // an issued order, not a claimed success
        bool exposed=false;
    } transport;
    int transportAttempts=0, transportVetoes=0;
private:
    struct TransportModel {
        float w1[32][32],b1[32],w2[6][32],b2[6];
        bool initiate(const std::array<float,32>& x) const {
            float hidden[32]{},scores[6]{};
            for(int i=0;i<32;++i) {
                float v=b1[i];
                for(int j=0;j<32;++j) v+=w1[i][j]*x[j];
                hidden[i]=std::max(v,0.f);
            }
            for(int i=0;i<6;++i) {
                scores[i]=b2[i];
                for(int j=0;j<32;++j) scores[i]+=w2[i][j]*hidden[j];
            }
            if(scores[BoardEngineer]<scores[Wait]+.5f) return false;
            for(int i=0;i<6;++i) if(i!=BoardEngineer && scores[i]>=scores[BoardEngineer]) return false;
            return true;
        }
    };
    std::shared_ptr<const TransportModel> transportModel;
public:
    void loadTransport(const std::string& path) {
        std::ifstream in(path,std::ios::binary);
        char magic[8]{};
        if(!in.read(magic,8) || S(magic,8)!="RA2TRP01")
            throw std::runtime_error("Invalid transport model header");
        auto m=std::make_shared<TransportModel>();
        auto read=[&](auto& row) {
            if(!in.read(reinterpret_cast<char*>(row),sizeof(row)))
                throw std::runtime_error("Truncated transport model");
            for(float v:row) if(!std::isfinite(v) || std::abs(v)>10000.f)
                throw std::runtime_error("Invalid transport model weight");
        };
        for(auto& r:m->w1) read(r);
        read(m->b1);
        for(auto& r:m->w2) read(r);
        read(m->b2);
        if(in.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Trailing transport model data");
        transportModel=std::move(m);
    }

private:
    struct RaidMemory {
        Point truck,goal,rider;
        int crew=0, pending=Wait, last=-1, changed=-1, sent=-1, ridersNear=0;
        bool returning=false, escortTried=false;
        std::string structure;
    } transportMission;
    int raidAfter=0;
    static int raidValue(S t) {
        return yard(t)?5:factory(t)?4:refinery(t) || valuable(t)?3:barracks(t)?2:
               oneof(t,{"GAPOWR","NAPOWR","YAPOWR","NARADR","GAAIRC","NAPSIS"})?1:0;
    }
    static bool raidEscort(S t) {return oneof(t,{"E2","FLAKT","SHK"});}
    static bool raidDanger(const Unit& e) {
        if(e.hp<=0 || !e.p.valid()) return false;
        if(e.building()) return armedDefense(e.type);
        return e.fighter() && !oneof(e.type,{"CIV1","CIV2","CIV3"});
    }
    static bool raidLane(Point a,Point b,Point p) {
        int dx=b.x-a.x,dy=b.y-a.y,len=d2(a,b);
        int dot=(p.x-a.x)*dx+(p.y-a.y)*dy;
        if(!len || dot<=0 || dot>=len) return false;
        long long cross=(p.x-a.x)*dy-(p.y-a.y)*dx;
        return cross*cross<=49LL*len;
    }
    static bool raidManifest(const V& truck) {
        int cap=num(truck["capacity"]),n=num(truck["occupants"],-1);
        int used=num(truck["passengerSizeUsed"],n);
        const auto& riders=truck["passengers"];
        if(cap<=0 || n<0 || n>used || used>cap || (!n && used) ||
           !riders.is_array() || int(riders.array().size())!=n) return false;
        std::set<S> seen;
        for(const auto& v:riders.array()) if(v.string().empty() || !seen.insert(v.string()).second) return false;
        return true;
    }
    void transportRaid(const State& s,Orders& orders) {
        transport={};
        if(!transportPolicy || f.tank!="HTNK") return;
        auto& raid=transportMission;
        auto end=[&](){raid={};raidAfter=s.tick+12;};
        const bool tracked=raid.truck.valid();
        const Unit* truck=nullptr;
        int best=10000000;
        bool ambiguous=false;
        for(const auto& u:s.own) {
            if(u.type!="HTK" || u.category!="vehicle" || u.hp<=0 || !u.p.valid() || u.id.empty()) continue;
            int rank=tracked?d2(u.p,raid.truck):d2(u.p,home);
            if(tracked) {
                if(rank>36 || (raid.pending!=Wait && rank>1)) continue;
                if(rank==best) ambiguous=true;
            } else {
                if(!raidManifest(*u.raw) || num((*u.raw)["occupants"]) || u.hp<70 ||
                   (*u.raw)["parasite"].boolean() || (*u.raw)["moving"].boolean() ||
                   orders.actors.contains(u.id)) rank+=1000000;
                int near=100;
                for(const auto& rider:s.own) if(engineer(rider.type) && rider.p.valid())
                    near=std::min(near,d2(u.p,rider.p));
                rank+=near*5000;
            }
            if(rank<best) {truck=&u;best=rank;ambiguous=false;}
        }
        transport.exposed=tracked || truck;
        auto& x=transport.x;
        x[10]=x[14]=x[18]=x[19]=1;
        x[25]=float(tracked);
        x[31]=std::clamp(float(orders.cap-int(orders.out.size()))/8,0.f,1.f);
        if(!truck || ambiguous || (tracked && raid.last+1!=s.tick)) {
            if(tracked) end();
            return;
        }
        const auto& raw=*truck->raw;
        Point here=truck->p;
        bool manifest=raidManifest(raw);
        int n=num(raw["occupants"]),freeSeats=num(raw["capacity"])-num(raw["passengerSizeUsed"],n);
        bool moving=raw["moving"].boolean(),infected=raw["parasite"].boolean();
        const Unit *eng=nullptr,*escort=nullptr,*goal=nullptr;
        int support=0,groundEngineers=0,groundEscorts=0,goalScore=-1000000;
        for(const auto& u:s.own) {
            if(u.id.empty() || u.hp<=0 || !u.p.valid() || &u==truck) continue;
            int r=d2(u.p,here);
            if(u.fighter() && r<=100) ++support;
            if(r>144 || u.category!="infantry") continue;
            groundEngineers+=engineer(u.type);
            groundEscorts+=raidEscort(u.type);
            if(engineer(u.type) && (!eng || r<d2(eng->p,here))) eng=&u;
            if(raidEscort(u.type) && (!escort || r<d2(escort->p,here))) escort=&u;
        }
        for(const auto& e:s.foes) {
            if(!e.building() || e.hp<=0 || e.id.empty() || !e.p.valid() || !raidValue(e.type)) continue;
            if(tracked && (e.p!=raid.goal || e.type!=raid.structure)) continue;
            int r=d2(here,e.p);
            int score=raidValue(e.type)*500-r;
            if(!tracked && (r<144 || r>48*48)) score-=10000;
            if(score>goalScore) {goal=&e;goalScore=score;}
        }
        const V *engineerOffer=nullptr,*escortOffer=nullptr,*drop=nullptr,*seize=nullptr;
        bool march=capable(raw,"march") && s.view["exploredTerrain"].is_array(),move=false;
        for(const auto& a:s.view["actions"].array()) {
            if(a["id"].string().empty()) continue;
            S who=a["unit"].string(),kind=a["kind"].string();
            if(who==truck->id) {
                if(kind=="unload") drop=&a;
                if(kind=="move" && pos(a).valid()) move=true;
            } else if(kind=="board" && a["target"].string()==truck->id) {
                if(eng && who==eng->id) engineerOffer=&a;
                if(escort && who==escort->id) escortOffer=&a;
            } else if(kind=="capture" && eng && who==eng->id && goal && objectOffer(a,*goal)) seize=&a;
        }
        int pickup=0,danger=0,lane=0;
        for(const auto& e:s.foes) if(raidDanger(e)) {
            pickup+=d2(here,e.p)<=64;
            if(goal) {
                danger+=d2(goal->p,e.p)<=64;
                lane+=raidLane(here,goal->p,e.p);
            }
        }
        // Correlate a boarding with an observed passenger-count transition
        // on a stationary tracked carrier. A preloaded vehicle is never ours.
        bool boardPending=raid.pending==BoardEngineer || raid.pending==BoardEscort;
        if(tracked && manifest && boardPending && n==raid.crew+1) {
            const Unit* rider=raid.pending==BoardEngineer?eng:escort;
            int outside=raid.pending==BoardEngineer?groundEngineers:groundEscorts;
            if(!rider || outside<raid.ridersNear || d2(rider->p,raid.rider)>4) {
                raid.crew=n;
                raid.pending=Wait;
                raid.changed=s.tick;
                boardPending=false;
            }
        }
        auto distance=[](Point a,Point b,int scale){return std::sqrt(float(d2(a,b)))/float(scale);};
        // 0..8 carrier present, health, manifest valid, occupancy, free seats,
        // parasite, moving, movement authorization, unload candidate.
        x[0]=1; x[1]=float(truck->hp)/100; x[2]=float(manifest);
        x[3]=float(n)/5; x[4]=float(freeSeats)/5; x[5]=float(infected);
        x[6]=float(moving); x[7]=float(march || move); x[8]=float(drop!=nullptr);
        // 9..15 nearby infantry, distances, engineer health, board authority.
        if(eng) {
            x[9]=1; x[10]=distance(eng->p,here,12); x[11]=float(eng->hp)/100;
            x[12]=float(engineerOffer || capable(*eng->raw,"board"));
        }
        if(escort) {
            x[13]=1; x[14]=distance(escort->p,here,12);
            x[15]=float(escortOffer || capable(*escort->raw,"board"));
        }
        // 16..20 observed structure, value, ranges, live capture offer.
        if(goal) {
            x[16]=1; x[17]=float(raidValue(goal->type))/5; x[18]=distance(here,goal->p,48);
            if(eng) x[19]=distance(eng->p,goal->p,48);
            x[20]=float(seize!=nullptr);
        }
        // 21..31 hostile counts, friendly support, prior mission evidence,
        // confirmed crew, pending interactions, progress age, remaining slots.
        x[21]=float(pickup)/4; x[22]=float(danger)/4; x[23]=float(lane)/4; x[24]=float(support)/8;
        x[26]=float(raid.crew>=1 && raid.crew==n); x[27]=float(raid.crew>=2 && raid.crew==n);
        x[28]=float(boardPending); x[29]=float(raid.pending==Unload);
        x[30]=tracked?float(s.tick-raid.changed)/16:0;
        for(auto& v:x) v=std::clamp(v,0.f,1.f);
        if(!manifest || (!tracked && (n || s.tick<raidAfter)) ||
           (tracked && raid.pending!=Unload && n!=raid.crew) ||
           (raid.pending==Unload && n>raid.crew)) {
            if(tracked) end();
            return;
        }
        if(tracked && here!=raid.truck) raid.changed=s.tick;
        if(tracked) {raid.last=s.tick;raid.truck=here;}
        bool occupied=orders.actors.contains(truck->id);
        bool unsafe=pickup || danger || lane || infected;
        bool lost=!goal || unsafe || truck->hp<45;
        auto board=[&](const Unit& u,const V* a,int label) {
            bool sent=a?orders.push(*a):capable(*u.raw,"board") &&
                orders.add(ra_arena::request::board(s.tick,u.id,truck->id),u.id);
            if(!sent) return;
            if(label==BoardEngineer) {
                raid.truck=here;
                raid.last=raid.changed=s.tick;
                raid.goal=goal->p;
                raid.structure=goal->type;
            } else raid.escortTried=true;
            raid.pending=transport.action=label;
            raid.sent=s.tick;
            raid.rider=u.p;
            raid.ridersNear=label==BoardEngineer?groundEngineers:groundEscorts;
            orders.actors.insert(truck->id);
        };
        if(!tracked) {
            if(!goal || !eng || lost || occupied || moving || truck->hp<70 || eng->hp<50 ||
               d2(eng->p,here)>36 || d2(here,goal->p)<144 || d2(here,goal->p)>48*48 ||
               freeSeats<=0 || !x[7] || !x[12] || orders.actors.contains(eng->id) ||
               oneof((*eng->raw)["mission"].string(),{"Enter","Capture"}) ||
               raw["canFireAtTarget"].boolean() || orders.cap<=int(orders.out.size())) return;
            ++transportAttempts;
            if(transportModel && !transportModel->initiate(x)) {++transportVetoes;return;}
            board(*eng,engineerOffer,BoardEngineer);
            return;
        }
        if(raid.pending==Unload) {
            orders.actors.insert(truck->id);
            if(eng && d2(here,eng->p)<=16) {
                if(n<raid.crew && goal && !raid.returning && !unsafe && seize &&
                   d2(goal->p,eng->p)<=49 && orders.push(*seize)) {
                    transport.action=Capture;
#ifdef FIELD_SALVAGE
                    rememberSeizure(s,*seize,int(orders.out.size())-1);
#endif
                    end();
                    return;
                }
                orders.actors.insert(eng->id);
            }
            if(s.tick-raid.sent>12) {
                if(!n) end();
                else {raid.crew=n;raid.returning=true;raid.pending=Wait;}
            }
            return;
        }
        if(boardPending) {
            // A pending Enter can still complete after the objective disappears.
            // Keep the rendezvous under observation and recover any new riders.
            if(lost) raid.returning=true;
            if(s.tick-raid.sent<=12) {
                orders.actors.insert(truck->id);
                const auto* rider=raid.pending==BoardEngineer?eng:escort;
                if(rider && d2(rider->p,raid.rider)<=36) orders.actors.insert(rider->id);
                return;
            }
            if(!raid.crew) {end();return;}
            raid.pending=Wait;
        }
        if(!raid.crew) {end();return;}
        if(occupied) return;
        if(lost || s.tick-raid.changed>32) raid.returning=true;
        if(!raid.returning && n==1 && !raid.escortTried && freeSeats>0 && escort &&
           !moving && d2(here,escort->p)<=25 && d2(here,goal->p)>64 && x[15] &&
           escort->hp>=50 && !orders.actors.contains(escort->id) &&
           !(*escort->raw)["canFireAtTarget"].boolean() && !(*escort->raw)["moving"].boolean()) {
            board(*escort,escortOffer,BoardEscort);
            if(transport.action==BoardEscort) return;
        }
        Point destination=raid.returning?home:goal->p;
        bool arrived=raid.returning?d2(here,home)<=81:d2(here,destination)<=16;
        if(raid.returning && !pickup && (infected || truck->hp<30 || s.tick-raid.changed>12)) arrived=true;
        if(arrived && !pickup && !moving && drop && orders.push(*drop)) {
            raid.pending=transport.action=Unload;
            raid.sent=s.tick;
            return;
        }
        // A blocked exit can suppress the unload offer. Reposition locally
        // using a current offered step instead of locking the truck forever.
        if(arrived && !pickup && !moving && !drop && move && s.tick-raid.changed>=3 &&
           s.tick-raid.sent>=3 && raw["mission"].string()!="Unload") {
            const V* step=nullptr;
            int nearest=100000;
            for(const auto& a:s.view["actions"].array()) {
                if(a["kind"].string()!="move" || a["unit"].string()!=truck->id ||
                   !pos(a).valid() || pos(a)==here || d2(here,pos(a))>25) continue;
                int r=d2(pos(a),destination);
                if(r>(raid.returning?81:16) || r>=nearest) continue;
                bool safe=true;
                for(const auto& e:s.foes) if(raidDanger(e) && d2(e.p,pos(a))<=64) {safe=false;break;}
                if(safe) {nearest=r;step=&a;}
            }
            if(step && orders.push(*step)) {transport.action=Drive;raid.sent=s.tick;}
        } else if((!arrived || pickup) && (!moving || (raid.returning && s.tick-raid.sent>=4))) {
            Point aim=raid.returning?home:approach(destination,here,3);
            bool issued=false;
            if(march && aim.valid() && aim!=here)
                issued=orders.add(ra_arena::request::march(s.tick,truck->id,aim.x,aim.y),truck->id);
            if(!issued && move) {
                const V* step=nullptr;
                int nearest=d2(here,aim);
                for(const auto& a:s.view["actions"].array()) {
                    if(a["kind"].string()!="move" || a["unit"].string()!=truck->id || !pos(a).valid()) continue;
                    int r=d2(pos(a),aim);
                    if(r<nearest) {nearest=r;step=&a;}
                }
                issued=step && orders.push(*step);
            }
            if(issued) {transport.action=Drive;raid.sent=s.tick;}
        }
        orders.actors.insert(truck->id);
    }
