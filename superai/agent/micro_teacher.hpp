// Included inside Strategy. The trace contains no aliases, map identifiers,
// hidden information, labels from later frames or outputs in its inputs.
// Little-endian RA2MIT01, followed by records of 63 float32 values each.
// [frame, x[48], observed[7], issued[7]], one row per callback in contact
// and every 16th quiet callback. Observed is exposure, not permission.
// Head order: SPY, MGTK, DRON, repair/isolate, critical finish, capture, psychic.
private:
    struct MicroRow {
        float frame=0;
        std::array<float,48> x{};
        std::array<float,7> observed{},issued{};
    };
    static_assert(sizeof(MicroRow)==252);
    // RA2MIC01 then float32 row-major W1, b1, W2, b2. Disabled heads use
    // an all-zero output row and a bias of -1000.
    struct MicroWeights {
        float w1[32][48],b1[32],w2[7][32],b2[7];
        std::array<float,7> score(const std::array<float,48>& x) const {
            float hidden[32];
            for(int i=0;i<32;++i) {
                float v=b1[i];
                for(int j=0;j<48;++j) v+=w1[i][j]*x[j];
                hidden[i]=std::max(0.f,v);
            }
            std::array<float,7> out{};
            for(int i=0;i<7;++i) {
                out[i]=b2[i];
                for(int j=0;j<32;++j) out[i]+=w2[i][j]*hidden[j];
            }
            return out;
        }
    };
    std::shared_ptr<const MicroWeights> microWeights;
public:
    class MicroLog {
        friend struct Strategy;
        std::ofstream stream;
        MicroRow row;
        bool pending=false;
        void stage(const MicroRow& value) {
            if(pending) throw std::logic_error("Uncommitted micro observation");
            row=value;
            pending=true;
        }
    public:
        void open(const std::string& path) {
            stream.exceptions(std::ios::badbit | std::ios::failbit);
            stream.open(path,std::ios::app | std::ios::binary | std::ios::ate);
            if(stream.tellp()!=0) throw std::runtime_error("Refusing to append to a micro trace");
            stream.write("RA2MIT01",8).flush();
        }
        void commit(bool forcedSale=false) {
            if(!pending) return;
            if(!forcedSale) stream.write(reinterpret_cast<const char*>(&row),sizeof(row)).flush();
            pending=false;
        }
        void flush() {stream.flush();}
    };
    void loadMicro(const std::string& path) {
        std::ifstream input(path,std::ios::binary);
        char magic[8];
        if(!input.read(magic,8) || S(magic,8)!="RA2MIC01")
            throw std::runtime_error("Invalid micro model header");
        auto model=std::make_shared<MicroWeights>();
        auto read=[&](auto& row) {
            if(!input.read(reinterpret_cast<char*>(row),sizeof(row)))
                throw std::runtime_error("Truncated micro model");
            for(float v:row) if(!std::isfinite(v) || std::abs(v)>10000.f)
                throw std::runtime_error("Invalid micro model weight");
        };
        for(auto& row:model->w1) read(row);
        read(model->b1);
        for(auto& row:model->w2) read(row);
        read(model->b2);
        if(input.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Trailing micro model data");
        microWeights=std::move(model);
    }
    int microContests=0, microReorders=0;
private:
    static int microEnemy(const Unit& e) {
        if(e.id.empty() || !e.p.valid() || e.hp<=0 || e.building()) return -1;
        if(e.type=="SPY") return 0;
        if(e.type=="MGTK") return 1;
        if(e.type=="DRON") return 2;
        if(engineer(e.type) || oneof(e.type,{"GHOST","TANY","IVAN"})) return 5;
        return oneof(e.type,{"YURI","YURIPR"})?6:-1;
    }
    static bool microAsset(const Unit& u,int h,const Unit& e) {
        switch(h) {
            case 0: return u.building() && spyValue(u.type)>0;
            case 1: return miner(u.type) || u.building() || lineTank(u);
            case 2: return miner(u.type) || lineTank(u) || u.type=="FV";
            case 5: return u.building();
            case 6: return armor(u.type) || mcv(u.type) || (e.type=="YURIPR" && u.building());
            default: return false;
        }
    }
    struct MicroPlan {
        MicroRow row;
        std::array<int,4> slots{0,1,2,3};
        bool collect=false;
    };
    // Input 0..5 cap/128, credits/4000, armor/12, infantry/12, dogs/4, has power.
    // At 6+6*h for enemy heads: count/4, minimum health, nearest asset
    // distance/16, nearest compatible ready offered gun distance/16,
    // distinct ready gun count/4, existing pursuit. Missing distances and
    // health use 1. All features are clipped to [0,1].
    void planMicro(const State& s,const Orders& orders,MicroPlan& p,bool logging) {
        auto& row=p.row;
        bool exposed=false;
        for(const auto& e:s.foes) if(int h=microEnemy(e);h>=0) {
            row.observed[h]=1;
            exposed=true;
        }
        for(const auto& u:s.own) if(infestedTank(u)) {
            row.observed[3]=row.observed[4]=1;
            exposed=true;
            break;
        }
        p.collect=logging && (exposed || s.tick%16==0);
        if(!p.collect && (!exposed || !microWeights)) return;
        auto& x=row.x;
        row.frame=float(num(s.view["frame"],s.tick*16));
        x[0]=float(orders.cap)/128;
        x[1]=float(s.credits)/4000;
        x[2]=float(s.tanks)/12;
        x[3]=float(s.infantry)/12;
        x[5]=float(s.power>=0);
        for(int h=0;h<7;++h) x[7+6*h]=x[8+6*h]=x[9+6*h]=1;
        std::map<S,const Unit*> own;
        for(const auto& u:s.own) {
            x[4]+=scout(u.type)?.25f:0.f;
            if(exposed && u.hp>0 && u.p.valid() && !u.id.empty()) own.emplace(u.id,&u);
        }
        auto gap=[](Point a,Point b){return std::sqrt(float(d2(a,b)))/16;};
        for(const auto& e:s.foes) {
            int h=microEnemy(e);
            if(h<0) continue;
            int i=6+6*h;
            x[i]+=.25f;
            x[i+1]=std::min(x[i+1],float(e.hp)/100);
            for(const auto& [id,unit]:own) {
                const Unit& u=*unit;
                if(microAsset(u,h,e)) x[i+2]=std::min(x[i+2],gap(u.p,e.p));
                const auto& a=*u.raw;
                if(a["target"].string()==e.id && (a["targetInRange"].boolean() ||
                    a["moving"].boolean() || a["canFireAtTarget"].boolean())) x[i+5]=1;
            }
        }
        // 24..29 infected count/4, health, nearest depot or repair FV/16,
        // clearance/7, moving, move offer. 30..35 empty critical count/4,
        // health, clearance/7, ready tank distance/16, count/4, ongoing shot.
        if(row.observed[3]) for(const auto& u:s.own) if(infestedTank(u)) {
            float space=std::sqrt(float(clearance(s,u,u.p)))/7;
            x[24]+=.25f;
            x[25]=std::min(x[25],float(u.hp)/100);
            x[27]=std::min(x[27],space);
            if((*u.raw)["moving"].boolean()) x[28]=1;
            bool critical=criticalTank(u);
            if(critical) {
                x[30]+=.25f;
                x[31]=std::min(x[31],float(u.hp)/100);
                x[32]=std::min(x[32],space);
            }
            bool enter=capable(*u.raw,"enter") && s.power>=0 && s.credits>0;
            for(const auto& [id,other]:own) {
                const auto& raw=*other->raw;
                if(enter && other->building() && oneof(other->type,{"NADEPT","GADEPT"}) &&
                    raw["online"].boolean() && !raw["underConstruction"].boolean())
                    x[26]=std::min(x[26],gap(other->p,u.p));
                if(lineTank(*other) && raw["target"].string()==u.id && raw["mission"].string()=="Attack")
                    x[35]=1;
            }
        }
        std::map<S,unsigned> guns;
        if(exposed) for(const auto& a:s.view["actions"].array()) {
            S kind=a["kind"].string();
            if(!oneof(kind,{"move","repair_vehicle","attack","force_attack"}) || a["id"].string().empty()) continue;
            auto actor=own.find(a["unit"].string());
            if(actor==own.end()) continue;
            const auto& u=*actor->second;
            if(kind=="move") {
                if(infestedTank(u)) x[29]=1;
                continue;
            }
            const Unit* target=nullptr;
            int h=-1;
            S id=a["target"].string();
            if(auto foe=s.enemies.find(id);foe!=s.enemies.end()) {
                target=foe->second;
                h=microEnemy(*target);
                if(h<0 || kind=="repair_vehicle" || !compatible(u,*target) ||
                   (!u.fighter() && !armedDefense(u.type))) continue;
            } else {
                auto friendly=own.find(id);
                if(friendly==own.end() || !infestedTank(*friendly->second)) continue;
                target=friendly->second;
                if(kind=="repair_vehicle" && u.type=="FV" && objectOffer(a,*target) && !(*u.raw)["parasite"].boolean())
                    x[26]=std::min(x[26],gap(u.p,target->p));
                if(kind!="force_attack" || !lineTank(u) || !oneof(u.type,{"HTNK","MTNK","LTNK"}) ||
                    !criticalTank(*target) || u.id==id) continue;
                h=4;
            }
            const auto& raw=*u.raw;
            if(!objectOffer(a,*target) || !raw["weaponReady"].boolean(h!=4) ||
                raw["parasite"].boolean() || raw["reloading"].boolean() || num(raw["ammo"],1)<=0) continue;
            x[9+6*h]=std::min(x[9+6*h],gap(u.p,target->p));
            unsigned& bits=guns[u.id];
            if(!(bits&(1u<<h))) x[10+6*h]+=.25f;
            bits|=1u<<h;
        }
        for(float& v:x) v=std::clamp(v,0.f,1.f);
        if(!microWeights || guns.empty()) return;

        // A model may advance one enabled guard over another competing
        // for the SAME ready actor. No learned action or safety override.
        // Keep drone cancellation, isolation and repairs strictly first.
        const bool fixedDrone=watchFriendlyShot || row.observed[3]!=0;
        const std::array<int,4> head{
            dronePolicy && !fixedDrone?2:-1, spyGuard?0:-1,
            contactGuard && row.observed[0]!=row.observed[1]?(row.observed[1]?1:spyGuard?-1:0):-1,
            interceptPolicy && row.observed[5]!=row.observed[6]?(row.observed[5]?5:6):-1};
        float margin=.5f;
        bool contest=false;
        int from=-1,to=-1;
        std::array<float,7> scores{};
        for(int i=0;i<3;++i) for(int j=i+1;j<4;++j) {
            int a=head[i],b=head[j];
            if(a<0 || b<0 || microWeights->b2[a]==-1000.f || microWeights->b2[b]==-1000.f ||
               x[11+6*a] || x[11+6*b]) continue;
            auto both=(1u<<a)|(1u<<b);
            if(std::none_of(guns.begin(),guns.end(),[&](const auto& gun){return (gun.second&both)==both;})) continue;
            if(!contest) scores=microWeights->score(x);
            contest=true;
            if(scores[b]>0 && scores[b]-scores[a]>margin) {
                from=i;
                to=j;
                margin=scores[b]-scores[a];
            }
        }
        if(contest) ++microContests;
        if(from>=0) {
            std::swap(p.slots[from],p.slots[to]);
            ++microReorders;
        }
    }
    void runMicro(int slot,const State& s,Orders& orders,MicroPlan& p) {
        size_t before=orders.out.size();
        auto& y=p.row.issued;
        switch(p.slots[slot]) {
            case 0:
                if(dronePolicy) {
                    handleDrones(s,orders);
                    if(p.collect) {
                        y[2]=float(droneInterceptions>0);
                        y[3]=float(droneRepairs>0 || droneIsolations>0);
                        y[4]=float(droneFinishes>0);
                    }
                }
                break;
            case 1:
                if(spyGuard) {
                    interceptSpy(s,orders);
                    if(p.collect) y[0]=float(orders.out.size()>before);
                }
                break;
            case 2:
                if(contactGuard) {
                    guardContacts(s,orders,true);
                    if(p.collect && before<orders.out.size()) for(const auto& a:s.view["actions"].array()) {
                        auto enemy=s.enemies.find(a["target"].string());
                        if(enemy==s.enemies.end()) continue;
                        int h=microEnemy(*enemy->second);
                        if(h!=0 && h!=1) continue;
                        for(size_t i=before;i<orders.out.size();++i)
                            if(orders.out[i]==a["id"].string()) y[h]=1;
                    }
                }
                break;
            case 3:
                if(interceptPolicy) {
                    interceptThreats(s,orders);
                    if(p.collect && orders.out.size()>before) {
                        y[5]=float(interceptCapture>0);
                        y[6]=float(interceptControl>0);
                    }
                }
                break;
        }
    }
