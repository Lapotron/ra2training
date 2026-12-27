// Included in Strategy. Only the two tactical heads cross into Arena.
// Reconstruct approximate features from current public observations. No
// reference to a simulator world, hidden economy, replay or future contact.
private:
    int tacticalSince=-1,tacticalUpdate=-16,tacticalCash=0,tacticalIncome=0,tacticalSpend=0;
    int tacticalPosture=-1,tacticalObjective=-1;
public:
    int tacticalCalls=0,tacticalPush=0,tacticalWithdraw=0;
private:
    void tactics(State& s,Point target,Intent& intent) {
        if (s.tanks<2 || !target.valid()) {
            tacticalSince=-1; tacticalPosture=tacticalObjective=-1;
            return;
        }
        if (tacticalSince<0 || s.tick-tacticalSince>=384) {
            tacticalSince=s.tick;
            tacticalIncome=tacticalSpend=0;
            tacticalCash=s.credits;
            tacticalUpdate=-16;
        }
        tacticalIncome+=std::max(0,s.credits-tacticalCash);
        tacticalSpend+=std::max(0,tacticalCash-s.credits);
        tacticalCash=s.credits;
        if (s.tick-tacticalUpdate>=8) {
            tacticalUpdate=s.tick;
            std::array<float,32> x{};
            auto ratio=[](int n,int d){return std::clamp(float(n)/float(std::max(1,d)),0.f,2.f);};
            int men=0,tanks=0,cargo=0,near=0,hp=0,front=0;
            int gap=std::max(1,dist(home,target));
            for(const auto& u:s.own) {
                if (u.type==f.refinery) x[10]=std::max(x[10],ratio(u.hp,100));
                if (u.type==f.factory) x[11]=std::max(x[11],ratio(u.hp,100));
                if (yard(u.type)) x[12]=std::max(x[12],ratio(u.hp,100));
                if (miner(u.type)) cargo+=num((*u.raw)["cargo"]);
                if (!u.fighter() || u.aerial() || scout(u.type)) continue;
                if (u.category=="infantry") ++men; else ++tanks;
                hp+=u.hp;
                front+=std::max(0,gap-dist(u.p,target));
                near+=dist(home,u.p)<=12;
            }
            x[0]=ratio(s.tick-tacticalSince,384); x[1]=ratio(s.credits,4000);
            x[2]=ratio(s.count[f.miner],5); x[3]=ratio(tanks,8); x[4]=ratio(men,6);
            x[5]=ratio(cargo,160); x[8]=ratio(tacticalIncome,12000); x[9]=ratio(tacticalSpend,12000);
            x[13]=ratio(gap,96); x[14]=ratio(hp,100*(tanks+men));
            x[15]=ratio(front,gap*(tanks+men)); x[16]=ratio(near,6);
            int mobile=0,trucks=0,structures=0,threats=0;
            for (const auto& e:s.foes) {
                bool armed=e.fighter() && !e.aerial() && !scout(e.type);
                mobile+=armed; trucks+=miner(e.type); structures+=e.building();
                threats+=armed && d2(e.p,home)<=18*18;
            }
            x[17]=ratio(mobile,8); x[18]=ratio(trucks,4); x[19]=ratio(structures,3);
            x[20]=ratio(threats,6); x[21]=ratio(int(s.foes.size()),12);
            int ore=0,gems=0,closest=64;
            for (const auto& c:s.view["terrain"].array()) {
                if (num(c["kind"])!=5 || num(c["ore"])<=0) continue;
                int bales=std::clamp(num(c["ore"]),1,40);
                ore+=bales; if (c["gems"].boolean()) gems+=bales;
                closest=std::min(closest,dist(pos(c),home));
            }
            x[22]=ratio(ore,800); x[23]=ratio(gems,400); x[24]=ratio(closest,32);
            x[27]=s.count[f.lab]>0 ? 1.f:0.f;
            // Unobservable running kill values and failed payments stay zero.
            for(const auto& q:s.view["production"].array()) {
                auto t=q["type"].string();
                int k=t==f.miner?28:t=="E2"?29:t==f.tank?30:t=="APOC"?31:0;
                if (k) {x[k]=1.f; x[6]=ratio(num(q["progress"]),100);}
            }
            auto y=skirmish::forward(x.data());
            tacticalPosture=int(std::max_element(y.begin(),y.begin()+3)-y.begin());
            tacticalObjective=int(std::max_element(y.begin()+3,y.end())-(y.begin()+3));
            ++tacticalCalls;
            tacticalPush+=tacticalPosture==1;
            tacticalWithdraw+=tacticalPosture==2;
        }
        if (tacticalObjective>=0) intent[2]=2-tacticalObjective;
        if (tacticalPosture>=0) intent[3]=tacticalPosture==0?1:tacticalPosture==1?0:2;
    }
