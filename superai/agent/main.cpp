#include "features.hpp"
#include "model.hpp"
#include "strategy.hpp"
#include "short_game.hpp"
#include "intent_trace.hpp"
#include "opening_student.hpp"
#include <fstream>
#include <iostream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#if defined(_WIN32) && defined(EXPERIMENTAL_GRU) && EXPERIMENTAL_GRU == 1536
#include "cuda_client.hpp"
#define BATTLE_CUDA_ACTOR
#endif

namespace {
using namespace policy;
struct Player {
    Strategy brain;
    Model network;
#ifdef BATTLE_CUDA_ACTOR
    std::unique_ptr<CudaClient> cuda;
#endif
    ra_arena::MatchCache cache;
    std::mt19937 rng{1};
    int style=0;
    bool learned=false, sample=false;
    Intent intent{};
    std::ofstream rollout, debug, guardLog, squadLog, cashLog, distressLog, microLog, rollLog;
    std::ofstream bunkerLog, bunkerPositions;
    std::ofstream gemLog,gemInspect;
    std::ofstream mapLog,mapSurvey;
    std::string mapPrior;
    bool useMap=false;
    std::string reportChoice;
    IntentTrace influence;
    std::unique_ptr<Strategy::MicroLog> lessons;
    bool microStudent=false;
    std::ofstream transportLessons;
    bool transportStudent=false;
    OpeningStudent openingStudent;
    std::string openingFile;
#ifdef FIELD_RESEARCH
    std::ofstream miners;
#endif
    ShortGame ending;
    std::string saleReport;
#ifdef FIELD_LOG
    std::ofstream journal;
#endif

    void init(int argc,char** argv) {
        std::string modelFile;
        for(int i=1;i<argc;i++){
            std::string flag(argv[i]);
            auto arg=[&]() -> std::string {
                if (++i>=argc) throw std::runtime_error("missing argument");
                return argv[i];
            };
            if(flag=="--style") style=std::stoi(arg());
            else if(flag=="--opening") brain.opening=arg();
            else if(flag=="--book") {
                std::ifstream file(arg());
                std::string schema;
                if (!(file>>schema>>brain.splitDistance) || brain.splitDistance<1 || brain.splitDistance>512)
                    throw std::runtime_error("invalid opening book");
                if(schema=="RA2OPEN1"){
                    if(!(file>>brain.opening>>brain.distant)) throw std::runtime_error("missing strategies");
                } else if(schema=="RA2OPEN2"){
                    for(auto& s:brain.variants)
                        if(!(file>>s)) throw std::runtime_error("missing variant");
                } else throw std::runtime_error("unknown opening schema");
            }
            else if(flag=="--choice") reportChoice=arg();
            else if(flag=="--influence") influence.open(arg());
#ifdef FIELD_RESEARCH
            else if(flag=="--ore-policy") brain.prospect=true;
            else if(flag=="--policy-control") brain.policyControl=true;
            else if(flag=="--miner-log") {
                miners.exceptions(std::ios::badbit|std::ios::failbit);
                miners.open(arg());
                miners<<"tick,frame,truck,x,y,cargo,mission,moving,dest_x,dest_y,unchanged,action,goal_x,goal_y,ore,gems,offers,refineries,delivered\n";
            }
#endif
            else if(flag=="--spy-guard") brain.spyGuard=true;
            else if(flag=="--squads") brain.squads=true;
            else if(flag=="--target-rules") brain.targetRules=true;
            else if(flag=="--miner-guard") brain.minerGuard=true;
            else if(flag=="--gem-policy") brain.gemPolicy=brain.minerGuard=true;
            else if(flag=="--gem-scout") brain.gemScout=true;
            else if(flag=="--map-policy") useMap=true;
            else if(flag=="--map-memory") mapPrior=arg();
            else if(flag=="--map-log") {
                mapLog.exceptions(std::ios::badbit|std::ios::failbit);
                mapLog.open(arg());
                mapLog<<"frame,known,visible,recognized,matched,conflicts,surveys,dispatches,flanks\n";
            }
            else if(flag=="--map-survey") {
                mapSurvey.exceptions(std::ios::badbit|std::ios::failbit);
                mapSurvey.open(arg());
            }
            else if(flag=="--gem-inspect") {
                gemInspect.exceptions(std::ios::badbit|std::ios::failbit);
                gemInspect.open(arg());
                gemInspect<<"frame,x,y,cargo,mission,moving,dx,dy,at_gem,nominal,nearest_gem,gx,gy,offers,order,target_gem,target_nominal\n";
            }
            else if(flag=="--gem-log") {
                brain.traceGems=true;
                gemLog.exceptions(std::ios::badbit|std::ios::failbit);
                gemLog.open(arg());
                gemLog<<"frame,visible,reachable,orders,stages,diversions,on_gems,on_ore,gem_pickups,ore_pickups,gem_value,ore_value\n";
            }
            else if(flag=="--distress-log"){
                distressLog.exceptions(std::ios::badbit|std::ios::failbit);
                distressLog.open(arg());
                distressLog<<"frame,alarms,escapes,escorts,resumes,miners,loaded,moving,injured\n";
            }
            else if(flag=="--economy-expert") brain.moneyTeacher=true;
            else if(flag=="--economy-policy") brain.moneyPolicy=true;
            else if(flag=="--decision-policy") brain.decisionPolicy=true;
            else if(flag=="--battle-policy") brain.battlePolicy=true;
            else if(flag=="--field-docks") brain.fieldDocks=true;
            else if(flag=="--field-squads") brain.fieldPolicy=true;
            else if(flag=="--field-budget") brain.fieldBudgetPolicy=true;
            else if(flag=="--human-tech") brain.humanTech=true;
            else if(flag=="--human-cover") brain.humanTech=brain.humanCover=true;
            else if(flag=="--human-bunker") brain.humanTech=brain.humanCover=brain.humanBunker=true;
            else if(flag=="--bunker-log") {
                bunkerLog.exceptions(std::ios::badbit|std::ios::failbit);
                bunkerLog.open(arg());
                bunkerLog<<"frame,buy_bunker,recruit,bunkers,occupants,garrison\n"<<std::flush;
            }
            else if(flag=="--bunker-inspect") {
                bunkerPositions.exceptions(std::ios::badbit|std::ios::failbit);
                bunkerPositions.open(arg());
                bunkerPositions<<"frame,kind,x,y,mission,moving,dest_x,dest_y\n"<<std::flush;
            }
            else if(flag=="--no-roll") brain.rollPolicy=false;
            else if(flag=="--roll-log") {
                rollLog.exceptions(std::ios::badbit | std::ios::failbit);
                rollLog.open(arg());
                rollLog<<"frame,x,y\n"<<std::flush;
            }
            else if(flag=="--drone-policy") brain.dronePolicy=true;
            else if(flag=="--transport-policy") brain.transportPolicy=true;
            else if(flag=="--transport-model") {
                if(transportStudent) throw std::runtime_error("duplicate transport model");
                brain.loadTransport(arg());
                transportStudent=true;
            }
            else if(flag=="--transport-teach") {
                transportLessons.exceptions(std::ios::badbit | std::ios::failbit);
                transportLessons.open(arg(),std::ios::app | std::ios::binary | std::ios::ate);
                if(transportLessons.tellp()!=0) throw std::runtime_error("Existing transport lessons");
                transportLessons.write("RA2TRN01",8).flush();
            }
            else if(flag=="--intercept-policy") brain.interceptPolicy=true;
            else if(flag=="--micro-teach") {
                if(lessons) throw std::runtime_error("duplicate micro trace");
                lessons=std::make_unique<Strategy::MicroLog>();
                lessons->open(arg());
            }
            else if(flag=="--micro-model") {
                if(microStudent) throw std::runtime_error("duplicate tactical policy");
                brain.loadMicro(arg());
                microStudent=true;
            }
            else if(flag=="--micro-log") {
                microLog.exceptions(std::ios::badbit|std::ios::failbit);
                microLog.open(arg());
                microLog<<"frame,infested,repair,isolate,finish,drone,capture,control\n"<<std::flush;
            }
            else if(flag=="--opening-student") openingFile=arg();
            else if(flag=="--cash-log"){
                cashLog.exceptions(std::ios::badbit|std::ios::failbit);
                cashLog.open(arg());
                brain.traceMoney=true;
                cashLog<<"frame,credits,power,refs,factories,miners,tanks,plants,radar,lab,committed,forecast,"
                         "free,construction,progress,vehicle,vehicle_progress,request,unit_request,plant_offer,"
                         "expert,decision,equivalent\n";
            }
            else if(flag=="--tank-priority") brain.armorStart=true;
            else if(flag=="--contact-guard") brain.contactGuard=true;
            else if(flag=="--squad-log") {
                squadLog.exceptions(std::ios::badbit|std::ios::failbit);
                squadLog.open(arg());
                squadLog<<"frame,phase,tank,x,y,health,moving,dest_x,dest_y,current,in_range,command,"
                          "target,target_type,target_x,target_y,core,ready\n";
            }
            else if(flag=="--guard-log") {
                guardLog.exceptions(std::ios::badbit|std::ios::failbit);
                guardLog.open(arg());
                guardLog<<"frame,posts,hires,intercepts,x,y,mission,moving,target,guard_cap\n";
            }
            else if(flag=="--short-game") saleReport=arg();
#ifdef FIELD_LOG
            else if(flag=="--field-log") {
                journal.exceptions(std::ios::badbit|std::ios::failbit);
                journal.open(arg());
                journal<<"frame,trips,reroutes,returns,escapes,refused,cash,committed,forecast,saves,refunds,shortcuts";
#ifdef WARP_TACTICS
                journal<<",plans,push,withdraw";
#endif
                journal<<'\n';
            }
#endif
            else if(flag=="--seed") rng.seed(std::stoul(arg()));
            else if(flag=="--sample") sample=true;
            else if(flag=="--model") {
                if(learned) throw std::runtime_error("duplicate model");
                modelFile=arg();
                learned=true;
            }
#ifdef BATTLE_CUDA_ACTOR
            else if(flag=="--cuda-channel") {
                if(cuda) throw std::runtime_error("duplicate inference channel");
                cuda=std::make_unique<CudaClient>();
                cuda->open(arg());
            }
#endif
            else if(flag=="--rollout"){
                rollout.exceptions(std::ios::badbit|std::ios::failbit);
                rollout.open(arg(),std::ios::binary);
                rollout.write("RA2TRA01",8);
            } else if(flag=="--debug"){
                debug.exceptions(std::ios::badbit|std::ios::failbit);
                debug.open(arg());
            } else throw std::runtime_error("unknown option: "+flag);
        }
        auto variants=std::vector<std::string>{brain.opening,brain.distant};
        variants.insert(variants.end(),brain.variants.begin(),brain.variants.end());
        for(const auto& seq:variants) {
            if (seq.empty()) continue;
            if (seq.starts_with("R") && seq.size()==4 && seq.find_first_not_of("0123456789",1)==std::string::npos) continue;
            size_t start=seq.starts_with("B")?1:0;
            if(seq.size()<=start || seq.size()>64 || seq.find_first_not_of("DEC",start)!=std::string::npos)
                throw std::runtime_error("invalid opening");
        }
        if(style<0||style>2 || (sample && !learned) || (brain.moneyTeacher && brain.moneyPolicy))
            throw std::runtime_error("invalid policy");
        if(useMap) brain.mapPolicy(mapPrior);
        else if(!mapPrior.empty() || mapLog.is_open() || mapSurvey.is_open())
            throw std::runtime_error("map options require --map-policy");
        if(brain.decisionPolicy && (!brain.squads || !brain.moneyPolicy))
            throw std::runtime_error("--decision-policy requires --squads and --economy-policy");
        if(brain.traceGems && !brain.minerGuard)
            throw std::runtime_error("--gem-log requires --miner-guard or --gem-policy");
        if(brain.gemScout && !brain.gemPolicy)
            throw std::runtime_error("--gem-scout requires --gem-policy");
        if(brain.battlePolicy && (!brain.decisionPolicy || !brain.minerGuard || !brain.contactGuard))
            throw std::runtime_error("--battle-policy requires --decision-policy, --miner-guard and --contact-guard");
        if((brain.fieldDocks || brain.fieldPolicy || brain.fieldBudgetPolicy || brain.humanTech) && !brain.battlePolicy)
            throw std::runtime_error("Experimental Ice controls require --battle-policy");
        if(brain.humanTech && brain.fieldBudgetPolicy)
            throw std::runtime_error("Select a single experimental economy");
        if((brain.dronePolicy || brain.interceptPolicy || microLog.is_open()) && !brain.battlePolicy)
            throw std::runtime_error("Micro controls require --battle-policy");
        if((lessons || microStudent) && (!brain.dronePolicy || !brain.interceptPolicy))
            throw std::runtime_error("Tactical learning requires both response guards");
        if((transportStudent || transportLessons.is_open()) && !brain.transportPolicy)
            throw std::runtime_error("Transport teaching or inference requires --transport-policy");
        if(brain.transportPolicy && !brain.battlePolicy)
            throw std::runtime_error("Transport policy requires --battle-policy");
#ifdef BATTLE_CUDA_ACTOR
        if(cuda) {
            if(!learned || modelFile.empty() || !openingFile.empty())
                throw std::runtime_error("CUDA inference requires one wide policy and no opening student");
            // The parent process binds the resident weights to the export digest
            // before handing out this game's channel. Do not load another 31 MB.
            return;
        }
#endif
        if(learned) network.load(modelFile);
        if(!openingFile.empty()) {
            if(sample || !learned || !brain.decisionPolicy)
                throw std::runtime_error("Opening student requires greedy decision policy");
            network.loadEconomy(openingFile);
        }
    }
    void decide(const ra_arena::Value& v) {
        Observation obs(v);
        float value=0, logp=0;
        if (!learned) intent=brain.teacher(v,cache,style);
        std::array<float,13> scores{};
        if (learned) {
#ifdef BATTLE_CUDA_ACTOR
            if(cuda) cuda->forward(obs.x.data(),scores.data());
            else
#endif
                scores=network.forward(obs.x.data());
            if(!openingFile.empty() && openingStudent.use(v,obs)) network.readEconomy(scores);
            for(float f:scores) if (!std::isfinite(f)) throw std::runtime_error("invalid network output");
            value=scores[12];
        }
        for(int k=0;k<4;k++) {
            int offset=k*3;
            std::array<double,3> w{};
            double top=-1e300;
            for(int j=0;j<3;j++) if(obs.mask[offset+j]) top=std::max(top,double(scores[offset+j]));
            double sum=0;
            for(int j=0;j<3;j++) if(obs.mask[offset+j])
                sum+=w[j]=std::exp(scores[offset+j]-top);
            if (!(sum>0)) throw std::runtime_error("no legal actions");
            if (sample) intent[k]=std::discrete_distribution<int>(w.begin(),w.end())(rng);
            else if (learned || !obs.mask.at(offset+intent[k]))
                intent[k]=int(std::max_element(w.begin(),w.end())-w.begin());
            if (learned) logp+=float(std::log(w[intent[k]]/sum));
        }
        influence.begin(brain,intent,obs.mask,int(v["tick"].integer()));
        if(rollout.is_open()) {
            auto send=[&](const auto& arr) {
                rollout.write(reinterpret_cast<const char*>(arr.data()),arr.size()*sizeof(float));
            };
            send(obs.x); send(obs.mask);
            send(std::array<float,6>{float(intent[0]),float(intent[1]),float(intent[2]),
                float(intent[3]),logp,value});
            // Arena may end the worker immediately after the last response.
            rollout.flush();
        }
    }
    void recordTanks(const ra_arena::Value& v,const std::vector<std::string>& orders) {
        using S=std::string_view;
        using V=ra_arena::Value;
        std::set<S> sent(orders.begin(),orders.end());
        std::map<S,const V*> observed;
        std::map<S,std::pair<S,S>> commands;
        for(const auto& e:v["enemies"].array()) observed[e["id"].string()]=&e;
        for(const auto& a:v["actions"].array()) if(sent.contains(a["id"].string()))
            commands[a["unit"].string()]={a["kind"].string(),a["target"].string()};
        for(S id:sent) if(id.starts_with("r:")) {
            auto j=id.find(':',2);
            if(j==S::npos) continue;
            auto k=id.find(':',j+1);
            if(k==S::npos) continue;
            commands[id.substr(k+1,id.find(':',k+1)-k-1)]={id.substr(j+1,k-j-1),{}};
        }
        for(const auto& t:v["units"].array()) {
            S type=t["type"].string(),id=t["id"].string();
            if(type!="HTNK" && type!="APOC" && type!="LTNK" && type!="MTNK" &&
               type!="TNKD" && type!="MGTK") continue;
            S command="continue",target=t["target"].string();
            if(auto it=commands.find(id);it!=commands.end()){
                command=it->second.first; target=it->second.second;
            }
            squadLog<<v["frame"].integer()<<','<<brain.squadPhase<<','<<id<<','<<t["x"].integer()<<','
                    <<t["y"].integer()<<','<<t["health"].integer()<<','<<t["moving"].boolean()<<','
                    <<t["destinationX"].integer(-1)<<','<<t["destinationY"].integer(-1)<<','
                    <<t["target"].string()<<','<<t["targetInRange"].boolean()<<','<<command<<','<<target<<',';
            if(auto it=observed.find(target);it!=observed.end()) {
                const auto& e=*it->second;
                squadLog<<e["type"].string()<<','<<e["x"].integer(-1)<<','<<e["y"].integer(-1);
            } else squadLog<<",,";
            squadLog<<','<<brain.squadCore<<','<<brain.squadReady<<'\n';
        }
        squadLog.flush();
    }
    std::vector<std::string> tick(const ra_arena::Value& v) {
        auto tickNo=v["tick"].integer();
        if(tickNo%8==0) decide(v);
        auto turn=influence.callback(v,cache);
        auto orders=turn.act(brain,intent,lessons.get());
        if(mapLog.is_open() || mapSurvey.is_open()) {
            brain.mapReport(mapLog,mapSurvey,int(v["frame"].integer()));
            if(mapLog.is_open()) mapLog.flush();
        }
        if(gemInspect.is_open()) {
            TerrainLookup terrain(v);
            for(const auto& u:v["units"].array()) {
                if(u["type"].string()!="HARV") continue;
                int x=int(u["x"].integer()),y=int(u["y"].integer());
                int gx=-1,gy=-1,d=1000000,offers=0;
                for(const auto& c:v["terrain"].array()) if(c["gems"].boolean() && c["ore"].integer(1)>0) {
                    int cx=int(c["x"].integer()),cy=int(c["y"].integer());
                    int q=(cx-x)*(cx-x)+(cy-y)*(cy-y);
                    if(q<d){d=q;gx=cx;gy=cy;}
                }
                const auto* c=terrain.sample(x,y);
                std::string command;
                const ra_arena::Value* target=nullptr;
                for(const auto& a:v["actions"].array()) if(a["kind"].string()=="harvest" && a["unit"].string()==u["id"].string()) {
                    ++offers;
                    if(std::find(orders.begin(),orders.end(),a["id"].string())!=orders.end()) {
                        command="harvest "+std::to_string(a["x"].integer())+" "+std::to_string(a["y"].integer());
                        target=terrain.sample(int(a["x"].integer()),int(a["y"].integer()));
                    }
                }
                for(const auto& o:orders) if(o.starts_with("r:") &&
                    o.find(":"+std::string(u["id"].string())+":")!=std::string::npos) command=o;
                gemInspect<<v["frame"].integer()<<','<<x<<','<<y<<','<<u["cargo"].integer(-1)<<','
                    <<u["mission"].string()<<','<<u["moving"].boolean()<<','<<u["destinationX"].integer(-1)<<','
                    <<u["destinationY"].integer(-1)<<','<<(c && (*c)["gems"].boolean())<<','
                    <<(c?(*c)["ore"].integer(-1):-1)<<','<<(gx<0?-1:int(std::sqrt(d)))<<','<<gx<<','<<gy<<','<<offers<<','<<command
                    <<','<<(target && (*target)["gems"].boolean())<<','<<(target?(*target)["ore"].integer(-1):-1)<<'\n';
            }
            gemInspect.flush();
        }
        if(gemLog.is_open()) {
            const auto& g=brain.gemStats;
            gemLog<<v["frame"].integer()<<','<<g.visible<<','<<g.reachable<<','<<g.orders<<','
                  <<g.stages<<','<<g.diversions<<','<<g.onGems<<','<<g.onOre<<','<<g.gemPickups<<','
                  <<g.orePickups<<','<<50*g.gemPickups<<','<<25*g.orePickups<<'\n'<<std::flush;
        }
        if(distressLog.is_open()){
            int minersNow=0,loaded=0,moving=0,wounded=0;
            for(const auto& u:v["units"].array()) {
                if(u["type"].string()!="HARV" && u["type"].string()!="CMIN") continue;
                ++minersNow;
                loaded+=u["cargo"].integer()>0;
                moving+=u["moving"].boolean();
                wounded+=u["health"].integer(100)<100;
            }
            distressLog<<v["frame"].integer()<<','<<brain.minerAlerts<<','<<brain.minerEscapes<<','
                       <<brain.escortsSent<<','<<brain.minerResumes<<','<<minersNow<<','<<loaded<<','
                       <<moving<<','<<wounded<<'\n'<<std::flush;
        }
        if(guardLog.is_open()){
            for(const auto& u:v["units"].array()){
                if (u["type"].string()!="DOG" && u["type"].string()!="ADOG") continue;
                guardLog<<v["frame"].integer()<<','<<brain.guardPosts<<','<<brain.guardDogs<<','<<brain.spyIntercepts
                        <<','<<u["x"].integer()<<','<<u["y"].integer()<<','<<u["mission"].string()<<','
                        <<int(u["moving"].boolean())<<','<<u["target"].string()<<',';
                for (const auto& cap:u["capabilities"].array()) if (cap.string().starts_with("guard")) guardLog<<cap.string()<<' ';
                guardLog<<'\n';
            }
            guardLog.flush();
        }
#ifdef FIELD_RESEARCH
        if (miners.is_open()) brain.logMiners(v,miners);
#endif
#ifdef FIELD_LOG
        if(journal.is_open() && tickNo%8==0) {
            journal<<v["frame"].integer();
#ifdef FIELD_MINING
            journal<<','<<brain.minedTrips<<','<<brain.reroutes<<','<<brain.mineReturns<<','<<brain.mineEscapes<<','<<brain.mineRefused;
#else
            journal<<",0,0,0,0,0";
#endif
#ifdef FIELD_BUDGET
            for (auto n : brain.account()) journal<<','<<n;
#else
            journal<<','<<v["economy"]["credits"].integer()<<",0,0,0,0";
#endif
#ifdef FIELD_MINING
            journal<<','<<brain.mineShortcuts;
#else
            journal<<",0";
#endif
#ifdef WARP_TACTICS
            journal<<','<<brain.tacticalCalls<<','<<brain.tacticalPush<<','<<brain.tacticalWithdraw;
#endif
            journal<<'\n'<<std::flush;
        }
#endif
        if (!saleReport.empty()) {
            auto sale=ending.tick(v);
            if (!sale.empty()) {
                turn.observe(sale,true);
                if(lessons) lessons->commit(true);
                std::ofstream log(saleReport,std::ios::app);
                log<<v["frame"].integer();
                for (const auto& b:v["buildings"].array()) log<<' '<<b["type"].string();
                log<<'\n';
                if(squadLog.is_open()) recordTanks(v,sale);
                if(cashLog.is_open()) brain.cashRecord(v,sale,cashLog);
                return sale;
            }
        }
        turn.observe(orders);
        if(lessons) lessons->commit();
        if(transportLessons.is_open() && (brain.transport.exposed || tickNo%16==0)) {
            std::array<float,34> row{};
            row[0]=float(v["frame"].integer());
            std::copy(brain.transport.x.begin(),brain.transport.x.end(),row.begin()+1);
            row.back()=float(brain.transport.action);
            transportLessons.write(reinterpret_cast<const char*>(row.data()),sizeof(row)).flush();
        }
        if(microLog.is_open() && (brain.droneInfected || brain.droneRepairs || brain.droneIsolations ||
           brain.droneFinishes || brain.droneInterceptions || brain.interceptCapture || brain.interceptControl)) {
            microLog<<v["frame"].integer()<<','<<brain.droneInfected<<','<<brain.droneRepairs<<','
                    <<brain.droneIsolations<<','<<brain.droneFinishes<<','<<brain.droneInterceptions<<','
                    <<brain.interceptCapture<<','<<brain.interceptControl<<'\n'<<std::flush;
        }
        if(rollLog.is_open()) brain.logRoll(rollLog,int(v["tick"].integer()),int(v["frame"].integer()));
        if(squadLog.is_open()) recordTanks(v,orders);
        if(cashLog.is_open()) brain.cashRecord(v,orders,cashLog);
        if(bunkerPositions.is_open() && v["frame"].integer()<=8192) {
            auto position=[&](const auto& unit) {
                bunkerPositions<<v["frame"].integer()<<','<<unit["type"].string()<<','
                    <<unit["x"].integer()<<','<<unit["y"].integer()<<','<<unit["mission"].string()<<','
                    <<unit["moving"].boolean()<<','<<unit["destinationX"].integer(-1)<<','
                    <<unit["destinationY"].integer(-1)<<'\n';
            };
            for(const auto& u:v["units"].array()) if(u["type"].string()=="E2") position(u);
            for(const auto& a:v["actions"].array())
                if(a["type"].string()=="NABNKR" && a["kind"].string()=="place") position(a);
            bunkerPositions.flush();
        }
        if(bunkerLog.is_open()) {
            int bought=0,men=0,built=0,inside=0,sent=0;
            for(const auto& a:v["actions"].array()) {
                if(a["kind"].string()!="produce" || (a["type"].string()!="NABNKR" && a["type"].string()!="E2") ||
                   std::find(orders.begin(),orders.end(),a["id"].string())==orders.end()) continue;
                bought+=a["type"].string()=="NABNKR";
                men+=a["type"].string()=="E2";
            }
            for(const auto& b:v["buildings"].array()) if(b["type"].string()=="NABNKR") {
                ++built;
                inside+=int(b["occupants"].integer());
            }
            for(const auto& order:orders) sent+=order.find(":garrison:")!=std::string::npos;
            if(bought || men || built || sent)
                bunkerLog<<v["frame"].integer()<<','<<bought<<','<<men<<','<<built<<','<<inside<<','<<sent<<'\n'<<std::flush;
        }
        if (!tickNo && !reportChoice.empty()){
            std::ofstream report(reportChoice);
            report<<brain.context<<" "<<brain.opening<<"\n";
            if(!report) throw std::runtime_error("cannot record strategy");
        }
        if(debug.is_open()){
            for(auto& result:v["orderResults"].array()) {
                if(result["status"].string()=="refused" || !result["reason"].string().empty())
                    debug<<tickNo<<" refused "<<result["index"].integer()<<" "<<result["reason"].string()<<'\n';
            }
            if (tickNo%8==0) {
                debug<<v["frame"].integer()<<" $"<<v["economy"]["credits"].integer()<<" policy ";
                for(int n:intent) debug<<n;
                for(auto k:{"buildings","units","enemies","production"}){
                    debug<<" "<<k;
                    for(auto& obj:v[k].array()){
                        debug<<" "<<obj["type"].string();
                        if (!obj["x"].is_null()) debug<<"@"<<obj["x"].integer()<<","<<obj["y"].integer();
                    }
                }
                debug<<'\n';
            }
            debug.flush();
        }
        return orders;
    }
};
}
int main(int argc,char** argv) {
    try {
#ifdef EXPERIMENTAL_GRU
        // Keep the seat off the callback stack for wider recurrent models.
        auto seat = std::make_unique<Player>();
        auto& player = *seat;
#else
        Player player;
#endif
        player.init(argc,argv);
        return ra_arena::run([&](const ra_arena::Value& v){return player.tick(v);},
            {.cache=&player.cache,.match_chunks=true});
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
