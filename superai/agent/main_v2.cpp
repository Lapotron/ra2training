#include "features.hpp"
#include "model_v2.hpp"
#include "strategy_v2.hpp"
#include <chrono>
#include <fstream>
#include <random>

using Clock=std::chrono::steady_clock;
using namespace policy;

struct IcePlayer {
    Strategy brain;
    Model network;
    ra_arena::MatchCache cache;
    std::mt19937 rng{1};
    bool learned=false, sample=false;
    std::ofstream rollout, profile;
    std::string choice;
    double inference=0, control=0;
    int decisions=0;

    void init(int argc,char** argv) {
        for(int i=1;i<argc;i++){
            std::string flag(argv[i]);
            auto arg=[&]() -> std::string {
                if (++i>=argc) throw std::runtime_error("missing argument");
                return argv[i];
            };
            if(flag=="--book") {
                std::ifstream file(arg());
                std::string schema;
                if (!(file>>schema>>brain.splitDistance) || schema!="RA2OPEN2" ||
                    brain.splitDistance<1 || brain.splitDistance>512) throw std::runtime_error("invalid book");
                for(auto& s:brain.variants) {
                    if(!(file>>s)) throw std::runtime_error("missing opening");
                    if (s.starts_with("R") && s.size()==4 && s.find_first_not_of("0123456789",1)==std::string::npos) continue;
                    size_t start=s.starts_with("B")?1:0;
                    if(s.size()<=start || s.size()>64 || s.find_first_not_of("DEC",start)!=std::string::npos)
                        throw std::runtime_error("invalid opening");
                }
            }
            else if(flag=="--choice") choice=arg();
            else if(flag=="--profile") profile.open(arg());
            else if(flag=="--seed") rng.seed(std::stoul(arg()));
            else if(flag=="--sample") sample=true;
            else if(flag=="--model") {network.load(arg()); learned=true;}
            else if(flag=="--rollout"){
                rollout.exceptions(std::ios::badbit|std::ios::failbit);
                rollout.open(arg(),std::ios::binary);
                rollout.write("RA2TRA02",8);
            } else throw std::runtime_error("unknown option: "+flag);
        }
        if(!brain.adaptive() || (sample && !learned)) throw std::runtime_error("invalid policy");
    }

    std::vector<std::string> tick(const ra_arena::Value& v) {
        auto start=Clock::now();
        auto tickNo=v["tick"].integer();
        std::array<float,64> extra{};
        std::array<float,24> mask{};
        Intent intent{};
        brain.prepare(v,cache,extra,mask,intent);
        if (!tickNo && !choice.empty()){
            std::ofstream report(choice);
            report<<brain.context<<" "<<brain.opening<<"\n";
            if(!report) throw std::runtime_error("cannot record strategy");
        }
        constexpr std::array<int,5> offsets{0,8,16,19,24};
        bool decide=tickNo%8==0;
        for(int k=0;k<4;k++) {
            auto left=mask.begin()+offsets[k], right=mask.begin()+offsets[k+1];
            int legal=int(std::count(left,right,1.f));
            if(!legal) throw std::runtime_error("empty action mask");
            decide |= legal>1;
        }
        std::array<float,Model::feature_count> input;
        float value=0,logp=0;
        if (decide){
            ++decisions;
            Observation obs(v,true);
            std::copy(obs.x.begin(),obs.x.end(),input.begin());
            std::copy(extra.begin(),extra.end(),input.begin()+obs.x.size());
            if(learned) {
                auto t=Clock::now();
                auto scores=network.forward(input.data());
                inference+=std::chrono::duration<double,std::milli>(Clock::now()-t).count();
                for(float f:scores) if(!std::isfinite(f)) throw std::runtime_error("invalid output");
                value=scores[24];
                for(int k=0;k<4;k++){
                    std::array<double,8> w{};
                    int offset=offsets[k],n=offsets[k+1]-offset;
                    double top=-1e300,sum=0;
                    for(int j=0;j<n;j++) if(mask[offset+j]) top=std::max(top,double(scores[offset+j]));
                    for(int j=0;j<n;j++) if(mask[offset+j]) sum+=w[j]=std::exp(scores[offset+j]-top);
                    intent[k]=sample ? std::discrete_distribution<int>(w.begin(),w.begin()+n)(rng)
                                     : int(std::max_element(w.begin(),w.begin()+n)-w.begin());
                    logp+=float(scores[offset+intent[k]]-top-std::log(sum));
                }
            }
        }
        for(int k=0;k<4;k++)
            if(intent[k]<0 || intent[k]>=offsets[k+1]-offsets[k] || !mask[offsets[k]+intent[k]])
                throw std::runtime_error("illegal intent");
        auto orders=brain.act(v,cache,intent);
        if(decide && rollout.is_open()) {
            auto send=[&](const auto& arr) {
                rollout.write(reinterpret_cast<const char*>(arr.data()),arr.size()*sizeof(float));
            };
            send(input); send(mask);
            send(std::array<float,11>{float(intent[0]),float(intent[1]),float(intent[2]),float(intent[3]),
                logp,value,float(v["frame"].integer()),float(brain.effective[0]),float(brain.effective[1]),
                float(brain.effective[2]),float(brain.effective[3])});
            rollout.flush();
        }
        control+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
#ifdef ICE_PROFILE
        if(profile.is_open() && tickNo%16==0)
            profile<<tickNo+1<<" "<<decisions<<" "<<ice_parse_ms<<" "<<control<<" "<<inference<<std::endl;
#endif
        return orders;
    }
};

int main(int argc,char** argv) {
    try {
        IcePlayer player;
        player.init(argc,argv);
        return ra_arena::run([&](const ra_arena::Value& v){return player.tick(v);},
            {.cache=&player.cache,.match_chunks=true});
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
