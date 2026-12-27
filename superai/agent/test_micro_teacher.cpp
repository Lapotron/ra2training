// Offline tests on the real Strategy and IntentTrace callback. No Arena process.
#include "intent_trace.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>

namespace {
using S=std::string;
using Batch=std::vector<S>;
using V=ra_arena::Value;
using Record=std::array<float,63>;
using Intent=std::array<int,4>;
const Intent intent{0,0,0,1};
void check(bool ok,const char* reason) {if(!ok) throw std::runtime_error(reason);}
S unit(S id,S type,int x,S category="infantry",S extra="") {
    return R"({"id":")"+id+R"(","type":")"+type+R"(","category":")"+category+
      R"(","x":)"+std::to_string(x)+R"(,"y":40)"+extra+"}";
}
S hit(S actor,S foe,S kind="attack") {
    return R"({"kind":")"+kind+R"(","id":")"+actor+"-"+foe+R"(","target":")"+foe+
         R"(","unit":")"+actor+R"("})";
}
V view(int tick,S own,S enemies,S actions,int cap=8) {
    S line=R"({"tick":)"+std::to_string(tick)+R"(,"frame":)"+std::to_string(tick*16)+
      R"(,"maxOrdersPerStep":)"+std::to_string(cap)+R"(,"rally":[60,60],"economy":{"credits":50},)"+
      R"("units":[)"+own+R"(],"enemies":[)"+enemies+R"(],"buildings":[)"+
      unit("yard","NACNST",40,"building")+R"(],"actions":[)"+actions+"]}";
    return ra_arena::detail::parser(line).run();
}
Strategy player() {
    Strategy b;
    b.contactGuard=b.dronePolicy=b.interceptPolicy=b.targetRules=true;
    return b;
}
void writeModel(S path,bool supported) {
    std::ofstream out(path,std::ios::binary);
    std::array<float,32*48+32+7*32+7> weights{};
    // A nonconstant capture logit that requires an offered shooter.
    weights[6+5*6+4]=8;
    weights[32*48+32+5*32]=1;
    if(!supported) weights[weights.size()-7]=-1000;
    out.write("RA2MIC01",8);
    out.write(reinterpret_cast<const char*>(weights.data()),sizeof(weights));
}
struct File {
    S path;
    ~File() {std::error_code ec;std::filesystem::remove(path,ec);}
};
std::vector<Record> records(const File& file) {
    std::ifstream in(file.path,std::ios::binary);
    char header[8]{};
    check(in.read(header,8) && std::string_view(header,8)=="RA2MIT01","missing micro header");
    std::vector<Record> rows;
    Record r;
    while(in.read(reinterpret_cast<char*>(r.data()),sizeof(r))) {
        for(size_t i=1;i<r.size();++i)
            check(std::isfinite(r[i]) && r[i]>=0 && r[i]<=1,"out-of-range trace");
        rows.push_back(r);
    }
    check(in.gcount()==0,"truncated trace");
    return rows;
}
void run() {
    auto prefix=(std::filesystem::temp_directory_path()/("micro-"+
        std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()))).string();
    File trace{prefix+".bin"},model{prefix+".model"},forks{prefix+".csv"};
    const S dog=unit("dog","DOG",41),spy=unit("spy","SPY",42),eng=unit("eng","ENGINEER",43);
    const S tank=unit("tank","HTNK",44,"vehicle",R"(,"weaponReady":true,"capabilities":["stop"])");
    const S infected=unit("sick","HTNK",48,"vehicle",R"(,"health":10,"parasite":true)");
    const auto contested=view(0,dog,spy+","+eng,hit("dog","spy")+","+hit("dog","eng"));
    ra_arena::MatchCache cache;
    Strategy::MicroLog log;
    log.open(trace.path);
    check(records(trace).empty(),"header not flushed");
    auto step=[&](const V& v,bool sale=false) {
        auto actor=player(),baseline=actor;
        auto out=actor.act(v,cache,intent,&log);
        log.commit(sale);
        check(out==baseline.act(v,cache,intent),"logging changed orders");
        return out;
    };
    check(step(contested)==Batch{"dog-spy"},"default contact precedence");
    step(view(1,tank,unit("mir","MGTK",45,"vehicle"),hit("tank","mir","force_attack")));
    step(view(2,tank,unit("dr","DRON",45,"vehicle"),hit("tank","dr")));
    step(view(3,infected+","+unit("gun","E2",47),"",R"({"id":"move","kind":"move","unit":"sick","x":52,"y":40})"));
    step(view(4,tank+","+infected,"",hit("tank","sick","force_attack")));
    step(view(5,dog,eng,hit("dog","eng")));
    step(view(6,dog+","+tank,unit("ctrl","YURI",42),hit("dog","ctrl")));
    step(view(7,dog,spy,""));
    step(view(8,dog,spy,hit("dog","spy")),true);
    step(view(9,dog,"",hit("dog","spy")));
    step(view(16,dog,"",hit("dog","spy")));
    auto rows=records(trace);
    check(rows.size()==9 && rows.back()[0]==256,"quiet sampling or sale filtering");
    for(int h=0;h<7;++h) {
        check(rows[h][0]==float(h*16) && rows[h][49+h]==1,"missing exposure");
        for(int k=0;k<7;++k) check(rows[h][56+k]==float(k==h),"wrong issued label");
    }
    check(rows[7][49] && !rows[7][56] && !rows[8][49],"missing ignored or quiet negative");
    // Same observation but a response from an explicitly enabled model.
    writeModel(model.path,true);
    Strategy actor=player();
    actor.loadMicro(model.path);
    IntentTrace variants;
    variants.open(forks.path);
    std::array<float,12> mask;
    mask.fill(1.f);
    variants.begin(actor,intent,mask,0);
    auto turn=variants.callback(contested,cache);
    auto out=turn.act(actor,intent,&log);
    turn.observe(out);
    log.commit();
    check(out==Batch{"dog-eng"} && actor.microContests==1 && actor.microReorders==1,
          "shared gun did not respect learned priority");
    auto after=records(trace);
    check(after.size()==10 && after.back()[61] && !after.back()[56],"fork rows leaked or priority label missed");
    check(std::equal(rows[0].begin(),rows[0].begin()+56,after.back().begin()),"post-action label leaked into x");
    writeModel(model.path,false);
    auto unsupported=player();
    unsupported.loadMicro(model.path);
    check(unsupported.act(contested,cache,intent)==Batch{"dog-spy"} && !unsupported.microReorders,
          "disabled head changed priorities");
    std::ofstream(model.path,std::ios::binary|std::ios::app).put('x');
    bool rejected=false;
    try {unsupported.loadMicro(model.path);} catch(const std::runtime_error&) {rejected=true;}
    check(rejected,"malformed checkpoint accepted");
}
}
int main() {
    try {run();std::cout<<"Micro tracing and learned contention checks passed\n";}
    catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
}
