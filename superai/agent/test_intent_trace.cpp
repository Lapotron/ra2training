// Offline decision windows using synthetic public Arena callbacks.
#include "features.hpp"
#include "intent_trace.hpp"
#include <chrono>
#include <filesystem>
#include <iostream>

namespace {
struct Scratch {
    std::filesystem::path path=std::filesystem::temp_directory_path() /
        ("intent-"+std::to_string(std::chrono::steady_clock::now().time_since_epoch().count())+".csv");
    ~Scratch() { std::error_code ec; std::filesystem::remove(path,ec); }
    std::vector<std::string> read() const {
        std::ifstream file(path);
        std::vector<std::string> rows;
        for (std::string row;std::getline(file,row);) rows.push_back(row);
        return rows;
    }
};

void check(bool ok,const char* why) { if (!ok) throw std::runtime_error(why); }

ra_arena::Value view(int tick, std::string units="", std::string offers="", std::string foes="") {
    std::string data=R"({"tick":)"+std::to_string(tick)+R"(,"frame":)"+std::to_string(16*tick)+
        R"(,"maxOrdersPerStep":16,"rally":[80,80],"economy":{"credits":7000},"exploredTerrain":[],)"
        R"("buildings":[{"id":"yard","type":"NACNST","category":"building","x":66,"y":80}],)"
        R"("units":[)"+units+R"(],"actions":[)"+offers+R"(],"enemies":[)"+foes+"]}";
    return ra_arena::detail::parser(data).run();
}
const std::string tank=R"({"id":"t","type":"HTNK","category":"vehicle","x":70,"y":80,"capabilities":["march"]})";
const std::string foes=R"({"id":"cy","type":"GACNST","category":"building","x":74,"y":81},)"
                       R"({"id":"ref","type":"GAREFN","category":"building","x":74,"y":79})";
const std::string sites=R"({"id":"build-ref","kind":"produce","type":"NAREFN","category":"building"},)"
                        R"({"id":"build-hand","kind":"produce","type":"NAHAND","category":"building"})";

void cumulative() {
    Scratch scratch;
    IntentTrace trace;
    Strategy brain;
    ra_arena::MatchCache cache;
    policy::Intent chosen{0,0,0,1};
    policy::Mask mask{};
    // Disabled tracing does no work, even for an invalid training request.
    trace.begin(brain,chosen,mask,-1);
    trace.observe(view(1),cache,{});
    trace.open(scratch.path.string());
    mask.fill(1);
    trace.begin(brain,chosen,mask,0);
    auto tick=[&](const ra_arena::Value& v) {
        auto actual=brain.act(v,cache,chosen);
        trace.observe(v,cache,actual);
    };
    tick(view(0));
    tick(view(1,"",sites));
    tick(view(2,R"({"id":"a","type":"HTNK","category":"vehicle","x":70,"y":80},)"
                R"({"id":"b","type":"HTNK","category":"vehicle","x":71,"y":80})",
                R"({"id":"flak","kind":"produce","type":"HTK","category":"vehicle"})"));
    tick(view(3,tank,
        R"({"id":"one","kind":"attack","unit":"t","target":"cy"},)"
        R"({"id":"two","kind":"attack","unit":"t","target":"ref"})",foes));
    tick(view(4,tank,"",R"({"id":"z","type":"GACNST","category":"building","x":130,"y":80})"));
    for (int t=5;t<8;++t) tick(view(t));
    chosen={2,2,2,1};
    mask.fill(0);
    for (int i=0;i<4;++i) mask[i*3+chosen[i]]=1;
    trace.begin(brain,chosen,mask,8);
    tick(view(8,"",sites));
    tick(view(9,tank));
    // Read before destruction. The final partial interval has to be available.
    auto lines=scratch.read();
    check(lines.size()==11 && lines[0]=="tick,frame,a0,a1,a2,a3,active","incorrect trace length or schema");
    const int bits[]={0,1,3,7,15,15,15,15,0,0};
    for (int i=0;i<10;++i) {
        auto expected=std::to_string(i)+","+std::to_string(i*16)+(i<8?",0,0,0,1,":",2,2,2,1,")+
            std::to_string(bits[i]);
        if (lines[i+1]!=expected) throw std::runtime_error("Expected "+expected+" but got "+lines[i+1]);
    }
}

void memory() {
    Scratch scratch;
    IntentTrace trace;
    trace.open(scratch.path.string());
    Strategy brain;
    ra_arena::MatchCache cache;
    policy::Intent chosen{};
    policy::Mask mask{};
    for (int i:{0,3,6,7,9}) mask[i]=1;
    trace.begin(brain,chosen,mask,0);
    // A contact is remembered differently by the two target choices. Neither
    // branch has an order until the next step, when the target has left sight.
    for (int i=0;i<2;++i) {
        auto current=i==0?view(0,"","",foes):view(1,tank);
        auto actual=brain.act(current,cache,chosen);
        trace.observe(current,cache,actual);
    }
    auto lines=scratch.read();
    check(lines.size()==3 && lines[1]=="0,0,0,0,0,0,0" && lines[2]=="1,16,0,0,0,0,4",
          "lost persistent alternative strategy state");
    bool rejected=false;
    try {trace.observe(view(3),cache,{});} catch (const std::logic_error&) {rejected=true;}
    check(rejected,"accepted a skipped callback");
}

void saleAndAlignment() {
    Scratch scratch;
    IntentTrace trace;
    trace.open(scratch.path.string());
    Strategy brain;
    ra_arena::MatchCache cache;
    policy::Intent chosen{0,0,0,1};
    policy::Mask mask{};
    mask.fill(1);
    bool rejected=false;
    try {trace.begin(brain,chosen,mask,8);} catch (const std::logic_error&) {rejected=true;}
    check(rejected,"accepted a partial first decision window");
    mask[0]=0;
    rejected=false;
    try {trace.begin(brain,chosen,mask,0);} catch (const std::invalid_argument&) {rejected=true;}
    check(rejected,"accepted an impossible decision");
    mask[0]=1;
    trace.begin(brain,chosen,mask,0);
    rejected=false;
    auto malformed=ra_arena::detail::parser(R"({"tick":0,"frame":16})").run();
    try {trace.observe(malformed,cache,{});} catch (const std::logic_error&) {rejected=true;}
    check(rejected,"accepted an incorrect frame");
    auto first=view(0);
    (void)brain.act(first,cache,chosen);
    trace.observe(first,cache,{"forced-sale"},true);
    auto next=view(1,"",sites);
    trace.observe(next,cache,brain.act(next,cache,chosen));
    auto lines=scratch.read();
    check(lines.size()==3 && lines[1]=="0,0,0,0,0,1,0" && lines[2]=="1,16,0,0,0,1,1",
          "policy got credit for a forced sale or stopped tracking afterwards");
}

void independentController(bool decision) {
    Scratch scratch;
    IntentTrace trace;
    trace.open(scratch.path.string());
    Strategy brain;
    brain.moneyPolicy=true;
    brain.squads=true;
    brain.decisionPolicy=decision;
    Strategy reference=brain;
    ra_arena::MatchCache cache;
    policy::Intent chosen{1,2,0,1};
    policy::Mask mask{};
    mask.fill(1);
    for (int i=0;i<19;++i) {
        if (i%8==0) {
            chosen[1]=(chosen[1]+1)%3;
            trace.begin(brain,chosen,mask,i);
        }
        auto current=view(i,tank,sites,i%3==0?foes:"");
        auto actual=brain.act(current,cache,chosen);
        trace.observe(current,cache,actual);
        check(actual==reference.act(current,cache,chosen),"probe changed emitted orders");
    }
    check(scratch.read().size()==20,"partial final window lost");
}

void compositionProbe() {
    // A secure factory can choose armor or a mobile anti-air escort.
    // Hold all other heads fixed and keep the real action identical.
    const auto current=ra_arena::detail::parser(R"({
        "tick":0,"frame":0,"maxOrdersPerStep":8,"rally":[80,80],
        "economy":{"credits":2400,"powerOutput":150,"powerDrain":0},
        "buildings":[
            {"id":"y","type":"NACNST","category":"building","x":40,"y":40},
            {"id":"p","type":"NAPOWR","category":"building","x":40,"y":41},
            {"id":"r","type":"NAREFN","category":"building","x":40,"y":42},
            {"id":"w","type":"NAWEAP","category":"building","x":40,"y":43}],
        "units":[
            {"id":"h1","type":"HARV","category":"vehicle","x":44,"y":40,"moving":true},
            {"id":"h2","type":"HARV","category":"vehicle","x":45,"y":40,"moving":true},
            {"id":"t1","type":"HTNK","category":"vehicle","x":46,"y":40},
            {"id":"t2","type":"HTNK","category":"vehicle","x":47,"y":40}],
        "enemies":[{"id":"jet","type":"ORCA","category":"aircraft","x":90,"y":40}],
        "actions":[
            {"id":"armor","kind":"produce","type":"HTNK","category":"vehicle"},
            {"id":"escort","kind":"produce","type":"HTK","category":"vehicle"}]
    })").run();
    for (bool decision:{false,true}) {
        Scratch scratch;
        IntentTrace trace;
        trace.open(scratch.path.string());
        Strategy brain;
        brain.squads=true;
        brain.moneyPolicy=true;
        brain.decisionPolicy=decision;
        ra_arena::MatchCache cache;
        policy::Intent chosen{0,0,0,1};
        policy::Mask mask{};
        for (int i:{0,3,4,6,10}) mask[i]=1;
        trace.begin(brain,chosen,mask,0);
        auto actual=brain.act(current,cache,chosen);
        check(actual==std::vector<std::string>{"armor"},"expected armor on the real branch");
        trace.observe(current,cache,actual);
        auto lines=scratch.read();
        check(lines.size()==2 && lines[1]==(decision?"0,0,0,0,0,1,2":"0,0,0,0,0,1,0"),
              "composition credit did not match controller mode");
    }
}
}

int main() {
    try {
        cumulative();
        memory();
        saleAndAlignment();
        independentController(false);
        independentController(true);
        compositionProbe();
        std::cout<<"Intent trace tests passed\n";
    } catch (const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
