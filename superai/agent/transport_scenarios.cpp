// Synthetic, public observation sequences for the transport teacher.
// Build with the actor SDK. No simulator, match slots or weights required.
//   transport_scenarios.exe <new-output-directory> [layout-count]
// Keep each group together when splitting. Variants restart the controller.
#include "strategy.hpp"
#include <bit>
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
using S=std::string;
using std::to_string;
namespace fs=std::filesystem;
static_assert(sizeof(float)==4 && std::endian::native==std::endian::little);

struct Layout {
    int id,x,y,dx,dy,range,hp,escortHp,pickup,escortRange,speed,start,credits;
    bool swap;
    S escort,building;
    explicit Layout(int group):id(group) {
        std::minstd_rand rng(131071u+unsigned(group)*3137u);
        x=70+int(rng()%64); y=70+int(rng()%64);
        dx=rng()%2?1:-1; dy=rng()%2?1:-1; swap=rng()%2!=0;
        range=15+int(rng()%29); hp=70+int(rng()%31);
        escortHp=78+int(rng()%23);
        pickup=1+int(rng()%4); escortRange=1+int(rng()%4);
        speed=3+int(rng()%2); start=220+int(rng()%880);
        credits=1600+int(rng()%4500);
        escort=rng()%2?"E2":"FLAKT";
        building=rng()%2?"NACNST":"GAWEAP";
    }
    S cell(int u,int v) const {
        if(swap) std::swap(u,v);
        return R"("x":)"+to_string(x+dx*u)+R"(,"y":)"+to_string(y+dy*v);
    }
};

struct Writer {
    std::ofstream records,cases;
    std::array<int,6> counts{};
    int rows=0;
    explicit Writer(const fs::path& dir) {
        for(auto* stream:{&records,&cases}) stream->exceptions(std::ios::badbit|std::ios::failbit);
        records.open(dir/"transport.dat",std::ios::binary);
        records.write("RA2TRN01",8);
        cases.open(dir/"cases.csv");
        cases<<"row,frame,group,variant,scenario\n";
    }
    void emit(int tick,int group,int variant,const S& name,const Strategy::TransportTick& t) {
        if(!t.exposed) return;
        std::array<float,34> row{};
        row[0]=float(tick*16);
        std::copy(t.x.begin(),t.x.end(),row.begin()+1);
        row.back()=float(t.action);
        for(float value:row) if(!std::isfinite(value)) throw std::runtime_error("Nonfinite transport row");
        ++counts.at(t.action);
        records.write(reinterpret_cast<const char*>(row.data()),sizeof(row));
        cases<<rows++<<','<<tick*16<<','<<group<<','<<variant<<','<<name<<'\n';
    }
    void finish(const fs::path& dir) {
        records.close(); cases.close();
        if(fs::file_size(dir/"transport.dat")!=8+std::uintmax_t(rows)*136)
            throw std::runtime_error("Malformed transport data");
        std::cout<<rows<<" synthetic decisions. Wait, engineer, escort, drive, unload, capture";
        for(int n:counts) {
            if(n<=0) throw std::runtime_error("Incomplete teacher action coverage");
            std::cout<<" "<<n;
        }
        std::cout<<'\n';
    }
};

void append(S& list,const S& value) {
    if(!list.empty()) list+=',';
    list+=value;
}

// Only an order issued by the real controller changes the phase. The
// fixture can delay its public effect or withdraw an offer at the next step.
struct Trip {
    const Layout& map;
    S name;
    int variant,tick,truck=0,cargo=0;
    bool moving=false,dropped=false,hadEscort=false;
    Strategy brain;
    ra_arena::MatchCache cache;
    std::array<S,6> ids{};
    Trip(const Layout& m,S scenario,int index,const Strategy& initial)
        :map(m),name(scenario),variant(index),tick(m.start),brain(initial) {
        brain.opening="R604";
        brain.squads=brain.contactGuard=brain.minerGuard=brain.moneyPolicy=true;
        brain.decisionPolicy=brain.battlePolicy=brain.dronePolicy=brain.interceptPolicy=true;
        brain.transportPolicy=true;
    }
    [[noreturn]] void fail(const S& why) const {
        throw std::runtime_error("Layout "+to_string(map.id)+" "+name+" tick "+to_string(tick)+
            " cargo "+to_string(cargo)+" distance "+to_string(map.range-truck)+" "+why);
    }
    S object(S id,S type,S cat,int u,int v,int health=100,S extra="") const {
        return R"({"id":")"+id+R"(","type":")"+type+R"(","category":")"+cat+
               R"(",)"+map.cell(u,v)+R"(,"health":)"+to_string(health)+extra+"}";
    }
    S view() {
        S units,buildings,enemies,actions,terrain;
        const int goal=map.range,drop=goal-3;
        const bool lost=(name=="lost_target" && cargo>0) || name=="no_target";
        const bool stale=name=="unknown_load";
        const bool driveDisabled=name=="no_drive";
        const bool capabilityOnly=name=="request_board";
        const bool escort=name!="solo" && cargo<2;
        const bool engineer=(cargo==0 || name=="wrong_rider") && name!="missing_engineer" && !stale;
        const S target="e"+to_string(tick);
        const int onboard=stale?1:cargo;
        const S passenger=stale || (cargo==1 && name=="wrong_rider")?R"("u9")":
            cargo==1?R"("u1")":cargo==2?(map.id%2?R"("u2","u1")":R"("u1","u2")"):"";
        S manifest=R"(,"capacity":)"+to_string(name=="no_room"?0:5)+R"(,"occupants":)"+to_string(onboard);
        if(name!="unknown_manifest")
            manifest+=R"(,"passengers":[)"+(name=="bad_manifest"?R"("u9")":passenger)+"]";
        if(name=="parasite" || (name=="infected_enroute" && truck>0)) manifest+=R"(,"parasite":true)";
        if(moving) manifest+=R"(,"moving":true,"mission":"Move")";
        if(!driveDisabled && name!="move_offer") manifest+=R"(,"capabilities":["stop","march"])";
        const bool ambiguous=name=="two_carriers" && cargo==1;
        append(units,object("u0","HTK","vehicle",ambiguous?1:truck,0,name=="damaged"?42:map.hp,manifest));
        if(ambiguous) append(units,object("u8","HTK","vehicle",-1,0,100,
            R"(,"capacity":5,"occupants":0,"passengers":[],"capabilities":["march"])"));
        if(name=="wrong_rider" && cargo==0) append(units,object("u9","SHK","infantry",-2,1));
        if(engineer) {
            S flags=name=="no_board"?"":R"(,"capabilities":["board"])";
            if(name=="slow_board" && tick>map.start) flags+=R"(,"moving":true,"mission":"Enter")";
            int offset=name=="distant_engineer"?8:map.pickup;
            append(units,object("u1","SENGINEER","infantry",dropped?truck+1:0,dropped?0:offset,
                name=="fragile_engineer"?30:100,flags));
        }
        if(escort) append(units,object("u2",map.escort,"infantry",hadEscort?truck:0,hadEscort?-1:-map.escortRange,
            map.escortHp,name=="no_escort_board"?"":R"(,"capabilities":["board"])"));
        append(buildings,object("b0","NACNST","building",-6,0));
        append(buildings,object("b1","NAWEAP","building",-3,-5));
        append(buildings,object("b2","NAREFN","building",-7,5));
        if(!lost) {
            append(units,object("u3","DOG","infantry",goal,-4));
            append(enemies,object(target,map.building,"building",goal,0));
        }
        if(name=="unsafe_pickup") append(enemies,object("e1","MTNK","vehicle",3,-1));
        if(name=="unsafe_drop" || (name=="ambush" && truck>0))
            append(enemies,object("e2","MTNK","vehicle",goal-2,-2));
        if(name=="unsafe_route") {
            append(units,object("u4","DOG","infantry",goal/2,-3));
            append(enemies,object("e3","MTNK","vehicle",goal/2,1));
        }
        for(int u=0;u<=goal;++u)
            append(terrain,"{"+map.cell(u,0)+R"(,"cells":")"+(std::abs(u-truck)<=5 || (!lost && goal-u<=4)?"g":"0")+R"("})");

        ids.fill({});
        auto offer=[&](int index,S kind,S actor,S to,int u) {
            ids[index]="a"+to_string(tick)+"_"+to_string(index);
            S extra=to.empty()?"":R"(,"target":")"+to+"\"";
            if(index!=4) extra+=","+map.cell(u,0);
            append(actions,R"({"id":")"+ids[index]+R"(","kind":")"+kind+R"(","unit":")"+actor+"\""+extra+"}");
        };
        if(!dropped && !capabilityOnly && name!="no_room") {
            if(engineer && name!="no_board") offer(1,"board","u1","u0",truck);
            if(escort && name!="no_escort_board") offer(2,"board","u2","u0",truck);
        }
        if(name=="move_offer" && truck<drop) offer(3,"move","u0","",drop);
        if(onboard && name!="no_unload") offer(4,"unload","u0","",0);
        if(dropped && name!="no_capture") offer(5,"capture","u1",target,goal);
        return R"({"tick":)"+to_string(tick)+R"(,"frame":)"+to_string(tick*16)+
            R"(,"maxOrdersPerStep":128,"rally":[100,100],"economy":{"credits":)"+to_string(map.credits)+
            R"(,"powerOutput":400,"powerDrain":240},"players":[{"own":true,"country":"Arabs"}],)"+
            R"("buildings":[)"+buildings+R"(],"units":[)"+units+R"(],"enemies":[)"+enemies+
            R"(],"exploredTerrain":[)"+terrain+R"(],"actions":[)"+actions+R"(],"production":[],"orderResults":[]})";
    }
    int step(Writer& w) {
        const auto json=view();
        auto observation=ra_arena::detail::parser(json).run();
        const auto orders=brain.act(observation,cache,{0,0,0,1});
        const auto& t=brain.transport;
        if(t.action<0 || t.action>5 || !t.exposed) fail("invalid teacher activity");
        for(float x:t.x) if(!(x>=0 && x<=1)) fail("feature outside normalized range");
        if(t.action) {
            const auto& id=ids[t.action];
            bool matched=false;
            for(const auto& order:orders) {
                matched|=!id.empty() && order==id;
                if(t.action<=2) matched|=order==ra_arena::request::board(tick,"u"+to_string(t.action),"u0");
                if(t.action==3) matched|=order.starts_with("r:"+to_string(tick)+":march:u0:");
            }
            if(!matched) fail("teacher label lacks corresponding order "+to_string(t.action));
        }
        w.emit(tick,map.id,variant,name,t);
        return t.action;
    }
    void run(Writer& w) {
        const bool complete=name=="standard" || name=="request_board" || name=="move_offer" || name=="solo";
        const bool unsafeStart=name=="no_board" || name=="missing_engineer" || name=="unknown_load" ||
            name=="unknown_manifest" || name=="bad_manifest" || name=="no_room" || name=="damaged" ||
            name=="parasite" || name=="unsafe_pickup" || name=="unsafe_drop" || name=="unsafe_route" ||
            name=="no_drive" || name=="no_target" || name=="fragile_engineer" || name=="distant_engineer";
        for(int i=0;i<27;++i,++tick) {
            const int action=step(w);
            if(!i && action!=(unsafeStart?0:1)) fail("incorrect initiation safety decision");
            if(i && name=="slow_board" && action) fail("advanced without boarding confirmation");
            if(cargo>0 && (name=="wrong_rider" || name=="two_carriers")) {
                if(action) fail("acted on ambiguous passenger or carrier");
                return;
            }
            // These hazards may legitimately cause a return or emergency
            // drop. End the fixture before inventing the diversion's result.
            if((name=="lost_target" && cargo) ||
               (truck>0 && (name=="ambush" || name=="infected_enroute"))) return;
            if(action==1) {
                if(cargo || dropped) fail("late engineer boarding");
                if(name=="slow_board") {
                    if(i>=3) return;
                } else cargo=1;
            } else if(action==2) {
                if(cargo!=1 || dropped || name=="solo" || name=="no_escort_board") fail("unauthorized escort");
                cargo=2; hadEscort=true;
            } else if(action==3) {
                if(!cargo || dropped || name=="no_drive") fail("drive without authorization");
                moving=true;
            } else if(action==4) {
                if(!cargo || name=="no_unload") fail("unavailable unload");
                if(complete && map.range-truck>4) fail("premature drop");
                cargo=0; dropped=true; moving=false;
            } else if(action==5) {
                if(!dropped || name=="no_capture") fail("capture before drop");
                if(complete && name!="solo" && !hadEscort) fail("did not take available escort");
                return;
            } else if(!complete && !moving && name!="slow_board") return;
            if(moving) {
                truck=std::min(map.range-3,truck+map.speed);
                moving=truck<map.range-3;
            }
            if(name=="slow_board" && i>=3) return;
        }
        if(complete) fail("raid never reached capture");
    }
};
}

int main(int argc,char** argv) {
    try {
        if(argc<2 || argc>4) throw std::runtime_error("Expected output directory, optional layout count and optional trained model");
        int count=96;
        if(argc>=3) {
            std::string_view text=argv[2];
            auto end=text.data()+text.size();
            auto parsed=std::from_chars(text.data(),end,count);
            if(parsed.ec!=std::errc{} || parsed.ptr!=end || count<1 || count>4096)
                throw std::runtime_error("Layout count must be between 1 and 4096");
        }
        Strategy initial;
        if(argc==4) initial.loadTransport(argv[3]);
        fs::path dir=argv[1];
        if(!fs::create_directories(dir)) throw std::runtime_error("Output directory must be new");
        Writer w(dir);
        for(int n=0;n<count;++n) {
            Layout m(n);
            int variant=0;
            for(S name:{"standard","request_board","move_offer","solo","no_board","missing_engineer",
                    "unknown_load","unknown_manifest","bad_manifest","no_room","damaged","parasite",
                    "no_target","fragile_engineer","distant_engineer",
                    "unsafe_pickup","unsafe_drop","unsafe_route","slow_board","wrong_rider","two_carriers","lost_target",
                    "no_escort_board","no_drive","no_unload","infected_enroute","ambush","no_capture"})
                Trip(m,name,variant++,initial).run(w);
        }
        w.finish(dir);
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
