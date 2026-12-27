// Offline synthetic public observations for the local micro teacher.
// Build with the same Arena SDK as the actor. No engine or model required.
//   micro_scenarios.exe <new-output-directory> [layout-count]
// Split on cases.csv group, keeping every counterexample with its layout.
#include "strategy.hpp"
#include <charconv>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <random>
#include <stdexcept>

namespace {
namespace fs=std::filesystem;
using S=std::string;
using std::to_string;

struct Layout {
    int id,x,y,dx,dy,range,hp,credits;
    bool swap;
    explicit Layout(int variant):id(variant) {
        std::minstd_rand rng(30703u+unsigned(variant)*2221u);
        x=62+int(rng()%70);
        y=62+int(rng()%70);
        dx=rng()%2?1:-1;
        dy=rng()%2?1:-1;
        swap=rng()%2!=0;
        range=2+int(rng()%3);
        hp=45+5*int(rng()%12);
        credits=250+int(rng()%3650);
    }
    S cell(int u,int v) const {
        if(swap) std::swap(u,v);
        return R"("x":)"+to_string(x+dx*u)+R"(,"y":)"+to_string(y+dy*v);
    }
};

void append(S& list,const S& value) {
    if(!list.empty()) list+=',';
    list+=value;
}

struct Scene {
    const Layout& map;
    S units,buildings,enemies,actions,terrain;
    int serial=0;
    explicit Scene(const Layout& layout):map(layout) {
        own("yard","NACNST","building",-5,0);
        own("factory","NAWEAP","building",-3,-4);
        own("ref","NAREFN","building",-7,4);
    }
    S object(S id,S type,S cat,int u,int v,int hp,S extra) const {
        return R"({"id":")"+id+R"(","type":")"+type+R"(","category":")"+cat+
               R"(",)"+map.cell(u,v)+R"(,"health":)"+to_string(hp)+extra+"}";
    }
    void own(S id,S type,S cat,int u,int v,int hp=100,S extra="") {
        if(cat=="building") extra+=R"(,"online":true)";
        else extra+=R"(,"capabilities":["stop","march","attack_march"])";
        append(cat=="building"?buildings:units,object(id,type,cat,u,v,hp,extra));
    }
    void mobile(S id,S type,int u,int v,int hp=100,S extra="") {
        S cat=type=="DOG" || type=="E2" || type=="FLAKT"?"infantry":"vehicle";
        own(id,type,cat,u,v,hp,extra);
    }
    void foe(S id,S type,int u,int v,int hp=100) {
        S cat=type=="MGTK" || type=="DRON" || type=="MTNK"?"vehicle":"infantry";
        append(enemies,object(id,type,cat,u,v,hp,""));
    }
    void offer(S kind,S actor,S target,int u,int v) {
        S id="a"+to_string(++serial);
        S to=target.empty()?"":R"(,"target":")"+target+"\"";
        append(actions,R"({"kind":")"+kind+R"(","unit":")"+actor+R"(","id":")"+id+
                       R"(",)"+map.cell(u,v)+to+"}");
        if(target.empty()) append(terrain,"{"+map.cell(u,v)+R"(,"kind":0})");
    }
    S json(int tick) const {
        return R"({"tick":)"+to_string(tick)+R"(,"frame":)"+to_string(16*tick)+
            R"(,"maxOrdersPerStep":128,"rally":[100,100],"economy":{"credits":)"+to_string(map.credits)+
            R"(,"powerOutput":400,"powerDrain":240},"players":[{"own":true,"country":"Arabs"}],)"+
            R"("buildings":[)"+buildings+R"(],"units":[)"+units+R"(],"enemies":[)"+enemies+
            R"(],"terrain":[)"+terrain+R"(],"exploredTerrain":[],"actions":[)"+actions+
            R"(],"production":[],"orderResults":[]})";
    }
};

struct Writer {
    Strategy::MicroLog log;
    std::ofstream cases;
    int rows=0;
    int lastGroup=-1, variant=0;
    explicit Writer(const fs::path& directory) {
        log.open((directory/"micro.dat").string());
        cases.exceptions(std::ios::failbit|std::ios::badbit);
        cases.open(directory/"cases.csv",std::ios::binary);
        cases<<"row,frame,group,variant,scenario\n";
    }
    void emit(const Scene& scene,const S& name) {
        // Independent snapshots. The synthetic frame is an alignment token.
        // Only the existing controller and its own log decide the labels.
        const int tick=rows*16;
        const auto data=scene.json(tick);
        auto view=ra_arena::detail::parser(data).run();
        Strategy brain;
        brain.opening="R604";
        brain.squads=brain.contactGuard=brain.minerGuard=brain.moneyPolicy=true;
        brain.decisionPolicy=brain.battlePolicy=brain.dronePolicy=brain.interceptPolicy=true;
        ra_arena::MatchCache cache;
        (void)brain.act(view,cache,{0,0,0,1},&log);
        log.commit(false);
        if(lastGroup!=scene.map.id) {lastGroup=scene.map.id;variant=0;}
        cases<<rows<<','<<16*tick<<','<<scene.map.id<<','<<variant++<<','<<name<<'\n';
        ++rows;
    }
};

const S ready=R"(,"weaponReady":true)";
const S infected=R"(,"parasite":true)";
const S empty=R"(,"ammo":0,"maxAmmo":4,"reloading":true,"weaponReady":false)";
const S aimed=R"(,"target":"e1","targetInRange":true,"canFireAtTarget":true,"mission":"Attack")";

void contacts(Writer& w,const Layout& m) {
    // Identical contacts with and without an offered object shot, a gun
    // already firing, a distant gun, or a nearby incompatible unit.
    for(S type:{"SPY","MGTK","DRON","ENGINEER","YURI"}) {
        bool armor=type=="MGTK" || type=="DRON";
        S gun=armor?"HTNK":m.id%2?"DOG":"E2";
        S code=type;
        if(type=="YURI" && m.id%2) code="YURIPR";
        if(type=="ENGINEER") code=m.id%3==0?"ENGINEER":m.id%3==1?"SENGINEER":"YENGINEER";
        for(S mode:{"offered","missing","locked","far","incompatible","alternative"}) {
            Scene s(m);
            int distance=mode=="far"?11:m.range;
            S actor=mode=="incompatible"?(armor?"DOG":"FV"):gun;
            s.mobile("g",actor,distance,0,m.hp,mode=="locked"?aimed:ready);
            if(type=="YURI") s.mobile("asset","HTNK",-1,2,m.hp);
            if(type=="DRON") s.mobile("asset","HARV",0,3,m.hp,R"(,"moving":true)");
            s.foe("e1",code,0,0,5+5*(m.id%20));
            if(mode!="missing") s.offer("attack","g","e1",0,0);
            if(mode=="alternative") {
                s.mobile("other",armor?"HTK":"DOG",1,-1,100,ready);
                s.offer("attack","other","e1",0,0);
            }
            w.emit(s,type+"_"+mode);
        }
    }
    for(S code:{"MGTK","SPY"}) {
        for(S mode:{"object","cell","occupied"}) {
            Scene s(m);
            s.mobile("g",code=="MGTK"?"HTNK":"DOG",m.range,1,m.hp,ready);
            s.foe("e1",code,0,0,m.hp);
            if(mode=="occupied") s.mobile("friend","E2",0,0);
            s.offer("force_attack","g",mode=="cell"?"":"e1",0,0);
            w.emit(s,code+"_force_"+mode);
        }
    }
    for(S mode:{"empty","full"}) {
        Scene s(m);
        s.mobile("g","HTNK",m.range,0,m.hp,mode=="empty"?empty:ready);
        s.foe("e1","DRON",0,0,m.hp);
        s.offer("attack","g","e1",0,0);
        w.emit(s,"DRON_ammo_"+mode);
    }
}

void infectedColumn(Writer& w,const Layout& m) {
    const int critical=m.id%2?5:10;
    const int range=m.range+1;
    for(S mode:{"isolated","healthy","cured","loaded","passenger_guard","missing","cell","empty","far",
                "neighbour","move","repair","repair_missing","moving","durable"}) {
        Scene s(m);
        int hp=mode=="healthy"?100:mode=="durable"?m.hp:critical;
        S state=mode=="cured"?R"(,"parasite":false)":infected;
        if(mode=="loaded") state+=R"(,"passengers":["rider"],"occupants":1,"capacity":5,"passengerSizeUsed":1)";
        // Adversarial input for the safety interlock, even if a mod gives
        // line tanks passenger seats. Never authorize this friendly shot.
        if(mode=="passenger_guard") state+=R"(,"passengers":["rider"],"occupants":1,"capacity":1,"passengerSizeUsed":1)";
        if(mode=="moving") state+=R"(,"moving":true)";
        s.mobile("host",mode=="loaded"?"HTK":"HTNK",8,0,hp,state);
        s.mobile("g","HTNK",8+(mode=="far"?9:range),0,m.hp,mode=="empty"?empty:ready);
        if(mode!="missing") s.offer("force_attack","g",mode=="cell"?"":"host",8,0);
        if(mode=="move" || mode=="neighbour" || mode=="moving") s.mobile("friend","HTNK",8,-1);
        if(mode=="move") s.offer("move","host","",8,2);
        if(mode=="repair" || mode=="repair_missing") {
            s.mobile("ifv","FV",8,4,100,R"(,"mode":"repair","passengers":["engineer"],"occupants":1)");
            if(mode=="repair") s.offer("repair_vehicle","ifv","host",8,0);
        }
        w.emit(s,"parasite_"+mode);
    }
}

void mixed(Writer& w,const Layout& m) {
    // The learned reordering can only run when the same gun has both
    // options. Vary the range independently to expose both priorities.
    for(S a:{"DRON","MGTK","SPY"}) for(S b:{"MGTK","ENGINEER","YURI"}) {
        if(a==b || (a=="SPY" && b=="MGTK")) continue;
        for(int far=0;far<3;++far) {
            Scene s(m);
            s.mobile("g",a=="DRON" && b=="MGTK"?"HTNK":"E2",0,0,m.hp,ready);
            s.mobile("asset","HTNK",-1,2,m.hp,ready);
            int first=far==1?10:m.range;
            int second=far==2?10:m.range;
            s.foe("e1",a,first,0,m.hp);
            s.foe("e2",b,0,second,105-m.hp);
            s.offer("attack","g","e1",first,0);
            s.offer("attack","g","e2",0,second);
            w.emit(s,a+"_"+b+"_one_gun_"+to_string(far));
        }
    }
    Scene a(m);
    a.mobile("g","DOG",m.range,0,m.hp,ready);
    a.foe("e1","SPY",0,0);
    a.foe("e2","ENGINEER",0,1);
    a.offer("attack","g","e1",0,0);
    a.offer("attack","g","e2",0,1);
    w.emit(a,"spy_engineer_one_dog");
    Scene b(m);
    b.mobile("g","HTNK",m.range,0,m.hp,ready);
    b.mobile("h","DOG",-1,2,100,ready);
    b.foe("e1","DRON",0,0);
    b.foe("e2","YURI",0,2);
    b.offer("attack","g","e1",0,0);
    b.offer("attack","h","e2",0,2);
    w.emit(b,"drone_psychic_two_guns");
    Scene c(m);
    c.mobile("g","HTNK",m.range,0,m.hp,ready);
    c.foe("e1","MTNK",0,0,10);
    c.offer("attack","g","e1",0,0);
    w.emit(c,"wounded_ordinary_enemy");
    Scene d(m);
    d.mobile("g","HTNK",m.range,0,m.hp,ready);
    w.emit(d,"quiet");
}

void audit(const fs::path& file,int rows) {
    std::ifstream stream(file,std::ios::binary);
    char signature[8];
    if(!stream.read(signature,sizeof(signature)) || std::string_view(signature,8)!="RA2MIT01")
        throw std::runtime_error("Unexpected teacher header");
    std::array<int,7> exposed{},positives{};
    for(int i=0;i<rows;++i) {
        float record[63];
        if(!stream.read(reinterpret_cast<char*>(record),sizeof(record)) || record[0]!=float(i*256))
            throw std::runtime_error("Misaligned teacher frame");
        for(int k=1;k<63;++k) if(!(record[k]>=0 && record[k]<=1))
            throw std::runtime_error("Invalid teacher features");
        for(int h=0;h<7;++h) {
            float seen=record[49+h],issued=record[56+h];
            if((seen!=0 && seen!=1) || (issued!=0 && issued!=1) || issued>seen)
                throw std::runtime_error("Invalid teacher labels");
            exposed[h]+=int(seen);
            positives[h]+=int(issued);
        }
    }
    if(stream.peek()!=std::char_traits<char>::eof()) throw std::runtime_error("Unexpected trailing teacher record");
    std::cout<<"Issued/observed";
    for(int h=0;h<7;++h) {
        if(!positives[h] || positives[h]>=exposed[h])
            throw std::runtime_error("Teacher needs positive and negative observations per head");
        std::cout<<" "<<positives[h]<<"/"<<exposed[h];
    }
    std::cout<<'\n';
}
}

int main(int argc,char** argv) {
    try {
        if(argc<2 || argc>3) throw std::runtime_error("Expected a new output directory and optional layout count");
        int count=96;
        if(argc==3) {
            std::string_view text=argv[2];
            auto end=text.data()+text.size();
            auto parsed=std::from_chars(text.data(),end,count);
            if(parsed.ec!=std::errc{} || parsed.ptr!=end || count<1 || count>4096)
                throw std::runtime_error("Layout count must be between 1 and 4096");
        }
        fs::path directory=argv[1];
        if(!fs::create_directories(directory)) throw std::runtime_error("Output directory must be new");
        int rows=0;
        {
            Writer writer(directory);
            for(int i=0;i<count;++i) {
                Layout m(i);
                contacts(writer,m);
                infectedColumn(writer,m);
                mixed(writer,m);
            }
            rows=writer.rows;
        }
        audit(directory/"micro.dat",rows);
        std::cout<<rows<<" synthetic callbacks in "<<count<<" independent layouts\n";
    } catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
}
