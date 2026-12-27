#include "opening_student.hpp"
#include "model.hpp"
#include <iostream>

static bool choice(OpeningStudent& student,int cash,int power,int miners,bool legal=true,bool busy=false) {
    std::string units=R"({"type":"HTNK"},{"type":"HTNK"})";
    for(int i=0;i<miners;++i) units+=R"(,{"type":"HARV"})";
    std::string json=R"({"rally":[80,80],"economy":{"powerOutput":)"+std::to_string(power)+
        R"(,"powerDrain":100,"credits":)"+std::to_string(cash)+
        R"(},"buildings":[{"type":"NAWEAP","category":"building"}],"units":[)"+units+
        R"(],"production":[)"+(busy?"{}":"")+R"(],"actions":[)"+
        (legal?R"({"kind":"produce","type":"HARV"})":"")+"]}";
    auto v=ra_arena::detail::parser(json).run();
    return student.use(v,policy::Observation(v));
}

int main(int argc,char** argv) {
    OpeningStudent student;
    if(choice(student,2300,115,1) || choice(student,1699,115,2) || choice(student,1700,150,2) ||
       choice(student,1700,99,2) || choice(student,1700,115,2,false) || choice(student,1700,115,2,true,true) ||
       !choice(student,1700,115,2) || choice(student,1800,115,2)) return 1;
    OpeningStudent recovery;
    if(choice(recovery,1700,115,3) || choice(recovery,1700,115,2)) return 2;
    if(argc==4) {
        Model live,teacher;
        live.load(argv[1]); teacher.load(argv[2]); live.loadEconomy(argv[2]);
        policy::Input x{};
        for(int i=0;i<10;++i) {
            x[i]=.2f;
            auto a=live.forward(x.data());
            auto b=teacher.forward(x.data());
            live.readEconomy(a);
            for(int j=0;j<13;++j) if(std::abs(a[j]-b[j])>.00001f) return 3;
        }
        bool rejected=false;
        try {live.loadEconomy(argv[3]);} catch(const std::runtime_error&) {rejected=true;}
        if(!rejected) return 4;
    }
    std::cout<<"Single opening decision checks passed\n";
}
