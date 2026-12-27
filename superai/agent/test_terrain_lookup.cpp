#include "terrain_lookup.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>

using V = ra_arena::Value;
namespace {
void check(bool ok) { if(!ok) throw std::runtime_error("terrain index mismatch"); }
const V* scan(const V& view,int x,int y) {
    for (const auto& v:view["terrain"].array())
        if (v["x"].integer(-1)==x && v["y"].integer(-1)==y) return &v;
    return nullptr;
}
void verify() {
    auto a=ra_arena::detail::parser(R"({"terrain":[{"x":3,"y":5},{"x":3,"y":5},{"x":6,"y":2},{"x":4,"y":400},{"x":511,"y":511}],"exploredTerrain":[{"x":1,"y":5,"cells":"0fggg5"},{"x":2,"y":10,"cells":"fa"},{"x":5,"y":10,"cells":"ggg"}]})").run();
    auto b=ra_arena::detail::parser(R"({"terrain":[{"x":5,"y":0},{"x":3,"y":5}]})").run();
    TerrainLookup first(a), second(b);
    for(int i=0;i<5;++i) {
        check(first.sample(511,511)==scan(a,511,511));
        check(first.sample(3,5)==scan(a,3,5));
        check(first.sample(6,2)==scan(a,6,2));
        check(first.sample(2,2)==nullptr);
        check(second.sample(3,5)==scan(b,3,5));
        check(!second.sample(6,2));
    }
    for(int y=-1;y<=12;++y) for(int x=-1;x<=10;++x) {
        auto modern=first.explored(x,y), sdk=ra_arena::explored_cell_at(a,x,y);
        check(modern.visible==sdk.visible && modern.kind==sdk.kind);
    }
}
void bench(int count) {
    std::string json=R"({"terrain":[)";
    for(int i=0;i<1024;++i){
        if(i) json+=',';
        json+="{\"x\":"+std::to_string(i%32)+",\"y\":"+std::to_string(i/32)+"}";
    }
    auto view=ra_arena::detail::parser(json+"]}").run();
    using Clock=std::chrono::steady_clock;
    int checks[2]={};
    std::cout<<"1024 tiles, "<<count<<" lookups per view";
    for(int path=0;path<2;++path){
        auto start=Clock::now();
        for(int q=0;q<512;++q){
            TerrainLookup index(view);
            for(int i=0;i<count;++i){
                int x=(i*11+q)%36,y=(q*37+i*157)%33;
                auto* v=path?index.sample(x,y):scan(view,x,y);
                if(v) checks[path]+=int((*v)["y"].integer())+1;
            }
        }
        auto ns=std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now()-start).count();
        std::cout<<(path?", indexed ":", scan ")<<ns/(1000.*512)<<" us/view";
    }
    std::cout<<'\n';
    check(checks[0] && checks[1]==checks[0]);
}
}
int main(){verify();bench(1);bench(8);bench(32);}
