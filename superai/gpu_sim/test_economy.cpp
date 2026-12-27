#include "economy.cuh"
#include <cstdio>
#include <cstdlib>

namespace {
using namespace warp;
void check(bool ok,const char* reason) {
    if (!ok) {std::fprintf(stderr,"economy failed: %s\n",reason); std::exit(1);}
}
Unit entity(int type,int x=30,int y=30) {
    return {type,stat(type).hp,x*CELL,y*CELL,0,0,-1,0};
}
void cadence() {
    check(stageFrames(0)==1 && stageFrames(107)==1 && stageFrames(108)==2 &&
          stageFrames(54*256)==255,"clamped cadence");
    // Native scheduler's 530-credit fixture and a non-divisible price.
    int paid=0;
    for (int i=0;i<54;++i) {
        check(stageCharge(530,10*lo(i,53),i)==(i<53 ? 10 : 0),"530-credit stages");
        const int charge=stageCharge(540,paid,i);
        check(charge==(i<43 ? 10 : i<53 ? 11 : 0),"540-credit stages");
        paid+=charge;
    }
    for (int build=1;build<=4;++build) {
        Side s{};
        s.u[0]=entity(NAWEAP);
        s.cash=10000;
        const int type=buildType(build);
        const int price=stat(type).cost;
        const int completion=FACTORY_STAGES*stageFrames(stat(type).build);
        for (int elapsed=0;elapsed<completion;elapsed+=DT) {
            advanceFactory(s,0,Action{elapsed ? 0 : build,0,0,0});
            check(s.cash>=0 && s.cash+s.spent==10000,"conservation");
            check(s.produced==int(elapsed+DT>=completion),"wrong completion time");
        }
        check(s.u[1].type==type && s.spent==price && !s.paid && s.order==EMPTY &&
              s.u[1].patch==-1,"product delivery");
    }
}
void factory() {
    World w{};
    auto& s=w.side[0];
    s.u[0]=entity(NAWEAP);
    for(int i=0;i<4;++i) economy(w,0,{2,0,0,0});
    check(s.stalled>0 && !s.progress && !s.paid && !s.spent && !s.cash,"unpaid production");
    s.cash=stat(HTNK).cost;
    for (int i=1;i<SLOTS;++i) s.u[i]=entity(E2);
    for (int i=0;i<120;++i) economy(w,0,{});
    check(s.progress==54 && !s.produced && !s.cash && s.paid==stat(HTNK).cost,
          "blocked exit or stalled retry");
    s.u[3].hp=0;
    economy(w,0,{});
    check(s.produced==1 && s.u[3].type==HTNK && !s.cash && !s.order,"free slot retry");
    s.cash=2000;
    for (int i=0;i<4;++i) economy(w,0,{1,0,0,0});
    int cash=s.cash;
    s.u[0].hp=0;
    economy(w,0,{1,0,0,0});
    check(cash<2000 && s.cash==cash && !s.order && !s.progress,"lost factory");
}
World mine(int bales,int gems) {
    World w{};
    w.side[0].u[0]=entity(NAREFN,30,30);
    w.side[0].u[1]=entity(HARV,33,31);
    w.ore[0]={33*CELL,31*CELL,bales,gems};
    return w;
}
void extraction() {
    World w=mine(40,1);
    auto& s=w.side[0];
    auto& truck=s.u[1];
    for (int i=1;i<=48;++i) {
        economy(w,0,{});
        check(truck.cargo==i*DT/BALE_FRAMES && truck.cargo+w.ore[0].ore==40 &&
              !s.cash,"cadence or spendable cargo");
    }
    s.u[0].hp=0;
    economy(w,0,{});
    check(truck.cargo==40 && !s.income,"lost refinery");
    s.u[0].hp=100;
    economy(w,0,{});
    check(!truck.cargo && s.cash==2000 && s.deliveries==1,"gem payment");
    for (int i=0;i<30;++i) economy(w,0,{});
    check(!truck.cargo && s.cash==2000 && s.deliveries==1,"dry field manufactured money");
    w.ore[1]={35*CELL,31*CELL,3,0};
    for (int i=0;i<24;++i) economy(w,0,{});
    check(s.deliveries==2 && s.income==2075 && s.cash==2075 && !w.ore[1].ore,
          "reroute or partial delivery");
    w=mine(1,0);
    s.u[2]=entity(HARV,33,31);
    for (int i=0;i<24;++i) economy(w,0,{});
    check(s.deliveries==1 && s.income==25 && !w.ore[0].ore,"duplicate extraction");
    w=mine(0,0);
    s.u[2]=entity(HARV,33,31);
    s.u[1].cargo=10;
    s.u[2].cargo=30;
    economy(w,0,{});
    check(s.deliveries==1 && s.income==250,"overlapping dumps");
    economy(w,0,{});
    check(s.deliveries==2 && s.income==1000,"waiting cargo stranded");
}
void routes() {
    World w=mine(40,0);
    auto& s=w.side[0];
    w.ore[0].x=38*CELL;
    w.ore[1]={26*CELL,31*CELL,40,1};
    auto choose=[&](int mode){return mineRoute(w,0,s.u[1],s.u[0],mode);};
    check(choose(0)==0 && choose(1)==1 && choose(2)==0,"route modes");
    w.side[1].u[0]=entity(MTNK,39,31);
    check(choose(2)==1,"unsafe field");
    w.side[1].u[0]=entity(MTNK,46,31);
    check(choose(2)==0,"out of sight contact");
    w.ore[0].ore=0;
    w.ore[1]={90*CELL,31*CELL,100,1};
    check(choose(0)==-1 && choose(1)==-1,"routed toward hidden minerals");
    s.u[2]=entity(E2,90,30);
    check(choose(0)==1,"failed to use surveyed minerals");
    s.u[1].patch=1;
    s.u[2].hp=0;
    w.ore[1].ore=0;
    economy(w,0,{});
    check(s.u[1].patch==1 && s.u[1].x>33*CELL,"depletion leaked through fog");
    s.u[2].hp=50;
    economy(w,0,{});
    check(s.u[1].patch==-1,"visible dry ore still targeted");
}
}
int main() {
    cadence();factory();extraction();routes();
    std::puts("Economy tests passed");
}
