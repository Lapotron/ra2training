#include "combat.cuh"
#include <cmath>
#include <cstdint>
#include <iostream>
#include <stdexcept>

namespace {
using namespace warp;
void check(bool ok,const char* why) {
    if (!ok) throw std::runtime_error(why);
}
Unit actor(int type,int x,int y=60) {
    return {type,stat(type).hp,x*CELL,y*CELL,0,0,0,0};
}
World scene() {
    World w{};
    w.side[0].homeX=25*CELL;
    w.side[1].homeX=95*CELL;
    for (int i=0;i<2;++i) {
        w.side[i].attackX=w.side[1-i].homeX;
        w.side[i].homeY=w.side[i].attackY=60*CELL;
    }
    return w;
}

// Independent implementation of the table root in native_x87.rs.
// Reconstruct the chopped significand, then truncate its square root.
int tableDistance(int dx,int dy) {
    std::uint64_t square=std::uint64_t(dx)*dx+std::uint64_t(dy)*dy;
    if (!square) return 0;
    int top=0;
    for(auto v=square;v>1;v>>=1) ++top;
    auto norm=top>=13 ? square>>(top-13) : square<<(13-top);
    double s=double(norm)/8192.0*(top%2 ? 2.0 : 1.0);
    int mantissa=int((std::sqrt(s)-1.0)*8388608.0);
    return int(std::ldexp(1.0+mantissa/8388608.0,top/2));
}
void rangeChecks() {
    check(reaches(-512,0,0,240*CELL,240*CELL),"always-in-range sentinel");
    check(!reaches(-1,0,0,0,0),"invalid range");
    check(!reaches(1472,0,0,240*CELL,240*CELL),"squared-distance overflow");
    for (int r:{0,1,127,128,255,512,1024,1280,1408,1472,12*CELL}) {
        for (int x=0;x<=r+2;++x) {
            int y=int(std::sqrt(double(hi(0,(r+1)*(r+1)-x*x))));
            for (int t=hi(0,y-2);t<=y+2;++t) {
                check(reaches(r,30,40,30+x,40+t)==(tableDistance(x,t)<=r),"table boundary");
            }
        }
    }
}
void damageChecks() {
    const int targets[]={E2,HARV,HTNK,NAREFN,NACNST};
    const int expected[][5]={
        {23,5,5,5,2},{22,90,90,58,53},{11,3,3,11,3},
        {16,65,65,42,38},{16,65,65,42,38},{25,100,100,100,69}
    };
    for (int type=HARV;type<=APOC;++type) for (int j=0;j<5;++j)
        check(hit(type,targets[j])==expected[type-HARV][j],"direct armor damage");
    check(hit(NAWEAP,HTNK)==0 && hit(APOC,EMPTY)==0,"invalid shot");
    World w=scene();
    Action a[2]{};
    auto& p=w.side[0]; auto& q=w.side[1];
    p.u[0]=actor(HTNK,60); q.u[0]=actor(MTNK,61);
    p.u[0].hp=1; q.u[0].hp=1;
    combat(w,a);
    check(!p.u[0].hp && !q.u[0].hp,"simultaneous mutual kill");
    check(p.kills==q.lost && p.lost==q.kills && p.kills==stat(MTNK).cost &&
          p.lost==stat(HTNK).cost,"kill accounting");
    combat(w,a);
    check(p.kills==stat(MTNK).cost && q.lost==p.kills,"double-counted death");
    w=scene();
    p.u[0]=actor(HTNK,60); p.u[1]=actor(HTNK,60);
    q.u[0]=actor(MTNK,62); q.u[1]=actor(MTNK,62);
    q.u[0].hp=90;
    combat(w,a);
    check(!q.u[0].hp && q.u[1].hp==stat(MTNK).hp-90,"wasted second shot");
}
void timingChecks() {
    World w=scene();
    Action a[2]{};
    auto& p=w.side[0]; auto& q=w.side[1];
    p.u[0]=actor(APOC,60); q.u[0]=actor(HTNK,61);
    p.u[0].cooldown=DT-1;
    combat(w,a);
    check(q.u[0].hp==stat(HTNK).hp-hit(APOC,HTNK),"early burst completion");
    check(p.u[0].timer==1 && p.u[0].cooldown>=2 && p.u[0].cooldown<=4,"burst interval");
    int left=p.u[0].cooldown;
    w.frame+=DT;
    combat(w,a);
    check(q.u[0].hp==stat(HTNK).hp-2*hit(APOC,HTNK) && !p.u[0].timer,"burst lost across step");
    check(p.u[0].cooldown>=left+stat(APOC).rof-DT &&
          p.u[0].cooldown<=left+stat(APOC).rof-DT+2,"full reload");
    left=p.u[0].cooldown;
    q.u[0]=actor(E2,62);
    combat(w,a);
    check(p.u[0].cooldown==left-DT && q.u[0].hp==stat(E2).hp,"retarget reset reload");
    w=scene();
    p.u[0]=actor(APOC,60); q.u[0]=actor(HTNK,62);
    combat(w,a);
    check(q.u[0].hp==stat(HTNK).hp-2*hit(APOC,HTNK),"two-projectile burst");
}
void tacticsChecks() {
    World w=scene();
    Action a[2]{};
    auto& p=w.side[0]; auto& q=w.side[1];
    p.u[0]=actor(HTNK,60);
    q.u[1]=actor(MTNK,62); q.u[2]=actor(HARV,63); q.u[3]=actor(NAWEAP,64);
    for(int objective=0;objective<3;++objective) {
        World trial=w;
        a[0].objective=objective;
        combat(trial,a);
        for(int j=1;j<=3;++j) {
            const Unit& e=trial.side[1].u[j];
            check((e.hp<q.u[j].hp)==(j==objective+1),"ignored objective");
        }
        check(trial.side[1].u[2].x==q.u[2].x && trial.side[1].u[2].y==q.u[2].y,
              "overwrote miner navigation");
    }
    w=scene();
    p.u[0]=actor(HTNK,40);
    q.u[0]=actor(MTNK,52);
    check(contacts(p,q)==1,"excluded contact at sight limit");
    ++q.u[0].x;
    check(!contacts(p,q),"read beyond sight limit");
    q.u[0]=actor(APOC,65,68);
    World hidden=w;
    hidden.side[1].u[0]=actor(E2,20,24);
    a[0].posture=1;
    combat(w,a); combat(hidden,a);
    check(p.u[0].x>40*CELL && p.u[0].x==hidden.side[0].u[0].x &&
          p.u[0].y==hidden.side[0].u[0].y && !p.u[0].cooldown,
          "hidden contact changed approach");
    a[0].posture=2;
    combat(w,a);
    check(p.u[0].x==40*CELL,"ignored withdrawal");
    p.u[0]=actor(HTNK,25);
    q.u[0]=actor(MTNK,35);
    a[0].posture=0;
    combat(w,a);
    check(p.u[0].x>25*CELL && !p.u[0].cooldown,"defender failed to intercept raid");
}
} // namespace

int main() {
    try {
        rangeChecks(); damageChecks(); timingChecks(); tacticsChecks();
        std::cout<<"GPU simulator combat CPU checks passed\n";
    } catch (const std::exception& e) {
        std::cerr<<e.what()<<'\n';
        return 1;
    }
}
