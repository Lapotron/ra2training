#pragma once
#include "core.cuh"
#include "economy.cuh"
#include "combat.cuh"

namespace warp {
constexpr int WIDTH=48;
constexpr int WORDS=341;
static_assert(sizeof(World)==WORDS*4 && sizeof(Action)==16,"World ABI");
struct Row { int data[WIDTH]; };

// A training-only potential. Shaping is based on our own capacity, deposits
// and adjudicated kills. Never feed the opponent's resources into the policy.
HD int potential(const Side& p) {
    int force=0,miners=0;
    for (const Unit& u:p.u) {
        if (!alive(u)) continue;
        if (u.type==HARV) ++miners;
        else if (fighter(u.type)) force+=stat(u.type).cost*u.hp/stat(u.type).hp;
    }
    return lo(8000,force)/35 + lo(4,miners)*26 + lo(p.income,12000)/80 +
           lo(p.kills,14000)/22 - lo(p.lost,14000)/42;
}
HD bool base(const Side& p) {
    for (const Unit& u:p.u) if (alive(u) && building(u.type)) return true;
    return false;
}
HD int frac(int n,int d) {return lo(2000,1000*n/hi(1,d));}

HD void observe(const World& w,int seat,Row& obs,int reward,unsigned visibility) {
    const Side& p=w.side[seat];
    int* f=obs.data;
    int mines=0,armor=0,men=0,cargo=0,armyHP=0,front=0,ref=0,fac=0,cy=0,count=0;
    int danger=0,near=0,enemyArmy=0,enemyMiners=0,structures=0,seen=0;
    int gap=hi(1,distance(p.homeX,p.homeY,p.attackX,p.attackY));
    for (const Unit& u:p.u) {
        if (!alive(u)) continue;
        ++count;
        if (u.type==HARV) {++mines;cargo+=u.cargo;}
        if (u.type==NAREFN) ref=u.hp;
        if (u.type==NAWEAP) fac=u.hp;
        if (u.type==NACNST) cy=u.hp;
        if (fighter(u.type)) {
            if (u.type==E2) ++men;
            else ++armor;
            armyHP+=1000*u.hp/stat(u.type).hp;
            int d=distance(u.x,u.y,p.attackX,p.attackY);
            front+=lo(1000,1000*hi(0,gap-d)/gap);
            near+=distance(u.x,u.y,p.homeX,p.homeY)<=12*CELL;
        }
    }
    for(int j=0;j<SLOTS;++j) if (visibility & (1u<<j)) {
        const Unit& e=w.side[1-seat].u[j];
        ++seen;
        enemyArmy+=fighter(e.type);
        enemyMiners+=e.type==HARV;
        structures+=building(e.type);
        danger+=fighter(e.type) && distance(p.homeX,p.homeY,e.x,e.y)<=18*CELL;
    }
    // Ore markers represent surveyed public deposits in this scenario. Totals
    // below are restricted to cells the player's units still cover.
    int ore=0,gems=0,closest=64;
    for (const auto& patch:w.ore) {
        if (patch.ore<=0) continue;
        int d=distance(p.homeX,p.homeY,patch.x,patch.y)/CELL;
        if (!covered(p,patch)) continue;
        ore+=patch.ore; gems+=patch.gems?patch.ore:0;
        closest=lo(closest,d);
    }
    f[0]=frac(w.frame,w.limit); f[1]=frac(p.cash,4000);
    f[2]=frac(mines,5); f[3]=frac(armor,8); f[4]=frac(men,6);
    f[5]=frac(cargo,160); f[6]=frac(p.progress,54);
    f[7]=frac(p.stalled,24); f[8]=frac(p.income,12000); f[9]=frac(p.spent,12000);
    f[10]=ref; f[11]=fac; f[12]=cy; f[13]=frac(gap,96*CELL);
    f[14]=armyHP/hi(1,armor+men); f[15]=front/hi(1,armor+men);
    f[16]=frac(near,6); f[17]=frac(enemyArmy,8); f[18]=frac(enemyMiners,4);
    f[19]=frac(structures,3); f[20]=frac(danger,6); f[21]=frac(seen,12);
    f[22]=frac(ore,800); f[23]=frac(gems,400); f[24]=frac(closest,32);
    f[25]=frac(p.kills,10000); f[26]=frac(p.lost,10000);
    f[27]=int((w.techMask>>seat)&1)*1000;
    f[28]=1000*(p.order==HARV); f[29]=1000*(p.order==E2);
    f[30]=1000*(p.order==HTNK); f[31]=1000*(p.order==APOC);
    bool train=w.result==0 && fac>0 && !p.order && count<SLOTS;
    f[32]=1; f[33]=train && ref>0; f[34]=train; f[35]=train; f[36]=train && f[27];
    f[37]=1; f[38]=f[39]=!w.result && armor+men>0;
    f[40]=1; f[41]=f[42]=f[38];
    f[43]=1; f[44]=f[45]=!w.result && mines && ref;
    f[46]=reward;
    f[47]=w.result;
}
HD Action legal(const World& w,int seat,Action a) {
    const Side& p=w.side[seat];
    bool factory=false,ref=false,army=false,miners=false,free=false;
    for(const auto& u:p.u) {
        if (!alive(u)) {free=true;continue;}
        factory|=u.type==NAWEAP;
        ref|=u.type==NAREFN;
        army|=fighter(u.type);
        miners|=u.type==HARV;
    }
    if (a.build<0 || a.build>4 || p.order || !free || !factory || (a.build==1 && !ref) ||
            (a.build==4 && !(w.techMask & (1<<seat)))) a.build=0;
    if (!army || a.posture<0 || a.posture>2) a.posture=0;
    if (!army || a.objective<0 || a.objective>2) a.objective=0;
    if (!miners || !ref || a.mining<0 || a.mining>2) a.mining=0;
    return a;
}
HD void advance(World& w,const Action* input,int ticks,Row* out) {
    int old0=potential(w.side[0]), old1=potential(w.side[1]);
    bool already=w.result!=0;
    if (!already && ticks) {
        Action a[2]={legal(w,0,input[0]),legal(w,1,input[1])};
        for(int i=0;i<ticks && !w.result;++i) {
            int first=(w.frame/DT + (w.seed&1))&1;
            economy(w,first,a[first]); economy(w,1-first,a[1-first]);
            // A single production command per decision, no accidental repeats.
            a[0].build=a[1].build=0;
            combat(w,a);
            w.frame+=DT;
            bool p=base(w.side[0]), q=base(w.side[1]);
            if (!p || !q) w.result=p?1:q?2:3;
            else if (w.frame>=w.limit) w.result=3;
        }
    }
    int r=already?0:w.result==1?2000:w.result==2?-2000:0;
    const unsigned visibility=pairContacts(w.side[0],w.side[1]);
    observe(w,0,out[0],r+potential(w.side[0])-old0,visibility&0xffff);
    observe(w,1,out[1],-r+potential(w.side[1])-old1,visibility>>16);
}
}
