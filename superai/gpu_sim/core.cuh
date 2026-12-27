#pragma once
// Fixed-width int32 arenas. One independent match per lane. All time in
// game frames, positions and ranges in leptons (256 per map cell).
#if defined(__CUDACC__)
#define HD __host__ __device__ inline
#else
#define HD inline
#endif

namespace warp {
constexpr int SLOTS=16, PATCHES=12, DT=16, CELL=256;
enum Type { EMPTY, HARV, HTNK, E2, MTNK, LTNK, APOC, NAREFN, NAWEAP, NACNST, TYPES };
struct Unit {
    int type, hp, x, y;
    int cooldown, cargo, patch, timer;
};
struct Patch { int x,y,ore,gems; };
struct Side {
    int cash, order, progress, timer, paid, income, spent, kills;
    int homeX, homeY, attackX, attackY, stalled, deliveries, lost, produced;
    Unit u[SLOTS];
};
struct World { int frame, result, seed, limit; Side side[2]; Patch ore[PATCHES]; int techMask; };
struct Action {
    int build;     // 0 hold, 1 HARV, 2 HTNK, 3 E2, 4 APOC (if enabled)
    int posture;   // 0 defend, 1 push, 2 withdraw
    int objective; // 0 army, 1 economy, 2 production
    int mining;    // 0 shortest route, 1 value, 2 safety
};
struct Stat {
    int hp,cost,build,speed,range,damage,rof,armor,warhead;
};
HD int lo(int a, int b) {return a<b?a:b;}
HD int hi(int a, int b) {return a>b?a:b;}
HD int clampi(int x,int low,int high) {return hi(low,lo(high,x));}
HD bool alive(const Unit& u) {return u.type!=EMPTY && u.hp>0;}
HD bool building(int type) {return type>=NAREFN;}
HD bool fighter(int type) {return type>=HTNK && type<=APOC;}
// Distances in leptons. Playable coordinates are clamped to [0, 240*256].
// Use a wider intermediate for squared distances across large arenas.
HD long long dist2(int x,int y,int a,int b) {
    long long dx=x-a, dy=y-b;
    return dx*dx+dy*dy;
}
// Each component squared fits uint32 for the 240-cell world. Their sum
// can overflow, so check the y component against the remaining radius.
HD bool inSight(int a,int b,int x,int y) {
    constexpr unsigned range=12*CELL*12*CELL;
    unsigned dx=x-a, dy=y-b;
    unsigned xx=dx*dx;
    return (xx<=range)&(dy*dy<=range-xx);
}
HD int distance(int x,int y,int a,int b) {
    int dx=hi(x-a,a-x),dy=hi(y-b,b-y);
    return hi(dx,dy)+(lo(dx,dy)*3)/8;
}
HD void travel(Unit& u,int x,int y,int step) {
    int d=distance(u.x,u.y,x,y);
    if (d<=step) {u.x=x;u.y=y;return;}
    u.x+=(x-u.x)*step/d;
    u.y+=(y-u.y)*step/d;
}
// Generated constants use the same interface on host and device.
#include "rules.cuh"
}
