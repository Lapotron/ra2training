#pragma once
#include "core.cuh"

namespace warp {

// The integer cutoff for VERA's flat, direct maximum range. The distance
// helper keeps the top 14 bits of the squared distance, takes its table
// root, then truncates to whole leptons. The first rejected integer square
// is (range+1)^2 rounded UP to a bin in that same table. This moves the
// quantization out of the inner unit-vs-unit loop and needs no sqrt table.
HD int firstMiss(int range) {
    int threshold=(range+1)*(range+1);
#ifdef __CUDA_ARCH__
    // Shift by max(0, bit_length(threshold) - 14).
    int quantum=1<<hi(0,18-__clz(threshold));
#else
    int quantum=1;
    for(int v=threshold; v>=16384; v>>=1) quantum<<=1;
#endif
    return (threshold+quantum-1)&-quantum;
}
HD bool reaches(int range,int x,int y,int tx,int ty) {
    return range==-512 || (range>=0 && dist2(x,y,tx,ty)<firstMiss(range));
}

// Center hit on an ordinary ground target. No splash, shield or veteran
// stages. A burst is charged one admitted projectile at a time.
HD constexpr int hit(int attackerType,int targetType) {
    if (targetType<=EMPTY || targetType>=TYPES) return 0;
    Stat weapon=stat(attackerType);
    int percent=versus(weapon.warhead,stat(targetType).armor);
    int scaled=weapon.damage*percent;
    // For the stock rows in rules.cuh, VERA's truncated decimal verses
    // land just below the exact percentage for non-dyadic factors. At an
    // integer boundary that costs one HP (e.g. 90*60% gives 53).
    return (scaled-int(scaled>0 && percent%25!=0))/100;
}

// All current attacks have four distinct armor responses at most. Keep
// these as bytes derived from the native rule table for each shooter.
// Verify every pairing at compile time, including medium vs heavy armor.
HD constexpr unsigned packDamage(int gun) {
    return unsigned(hit(gun,E2)) | (unsigned(hit(gun,HTNK))<<8) |
           (unsigned(hit(gun,NAWEAP))<<16) | (unsigned(hit(gun,NACNST))<<24);
}
HD constexpr unsigned weaponPack(int type) {
    switch(type) {
        case HARV: return packDamage(HARV);
        case HTNK: return packDamage(HTNK);
        case E2: return packDamage(E2);
        case MTNK: return packDamage(MTNK);
        case LTNK: return packDamage(LTNK);
        case APOC: return packDamage(APOC);
        default:return 0;
    }
}
HD constexpr int packedHit(unsigned pack,int type) {
    constexpr unsigned armor=(1u<<(2*HARV)) | (1u<<(2*HTNK)) | (1u<<(2*MTNK)) |
        (1u<<(2*LTNK)) | (1u<<(2*APOC)) | (2u<<(2*NAREFN)) | (2u<<(2*NAWEAP)) | (3u<<(2*NACNST));
    return (pack >> (((armor>>(2*type))&3)*8))&255;
}
HD constexpr bool validDamagePacks() {
    for(int i=HARV;i<TYPES;++i)
        for(int j=HARV;j<TYPES;++j)
            if(packedHit(weaponPack(i),j)!=hit(i,j)) return false;
    return true;
}
static_assert(validDamagePacks(),"Rule change requires new packed damage layout");

HD int rearm(int base,int jitter) {return base+jitter;}

// A counter-based draw gives reproducible rollouts. The stock RNG stream
// is not available from a player observation.
HD int delayDraw(const World& w,int slot,int offset) {
    unsigned n=static_cast<unsigned>(w.seed)+0x9e3779b9u*static_cast<unsigned>(slot+1)
        +1664525u*static_cast<unsigned>(w.frame+offset);
    n^=n>>16; n*=0x85ebca6bu; n^=n>>13;
    return static_cast<int>(n%3u);
}

// A living ally shares a local observation. Nothing about an unseen enemy
// contributes to movement, targeting or the decision to pursue.
// Sight radius is identical in both directions. The low half of the
// result contains enemies seen by the left side, the high half vice versa.
static_assert(SLOTS==16,"Visibility requires 16 bits per side");
HD unsigned pairContacts(const Side& left,const Side& right) {
    unsigned seen=0;
    for(int i=0;i<SLOTS;++i) {
        const Unit& u=left.u[i];
        if(!alive(u)) continue;
        unsigned visible=0;
#ifdef __CUDA_ARCH__
        #pragma unroll
#endif
        for(int j=0;j<SLOTS;++j) {
            const Unit& t=right.u[j];
            visible|=unsigned(alive(t)&inSight(u.x,u.y,t.x,t.y))<<j;
        }
        seen|=visible | (unsigned(visible!=0)<<(16+i));
    }
    return seen;
}

HD unsigned contacts(const Side& us,const Side& them) {
    return pairContacts(us,them)&0xffffu;
}

HD int priority(int type,int objective) {
    if (objective==1 && (type==HARV || type==NAREFN)) return 220;
    if (objective==2 && (type==NACNST || type==NAWEAP)) return 220;
    return type==APOC ? 130 : fighter(type) ? 110 : type==NAWEAP ? 75 :
           type==NACNST ? 70 : type==HARV ? 65 : 50;
}

HD unsigned destination(int x,int y) {
    return static_cast<unsigned>(clampi(x,0,240*CELL)) |
          (static_cast<unsigned>(clampi(y,0,240*CELL))<<16);
}

HD void combat(World& w,const Action* actions) {
    // Buffer decisions for simultaneous resolution. Fire and visibility
    // always read both armies' positions at the beginning of combat.
    constexpr unsigned hold=~0u;
    unsigned goal[2*SLOTS];
    int pending[2*SLOTS]={};
    const unsigned visibility=pairContacts(w.side[0],w.side[1]);
    for(int team=0;team<2;++team) {
        Side& us=w.side[team];
        const Side& foe=w.side[1-team];
        const Action a=actions[team];
        const unsigned seen=(visibility>>(team*16)) & 0xffffu;
        int* incoming=pending+(1-team)*SLOTS;
        // Compact visible targets in original slot order. All shooters
        // share the same objective and eligibility to defend this side.
        struct Candidate { int x,y,hp; unsigned tag; };
        Candidate contact[SLOTS];
        int count=0;
#ifdef __CUDA_ARCH__
        for(unsigned bits=seen;bits;bits&=bits-1) {
            int j=__ffs(bits)-1;
#else
        for(int j=0;j<SLOTS;++j) {
            if(!(seen & (1u<<j)))continue;
#endif
            const Unit& t=foe.u[j];
            const bool chase=a.posture==1 || (a.posture==0 && dist2(us.homeX,us.homeY,t.x,t.y)<=18*18*CELL*CELL);
            // Low 12 bits hold priority, bit 12 allows pursuit. Higher
            // fields identify the armor type and the original unit slot.
            unsigned tag=priority(t.type,a.objective)|(int(chase)<<12)|(t.type<<16)|(j<<20);
            contact[count++]={t.x,t.y,t.hp,tag};
        }
        for(int i=0;i<SLOTS;++i) {
            unsigned& move=goal[team*SLOTS+i];
            move=hold;
            Unit& u=us.u[i];
            if (!alive(u) || (!fighter(u.type) && u.type!=HARV)) continue;
            const Stat gun=stat(u.type);
            const unsigned pack=weaponPack(u.type);
            const bool truck=u.type==HARV;
            const bool withdraw=a.posture==2;
            const bool push=a.posture==1;
            int target=-1,best=-1000000;
            bool reachable=false;
            if (count) {
                const unsigned range=firstMiss(gun.range)-1;
#ifdef __CUDA_ARCH__
                #pragma unroll 2
#endif
                for(int j=0;j<count;++j) {
                    const Candidate& t=contact[j];
                    unsigned dx=u.x-t.x,dy=u.y-t.y;
                    unsigned xx=dx*dx;
                    bool close=(xx<=range)&(dy*dy<=range-xx);
                    int impact=packedHit(pack,(t.tag>>16)&15);
                    int value=(close?4096:0)+int(t.tag&4095)
                        -distance(u.x,u.y,t.x,t.y)/32 + (t.hp<=impact?80:0);
                    bool eligible=(t.hp>0) & (impact>0) & (close | (!truck & ((t.tag&4096)!=0)));
                    if (eligible & (value>best)) {best=value; target=j;}
                }
            }

            // Remaining frames to the next shot belong to the firer.
            // Changing the target never resets a running reload.
            int time=u.cooldown;
            // The maximum map distance is 84,480 leptons. A target in
            // range always outranks every target outside it by over 1,000.
            reachable=best>1000;
            if (reachable) {
                Candidate& t=contact[target];
                int amount=packedHit(pack,(t.tag>>16)&15);
                const bool fired=time<DT;
                const int old=t.hp;
                // The shortest normal ROF exceeds DT. Only an Apocalypse
                // opening burst can fit two launches inside one interval.
                for(int n=0;n<2 && time<DT && t.hp>0;++n) {
                    t.hp-=amount;
                    int jitter=delayDraw(w,team*SLOTS+i,time);
                    bool first=u.type==APOC && u.timer==0;
                    if (u.type==APOC) u.timer=first?1:0;
                    time+=rearm(first?3:gun.rof,jitter);
                }
                if(fired) {
                    int& reserved=incoming[t.tag>>20];
                    if(!reserved) t.tag+=70;
                    reserved+=old-t.hp;
                }
            }
            u.cooldown=hi(0,time-DT);
            if (truck) continue;  // Harvest and dock own miner navigation.
            if (withdraw) {
                move=destination(us.homeX,us.homeY);
            } else if (!reachable) {
                if (target>=0) {
                    const Candidate& t=contact[target];
                    move=destination(t.x,t.y);
                } else if (push) {
                    move=destination(us.attackX,us.attackY);
                } else if (dist2(u.x,u.y,us.homeX,us.homeY)>6*6*CELL*CELL) {
                    move=destination(us.homeX,us.homeY);
                }
            }
        }
    }
    for(int team=0;team<2;++team) {
        Side& us=w.side[team];
        Side& foe=w.side[1-team];
        for(int i=0;i<SLOTS;++i) {
            Unit& u=us.u[i];
            if (!alive(u)) continue;
            int idx=team*SLOTS+i;
            u.hp=hi(0,u.hp-pending[idx]);
            if (!u.hp) {
                int value=stat(u.type).cost;
                us.lost+=value;
                foe.kills+=value;
            } else if (goal[idx]!=hold) {
                travel(u,goal[idx]&65535u,goal[idx]>>16,DT*stat(u.type).speed);
            }
        }
    }
}

} // namespace warp
