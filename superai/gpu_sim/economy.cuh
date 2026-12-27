#pragma once
#include "core.cuh"

namespace warp {

// Integer, full-power, base-income subset. See economy.md for native source
// anchors and the deliberately smaller movement, queue and docking models.
constexpr int FACTORY_STAGES=54, HARV_CAPACITY=40;
constexpr int BALE_FRAMES=9*2+1, DUMP_FRAMES=15;

HD int buildType(int action) {
    return action==4 ? APOC : action>=1 && action<=3 ? action : EMPTY;
}
HD int stageFrames(int buildFrames) { return clampi(buildFrames/FACTORY_STAGES,1,255); }
HD int stageCharge(int cost,int paid,int progress) {
    // The balance is divided AFTER the tentative increment. Step 53
    // clears the balance, but the product still needs its final interval.
    return (cost-paid)/hi(1,FACTORY_STAGES-progress-1);
}
HD int depositValue(int bales,int gems) { return bales*(gems ? 50 : 25); }

HD void clearOrder(Side& s) {
    s.order=EMPTY;
    s.progress=s.paid=s.timer=0;
}

HD void advanceFactory(Side& s,int producer,const Action& a) {
    if (s.timer<0 || s.timer>255 || s.progress<0 || s.progress>FACTORY_STAGES ||
        s.order<EMPTY || s.order>APOC || s.paid<0 || s.paid>stat(s.order).cost) clearOrder(s);
    if (producer<0) {
        // No proceeds for a destroyed factory. Never return spent credits.
        if (s.order!=EMPTY) clearOrder(s);
        return;
    }
    if (s.order==EMPTY) {
        const int type=buildType(a.build);
        if (type==EMPTY) return;
        s.order=type;
        s.progress=s.paid=0;
        s.timer=stageFrames(stat(type).build);
    }
    const Stat product=stat(s.order);
    if (s.progress<FACTORY_STAGES) {
        s.timer-=DT;
        if (s.timer>0) return;
        const int rate=stageFrames(product.build);
        while (s.timer<=0 && s.progress<FACTORY_STAGES) {
            s.timer+=rate;
            int charge=stageCharge(product.cost,s.paid,s.progress);
            if (charge>s.cash) { ++s.stalled; continue; }
            s.cash-=charge;
            s.paid+=charge;
            s.spent+=charge;
            ++s.progress;
        }
        if (s.progress<FACTORY_STAGES) return;
        s.timer=0;
    }
    // Hold at 54 with no additional debit if all slots are occupied.
    for (int slot=0; slot<SLOTS; ++slot) {
        if (alive(s.u[slot])) continue;
        const Unit& base=s.u[producer];
        s.u[slot]=Unit{s.order,product.hp,lo(base.x+CELL,240*CELL),
                       lo(base.y+4*CELL,240*CELL),0,0,-1,0};
        ++s.produced;
        clearOrder(s);
        return;
    }
}

HD int dockX(const Unit& b) { return lo(b.x+3*CELL,240*CELL); }
HD int dockY(const Unit& b) { return lo(b.y+CELL,240*CELL); }

HD bool covered(const Side& s,const Patch& p) {
    if(inSight(p.x,p.y,s.homeX,s.homeY))return true;
    bool visible=false;
#ifdef __CUDA_ARCH__
    #pragma unroll
#endif
    for(int i=0;i<SLOTS;++i) {
        const Unit& u=s.u[i];
        visible |= alive(u)&inSight(u.x,u.y,p.x,p.y);
    }
    return visible;
}
HD bool seesPatch(const Side& s,const Patch& p) {
    return (p.x!=0 || p.y!=0) && covered(s,p);
}

HD int mineRoute(const World& w,int seat,const Unit& u,const Unit& ref,int mode) {
    int best=-1, bestCost=0x7fffffff;
    unsigned danger=0;
    if (mode==2) {
        for(int j=0;j<SLOTS;++j) {
            const Unit& e=w.side[1-seat].u[j];
            if (alive(e) && fighter(e.type) && (inSight(e.x,e.y,u.x,u.y) ||
                 inSight(e.x,e.y,ref.x,ref.y))) danger|=1u<<j;
        }
    }
    // Check the near cluster first. Expensive visibility checks are
    // required only for deposits capable of beating the current winner.
    for (int k=0;k<PATCHES;++k) {
        int i=seat ? (k<PATCHES/2 ? k+PATCHES/2 : k-PATCHES/2) : k;
        const Patch& p=w.ore[i];
        if (p.ore<=0) continue;
        int cost=distance(u.x,u.y,p.x,p.y)+distance(dockX(ref),dockY(ref),p.x,p.y);
        if (mode==1) {
            const int bales=lo(HARV_CAPACITY,p.ore);
            // Frames per credit at nominal speed. A tiny gem deposit need
            // not beat a nearby full load of ore when travel dominates.
            cost=(cost+(DUMP_FRAMES+bales*BALE_FRAMES)*stat(HARV).speed)*40/
                 (bales*(p.gems ? 2 : 1));
        } else if (danger) {
#ifdef __CUDA_ARCH__
            for (unsigned bits=danger;bits;bits&=bits-1) {
                int j=__ffs(bits)-1;
#else
            for (int j=0;j<SLOTS;++j) {
                if(!(danger & (1u<<j)))continue;
#endif
                const Unit& e=w.side[1-seat].u[j];
                cost+=hi(0,10*CELL-distance(e.x,e.y,p.x,p.y))*5;
            }
        }
        if ((cost<bestCost || (cost==bestCost && i<best)) && seesPatch(w.side[seat],p)) {
            best=i;
            bestCost=cost;
        }
    }
    return best;
}

// A full load or the final partial load of a dry patch returns immediately.
// Keep patch identity during travel so a gem load retains its value.
HD void workMiner(World& w,int seat,Unit& u,const Unit& ref,int mode,int& dumped) {
    Side& s=w.side[seat];
    int at=u.patch;
    const bool local=at>=0 && at<PATCHES && (w.ore[at].x!=0 || w.ore[at].y!=0);
    // Do not magically retarget a depleted deposit after losing vision.
    const bool dry=!local || (w.ore[at].ore<=0 && seesPatch(s,w.ore[at]));
    const int stride=stat(HARV).speed*DT;
    if (u.cargo>0 && (dry || u.cargo>=HARV_CAPACITY || u.timer<0)) {
        const int x=dockX(ref), y=dockY(ref);
        if (u.x!=x || u.y!=y) {
            travel(u,x,y,stride);
            u.timer=-DUMP_FRAMES;
            return;
        }
        if (dumped) return;
        int left=u.timer<0 ? -u.timer : DUMP_FRAMES;
        if (left>DT) {u.timer=DT-left; return;}
        const int cash=depositValue(u.cargo,local && w.ore[at].gems);
        s.cash+=cash;
        s.income+=cash;
        ++s.deliveries;
        u.patch=-1;
        u.timer=u.cargo=0;
        dumped=1;
        return;
    }
    if (dry) {
        u.timer=0;
        u.patch=at=mineRoute(w,seat,u,ref,mode);
        if (at<0) return;
    }
    Patch& p=w.ore[at];
    if (u.x!=p.x || u.y!=p.y) {
        travel(u,p.x,p.y,stride);
        return;
    }
    if (u.timer<=0) u.timer=BALE_FRAMES;
    u.timer-=DT;
    if (u.timer<=0) {
        // DT < BALE_FRAMES so there is at most one cut per quantum.
        u.timer+=BALE_FRAMES;
        ++u.cargo;
        --p.ore;
    }
}

HD void economy(World& w,int seat,const Action& a) {
    Side& s=w.side[seat];
    int producer=-1, dock=-1;
    for (int i=0;i<SLOTS;++i) {
        if (!alive(s.u[i])) continue;
        if (s.u[i].type==NAWEAP && producer<0) producer=i;
        if (s.u[i].type==NAREFN && dock<0) dock=i;
        if (producer>=0 && dock>=0) break;
    }
    advanceFactory(s,producer,a);
    if (dock<0) return;
    int dumped=0;
#ifdef __CUDA_ARCH__
    // A completed factory order can add a miner this tick.
    unsigned miners=0;
    #pragma unroll
    for (int i=0;i<SLOTS;++i)
        miners|=unsigned(s.u[i].type==HARV && s.u[i].hp>0)<<i;
    for (;miners;miners&=miners-1) {
        int i=__ffs(miners)-1;
        workMiner(w,seat,s.u[i],s.u[dock],a.mining,dumped);
    }
#else
    for (int i=0;i<SLOTS;++i) {
        Unit& u=s.u[i];
        if (u.type==HARV && alive(u)) workMiner(w,seat,u,s.u[dock],a.mining,dumped);
    }
#endif
}

}
