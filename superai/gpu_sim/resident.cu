// Bounded multi-decision cross-play. All production, vision, movement, economy
// and combat updates are still performed by the common integer simulator.
#include <cuda_runtime.h>
#include "arena.cuh"
using namespace warp;

struct Plan { int tanks, target, lean; };
static_assert(sizeof(Plan)==3*sizeof(int));

__device__ __forceinline__ Action choice(const Row& obs, Plan plan) {
    // The exact visible features and legal choices from strategy_sweep.control.
    // Never use the reward, result or opponent state to choose an action.
    const int* f=obs.data;
    const int cash=f[1], mines=f[2], armor=f[3];
    const bool threat=f[20]>0;
    bool grow=(mines<400 && cash>290 && !threat) ||
              (mines<600 && armor>=375 && cash>400);
    const bool heavy=f[27]>0 && cash>350 && armor>=250;
    const bool lean=plan.lean && mines>=400 && cash<650;
    const bool launch=armor>=plan.tanks*125 || f[15]>=400 || f[0]>=500;
    int item=lean ? 2 : (grow || !mines) ? 1 : heavy ? 4 : 2;
    int target=threat ? 0 : plan.target;
    int route=threat ? 2 : lean ? 0 : 1;
    return {item*f[32+item],int(launch && !threat)*f[38],
            target*f[40+target],route*f[43+route]};
}

__global__ void play(World* __restrict__ states, const Plan* __restrict__ plans,
                     int n, int decisions, const int* current, int* next) {
    int lane=blockIdx.x*blockDim.x+threadIdx.x;
    if (lane>=(current ? current[n] : n)) return;
    int i=current ? current[lane] : lane;
    if (i<0 || i>=n || states[i].result) return;
    World w=states[i];
    const Plan a=plans[i],b=plans[n+i];
    if (a.target<0 || a.target>2 || b.target<0 || b.target>2 ||
        a.tanks<0 || a.tanks>16 || b.tanks<0 || b.tanks>16) return;
    Row obs[2];
    const unsigned vis=pairContacts(w.side[0],w.side[1]);
    observe(w,0,obs[0],0,vis&65535);
    observe(w,1,obs[1],0,vis>>16);
    for(int j=0;j<decisions && !w.result;++j) {
        const Action actions[2]={choice(obs[0],a),choice(obs[1],b)};
        advance(w,actions,8,obs);
    }
    states[i]=w;
    // Keep only live lanes for the next launch. The world/plan indices never
    // change. The queue order is immaterial as no lane interacts with another.
    if (next && !w.result) {
        const unsigned live=__activemask();
        const int leader=__ffs(live)-1;
        int offset=0;
        if ((threadIdx.x&31)==leader) offset=atomicAdd(next+n,__popc(live));
        offset=__shfl_sync(live,offset,leader);
        const unsigned earlier=(1u<<(threadIdx.x&31))-1u;
        next[offset+__popc(live & earlier)]=i;
    }
}
extern "C" __declspec(dllexport)
const char* playRounds(World* states,const Plan* plans,int n,int decisions,void* stream,
                       const int* current,int* next) {
    if (!states || !plans || n<1 || n>65536 || decisions<1 || decisions>12)
        return "Invalid resident batch";
    auto s=static_cast<cudaStream_t>(stream);
    if(next) {
        auto status=cudaMemsetAsync(next+n,0,sizeof(int),s);
        if(status!=cudaSuccess) return cudaGetErrorString(status);
    }
    play<<<(n+63)/64,64,0,s>>>(states,plans,n,decisions,current,next);
    cudaError_t error=cudaGetLastError();
    return error==cudaSuccess ? nullptr : cudaGetErrorString(error);
}
