#include <cuda_runtime.h>
#include <omp.h>
#include "arena.cuh"
using namespace warp;
#define API extern "C" __declspec(dllexport)
static const char* status(cudaError_t e) { return e==cudaSuccess ? nullptr : cudaGetErrorString(e); }

template<bool Local>
__global__ void stepKernel(World* state,const Action* commands,Row* obs,int n,int ticks) {
    const int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if constexpr(Local) {
        World w=state[i];
        advance(w,commands+i*2,ticks,obs+i*2);
        if(ticks) state[i]=w;
    } else {
        advance(state[i],commands+i*2,ticks,obs+i*2);
    }
}
API const char* runStep(World* w,const Action* a,Row* out,int n,int ticks,int mode,int workers,void* stream) {
    if(!w || !a || !out || n<1 || n>65536 || ticks<0 || ticks>32 ||
        workers<1 || workers>8 || mode<0 || mode>2) return "invalid simulation arguments";
    if (mode==0) {
        #pragma omp parallel for schedule(static) num_threads(workers)
        for(int i=0;i<n;++i) advance(w[i],a+2*i,ticks,out+2*i);
        return nullptr;
    }
    auto s=static_cast<cudaStream_t>(stream);
    if(mode==1) stepKernel<false><<<(n+63)/64,64,0,s>>>(w,a,out,n,ticks);
    else stepKernel<true><<<(n+63)/64,64,0,s>>>(w,a,out,n,ticks);
    return status(cudaGetLastError());
}
HD void checkRule(const int* in,int* out) {
    int type=in[0],target=in[1];
    Stat st=stat(type);
    out[0]=st.hp;out[1]=st.cost;out[2]=st.build;out[3]=st.speed;
    out[4]=st.range;out[5]=st.damage;out[6]=st.rof;
    out[7]=stageFrames(st.build);out[8]=out[7]*54;
    out[9]=hit(type,target);
    out[10]=reaches(st.range,0,0,in[2],in[3]);
    out[11]=depositValue(1,0);out[12]=depositValue(1,1);
}
__global__ void probe(const int* in,int* out,int n) {
    int i=threadIdx.x+blockDim.x*blockIdx.x;
    if (i<n) checkRule(in+i*4,out+i*13);
}
API const char* rulesProbe(const int* in,int* out,int n,int gpu,void* stream) {
    if(!in || !out || n<1 || n>32768) return "invalid probe arguments";
    if(!gpu) {
        for(int i=0;i<n;++i) checkRule(in+i*4,out+i*13);
        return nullptr;
    }
    probe<<<(n+63)/64,64,0,static_cast<cudaStream_t>(stream)>>>(in,out,n);
    return status(cudaGetLastError());
}
