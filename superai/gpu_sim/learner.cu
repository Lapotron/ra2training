#include <cuda_runtime.h>

#define API extern "C" __declspec(dllexport)
using Flag = unsigned char;
using Index = long long;
constexpr int THREADS=256;
constexpr int WARP=32;
constexpr int ROWS=THREADS/WARP;
constexpr int COLS=48;

static const char* status() {
    auto e=cudaGetLastError();
    return e==cudaSuccess ? nullptr : cudaGetErrorString(e);
}

// Table comes from Player's current legal head layout and feature projection.
__device__ __forceinline__ void encode(const int* row,int lane,float* x,Flag* bad,const int* layout) {
    int value=layout[lane]?row[lane]:0;
    x[lane]=__fmul_rn(__int2float_rn(value),.001f);
    if(lane<20) {
        int k=layout[32+lane];
        bad[lane]=k<32 || k>45 || !row[k];
    }
}
__device__ __forceinline__ int4 teacher(const int* p,int style) {
    int cash=p[1], mines=p[2], tanks=p[3];
    bool defend=style==1 && tanks<625 && p[0]<500;
    bool threatened=p[20]>0;
    bool grow=(mines<400 && cash>290 && !threatened)
            || (style==2 && mines<600 && tanks>=375 && cash>400);
    bool heavy=p[27]>0 && cash>350 && tanks>=250 && style!=0;
    int item=grow || mines==0?1:heavy?4:2;
    int posture=!defend && !threatened;
    int target=threatened?0:style;
    int mine=threatened?2:1;
    return make_int4(item*p[32+item],posture*p[37+posture],
                     target*p[40+target],mine*p[43+mine]);
}
__global__ void rollout(const int* obs,const int* styles,int* keep,float* x,Flag* bad,
                        int* sides,const int* layout,int count,bool bc) {
    int i=blockIdx.x*ROWS+threadIdx.x/WARP;
    if(i>=count) return;
    int lane=threadIdx.x%WARP;
    const int* p=obs+2*COLS*i;
    int* row=keep+COLS*i;
    row[lane]=p[lane];
    if(lane<16) row[32+lane]=p[32+lane];
    encode(p,lane,x+32*i,bad+20*i,layout);
    if(lane==0) {
        int4* moves=reinterpret_cast<int4*>(sides);
        moves[i]=teacher(p+COLS,styles[i]);
        if(bc) moves[count+i]=teacher(p,2);
    }
}
API const char* packRoll(const int* obs,const int* styles,int* keep,float* x,Flag* bad,
                         int* sides,const int* layout,int count,int bc,void* stream) {
    rollout<<<(count+ROWS-1)/ROWS,THREADS,0,static_cast<cudaStream_t>(stream)>>>(
        obs,styles,keep,x,bad,sides,layout,count,bc);
    return status();
}

// Preserve every PyTorch float32 multiply/add boundary, including old reward
// scaling. "done" is absorbing and the reward belongs to the following row.
__global__ void returns(const int* tape,const int* last,const float* values,
                        float* gae,float* targets,Flag* valid,int n,int steps) {
    int i=blockIdx.x*THREADS+threadIdx.x;
    if(i>=n) return;
    float tail=0.f,next=0.f;
    int reward=last[COLS*2*i+46];
    for(int t=steps-1;t>=0;--t) {
        int k=t*n+i;
        const int* row=tape+k*COLS;
        float r=__fmul_rn(__int2float_rn(reward),.001f);
        float v=values[k];
        float alive=row[47]==0?1.f:0.f;
        float d=__fsub_rn(__fadd_rn(r,__fmul_rn(.997f,next)),v);
        tail=__fmul_rn(__fadd_rn(d,__fmul_rn(.94715f,tail)),alive);
        next=__fmul_rn(v,alive);
        targets[k]=__fadd_rn(tail,v);
        gae[k]=tail;
        valid[k]=row[47]==0;
        reward=row[46];
    }
}
API const char* advantages(const int* tape,const int* last,const float* values,
                            float* gae,float* targets,Flag* valid,int n,int steps,void* stream) {
    returns<<<(n+THREADS-1)/THREADS,THREADS,0,static_cast<cudaStream_t>(stream)>>>(
        tape,last,values,gae,targets,valid,n,steps);
    return status();
}

// One warp per sample, so tape, input features and masks stay coalesced.
__global__ void gatherBatch(const Index* idx,const int* rows,const int4* acts,
                             const float* old,const float* adv,const float* target,const Flag* valid,
                             float* x,Flag* bad,Index* outActs,float* outOld,float* outAdv,
                             float* outTarget,Flag* outValid,const int* layout,int count) {
    int i=blockIdx.x*ROWS+threadIdx.x/WARP;
    if(i>=count) return;
    int lane=threadIdx.x%WARP;
    int j=static_cast<int>(idx[i]);
    encode(rows+j*COLS,lane,x+32*i,bad+20*i,layout);
    if(lane==0) {
        int4 a=acts[j];
        outActs[4*i]=a.x;outActs[4*i+1]=a.y;outActs[4*i+2]=a.z;outActs[4*i+3]=a.w;
        outOld[i]=old[j];outAdv[i]=adv[j];
        outTarget[i]=target[j];outValid[i]=valid[j];
    }
}
API const char* packBatch(const Index* idx,const int* rows,const int4* acts,
                           const float* old,const float* adv,const float* target,const Flag* valid,
                           float* x,Flag* bad,Index* outActs,float* outOld,float* outAdv,
                           float* outTarget,Flag* outValid,const int* layout,int count,void* stream) {
    gatherBatch<<<(count+ROWS-1)/ROWS,THREADS,0,static_cast<cudaStream_t>(stream)>>>(
        idx,rows,acts,old,adv,target,valid,x,bad,outActs,outOld,outAdv,outTarget,outValid,layout,count);
    return status();
}

// Exact vector-Jacobian product of learn.update's scalar PPO/BC objective.
// Inputs: packed logp (BC) or exp(logp - old) (PPO), advantage, target,
// strided value head, entropy, validity, valid count. Output contains three
// gradients followed by three weighted metric vectors, each of size count.
__global__ void objectiveKernel(const float* input,const float* adv,const float* target,
                                 const float* value,const float* entropy,const Flag* valid,
                                 const Index* total,float* output,int count,int stride,bool bc) {
    int i=blockIdx.x*THREADS+threadIdx.x;
    if(i>=count) return;
    float v=valid[i]?1.f:0.f;
    float scale=__fdiv_rn(1.f,__int2float_rn(max(1,static_cast<int>(*total))));
    float g=__fmul_rn(scale,v);
    float difference=__fsub_rn(value[i*stride],target[i]);
    float ratio=input[i],pi=-ratio,lpGrade=-g;
    if(!bc) {
        float a=adv[i];
        float left=__fmul_rn(ratio,a);
        float right=__fmul_rn(fminf(fmaxf(ratio,.8f),1.2f),a);
        pi=-fminf(left,right);
        // torch.minimum splits its gradient 50/50 on ties; this also covers
        // ties at zero advantage. torch.clamp includes the two endpoints.
        float share=left==right?__fmul_rn(-g,.5f):-g;
        float l=__fmul_rn(left>right?0.f:share,a);
        float r=__fmul_rn(left<right?0.f:share,a);
        if(ratio<.8f || ratio>1.2f) r=0.f;
        lpGrade=__fmul_rn(__fadd_rn(l,r),ratio);
    }
    output[i]=lpGrade;
    output[count+i]=__fmul_rn(__fmul_rn(.5f,g),__fmul_rn(2.f,difference));
    output[2*count+i]=__fmul_rn(-g,.006f);
    output[3*count+i]=__fmul_rn(pi,v);
    output[4*count+i]=__fmul_rn(__fmul_rn(.5f,__fmul_rn(difference,difference)),v);
    output[5*count+i]=__fmul_rn(entropy[i],v);
}

API const char* objective(const float* input,const float* adv,const float* target,
                          const float* value,const float* entropy,const Flag* valid,
                          const Index* total,float* output,int count,int stride,int bc,void* stream) {
    objectiveKernel<<<(count+THREADS-1)/THREADS,THREADS,0,static_cast<cudaStream_t>(stream)>>>(
        input,adv,target,value,entropy,valid,total,output,count,stride,bc);
    return status();
}
