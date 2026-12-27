// Multi-source minimum-cost paths to observed ore on the 32x32 policy grid.
// Cost is paid on entry, including entry into a threatened ore cell. The
// distance of a cell already at a destination is zero. Integer math only.
#include <cuda_runtime.h>
#include <algorithm>
#include <functional>
#include <queue>
#include <vector>
#include <omp.h>

constexpr int N=32, W=N+2, L=W*W, INF=1<<26;
constexpr int BLOCK=256, EACH=N*N/BLOCK;
using byte_t=unsigned char;
static constexpr int step[]={-W,-1,1,W,-W-1,-W+1,W-1,W+1};
__host__ __device__ inline int cell(int i){return i+2*(i/N)+W+1;}
__host__ __device__ inline int weight(byte_t v){return v&127;}
__host__ __device__ inline bool goal(byte_t v){return (v&128)!=0;}

// MSVC-optimized Dijkstra reference. The queue holds (distance, cell).
void solve(const byte_t* src,int* dst) {
    int cost[L]{}, d[L];
    std::fill_n(d,L,INF);
    std::priority_queue<int,std::vector<int>,std::greater<int>> q;
    for(int i=0;i<N*N;++i){
        int k=cell(i);
        cost[k]=weight(src[i]);
        if(goal(src[i])){d[k]=0;q.push(k);}
    }
    while(!q.empty()){
        int top=q.top();q.pop();
        int k=top%2048,v=top/2048;
        if(d[k]!=v)continue;
        for(int t=0;t<8;++t){
            int adj=k+step[t], trial=v+cost[k]+(t>=4?4:0);
            if(cost[adj] && trial<d[adj]){
                d[adj]=trial;
                q.push(trial*2048+adj);
            }
        }
    }
    for(int i=0;i<N*N;++i)dst[i]=d[cell(i)];
}
extern "C" __declspec(dllexport) void cpu_paths(const byte_t* src,int* dst,int n,int workers){
    #pragma omp parallel for num_threads(workers) schedule(static) if(workers>1)
    for(int i=0;i<n;++i)solve(src+i*N*N,dst+i*N*N);
}

__global__ void paths(const byte_t* input,int* output){
    __shared__ int grid[2][L];
    const int t=threadIdx.x, off=blockIdx.x*N*N;
    int own[EACH], w[EACH];
    for(int k=t;k<L;k+=BLOCK)grid[0][k]=grid[1][k]=INF;
    __syncthreads();
    #pragma unroll
    for(int j=0;j<EACH;j++){
        int i=t+j*BLOCK;
        byte_t v=input[off+i];
        w[j]=weight(v);
        own[j]=goal(v)?0:INF;
        grid[0][cell(i)]=own[j]+w[j];
    }
    __syncthreads();
    // Store distance + entry cost in shared memory. Only this lane keeps
    // unweighted distance. Positive weights imply at most 1023 edges.
    for(int turn=0;turn<N*N-1;++turn){
        int changed=0;
        #pragma unroll
        for(int j=0;j<EACH;j++){
            int k=cell(t+j*BLOCK);
            const int* p=&grid[turn&1][k];
            int side=min(min(p[-W],p[W]),min(p[-1],p[1]));
            int corner=min(min(p[-W-1],p[-W+1]),min(p[W-1],p[W+1]));
            int best=w[j]?min(own[j],min(side,corner+4)):INF;
            changed|=best!=own[j];
            own[j]=best;
            grid[(turn+1)&1][k]=best+w[j];
        }
        if(!__syncthreads_or(changed))break;
    }
    #pragma unroll
    for(int j=0;j<EACH;j++)output[off+t+j*BLOCK]=own[j];
}

// Synchronous host interface includes both copies and stream synchronization.
// Callers own the context and use one thread at a time.
struct Buffers {byte_t* src;int* dst;int capacity;};
#define CHECK(expr) do{auto err=(expr);if(err!=cudaSuccess)return cudaGetErrorString(err);}while(0)
extern "C" __declspec(dllexport) const char* create_buffers(Buffers* b,int n){
    CHECK(cudaMalloc(&b->src,n*N*N));
    CHECK(cudaMalloc(&b->dst,n*N*N*sizeof(int)));
    b->capacity=n;
    return nullptr;
}
extern "C" __declspec(dllexport) const char* free_buffers(Buffers* b){
    auto code=cudaFree(b->src);
    CHECK(cudaFree(b->dst));
    *b={};
    CHECK(code);
    return nullptr;
}
extern "C" __declspec(dllexport) const char* gpu_paths(Buffers* b,const byte_t* src,int* dst,int n){
    if(n<=0 || n>b->capacity)return "invalid path batch";
    CHECK(cudaMemcpy(b->src,src,n*N*N,cudaMemcpyHostToDevice));
    paths<<<n,BLOCK>>>(b->src,b->dst);
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(dst,b->dst,n*N*N*sizeof(int),cudaMemcpyDeviceToHost));
    return nullptr;
}
