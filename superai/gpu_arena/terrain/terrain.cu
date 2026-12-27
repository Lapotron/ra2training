// Independent CUDA projection for VERA's base-zone connectivity graph.
#define ARENA_TERRAIN_BUILD
#include "terrain.h"
#include <cuda_runtime.h>
#include <cuda/atomic>
#include <algorithm>
#include <cstring>
#include <new>

static_assert(sizeof(AzJob)==20 && sizeof(AzEdge)==8);
static constexpr uint32_t MASKS[AZ_ROWS]={1,3,7,63,27,25,71,33,39,127,16,24,7};
__device__ __constant__ uint32_t device_masks[AZ_ROWS]={1,3,7,63,27,25,71,33,39,127,16,24,7};
extern "C" int az_v1_mask(uint32_t row) {return row<AZ_ROWS ? int(MASKS[row]) : AZ_BAD_INPUT;}

namespace {
using Atomic = cuda::atomic_ref<uint32_t,cuda::thread_scope_block>;
using U = uint32_t;

__device__ __forceinline__ U find_root(U *parent, U i) {
    while (i) {
        U p=Atomic(parent[i]).load(cuda::memory_order_relaxed);
        if (p==i) break;
        i=p;
    }
    return i;
}

// Every link descends to a smaller passable ID. Only a root is changed,
// by CAS. A failed CAS retries. Endpoints already united stay united.
// The canonical representative is the minimum ID in each component.
__device__ __forceinline__ void unite(U *parent, U a, U b) {
    for (;;) {
        a=find_root(parent,a);
        b=find_root(parent,b);
        if (!a || !b || a==b) return;
        const U hi=max(a,b), lo=min(a,b);
        U expected=hi;
        if (Atomic(parent[hi]).compare_exchange_strong(expected,lo,cuda::memory_order_relaxed)) return;
    }
}

// One block per (graph, movement row). Preserve the raw IDs, including the
// dummy sentinel and blocked label 1. Label each component in seed order,
// exactly as the stock BFS, independent of CUDA execution order.
template<int NT>
__global__ void project(const AzJob *jobs, const uint8_t *classes,
                        const AzEdge *edges, U *output) {
    constexpr U NW=NT/32;
    const U row=blockIdx.x;
    const AzJob job=jobs[blockIdx.y];
    const U n=job.nodes, t=threadIdx.x;
    const U mask=device_masks[row];
    U *out=output+size_t(AZ_ROWS)*job.node_first+size_t(row)*n;
    extern __shared__ U parent[];
    __shared__ U counts[NW];
    for (U i=t;i<n;i+=NT)
        parent[i]=(i && ((mask>>classes[job.node_first+i])&1u))?i:0;
    __syncthreads();
    for (U i=t;i<job.edges;i+=NT) {
        const AzEdge e=edges[job.edge_first+i];
        unite(parent,e.a,e.b);
    }
    __syncthreads();
    for (U i=t;i<n;i+=NT) {
        U root=parent[i];
        while (root!=parent[root]) root=parent[root];
        out[i]=root;
    }
    __syncthreads();
    U base=1;
    const U lane=t%32, warp=t/32;
    for (U block=0;block<n;block+=NT) {
        const U i=block+t;
        const bool root=i && i<n && parent[i]==i;
        const U bits=__ballot_sync(~0u,root);
        const U prior=__popc(bits & ((1u<<lane)-1u));
        if constexpr (NW>1) {
            if (!lane) counts[warp]=__popc(bits);
            __syncthreads();
            U before=0,total=0;
            #pragma unroll
            for (U w=0;w<NW;w++) {
                U count=counts[w];
                if (w<warp) before+=count;
                total+=count;
            }
            if (root) parent[i]=base+before+prior+1;
            base+=total;
            __syncthreads();
        } else {
            if (root) parent[i]=base+prior+1;
            base+=__popc(bits);
        }
    }
    __syncthreads();
    for (U i=t;i<n;i+=NT) {
        U p=out[i];
        out[i]=i ? (p ? parent[p] : 1u) : job.invalid;
    }
}

struct Buffers {
    AzJob *jobs=nullptr;
    uint8_t *classes=nullptr;
    AzEdge *edges=nullptr;
    U *labels=nullptr;
};

#define TRY(call) do { const int err=int(call); if(err) return err; } while(0)
} // namespace

extern "C" int az_v1_launch(const AzJob *jobs,const uint8_t *classes,const AzEdge *edges,
    U *out,U job_count,U max_span,void *stream) {
    if (!jobs || !classes || !out || !job_count || !max_span) return AZ_BAD_INPUT;
    if (job_count>AZ_MAX_JOBS || max_span>AZ_MAX_SPAN) return AZ_CAPACITY;
    const dim3 grid(AZ_ROWS,job_count);
    const size_t bytes=max_span*sizeof(U);
    auto s=static_cast<cudaStream_t>(stream);
    if (max_span<=128) project<32><<<grid,32,bytes,s>>>(jobs,classes,edges,out);
    else project<128><<<grid,128,bytes,s>>>(jobs,classes,edges,out);
    return int(cudaGetLastError());
}

struct AzContext {
    U job_cap=0,node_cap=0,edge_cap=0;
    U jobs=0,nodes=0,edges=0,span=0;
    Buffers h,d;
    cudaStream_t stream=nullptr;
    cudaGraphExec_t exec=nullptr;
    bool valid=false;

    int alloc() {
        TRY(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        #define ALLOC(field,size) do { TRY(cudaMallocHost(&h.field,size)); TRY(cudaMalloc(&d.field,size)); } while (0)
        ALLOC(jobs,sizeof(AzJob)*job_cap);
        ALLOC(classes,node_cap);
        ALLOC(edges,sizeof(AzEdge)*std::max(edge_cap,1u));
        ALLOC(labels,size_t(node_cap)*AZ_ROWS*sizeof(U));
        #undef ALLOC
        return 0;
    }

    int kernel() {
        return az_v1_launch(d.jobs,d.classes,d.edges,d.labels,jobs,span,stream);
    }
    int record() {
        TRY(cudaMemcpyAsync(d.jobs,h.jobs,sizeof(AzJob)*jobs,cudaMemcpyHostToDevice,stream));
        TRY(cudaMemcpyAsync(d.classes,h.classes,nodes,cudaMemcpyHostToDevice,stream));
        if (edges) TRY(cudaMemcpyAsync(d.edges,h.edges,sizeof(AzEdge)*edges,cudaMemcpyHostToDevice,stream));
        TRY(kernel());
        TRY(cudaMemcpyAsync(h.labels,d.labels,size_t(nodes)*AZ_ROWS*sizeof(U),cudaMemcpyDeviceToHost,stream));
        return 0;
    }
    int prepare(U j,U n,U e,U s) {
        if (exec && j==jobs && n==nodes && e==edges && s==span) return 0;
        if (exec) {
            TRY(cudaGraphExecDestroy(exec));
            exec=nullptr;
        }
        jobs=j; nodes=n; edges=e; span=s;
        cudaGraph_t graph=nullptr;
        TRY(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal));
        const int recorded=record();
        const int ended=int(cudaStreamEndCapture(stream,&graph));
        int status=recorded ? recorded : ended;
        if (!status) status=int(cudaGraphInstantiate(&exec,graph,0));
        if (graph) cudaGraphDestroy(graph);
        return status;
    }
    ~AzContext() {
        if (stream) cudaStreamSynchronize(stream);
        if (exec) cudaGraphExecDestroy(exec);
        #define RELEASE(field) if (d.field) cudaFree(d.field); if (h.field) cudaFreeHost(h.field)
        RELEASE(jobs); RELEASE(classes); RELEASE(edges); RELEASE(labels);
        #undef RELEASE
        if (stream) cudaStreamDestroy(stream);
    }
};

extern "C" int az_v1_create(U jobs,U nodes,U edges,AzContext **out) {
    if (!out) return AZ_BAD_INPUT;
    *out=nullptr;
    if (!jobs || jobs>AZ_MAX_JOBS || nodes<jobs || edges>0x7fffffffu ||
        uint64_t(nodes)>uint64_t(jobs)*AZ_MAX_SPAN) return AZ_CAPACITY;
    auto *ctx=new(std::nothrow) AzContext;
    if (!ctx) return AZ_NO_MEMORY;
    ctx->job_cap=jobs;ctx->node_cap=nodes;ctx->edge_cap=edges;
    int err=ctx->alloc();
    if (err) {delete ctx;return err;}
    *out=ctx;
    return 0;
}
extern "C" int az_v1_destroy(AzContext *ctx) { delete ctx; return 0; }

extern "C" int az_v1_run(AzContext *ctx,const AzJob *jobs,U job_count,
                         const uint8_t *classes,U nodes,const AzEdge *edges,U edge_count,
                         U *out,uint64_t out_count) {
    if (!ctx) return AZ_BAD_INPUT;
    ctx->valid=false;
    if (!jobs || !classes || !out || (!edges && edge_count) || !job_count) return AZ_BAD_INPUT;
    if (job_count>ctx->job_cap || nodes>ctx->node_cap || edge_count>ctx->edge_cap ||
        out_count<uint64_t(nodes)*AZ_ROWS) return AZ_CAPACITY;
    U used_nodes=0,used_edges=0,span=0;
    for (U i=0;i<job_count;++i) {
        const auto j=jobs[i];
        if (j.nodes>AZ_MAX_SPAN) return AZ_CAPACITY;
        if (!j.nodes || j.node_first!=used_nodes || j.edge_first!=used_edges ||
            j.nodes>nodes-used_nodes || j.edges>edge_count-used_edges ||
            (j.invalid!=0xffffu && j.invalid!=0xffffffffu)) return AZ_BAD_INPUT;
        span=std::max(j.nodes,span);
        used_nodes+=j.nodes;
        used_edges+=j.edges;
        for (U k=j.edge_first;k<used_edges;++k)
            if (edges[k].a>=j.nodes || edges[k].b>=j.nodes) return AZ_BAD_INPUT;
    }
    if (nodes!=used_nodes || edge_count!=used_edges) return AZ_BAD_INPUT;
    for (U i=0;i<nodes;++i) if (classes[i]>=8) return AZ_BAD_INPUT;
    std::memcpy(ctx->h.jobs,jobs,job_count*sizeof(AzJob));
    std::memcpy(ctx->h.classes,classes,nodes);
    if (edge_count) std::memcpy(ctx->h.edges,edges,sizeof(AzEdge)*edge_count);
    TRY(ctx->prepare(job_count,nodes,edge_count,span));
    TRY(cudaGraphLaunch(ctx->exec,ctx->stream));
    TRY(cudaStreamSynchronize(ctx->stream));
    std::memcpy(out,ctx->h.labels,size_t(nodes)*AZ_ROWS*sizeof(U));
    ctx->valid=true;
    return 0;
}
extern "C" int az_v1_repeat(AzContext *ctx,U repeats) {
    if (!ctx || !ctx->valid || !repeats || repeats>1024) return AZ_BAD_STATE;
    ctx->valid=false;
    for (U i=0;i<repeats;i++) TRY(ctx->kernel());
    TRY(cudaStreamSynchronize(ctx->stream));
    ctx->valid=true;
    return 0;
}
extern "C" int az_v1_read(AzContext *ctx,U *out,uint64_t len) {
    if (!ctx || !ctx->valid) return AZ_BAD_STATE;
    if (!out || len<uint64_t(ctx->nodes)*AZ_ROWS) return AZ_BAD_INPUT;
    size_t bytes=size_t(ctx->nodes)*AZ_ROWS*sizeof(U);
    TRY(cudaMemcpyAsync(ctx->h.labels,ctx->d.labels,bytes,cudaMemcpyDeviceToHost,ctx->stream));
    TRY(cudaStreamSynchronize(ctx->stream));
    std::memcpy(out,ctx->h.labels,bytes);
    return 0;
}
