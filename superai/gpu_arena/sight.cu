// Real seat flags from VERA's current OwnerVisibility plane. Keep the immutable
// lattice on device between views. A dummy slot never grants Arena vision.
#include <cuda_runtime.h>
#include <cstdint>
namespace {
__device__ __forceinline__ unsigned sample_cell(unsigned i, const uint8_t* flags, unsigned size, uint8_t lit) {
    const unsigned f = i < size ? flags[i] : 0;
    return (f & 1u) | (((f & lit) && !(f & 0x44u)) ? 2u : 0u);
}
__global__ void project(const uint2* pairs, unsigned n, const uint8_t* flags, unsigned size,
                        uint8_t lit, uint8_t* result) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        const uint2 pair = pairs[i];
        result[i] = uint8_t(sample_cell(pair.x,flags,size,lit) | sample_cell(pair.y,flags,size,lit));
    }
}
struct Scratch {
    uint2* pairs = nullptr;
    uint8_t *flags = nullptr, *output = nullptr;
    unsigned cells = 0, bytes = 0;
    cudaStream_t stream = nullptr;
    void reset() {
        if (stream) cudaStreamSynchronize(stream);
        if (output) cudaFree(output);
        if (flags) cudaFree(flags);
        if (pairs) cudaFree(pairs);
        if (stream) cudaStreamDestroy(stream);
        *this = Scratch{};
    }
};
thread_local Scratch scratch;
}
#define CUDA_OK(expr) do { auto status = (expr); if (status != cudaSuccess) {s.reset(); return int(status);} } while (0)
extern "C" __declspec(dllexport) int sight_project(
    const uint32_t* pairs, uint32_t n, const uint8_t* flags, uint32_t bytes,
    int fog, int refresh, uint8_t* result) {
    Scratch& s = scratch;
    if (!pairs || !flags || !result || !n || !bytes || n > 512u*512u || bytes > 1024u*1024u)
        return -1;
    if (!s.stream || s.cells != n || s.bytes != bytes) {
        s.reset();
        CUDA_OK(cudaStreamCreateWithFlags(&s.stream, cudaStreamNonBlocking));
        CUDA_OK(cudaMalloc(&s.pairs, sizeof(uint2)*n));
        CUDA_OK(cudaMalloc(&s.output, n));
        CUDA_OK(cudaMalloc(&s.flags, bytes));
        s.cells = n;
        s.bytes = bytes;
        refresh = 1;
    }
    if (refresh) CUDA_OK(cudaMemcpyAsync(s.pairs,pairs,sizeof(uint2)*n,cudaMemcpyHostToDevice,s.stream));
    CUDA_OK(cudaMemcpyAsync(s.flags,flags,bytes,cudaMemcpyHostToDevice,s.stream));
    project<<<(n+255)/256,256,0,s.stream>>>(s.pairs,n,s.flags,bytes,fog?2:1,s.output);
    CUDA_OK(cudaGetLastError());
    CUDA_OK(cudaMemcpyAsync(result,s.output,n,cudaMemcpyDeviceToHost,s.stream));
    CUDA_OK(cudaStreamSynchronize(s.stream));
    return 0;
}
extern "C" __declspec(dllexport) void sight_release() { scratch.reset(); }
