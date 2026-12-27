// The engine supplies a request per list entry. Duplicate indices are valid.
// VERA commits the returned values in order, preserving notification order.
#include <cuda_runtime.h>
#include <cstddef>
#include <cstdint>
#include <mutex>

namespace {
using u32 = std::uint32_t;
using u64 = std::uint64_t;
using u16 = std::uint16_t;
static_assert(sizeof(std::size_t) == sizeof(u64), "Expected the x64 Rust ABI");

// Equivalent to Rust's partition_point on the sorted alternate admissions.
__device__ __forceinline__ u32 bound(const u64* data, u32 n, u32 key, bool upper) {
    u32 lo = 0;
    while (lo < n) {
        const u32 mid = lo + (n-lo)/2;
        const auto v = data[mid];
        if (v < key || (upper && v == key)) lo = mid+1;
        else n = mid;
    }
    return lo;
}

__global__ void project(const u32* records, u32 n, const u64* alt, u32 count,
                        bool restore, u16* out) {
    const auto i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    const u32* r = records + std::size_t(i) * 6;
    const u32 local = r[1], allied = r[2];
    if (restore) {
        const u32 overlap = bound(alt,count,r[0],true) - bound(alt,count,r[0],false);
        if (u64(local) + allied <= overlap) {
            out[i] = 0;
            return;
        }
    }
    // gap counters are signed i32 bits. The two source counters are u32.
    const bool gap = r[3] && r[3] <= 0x7fffffffu;
    const bool fog = r[4] && r[4] <= 0x7fffffffu;
    const bool open = r[5] & 1, pending = r[5] & 2, transient = r[5] & 4;
    const bool seen = open && (local || allied || transient);
    // Bit 8 requests the original engine's ordered write.
    out[i] = 0x100 | open | (seen << 1) | ((gap && !open) << 2) | (fog << 3)
             | ((local != 0) << 4) | (pending << 5) | (gap << 6) | ((allied != 0) << 7);
}

// A private Arena host owns one match. Reuse one allocation across all
// viewers and threads. The CUDA context releases it at process exit.
std::mutex gate;
unsigned char* memory = nullptr;
std::size_t capacity = 0;
}

#define CUDA_CHECK(x) do { const auto rc = (x); if (rc != cudaSuccess) return int(rc); } while (0)
extern "C" __declspec(dllexport) int vera_sight_project(
    const u32* input, u32 n, const u64* alt, u32 count, u32 restore, u16* result) {
    if (!n) return 0;
    if (!input || !result || (count && !alt)) return -1;
    const std::lock_guard<std::mutex> lock(gate);
    const auto records = std::size_t(n)*6*sizeof(u32);
    const auto extra = std::size_t(count)*sizeof(u64);
    const auto output = std::size_t(n)*sizeof(u16);
    const auto bytes = records + extra + output;
    if (capacity < bytes) {
        if (memory) CUDA_CHECK(cudaFree(memory));
        capacity = 0;
        memory = nullptr;
        std::size_t next = 4096;
        while (next < bytes) next *= 2;
        CUDA_CHECK(cudaMalloc(&memory, next));
        capacity = next;
    }
    auto* alternatives = reinterpret_cast<u64*>(memory+records);
    auto* out = reinterpret_cast<u16*>(memory+records+extra);
    CUDA_CHECK(cudaMemcpy(memory, input, records, cudaMemcpyHostToDevice));
    if (count) CUDA_CHECK(cudaMemcpy(alternatives, alt, extra, cudaMemcpyHostToDevice));
    project<<<1+(n-1)/256,256>>>(reinterpret_cast<const u32*>(memory), n, alternatives, count, restore != 0, out);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaMemcpy(result, out, output, cudaMemcpyDeviceToHost));
    return 0;
}
