#pragma once
#include <stdint.h>

#if defined(_WIN32)
 #if defined(ARENA_TERRAIN_BUILD)
  #define AZ_API __declspec(dllexport)
 #else
  #define AZ_API __declspec(dllimport)
 #endif
#else
 #define AZ_API
#endif

#ifdef __cplusplus
extern "C" {
#endif

// Version 1. All lengths count elements. Node IDs in edges are local to the
// graph. nodes includes dummy 0. Graphs concatenate without gaps. Invalid is
// 0xffff (ordinary map) or 0xffffffff (extended map). Labels occupy
// out[13 * node_first + row * nodes + local_node], in VERA movement row order.
typedef struct {
    uint32_t node_first, edge_first, nodes, edges, invalid;
} AzJob;
typedef struct { uint32_t a, b; } AzEdge;
typedef struct AzContext AzContext;

enum { AZ_ROWS=13, AZ_MAX_SPAN=8192, AZ_MAX_JOBS=65535 };
enum { AZ_BAD_INPUT=-1, AZ_CAPACITY=-2, AZ_BAD_STATE=-3, AZ_NO_MEMORY=-4 };

// Zero on success, a negative status above or a positive CUDA error otherwise.
// Context owns a private stream. Use from one thread on the creating device.
// Job input is validated before GPU submission, and out is untouched on error.
// For any error, callers should use the stock CPU projection instead.
AZ_API int az_v1_create(uint32_t max_jobs, uint32_t max_nodes, uint32_t max_edges, AzContext **out);
AZ_API int az_v1_destroy(AzContext *ctx);
AZ_API int az_v1_run(AzContext *ctx, const AzJob *jobs, uint32_t job_count,
    const uint8_t *classes, uint32_t node_count, const AzEdge *edges, uint32_t edge_count,
    uint32_t *out, uint64_t out_count);
AZ_API int az_v1_mask(uint32_t row);

// Device-level API for a future device-resident consumer. Uses existing device
// buffers only, no copies or synchronization. cuda_stream is a cudaStream_t.
// Caller MUST guarantee the validated ABI above, max_span >= every job.nodes,
// capacities and non-aliasing. Each edge is undirected. Use az_v1_run on host.
AZ_API int az_v1_launch(const AzJob *jobs, const uint8_t *classes, const AzEdge *edges,
    uint32_t *out, uint32_t jobs_count, uint32_t max_span, void *cuda_stream);

// Repeat the last valid projection on unchanged device data and synchronize
// once. Retrieve results separately. No CPU-hosted speed claim uses this path.
AZ_API int az_v1_repeat(AzContext *ctx, uint32_t repeats);
AZ_API int az_v1_read(AzContext *ctx, uint32_t *out, uint64_t out_count);

#ifdef __cplusplus
}
#endif
