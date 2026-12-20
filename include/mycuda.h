/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef enum {
    MC_SUCCESS = 0,
    MC_ERROR_NOT_SUPPORTED = 1,  /* e.g. that kernel's PTX failed to JIT; see mcGetKernelReport() */
    MC_ERROR_INVALID_VALUE = 2,
    MC_ERROR_DRIVER = 3          /* the NVIDIA driver returned an error; see mcGetLastErrorString() */
} mcError_t;

typedef struct {
    int      gpu_active;         /* 1 = real GPU backend, 0 = CPU shim */
    char     name[128];          /* e.g. "GeForce GT 620" */
    int      cc_major;           /* compute capability, GT 620 Fermi = 2.1 */
    int      cc_minor;
    uint64_t total_mem;          /* bytes */
    int      driver_version;     /* CUDA version the driver supports, 9010 = CUDA 9.1 */
} mcDeviceInfo;

#ifdef _WIN32
#define MC_API __declspec(dllexport)
#else
#define MC_API
#endif

/* Optional: every call below initialises lazily. */
MC_API mcError_t   mcInit(void);
MC_API void        mcShutdown(void);

/* ---- memory ---- */
MC_API mcError_t   mcMalloc(void** devPtr, uintptr_t size);
MC_API mcError_t   mcFree(void* devPtr);
MC_API mcError_t   mcMemcpyHostToDevice(void* dst, const void* src, uintptr_t count);
MC_API mcError_t   mcMemcpyDeviceToHost(void* dst, const void* src, uintptr_t count);

/* ---- kernels (all pointers come from mcMalloc; launches are asynchronous, call mcSynchronize) ---- */
/* c[i] = a[i] + b[i] */
MC_API mcError_t   mcVecAddF32(void* a, void* b, void* c, int n);
/* y[i] = alpha * x[i] + y[i] */
MC_API mcError_t   mcSaxpyF32(int n, float alpha, void* x, void* y);
/* *result = sum(x[0..n)); synchronous (allocates a temp, waits, copies back). */
MC_API mcError_t   mcReduceSumF32(void* x, int n, float* result);
typedef enum {
    MC_MATMUL_AUTO = 0,
    MC_MATMUL_NAIVE = 1,
    MC_MATMUL_TILED = 2
} mcMatMulVariant;

/* C = A * B, all square n x n row-major floats. */
MC_API mcError_t   mcMatMulF32(void* A, void* B, void* C, int n);
/* Explicit kernel selection for benchmarking; AUTO prefers tiled when available. */
MC_API mcError_t   mcMatMulF32Variant(void* A, void* B, void* C, int n,
                                      mcMatMulVariant variant);
/* Threshold for MC_MATMUL_AUTO. 0 selects tiled for every positive N. */
MC_API mcError_t   mcSetMatMulAutoThreshold(int threshold);
MC_API int         mcGetMatMulAutoThreshold(void);
/* out[y*w+x] = escape iteration count (int32) for c = (x0 + x*dx, y0 + y*dy), capped at max_iter. */
MC_API mcError_t   mcMandelbrot(void* out, int w, int h, int max_iter,
                                float x0, float y0, float dx, float dy);

/* y = W*x, W is rows x cols row-major (v0.5, LLM decode). Device pointers, async. */
MC_API mcError_t   mcGemvF32(void* W, void* x, void* y, int rows, int cols);

/* Q4_0 weights (ggml block: f16 scale + 32 nibbles = 18 bytes). Repack on the host first so the
 * GPU sees aligned arrays: d_out = nblocks*2 bytes, qs_out = nblocks*16 bytes. */
MC_API void        mcRepackQ4_0(const void* ggml_blocks, uintptr_t nblocks, void* d_out, void* qs_out);
/* y = W*x, W is rows x cols Q4_0 (cols % 32 == 0), x/y float32. Device pointers, async. */
MC_API mcError_t   mcGemvQ4_0F32(void* qs, void* d, void* x, void* y, int rows, int cols);
MC_API void        mcRepackQ4_1(const void* ggml_blocks, uintptr_t nblocks,
                                void* d_out, void* m_out, void* qs_out);
MC_API mcError_t   mcGemvQ4_1F32(void* qs, void* d, void* m, void* x, void* y,
                                 int rows, int cols);
MC_API void        mcRepackQ8_0(const void* ggml_blocks, uintptr_t nblocks,
                                void* d_out, void* qs_out);
MC_API mcError_t   mcGemvQ8_0F32(void* qs, void* d, void* x, void* y,
                                 int rows, int cols);

MC_API mcError_t   mcSynchronize(void);

/* ---- info ---- */
MC_API mcError_t   mcGetDeviceInfo(mcDeviceInfo* info);
MC_API const char* mcGetBackendName(void);
MC_API const char* mcGetInitMessage(void);      /* why the GPU is / is not in use */
MC_API const char* mcGetKernelReport(void);     /* one line per kernel: OK or the JIT error */
MC_API const char* mcGetLastErrorString(void);

/* v0.4: synchronous host-pointer API. Existing device-pointer API is unchanged.
 * Single-threaded, like the original context. Workspace retained until shutdown.
 * Profile times are host wall-clock milliseconds, not CUDA event timings.
 */
typedef enum { MC_ROUTE_AUTO=0, MC_ROUTE_CPU=1, MC_ROUTE_GPU=2 } mcRoute;
typedef enum {
    MC_OP_VEC_ADD=0,
    MC_OP_SAXPY=1,
    MC_OP_REDUCE=2,
    MC_OP_MATMUL=3
} mcOperation;
typedef struct {
    int used_gpu;
    int resident_inputs;
    double h2d_ms, kernel_ms, d2h_ms, total_ms;
} mcProfile;
/* CPU-preferred operations use GPU only when inputs_resident is true. */
MC_API mcRoute mcGetAutoRoute(mcOperation operation, int inputs_resident);
MC_API mcError_t mcHostVecAddF32(const float*, const float*, float*, int, mcRoute, mcProfile*);
MC_API mcError_t mcHostSaxpyF32(int, float, const float*, float*, mcRoute, mcProfile*);
MC_API mcError_t mcHostReduceSumF32(const float*, int, float*, mcRoute, mcProfile*);
MC_API mcError_t mcHostMatMulF32(const float*, const float*, float*, int, mcRoute, mcProfile*);
/* Invalidate cached residency after modifying a host buffer in place. */
MC_API void mcInvalidateHostResidency(const void* host);
/* Release cached device workspace; also called by mcShutdown. */
MC_API void mcReleaseWorkspace(void);

/* Environment variables:
 *   MC_FORCE_CPU=1   skip the GPU, use the CPU implementations
 *   MC_MATMUL_AUTO_THRESHOLD=N  set AUTO threshold (default: 64)
 *   MC_LOG=<path>    log file (default: cudaproto.log in the current directory)
 *   MC_DUMP_PTX=1    write each kernel's PTX to <name>.ptx in the current directory
 */

#ifdef __cplusplus
}
#endif
