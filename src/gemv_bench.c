/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/* gemv_bench: measures what decides LLM decode speed on this GPU.
 *  1) launch overhead (sync each / async batch)
 *  2) memory bandwidth (saxpy on 64 MB vectors)
 *  3) gemv correctness vs CPU and GB/s for SmolLM2-135M shapes
 *  4) one full "token" of gemv's (30 layers + lm_head) = lower bound on ms/token
 * Usage: gemv_bench [tokens=5]
 */
#include "mycuda.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#ifdef _WIN32
#include <windows.h>
static double now_ms(void) {
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_ms(void) {
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
}
#endif

#define CK(x) do { mcError_t e_ = (x); if (e_ != MC_SUCCESS) { \
    fprintf(stderr, "FAIL %s -> %d (%s)\n", #x, (int)e_, mcGetLastErrorString()); exit(1); } } while (0)

static float frand(void) { return (float)rand() / (float)RAND_MAX - 0.5f; }

static void check_shape(int rows, int cols, int iters) {
    size_t wn = (size_t)rows * cols;
    float *hw = (float*)malloc(wn * 4), *hx = (float*)malloc((size_t)cols * 4);
    float *hy = (float*)malloc((size_t)rows * 4);
    void *dw, *dx, *dy;
    size_t i; int r, c, it;
    double maxerr = 0.0, t0, ms;
    for (i = 0; i < wn; ++i) hw[i] = frand() * 0.1f;
    for (c = 0; c < cols; ++c) hx[c] = frand();
    CK(mcMalloc(&dw, wn * 4)); CK(mcMalloc(&dx, (size_t)cols * 4)); CK(mcMalloc(&dy, (size_t)rows * 4));
    CK(mcMemcpyHostToDevice(dw, hw, wn * 4)); CK(mcMemcpyHostToDevice(dx, hx, (size_t)cols * 4));
    CK(mcGemvF32(dw, dx, dy, rows, cols)); CK(mcSynchronize());
    CK(mcMemcpyDeviceToHost(hy, dy, (size_t)rows * 4));
    for (r = 0; r < rows; ++r) {
        double ref = 0.0, e;
        for (c = 0; c < cols; ++c) ref += (double)hw[(size_t)r * cols + c] * hx[c];
        e = fabs(ref - hy[r]) / (fabs(ref) + 1e-3);
        if (e > maxerr) maxerr = e;
    }
    t0 = now_ms();
    for (it = 0; it < iters; ++it) CK(mcGemvF32(dw, dx, dy, rows, cols));
    CK(mcSynchronize());
    ms = (now_ms() - t0) / iters;
    printf("gemv %5d x %-5d  %8.3f ms  %6.2f GB/s  max_rel_err=%.2e %s\n",
           rows, cols, ms, (double)wn * 4 / (ms * 1e-3) / 1e9, maxerr, maxerr < 1e-4 ? "OK" : "<<< MISMATCH");
    mcFree(dw); mcFree(dx); mcFree(dy); free(hw); free(hx); free(hy);
}

int main(int argc, char** argv) {
    int tokens = argc > 1 ? atoi(argv[1]) : 5;
    mcDeviceInfo di;
    int i, L, t;
    double t0, ms;
    void *a, *b, *tiny;
    size_t n = 8u * 1024 * 1024;   /* Fermi: max 65535 blocks of 256 -> n < 16.7M */

    CK(mcInit()); CK(mcGetDeviceInfo(&di));
    printf("%s | %s | %llu MB\n%s\n\n", mcGetBackendName(), di.name,
           (unsigned long long)(di.total_mem >> 20), mcGetKernelReport());

    /* 1) launch overhead */
    CK(mcMalloc(&tiny, 4096));
    CK(mcVecAddF32(tiny, tiny, tiny, 256)); CK(mcSynchronize());
    t0 = now_ms();
    for (i = 0; i < 1000; ++i) { CK(mcVecAddF32(tiny, tiny, tiny, 256)); CK(mcSynchronize()); }
    printf("launch+sync : %.1f us/launch\n", (now_ms() - t0) * 1000.0 / 1000);
    t0 = now_ms();
    for (i = 0; i < 1000; ++i) CK(mcVecAddF32(tiny, tiny, tiny, 256));
    CK(mcSynchronize());
    printf("launch async: %.1f us/launch\n\n", (now_ms() - t0) * 1000.0 / 1000);
    mcFree(tiny);

    /* 2) bandwidth: saxpy moves 12 bytes per element */
    CK(mcMalloc(&a, n * 4)); CK(mcMalloc(&b, n * 4));
    CK(mcSaxpyF32((int)n, 1.0f, a, b)); CK(mcSynchronize());
    t0 = now_ms();
    for (i = 0; i < 10; ++i) CK(mcSaxpyF32((int)n, 1.0f, a, b));
    CK(mcSynchronize());
    ms = (now_ms() - t0) / 10;
    printf("saxpy 32MB  : %.2f ms  -> %.2f GB/s effective memory bandwidth\n\n", ms, (double)n * 12 / (ms * 1e-3) / 1e9);
    mcFree(a); mcFree(b);

    /* 3) gemv per shape (SmolLM2-135M: d=576, ff=1536, kv=192, vocab=49152) */
    check_shape(576, 576, 50);
    check_shape(192, 576, 50);
    check_shape(1536, 576, 50);
    check_shape(576, 1536, 50);
    check_shape(49152, 576, 10);

    /* 4) one token of gemv's with real per-layer buffers */
    {
        enum { NS = 7 };
        const int R[NS] = {576, 192, 192, 576, 1536, 1536, 576};
        const int C[NS] = {576, 576, 576, 576, 576, 576, 1536};
        const int NL = 30;
        void* w[30][NS]; void* lm; void *x, *y;
        float* hbuf = (float*)malloc((size_t)49152 * 576 * 4);
        size_t big = (size_t)49152 * 576, total = big * 4;
        for (i = 0; i < (int)big; ++i) hbuf[i] = frand() * 0.05f;
        for (L = 0; L < NL; ++L) for (i = 0; i < NS; ++i) {
            size_t bytes = (size_t)R[i] * C[i] * 4;
            CK(mcMalloc(&w[L][i], bytes)); CK(mcMemcpyHostToDevice(w[L][i], hbuf, bytes));
            total += bytes;
        }
        CK(mcMalloc(&lm, big * 4)); CK(mcMemcpyHostToDevice(lm, hbuf, big * 4));
        CK(mcMalloc(&x, 1536 * 4)); CK(mcMalloc(&y, 49152 * 4));
        CK(mcMemcpyHostToDevice(x, hbuf, 1536 * 4));
        printf("\nfull-token gemv sweep: %.0f MB of f32 weights resident\n", total / 1048576.0);
        for (t = 0; t < tokens; ++t) {
            t0 = now_ms();
            for (L = 0; L < NL; ++L) for (i = 0; i < NS; ++i) CK(mcGemvF32(w[L][i], x, y, R[i], C[i]));
            CK(mcGemvF32(lm, x, y, 49152, 576));
            CK(mcSynchronize());
            ms = now_ms() - t0;
            printf("  token %d: %.1f ms  (%.1f tok/s upper bound, gemv only, f32)\n", t, ms, 1000.0 / ms);
        }
        printf("  f16 weights would halve the bytes; Q8 ~ quarter.\n");
        for (L = 0; L < NL; ++L) for (i = 0; i < NS; ++i) mcFree(w[L][i]);
        mcFree(lm); mcFree(x); mcFree(y); free(hbuf);
    }
    mcShutdown();
    return 0;
}
