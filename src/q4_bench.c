/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/* q4_bench: Q4_0 GEMV correctness + bandwidth with LFM3-1.7B shapes, then one full token sweep.
 * LFM3-1.7B: 24 layers (13 conv, 5 sliding attn, 6 global attn), d=2048, ffn=7680, 16 q heads,
 * 4 kv heads x 128, vocab 128000 (tied lm_head).   Usage: q4_bench [tokens=5]
 */
#include "mycuda.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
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
static unsigned short f2h(float f) {            /* round-to-nearest-even-ish, normals only (scales are small positives) */
    unsigned b; unsigned short r; int e;
    memcpy(&b, &f, 4);
    e = (int)((b >> 23) & 255) - 127 + 15;
    if (e <= 0) return 0;
    if (e >= 31) return 0x7BFF;
    r = (unsigned short)(((b >> 31) << 15) | ((unsigned)e << 10) | ((b >> 13) & 1023));
    return r;
}
static float h2f(unsigned short h) {
    unsigned e = (h >> 10) & 31, m = h & 1023, bits;
    float v;
    if (e == 0) return 0.0f;
    bits = ((unsigned)(h >> 15) << 31) | ((e + 112u) << 23) | (m << 13);
    memcpy(&v, &bits, 4);
    return v;
}

/* build random ggml-layout Q4_0 blocks (18 B each) */
static unsigned char* make_blocks(size_t nb) {
    unsigned char* b = (unsigned char*)malloc(nb * 18);
    size_t i; int j;
    for (i = 0; i < nb; ++i) {
        unsigned short h = f2h(0.002f + 0.01f * (float)rand() / RAND_MAX);
        b[18 * i] = (unsigned char)(h & 255); b[18 * i + 1] = (unsigned char)(h >> 8);
        for (j = 0; j < 16; ++j) b[18 * i + 2 + j] = (unsigned char)(rand() & 255);
    }
    return b;
}

static void check_shape(int rows, int cols, int iters) {
    size_t nb = (size_t)rows * (cols / 32);
    unsigned char* blk = make_blocks(nb);
    unsigned char* hd = (unsigned char*)malloc(nb * 2);
    unsigned char* hq = (unsigned char*)malloc(nb * 16);
    float* hx = (float*)malloc((size_t)cols * 4);
    float* hy = (float*)malloc((size_t)rows * 4);
    void *dq, *dd, *dx, *dy;
    int r, c, j, it, bad = 0;
    double maxerr = 0, t0, ms, bytes = (double)nb * 18;
    for (c = 0; c < cols; ++c) hx[c] = frand();
    mcRepackQ4_0(blk, nb, hd, hq);
    CK(mcMalloc(&dq, nb * 16)); CK(mcMalloc(&dd, nb * 2)); CK(mcMalloc(&dx, (size_t)cols * 4)); CK(mcMalloc(&dy, (size_t)rows * 4));
    CK(mcMemcpyHostToDevice(dq, hq, nb * 16)); CK(mcMemcpyHostToDevice(dd, hd, nb * 2));
    CK(mcMemcpyHostToDevice(dx, hx, (size_t)cols * 4));
    CK(mcGemvQ4_0F32(dq, dd, dx, dy, rows, cols)); CK(mcSynchronize());
    CK(mcMemcpyDeviceToHost(hy, dy, (size_t)rows * 4));
    for (r = 0; r < rows; ++r) {          /* reference straight from the original ggml layout */
        double ref = 0, scale = 0, e; int b;
        for (b = 0; b < cols / 32; ++b) {
            const unsigned char* p = blk + 18 * ((size_t)r * (cols / 32) + b);
            float d = h2f((unsigned short)(p[0] | (p[1] << 8))); double s = 0;
            for (j = 0; j < 16; ++j) {
                s += (double)((p[2 + j] & 15) - 8) * hx[b * 32 + j];
                s += (double)((p[2 + j] >> 4) - 8) * hx[b * 32 + 16 + j];
                scale += fabs((double)((p[2 + j] & 15) - 8) * hx[b * 32 + j]) * d;
            }
            ref += d * s;
        }
        e = fabs(ref - hy[r]) / (scale * 0.1 + 1e-3);
        if (e > maxerr) maxerr = e;
        if (e > 1e-3) ++bad;
    }
    t0 = now_ms();
    for (it = 0; it < iters; ++it) CK(mcGemvQ4_0F32(dq, dd, dx, dy, rows, cols));
    CK(mcSynchronize());
    ms = (now_ms() - t0) / iters;
    printf("q4_0 gemv %6d x %-5d %8.3f ms  %6.2f GB/s  err=%.1e %s\n", rows, cols, ms,
           bytes / (ms * 1e-3) / 1e9, maxerr, bad ? "<<< MISMATCH" : "OK");
    mcFree(dq); mcFree(dd); mcFree(dx); mcFree(dy);
    free(blk); free(hd); free(hq); free(hx); free(hy);
}

typedef struct { void *q, *d; int rows, cols; } QW;

int main(int argc, char** argv) {
    int tokens = argc > 1 ? atoi(argv[1]) : 5;
    mcDeviceInfo di;
    int L, t, i;
    double t0, ms;

    CK(mcInit()); CK(mcGetDeviceInfo(&di));
    printf("%s | %s | %llu MB\n%s\n", mcGetBackendName(), di.name, (unsigned long long)(di.total_mem >> 20), mcGetKernelReport());

    check_shape(2048, 2048, 20);
    check_shape(6144, 2048, 20);
    check_shape(7680, 2048, 20);
    check_shape(2048, 7680, 20);
    check_shape(512, 2048, 50);
    check_shape(128000, 2048, 5);

    {   /* one token: per layer matrices, all real sizes, resident */
        const int is_attn[24] = {0,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,0};
        QW lw[24][8]; int nw[24];
        QW lm; void *x, *y;
        size_t maxnb = (size_t)128000 * 64, total = 0;
        unsigned char* blk = make_blocks(maxnb);
        unsigned char* hd = (unsigned char*)malloc(maxnb * 2);
        unsigned char* hq = (unsigned char*)malloc(maxnb * 16);
        float* hx = (float*)malloc(7680 * 4);
        mcRepackQ4_0(blk, maxnb, hd, hq);
        for (i = 0; i < 7680; ++i) hx[i] = frand();
        for (L = 0; L < 24; ++L) {
            int R[8], C[8], n = 0, k;
            if (is_attn[L]) { R[n]=2048; C[n++]=2048; R[n]=512; C[n++]=2048; R[n]=512; C[n++]=2048; R[n]=2048; C[n++]=2048; }
            else            { R[n]=6144; C[n++]=2048; R[n]=2048; C[n++]=2048; }
            R[n]=7680; C[n++]=2048; R[n]=7680; C[n++]=2048; R[n]=2048; C[n++]=7680;
            nw[L] = n;
            for (k = 0; k < n; ++k) {
                size_t nb = (size_t)R[k] * (C[k] / 32);
                lw[L][k].rows = R[k]; lw[L][k].cols = C[k];
                CK(mcMalloc(&lw[L][k].q, nb * 16)); CK(mcMalloc(&lw[L][k].d, nb * 2));
                CK(mcMemcpyHostToDevice(lw[L][k].q, hq, nb * 16)); CK(mcMemcpyHostToDevice(lw[L][k].d, hd, nb * 2));
                total += nb * 18;
            }
        }
        lm.rows = 128000; lm.cols = 2048;
        CK(mcMalloc(&lm.q, maxnb * 16)); CK(mcMalloc(&lm.d, maxnb * 2));
        CK(mcMemcpyHostToDevice(lm.q, hq, maxnb * 16)); CK(mcMemcpyHostToDevice(lm.d, hd, maxnb * 2));
        total += maxnb * 18;
        CK(mcMalloc(&x, 7680 * 4)); CK(mcMalloc(&y, 128000 * 4)); CK(mcMemcpyHostToDevice(x, hx, 7680 * 4));
        printf("\nfull-token Q4_0 gemv sweep: %.0f MB of weights resident\n", total / 1048576.0);
        for (t = 0; t < tokens; ++t) {
            int k;
            t0 = now_ms();
            for (L = 0; L < 24; ++L) for (k = 0; k < nw[L]; ++k)
                CK(mcGemvQ4_0F32(lw[L][k].q, lw[L][k].d, x, y, lw[L][k].rows, lw[L][k].cols));
            CK(mcGemvQ4_0F32(lm.q, lm.d, x, y, lm.rows, lm.cols));
            CK(mcSynchronize());
            ms = now_ms() - t0;
            printf("  token %d: %.1f ms  (%.1f tok/s upper bound, gemv only)\n", t, ms, 1000.0 / ms);
        }
        free(blk); free(hd); free(hq); free(hx);
    }
    mcShutdown();
    return 0;
}
