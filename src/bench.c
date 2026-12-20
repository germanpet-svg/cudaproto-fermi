/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * bench.c - GPU vs CPU on 5 workloads, each verified against a CPU reference.
 * Usage: bench [matmul_N] [mandelbrot_width]      (defaults: 512, 1280)
 * Also writes mandelbrot.bmp (computed by whichever backend is active).
 *
 * CPU baseline = plain single-threaded C, no SIMD, no threads. Speed-ups are against that.
 */
#define _CRT_SECURE_NO_WARNINGS
#include "mycuda.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifdef _WIN32
  #include <windows.h>
  static double now_ms(void) {
      LARGE_INTEGER f, c;
      QueryPerformanceFrequency(&f); QueryPerformanceCounter(&c);
      return (double)c.QuadPart * 1000.0 / (double)f.QuadPart;
  }
#else
  #include <time.h>
  static double now_ms(void) {
      struct timespec ts;
      clock_gettime(CLOCK_MONOTONIC, &ts);
      return ts.tv_sec * 1000.0 + ts.tv_nsec / 1e6;
  }
#endif

typedef struct {
    const char* name;
    double cpu_ms;
    double gpu_ms;        /* kernel only (best of 3, synchronised) */
    double gpu_xfer_ms;   /* upload + kernel + download, one pass */
    int    pass;
    char   note[200];
} result_t;

#define MAX_RESULTS 8
static result_t g_res[MAX_RESULTS];
static int g_nres = 0;

static result_t* new_result(const char* name) {
    result_t* r = &g_res[g_nres++];
    memset(r, 0, sizeof(*r));
    r->name = name;
    r->gpu_ms = r->gpu_xfer_ms = -1.0;
    return r;
}

static void fail_gpu(result_t* r, mcError_t e) {
    r->pass = 0;
    snprintf(r->note, sizeof(r->note), "GPU error %d: %s", (int)e, mcGetLastErrorString());
}

/* run `call` 3 times, synchronised, keep the best time in ms; `e` receives any error */
#define BEST3(ms, e, call)                                                   \
    do {                                                                     \
        int r_; double best_ = 1e30;                                         \
        (e) = MC_SUCCESS;                                                    \
        for (r_ = 0; r_ < 3 && (e) == MC_SUCCESS; ++r_) {                    \
            double t0_ = now_ms(), t_;                                       \
            (e) = (call);                                                    \
            if ((e) == MC_SUCCESS) (e) = mcSynchronize();                    \
            t_ = now_ms() - t0_;                                             \
            if (t_ < best_) best_ = t_;                                      \
        }                                                                    \
        (ms) = best_;                                                        \
    } while (0)

/* ------------------------------------------------------------------ vec_add */
static void test_vecadd(int n) {
    result_t* r = new_result("vec_add");
    size_t bytes = (size_t)n * sizeof(float);
    float *a = malloc(bytes), *b = malloc(bytes), *ref = malloc(bytes), *out = malloc(bytes);
    void *da = NULL, *db = NULL, *dc = NULL;
    mcError_t e;
    double t0;
    int i, bad = 0;
    if (!a || !b || !ref || !out) { snprintf(r->note, sizeof(r->note), "host malloc failed"); goto done; }
    for (i = 0; i < n; ++i) { a[i] = (float)(i % 1000); b[i] = 0.5f * (float)(i % 777); }

    t0 = now_ms();
    for (i = 0; i < n; ++i) ref[i] = a[i] + b[i];
    r->cpu_ms = now_ms() - t0;

    if ((e = mcMalloc(&da, bytes)) || (e = mcMalloc(&db, bytes)) || (e = mcMalloc(&dc, bytes))) { fail_gpu(r, e); goto done; }
    t0 = now_ms();
    if ((e = mcMemcpyHostToDevice(da, a, bytes)) || (e = mcMemcpyHostToDevice(db, b, bytes)) ||
        (e = mcVecAddF32(da, db, dc, n)) || (e = mcSynchronize()) || (e = mcMemcpyDeviceToHost(out, dc, bytes))) { fail_gpu(r, e); goto done; }
    r->gpu_xfer_ms = now_ms() - t0;
    for (i = 0; i < n; ++i) if (out[i] != ref[i]) ++bad;
    BEST3(r->gpu_ms, e, mcVecAddF32(da, db, dc, n));
    if (e) { fail_gpu(r, e); goto done; }
    r->pass = (bad == 0);
    snprintf(r->note, sizeof(r->note), "%d mismatches; GPU %.1f GB/s", bad, 3.0 * bytes / (r->gpu_ms * 1e6));
done:
    mcFree(da); mcFree(db); mcFree(dc); free(a); free(b); free(ref); free(out);
}

/* -------------------------------------------------------------------- saxpy */
static void test_saxpy(int n) {
    result_t* r = new_result("saxpy");
    size_t bytes = (size_t)n * sizeof(float);
    float *x = malloc(bytes), *y = malloc(bytes), *ref = malloc(bytes), *out = malloc(bytes);
    const float alpha = 2.5f;
    void *dx = NULL, *dy = NULL;
    mcError_t e;
    double t0, maxerr = 0.0;
    int i;
    if (!x || !y || !ref || !out) { snprintf(r->note, sizeof(r->note), "host malloc failed"); goto done; }
    for (i = 0; i < n; ++i) { x[i] = (float)(i % 100) * 0.25f; y[i] = (float)(i % 33); }

    t0 = now_ms();
    for (i = 0; i < n; ++i) ref[i] = alpha * x[i] + y[i];
    r->cpu_ms = now_ms() - t0;

    if ((e = mcMalloc(&dx, bytes)) || (e = mcMalloc(&dy, bytes))) { fail_gpu(r, e); goto done; }
    t0 = now_ms();
    if ((e = mcMemcpyHostToDevice(dx, x, bytes)) || (e = mcMemcpyHostToDevice(dy, y, bytes)) ||
        (e = mcSaxpyF32(n, alpha, dx, dy)) || (e = mcSynchronize()) || (e = mcMemcpyDeviceToHost(out, dy, bytes))) { fail_gpu(r, e); goto done; }
    r->gpu_xfer_ms = now_ms() - t0;
    for (i = 0; i < n; ++i) { double d = fabs((double)out[i] - (double)ref[i]); if (d > maxerr) maxerr = d; }
    BEST3(r->gpu_ms, e, mcSaxpyF32(n, alpha, dx, dy));
    if (e) { fail_gpu(r, e); goto done; }
    r->pass = (maxerr < 1e-3);
    snprintf(r->note, sizeof(r->note), "max abs err %.2g; GPU %.1f GB/s", maxerr, 3.0 * bytes / (r->gpu_ms * 1e6));
done:
    mcFree(dx); mcFree(dy); free(x); free(y); free(ref); free(out);
}

/* ------------------------------------------------------------------- reduce */
static void test_reduce(int n) {
    result_t* r = new_result("reduce_sum");
    size_t bytes = (size_t)n * sizeof(float);
    float* x = malloc(bytes);
    void* dx = NULL;
    float got = 0.0f;
    double ref = 0.0, t0;
    mcError_t e;
    int i;
    if (!x) { snprintf(r->note, sizeof(r->note), "host malloc failed"); goto done; }
    /* small integers whose total stays below 2^24: every float partial sum is exact in ANY
     * order, so the GPU's atomic-add order cannot change the result (only n <= ~16M works). */
    for (i = 0; i < n; ++i) x[i] = (float)(i % 3);

    t0 = now_ms();
    for (i = 0; i < n; ++i) ref += x[i];
    r->cpu_ms = now_ms() - t0;

    if ((e = mcMalloc(&dx, bytes))) { fail_gpu(r, e); goto done; }
    t0 = now_ms();
    if ((e = mcMemcpyHostToDevice(dx, x, bytes)) || (e = mcReduceSumF32(dx, n, &got))) { fail_gpu(r, e); goto done; }
    r->gpu_xfer_ms = now_ms() - t0;
    BEST3(r->gpu_ms, e, mcReduceSumF32(dx, n, &got));
    if (e) { fail_gpu(r, e); goto done; }
    r->pass = (fabs((double)got - ref) <= 1e-6 * fabs(ref));
    snprintf(r->note, sizeof(r->note), "gpu=%.1f cpu=%.1f", got, ref);
done:
    mcFree(dx); free(x);
}

/* ------------------------------------------------------------------- matmul */
static void test_matmul_variant(int N, const char* name, mcMatMulVariant variant) {
    result_t* r = new_result(name);
    size_t cnt = (size_t)N * N, bytes = cnt * sizeof(float);
    float *A = malloc(bytes), *B = malloc(bytes), *ref = malloc(bytes), *out = malloc(bytes);
    void *dA = NULL, *dB = NULL, *dC = NULL;
    mcError_t e;
    double t0, maxrel = 0.0, flops = 2.0 * N * (double)N * N;
    size_t i; int ii, j, k;
    if (!A || !B || !ref || !out) { snprintf(r->note, sizeof(r->note), "host malloc failed"); goto done; }
    for (i = 0; i < cnt; ++i) { A[i] = (float)((i * 7) % 11) / 11.0f; B[i] = (float)((i * 5) % 13) / 13.0f; }

    t0 = now_ms();
    for (ii = 0; ii < N; ++ii) {                       /* i-k-j order: the cache-friendly CPU baseline */
        for (j = 0; j < N; ++j) ref[(size_t)ii * N + j] = 0.0f;
        for (k = 0; k < N; ++k) {
            float aik = A[(size_t)ii * N + k];
            for (j = 0; j < N; ++j) ref[(size_t)ii * N + j] += aik * B[(size_t)k * N + j];
        }
    }
    r->cpu_ms = now_ms() - t0;

    if ((e = mcMalloc(&dA, bytes)) || (e = mcMalloc(&dB, bytes)) || (e = mcMalloc(&dC, bytes))) { fail_gpu(r, e); goto done; }
    t0 = now_ms();
    if ((e = mcMemcpyHostToDevice(dA, A, bytes)) || (e = mcMemcpyHostToDevice(dB, B, bytes)) ||
        (e = mcMatMulF32Variant(dA, dB, dC, N, variant)) || (e = mcSynchronize()) ||
        (e = mcMemcpyDeviceToHost(out, dC, bytes))) { fail_gpu(r, e); goto done; }
    r->gpu_xfer_ms = now_ms() - t0;
    for (i = 0; i < cnt; ++i) {
        double d = fabs((double)out[i] - (double)ref[i]) / (fabs((double)ref[i]) > 1.0 ? fabs((double)ref[i]) : 1.0);
        if (d > maxrel) maxrel = d;
    }
    BEST3(r->gpu_ms, e, mcMatMulF32Variant(dA, dB, dC, N, variant));
    if (e) { fail_gpu(r, e); goto done; }
    r->pass = (maxrel < 1e-3);
    snprintf(r->note, sizeof(r->note), "N=%d, max rel err %.2g; CPU %.2f GFLOP/s, GPU %.2f GFLOP/s",
             N, maxrel, flops / (r->cpu_ms * 1e6), flops / (r->gpu_ms * 1e6));
done:
    mcFree(dA); mcFree(dB); mcFree(dC); free(A); free(B); free(ref); free(out);
}

static void test_matmul(int N) {
    test_matmul_variant(N, "matmul_auto", MC_MATMUL_AUTO);
    test_matmul_variant(N, "matmul_naive", MC_MATMUL_NAIVE);
    test_matmul_variant(N, "matmul_tiled", MC_MATMUL_TILED);
}

/* --------------------------------------------------------------- mandelbrot */
static void write_bmp(const char* path, const int* it, int w, int h, int maxit) {
    FILE* f = fopen(path, "wb");
    unsigned char hdr[54] = {0}, *row;
    int pad = (4 - (w * 3) % 4) % 4, y, x;
    unsigned size = 54u + (unsigned)((w * 3 + pad) * h);
    if (!f) return;
    hdr[0] = 'B'; hdr[1] = 'M';
    hdr[2] = size & 255; hdr[3] = (size >> 8) & 255; hdr[4] = (size >> 16) & 255; hdr[5] = (size >> 24) & 255;
    hdr[10] = 54; hdr[14] = 40;
    hdr[18] = w & 255; hdr[19] = (w >> 8) & 255; hdr[20] = (w >> 16) & 255;
    hdr[22] = h & 255; hdr[23] = (h >> 8) & 255; hdr[24] = (h >> 16) & 255;
    hdr[26] = 1; hdr[28] = 24;
    fwrite(hdr, 1, 54, f);
    row = (unsigned char*)calloc((size_t)(w * 3 + pad), 1);
    if (row) {
        for (y = h - 1; y >= 0; --y) {                     /* BMP rows are bottom-up */
            for (x = 0; x < w; ++x) {
                int v = it[(size_t)y * w + x];
                unsigned char* p = row + 3 * x;            /* B, G, R */
                if (v >= maxit) { p[0] = p[1] = p[2] = 0; }
                else {
                    float t = (float)v * 0.12f;
                    p[2] = (unsigned char)(128.0f + 127.0f * sinf(t));
                    p[1] = (unsigned char)(128.0f + 127.0f * sinf(t + 2.1f));
                    p[0] = (unsigned char)(128.0f + 127.0f * sinf(t + 4.2f));
                }
            }
            fwrite(row, 1, (size_t)(w * 3 + pad), f);
        }
        free(row);
    }
    fclose(f);
}

static void test_mandelbrot(int W) {
    result_t* r = new_result("mandelbrot");
    const int H = W * 9 / 16, MAXIT = 600;
    const float dx = 3.0f / (float)W, dy = dx, x0 = -2.2f, y0 = -0.5f * dx * (float)H;
    size_t cnt = (size_t)W * H, bytes = cnt * sizeof(int);
    int *ref = malloc(bytes), *out = malloc(bytes);
    void* d = NULL;
    mcError_t e;
    double t0;
    int px, py, bad = 0;
    size_t i;
    if (!ref || !out) { snprintf(r->note, sizeof(r->note), "host malloc failed"); goto done; }

    t0 = now_ms();
    for (py = 0; py < H; ++py)
        for (px = 0; px < W; ++px) {
            float cx = x0 + (float)px * dx, cy = y0 + (float)py * dy, zr = 0.0f, zi = 0.0f;
            int it = 0;
            while (it < MAXIT) {
                float zr2 = zr * zr, zi2 = zi * zi, t;
                if (zr2 + zi2 > 4.0f) break;
                t = zr2 - zi2 + cx;
                zi = (zr * zi + zr * zi) + cy;
                zr = t;
                ++it;
            }
            ref[(size_t)py * W + px] = it;
        }
    r->cpu_ms = now_ms() - t0;

    if ((e = mcMalloc(&d, bytes))) { fail_gpu(r, e); goto done; }
    t0 = now_ms();
    if ((e = mcMandelbrot(d, W, H, MAXIT, x0, y0, dx, dy)) || (e = mcSynchronize()) || (e = mcMemcpyDeviceToHost(out, d, bytes))) { fail_gpu(r, e); goto done; }
    r->gpu_xfer_ms = now_ms() - t0;
    for (i = 0; i < cnt; ++i) if (out[i] != ref[i]) ++bad;
    BEST3(r->gpu_ms, e, mcMandelbrot(d, W, H, MAXIT, x0, y0, dx, dy));
    if (e) { fail_gpu(r, e); goto done; }
    r->pass = (bad <= (int)(cnt / 1000));                  /* allow 0.1% boundary pixels to differ */
    snprintf(r->note, sizeof(r->note), "%dx%d, %d iters max, %d px differ -> mandelbrot.bmp", W, H, MAXIT, bad);
    write_bmp("mandelbrot.bmp", out, W, H, MAXIT);
done:
    mcFree(d); free(ref); free(out);
}

/* --------------------------------------------------------------------- main */
int main(int argc, char** argv) {
    int N = (argc > 1) ? atoi(argv[1]) : 512;
    int W = (argc > 2) ? atoi(argv[2]) : 1280;
    int i, failures = 0;
    mcDeviceInfo info;
    float warm = 0.0f;
    void* tmp = NULL;

    if (N < 16) N = 16;
    if (W < 64) W = 64;

    mcGetDeviceInfo(&info);
    printf("Backend: %s\nInit   : %s\nKernels:\n%s\n", mcGetBackendName(), mcGetInitMessage(), mcGetKernelReport());

    /* warm-up so first-launch overhead does not pollute the first row */
    if (mcMalloc(&tmp, 4096) == MC_SUCCESS) { mcReduceSumF32(tmp, 16, &warm); mcFree(tmp); }

    test_vecadd(1 << 23);
    test_saxpy(1 << 23);
    test_reduce(1 << 23);
    test_matmul(N);
    test_mandelbrot(W);

    if (!info.gpu_active)
        printf("NOTE: no GPU in use - the \"GPU\" columns below are the CPU fallback, so speed-ups mean nothing.\n");
    printf("%-11s %10s %12s %14s %9s %9s  %s\n",
           "test", "CPU ms", "GPU kern ms", "GPU +xfer ms", "x kern", "x +xfer", "check");
    for (i = 0; i < g_nres; ++i) {
        result_t* r = &g_res[i];
        if (r->gpu_ms > 0 && r->gpu_xfer_ms > 0)
            printf("%-11s %10.1f %12.2f %14.2f %8.1fx %8.1fx  %s  (%s)\n", r->name, r->cpu_ms, r->gpu_ms,
                   r->gpu_xfer_ms, r->cpu_ms / r->gpu_ms, r->cpu_ms / r->gpu_xfer_ms, r->pass ? "PASS" : "FAIL", r->note);
        else
            printf("%-11s %10.1f %12s %14s %9s %9s  %s  (%s)\n", r->name, r->cpu_ms, "-", "-", "-", "-",
                   r->pass ? "PASS" : "FAIL", r->note);
        if (!r->pass) ++failures;
    }
    printf("\n%s\n", failures ? "Some tests FAILED (see notes above and 'Kernels' list)." : "All tests passed.");
    mcShutdown();
    return failures ? 2 : 0;
}
