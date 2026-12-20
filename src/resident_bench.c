/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mycuda.h"
#include <stdio.h>
#include <stdlib.h>
#include <windows.h>

static double now_ms(void) {
    LARGE_INTEGER freq, tick;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&tick);
    return (double)tick.QuadPart * 1000.0 / (double)freq.QuadPart;
}

static int check(mcError_t error, const char* operation) {
    if (error == MC_SUCCESS) return 0;
    fprintf(stderr, "%s failed: %d (%s)\n",
            operation, (int)error, mcGetLastErrorString());
    return 1;
}

int main(int argc, char** argv) {
    int n = argc > 1 ? atoi(argv[1]) : 1024;
    int iterations = argc > 2 ? atoi(argv[2]) : 20;
    size_t count, bytes;
    float *host_a = NULL, *host_b = NULL, *host_c = NULL;
    void *device_a = NULL, *device_b = NULL, *device_c = NULL;
    mcError_t error;
    double h2d_start, h2d_ms, kernel_start, kernel_total_ms;
    double d2h_start, d2h_ms, average_ms, gflops, amortized_ms;
    size_t i;

    if (n < 16 || iterations < 1) {
        fprintf(stderr, "Usage: resident_bench [N>=16] [iterations>=1]\n");
        return 1;
    }

    count = (size_t)n * (size_t)n;
    bytes = count * sizeof(float);
    host_a = (float*)malloc(bytes);
    host_b = (float*)malloc(bytes);
    host_c = (float*)malloc(bytes);
    if (!host_a || !host_b || !host_c) {
        fprintf(stderr, "host allocation failed\n");
        free(host_a); free(host_b); free(host_c);
        return 1;
    }
    for (i = 0; i < count; ++i) {
        host_a[i] = 0.01f;
        host_b[i] = 0.02f;
        host_c[i] = 0.0f;
    }

    error = mcInit();
    if (check(error, "mcInit")) goto done;
    error = mcMalloc(&device_a, bytes);
    if (check(error, "mcMalloc(A)")) goto done;
    error = mcMalloc(&device_b, bytes);
    if (check(error, "mcMalloc(B)")) goto done;
    error = mcMalloc(&device_c, bytes);
    if (check(error, "mcMalloc(C)")) goto done;

    h2d_start = now_ms();
    error = mcMemcpyHostToDevice(device_a, host_a, bytes);
    if (check(error, "H2D(A)")) goto done;
    error = mcMemcpyHostToDevice(device_b, host_b, bytes);
    if (check(error, "H2D(B)")) goto done;
    h2d_ms = now_ms() - h2d_start;

    error = mcMatMulF32Variant(device_a, device_b, device_c, n,
                               MC_MATMUL_TILED);
    if (check(error, "warmup matmul")) goto done;
    error = mcSynchronize();
    if (check(error, "warmup synchronize")) goto done;

    kernel_start = now_ms();
    for (i = 0; i < (size_t)iterations; ++i) {
        error = mcMatMulF32Variant(device_a, device_b, device_c, n,
                                   MC_MATMUL_TILED);
        if (check(error, "matmul")) goto done;
        error = mcSynchronize();
        if (check(error, "kernel synchronize")) goto done;
    }
    kernel_total_ms = now_ms() - kernel_start;

    d2h_start = now_ms();
    error = mcMemcpyDeviceToHost(host_c, device_c, bytes);
    if (check(error, "D2H(C)")) goto done;
    d2h_ms = now_ms() - d2h_start;

    average_ms = kernel_total_ms / (double)iterations;
    gflops = (2.0 * (double)n * (double)n * (double)n / 1e9)
             / (average_ms / 1e3);
    amortized_ms = (h2d_ms + kernel_total_ms + d2h_ms)
                   / (double)iterations;

    printf("N=%d iterations=%d | H2D=%.3f ms | "
           "kernel_avg=%.3f ms (%.2f GFLOP/s) | "
           "D2H_once=%.3f ms | amortized=%.3f ms\n",
           n, iterations, h2d_ms, average_ms, gflops, d2h_ms,
           amortized_ms);

done:
    mcFree(device_a);
    mcFree(device_b);
    mcFree(device_c);
    free(host_a); free(host_b); free(host_c);
    mcShutdown();
    return error == MC_SUCCESS ? 0 : 1;
}
