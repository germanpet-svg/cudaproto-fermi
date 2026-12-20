/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "mycuda.h"
#include <stdio.h>
#include <stdlib.h>
#include <math.h>

#define CHECK(call)                                                          \
    do {                                                                     \
        mcError_t e_ = (call);                                               \
        if (e_ != MC_SUCCESS) {                                              \
            printf("FAIL: %s -> %d (%s)\n", #call, (int)e_, mcGetLastErrorString()); \
            return 1;                                                        \
        }                                                                    \
    } while (0)

int main(void) {
    mcDeviceInfo info;
    int i, n = 1 << 20, bad = 0;
    size_t bytes = (size_t)n * sizeof(float);
    float *ha, *hb, *hc;
    void *da = NULL, *db = NULL, *dc = NULL;

    /* 1) original round-trip test */
    {
        float h_in[4] = {1.0f, 2.0f, 3.0f, 4.0f};
        float h_out[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        void* d_buf = NULL;
        CHECK(mcMalloc(&d_buf, sizeof(h_in)));
        CHECK(mcMemcpyHostToDevice(d_buf, h_in, sizeof(h_in)));
        CHECK(mcMemcpyDeviceToHost(h_out, d_buf, sizeof(h_in)));
        CHECK(mcFree(d_buf));
        printf("Backend: %s | %.1f %.1f %.1f %.1f\n", mcGetBackendName(),
               h_out[0], h_out[1], h_out[2], h_out[3]);
    }

    mcGetDeviceInfo(&info);
    printf("Init   : %s\n", mcGetInitMessage());
    if (info.gpu_active)
        printf("Device : %s | sm_%d%d | %llu MB | driver CUDA %d.%d\n",
               info.name, info.cc_major, info.cc_minor,
               (unsigned long long)(info.total_mem >> 20),
               info.driver_version / 1000, (info.driver_version % 1000) / 10);

    /* 2) real kernel: c = a + b over 1M floats */
    ha = (float*)malloc(bytes); hb = (float*)malloc(bytes); hc = (float*)malloc(bytes);
    if (!ha || !hb || !hc) { printf("FAIL: host malloc\n"); return 1; }
    for (i = 0; i < n; ++i) { ha[i] = (float)i; hb[i] = 2.0f * (float)i; hc[i] = -1.0f; }

    CHECK(mcMalloc(&da, bytes));
    CHECK(mcMalloc(&db, bytes));
    CHECK(mcMalloc(&dc, bytes));
    CHECK(mcMemcpyHostToDevice(da, ha, bytes));
    CHECK(mcMemcpyHostToDevice(db, hb, bytes));
    CHECK(mcVecAddF32(da, db, dc, n));
    CHECK(mcSynchronize());
    CHECK(mcMemcpyDeviceToHost(hc, dc, bytes));

    for (i = 0; i < n; ++i)
        if (fabsf(hc[i] - 3.0f * (float)i) > 1e-3f) { if (++bad <= 5) printf("  mismatch at %d: %f\n", i, hc[i]); }

    printf("vec_add %d elements on %s: %s\n", n, info.gpu_active ? "GPU" : "CPU", bad ? "MISMATCH" : "OK");

    mcFree(da); mcFree(db); mcFree(dc);
    free(ha); free(hb); free(hc);
    mcShutdown();
    return bad ? 2 : 0;
}
