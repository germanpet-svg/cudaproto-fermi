/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/*
 * cudaproto v0.3 - CUDA Driver API backend loaded at run time, with CPU fallback.
 *
 * Works on a GeForce GT 620 (Fermi, sm_21) without an old toolkit:
 *   - The driver (nvcuda.dll, 391.35) still exposes the CUDA Driver API for Fermi.
 *   - Modern nvcc cannot emit sm_2x code, but the driver JIT-compiles PTX itself.
 *     So every kernel is embedded as hand-written PTX text (target sm_20) and loaded
 *     with cuModuleLoadDataEx. No CUDA toolkit is needed to build or run.
 *   - Each kernel lives in its own module, so one bad PTX does not disable the others.
 */
#define _CRT_SECURE_NO_WARNINGS
#include "mycuda.h"
#include <limits.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifdef _WIN32
  #include <windows.h>
  typedef HMODULE mc_lib_t;
  #define MC_DLOPEN(n)   LoadLibraryA(n)
  #define MC_DLSYM(h, s) ((void*)GetProcAddress((h), (s)))
  #define MC_DLCLOSE(h)  FreeLibrary(h)
  #define MC_CUDA_LIB    "nvcuda.dll"
  #define MC_CUDAAPI     __stdcall
#else
  #include <dlfcn.h>
  typedef void* mc_lib_t;
  #define MC_DLOPEN(n)   dlopen((n), RTLD_NOW)
  #define MC_DLSYM(h, s) dlsym((h), (s))
  #define MC_DLCLOSE(h)  dlclose(h)
  #define MC_CUDA_LIB    "libcuda.so.1"
  #define MC_CUDAAPI
#endif

#define MC_THREAD_LOCAL __thread

/* ---- minimal Driver API declarations (no cuda.h needed) ---- */
#if defined(_WIN64) || defined(__LP64__)
  typedef unsigned long long mc_devptr;
  #define MC_ADDR_BITS 64
#else
  typedef unsigned int mc_devptr;
  #define MC_ADDR_BITS 32
#endif

#define CU_ATTR_CC_MAJOR 75
#define CU_ATTR_CC_MINOR 76
#define CU_JIT_ERROR_LOG_BUFFER 5
#define CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES 6

typedef int (MC_CUDAAPI *pf_cuInit)(unsigned int);
typedef int (MC_CUDAAPI *pf_cuDriverGetVersion)(int*);
typedef int (MC_CUDAAPI *pf_cuDeviceGetCount)(int*);
typedef int (MC_CUDAAPI *pf_cuDeviceGet)(int*, int);
typedef int (MC_CUDAAPI *pf_cuDeviceGetName)(char*, int, int);
typedef int (MC_CUDAAPI *pf_cuDeviceGetAttribute)(int*, int, int);
typedef int (MC_CUDAAPI *pf_cuDeviceTotalMem)(size_t*, int);
typedef int (MC_CUDAAPI *pf_cuCtxCreate)(void**, unsigned int, int);
typedef int (MC_CUDAAPI *pf_cuCtxDestroy)(void*);
typedef int (MC_CUDAAPI *pf_cuCtxSetCurrent)(void*);
typedef int (MC_CUDAAPI *pf_cuCtxSynchronize)(void);
typedef int (MC_CUDAAPI *pf_cuMemAlloc)(mc_devptr*, size_t);
typedef int (MC_CUDAAPI *pf_cuMemFree)(mc_devptr);
typedef int (MC_CUDAAPI *pf_cuMemcpyHtoD)(mc_devptr, const void*, size_t);
typedef int (MC_CUDAAPI *pf_cuMemcpyDtoH)(void*, mc_devptr, size_t);
typedef int (MC_CUDAAPI *pf_cuModuleLoadDataEx)(void**, const void*, unsigned int, int*, void**);
typedef int (MC_CUDAAPI *pf_cuModuleGetFunction)(void**, void*, const char*);
typedef int (MC_CUDAAPI *pf_cuModuleUnload)(void*);
typedef int (MC_CUDAAPI *pf_cuLaunchKernel)(void*, unsigned, unsigned, unsigned,
                                            unsigned, unsigned, unsigned,
                                            unsigned, void*, void**, void**);
typedef int (MC_CUDAAPI *pf_cuGetErrorString)(int, const char**);

static struct {
    pf_cuInit               cuInit;
    pf_cuDriverGetVersion   cuDriverGetVersion;
    pf_cuDeviceGetCount     cuDeviceGetCount;
    pf_cuDeviceGet          cuDeviceGet;
    pf_cuDeviceGetName      cuDeviceGetName;
    pf_cuDeviceGetAttribute cuDeviceGetAttribute;
    pf_cuDeviceTotalMem     cuDeviceTotalMem;
    pf_cuCtxCreate          cuCtxCreate;
    pf_cuCtxDestroy         cuCtxDestroy;
    pf_cuCtxSetCurrent      cuCtxSetCurrent;
    pf_cuCtxSynchronize     cuCtxSynchronize;
    pf_cuMemAlloc           cuMemAlloc;
    pf_cuMemFree            cuMemFree;
    pf_cuMemcpyHtoD         cuMemcpyHtoD;
    pf_cuMemcpyDtoH         cuMemcpyDtoH;
    pf_cuModuleLoadDataEx   cuModuleLoadDataEx;
    pf_cuModuleGetFunction  cuModuleGetFunction;
    pf_cuModuleUnload       cuModuleUnload;
    pf_cuLaunchKernel       cuLaunchKernel;
    pf_cuGetErrorString     cuGetErrorString;   /* optional */
} cu;

/* =====================================================================
 *  PTX kernels (hand-written, target sm_20; the driver JITs them for the real GPU)
 *  Pointer-sized registers use P_U so the same text works for 32- and 64-bit builds.
 * ===================================================================== */
#ifndef MC_PTX_BITS
  #define MC_PTX_BITS MC_ADDR_BITS   /* override only to dump/inspect the other variant */
#endif
#if MC_PTX_BITS == 64
  #define P_AS  ".address_size 64\n"
  #define P_U   "u64"
  #define P_MAD "mad.wide.u32"      /* d(ptr) = a(u32) * b(u32) + c(ptr) */
#else
  #define P_AS  ".address_size 32\n"
  #define P_U   "u32"
  #define P_MAD "mad.lo.u32"
#endif

#define PTX_HEAD  ".version 3.0\n.target sm_20\n" P_AS
/* r4 = ctaid.x * ntid.x + tid.x   (uses r1..r4) */
#define PTX_IDX_X "mov.u32 %r1, %ctaid.x;\nmov.u32 %r2, %ntid.x;\nmov.u32 %r3, %tid.x;\n" \
                  "mad.lo.u32 %r4, %r1, %r2, %r3;\n"
/* r8 = ctaid.y * ntid.y + tid.y   (uses r5..r8) */
#define PTX_IDX_Y "mov.u32 %r5, %ctaid.y;\nmov.u32 %r6, %ntid.y;\nmov.u32 %r7, %tid.y;\n" \
                  "mad.lo.u32 %r8, %r5, %r6, %r7;\n"

/* c[i] = a[i] + b[i]      params: a, b, c, n */
#define PTX_VEC_ADD PTX_HEAD \
    ".visible .entry vec_add(.param ." P_U " pa, .param ." P_U " pb, .param ." P_U " pc, .param .u32 pn)\n{\n" \
    " .reg .pred %p<2>;\n .reg .u32 %r<10>;\n .reg .f32 %f<4>;\n .reg ." P_U " %q<10>;\n" \
    " ld.param." P_U " %q0, [pa];\n ld.param." P_U " %q1, [pb];\n ld.param." P_U " %q2, [pc];\n" \
    " ld.param.u32 %r0, [pn];\n" \
    PTX_IDX_X \
    " setp.ge.u32 %p1, %r4, %r0;\n @%p1 bra VA_DONE;\n" \
    " cvta.to.global." P_U " %q3, %q0;\n cvta.to.global." P_U " %q4, %q1;\n cvta.to.global." P_U " %q5, %q2;\n" \
    " " P_MAD " %q6, %r4, 4, %q3;\n " P_MAD " %q7, %r4, 4, %q4;\n " P_MAD " %q8, %r4, 4, %q5;\n" \
    " ld.global.f32 %f1, [%q6];\n ld.global.f32 %f2, [%q7];\n" \
    " add.f32 %f3, %f1, %f2;\n st.global.f32 [%q8], %f3;\n" \
    "VA_DONE:\n ret;\n}\n"

/* y[i] = alpha*x[i] + y[i]      params: n, alpha, x, y */
#define PTX_SAXPY PTX_HEAD \
    ".visible .entry saxpy(.param .u32 pn, .param .f32 palpha, .param ." P_U " px, .param ." P_U " py)\n{\n" \
    " .reg .pred %p<2>;\n .reg .u32 %r<10>;\n .reg .f32 %f<4>;\n .reg ." P_U " %q<10>;\n" \
    " ld.param.u32 %r0, [pn];\n ld.param.f32 %f0, [palpha];\n" \
    " ld.param." P_U " %q0, [px];\n ld.param." P_U " %q1, [py];\n" \
    PTX_IDX_X \
    " setp.ge.u32 %p1, %r4, %r0;\n @%p1 bra SX_DONE;\n" \
    " cvta.to.global." P_U " %q2, %q0;\n cvta.to.global." P_U " %q3, %q1;\n" \
    " " P_MAD " %q4, %r4, 4, %q2;\n " P_MAD " %q5, %r4, 4, %q3;\n" \
    " ld.global.f32 %f1, [%q4];\n ld.global.f32 %f2, [%q5];\n" \
    " fma.rn.f32 %f3, %f0, %f1, %f2;\n st.global.f32 [%q5], %f3;\n" \
    "SX_DONE:\n ret;\n}\n"

/* *out += sum(x)  (grid-stride partial sums, one atomic add per thread)   params: x, out, n */
#define PTX_REDUCE PTX_HEAD \
    ".visible .entry reduce_sum(.param ." P_U " px, .param ." P_U " pout, .param .u32 pn)\n{\n" \
    " .reg .pred %p<2>;\n .reg .u32 %r<10>;\n .reg .f32 %f<4>;\n .reg ." P_U " %q<10>;\n" \
    " ld.param." P_U " %q0, [px];\n ld.param." P_U " %q1, [pout];\n ld.param.u32 %r0, [pn];\n" \
    PTX_IDX_X \
    " mov.u32 %r5, %nctaid.x;\n mul.lo.u32 %r5, %r5, %r2;\n" /* r5 = total threads (stride) */ \
    " mov.f32 %f0, 0f00000000;\n" \
    " cvta.to.global." P_U " %q2, %q0;\n" \
    "RS_LOOP:\n" \
    " setp.ge.u32 %p1, %r4, %r0;\n @%p1 bra RS_END;\n" \
    " " P_MAD " %q3, %r4, 4, %q2;\n" \
    " ld.global.f32 %f1, [%q3];\n add.f32 %f0, %f0, %f1;\n" \
    " add.u32 %r4, %r4, %r5;\n bra RS_LOOP;\n" \
    "RS_END:\n" \
    " cvta.to.global." P_U " %q4, %q1;\n" \
    " atom.global.add.f32 %f2, [%q4], %f0;\n" \
    " ret;\n}\n"

/* C = A*B (n x n), one thread per output element      params: A, B, C, n */
#define PTX_MATMUL PTX_HEAD \
    ".visible .entry matmul(.param ." P_U " pa, .param ." P_U " pb, .param ." P_U " pc, .param .u32 pn)\n{\n" \
    " .reg .pred %p<4>;\n .reg .u32 %r<16>;\n .reg .f32 %f<4>;\n .reg ." P_U " %q<12>;\n" \
    " ld.param." P_U " %q0, [pa];\n ld.param." P_U " %q1, [pb];\n ld.param." P_U " %q2, [pc];\n" \
    " ld.param.u32 %r0, [pn];\n" \
    PTX_IDX_X PTX_IDX_Y /* r4 = col, r8 = row */ \
    " setp.ge.u32 %p1, %r4, %r0;\n setp.ge.u32 %p2, %r8, %r0;\n or.pred %p1, %p1, %p2;\n" \
    " @%p1 bra MM_DONE;\n" \
    " cvta.to.global." P_U " %q3, %q0;\n cvta.to.global." P_U " %q4, %q1;\n cvta.to.global." P_U " %q5, %q2;\n" \
    " mul.lo.u32 %r9, %r8, %r0;\n"                 /* r9 = row*n */ \
    " " P_MAD " %q6, %r9, 4, %q3;\n"               /* q6 = &A[row*n + 0] */ \
    " " P_MAD " %q7, %r4, 4, %q4;\n"               /* q7 = &B[0*n + col] */ \
    " shl.b32 %r10, %r0, 2;\n cvt." P_U ".u32 %q8, %r10;\n" /* q8 = n*4 (B row stride, bytes) */ \
    " mov.f32 %f0, 0f00000000;\n mov.u32 %r11, 0;\n" \
    "MM_LOOP:\n" \
    " setp.ge.u32 %p3, %r11, %r0;\n @%p3 bra MM_STORE;\n" \
    " ld.global.f32 %f1, [%q6];\n ld.global.f32 %f2, [%q7];\n" \
    " fma.rn.f32 %f0, %f1, %f2, %f0;\n" \
    " add." P_U " %q6, %q6, 4;\n add." P_U " %q7, %q7, %q8;\n" \
    " add.u32 %r11, %r11, 1;\n bra MM_LOOP;\n" \
    "MM_STORE:\n" \
    " add.u32 %r12, %r9, %r4;\n" \
    " " P_MAD " %q9, %r12, 4, %q5;\n" \
    " st.global.f32 [%q9], %f0;\n" \
    "MM_DONE:\n ret;\n}\n"

/* Mandelbrot escape count. IEEE ops are explicit (.rn, no fma) so CPU and GPU agree.
 * params: out, w, h, max_iter, x0, y0, dx, dy */
#define PTX_MANDEL PTX_HEAD \
    ".visible .entry mandelbrot(.param ." P_U " pout, .param .u32 pw, .param .u32 ph, .param .u32 pmax,\n" \
    "    .param .f32 px0, .param .f32 py0, .param .f32 pdx, .param .f32 pdy)\n{\n" \
    " .reg .pred %p<4>;\n .reg .u32 %r<16>;\n .reg .f32 %f<16>;\n .reg ." P_U " %q<6>;\n" \
    " ld.param." P_U " %q0, [pout];\n ld.param.u32 %r0, [pw];\n ld.param.u32 %r9, [ph];\n" \
    " ld.param.u32 %r10, [pmax];\n" \
    " ld.param.f32 %f10, [px0];\n ld.param.f32 %f11, [py0];\n" \
    " ld.param.f32 %f12, [pdx];\n ld.param.f32 %f13, [pdy];\n" \
    PTX_IDX_X PTX_IDX_Y /* r4 = col, r8 = row */ \
    " setp.ge.u32 %p1, %r4, %r0;\n setp.ge.u32 %p2, %r8, %r9;\n or.pred %p1, %p1, %p2;\n" \
    " @%p1 bra MB_DONE;\n" \
    " cvt.rn.f32.u32 %f1, %r4;\n mul.rn.f32 %f1, %f1, %f12;\n add.rn.f32 %f1, %f10, %f1;\n"  /* cx */ \
    " cvt.rn.f32.u32 %f2, %r8;\n mul.rn.f32 %f2, %f2, %f13;\n add.rn.f32 %f2, %f11, %f2;\n"  /* cy */ \
    " mov.f32 %f3, 0f00000000;\n mov.f32 %f4, 0f00000000;\n mov.u32 %r12, 0;\n"            /* zr, zi, iter */ \
    "MB_LOOP:\n" \
    " setp.ge.u32 %p3, %r12, %r10;\n @%p3 bra MB_STORE;\n" \
    " mul.rn.f32 %f5, %f3, %f3;\n mul.rn.f32 %f6, %f4, %f4;\n add.rn.f32 %f7, %f5, %f6;\n" \
    " setp.gt.f32 %p3, %f7, 0f40800000;\n @%p3 bra MB_STORE;\n"                             /* |z|^2 > 4 */ \
    " sub.rn.f32 %f8, %f5, %f6;\n add.rn.f32 %f8, %f8, %f1;\n"                              /* t = zr2 - zi2 + cx */ \
    " mul.rn.f32 %f9, %f3, %f4;\n add.rn.f32 %f9, %f9, %f9;\n add.rn.f32 %f4, %f9, %f2;\n"  /* zi = 2*zr*zi + cy */ \
    " mov.f32 %f3, %f8;\n" \
    " add.u32 %r12, %r12, 1;\n bra MB_LOOP;\n" \
    "MB_STORE:\n" \
    " mad.lo.u32 %r13, %r8, %r0, %r4;\n" \
    " " P_MAD " %q1, %r13, 4, %q0;\n" \
    " st.global.u32 [%q1], %r12;\n" \
    "MB_DONE:\n ret;\n}\n"


/* 16x16 shared-memory tiled matmul; all threads participate in barriers. */
#define PTX_MATMUL_TILED PTX_HEAD \
    ".visible .entry matmul_tiled(.param ." P_U " pa, .param ." P_U " pb, .param ." P_U " pc, .param .u32 pn)\n{\n" \
    " .shared .align 4 .b8 tileA[1024];\n .shared .align 4 .b8 tileB[1024];\n" \
    " .reg .pred %p<8>;\n .reg .u32 %r<32>;\n .reg .f32 %f<5>;\n .reg ." P_U " %q<12>;\n" \
    " ld.param." P_U " %q0, [pa];\n ld.param." P_U " %q1, [pb];\n ld.param." P_U " %q2, [pc];\n" \
    " ld.param.u32 %r0, [pn];\n" \
    PTX_IDX_X PTX_IDX_Y \
    " mov.u32 %r14, %tid.x;\n mov.u32 %r15, %tid.y;\n" \
    " mad.lo.u32 %r16, %r15, 16, %r14;\n shl.b32 %r16, %r16, 2;\n" \
    " mov.u32 %r17, tileA;\n mov.u32 %r18, tileB;\n add.u32 %r17, %r17, %r16;\n add.u32 %r18, %r18, %r16;\n" \
    " cvta.to.global." P_U " %q3, %q0;\n cvta.to.global." P_U " %q4, %q1;\n cvta.to.global." P_U " %q5, %q2;\n" \
    " mov.u32 %r19, 0;\n mov.f32 %f0, 0f00000000;\n" \
    "MT_TILE:\n setp.ge.u32 %p1, %r19, %r0;\n @%p1 bra MT_STORE;\n" \
    " mov.f32 %f1, 0f00000000;\n mov.f32 %f2, 0f00000000;\n" \
    " add.u32 %r20, %r19, %r14;\n setp.lt.u32 %p1, %r8, %r0;\n setp.lt.u32 %p2, %r20, %r0;\n and.pred %p1, %p1, %p2;\n @!%p1 bra MT_AZERO;\n" \
    " mad.lo.u32 %r21, %r8, %r0, %r20;\n " P_MAD " %q6, %r21, 4, %q3;\n ld.global.f32 %f1, [%q6];\n" \
    "MT_AZERO:\n st.shared.f32 [%r17], %f1;\n" \
    " add.u32 %r20, %r19, %r15;\n setp.lt.u32 %p1, %r20, %r0;\n setp.lt.u32 %p2, %r4, %r0;\n and.pred %p1, %p1, %p2;\n @!%p1 bra MT_BZERO;\n" \
    " mad.lo.u32 %r21, %r20, %r0, %r4;\n " P_MAD " %q7, %r21, 4, %q4;\n ld.global.f32 %f2, [%q7];\n" \
    "MT_BZERO:\n st.shared.f32 [%r18], %f2;\n bar.sync 0;\n" \
    " mov.u32 %r22, 0;\n" \
    "MT_DOT:\n setp.ge.u32 %p3, %r22, 16;\n @%p3 bra MT_NEXT;\n" \
    " mad.lo.u32 %r23, %r15, 16, %r22;\n shl.b32 %r23, %r23, 2;\n mov.u32 %r24, tileA;\n add.u32 %r24, %r24, %r23;\n ld.shared.f32 %f1, [%r24];\n" \
    " mad.lo.u32 %r23, %r22, 16, %r14;\n shl.b32 %r23, %r23, 2;\n mov.u32 %r24, tileB;\n add.u32 %r24, %r24, %r23;\n ld.shared.f32 %f2, [%r24];\n" \
    " fma.rn.f32 %f0, %f1, %f2, %f0;\n add.u32 %r22, %r22, 1;\n bra MT_DOT;\n" \
    "MT_NEXT:\n bar.sync 0;\n add.u32 %r19, %r19, 16;\n bra MT_TILE;\n" \
    "MT_STORE:\n setp.lt.u32 %p1, %r8, %r0;\n setp.lt.u32 %p2, %r4, %r0;\n and.pred %p1, %p1, %p2;\n @!%p1 bra MT_DONE;\n" \
    " mad.lo.u32 %r21, %r8, %r0, %r4;\n " P_MAD " %q8, %r21, 4, %q5;\n st.global.f32 [%q8], %f0;\n" \
    "MT_DONE:\n ret;\n}\n"


/* y[r] = dot(W[r,:], x)  W: rows x cols row-major, one warp per row, 4 rows per 128-thread block.
 * Warp-synchronous shared-memory reduction (Fermi has no shfl); params: W, x, y, rows, cols */
#define PTX_GEMV PTX_HEAD \
    ".visible .entry gemv(.param ." P_U " pw, .param ." P_U " px, .param ." P_U " py, .param .u32 prows, .param .u32 pcols)\n{\n" \
    " .shared .align 4 .b8 red[512];\n" \
    " .reg .pred %p<4>;\n .reg .u32 %r<16>;\n .reg .f32 %f<4>;\n .reg ." P_U " %q<10>;\n" \
    " ld.param." P_U " %q0, [pw];\n ld.param." P_U " %q1, [px];\n ld.param." P_U " %q2, [py];\n" \
    " ld.param.u32 %r0, [prows];\n ld.param.u32 %r1, [pcols];\n" \
    " mov.u32 %r2, %tid.x;\n shr.u32 %r3, %r2, 5;\n and.b32 %r4, %r2, 31;\n" \
    " mov.u32 %r5, %ctaid.x;\n mad.lo.u32 %r6, %r5, 4, %r3;\n" \
    " setp.ge.u32 %p1, %r6, %r0;\n @%p1 bra GV_DONE;\n" \
    " cvta.to.global." P_U " %q0, %q0;\n cvta.to.global." P_U " %q1, %q1;\n cvta.to.global." P_U " %q2, %q2;\n" \
    " mul.lo.u32 %r7, %r6, %r1;\n add.u32 %r8, %r7, %r4;\n mov.u32 %r9, %r4;\n" \
    " " P_MAD " %q3, %r8, 4, %q0;\n " P_MAD " %q4, %r4, 4, %q1;\n" \
    " mov.f32 %f0, 0f00000000;\n" \
    "GV_LOOP:\n setp.ge.u32 %p2, %r9, %r1;\n @%p2 bra GV_RED;\n" \
    " ld.global.f32 %f1, [%q3];\n ld.global.f32 %f2, [%q4];\n fma.rn.f32 %f0, %f1, %f2, %f0;\n" \
    " add." P_U " %q3, %q3, 128;\n add." P_U " %q4, %q4, 128;\n add.u32 %r9, %r9, 32;\n bra GV_LOOP;\n" \
    "GV_RED:\n mov.u32 %r10, red;\n shl.b32 %r11, %r2, 2;\n add.u32 %r10, %r10, %r11;\n" \
    " st.volatile.shared.f32 [%r10], %f0;\n" \
    " setp.lt.u32 %p3, %r4, 16;\n @%p3 ld.volatile.shared.f32 %f1, [%r10+64];\n @%p3 add.f32 %f0, %f0, %f1;\n @%p3 st.volatile.shared.f32 [%r10], %f0;\n" \
    " setp.lt.u32 %p3, %r4, 8;\n @%p3 ld.volatile.shared.f32 %f1, [%r10+32];\n @%p3 add.f32 %f0, %f0, %f1;\n @%p3 st.volatile.shared.f32 [%r10], %f0;\n" \
    " setp.lt.u32 %p3, %r4, 4;\n @%p3 ld.volatile.shared.f32 %f1, [%r10+16];\n @%p3 add.f32 %f0, %f0, %f1;\n @%p3 st.volatile.shared.f32 [%r10], %f0;\n" \
    " setp.lt.u32 %p3, %r4, 2;\n @%p3 ld.volatile.shared.f32 %f1, [%r10+8];\n @%p3 add.f32 %f0, %f0, %f1;\n @%p3 st.volatile.shared.f32 [%r10], %f0;\n" \
    " setp.lt.u32 %p3, %r4, 1;\n @%p3 ld.volatile.shared.f32 %f1, [%r10+4];\n @%p3 add.f32 %f0, %f0, %f1;\n" \
    " @!%p3 bra GV_DONE;\n" \
    " " P_MAD " %q5, %r6, 4, %q2;\n st.global.f32 [%q5], %f0;\n" \
    "GV_DONE:\n ret;\n}\n"

/* y[r] = dot(dequant(Q4_0 row r), x).  Weights are REPACKED (see mcRepackQ4_0): qs = 16 bytes/block,
 * d = f16 scale/block.  ggml Q4_0: element j<16 = (lo nibble of byte j) - 8, element j+16 = (hi nibble) - 8.
 * One warp per row, 4 rows per 128-thread block.  Each lane handles 1/4 block (4 bytes of qs = 8 elements),
 * 8 blocks per warp iteration, so qs, d and x loads are all coalesced.
 * (n ^ 8) read as signed 4-bit equals n - 8, so one xor + bfe.s32 per element replaces sub.
 * params: qs, d, x, y, rows, cols (cols % 32 == 0) */
#define PTX_GEMV_Q4 PTX_HEAD \
    ".visible .entry gemv_q4_0(.param ." P_U " pq, .param ." P_U " pd, .param ." P_U " px, .param ." P_U " py, .param .u32 prows, .param .u32 pcols)\n{\n" \
    " .shared .align 4 .b8 red[512];\n" \
    " .reg .pred %p<4>;\n .reg .u32 %r<32>;\n .reg .f32 %f<24>;\n .reg .b16 %h<2>;\n .reg ." P_U " %q<12>;\n" \
    " ld.param." P_U " %q0, [pq];\n ld.param." P_U " %q1, [pd];\n ld.param." P_U " %q2, [px];\n ld.param." P_U " %q6, [py];\n" \
    " ld.param.u32 %r0, [prows];\n ld.param.u32 %r1, [pcols];\n" \
    " mov.u32 %r2, %tid.x;\n shr.u32 %r3, %r2, 5;\n and.b32 %r4, %r2, 31;\n" \
    " mov.u32 %r5, %ctaid.x;\n mad.lo.u32 %r6, %r5, 4, %r3;\n" \
    " setp.ge.u32 %p1, %r6, %r0;\n @%p1 bra GQ_DONE;\n" \
    " cvta.to.global." P_U " %q0, %q0;\n cvta.to.global." P_U " %q1, %q1;\n cvta.to.global." P_U " %q2, %q2;\n cvta.to.global." P_U " %q6, %q6;\n" \
    " shr.u32 %r10, %r1, 5;\n"                       /* nb = blocks per row */ \
    " shr.u32 %r11, %r4, 2;\n and.b32 %r12, %r4, 3;\n"  /* sub = lane/4 (block in group), part = lane%4 */ \
    " mul.lo.u32 %r13, %r6, %r10;\n add.u32 %r15, %r13, %r11;\n"  /* r15 = row*nb + sub */ \
    " " P_MAD " %q3, %r15, 16, %q0;\n shl.b32 %r16, %r12, 2;\n cvt." P_U ".u32 %q9, %r16;\n add." P_U " %q3, %q3, %q9;\n" \
    " " P_MAD " %q4, %r15, 2, %q1;\n" \
    " mul.lo.u32 %r17, %r11, 128;\n shl.b32 %r18, %r12, 4;\n add.u32 %r17, %r17, %r18;\n cvt." P_U ".u32 %q9, %r17;\n add." P_U " %q5, %q2, %q9;\n" \
    " mov.u32 %r14, %r11;\n mov.f32 %f20, 0f00000000;\n" \
    "GQ_LOOP:\n setp.ge.u32 %p2, %r14, %r10;\n @%p2 bra GQ_RED;\n" \
    " ld.global.u32 %r20, [%q3];\n ld.global.b16 %h0, [%q4];\n cvt.f32.f16 %f21, %h0;\n" \
    " ld.global.v4.f32 {%f0, %f1, %f2, %f3}, [%q5];\n" \
    " ld.global.v4.f32 {%f4, %f5, %f6, %f7}, [%q5+64];\n" \
    " xor.b32 %r21, %r20, 0x88888888;\n" \
    " mov.f32 %f10, 0f00000000;\n mov.f32 %f11, 0f00000000;\n" \
    " bfe.s32 %r22, %r21, 0, 4;\n bfe.s32 %r23, %r21, 4, 4;\n cvt.rn.f32.s32 %f8, %r22;\n cvt.rn.f32.s32 %f9, %r23;\n" \
    " fma.rn.f32 %f10, %f8, %f0, %f10;\n fma.rn.f32 %f11, %f9, %f4, %f11;\n" \
    " bfe.s32 %r22, %r21, 8, 4;\n bfe.s32 %r23, %r21, 12, 4;\n cvt.rn.f32.s32 %f8, %r22;\n cvt.rn.f32.s32 %f9, %r23;\n" \
    " fma.rn.f32 %f10, %f8, %f1, %f10;\n fma.rn.f32 %f11, %f9, %f5, %f11;\n" \
    " bfe.s32 %r22, %r21, 16, 4;\n bfe.s32 %r23, %r21, 20, 4;\n cvt.rn.f32.s32 %f8, %r22;\n cvt.rn.f32.s32 %f9, %r23;\n" \
    " fma.rn.f32 %f10, %f8, %f2, %f10;\n fma.rn.f32 %f11, %f9, %f6, %f11;\n" \
    " bfe.s32 %r22, %r21, 24, 4;\n bfe.s32 %r23, %r21, 28, 4;\n cvt.rn.f32.s32 %f8, %r22;\n cvt.rn.f32.s32 %f9, %r23;\n" \
    " fma.rn.f32 %f10, %f8, %f3, %f10;\n fma.rn.f32 %f11, %f9, %f7, %f11;\n" \
    " add.f32 %f10, %f10, %f11;\n fma.rn.f32 %f20, %f21, %f10, %f20;\n" \
    " add." P_U " %q3, %q3, 128;\n add." P_U " %q4, %q4, 16;\n add." P_U " %q5, %q5, 1024;\n add.u32 %r14, %r14, 8;\n bra GQ_LOOP;\n" \
    "GQ_RED:\n mov.u32 %r24, red;\n shl.b32 %r25, %r2, 2;\n add.u32 %r24, %r24, %r25;\n" \
    " st.volatile.shared.f32 [%r24], %f20;\n" \
    " setp.lt.u32 %p3, %r4, 16;\n @%p3 ld.volatile.shared.f32 %f12, [%r24+64];\n @%p3 add.f32 %f20, %f20, %f12;\n @%p3 st.volatile.shared.f32 [%r24], %f20;\n" \
    " setp.lt.u32 %p3, %r4, 8;\n @%p3 ld.volatile.shared.f32 %f12, [%r24+32];\n @%p3 add.f32 %f20, %f20, %f12;\n @%p3 st.volatile.shared.f32 [%r24], %f20;\n" \
    " setp.lt.u32 %p3, %r4, 4;\n @%p3 ld.volatile.shared.f32 %f12, [%r24+16];\n @%p3 add.f32 %f20, %f20, %f12;\n @%p3 st.volatile.shared.f32 [%r24], %f20;\n" \
    " setp.lt.u32 %p3, %r4, 2;\n @%p3 ld.volatile.shared.f32 %f12, [%r24+8];\n @%p3 add.f32 %f20, %f20, %f12;\n @%p3 st.volatile.shared.f32 [%r24], %f20;\n" \
    " setp.lt.u32 %p3, %r4, 1;\n @%p3 ld.volatile.shared.f32 %f12, [%r24+4];\n @%p3 add.f32 %f20, %f20, %f12;\n" \
    " @!%p3 bra GQ_DONE;\n" \
    " " P_MAD " %q7, %r6, 4, %q6;\n st.global.f32 [%q7], %f20;\n" \
    "GQ_DONE:\n ret;\n}\n"

    /* Q4_1: d/m f16 scales per 32-element block, then 16 packed nibble bytes. */
    #define PTX_GEMV_Q4_1 PTX_HEAD \
        ".visible .entry gemv_q4_1(.param ." P_U " pq, .param ." P_U " pd, .param ." P_U " pm, .param ." P_U " px, .param ." P_U " py, .param .u32 prows, .param .u32 pcols)\n{\n" \
        " .shared .align 4 .b8 red[512];\n .reg .pred %p<4>;\n .reg .u32 %r<32>;\n .reg .f32 %f<24>;\n .reg .b16 %h<4>;\n .reg ." P_U " %q<12>;\n" \
        " ld.param." P_U " %q0, [pq]; ld.param." P_U " %q1, [pd]; ld.param." P_U " %q2, [pm]; ld.param." P_U " %q3, [px]; ld.param." P_U " %q6, [py];\n" \
        " ld.param.u32 %r0, [prows]; ld.param.u32 %r1, [pcols];\n" \
        " mov.u32 %r2, %tid.x; shr.u32 %r3, %r2, 5; and.b32 %r4, %r2, 31;\n" \
        " mov.u32 %r5, %ctaid.x; mad.lo.u32 %r6, %r5, 4, %r3;\n setp.ge.u32 %p1, %r6, %r0; @%p1 bra G41_DONE;\n" \
        " cvta.to.global." P_U " %q0, %q0; cvta.to.global." P_U " %q1, %q1; cvta.to.global." P_U " %q2, %q2; cvta.to.global." P_U " %q3, %q3; cvta.to.global." P_U " %q6, %q6;\n" \
        " shr.u32 %r10, %r1, 5; shr.u32 %r11, %r4, 2; and.b32 %r12, %r4, 3;\n" \
        " mul.lo.u32 %r13, %r6, %r10; add.u32 %r15, %r13, %r11;\n" \
        " " P_MAD " %q4, %r15, 16, %q0; shl.b32 %r16, %r12, 2; cvt." P_U ".u32 %q9, %r16; add." P_U " %q4, %q4, %q9;\n" \
        " " P_MAD " %q5, %r15, 2, %q1;\n " P_MAD " %q7, %r15, 2, %q2;\n" \
        " mul.lo.u32 %r17, %r11, 128; shl.b32 %r18, %r12, 4; add.u32 %r17, %r17, %r18; cvt." P_U ".u32 %q9, %r17; add." P_U " %q8, %q3, %q9;\n" \
        " mov.u32 %r14, %r11; mov.f32 %f20, 0f00000000;\n" \
        "G41_LOOP:\n setp.ge.u32 %p2, %r14, %r10; @%p2 bra G41_RED;\n" \
        " ld.global.u32 %r20, [%q4]; ld.global.b16 %h0, [%q5]; cvt.f32.f16 %f21, %h0; ld.global.b16 %h1, [%q7]; cvt.f32.f16 %f22, %h1;\n" \
        " ld.global.v4.f32 {%f0,%f1,%f2,%f3}, [%q8]; ld.global.v4.f32 {%f4,%f5,%f6,%f7}, [%q8+64];\n" \
        " mov.f32 %f10,0f00000000; mov.f32 %f11,0f00000000;\n" \
        " bfe.u32 %r22,%r20,0,4; bfe.u32 %r23,%r20,4,4; cvt.rn.f32.u32 %f8,%r22; cvt.rn.f32.u32 %f9,%r23;\n" \
        " fma.rn.f32 %f10,%f8,%f0,%f10; fma.rn.f32 %f11,%f9,%f4,%f11;\n" \
        " bfe.u32 %r22,%r20,8,4; bfe.u32 %r23,%r20,12,4; cvt.rn.f32.u32 %f8,%r22; cvt.rn.f32.u32 %f9,%r23;\n" \
        " fma.rn.f32 %f10,%f8,%f1,%f10; fma.rn.f32 %f11,%f9,%f5,%f11;\n" \
        " bfe.u32 %r22,%r20,16,4; bfe.u32 %r23,%r20,20,4; cvt.rn.f32.u32 %f8,%r22; cvt.rn.f32.u32 %f9,%r23;\n" \
        " fma.rn.f32 %f10,%f8,%f2,%f10; fma.rn.f32 %f11,%f9,%f6,%f11;\n" \
        " bfe.u32 %r22,%r20,24,4; bfe.u32 %r23,%r20,28,4; cvt.rn.f32.u32 %f8,%r22; cvt.rn.f32.u32 %f9,%r23;\n" \
        " fma.rn.f32 %f10,%f8,%f3,%f10; fma.rn.f32 %f11,%f9,%f7,%f11;\n" \
        " add.f32 %f10,%f10,%f11; add.f32 %f12,%f0,%f1; add.f32 %f12,%f12,%f2; add.f32 %f12,%f12,%f3;\n" \
        " add.f32 %f12,%f12,%f4; add.f32 %f12,%f12,%f5; add.f32 %f12,%f12,%f6; add.f32 %f12,%f12,%f7;\n" \
        " fma.rn.f32 %f10,%f21,%f10,0f00000000; fma.rn.f32 %f10,%f22,%f12,%f10; add.f32 %f20,%f20,%f10;\n" \
        " add." P_U " %q4,%q4,128; add." P_U " %q5,%q5,16; add." P_U " %q7,%q7,16; add." P_U " %q8,%q8,1024; add.u32 %r14,%r14,8; bra G41_LOOP;\n" \
        "G41_RED:\n mov.u32 %r24,red; shl.b32 %r25,%r2,2; add.u32 %r24,%r24,%r25; st.volatile.shared.f32 [%r24],%f20;\n" \
        " setp.lt.u32 %p3,%r4,16; @%p3 ld.volatile.shared.f32 %f12,[%r24+64]; @%p3 add.f32 %f20,%f20,%f12; @%p3 st.volatile.shared.f32 [%r24],%f20;\n" \
        " setp.lt.u32 %p3,%r4,8; @%p3 ld.volatile.shared.f32 %f12,[%r24+32]; @%p3 add.f32 %f20,%f20,%f12; @%p3 st.volatile.shared.f32 [%r24],%f20;\n" \
        " setp.lt.u32 %p3,%r4,4; @%p3 ld.volatile.shared.f32 %f12,[%r24+16]; @%p3 add.f32 %f20,%f20,%f12; @%p3 st.volatile.shared.f32 [%r24],%f20;\n" \
        " setp.lt.u32 %p3,%r4,2; @%p3 ld.volatile.shared.f32 %f12,[%r24+8]; @%p3 add.f32 %f20,%f20,%f12; @%p3 st.volatile.shared.f32 [%r24],%f20;\n" \
        " setp.lt.u32 %p3,%r4,1; @%p3 ld.volatile.shared.f32 %f12,[%r24+4]; @%p3 add.f32 %f20,%f20,%f12;\n" \
        " @!%p3 bra G41_DONE; " P_MAD " %q9,%r6,4,%q6; st.global.f32 [%q9],%f20;\n" \
        "G41_DONE:\n ret;\n}\n"

    /* Q8_0: d f16 scale per 32-element block, 32 int8 values. */
    #define PTX_GEMV_Q8 PTX_HEAD \
        ".visible .entry gemv_q8_0(.param ." P_U " pq, .param ." P_U " pd, .param ." P_U " px, .param ." P_U " py, .param .u32 prows, .param .u32 pcols)\n{\n" \
        " .shared .align 4 .b8 red[512]; .reg .pred %p<4>; .reg .u32 %r<24>; .reg .f32 %f<8>; .reg .b16 %h<2>; .reg ." P_U " %q<10>;\n" \
        " ld.param." P_U " %q0,[pq]; ld.param." P_U " %q1,[pd]; ld.param." P_U " %q2,[px]; ld.param." P_U " %q6,[py]; ld.param.u32 %r0,[prows]; ld.param.u32 %r1,[pcols];\n" \
        " mov.u32 %r2,%tid.x; shr.u32 %r3,%r2,5; and.b32 %r4,%r2,31; mov.u32 %r5,%ctaid.x; mad.lo.u32 %r6,%r5,4,%r3;\n" \
        " setp.ge.u32 %p1,%r6,%r0; @%p1 bra G8_DONE;\n cvta.to.global." P_U " %q0,%q0; cvta.to.global." P_U " %q1,%q1; cvta.to.global." P_U " %q2,%q2; cvta.to.global." P_U " %q6,%q6;\n" \
        " shr.u32 %r10,%r1,5; mul.lo.u32 %r11,%r6,%r10; mov.u32 %r12,0; mov.f32 %f0,0f00000000;\n" \
        "G8_LOOP:\n setp.ge.u32 %p2,%r12,%r10; @%p2 bra G8_RED;\n" \
        " add.u32 %r13,%r11,%r12; shl.b32 %r13,%r13,5; add.u32 %r13,%r13,%r4; " P_MAD " %q3,%r13,1,%q0;\n" \
        " add.u32 %r14,%r11,%r12; shl.b32 %r14,%r14,1; " P_MAD " %q4,%r14,1,%q1;\n" \
        " ld.global.s8 %r15,[%q3]; cvt.rn.f32.s32 %f1,%r15; ld.global.b16 %h0,[%q4]; cvt.f32.f16 %f2,%h0;\n" \
        " mad.lo.u32 %r16,%r12,32,%r4; " P_MAD " %q5,%r16,4,%q2; ld.global.f32 %f3,[%q5];\n" \
        " fma.rn.f32 %f5,%f1,%f3,0f00000000; fma.rn.f32 %f0,%f2,%f5,%f0;\n" \
        " add.u32 %r12,%r12,1; bra G8_LOOP;\n" \
        "G8_RED:\n mov.u32 %r17,red; shl.b32 %r18,%r2,2; add.u32 %r17,%r17,%r18; st.volatile.shared.f32 [%r17],%f0;\n" \
        " setp.lt.u32 %p3,%r4,16; @%p3 ld.volatile.shared.f32 %f4,[%r17+64]; @%p3 add.f32 %f0,%f0,%f4; @%p3 st.volatile.shared.f32 [%r17],%f0;\n" \
        " setp.lt.u32 %p3,%r4,8; @%p3 ld.volatile.shared.f32 %f4,[%r17+32]; @%p3 add.f32 %f0,%f0,%f4; @%p3 st.volatile.shared.f32 [%r17],%f0;\n" \
        " setp.lt.u32 %p3,%r4,4; @%p3 ld.volatile.shared.f32 %f4,[%r17+16]; @%p3 add.f32 %f0,%f0,%f4; @%p3 st.volatile.shared.f32 [%r17],%f0;\n" \
        " setp.lt.u32 %p3,%r4,2; @%p3 ld.volatile.shared.f32 %f4,[%r17+8]; @%p3 add.f32 %f0,%f0,%f4; @%p3 st.volatile.shared.f32 [%r17],%f0;\n" \
        " setp.lt.u32 %p3,%r4,1; @%p3 ld.volatile.shared.f32 %f4,[%r17+4]; @%p3 add.f32 %f0,%f0,%f4;\n" \
        " @!%p3 bra G8_DONE; " P_MAD " %q7,%r6,4,%q6; st.global.f32 [%q7],%f0;\n" \
        "G8_DONE:\n ret;\n}\n"

/* ---- kernel table: one module per kernel ---- */
enum { K_VECADD, K_SAXPY, K_REDUCE, K_MATMUL, K_MANDEL, K_MATMUL_TILED, K_GEMV, K_GEMV_Q4, K_GEMV_Q4_1, K_GEMV_Q8, K_COUNT };

typedef struct {
    const char* name;
    const char* ptx;
    void*       mod;
    void*       fn;
    int         ok;
    char        msg[320];
} mc_kernel;

static mc_kernel g_k[K_COUNT] = {
    { "vec_add",    PTX_VEC_ADD, 0, 0, 0, "" },
    { "saxpy",      PTX_SAXPY,   0, 0, 0, "" },
    { "reduce_sum", PTX_REDUCE,  0, 0, 0, "" },
    { "matmul",     PTX_MATMUL,  0, 0, 0, "" },
    { "mandelbrot", PTX_MANDEL,  0, 0, 0, "" },
    { "matmul_tiled", PTX_MATMUL_TILED, 0, 0, 0, "" },
    { "gemv",       PTX_GEMV,    0, 0, 0, "" },
    { "gemv_q4_0",  PTX_GEMV_Q4, 0, 0, 0, "" },
    { "gemv_q4_1",  PTX_GEMV_Q4_1, 0, 0, 0, "" },
    { "gemv_q8_0",  PTX_GEMV_Q8, 0, 0, 0, "" }
};

/* ---- state ---- */
static int      g_inited = 0;
static int      g_gpu = 0;
static mc_lib_t g_lib = 0;
static void*    g_ctx = NULL;
static mcDeviceInfo g_info;
static char g_backend[192] = "CUDAPROTO_CPU_SHIM_v0.4";
static char g_init_msg[768] = "not initialised";
static char g_last_err[512] = "";
static char g_report[K_COUNT * 400 + 64];
static MC_THREAD_LOCAL int g_context_current = 0;
static int g_matmul_auto_threshold = 64;
static int g_matmul_threshold_user_set = 0;

static void mc_log(const char* msg, uintptr_t bytes);
static void mc_log_always(const char* msg, uintptr_t bytes);

static void mc_configure_matmul_threshold(void) {
    const char* value;
    char* end;
    long parsed;

    if (g_matmul_threshold_user_set) return;
    value = getenv("MC_MATMUL_AUTO_THRESHOLD");
    if (!value || !*value) return;
    parsed = strtol(value, &end, 10);
    if (end == value || *end != '\0' || parsed < 0 || parsed > INT_MAX) {
        snprintf(g_last_err, sizeof(g_last_err),
                 "invalid MC_MATMUL_AUTO_THRESHOLD='%s'; using %d",
                 value, g_matmul_auto_threshold);
        mc_log_always(g_last_err, 0);
        return;
    }
    g_matmul_auto_threshold = (int)parsed;
}

/* Always-on log line (init messages, errors). */
static void mc_log_always(const char* msg, uintptr_t bytes) {
    const char* path = getenv("MC_LOG");
    FILE* f = fopen(path && *path ? path : "cudaproto.log", "a");
    if (f) {
        fprintf(f, "[%s] bytes=%llu\n", msg, (unsigned long long)bytes);
        fclose(f);
    }
}

/* Per-call trace (every malloc/copy/launch). Off by default: opening and closing the
 * log file on each call costs ~100 us on Windows, which dominates small kernels.
 * Enable with MC_LOG_VERBOSE=1. */
static void mc_log(const char* msg, uintptr_t bytes) {
    static int verbose = -1;
    if (verbose < 0) { const char* v = getenv("MC_LOG_VERBOSE"); verbose = (v && *v && *v != '0'); }
    if (verbose) mc_log_always(msg, bytes);
}

static mcError_t mc_drv_fail(const char* what, int code) {
    const char* s = NULL;
    if (cu.cuGetErrorString) cu.cuGetErrorString(code, &s);
    snprintf(g_last_err, sizeof(g_last_err), "%s failed: CUresult=%d (%s)", what, code, s ? s : "?");
    mc_log_always(g_last_err, 0);
    return MC_ERROR_DRIVER;
}

static mcError_t mc_context_current(void) {
    int rc;
    if (!g_gpu || !g_ctx) return MC_SUCCESS;
    if (g_context_current) return MC_SUCCESS;
    rc = cu.cuCtxSetCurrent(g_ctx);
    if (rc) return mc_drv_fail("cuCtxSetCurrent", rc);
    g_context_current = 1;
    return MC_SUCCESS;
}

static mcError_t mc_kernel_check(int k) {
    if (g_k[k].ok) return MC_SUCCESS;
    snprintf(g_last_err, sizeof(g_last_err), "kernel '%s' unavailable: %s", g_k[k].name, g_k[k].msg);
    return MC_ERROR_NOT_SUPPORTED;
}

#define MC_LOAD(field, symbol, required)                                      \
    do {                                                                      \
        *(void**)&cu.field = MC_DLSYM(g_lib, symbol);                         \
        if (!cu.field && (required)) {                                        \
            snprintf(g_init_msg, sizeof(g_init_msg), "driver lacks symbol %s", symbol); \
            goto fail;                                                        \
        }                                                                     \
    } while (0)

static void mc_unload_kernels(void) {
    int i;
    for (i = 0; i < K_COUNT; ++i) {
        if (g_k[i].mod && cu.cuModuleUnload) cu.cuModuleUnload(g_k[i].mod);
        g_k[i].mod = NULL; g_k[i].fn = NULL; g_k[i].ok = 0;
    }
}

mcError_t mcInit(void) {
    int rc, i, count = 0, dev = 0, v = 0, nok = 0;
    size_t mem = 0;

    if (g_inited) return MC_SUCCESS;
    g_inited = 1;
    mc_configure_matmul_threshold();
    memset(&g_info, 0, sizeof(g_info));
    for (i = 0; i < K_COUNT; ++i) snprintf(g_k[i].msg, sizeof(g_k[i].msg), "GPU backend not active");

    {
        const char* dump = getenv("MC_DUMP_PTX");
        if (dump && *dump && *dump != '0') {
            for (i = 0; i < K_COUNT; ++i) {
                char fn[64];
                FILE* f;
                snprintf(fn, sizeof(fn), "%s.ptx", g_k[i].name);
                f = fopen(fn, "wb");
                if (f) { fputs(g_k[i].ptx, f); fclose(f); }
            }
        }
    }
    {
        const char* force = getenv("MC_FORCE_CPU");
        if (force && *force && *force != '0') {
            snprintf(g_init_msg, sizeof(g_init_msg), "MC_FORCE_CPU is set: using CPU implementations");
            goto fail;
        }
    }

    g_lib = MC_DLOPEN(MC_CUDA_LIB);
    if (!g_lib) {
        snprintf(g_init_msg, sizeof(g_init_msg), "could not load %s (NVIDIA driver missing?)", MC_CUDA_LIB);
        goto fail;
    }

    MC_LOAD(cuInit,               "cuInit",               1);
    MC_LOAD(cuDriverGetVersion,   "cuDriverGetVersion",   1);
    MC_LOAD(cuDeviceGetCount,     "cuDeviceGetCount",     1);
    MC_LOAD(cuDeviceGet,          "cuDeviceGet",          1);
    MC_LOAD(cuDeviceGetName,      "cuDeviceGetName",      1);
    MC_LOAD(cuDeviceGetAttribute, "cuDeviceGetAttribute", 1);
    MC_LOAD(cuDeviceTotalMem,     "cuDeviceTotalMem_v2",  1);
    MC_LOAD(cuCtxCreate,          "cuCtxCreate_v2",       1);
    MC_LOAD(cuCtxDestroy,         "cuCtxDestroy_v2",      1);
    MC_LOAD(cuCtxSetCurrent,      "cuCtxSetCurrent_v2",   0);
    if (!cu.cuCtxSetCurrent)
        MC_LOAD(cuCtxSetCurrent,  "cuCtxSetCurrent",      1);
    MC_LOAD(cuCtxSynchronize,     "cuCtxSynchronize",     1);
    MC_LOAD(cuMemAlloc,           "cuMemAlloc_v2",        1);
    MC_LOAD(cuMemFree,            "cuMemFree_v2",         1);
    MC_LOAD(cuMemcpyHtoD,         "cuMemcpyHtoD_v2",      1);
    MC_LOAD(cuMemcpyDtoH,         "cuMemcpyDtoH_v2",      1);
    MC_LOAD(cuModuleLoadDataEx,   "cuModuleLoadDataEx",   1);
    MC_LOAD(cuModuleGetFunction,  "cuModuleGetFunction",  1);
    MC_LOAD(cuModuleUnload,       "cuModuleUnload",       1);
    MC_LOAD(cuLaunchKernel,       "cuLaunchKernel",       1);
    MC_LOAD(cuGetErrorString,     "cuGetErrorString",     0);

    if ((rc = cu.cuInit(0)) != 0) {
        snprintf(g_init_msg, sizeof(g_init_msg), "cuInit failed (CUresult=%d)", rc);
        goto fail;
    }
    cu.cuDriverGetVersion(&g_info.driver_version);
    if ((rc = cu.cuDeviceGetCount(&count)) != 0 || count < 1) {
        snprintf(g_init_msg, sizeof(g_init_msg), "no CUDA device found (rc=%d, count=%d)", rc, count);
        goto fail;
    }
    if ((rc = cu.cuDeviceGet(&dev, 0)) != 0) {
        snprintf(g_init_msg, sizeof(g_init_msg), "cuDeviceGet failed (CUresult=%d)", rc);
        goto fail;
    }
    cu.cuDeviceGetName(g_info.name, (int)sizeof(g_info.name), dev);
    cu.cuDeviceGetAttribute(&g_info.cc_major, CU_ATTR_CC_MAJOR, dev);
    cu.cuDeviceGetAttribute(&g_info.cc_minor, CU_ATTR_CC_MINOR, dev);
    if (cu.cuDeviceTotalMem(&mem, dev) == 0) g_info.total_mem = (uint64_t)mem;

    if ((rc = cu.cuCtxCreate(&g_ctx, 0, dev)) != 0) {
        snprintf(g_init_msg, sizeof(g_init_msg), "cuCtxCreate failed (CUresult=%d)", rc);
        goto fail;
    }
    if ((rc = cu.cuCtxSetCurrent(g_ctx)) != 0) {
        snprintf(g_init_msg, sizeof(g_init_msg), "cuCtxSetCurrent failed (CUresult=%d)", rc);
        goto fail;
    }
    g_context_current = 1;

    /* one module per kernel: a JIT failure only disables that kernel */
    for (i = 0; i < K_COUNT; ++i) {
        char  jitlog[256];
        int   opts[2];
        void* vals[2];
        jitlog[0] = 0;
        opts[0] = CU_JIT_ERROR_LOG_BUFFER;
        opts[1] = CU_JIT_ERROR_LOG_BUFFER_SIZE_BYTES;
        vals[0] = jitlog;
        vals[1] = (void*)(uintptr_t)sizeof(jitlog);
        rc = cu.cuModuleLoadDataEx(&g_k[i].mod, g_k[i].ptx, 2, opts, vals);
        if (rc != 0) {
            g_k[i].mod = NULL;
            snprintf(g_k[i].msg, sizeof(g_k[i].msg), "PTX JIT failed (CUresult=%d): %s", rc, jitlog);
            continue;
        }
        rc = cu.cuModuleGetFunction(&g_k[i].fn, g_k[i].mod, g_k[i].name);
        if (rc != 0) {
            snprintf(g_k[i].msg, sizeof(g_k[i].msg), "cuModuleGetFunction failed (CUresult=%d)", rc);
            continue;
        }
        g_k[i].ok = 1;
        snprintf(g_k[i].msg, sizeof(g_k[i].msg), "OK");
        ++nok;
    }

    g_gpu = 1;
    g_info.gpu_active = 1;
    v = g_info.driver_version;
    snprintf(g_backend, sizeof(g_backend), "CUDAPROTO_GPU_DRIVERAPI_v0.4 [%s, sm_%d%d]",
             g_info.name, g_info.cc_major, g_info.cc_minor);
    snprintf(g_init_msg, sizeof(g_init_msg),
             "GPU active: %s, compute %d.%d, %llu MB, driver supports CUDA %d.%d, kernels OK %d/%d",
             g_info.name, g_info.cc_major, g_info.cc_minor,
             (unsigned long long)(g_info.total_mem >> 20), v / 1000, (v % 1000) / 10, nok, K_COUNT);
    mc_log_always(g_init_msg, 0);
    return MC_SUCCESS;

fail:
    mc_unload_kernels();
    if (g_ctx && cu.cuCtxDestroy) cu.cuCtxDestroy(g_ctx);
    g_ctx = NULL;
    if (g_lib) { MC_DLCLOSE(g_lib); g_lib = 0; }
    g_gpu = 0;
    g_info.gpu_active = 0;
    mc_log_always(g_init_msg, 0);
    return MC_SUCCESS;   /* CPU implementations stay available */
}

void mcShutdown(void) {
    if (!g_inited) return;
    if (g_gpu) {
        mcReleaseWorkspace();
        mc_context_current();
        mc_unload_kernels();
        if (g_ctx) cu.cuCtxDestroy(g_ctx);
        MC_DLCLOSE(g_lib);
    }
    g_ctx = NULL; g_lib = 0; g_gpu = 0;
    g_context_current = 0;
    g_inited = 0;
}

/* ---- memory ---- */
mcError_t mcMalloc(void** devPtr, uintptr_t size) {
    mcInit();
    if (!devPtr) return MC_ERROR_INVALID_VALUE;
    if (g_gpu) {
        mc_devptr p = 0;
        int rc;
        mcError_t e = mc_context_current();
        if (e != MC_SUCCESS) return e;
        rc = cu.cuMemAlloc(&p, size ? (size_t)size : 1);
        if (rc != 0) { *devPtr = NULL; return mc_drv_fail("cuMemAlloc", rc); }
        *devPtr = (void*)(uintptr_t)p;
        mc_log("mcMalloc(GPU)", size);
        return MC_SUCCESS;
    }
    *devPtr = malloc(size ? (size_t)size : 1);
    mc_log("mcMalloc(CPU_SHIM)", size);
    return *devPtr ? MC_SUCCESS : MC_ERROR_INVALID_VALUE;
}

mcError_t mcFree(void* devPtr) {
    mcInit();
    if (g_gpu) {
        int rc;
        mcError_t e = mc_context_current();
        if (e != MC_SUCCESS) return e;
        rc = devPtr ? cu.cuMemFree((mc_devptr)(uintptr_t)devPtr) : 0;
        mc_log("mcFree(GPU)", 0);
        return rc ? mc_drv_fail("cuMemFree", rc) : MC_SUCCESS;
    }
    free(devPtr);
    mc_log("mcFree(CPU_SHIM)", 0);
    return MC_SUCCESS;
}

mcError_t mcMemcpyHostToDevice(void* dst, const void* src, uintptr_t count) {
    mcInit();
    if (!dst || !src) return MC_ERROR_INVALID_VALUE;
    if (g_gpu) {
        int rc;
        mcError_t e = mc_context_current();
        if (e != MC_SUCCESS) return e;
        rc = cu.cuMemcpyHtoD((mc_devptr)(uintptr_t)dst, src, (size_t)count);
        mc_log("mcMemcpyH2D(GPU)", count);
        return rc ? mc_drv_fail("cuMemcpyHtoD", rc) : MC_SUCCESS;
    }
    memcpy(dst, src, (size_t)count);
    mc_log("mcMemcpyH2D", count);
    return MC_SUCCESS;
}

mcError_t mcMemcpyDeviceToHost(void* dst, const void* src, uintptr_t count) {
    mcInit();
    if (!dst || !src) return MC_ERROR_INVALID_VALUE;
    if (g_gpu) {
        int rc;
        mcError_t e = mc_context_current();
        if (e != MC_SUCCESS) return e;
        rc = cu.cuMemcpyDtoH(dst, (mc_devptr)(uintptr_t)src, (size_t)count);
        mc_log("mcMemcpyD2H(GPU)", count);
        return rc ? mc_drv_fail("cuMemcpyDtoH", rc) : MC_SUCCESS;
    }
    memcpy(dst, src, (size_t)count);
    mc_log("mcMemcpyD2H", count);
    return MC_SUCCESS;
}

/* ---- launches ---- */
static mcError_t mc_launch(int k, unsigned gx, unsigned gy, unsigned bx, unsigned by,
                           void** args, uintptr_t bytes) {
    char tag[64];
    int rc;
    mcError_t e = mc_kernel_check(k);
    if (e != MC_SUCCESS) return e;
    e = mc_context_current();
    if (e != MC_SUCCESS) return e;
    rc = cu.cuLaunchKernel(g_k[k].fn, gx, gy, 1, bx, by, 1, 0, NULL, args, NULL);
    snprintf(tag, sizeof(tag), "launch(GPU) %s", g_k[k].name);
    mc_log(tag, bytes);
    return rc ? mc_drv_fail("cuLaunchKernel", rc) : MC_SUCCESS;
}

mcError_t mcVecAddF32(void* a, void* b, void* c, int n) {
    mcInit();
    if (!a || !b || !c || n < 0) return MC_ERROR_INVALID_VALUE;
    if (n == 0) return MC_SUCCESS;
    if (g_gpu) {
        mc_devptr pa = (mc_devptr)(uintptr_t)a, pb = (mc_devptr)(uintptr_t)b, pc = (mc_devptr)(uintptr_t)c;
        unsigned un = (unsigned)n;
        if ((un + 255) / 256 > 65535) {
            snprintf(g_last_err, sizeof(g_last_err), "%s: n=%d needs more than 65535 blocks (Fermi gridDim.x limit); max n = 16776960", "vec_add", n);
            return MC_ERROR_INVALID_VALUE;
        }
        void* args[4];
        args[0] = &pa; args[1] = &pb; args[2] = &pc; args[3] = &un;
        return mc_launch(K_VECADD, (un + 255) / 256, 1, 256, 1, args, (uintptr_t)n * sizeof(float));
    }
    {
        const float* fa = (const float*)a; const float* fb = (const float*)b; float* fc = (float*)c;
        int i;
        for (i = 0; i < n; ++i) fc[i] = fa[i] + fb[i];
    }
    mc_log("vec_add(CPU_SHIM)", (uintptr_t)n * sizeof(float));
    return MC_SUCCESS;
}

mcError_t mcSaxpyF32(int n, float alpha, void* x, void* y) {
    mcInit();
    if (!x || !y || n < 0) return MC_ERROR_INVALID_VALUE;
    if (n == 0) return MC_SUCCESS;
    if (g_gpu) {
        mc_devptr px = (mc_devptr)(uintptr_t)x, py = (mc_devptr)(uintptr_t)y;
        unsigned un = (unsigned)n;
        float a = alpha;
        if ((un + 255) / 256 > 65535) {
            snprintf(g_last_err, sizeof(g_last_err), "%s: n=%d needs more than 65535 blocks (Fermi gridDim.x limit); max n = 16776960", "saxpy", n);
            return MC_ERROR_INVALID_VALUE;
        }
        void* args[4];
        args[0] = &un; args[1] = &a; args[2] = &px; args[3] = &py;
        return mc_launch(K_SAXPY, (un + 255) / 256, 1, 256, 1, args, (uintptr_t)n * sizeof(float));
    }
    {
        const float* fx = (const float*)x; float* fy = (float*)y;
        int i;
        for (i = 0; i < n; ++i) fy[i] = alpha * fx[i] + fy[i];
    }
    mc_log("saxpy(CPU_SHIM)", (uintptr_t)n * sizeof(float));
    return MC_SUCCESS;
}

mcError_t mcReduceSumF32(void* x, int n, float* result) {
    mcInit();
    if (!x || !result || n < 0) return MC_ERROR_INVALID_VALUE;
    if (n == 0) { *result = 0.0f; return MC_SUCCESS; }
    if (g_gpu) {
        mc_devptr px = (mc_devptr)(uintptr_t)x, pout = 0;
        unsigned un = (unsigned)n, blocks = (un + 255) / 256;
        float zero = 0.0f;
        void* args[3];
        mcError_t e;
        int rc;
        if (blocks > 120) blocks = 120;               /* grid-stride loop covers the rest */
        if ((e = mc_kernel_check(K_REDUCE)) != MC_SUCCESS) return e;
        if ((rc = cu.cuMemAlloc(&pout, sizeof(float))) != 0) return mc_drv_fail("cuMemAlloc", rc);
        if ((rc = cu.cuMemcpyHtoD(pout, &zero, sizeof(float))) != 0) { cu.cuMemFree(pout); return mc_drv_fail("cuMemcpyHtoD", rc); }
        args[0] = &px; args[1] = &pout; args[2] = &un;
        e = mc_launch(K_REDUCE, blocks, 1, 256, 1, args, (uintptr_t)n * sizeof(float));
        if (e == MC_SUCCESS && (rc = cu.cuCtxSynchronize()) != 0) e = mc_drv_fail("cuCtxSynchronize", rc);
        if (e == MC_SUCCESS && (rc = cu.cuMemcpyDtoH(result, pout, sizeof(float))) != 0) e = mc_drv_fail("cuMemcpyDtoH", rc);
        cu.cuMemFree(pout);
        return e;
    }
    {
        const float* fx = (const float*)x;
        double s = 0.0;
        int i;
        for (i = 0; i < n; ++i) s += fx[i];
        *result = (float)s;
    }
    mc_log("reduce_sum(CPU_SHIM)", (uintptr_t)n * sizeof(float));
    return MC_SUCCESS;
}


/* y[r] = sum_c W[r*cols+c] * x[c]; all device pointers (CPU shim: plain host pointers). */
mcError_t mcGemvF32(void* W, void* x, void* y, int rows, int cols) {
    mcInit();
    if (!W || !x || !y || rows < 0 || cols < 0) return MC_ERROR_INVALID_VALUE;
    if (rows == 0) return MC_SUCCESS;
    if (g_gpu) {
        mc_devptr pw = (mc_devptr)(uintptr_t)W, px = (mc_devptr)(uintptr_t)x, py = (mc_devptr)(uintptr_t)y;
        unsigned ur = (unsigned)rows, uc = (unsigned)cols;
        void* args[5];
        args[0] = &pw; args[1] = &px; args[2] = &py; args[3] = &ur; args[4] = &uc;
        return mc_launch(K_GEMV, (ur + 3) / 4, 1, 128, 1, args, (uintptr_t)rows * (uintptr_t)cols * sizeof(float));
    }
    {
        const float* fw = (const float*)W; const float* fx = (const float*)x; float* fy = (float*)y;
        int r, c;
        for (r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (c = 0; c < cols; ++c) acc += (double)fw[(size_t)r * cols + c] * (double)fx[c];
            fy[r] = (float)acc;
        }
    }
    mc_log("gemv(CPU_SHIM)", (uintptr_t)rows * (uintptr_t)cols * sizeof(float));
    return MC_SUCCESS;
}


/* Host helper: split ggml Q4_0 blocks (18 bytes: f16 d + 16 qs) into aligned arrays
 * d_out[nblocks] (uint16 f16 scales) and qs_out[nblocks*16]. */
void mcRepackQ4_0(const void* ggml_blocks, uintptr_t nblocks, void* d_out, void* qs_out) {
    const unsigned char* src = (const unsigned char*)ggml_blocks;
    unsigned char* d = (unsigned char*)d_out;
    unsigned char* qs = (unsigned char*)qs_out;
    uintptr_t i;
    for (i = 0; i < nblocks; ++i) {
        d[2 * i] = src[18 * i];
        d[2 * i + 1] = src[18 * i + 1];
        memcpy(qs + 16 * i, src + 18 * i + 2, 16);
    }
}

void mcRepackQ4_1(const void* ggml_blocks, uintptr_t nblocks,
                  void* d_out, void* m_out, void* qs_out) {
    const unsigned char* src = (const unsigned char*)ggml_blocks;
    unsigned char* d = (unsigned char*)d_out;
    unsigned char* m = (unsigned char*)m_out;
    unsigned char* qs = (unsigned char*)qs_out;
    uintptr_t i;
    for (i = 0; i < nblocks; ++i) {
        d[2 * i] = src[20 * i];
        d[2 * i + 1] = src[20 * i + 1];
        m[2 * i] = src[20 * i + 2];
        m[2 * i + 1] = src[20 * i + 3];
        memcpy(qs + 16 * i, src + 20 * i + 4, 16);
    }
}

void mcRepackQ8_0(const void* ggml_blocks, uintptr_t nblocks,
                  void* d_out, void* qs_out) {
    const unsigned char* src = (const unsigned char*)ggml_blocks;
    unsigned char* d = (unsigned char*)d_out;
    unsigned char* qs = (unsigned char*)qs_out;
    uintptr_t i;
    for (i = 0; i < nblocks; ++i) {
        d[2 * i] = src[34 * i];
        d[2 * i + 1] = src[34 * i + 1];
        memcpy(qs + 32 * i, src + 34 * i + 2, 32);
    }
}

static float mc_half_to_float(unsigned h) {
    unsigned s = (h >> 15) & 1, e = (h >> 10) & 31, m = h & 1023, bits;
    float v;
    if (e == 0) {                                   /* zero / subnormal: m * 2^-24 */
        v = (float)m * (1.0f / 16777216.0f);
        return s ? -v : v;
    }
    bits = (s << 31) | ((e == 31 ? 255u : e + 112u) << 23) | (m << 13);
    memcpy(&v, &bits, sizeof v);
    return v;
}

/* y = dequant(W_q4_0) * x ; qs/d from mcRepackQ4_0; cols must be a multiple of 32. */
mcError_t mcGemvQ4_0F32(void* qs, void* d, void* x, void* y, int rows, int cols) {
    mcInit();
    if (!qs || !d || !x || !y || rows < 0 || cols < 0 || (cols & 31)) return MC_ERROR_INVALID_VALUE;
    if (rows == 0) return MC_SUCCESS;
    if (g_gpu) {
        mc_devptr pq = (mc_devptr)(uintptr_t)qs, pd = (mc_devptr)(uintptr_t)d;
        mc_devptr px = (mc_devptr)(uintptr_t)x, py = (mc_devptr)(uintptr_t)y;
        unsigned ur = (unsigned)rows, uc = (unsigned)cols;
        void* args[6];
        if ((ur + 3) / 4 > 65535) {
            snprintf(g_last_err, sizeof(g_last_err), "gemv_q4_0: rows=%d exceeds Fermi grid limit (max 262140)", rows);
            return MC_ERROR_INVALID_VALUE;
        }
        args[0] = &pq; args[1] = &pd; args[2] = &px; args[3] = &py; args[4] = &ur; args[5] = &uc;
        return mc_launch(K_GEMV_Q4, (ur + 3) / 4, 1, 128, 1, args, (uintptr_t)rows * (uintptr_t)(cols / 32) * 18);
    }
    {
        const unsigned char* bq = (const unsigned char*)qs;
        const unsigned char* bd = (const unsigned char*)d;
        const float* fx = (const float*)x; float* fy = (float*)y;
        int nb = cols / 32, r, b, j;
        for (r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (b = 0; b < nb; ++b) {
                size_t bi = (size_t)r * nb + b;
                float dv = mc_half_to_float((unsigned)bd[2 * bi] | ((unsigned)bd[2 * bi + 1] << 8));
                const unsigned char* q = bq + 16 * bi;
                double s = 0.0;
                for (j = 0; j < 16; ++j) {
                    s += (double)((int)(q[j] & 15) - 8) * fx[b * 32 + j];
                    s += (double)((int)(q[j] >> 4) - 8) * fx[b * 32 + 16 + j];
                }
                acc += (double)dv * s;
            }
            fy[r] = (float)acc;
        }
    }
    mc_log("gemv_q4_0(CPU_SHIM)", 0);
    return MC_SUCCESS;
}

mcError_t mcGemvQ4_1F32(void* qs, void* d, void* m, void* x, void* y,
                        int rows, int cols) {
    mcInit();
    if (!qs || !d || !m || !x || !y || rows < 0 || cols < 0 || (cols & 31))
        return MC_ERROR_INVALID_VALUE;
    if (rows == 0) return MC_SUCCESS;
    if (g_gpu) {
        mc_devptr pq = (mc_devptr)(uintptr_t)qs, pd = (mc_devptr)(uintptr_t)d;
        mc_devptr pm = (mc_devptr)(uintptr_t)m, px = (mc_devptr)(uintptr_t)x;
        mc_devptr py = (mc_devptr)(uintptr_t)y;
        unsigned ur = (unsigned)rows, uc = (unsigned)cols;
        void* args[7];
        if ((ur + 3) / 4 > 65535) {
            snprintf(g_last_err, sizeof(g_last_err),
                     "gemv_q4_1: rows=%d exceeds Fermi grid limit", rows);
            return MC_ERROR_INVALID_VALUE;
        }
        args[0] = &pq; args[1] = &pd; args[2] = &pm; args[3] = &px;
        args[4] = &py; args[5] = &ur; args[6] = &uc;
        return mc_launch(K_GEMV_Q4_1, (ur + 3) / 4, 1, 128, 1, args,
                         (uintptr_t)rows * (uintptr_t)(cols / 32) * 20);
    }
    {
        const unsigned char* bq = (const unsigned char*)qs;
        const unsigned char* bd = (const unsigned char*)d;
        const unsigned char* bm = (const unsigned char*)m;
        const float* fx = (const float*)x; float* fy = (float*)y;
        int nb = cols / 32, r, b, j;
        for (r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (b = 0; b < nb; ++b) {
                size_t bi = (size_t)r * nb + b;
                float dv = mc_half_to_float((unsigned)bd[2 * bi] | ((unsigned)bd[2 * bi + 1] << 8));
                float mv = mc_half_to_float((unsigned)bm[2 * bi] | ((unsigned)bm[2 * bi + 1] << 8));
                const unsigned char* q = bq + 16 * bi;
                double s = 0.0, xsum = 0.0;
                for (j = 0; j < 16; ++j) {
                    s += (double)(q[j] & 15) * fx[b * 32 + j];
                    s += (double)(q[j] >> 4) * fx[b * 32 + 16 + j];
                }
                for (j = 0; j < 32; ++j) xsum += fx[b * 32 + j];
                acc += (double)dv * s + (double)mv * xsum;
            }
            fy[r] = (float)acc;
        }
    }
    mc_log("gemv_q4_1(CPU_SHIM)", 0);
    return MC_SUCCESS;
}

mcError_t mcGemvQ8_0F32(void* qs, void* d, void* x, void* y,
                        int rows, int cols) {
    mcInit();
    if (!qs || !d || !x || !y || rows < 0 || cols < 0 || (cols & 31))
        return MC_ERROR_INVALID_VALUE;
    if (rows == 0) return MC_SUCCESS;
    if (g_gpu) {
        mc_devptr pq = (mc_devptr)(uintptr_t)qs, pd = (mc_devptr)(uintptr_t)d;
        mc_devptr px = (mc_devptr)(uintptr_t)x, py = (mc_devptr)(uintptr_t)y;
        unsigned ur = (unsigned)rows, uc = (unsigned)cols;
        void* args[6];
        if ((ur + 3) / 4 > 65535) {
            snprintf(g_last_err, sizeof(g_last_err),
                     "gemv_q8_0: rows=%d exceeds Fermi grid limit", rows);
            return MC_ERROR_INVALID_VALUE;
        }
        args[0] = &pq; args[1] = &pd; args[2] = &px; args[3] = &py;
        args[4] = &ur; args[5] = &uc;
        return mc_launch(K_GEMV_Q8, (ur + 3) / 4, 1, 128, 1, args,
                         (uintptr_t)rows * (uintptr_t)(cols / 32) * 34);
    }
    {
        const unsigned char* bq = (const unsigned char*)qs;
        const unsigned char* bd = (const unsigned char*)d;
        const float* fx = (const float*)x; float* fy = (float*)y;
        int nb = cols / 32, r, b, j;
        for (r = 0; r < rows; ++r) {
            double acc = 0.0;
            for (b = 0; b < nb; ++b) {
                size_t bi = (size_t)r * nb + b;
                float dv = mc_half_to_float((unsigned)bd[2 * bi] | ((unsigned)bd[2 * bi + 1] << 8));
                const signed char* q = (const signed char*)(bq + 32 * bi);
                double s = 0.0;
                for (j = 0; j < 32; ++j)
                    s += (double)q[j] * fx[b * 32 + j];
                acc += (double)dv * s;
            }
            fy[r] = (float)acc;
        }
    }
    mc_log("gemv_q8_0(CPU_SHIM)", 0);
    return MC_SUCCESS;
}

mcError_t mcMatMulF32Variant(void* A, void* B, void* C, int n,
                             mcMatMulVariant variant) {
    mcInit();
    if (!A || !B || !C || n < 0 ||
        variant < MC_MATMUL_AUTO || variant > MC_MATMUL_TILED)
        return MC_ERROR_INVALID_VALUE;
    if (n == 0) return MC_SUCCESS;
    if (g_gpu) {
        mc_devptr pa = (mc_devptr)(uintptr_t)A, pb = (mc_devptr)(uintptr_t)B, pc = (mc_devptr)(uintptr_t)C;
        unsigned un = (unsigned)n, g = (un + 15) / 16;
        void* args[4];
        int kernel;
        args[0] = &pa; args[1] = &pb; args[2] = &pc; args[3] = &un;
        if (variant == MC_MATMUL_NAIVE) kernel = K_MATMUL;
        else if (variant == MC_MATMUL_TILED) kernel = K_MATMUL_TILED;
        else kernel = n >= g_matmul_auto_threshold && g_k[K_MATMUL_TILED].ok
                        ? K_MATMUL_TILED : K_MATMUL;
        if (variant == MC_MATMUL_TILED && !g_k[K_MATMUL_TILED].ok)
            return mc_kernel_check(K_MATMUL_TILED);
        return mc_launch(kernel, g, g, 16, 16, args, (uintptr_t)n * n * sizeof(float));
    }
    {
        const float* a = (const float*)A; const float* b = (const float*)B; float* c = (float*)C;
        int i, j, k;
        for (i = 0; i < n; ++i) {
            for (j = 0; j < n; ++j) c[(size_t)i * n + j] = 0.0f;
            for (k = 0; k < n; ++k) {
                float aik = a[(size_t)i * n + k];
                for (j = 0; j < n; ++j) c[(size_t)i * n + j] += aik * b[(size_t)k * n + j];
            }
        }
    }
    mc_log("matmul(CPU_SHIM)", (uintptr_t)n * n * sizeof(float));
    return MC_SUCCESS;
}

mcError_t mcMatMulF32(void* A, void* B, void* C, int n) {
    return mcMatMulF32Variant(A, B, C, n, MC_MATMUL_AUTO);
}

mcError_t mcSetMatMulAutoThreshold(int threshold) {
    if (threshold < 0) return MC_ERROR_INVALID_VALUE;
    g_matmul_auto_threshold = threshold;
    g_matmul_threshold_user_set = 1;
    return MC_SUCCESS;
}

int mcGetMatMulAutoThreshold(void) {
    return g_matmul_auto_threshold;
}

mcError_t mcMandelbrot(void* out, int w, int h, int max_iter, float x0, float y0, float dx, float dy) {
    mcInit();
    if (!out || w <= 0 || h <= 0 || max_iter < 0) return MC_ERROR_INVALID_VALUE;
    if (g_gpu) {
        mc_devptr po = (mc_devptr)(uintptr_t)out;
        unsigned uw = (unsigned)w, uh = (unsigned)h, um = (unsigned)max_iter;
        float fx0 = x0, fy0 = y0, fdx = dx, fdy = dy;
        void* args[8];
        args[0] = &po; args[1] = &uw; args[2] = &uh; args[3] = &um;
        args[4] = &fx0; args[5] = &fy0; args[6] = &fdx; args[7] = &fdy;
        return mc_launch(K_MANDEL, (uw + 15) / 16, (uh + 15) / 16, 16, 16, args, (uintptr_t)w * h * sizeof(int));
    }
    {
        int* o = (int*)out;
        int px, py;
        for (py = 0; py < h; ++py) {
            for (px = 0; px < w; ++px) {
                float cx = x0 + (float)px * dx, cy = y0 + (float)py * dy;
                float zr = 0.0f, zi = 0.0f;
                int it = 0;
                while (it < max_iter) {
                    float zr2 = zr * zr, zi2 = zi * zi;
                    float t;
                    if (zr2 + zi2 > 4.0f) break;
                    t = zr2 - zi2 + cx;
                    zi = (zr * zi + zr * zi) + cy;
                    zr = t;
                    ++it;
                }
                o[(size_t)py * w + px] = it;
            }
        }
    }
    mc_log("mandelbrot(CPU_SHIM)", (uintptr_t)w * h * sizeof(int));
    return MC_SUCCESS;
}

mcError_t mcSynchronize(void) {
    mcInit();
    if (g_gpu) {
        int rc;
        mcError_t e = mc_context_current();
        if (e != MC_SUCCESS) return e;
        rc = cu.cuCtxSynchronize();
        return rc ? mc_drv_fail("cuCtxSynchronize", rc) : MC_SUCCESS;
    }
    return MC_SUCCESS;
}

mcError_t mcGetDeviceInfo(mcDeviceInfo* info) {
    mcInit();
    if (!info) return MC_ERROR_INVALID_VALUE;
    *info = g_info;
    return MC_SUCCESS;
}

const char* mcGetKernelReport(void) {
    int i;
    size_t off = 0;
    mcInit();
    g_report[0] = 0;
    for (i = 0; i < K_COUNT; ++i) {
        int w = snprintf(g_report + off, sizeof(g_report) - off, "  %-11s %s\n", g_k[i].name, g_k[i].msg);
        if (w < 0 || (size_t)w >= sizeof(g_report) - off) break;
        off += (size_t)w;
    }
    return g_report;
}

const char* mcGetBackendName(void)      { mcInit(); return g_backend; }
const char* mcGetInitMessage(void)      { mcInit(); return g_init_msg; }
const char* mcGetLastErrorString(void)  { return g_last_err; }


/* ---- v0.4 host router and reusable device workspace (single-threaded) ---- */
#ifdef _WIN32
static double mc_ms(void) {
    LARGE_INTEGER f,t;
    QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return 1000.0*(double)t.QuadPart/(double)f.QuadPart;
}
#else
#include <time.h>
static double mc_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC,&t);
    return 1000.0*t.tv_sec+t.tv_nsec/1e6;
}
#endif
static void *ws[4];
static uintptr_t ws_size[4];
static const void* ws_host[4];
static uintptr_t ws_host_size[4];

void mcReleaseWorkspace(void) {
    int i;
    if (!g_inited || !g_gpu) return;
    if (mc_context_current() != MC_SUCCESS) return;
    cu.cuCtxSynchronize();
    for(i=0;i<4;i++) {
        if(ws[i]) cu.cuMemFree((mc_devptr)(uintptr_t)ws[i]);
        ws[i]=NULL; ws_size[i]=0;
        ws_host[i]=NULL; ws_host_size[i]=0;
    }
}
static mcError_t reserve_ws(int i, uintptr_t bytes) {
    void *p=NULL;
    mcError_t e;
    if(ws[i] && ws_size[i]>=bytes) return MC_SUCCESS;
    e=mcMalloc(&p,bytes);
    if(e) return e;
    if(ws[i]) mcFree(ws[i]);
    ws[i]=p; ws_size[i]=bytes;
    return MC_SUCCESS;
}
static int ws_resident(int i, const void* host, uintptr_t bytes) {
    return ws[i] && ws_host[i] == host && ws_host_size[i] == bytes;
}
static mcError_t upload_ws(int i, const void* host, uintptr_t bytes) {
    mcError_t e = reserve_ws(i, bytes);
    if(e) return e;
    if(ws_resident(i, host, bytes)) return MC_SUCCESS;
    e = mcMemcpyHostToDevice(ws[i], host, bytes);
    if(e) return e;
    ws_host[i] = host;
    ws_host_size[i] = bytes;
    return MC_SUCCESS;
}
mcRoute mcGetAutoRoute(mcOperation operation, int inputs_resident) {
    mcInit();
    if(!g_gpu) return MC_ROUTE_CPU;
    if(operation == MC_OP_VEC_ADD && g_k[K_VECADD].ok)
        return inputs_resident ? MC_ROUTE_GPU : MC_ROUTE_CPU;
    if(operation == MC_OP_SAXPY && g_k[K_SAXPY].ok)
        return inputs_resident ? MC_ROUTE_GPU : MC_ROUTE_CPU;
    if(operation == MC_OP_REDUCE && g_k[K_REDUCE].ok)
        return inputs_resident ? MC_ROUTE_GPU : MC_ROUTE_CPU;
    if(operation == MC_OP_MATMUL)
        return g_k[K_MATMUL_TILED].ok || g_k[K_MATMUL].ok
               ? MC_ROUTE_GPU : MC_ROUTE_CPU;
    return MC_ROUTE_CPU;
}
void mcInvalidateHostResidency(const void* host) {
    int i;
    if(!host) return;
    for(i=0;i<4;i++)
        if(ws_host[i]==host) {
            ws_host[i]=NULL;
            ws_host_size[i]=0;
        }
}
static int route_valid(mcRoute r) { return r==MC_ROUTE_AUTO || r==MC_ROUTE_CPU || r==MC_ROUTE_GPU; }
static int use_gpu(mcRoute r,int kernel,int compute) {
    return r!=MC_ROUTE_CPU && g_gpu && g_k[kernel].ok && (r==MC_ROUTE_GPU || compute);
}
static mcError_t route_check(mcRoute r,int gpu) {
    if(!route_valid(r)) return MC_ERROR_INVALID_VALUE;
    if(r==MC_ROUTE_GPU && !gpu) return MC_ERROR_NOT_SUPPORTED;
    return MC_SUCCESS;
}
static void profile_start(mcProfile *p,int gpu) {
    if(p) { memset(p,0,sizeof(*p)); p->used_gpu=gpu; }
}
static int vector_bytes(int n,uintptr_t *b) {
    if(n<0 || (uint64_t)(unsigned)n*sizeof(float)>UINTPTR_MAX) return 0;
    *b=(uintptr_t)n*sizeof(float); return 1;
}
static int matrix_bytes(int n,uintptr_t *b) {
    uint64_t v;
    if(n<0) return 0;
    v=(uint64_t)(unsigned)n*(unsigned)n;
    if(v>UINTPTR_MAX/sizeof(float) || v>UINT32_MAX) return 0;
    *b=(uintptr_t)(v*sizeof(float)); return 1;
}
/* CPU path is deliberately independent of mcMalloc device pointers. */
mcError_t mcHostVecAddF32(const float*a,const float*b,float*c,int n,mcRoute r,mcProfile*p) {
    uintptr_t bytes; int gpu,i,resident; double t,t0=mc_ms(); mcError_t e;
    mcInit();
    if(!vector_bytes(n,&bytes)) return MC_ERROR_INVALID_VALUE;
    resident=ws_resident(0,a,bytes) && ws_resident(1,b,bytes);
    gpu=use_gpu(r,K_VECADD,mcGetAutoRoute(MC_OP_VEC_ADD,resident)==MC_ROUTE_GPU);
    profile_start(p,gpu);
    if((e=route_check(r,gpu))) return e;
    if(!a||!b||!c) return MC_ERROR_INVALID_VALUE;
    if(!n) return MC_SUCCESS;
    if(!gpu) { for(i=0;i<n;i++) c[i]=a[i]+b[i]; }
    else {
        if((e=reserve_ws(0,bytes))||(e=reserve_ws(1,bytes))||(e=reserve_ws(2,bytes))) return e;
        t=mc_ms();
        if((e=upload_ws(0,a,bytes))||(e=upload_ws(1,b,bytes))) return e;
        if(p) p->h2d_ms=mc_ms()-t;
        t=mc_ms();
        if((e=mcVecAddF32(ws[0],ws[1],ws[2],n))||(e=mcSynchronize())) return e;
        if(p) p->kernel_ms=mc_ms()-t;
        t=mc_ms(); e=mcMemcpyDeviceToHost(c,ws[2],bytes);
        if(e) return e;
        if(p) p->d2h_ms=mc_ms()-t;
    }
    if(p) { p->resident_inputs=resident; p->total_ms=mc_ms()-t0; }
    return MC_SUCCESS;
}
mcError_t mcHostSaxpyF32(int n,float alpha,const float*x,float*y,mcRoute r,mcProfile*p) {
    uintptr_t bytes; int gpu,i,resident; double t,t0=mc_ms(); mcError_t e;
    mcInit(); if(!vector_bytes(n,&bytes)) return MC_ERROR_INVALID_VALUE;
    resident=ws_resident(0,x,bytes) && ws_resident(1,y,bytes);
    gpu=use_gpu(r,K_SAXPY,mcGetAutoRoute(MC_OP_SAXPY,resident)==MC_ROUTE_GPU);
    profile_start(p,gpu);
    if((e=route_check(r,gpu))) return e;
    if(!x||!y) return MC_ERROR_INVALID_VALUE;
    if(!n) return MC_SUCCESS;
    if(!gpu) { for(i=0;i<n;i++) y[i]=alpha*x[i]+y[i]; }
    else {
        if((e=reserve_ws(0,bytes))||(e=reserve_ws(1,bytes))) return e;
        t=mc_ms();
        if((e=upload_ws(0,x,bytes))||(e=upload_ws(1,y,bytes))) return e;
        if(p) p->h2d_ms=mc_ms()-t;
        t=mc_ms();
        if((e=mcSaxpyF32(n,alpha,ws[0],ws[1]))||(e=mcSynchronize())) return e;
        if(p) p->kernel_ms=mc_ms()-t;
        t=mc_ms(); e=mcMemcpyDeviceToHost(y,ws[1],bytes);
        if(e) return e;
        if(p) p->d2h_ms=mc_ms()-t;
    }
    if(p) { p->resident_inputs=resident; p->total_ms=mc_ms()-t0; }
    return MC_SUCCESS;
}
mcError_t mcHostReduceSumF32(const float*x,int n,float*out,mcRoute r,mcProfile*p) {
    uintptr_t bytes; int gpu,i,resident; double t,t0=mc_ms(),sum=0; mcError_t e;
    mcInit(); if(!vector_bytes(n,&bytes)) return MC_ERROR_INVALID_VALUE;
    resident=ws_resident(0,x,bytes);
    gpu=use_gpu(r,K_REDUCE,mcGetAutoRoute(MC_OP_REDUCE,resident)==MC_ROUTE_GPU);
    profile_start(p,gpu);
    if((e=route_check(r,gpu))) return e;
    if(!x||!out) return MC_ERROR_INVALID_VALUE;
    if(!n) { *out=0; return MC_SUCCESS; }
    if(!gpu) { for(i=0;i<n;i++) sum+=x[i]; *out=(float)sum; }
    else {
        if((e=reserve_ws(0,bytes))) return e;
        t=mc_ms(); if((e=upload_ws(0,x,bytes))) return e;
        if(p) p->h2d_ms=mc_ms()-t;
        {
            mc_devptr px, po; unsigned un=(unsigned)n, blocks=(un+255)/256;
            float zero=0; void *args[3];
            if(blocks>120) blocks=120;
            if((e=reserve_ws(3,sizeof(float)))) return e;
            t=mc_ms(); if((e=mcMemcpyHostToDevice(ws[3],&zero,sizeof(float)))) return e;
            if(p) p->h2d_ms+=mc_ms()-t;
            px=(mc_devptr)(uintptr_t)ws[0]; po=(mc_devptr)(uintptr_t)ws[3];
            args[0]=&px; args[1]=&po; args[2]=&un;
            t=mc_ms();
            if((e=mc_launch(K_REDUCE,blocks,1,256,1,args,bytes))||(e=mcSynchronize())) return e;
            if(p) p->kernel_ms=mc_ms()-t;
            t=mc_ms(); e=mcMemcpyDeviceToHost(out,ws[3],sizeof(float));
            if(e) return e;
            if(p) p->d2h_ms=mc_ms()-t;
        }
    }
    if(p) { p->resident_inputs=resident; p->total_ms=mc_ms()-t0; }
    return MC_SUCCESS;
}
mcError_t mcHostMatMulF32(const float*a,const float*b,float*c,int n,mcRoute r,mcProfile*p) {
    uintptr_t bytes; int gpu,i,j,k,resident; double t,t0=mc_ms(); mcError_t e;
    mcInit(); if(!matrix_bytes(n,&bytes)) return MC_ERROR_INVALID_VALUE;
    resident=ws_resident(0,a,bytes) && ws_resident(1,b,bytes);
    gpu=use_gpu(r,g_k[K_MATMUL_TILED].ok?K_MATMUL_TILED:K_MATMUL,
                mcGetAutoRoute(MC_OP_MATMUL,resident)==MC_ROUTE_GPU);
    profile_start(p,gpu);
    if((e=route_check(r,gpu))) return e;
    if(!a||!b||!c) return MC_ERROR_INVALID_VALUE;
    if(!n) return MC_SUCCESS;
    if(!gpu) {
        for(i=0;i<n;i++) {
            for(j=0;j<n;j++) c[(size_t)i*n+j]=0;
            for(k=0;k<n;k++) {
                float v=a[(size_t)i*n+k];
                for(j=0;j<n;j++) c[(size_t)i*n+j]+=v*b[(size_t)k*n+j];
            }
        }
    } else {
        if((e=reserve_ws(0,bytes))||(e=reserve_ws(1,bytes))||(e=reserve_ws(2,bytes))) return e;
        t=mc_ms();
        if((e=upload_ws(0,a,bytes))||(e=upload_ws(1,b,bytes))) return e;
        if(p) p->h2d_ms=mc_ms()-t;
        t=mc_ms(); if((e=mcMatMulF32(ws[0],ws[1],ws[2],n))||(e=mcSynchronize())) return e;
        if(p) p->kernel_ms=mc_ms()-t;
        t=mc_ms(); e=mcMemcpyDeviceToHost(c,ws[2],bytes);
        if(e) return e;
        if(p) p->d2h_ms=mc_ms()-t;
    }
    if(p) { p->resident_inputs=resident; p->total_ms=mc_ms()-t0; }
    return MC_SUCCESS;
}
