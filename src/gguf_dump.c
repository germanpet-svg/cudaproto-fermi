/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/* gguf_dump: prints metadata and the tensor table of a GGUF file (v2/v3), no dependencies.
 *   gguf_dump model.gguf dump.txt
 * Arrays of numbers print up to 64 elements; string arrays print only their length.
 */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static FILE* f;
static FILE* out;
#define printf(...) fprintf(out, __VA_ARGS__)
static void rd(void* p, size_t n) {
    if (fread(p, 1, n, f) != n) { fprintf(stderr, "unexpected end of file\n"); exit(1); }
}
static uint32_t u32(void) { uint32_t v; rd(&v, 4); return v; }
static uint64_t u64(void) { uint64_t v; rd(&v, 8); return v; }
static char* rstr(uint64_t* lenout) {
    uint64_t n = u64(); char* s;
    if (n > (1u << 28)) { fprintf(stderr, "absurd string length %llu\n", (unsigned long long)n); exit(1); }
    s = (char*)malloc((size_t)n + 1); rd(s, (size_t)n); s[n] = 0;
    if (lenout) *lenout = n;
    return s;
}
static size_t tsize(uint32_t t) {
    switch (t) { case 0: case 1: case 7: return 1; case 2: case 3: return 2; case 4: case 5: case 6: return 4;
                 case 10: case 11: case 12: return 8; case 8: return 0; default: return 0; }
}
static void pval(uint32_t t, int quiet);
static void skip_array(void) {
    uint32_t et = u32(); uint64_t n = u64(), k;
    for (k = 0; k < n; ++k) { if (et == 9) skip_array(); else pval(et, 1); }
}
static void pval(uint32_t t, int quiet) {
    union { int8_t i8; uint8_t u8; int16_t i16; uint16_t u16; int32_t i32; uint32_t u32; float f; int64_t i64; uint64_t u64; double d; } v;
    if (t == 9) { skip_array(); if (!quiet) printf("[nested array]"); return; }
    if (t == 8) { char* s = rstr(NULL); if (!quiet) { if (strlen(s) > 120) printf("\"%.120s...\"", s); else printf("\"%s\"", s); } free(s); return; }
    rd(&v, tsize(t));
    if (quiet) return;
    switch (t) {
        case 0: printf("%u", v.u8); break;  case 1: printf("%d", v.i8); break;
        case 2: printf("%u", v.u16); break; case 3: printf("%d", v.i16); break;
        case 4: printf("%u", v.u32); break; case 5: printf("%d", v.i32); break;
        case 6: printf("%.9g", v.f); break; case 7: printf("%s", v.u8 ? "true" : "false"); break;
        case 10: printf("%llu", (unsigned long long)v.u64); break; case 11: printf("%lld", (long long)v.i64); break;
        case 12: printf("%.17g", v.d); break;
        default: printf("?"); break;
    }
}
static const char* gtype(uint32_t t) {
    static const char* n[] = {"F32","F16","Q4_0","Q4_1","?4","?5","Q5_0","Q5_1","Q8_0","Q8_1","Q2_K","Q3_K","Q4_K","Q5_K","Q6_K","Q8_K"};
    if (t < 16) return n[t];
    if (t == 30) return "BF16";
    return "other";
}

int main(int argc, char** argv) {
    char magic[4]; uint32_t ver; uint64_t nt, nk, i, k;
    if (argc < 2) { fprintf(stderr, "usage: gguf_dump file.gguf [out.txt]\n"); return 1; }
    f = fopen(argv[1], "rb");
    if (!f) { perror(argv[1]); return 1; }
    out = stdout;
    if (argc > 2) { out = fopen(argv[2], "w"); if (!out) { perror(argv[2]); return 1; } }
    setvbuf(out, NULL, _IOFBF, 1 << 16);
    rd(magic, 4);
    if (memcmp(magic, "GGUF", 4)) { fprintf(stderr, "not a GGUF file\n"); return 1; }
    ver = u32(); nt = u64(); nk = u64();
    fprintf(stderr, "GGUF v%u: %llu tensors, %llu metadata entries\n", ver, (unsigned long long)nt, (unsigned long long)nk);
    printf("GGUF v%u  tensors=%llu  kv=%llu\n\n== metadata ==\n", ver, (unsigned long long)nt, (unsigned long long)nk);
    for (i = 0; i < nk; ++i) {
        char* key = rstr(NULL); uint32_t t = u32();
        printf("%s = ", key);
        if (t == 9) {
            uint32_t et = u32(); uint64_t n = u64();
            printf("[%s x %llu]", et == 8 ? "string" : "num", (unsigned long long)n);
            if (et == 8) { for (k = 0; k < n; ++k) { char* s = rstr(NULL); if (k < 3 && n < 100000) printf(" \"%.40s\"", s); free(s); } }
            else { printf(" "); for (k = 0; k < n; ++k) { pval(et, k >= 64); if (k < 64) printf(k + 1 < n ? "," : ""); } if (n > 64) printf(",..."); }
        } else pval(t, 0);
        printf("\n"); fflush(out); free(key);
    }
    printf("\n== tensors (name | dims | type | offset) ==\n");
    for (i = 0; i < nt; ++i) {
        char* name = rstr(NULL); uint32_t nd = u32(), tp; uint64_t d[8] = {0}, off; uint32_t j;
        for (j = 0; j < nd && j < 8; ++j) d[j] = u64();
        tp = u32(); off = u64();
        printf("%-48s [", name);
        for (j = 0; j < nd; ++j) printf(j ? ", %llu" : "%llu", (unsigned long long)d[j]);
        printf("] %-5s %llu\n", gtype(tp), (unsigned long long)off);
        free(name);
    }
    fclose(f);
    if (out != stdout) { fclose(out); fprintf(stderr, "wrote %s\n", argv[2]); }
    return 0;
}
