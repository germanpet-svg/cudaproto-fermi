/*
 * CUDAPROTO
 * Copyright 2026 German Peña (germanpet)
 *
 * SPDX-License-Identifier: Apache-2.0
 */

/* Minimal SmolLM2-135M GGUF engine (CPU), no external dependencies.
 * Usage: engine model.gguf "prompt"
 */
#include "mycuda.h"
#include <ctype.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#ifdef _WIN32
#include <io.h>
#else
#include <sys/types.h>
#endif

#define GGUF_Q4_0 2
#define GGUF_Q4_1 3
#define GGUF_Q8_0 8
#define GGUF_F32 0

typedef struct {
    char* name;
    uint32_t ndims;
    uint64_t dims[4];
    uint32_t type;
    uint64_t offset;
} Tensor;

typedef struct {
    Tensor* tensor;
    void* d;
    void* q;
    void* m;
    uintptr_t nblocks;
} GpuTensor;

typedef struct {
    FILE* file;
    unsigned char* data;
    size_t data_size;
    Tensor* tensors;
    uint64_t tensor_count;
    char** vocab;
    uint64_t vocab_count;
    char** merges;
    uint64_t merge_count;
    int block_count;
    int embedding_length;
    int feed_forward_length;
    int head_count;
    int head_count_kv;
    int rope_dim;
    int context_length;
    int vocab_size;
    int bos_id;
    int eos_id;
    float rope_base;
    float rms_eps;
    int gpu_active;
    int gpu_initialized;
    GpuTensor* gpu_tensors;
    void* gpu_x;
    void* gpu_y;
    uintptr_t gpu_x_size;
    uintptr_t gpu_y_size;
} Model;

static float* k_cache;
static float* v_cache;
static int cache_context;
static int cache_block_count;
static int cache_n_kv;
static int cache_head_dim;

static void fail(const char* message) {
    fprintf(stderr, "engine: %s\n", message);
    exit(1);
}

static double now_ms(void) {
    return (double)clock() * 1000.0 / (double)CLOCKS_PER_SEC;
}

static void gpu_prepare(Model* m);
static void gpu_release(Model* m);
static void gpu_mat_vec(Model* m, Tensor* t, const float* x, float* y);

static uint64_t file_tell(FILE* f) {
#ifdef _WIN32
    __int64 pos = _ftelli64(f);
#else
    off_t pos = ftello(f);
#endif
    if (pos < 0) fail("cannot determine GGUF file position");
    return (uint64_t)pos;
}

static void file_seek(FILE* f, uint64_t pos) {
#ifdef _WIN32
    if (_fseeki64(f, (__int64)pos, SEEK_SET) != 0)
#else
    if (fseeko(f, (off_t)pos, SEEK_SET) != 0)
#endif
        fail("cannot seek in GGUF file");
}

static void read_exact(FILE* f, void* out, size_t count) {
    if (fread(out, 1, count, f) != count) fail("unexpected end of GGUF");
}

static uint8_t read_u8(FILE* f) {
    uint8_t v; read_exact(f, &v, 1); return v;
}

static uint16_t read_u16(FILE* f) {
    uint16_t v; read_exact(f, &v, 2); return v;
}

static uint32_t read_u32(FILE* f) {
    uint32_t v; read_exact(f, &v, 4); return v;
}

static uint64_t read_u64(FILE* f) {
    uint64_t v; read_exact(f, &v, 8); return v;
}

static int32_t read_i32(FILE* f) {
    int32_t v; read_exact(f, &v, 4); return v;
}

static float read_f32(FILE* f) {
    float v; read_exact(f, &v, 4); return v;
}

static double read_f64(FILE* f) {
    double v; read_exact(f, &v, 8); return v;
}

static char* read_string(FILE* f) {
    uint64_t n = read_u64(f);
    char* s;
    if (n > (1u << 28)) fail("absurd GGUF string");
    s = (char*)malloc((size_t)n + 1);
    if (!s) fail("out of memory");
    read_exact(f, s, (size_t)n);
    s[n] = 0;
    return s;
}

static void skip_value(FILE* f, uint32_t type) {
    uint64_t n, i;
    uint32_t elem;
    switch (type) {
        case 0: case 1: case 7: read_u8(f); break;
        case 2: case 3: read_u16(f); break;
        case 4: case 5: case 6: read_u32(f); break;
        case 8: { char* s = read_string(f); free(s); break; }
        case 9:
            elem = read_u32(f); n = read_u64(f);
            for (i = 0; i < n; ++i) skip_value(f, elem);
            break;
        case 10: case 11: read_u64(f); break;
        case 12: read_f64(f); break;
        default: fail("unknown GGUF metadata type");
    }
}

static void parse_scalar(Model* m, const char* key, uint32_t type) {
    uint64_t u64;
    int32_t i32;
    float f32;
    char* s;
    switch (type) {
        case 0: read_u8(m->file); break;
        case 1: read_u8(m->file); break;
        case 2: read_u16(m->file); break;
        case 3: read_u16(m->file); break;
        case 4:
            u64 = read_u32(m->file);
            if (!strcmp(key, "llama.block_count")) m->block_count = (int)u64;
            else if (!strcmp(key, "llama.embedding_length")) m->embedding_length = (int)u64;
            else if (!strcmp(key, "llama.feed_forward_length")) m->feed_forward_length = (int)u64;
            else if (!strcmp(key, "llama.attention.head_count")) m->head_count = (int)u64;
            else if (!strcmp(key, "llama.attention.head_count_kv")) m->head_count_kv = (int)u64;
            else if (!strcmp(key, "llama.rope.dimension_count")) m->rope_dim = (int)u64;
            else if (!strcmp(key, "llama.context_length")) m->context_length = (int)u64;
            else if (!strcmp(key, "llama.vocab_size")) m->vocab_size = (int)u64;
            else if (!strcmp(key, "tokenizer.ggml.bos_token_id")) m->bos_id = (int)u64;
            else if (!strcmp(key, "tokenizer.ggml.eos_token_id")) m->eos_id = (int)u64;
            break;
        case 5:
            i32 = read_i32(m->file);
            if (!strcmp(key, "llama.block_count")) m->block_count = i32;
            break;
        case 6:
            f32 = read_f32(m->file);
            if (!strcmp(key, "llama.rope.freq_base")) m->rope_base = f32;
            else if (!strcmp(key, "llama.attention.layer_norm_rms_epsilon")) m->rms_eps = f32;
            break;
        case 7: read_u8(m->file); break;
        case 8:
            s = read_string(m->file);
            free(s);
            break;
        case 10:
            u64 = read_u64(m->file);
            if (!strcmp(key, "llama.context_length")) m->context_length = (int)u64;
            break;
        case 11: read_u64(m->file); break;
        case 12: read_f64(m->file); break;
        default: fail("unknown scalar type");
    }
}

static void parse_array(Model* m, const char* key, uint32_t elem) {
    uint64_t n = read_u64(m->file), i;
    if (elem == 8 && (!strcmp(key, "tokenizer.ggml.tokens") ||
                       !strcmp(key, "tokenizer.ggml.merges"))) {
        char*** dst = !strcmp(key, "tokenizer.ggml.tokens") ? &m->vocab : &m->merges;
        uint64_t* count = !strcmp(key, "tokenizer.ggml.tokens") ? &m->vocab_count : &m->merge_count;
        *dst = (char**)calloc((size_t)n, sizeof(char*));
        if (!*dst) fail("out of memory");
        *count = n;
        for (i = 0; i < n; ++i) (*dst)[i] = read_string(m->file);
    } else {
        for (i = 0; i < n; ++i) skip_value(m->file, elem);
    }
}

static Tensor* find_tensor(Model* m, const char* name) {
    uint64_t i;
    for (i = 0; i < m->tensor_count; ++i)
        if (!strcmp(m->tensors[i].name, name)) return &m->tensors[i];
    return NULL;
}

static void load_model(Model* m, const char* path) {
    char magic[4];
    uint32_t version, i;
    uint64_t tensor_count, kv_count, pos, file_size;
    m->file = fopen(path, "rb");
    if (!m->file) fail("cannot open model");
    read_exact(m->file, magic, 4);
    if (memcmp(magic, "GGUF", 4)) fail("not a GGUF file");
    version = read_u32(m->file);
    if (version < 2 || version > 3) fail("unsupported GGUF version");
    tensor_count = read_u64(m->file);
    kv_count = read_u64(m->file);
    m->tensor_count = tensor_count;
    m->bos_id = 1; m->eos_id = 2; m->rope_base = 100000.0f; m->rms_eps = 1e-5f;

    for (i = 0; i < kv_count; ++i) {
        char* key = read_string(m->file);
        uint32_t type = read_u32(m->file);
        if (type == 9) {
            uint32_t elem = read_u32(m->file);
            parse_array(m, key, elem);
        } else parse_scalar(m, key, type);
        free(key);
    }

    m->tensors = (Tensor*)calloc((size_t)tensor_count, sizeof(Tensor));
    if (!m->tensors) fail("out of memory");
    for (i = 0; i < tensor_count; ++i) {
        Tensor* t = &m->tensors[i];
        uint32_t j;
        t->name = read_string(m->file);
        t->ndims = read_u32(m->file);
        if (t->ndims > 4) fail("tensor has too many dimensions");
        for (j = 0; j < t->ndims; ++j) t->dims[j] = read_u64(m->file);
        t->type = read_u32(m->file);
        t->offset = read_u64(m->file);
    }

    pos = file_tell(m->file);
    pos = (pos + 31u) & ~(uint64_t)31u;
    file_seek(m->file, 0);
    if (fseek(m->file, 0, SEEK_END) != 0) fail("cannot seek in GGUF file");
    file_size = file_tell(m->file);
    if (file_size < pos) fail("bad GGUF data offset");
    m->data_size = (size_t)(file_size - pos);
    m->data = (unsigned char*)malloc(m->data_size);
    if (!m->data) fail("out of memory");
    file_seek(m->file, pos);
    if (fread(m->data, 1, m->data_size, m->file) != m->data_size)
        fail("cannot read tensor data");
    fclose(m->file);
    m->file = NULL;

    if (!m->vocab || !m->merges || !m->tensor_count) fail("GGUF missing tokenizer/model data");
    if (!m->embedding_length || !m->block_count || !m->head_count)
        fail("GGUF missing Llama metadata");
    gpu_prepare(m);
    if (getenv("ENGINE_LAYERS")) {
        int layers = atoi(getenv("ENGINE_LAYERS"));
        if (layers >= 0 && layers <= m->block_count) m->block_count = layers;
    }
}

static float half_to_float(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exponent = (h >> 10) & 31;
    uint32_t mantissa = h & 1023;
    uint32_t bits;
    float f;
    if (exponent == 0) {
        if (!mantissa) return sign ? -0.0f : 0.0f;
        exponent = 1;
        while (!(mantissa & 0x400)) { mantissa <<= 1; --exponent; }
        mantissa &= 0x3ff;
    }
    if (exponent == 31) {
        bits = sign | 0x7f800000 | (mantissa << 13);
    } else {
        bits = sign | ((exponent + 112u) << 23) | (mantissa << 13);
    }
    memcpy(&f, &bits, 4);
    return f;
}

static const unsigned char* tensor_data(Model* m, Tensor* t) {
    if (t->offset >= m->data_size) fail("tensor offset outside file");
    return m->data + t->offset;
}

static const float* norm_weight(Model* m, Tensor* t) {
    if (t->type != GGUF_F32) fail("normalization tensor is not F32");
    return (const float*)tensor_data(m, t);
}

static GpuTensor* gpu_tensor(Model* m, Tensor* t) {
    uint64_t i;
    if (!m->gpu_tensors) return NULL;
    for (i = 0; i < m->tensor_count; ++i)
        if (m->gpu_tensors[i].tensor == t) return &m->gpu_tensors[i];
    return NULL;
}

static void gpu_release(Model* m) {
    uint64_t i;
    if (!m->gpu_initialized) {
        m->gpu_tensors = NULL;
        m->gpu_x = NULL; m->gpu_y = NULL;
        m->gpu_x_size = m->gpu_y_size = 0;
        m->gpu_active = 0;
        return;
    }
    if (m->gpu_tensors) {
        for (i = 0; i < m->tensor_count; ++i) {
            mcFree(m->gpu_tensors[i].d);
            mcFree(m->gpu_tensors[i].q);
            mcFree(m->gpu_tensors[i].m);
        }
        free(m->gpu_tensors);
        m->gpu_tensors = NULL;
    }
    mcFree(m->gpu_x);
    mcFree(m->gpu_y);
    m->gpu_x = NULL; m->gpu_y = NULL;
    m->gpu_x_size = m->gpu_y_size = 0;
    m->gpu_active = 0;
}

static void gpu_prepare(Model* m) {
    mcDeviceInfo info;
    uint64_t i;
    mcError_t e;
    uint64_t max_cols = 0, max_rows = 0;
    if (getenv("ENGINE_CPU")) return;
    e = mcInit();
    if (e != MC_SUCCESS)
        return;
    m->gpu_initialized = 1;
    if (mcGetDeviceInfo(&info) != MC_SUCCESS || !info.gpu_active)
        return;
    m->gpu_tensors = (GpuTensor*)calloc((size_t)m->tensor_count, sizeof(GpuTensor));
    if (!m->gpu_tensors) return;
    for (i = 0; i < m->tensor_count; ++i) {
        Tensor* t = &m->tensors[i];
        uint64_t cols, rows;
        if (t->ndims < 2 ||
            (t->type != GGUF_F32 && t->type != GGUF_Q4_0 &&
             t->type != GGUF_Q4_1 && t->type != GGUF_Q8_0))
            continue;
        cols = t->dims[0]; rows = t->dims[1];
        if (!cols || !rows || cols > INT_MAX || rows > INT_MAX ||
            (t->type != GGUF_F32 && cols % 32 != 0))
            continue;
        if (cols > max_cols) max_cols = cols;
        if (rows > max_rows) max_rows = rows;
    }
    if (!max_cols || !max_rows ||
        max_cols > UINTPTR_MAX / sizeof(float) ||
        max_rows > UINTPTR_MAX / sizeof(float))
        return;
    m->gpu_x_size = (uintptr_t)max_cols * sizeof(float);
    m->gpu_y_size = (uintptr_t)max_rows * sizeof(float);
    e = mcMalloc(&m->gpu_x, m->gpu_x_size);
    if (e == MC_SUCCESS) e = mcMalloc(&m->gpu_y, m->gpu_y_size);
    if (e != MC_SUCCESS) { gpu_release(m); return; }

    for (i = 0; i < m->tensor_count; ++i) {
        Tensor* t = &m->tensors[i];
        GpuTensor* g = &m->gpu_tensors[i];
        unsigned char* d = NULL, *q = NULL, *mm = NULL;
        int rows, cols;
        uintptr_t nblocks;
        if (t->ndims < 2 ||
            (t->type != GGUF_F32 && t->type != GGUF_Q4_0 &&
             t->type != GGUF_Q4_1 && t->type != GGUF_Q8_0))
            continue;
        if ((uint64_t)(int)t->dims[0] != t->dims[0] ||
            (uint64_t)(int)t->dims[1] != t->dims[1] ||
            !t->dims[0] || !t->dims[1] ||
            (t->type != GGUF_F32 && t->dims[0] % 32 != 0))
            continue;
        rows = (int)t->dims[1]; cols = (int)t->dims[0];
        nblocks = (uintptr_t)rows * (uintptr_t)(cols / 32);
        g->nblocks = nblocks;
        if (t->type == GGUF_F32) {
            uintptr_t bytes = (uintptr_t)rows * (uintptr_t)cols * sizeof(float);
            e = mcMalloc(&g->d, bytes);
            if (e == MC_SUCCESS)
                e = mcMemcpyHostToDevice(g->d, tensor_data(m, t), bytes);
        } else if (t->type == GGUF_Q4_0) {
            d = (unsigned char*)malloc(nblocks * 2);
            q = (unsigned char*)malloc(nblocks * 16);
            if (!d || !q) { e = MC_ERROR_INVALID_VALUE; break; }
            mcRepackQ4_0(tensor_data(m, t), nblocks, d, q);
            e = mcMalloc(&g->d, nblocks * 2);
            if (e == MC_SUCCESS) e = mcMalloc(&g->q, nblocks * 16);
            if (e == MC_SUCCESS) e = mcMemcpyHostToDevice(g->d, d, nblocks * 2);
            if (e == MC_SUCCESS) e = mcMemcpyHostToDevice(g->q, q, nblocks * 16);
        } else if (t->type == GGUF_Q4_1) {
            d = (unsigned char*)malloc(nblocks * 2);
            mm = (unsigned char*)malloc(nblocks * 2);
            q = (unsigned char*)malloc(nblocks * 16);
            if (!d || !mm || !q) { e = MC_ERROR_INVALID_VALUE; break; }
            mcRepackQ4_1(tensor_data(m, t), nblocks, d, mm, q);
            e = mcMalloc(&g->d, nblocks * 2);
            if (e == MC_SUCCESS) e = mcMalloc(&g->m, nblocks * 2);
            if (e == MC_SUCCESS) e = mcMalloc(&g->q, nblocks * 16);
            if (e == MC_SUCCESS) e = mcMemcpyHostToDevice(g->d, d, nblocks * 2);
            if (e == MC_SUCCESS) e = mcMemcpyHostToDevice(g->m, mm, nblocks * 2);
            if (e == MC_SUCCESS) e = mcMemcpyHostToDevice(g->q, q, nblocks * 16);
        } else if (t->type == GGUF_Q8_0) {
            d = (unsigned char*)malloc(nblocks * 2);
            q = (unsigned char*)malloc(nblocks * 32);
            if (!d || !q) { e = MC_ERROR_INVALID_VALUE; break; }
            mcRepackQ8_0(tensor_data(m, t), nblocks, d, q);
            e = mcMalloc(&g->d, nblocks * 2);
            if (e == MC_SUCCESS) e = mcMalloc(&g->q, nblocks * 32);
            if (e == MC_SUCCESS) e = mcMemcpyHostToDevice(g->d, d, nblocks * 2);
            if (e == MC_SUCCESS) e = mcMemcpyHostToDevice(g->q, q, nblocks * 32);
        } else {
            e = MC_ERROR_NOT_SUPPORTED;
        }
        free(d); free(mm); free(q);
        if (e != MC_SUCCESS) { gpu_release(m); return; }
        g->tensor = t;
    }
    m->gpu_active = 1;
}

static void gpu_mat_vec(Model* m, Tensor* t, const float* x, float* y) {
    GpuTensor* g = gpu_tensor(m, t);
    int rows = (int)t->dims[1], cols = (int)t->dims[0];
    uintptr_t xbytes = (uintptr_t)cols * sizeof(float);
    uintptr_t ybytes = (uintptr_t)rows * sizeof(float);
    mcError_t e;
    if (!g || (!g->q && t->type != GGUF_F32)) fail("GPU tensor missing");
    if (xbytes > m->gpu_x_size || ybytes > m->gpu_y_size)
        fail("GPU workspace too small");
    e = mcMemcpyHostToDevice(m->gpu_x, x, xbytes);
    if (e == MC_SUCCESS && t->type == GGUF_Q4_0)
        e = mcGemvQ4_0F32(g->q, g->d, m->gpu_x, m->gpu_y, rows, cols);
    else if (e == MC_SUCCESS && t->type == GGUF_Q4_1)
        e = mcGemvQ4_1F32(g->q, g->d, g->m, m->gpu_x, m->gpu_y, rows, cols);
    else if (e == MC_SUCCESS && t->type == GGUF_Q8_0)
        e = mcGemvQ8_0F32(g->q, g->d, m->gpu_x, m->gpu_y, rows, cols);
    else if (e == MC_SUCCESS && t->type == GGUF_F32)
        e = mcGemvF32(g->d, m->gpu_x, m->gpu_y, rows, cols);
    if (e == MC_SUCCESS) e = mcSynchronize();
    if (e == MC_SUCCESS) e = mcMemcpyDeviceToHost(y, m->gpu_y, ybytes);
    if (e != MC_SUCCESS) fail("GPU matvec failed");
}

static void rms_norm(const float* x, const float* weight, float* out, int n, float eps) {
    double sum = 0.0;
    int i;
    for (i = 0; i < n; ++i) sum += (double)x[i] * x[i];
    float scale = 1.0f / sqrtf((float)(sum / n) + eps);
    for (i = 0; i < n; ++i) out[i] = x[i] * scale * weight[i];
}

static void mat_vec(Model* m, Tensor* t, const float* x, float* y) {
    if (m->gpu_active && gpu_tensor(m, t)) {
        gpu_mat_vec(m, t, x, y);
        return;
    }
    int rows = (int)t->dims[1], cols = (int)t->dims[0], r, c;
    const unsigned char* p = tensor_data(m, t);
    if (t->type == GGUF_F32) {
        const float* w = (const float*)p;
        for (r = 0; r < rows; ++r) {
            double s = 0.0;
            for (c = 0; c < cols; ++c) s += (double)w[(size_t)r * cols + c] * x[c];
            y[r] = (float)s;
        }
    } else if (t->type == GGUF_Q4_0 || t->type == GGUF_Q4_1 || t->type == GGUF_Q8_0) {
        int block_bytes = t->type == GGUF_Q4_0 ? 18 : t->type == GGUF_Q4_1 ? 20 : 34;
        int block_elems = t->type == GGUF_Q8_0 ? 32 : 32;
        int blocks = cols / block_elems;
        for (r = 0; r < rows; ++r) {
            const unsigned char* row = p + (size_t)r * blocks * block_bytes;
            double s = 0.0;
            int b;
            for (b = 0; b < blocks; ++b) {
                const unsigned char* q = row + (size_t)b * block_bytes;
                uint16_t hd = (uint16_t)(q[0] | (q[1] << 8));
                float scale = half_to_float(hd);
                int j;
                if (t->type == GGUF_Q8_0) {
                    for (j = 0; j < 32; ++j)
                        s += (double)((int8_t)q[2 + j]) * scale * x[b * 32 + j];
                } else {
                    float min = t->type == GGUF_Q4_1 ? half_to_float((uint16_t)(q[2] | (q[3] << 8))) : 0.0f;
                    int qs = t->type == GGUF_Q4_1 ? 4 : 2;
                    for (j = 0; j < 16; ++j) {
                        int offset = t->type == GGUF_Q4_1 ? 0 : 8;
                        int lo = (q[qs + j] & 15) - offset;
                        int hi = (q[qs + j] >> 4) - offset;
                        s += (double)(scale * lo + min) * x[b * 32 + j];
                        s += (double)(scale * hi + min) * x[b * 32 + 16 + j];
                    }
                }
            }
            y[r] = (float)s;
        }
    } else fail("unsupported tensor type");
}

static void embedding(Model* m, Tensor* t, int token, float* out) {
    int cols = (int)t->dims[0], blocks = cols / 32, b, j;
    const unsigned char* row = tensor_data(m, t) + (size_t)token * blocks * 34;
    for (b = 0; b < blocks; ++b) {
        const unsigned char* q = row + (size_t)b * 34;
        float scale = half_to_float((uint16_t)(q[0] | (q[1] << 8)));
        for (j = 0; j < 32; ++j)
            out[b * 32 + j] = (float)((int8_t)q[2 + j]) * scale;
    }
}

static void apply_rope(float* q, float* k, int pos, int n_heads, int n_kv_heads,
                       int head_dim, int rope_dim, float base) {
    int h, i;
    if (rope_dim <= 0 || rope_dim > head_dim || rope_dim % 2 != 0)
        fail("invalid RoPE dimension");
    for (h = 0; h < n_heads; ++h)
        for (i = 0; i < rope_dim; i += 2) {
            float theta = (float)pos / powf(base, (float)i / (float)rope_dim);
            float c = cosf(theta), s = sinf(theta), a = q[h * head_dim + i], b = q[h * head_dim + i + 1];
            q[h * head_dim + i] = a * c - b * s;
            q[h * head_dim + i + 1] = a * s + b * c;
        }
    for (h = 0; h < n_kv_heads; ++h)
        for (i = 0; i < rope_dim; i += 2) {
            float theta = (float)pos / powf(base, (float)i / (float)rope_dim);
            float c = cosf(theta), s = sinf(theta), a = k[h * head_dim + i], b = k[h * head_dim + i + 1];
            k[h * head_dim + i] = a * c - b * s;
            k[h * head_dim + i + 1] = a * s + b * c;
        }
}

static int forward(Model* m, int token, int pos, float* logits) {
    int d = m->embedding_length, n_heads = m->head_count, n_kv = m->head_count_kv;
    int head_dim = d / n_heads, kv_dim = n_kv * head_dim, ffn = m->feed_forward_length;
    int context = m->context_length, layer, i, h, j, best = 0;
    Tensor* emb = find_tensor(m, "token_embd.weight");
    Tensor* out_norm = find_tensor(m, "output_norm.weight");
    float* hidden = (float*)calloc(d, sizeof(float));
    float* norm = (float*)calloc(d, sizeof(float));
    float* q = (float*)calloc(d, sizeof(float));
    float* k = (float*)calloc(kv_dim, sizeof(float));
    float* v = (float*)calloc(kv_dim, sizeof(float));
    float* att = (float*)calloc(d, sizeof(float));
    float* gate = (float*)calloc(ffn, sizeof(float));
    float* up = (float*)calloc(ffn, sizeof(float));
    float* down = (float*)calloc(d, sizeof(float));
    float* scores = (float*)calloc(context, sizeof(float));
    if (!hidden || !norm || !q || !k || !v || !att || !gate ||
        !up || !down || !scores)
        fail("out of memory");
    if (pos < 0 || pos >= context) fail("context position out of bounds");
    if (!k_cache || cache_context != context || cache_block_count != m->block_count ||
        cache_n_kv != n_kv || cache_head_dim != head_dim) {
        size_t cache_size;
        free(k_cache); free(v_cache);
        if (n_kv <= 0 || context <= 0 || head_dim <= 0 || m->block_count <= 0)
            fail("invalid KV cache dimensions");
        cache_size = (size_t)n_kv;
        if (cache_size > SIZE_MAX / (size_t)context) fail("KV cache size overflow");
        cache_size *= (size_t)context;
        if (cache_size > SIZE_MAX / (size_t)head_dim) fail("KV cache size overflow");
        cache_size *= (size_t)head_dim;
        if (cache_size > SIZE_MAX / (size_t)m->block_count) fail("KV cache size overflow");
        cache_size *= (size_t)m->block_count;
        if (cache_size > SIZE_MAX / sizeof(float)) fail("KV cache size overflow");
        k_cache = (float*)calloc(cache_size, sizeof(float));
        v_cache = (float*)calloc(cache_size, sizeof(float));
        if (!k_cache || !v_cache) fail("out of memory");
        cache_context = context;
        cache_block_count = m->block_count;
        cache_n_kv = n_kv;
        cache_head_dim = head_dim;
    }
    if (!emb || !out_norm) fail("missing embedding/output tensors");
    embedding(m, emb, token, hidden);

    for (layer = 0; layer < m->block_count; ++layer) {
        char name[128];
        Tensor *attn_norm, *q_t, *k_t, *v_t, *out_t, *ffn_norm, *gate_t, *up_t, *down_t;
        snprintf(name, sizeof(name), "blk.%d.attn_norm.weight", layer);
        attn_norm = find_tensor(m, name);
        snprintf(name, sizeof(name), "blk.%d.attn_q.weight", layer);
        q_t = find_tensor(m, name);
        snprintf(name, sizeof(name), "blk.%d.attn_k.weight", layer);
        k_t = find_tensor(m, name);
        snprintf(name, sizeof(name), "blk.%d.attn_v.weight", layer);
        v_t = find_tensor(m, name);
        snprintf(name, sizeof(name), "blk.%d.attn_output.weight", layer);
        out_t = find_tensor(m, name);
        snprintf(name, sizeof(name), "blk.%d.ffn_norm.weight", layer);
        ffn_norm = find_tensor(m, name);
        snprintf(name, sizeof(name), "blk.%d.ffn_gate.weight", layer);
        gate_t = find_tensor(m, name);
        snprintf(name, sizeof(name), "blk.%d.ffn_up.weight", layer);
        up_t = find_tensor(m, name);
        snprintf(name, sizeof(name), "blk.%d.ffn_down.weight", layer);
        down_t = find_tensor(m, name);
        if (!attn_norm || !q_t || !k_t || !v_t || !out_t ||
            !ffn_norm || !gate_t || !up_t || !down_t) fail("missing layer tensor");

        rms_norm(hidden, norm_weight(m, attn_norm), norm, d, m->rms_eps);
        mat_vec(m, q_t, norm, q); mat_vec(m, k_t, norm, k); mat_vec(m, v_t, norm, v);
        apply_rope(q, k, pos, n_heads, n_kv, head_dim, m->rope_dim, m->rope_base);
        for (i = 0; i < kv_dim; ++i) {
            k_cache[((size_t)layer * n_kv * context + i / head_dim * context + pos) * head_dim + i % head_dim] = k[i];
            v_cache[((size_t)layer * n_kv * context + i / head_dim * context + pos) * head_dim + i % head_dim] = v[i];
        }
        memset(att, 0, d * sizeof(float));
        for (h = 0; h < n_heads; ++h) {
            int kvh = h / (n_heads / n_kv);
            double max_score = -1e30, sum = 0.0;
            for (j = 0; j <= pos; ++j) {
                double dot = 0.0;
                for (i = 0; i < head_dim; ++i)
                    dot += (double)q[h * head_dim + i] *
                           k_cache[((size_t)layer * n_kv * context + kvh * context + j) * head_dim + i];
                scores[j] = (float)(dot / sqrtf((float)head_dim));
                if (scores[j] > max_score) max_score = scores[j];
            }
            for (j = 0; j <= pos; ++j) {
                scores[j] = expf(scores[j] - (float)max_score);
                sum += scores[j];
            }
            for (i = 0; i < head_dim; ++i) {
                double value = 0.0;
                for (j = 0; j <= pos; ++j)
                    value += (double)scores[j] / sum *
                             v_cache[((size_t)layer * n_kv * context + kvh * context + j) * head_dim + i];
                att[h * head_dim + i] = (float)value;
            }
        }
        mat_vec(m, out_t, att, down);
        for (i = 0; i < d; ++i) hidden[i] += down[i];

        rms_norm(hidden, norm_weight(m, ffn_norm), norm, d, m->rms_eps);
        mat_vec(m, gate_t, norm, gate); mat_vec(m, up_t, norm, up);
        for (i = 0; i < ffn; ++i) {
            float z = gate[i];
            gate[i] = z / (1.0f + expf(-z)) * up[i];
        }
        mat_vec(m, down_t, gate, down);
        for (i = 0; i < d; ++i) hidden[i] += down[i];
    }

    rms_norm(hidden, norm_weight(m, out_norm), norm, d, m->rms_eps);
    mat_vec(m, emb, norm, logits);
    for (i = 1; i < (int)m->vocab_count; ++i)
        if (logits[i] > logits[best]) best = i;

    free(hidden); free(norm); free(q); free(k); free(v); free(att);
    free(gate); free(up); free(down); free(scores);
    return best;
}

static int utf8_codepoint(const char* s, int* len) {
    unsigned char c = (unsigned char)*s;
    if (c < 128) { *len = 1; return c; }
    if ((c & 0xe0) == 0xc0) { *len = 2; return ((c & 31) << 6) | ((unsigned char)s[1] & 63); }
    if ((c & 0xf0) == 0xe0) {
        *len = 3; return ((c & 15) << 12) | (((unsigned char)s[1] & 63) << 6) | ((unsigned char)s[2] & 63);
    }
    *len = 4; return ((c & 7) << 18) | (((unsigned char)s[1] & 63) << 12) |
                     (((unsigned char)s[2] & 63) << 6) | ((unsigned char)s[3] & 63);
}

static void utf8_append(char* out, int cp) {
    if (cp < 128) out[0] = (char)cp, out[1] = 0;
    else if (cp < 2048) {
        out[0] = (char)(0xc0 | (cp >> 6)); out[1] = (char)(0x80 | (cp & 63)); out[2] = 0;
    } else {
        out[0] = (char)(0xe0 | (cp >> 12)); out[1] = (char)(0x80 | ((cp >> 6) & 63));
        out[2] = (char)(0x80 | (cp & 63)); out[3] = 0;
    }
}

static int token_id(Model* m, const char* text) {
    uint64_t i;
    for (i = 0; i < m->vocab_count; ++i)
        if (!strcmp(m->vocab[i], text)) return (int)i;
    return -1;
}

static int merge_rank(Model* m, const char* a, const char* b) {
    uint64_t i;
    size_t alen = strlen(a);
    for (i = 0; i < m->merge_count; ++i) {
        const char* sep = strchr(m->merges[i], ' ');
        if (sep && (size_t)(sep - m->merges[i]) == alen &&
            !memcmp(m->merges[i], a, alen) && !strcmp(sep + 1, b)) return (int)i;
    }
    return -1;
}

static void bpe(Model* m, const char* text, int* ids, int* count, int max_ids) {
    char byte_symbol[256][5];
    int byte_cp[256], cp_to_byte[512];
    int bs[256], nbs = 0, n = 0, i, j, cp;
    char* symbols[4096];
    for (i = 0; i < 256; ++i) cp_to_byte[i] = -1;
    for (i = 33; i <= 126; ++i) bs[nbs++] = i;
    for (i = 161; i <= 172; ++i) bs[nbs++] = i;
    for (i = 174; i <= 255; ++i) bs[nbs++] = i;
    for (i = 0; i < nbs; ++i) { byte_cp[bs[i]] = bs[i]; cp_to_byte[bs[i]] = bs[i]; }
    cp = 256;
    for (i = 0; i < 256; ++i) {
        if (cp_to_byte[i] < 0) { byte_cp[i] = cp++; cp_to_byte[byte_cp[i]] = i; }
    }
    for (i = 0; i < 256; ++i) utf8_append(byte_symbol[i], byte_cp[i]);

    for (i = 0; text[i]; ++i) {
        unsigned char b = (unsigned char)text[i];
        if (n >= 4096) fail("tokenization exceeds 4096 symbols");
        symbols[n++] = strdup(byte_symbol[b]);
        if (!symbols[n - 1]) fail("out of memory");
    }
    while (n > 1) {
        int best_rank = 0x7fffffff, best = -1;
        for (i = 0; i + 1 < n; ++i) {
            int rank = merge_rank(m, symbols[i], symbols[i + 1]);
            if (rank >= 0 && rank < best_rank) { best_rank = rank; best = i; }
        }
        if (best < 0) break;
        for (i = 0; i < n;) {
            if (i + 1 < n && i == best) {
                size_t len = strlen(symbols[i]) + strlen(symbols[i + 1]) + 1;
                char* merged = (char*)malloc(len);
                if (!merged) fail("out of memory");
                sprintf(merged, "%s%s", symbols[i], symbols[i + 1]);
                free(symbols[i]); free(symbols[i + 1]);
                symbols[i] = merged;
                memmove(&symbols[i + 1], &symbols[i + 2], (n - i - 2) * sizeof(char*));
                --n;
                best = -1;
                for (j = i; j + 1 < n; ++j) {
                    int rank = merge_rank(m, symbols[j], symbols[j + 1]);
                    if (rank >= 0 && rank < best_rank) { best_rank = rank; best = j; }
                }
                if (best < 0) break;
            } else ++i;
        }
    }
    for (i = 0; i < n; ++i) {
        int id = token_id(m, symbols[i]);
        if (id < 0) id = 0;
        if (*count >= max_ids) fail("tokenized prompt exceeds 4096 tokens");
        ids[(*count)++] = id;
        free(symbols[i]);
    }
}

static void tokenize(Model* m, const char* text, int* ids, int* count, int max_ids) {
    const char* specials[] = {"<|im_start|>", "<|im_end|>", "<|endoftext|>"};
    int ns = 3, i, p = 0;
    while (text[p]) {
        int found = -1, at = -1, q;
        for (i = 0; i < ns; ++i) {
            const char* hit = strstr(text + p, specials[i]);
            if (hit && (at < 0 || hit < text + at)) { at = (int)(hit - text); found = i; }
        }
        if (at < 0) {
            bpe(m, text + p, ids, count, max_ids); break;
        }
        if (at > p) {
            char* segment = (char*)malloc((size_t)(at - p) + 1);
            if (!segment) fail("out of memory");
            memcpy(segment, text + p, (size_t)(at - p)); segment[at - p] = 0;
            bpe(m, segment, ids, count, max_ids); free(segment);
        }
        q = token_id(m, specials[found]);
        if (q >= 0) {
            if (*count >= max_ids) fail("tokenized prompt exceeds 4096 tokens");
            ids[(*count)++] = q;
        }
        p = at + (int)strlen(specials[found]);
    }
}

static void print_token(Model* m, int id) {
    const char* s = m->vocab[id];
    int cp_to_byte[512], i, cp, len;
    for (i = 0; i < 512; ++i) cp_to_byte[i] = -1;
    for (i = 33; i <= 126; ++i) cp_to_byte[i] = i;
    for (i = 161; i <= 172; ++i) cp_to_byte[i] = i;
    for (i = 174; i <= 255; ++i) cp_to_byte[i] = i;
    cp = 256;
    for (i = 0; i < 256; ++i) {
        if (cp_to_byte[i] < 0) cp_to_byte[cp++] = i;
    }
    if (!strncmp(s, "<|", 2)) { fwrite(s, 1, strlen(s), stdout); return; }
    for (i = 0; s[i]; i += len) {
        cp = utf8_codepoint(s + i, &len);
        if (cp >= 0 && cp < 512 && cp_to_byte[cp] >= 0)
            fputc(cp_to_byte[cp], stdout);
        else fwrite(s + i, 1, (size_t)len, stdout);
    }
}

int main(int argc, char** argv) {
    Model model = {0};
    char prompt[4096], chat[8192];
    int ids[4096], count = 0, pos, token, next = 0, max_tokens = 64, i;
    float* logits;
    double start_ms, prefill_ms, total_ms;
    int generated = 0;
    const char* text = argc > 2 ? argv[2] : "Hello";
    if (argc < 2) {
        fprintf(stderr, "usage: engine model.gguf \"prompt\" [max_tokens]\n");
        return 1;
    }
    load_model(&model, argv[1]);
    if (argc > 3) max_tokens = atoi(argv[3]);
    snprintf(prompt, sizeof(prompt), "%s", text);
    if (getenv("ENGINE_RAW"))
        snprintf(chat, sizeof(chat), "%s", prompt);
    else
        snprintf(chat, sizeof(chat),
                 "<|im_start|>system\nYou are a helpful AI assistant named SmolLM, "
                 "trained by Hugging Face<|im_end|>\n"
                 "<|im_start|>user\n%s<|im_end|>\n"
                 "<|im_start|>assistant\n", prompt);
    tokenize(&model, chat, ids, &count, 4096);
    if (getenv("ENGINE_BOS") && count && ids[0] != model.bos_id) {
        if (count >= 4096) fail("cannot insert BOS token");
        memmove(ids + 1, ids, (size_t)count * sizeof(int));
        ids[0] = model.bos_id;
        ++count;
    }
    if (!count) ids[count++] = model.bos_id;
    if (count > model.context_length) fail("prompt exceeds context length");
    logits = (float*)malloc((size_t)model.vocab_count * sizeof(float));
    if (!logits) fail("out of memory");
    token = ids[0];
    start_ms = now_ms();
    for (pos = 0; pos < count; ++pos) {
        token = ids[pos];
        next = forward(&model, token, pos, logits);
    }
    prefill_ms = now_ms() - start_ms;
    for (i = 0; i < max_tokens; ++i) {
        if (next == model.eos_id) break;
        if (next < 0 || next >= (int)model.vocab_count) fail("invalid next token");
        if (i >= model.context_length - count) break;
        print_token(&model, next);
        fflush(stdout);
        ++generated;
        token = next;
        next = forward(&model, token, count + i, logits);
    }
    total_ms = now_ms() - start_ms;
    if (getenv("ENGINE_TIMING"))
        fprintf(stderr, "\nbackend=%s prefill=%.1f ms decode=%.1f ms tokens=%d speed=%.2f tok/s\n",
                model.gpu_active ? mcGetBackendName() : "CPU",
                prefill_ms, total_ms - prefill_ms, generated,
                generated > 0 ? (double)generated * 1000.0 / (total_ms - prefill_ms) : 0.0);
    putchar('\n');
    free(logits);
    gpu_release(&model);
    free(k_cache); free(v_cache);
    k_cache = v_cache = NULL;
    cache_context = cache_block_count = cache_n_kv = cache_head_dim = 0;
    if (model.gpu_initialized) mcShutdown();
    return 0;
}
