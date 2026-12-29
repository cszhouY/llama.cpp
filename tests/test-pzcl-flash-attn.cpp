// FLASH_ATTN_EXT correctness test: compare the PZCL backend against the CPU backend.
//
// Focused on the Qwen3-0.6B shapes (head_dim 128, GQA) and the mask patterns
// that llama.cpp generates during inference:
//   - prefill: causal mask, with optional 256-padded KV columns masked with -inf
//   - chunked prefill / decode: cached keys 0..pos visible, padding masked
//   - no mask / all-zero mask / arbitrary additive mask / ALiBi / sinks
//   - edge sizes (n_q, n_kv not divisible by tile sizes)

#include "ggml.h"
#include "ggml-backend.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const int HD = 128;

enum MaskKind {
    MASK_NONE,
    MASK_CAUSAL,
    MASK_ALL_ZERO,
    MASK_RANDOM_BIAS,
    MASK_ALIBI,
};

struct test_case {
    const char * name;
    int b, h, kvh;
    int nq, nkv;
    int valid;        // number of valid KV columns (for causal/alibi)
    int qpos0;        // position of query row 0 (for causal/alibi)
    MaskKind mask;
    float max_bias;
    bool sinks;
    float amp;
    int kill_row;     // if >= 0, this query row is fully masked with -inf
    uint32_t seed;
};

struct inputs {
    std::vector<float>      q;
    std::vector<ggml_fp16_t> k;
    std::vector<ggml_fp16_t> v;
    std::vector<ggml_fp16_t> mask;
    std::vector<float>      sinks;
};

static uint64_t rng_next(uint64_t & s) {
    s = s*6364136223846793005ULL + 1442695040888963407ULL;
    return s;
}

static float rng_uniform(uint64_t & s, float lo, float hi) {
    const uint64_t r = rng_next(s) >> 32;
    return lo + (hi - lo) * (float) r / 4294967296.0f;
}

static void fill_inputs(const test_case & tc, inputs & in) {
    uint64_t s = (uint64_t) tc.seed * 0x9E3779B97F4A7C15ULL + 12345u;

    const size_t nq_el = (size_t) HD * tc.nq * tc.h * tc.b;
    const size_t nkv_el = (size_t) HD * tc.nkv * tc.kvh * tc.b;

    in.q.resize(nq_el);
    for (size_t i = 0; i < nq_el; ++i) {
        in.q[i] = rng_uniform(s, -tc.amp, tc.amp);
    }

    in.k.resize(nkv_el);
    in.v.resize(nkv_el);
    for (size_t i = 0; i < nkv_el; ++i) {
        in.k[i] = ggml_fp32_to_fp16(rng_uniform(s, -tc.amp, tc.amp));
        in.v[i] = ggml_fp32_to_fp16(rng_uniform(s, -tc.amp, tc.amp));
    }

    if (tc.mask != MASK_NONE) {
        const size_t m_el = (size_t) tc.nkv * tc.nq * tc.b;
        in.mask.resize(m_el);
        const float ninf = -INFINITY;
        const int valid = tc.valid > 0 ? tc.valid : tc.nkv;
        for (int ib = 0; ib < tc.b; ++ib) {
            for (int i = 0; i < tc.nq; ++i) {
                const int pq = tc.qpos0 + i;
                for (int j = 0; j < tc.nkv; ++j) {
                    float mv = 0.0f;
                    switch (tc.mask) {
                        case MASK_NONE:
                            break;
                        case MASK_CAUSAL:
                            if (j >= valid || j > pq) {
                                mv = ninf;
                            }
                            break;
                        case MASK_ALIBI:
                            if (j >= valid || j > pq) {
                                mv = ninf;
                            } else {
                                mv = -(float) std::abs(pq - j);
                            }
                            break;
                        case MASK_ALL_ZERO:
                            mv = 0.0f;
                            break;
                        case MASK_RANDOM_BIAS: {
                            const uint32_t hsh = (uint32_t) (i*131 + j*17 + ib*7 + tc.seed);
                            if (hsh % 11u == 0u) {
                                mv = ninf;
                            } else {
                                mv = 0.5f * rng_uniform(s, -1.0f, 1.0f);
                            }
                        } break;
                    }
                    if (i == tc.kill_row) {
                        mv = ninf;
                    }
                    in.mask[((size_t) ib * tc.nq + i) * tc.nkv + j] = ggml_fp32_to_fp16(mv);
                }
            }
        }
    }

    if (tc.sinks) {
        in.sinks.resize(tc.h);
        for (int i = 0; i < tc.h; ++i) {
            in.sinks[i] = rng_uniform(s, -4.0f, 4.0f);
        }
    }
}

static bool run_backend(ggml_backend_t backend, const test_case & tc, const inputs & in,
                        std::vector<float> & out, std::string & err) {
    ggml_init_params ip = {
        /* .mem_size   = */ ggml_tensor_overhead()*32 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        err = "ggml_init failed";
        return false;
    }

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, HD, tc.nq, tc.h,   tc.b);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, HD, tc.nkv, tc.kvh, tc.b);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, HD, tc.nkv, tc.kvh, tc.b);
    ggml_tensor * m = tc.mask != MASK_NONE ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, tc.nkv, tc.nq, 1, tc.b) : nullptr;
    ggml_tensor * s = tc.sinks ? ggml_new_tensor_1d(ctx, GGML_TYPE_F32, tc.h) : nullptr;

    ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, m, 1.0f/std::sqrt((float) HD), tc.max_bias, 0.0f);
    if (s != nullptr) {
        ggml_flash_attn_ext_add_sinks(o, s);
    }
    ggml_prec_set_acc(o, GGML_PREC_F32);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        err = "alloc failed";
        ggml_free(ctx);
        return false;
    }

    ggml_backend_tensor_set(q, in.q.data(), 0, in.q.size()*sizeof(float));
    ggml_backend_tensor_set(k, in.k.data(), 0, in.k.size()*sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(v, in.v.data(), 0, in.v.size()*sizeof(ggml_fp16_t));
    if (m != nullptr) {
        ggml_backend_tensor_set(m, in.mask.data(), 0, in.mask.size()*sizeof(ggml_fp16_t));
    }
    if (s != nullptr) {
        ggml_backend_tensor_set(s, in.sinks.data(), 0, in.sinks.size()*sizeof(float));
    }

    const ggml_status st = ggml_backend_graph_compute(backend, gf);
    if (st != GGML_STATUS_SUCCESS) {
        err = "graph_compute failed";
        ggml_backend_buffer_free(buf);
        ggml_free(ctx);
        return false;
    }

    out.resize(ggml_nelements(o));
    ggml_backend_tensor_get(o, out.data(), 0, out.size()*sizeof(float));

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return true;
}

static bool compare_outputs(const std::vector<float> & ref, const std::vector<float> & dut,
                            double tol, double & nmse_out, float & max_abs_out, int & nan_count) {
    double mse_ab = 0.0;
    double mse_a0 = 0.0;
    float  max_abs = 0.0f;
    int    nans = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        const float a = ref[i];
        const float b = dut[i];
        if (!std::isfinite(b)) {
            ++nans;
            continue;
        }
        const double d = (double) a - (double) b;
        mse_ab += d*d;
        mse_a0 += (double) a * (double) a;
        if (std::fabs((double) a - (double) b) > max_abs) {
            max_abs = (float) std::fabs((double) a - (double) b);
        }
    }
    nmse_out = mse_a0 > 0.0 ? mse_ab / mse_a0 : mse_ab;
    max_abs_out = max_abs;
    nan_count = nans;
    return nans == 0 && (nmse_out <= tol || max_abs <= 2e-5f);
}

int main(int argc, char ** argv) {
    double tol = 5e-4;
    const char * filter = nullptr;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--tol") == 0 && i + 1 < argc) {
            tol = std::strtod(argv[++i], nullptr);
        } else if (std::strcmp(argv[i], "--filter") == 0 && i + 1 < argc) {
            filter = argv[++i];
        } else {
            std::fprintf(stderr, "usage: %s [--tol X] [--filter substr]\n", argv[0]);
            return 2;
        }
    }

    // Qwen3-0.6B: h=16, kvh=8, head_dim=128
    static const test_case cases[] = {
        // name                       b  h  kvh  nq   nkv  valid qpos0 mask               max_bias sinks amp  kill seed
        {"qwen3_prefill_16x256",     1,16, 8,  16,  256,   16,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1001},
        {"qwen3_prefill_37x256",     1,16, 8,  37,  256,   37,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1002},
        {"qwen3_prefill_64x64",      1,16, 8,  64,   64,   64,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1003},
        {"qwen3_prefill_256x256",    1,16, 8, 256,  256,  256,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1004},
        {"qwen3_decode_1x256",       1,16, 8,   1,  256,  200,  199, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1005},
        {"qwen3_decode_1x1",         1,16, 8,   1,    1,    1,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1006},
        {"qwen3_chunked_32x256",     1,16, 8,  32,  256,  200,  168, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1007},
        {"qwen3_prefill_17x256",     1,16, 8,  17,  256,   17,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1008},
        {"qwen3_prefill_33x257",     1,16, 8,  33,  257,   33,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1009},
        {"qwen3_b2_prefill",         2,16, 8,  16,   64,   16,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1010},
        {"qwen3_b2_decode",          2,16, 8,   1,  256,  130,  129, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1011},
        {"mha_8x8",                  1, 8, 8,  32,  128,   32,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1012},
        {"gqa_32x8",                 1,32, 8,  32,  256,   32,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1013},
        {"mqa_16x1",                 1,16, 1,  16,   64,   16,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1014},
        {"gqa_12x3",                 1,12, 3,  16,   64,   16,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1015},
        {"edge_15x63",               1,16, 8,  15,   63,   15,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1016},
        {"edge_16x64",               1,16, 8,  16,   64,   16,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1017},
        {"edge_16x65",               1,16, 8,  16,   65,   16,    0, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1018},
        {"edge_1x64",                1,16, 8,   1,   64,   40,   39, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1019},
        {"edge_1x65",                1,16, 8,   1,   65,   65,   64, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1020},
        {"nomask_full",              1,16, 8,  32,  128,  128,    0, MASK_NONE,          0.0f, false, 1.0f, -1, 1021},
        {"allzero_mask",             1,16, 8,  32,  128,  128,    0, MASK_ALL_ZERO,      0.0f, false, 1.0f, -1, 1022},
        {"random_bias",              1,16, 8,  16,  128,  128,   15, MASK_RANDOM_BIAS,   0.0f, false, 1.0f, -1, 1023},
        {"alibi_mha",                1, 8, 8,  32,   64,   32,    0, MASK_ALIBI,         8.0f, false, 1.0f, -1, 1024},
        {"alibi_gqa_padded",         1,16, 8,  32,  256,   32,    0, MASK_ALIBI,         8.0f, false, 1.0f, -1, 1025},
        {"sinks_causal",             1,16, 8,  16,  256,   16,    0, MASK_CAUSAL,        0.0f, true,  1.0f, -1, 1026},
        {"sinks_nomask",             1,16, 8,  16,  128,  128,    0, MASK_NONE,          0.0f, true,  1.0f, -1, 1027},
        {"large_logits",             1,16, 8,  32,  128,   32,    0, MASK_CAUSAL,        0.0f, false, 4.0f, -1, 1028},
        {"one_row_masked",           1,16, 8,  16,   64,   16,    0, MASK_CAUSAL,        0.0f, false, 1.0f,  3, 1029},
        {"decode_kv255",             1,16, 8,   1,  255,  255,  254, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1030},
        {"decode_kv257",             1,16, 8,   1,  257,  200,  199, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1031},
        {"decode_kv512",             1,16, 8,   1,  512,  500,  499, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1032},
        {"decode_kv1024",            1,16, 8,   1, 1024,  900,  899, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1033},
        {"decode_sinks",             1,16, 8,   1,  256,  200,  199, MASK_CAUSAL,        0.0f, true,  1.0f, -1, 1034},
        {"decode_alibi",             1,16, 8,   1,  256,  200,  199, MASK_ALIBI,         8.0f, false, 1.0f, -1, 1035},
        {"decode_random_bias",       1,16, 8,   1,  256,  256,  255, MASK_RANDOM_BIAS,   0.0f, false, 1.0f, -1, 1036},
        {"decode_nomask",            1,16, 8,   1,  128,  128,    0, MASK_NONE,          0.0f, false, 1.0f, -1, 1037},
        {"decode_allzero",           1,16, 8,   1,  128,  128,  127, MASK_ALL_ZERO,      0.0f, false, 1.0f, -1, 1038},
        {"decode_large_logits",      1,16, 8,   1,  256,  200,  199, MASK_CAUSAL,        0.0f, false, 4.0f, -1, 1039},
        {"decode_all_masked",        1,16, 8,   1,  256,  200,  199, MASK_CAUSAL,        0.0f, false, 1.0f,  0, 1040},
        {"decode_h4_g8",             1, 4, 4,   1,  128,  100,   99, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1041},
        {"decode_h8_g4",             1, 8, 8,   1,  128,   80,   79, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1042},
        {"decode_h24_g1",            1,24, 8,   1,   64,   50,   49, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1043},
        {"decode_h48_waves2",        1,48, 8,   1,   64,   50,   49, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1044},
        {"decode_b2_h8",             2, 8, 8,   1,  128,   90,   89, MASK_CAUSAL,        0.0f, false, 1.0f, -1, 1045},
    };

    ggml_backend_load_all();

    ggml_backend_dev_t dev_ref = ggml_backend_dev_by_name("CPU");
    ggml_backend_dev_t dev_dut = ggml_backend_dev_by_name("PZCL0");
    if (dev_ref == nullptr || dev_dut == nullptr) {
        std::fprintf(stderr, "backend not found (CPU=%p, PZCL0=%p)\n", (void*) dev_ref, (void*) dev_dut);
        return 1;
    }

    ggml_backend_t backend_ref = ggml_backend_dev_init(dev_ref, nullptr);
    ggml_backend_t backend_dut = ggml_backend_dev_init(dev_dut, nullptr);
    if (backend_ref == nullptr || backend_dut == nullptr) {
        std::fprintf(stderr, "backend init failed\n");
        return 1;
    }

    int npass = 0;
    int nfail = 0;
    int nskip = 0;

    std::printf("=== FLASH_ATTN_EXT correctness: PZCL0 vs CPU (tol nmse %.1e) ===\n", tol);
    for (const test_case & tc : cases) {
        if (filter != nullptr && std::strstr(tc.name, filter) == nullptr) {
            continue;
        }
        inputs in;
        fill_inputs(tc, in);

        std::vector<float> ref;
        std::vector<float> dut;
        std::string err;
        if (!run_backend(backend_ref, tc, in, ref, err)) {
            std::printf("  %-24s SKIP (ref: %s)\n", tc.name, err.c_str());
            ++nskip;
            continue;
        }
        if (!run_backend(backend_dut, tc, in, dut, err)) {
            std::printf("  %-24s FAIL (dut: %s)\n", tc.name, err.c_str());
            ++nfail;
            continue;
        }

        double nmse = 0.0;
        float  max_abs = 0.0f;
        int    nans = 0;
        if (ref.size() != dut.size()) {
            std::printf("  %-24s FAIL (size mismatch %zu vs %zu)\n", tc.name, ref.size(), dut.size());
            ++nfail;
            continue;
        }
        const bool ok = compare_outputs(ref, dut, tol, nmse, max_abs, nans);
        std::printf("  %-24s %s  nmse=%.3e max_abs=%.3e nan=%d\n",
                    tc.name, ok ? "PASS" : "FAIL", nmse, max_abs, nans);
        if (ok) {
            ++npass;
        } else {
            ++nfail;
        }
    }

    std::printf("\n=== summary: %d pass, %d fail, %d skip ===\n", npass, nfail, nskip);

    ggml_backend_free(backend_ref);
    ggml_backend_free(backend_dut);
    return nfail == 0 && npass > 0 ? 0 : 1;
}
