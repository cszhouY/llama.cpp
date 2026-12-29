// FLASH_ATTN_EXT performance benchmark for ggml backends.
//
// Case matrix mirrors fa/test/attn.cpp: batch 1, head_dim 128, self attention
// (n_q == n_kv == s), MHA / GQA, full / causal.
//
//   full   : no mask at all (the kernel skips the per-score mask add)
//   causal : f16 causal mask, the same shape llama.cpp builds for prefill
//
// usage:
//   ./test-flash-attn-perf [-b PZCL0] [--h 16,24,28,32] [--s 128,256,512,1024,2048]
//                          [--nq 1,128] [--kvh 0,4,8] [--causal 0,1] [--iters 5] [--warmup 1]
//                          [--peak 9.6] [--csv out.csv]
//   --nq: Q sequence length (default: same as kv length s)
//   --valid: if > 0, only the first `valid` mask columns are visible (decode padding test)
//
// kvh == 0 means MHA (kv heads == q heads); GQA cases are skipped when h % kvh != 0.

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const long kHeadDim = 128;

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// same model as fa/test/attn.cpp
static double flops_of(long b, long h, long nq, long s, long d, bool causal) {
    const double pairs = causal
        ? (double) nq * ((double) s - (double) nq + 1.0) + 0.5 * (double) nq * ((double) nq - 1.0)
        : (double) nq * (double) s;
    return 4.0 * (double) b * (double) h * pairs * (double) d;
}

static std::vector<long> parse_list(const char * str) {
    std::vector<long> out;
    const char * p = str;
    while (*p) {
        char * end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) {
            return {};
        }
        out.push_back(v);
        p = end;
        if (*p == ',') {
            ++p;
        }
    }
    return out;
}

struct bench_result {
    bool   ok = false;
    double avg_ms = 0.0;
    double min_ms = 0.0;
    double max_ms = 0.0;
};

static bench_result run_case(ggml_backend_t backend,
                             long b, long h, long nq, long s, long kvh,
                             bool causal, long mask_valid, int iters, int warmup) {
    bench_result res;

    ggml_init_params ip = {
        /* .mem_size   = */ ggml_tensor_overhead() * 16 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return res;
    }

    ggml_tensor * q = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, kHeadDim, nq, h,   b);
    ggml_tensor * k = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kHeadDim, s, kvh, b);
    ggml_tensor * v = ggml_new_tensor_4d(ctx, GGML_TYPE_F16, kHeadDim, s, kvh, b);
    ggml_tensor * m = causal ? ggml_new_tensor_4d(ctx, GGML_TYPE_F16, s, nq, 1, 1) : nullptr;

    ggml_tensor * o = ggml_flash_attn_ext(ctx, q, k, v, m,
                                          1.0f / std::sqrt((float) kHeadDim), 0.0f, 0.0f);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, o);

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        std::fprintf(stderr, "  [skip] alloc failed (b=%ld h=%ld s=%ld kvh=%ld causal=%d)\n",
                     b, h, s, kvh, (int) causal);
        ggml_free(ctx);
        return res;
    }

    // finite constants only, like fa's bench (0.125 does not hit NaN/Inf paths)
    const size_t nq_el = (size_t) kHeadDim * (size_t) nq * (size_t) h * (size_t) b;
    std::vector<float> qd(nq_el, 0.125f);
    ggml_backend_tensor_set(q, qd.data(), 0, nq_el * sizeof(float));

    const size_t nkv = (size_t) kHeadDim * s * kvh * b;
    std::vector<ggml_fp16_t> kvd(nkv, ggml_fp32_to_fp16(0.125f));
    ggml_backend_tensor_set(k, kvd.data(), 0, nkv * sizeof(ggml_fp16_t));
    ggml_backend_tensor_set(v, kvd.data(), 0, nkv * sizeof(ggml_fp16_t));

    if (m != nullptr) {
        std::vector<ggml_fp16_t> md((size_t) s * (size_t) nq);
        const ggml_fp16_t zero = ggml_fp32_to_fp16(0.0f);
        const ggml_fp16_t ninf = ggml_fp32_to_fp16(-INFINITY);
        for (long i = 0; i < nq; ++i) {
            const long pq = (mask_valid > 0) ? (mask_valid - 1) : (s - nq + i);
            for (long j = 0; j < s; ++j) {
                md[(size_t) i * s + j] = (j <= pq) ? zero : ninf;
            }
        }
        ggml_backend_tensor_set(m, md.data(), 0, md.size() * sizeof(ggml_fp16_t));
    }

    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }

    std::vector<double> t(iters);
    for (int i = 0; i < iters; ++i) {
        const double t0 = now_ms();
        ggml_backend_graph_compute(backend, gf);
        t[i] = now_ms() - t0;
    }

    double sum = 0.0;
    res.min_ms = t[0];
    res.max_ms = t[0];
    for (double v : t) {
        sum += v;
        res.min_ms = std::min(res.min_ms, v);
        res.max_ms = std::max(res.max_ms, v);
    }
    res.avg_ms = sum / (double) iters;
    res.ok = true;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static void usage(const char * prog) {
    std::printf(
        "usage: %s [-b backend] [--h list] [--s list] [--nq list] [--valid n] [--kvh list] [--causal list]\n"
        "          [--iters n] [--warmup n] [--peak tflops] [--csv path]\n"
        "  kvh == 0 means MHA; GQA cases are skipped when h %% kvh != 0\n", prog);
}

int main(int argc, char ** argv) {
    std::string backend_name = "PZCL0";
    std::vector<long> hs  = { 16, 24, 28, 32 };
    std::vector<long> ss  = { 128, 256, 512, 1024, 2048 };
    std::vector<long> nqs;
    long mask_valid = -1;
    std::vector<long> kvs = { 0, 4, 8 };
    std::vector<long> cs  = { 0, 1 };
    int    iters  = 5;
    int    warmup = 1;
    double peak   = 9.6;   // same default as fa/test/attn.cpp
    std::string csv_path;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&](const char * what) -> const char * {
            if (i + 1 >= argc) {
                std::fprintf(stderr, "missing value for %s\n", what);
                std::exit(1);
            }
            return argv[++i];
        };
        if (a == "-b" || a == "--backend") {
            backend_name = next("--backend");
        } else if (a == "--h") {
            hs = parse_list(next("--h"));
        } else if (a == "--s") {
            ss = parse_list(next("--s"));
        } else if (a == "--nq") {
            nqs = parse_list(next("--nq"));
        } else if (a == "--valid") {
            mask_valid = std::strtol(next("--valid"), nullptr, 10);
        } else if (a == "--kvh") {
            kvs = parse_list(next("--kvh"));
        } else if (a == "--causal") {
            cs = parse_list(next("--causal"));
        } else if (a == "--iters") {
            iters = (int) std::strtol(next("--iters"), nullptr, 10);
        } else if (a == "--warmup") {
            warmup = (int) std::strtol(next("--warmup"), nullptr, 10);
        } else if (a == "--peak") {
            peak = std::strtod(next("--peak"), nullptr);
        } else if (a == "--csv") {
            csv_path = next("--csv");
        } else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage(argv[0]);
            return 1;
        }
    }
    if (hs.empty() || ss.empty() || kvs.empty() || cs.empty() || iters < 1 || warmup < 0) {
        usage(argv[0]);
        return 1;
    }

    ggml_backend_load_all();

    ggml_backend_dev_t dev = ggml_backend_dev_by_name(backend_name.c_str());
    if (dev == nullptr) {
        std::fprintf(stderr, "backend '%s' not found\n", backend_name.c_str());
        return 1;
    }

    ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
    if (backend == nullptr) {
        std::fprintf(stderr, "failed to init backend '%s'\n", backend_name.c_str());
        return 1;
    }

    std::printf("=== FLASH_ATTN_EXT perf: backend %s (%s), head_dim %ld, peak %.1f TFLOPS ===\n",
                ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), kHeadDim, peak);
    std::printf("  b=1, iters=%d, warmup=%d\n\n", iters, warmup);
    std::printf("  %-4s %-4s %-5s %-4s %-4s %-6s %10s %10s %8s\n",
                "h", "nq", "s", "kvh", "caus", "mode", "time_ms", "tflops", "util%");

    FILE * csvf = nullptr;
    if (!csv_path.empty()) {
        const bool need_header = [] (const std::string & p) {
            FILE * f = std::fopen(p.c_str(), "rb");
            if (f == nullptr) {
                return true;
            }
            std::fseek(f, 0, SEEK_END);
            const long sz = std::ftell(f);
            std::fclose(f);
            return sz == 0;
        } (csv_path);
        csvf = std::fopen(csv_path.c_str(), "ab");
        if (csvf == nullptr) {
            std::fprintf(stderr, "cannot open csv '%s'\n", csv_path.c_str());
            return 1;
        }
        if (need_header) {
            std::fprintf(csvf, "case,b,h,nq,s,d,causal,kvh,time_ms,tflops,util_pct,iters,device\n");
        }
    }

    int ncase = 0;
    int nrun  = 0;

    for (long h : hs) {
        for (long s : ss) {
            for (long nq : (nqs.empty() ? std::vector<long>{s} : nqs)) {
                if (nq <= 0 || nq > s) {
                    continue;
                }
                for (long kvh_raw : kvs) {
                    const long kvh = (kvh_raw > 0) ? kvh_raw : h;
                    if (kvh <= 0 || h % kvh != 0) {
                        continue;
                    }
                    for (long causal : cs) {
                        bench_result r = run_case(backend, 1, h, nq, s, kvh, causal != 0, mask_valid, iters, warmup);

                        const char * mode = (nq == 1) ? "decode" : (causal ? "causal" : "full");
                        if (!r.ok) {
                            std::printf("  %-4ld %-4ld %-5ld %-4ld %-4d %-6s %10s\n",
                                        h, nq, s, kvh_raw, (int) causal, mode, "alloc-fail");
                            ++ncase;
                            continue;
                        }

                        const double fl  = flops_of(1, h, nq, s, kHeadDim, causal != 0);
                        const double tf  = fl / (r.avg_ms * 1.0e9);
                        const double utl = 100.0 * tf / peak;

                        std::printf("  %-4ld %-4ld %-5ld %-4ld %-4d %-6s %10.4f %10.4f %8.2f  (%d it, min %.4f max %.4f)\n",
                                    h, nq, s, kvh_raw, (int) causal, mode, r.avg_ms, tf, utl,
                                    iters, r.min_ms, r.max_ms);

                        if (csvf != nullptr) {
                            std::fprintf(csvf, "%d,1,%ld,%ld,%ld,%ld,%ld,%ld,%.4f,%.4f,%.2f,%d,%s\n",
                                         ncase, h, nq, s, kHeadDim, causal, kvh_raw,
                                         r.avg_ms, tf, utl, iters, ggml_backend_dev_name(dev));
                        }

                        ++ncase;
                        ++nrun;
                    }
                }
            }
        }
    }

    if (csvf != nullptr) {
        std::fclose(csvf);
    }

    std::printf("\n  %d/%d cases ran\n", nrun, ncase);

    ggml_backend_free(backend);

    return nrun > 0 ? 0 : 1;
}
