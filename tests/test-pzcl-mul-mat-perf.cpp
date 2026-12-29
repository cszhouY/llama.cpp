// MUL_MAT (f32 activation x f32/f16 weight) performance and correctness
// benchmark for the PZCL backend.
//
// usage:
//   ./test-pzcl-mul-mat-perf [--k list] [--m list] [--n list] [--planes list]
//                            [--btype f32|f16]
//                            [-b PZCL0] [--step tag] [--warmup 3] [--iters 20]
//                            [--peak 4.8] [--samples 64] [--seed 1234] [--csv out.csv]
//   --k, --m and --n are required; a token lo:hi:step expands to a range.
//   --m is kernel A rows (activation tokens/sequence length);
//   --n is kernel B rows (weight output features).
//
// Each case is one linear ggml_mul_mat:
//   A[K,M,planes,1] (activation) * B[K,N,1,1]^T (weight) -> D[N,M,planes,1].
// Inputs are filled with a deterministic hash; a sampled double reference is used
// to check the result (NMSE <= 5e-4).

#include "ggml.h"
#include "ggml-alloc.h"
#include "ggml-backend.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

static const size_t A_SALT = 0;
static const size_t B_SALT = (size_t) 1 << 40;

// deterministic value in [-0.5, 0.5)
static inline float hash_val(size_t i) {
    uint64_t x = (uint64_t) i * 0x9E3779B97F4A7C15ull + 0xD1B54A32D192ED03ull;
    x ^= x >> 30;
    x *= 0xBF58476D1CE4E5B9ull;
    x ^= x >> 27;
    x *= 0x94D049BB133111EBull;
    x ^= x >> 31;
    return (float) ((x >> 40) & 0xFFFFFFu) * (1.0f / 16777216.0f) - 0.5f;
}

static double now_ms() {
    using namespace std::chrono;
    return duration<double, std::milli>(steady_clock::now().time_since_epoch()).count();
}

// comma-separated values; a token "lo:hi:step" expands to lo, lo+step, ..., <= hi
static std::vector<long> parse_list(const char * str) {
    std::vector<long> out;
    const char * p = str;
    while (*p) {
        char * end = nullptr;
        const long v = std::strtol(p, &end, 10);
        if (end == p) {
            return {};
        }
        if (*end == ':') {
            char * e2 = nullptr;
            const long hi = std::strtol(end + 1, &e2, 10);
            if (e2 == end + 1 || *e2 != ':') {
                return {};
            }
            char * e3 = nullptr;
            const long step = std::strtol(e2 + 1, &e3, 10);
            if (e3 == e2 + 1 || step <= 0 || hi < v) {
                return {};
            }
            for (long x = v; x <= hi; x += step) {
                out.push_back(x);
            }
            p = e3;
        } else {
            out.push_back(v);
            p = end;
        }
        if (*p == ',') {
            ++p;
        }
    }
    return out;
}

static bool fill_tensor(ggml_tensor * t, size_t n, size_t salt, ggml_type type) {
    const size_t chunk = 4u << 20;
    if (type == GGML_TYPE_F16) {
        const size_t elem = sizeof(ggml_fp16_t);
        std::vector<ggml_fp16_t> buf(std::min(chunk, std::max<size_t>(n, 1)));
        for (size_t off = 0; off < n; off += chunk) {
            const size_t cnt = std::min(chunk, n - off);
            for (size_t i = 0; i < cnt; ++i) {
                buf[i] = ggml_fp32_to_fp16(hash_val(off + i + salt));
            }
            ggml_backend_tensor_set(t, buf.data(), off * elem, cnt * elem);
        }
        return true;
    }
    std::vector<float> buf(std::min(chunk, std::max<size_t>(n, 1)));
    for (size_t off = 0; off < n; off += chunk) {
        const size_t cnt = std::min(chunk, n - off);
        for (size_t i = 0; i < cnt; ++i) {
            buf[i] = hash_val(off + i + salt);
        }
        ggml_backend_tensor_set(t, buf.data(), off * sizeof(float), cnt * sizeof(float));
    }
    return true;
}

// value actually stored in B, matching the tensor type
static inline float b_stored_val(size_t idx, size_t salt, ggml_type type) {
    const float v = hash_val(idx + salt);
    return type == GGML_TYPE_F16 ? ggml_fp16_to_fp32(ggml_fp32_to_fp16(v)) : v;
}

struct case_desc {
    const char * name;
    long k;
    long m;
    long n;
    long planes;
    int  iters; // 0: use default
    ggml_type btype;
};

struct bench_result {
    bool   ok = false;
    bool   supported = false;
    double avg_ms = 0.0;
    double min_ms = 0.0;
    double median_ms = 0.0;
    double max_ms = 0.0;
    double nmse = 0.0;
    bool   correct = false;
};

static bench_result run_case(ggml_backend_t backend, const case_desc & c,
                             int iters, int warmup, int nsamples, uint64_t seed) {
    bench_result res;

    ggml_init_params ip = {
        /* .mem_size   = */ ggml_tensor_overhead() * 8 + ggml_graph_overhead(),
        /* .mem_buffer = */ nullptr,
        /* .no_alloc   = */ true,
    };
    ggml_context * ctx = ggml_init(ip);
    if (ctx == nullptr) {
        return res;
    }

    // a: activation A [K, M, planes, 1]; b: weight B [K, N, 1, 1].
    // ggml_mul_mat(src0=weight b, src1=activation a) -> D[N, M, planes, 1].
    ggml_tensor * a = ggml_new_tensor_4d(ctx, GGML_TYPE_F32, c.k, c.m, c.planes, 1);
    ggml_tensor * b = ggml_new_tensor_4d(ctx, c.btype, c.k, c.n, 1, 1);
    ggml_tensor * d = ggml_mul_mat(ctx, b, a);

    ggml_cgraph * gf = ggml_new_graph(ctx);
    ggml_build_forward_expand(gf, d);

    if (!ggml_backend_supports_op(backend, d)) {
        res.supported = false;
        ggml_free(ctx);
        return res;
    }
    res.supported = true;

    ggml_backend_buffer_t buf = ggml_backend_alloc_ctx_tensors(ctx, backend);
    if (buf == nullptr) {
        ggml_free(ctx);
        return res;
    }

    fill_tensor(a, (size_t) c.k * c.m * c.planes, A_SALT, GGML_TYPE_F32);
    fill_tensor(b, (size_t) c.k * c.n, B_SALT, c.btype);

    for (int i = 0; i < warmup; ++i) {
        ggml_backend_graph_compute(backend, gf);
    }

    std::vector<double> t(iters);
    for (int i = 0; i < iters; ++i) {
        const double t0 = now_ms();
        ggml_backend_graph_compute(backend, gf);
        t[i] = now_ms() - t0;
    }

    std::sort(t.begin(), t.end());
    double sum = 0.0;
    for (double v : t) {
        sum += v;
    }
    res.avg_ms    = sum / (double) iters;
    res.min_ms    = t.front();
    res.median_ms = t[iters / 2];
    res.max_ms    = t.back();

    // sampled double reference
    double sum_err2 = 0.0;
    double sum_ref2 = 0.0;
    double worst_err = -1.0, w_got = 0.0, w_ref = 0.0;
    double w_p0 = 0.0, w_p1 = 0.0, w_p2 = 0.0, w_p3 = 0.0;
    long w_plane = -1, w_m = -1, w_n = -1;
    uint64_t rng = seed;
    for (int s = 0; s < nsamples; ++s) {
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const long plane = (long) (rng >> 33) % c.planes;
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const long m = (long) (rng >> 33) % c.m;
        rng = rng * 6364136223846793005ull + 1442695040888963407ull;
        const long n = (long) (rng >> 33) % c.n;

        const long a_plane_off = plane * c.m * c.k; // activation A [K, M, planes]
        const long b_plane_off = 0;                 // weight B [K, N] broadcast

        double ref = 0.0;
        double part[4] = {0, 0, 0, 0};
        for (long k = 0; k < c.k; ++k) {
            const float av = hash_val((size_t) (k + m * c.k + a_plane_off) + A_SALT);
            const float bv = b_stored_val((size_t) (k + n * c.k + b_plane_off), B_SALT, c.btype);
            ref += (double) av * (double) bv;
            part[k / 256 < 4 ? k / 256 : 3] += (double) av * (double) bv;
        }

        float got = 0.0f;
        const size_t off = (size_t) (plane * c.m * c.n + m * c.n + n) * sizeof(float);
        ggml_backend_tensor_get(d, &got, off, sizeof(float));

        const double e = (double) got - ref;
        sum_err2 += e * e;
        sum_ref2 += ref * ref;
        if (std::fabs(e) > worst_err) {
            worst_err = std::fabs(e);
            w_plane = plane; w_m = m; w_n = n; w_got = got; w_ref = ref;
            w_p0 = part[0]; w_p1 = part[1]; w_p2 = part[2]; w_p3 = part[3];
        }
    }
    res.nmse = sum_err2 / std::max(sum_ref2, 1e-12);
    res.correct = res.nmse <= 5e-4;
    if (!res.correct) {
        std::printf("  DBG shape K=%ld M=%ld N=%ld p=%ld worst plane=%ld m=%ld n=%ld got=%.6f ref=%.6f "
                    "blocks %.6f %.6f %.6f %.6f\n",
                    c.k, c.m, c.n, c.planes, w_plane, w_m, w_n, w_got, w_ref,
                    w_p0, w_p1, w_p2, w_p3);
    }
    res.ok = true;

    ggml_backend_buffer_free(buf);
    ggml_free(ctx);
    return res;
}

static void usage(const char * prog) {
    std::printf(
        "usage: %s --k list --m list --n list [--planes list] [--btype f32|f16]\n"
        "          [-b backend] [--step tag] [--warmup n] [--iters n] [--peak tflops]\n"
        "          [--samples n] [--seed n] [--csv path]\n"
        "  --m: kernel A rows (activation tokens/sequence length)\n"
        "  --n: kernel B rows (weight output features)\n"
        "  --btype: weight B element type, f32 (default) or f16\n"
        "  list: comma separated values, e.g. 512,1024,2048\n"
        "        a token lo:hi:step expands to lo,lo+step,...,<=hi, e.g. 512:16384:32\n",
        prog);
}

int main(int argc, char ** argv) {
    std::string backend_name = "PZCL0";
    std::string step_tag = "step";
    std::string csv_path;
    std::vector<long> ks, ms, ns, ps;
    ggml_type btype = GGML_TYPE_F32;
    int    iters   = 20;
    int    warmup  = 3;
    int    nsamples = 64;
    double peak    = 4.8; // f32 TFLOPS at 1.2 GHz
    uint64_t seed  = 1234;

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
        } else if (a == "--step") {
            step_tag = next("--step");
        } else if (a == "--warmup") {
            warmup = (int) std::strtol(next("--warmup"), nullptr, 10);
        } else if (a == "--iters") {
            iters = (int) std::strtol(next("--iters"), nullptr, 10);
        } else if (a == "--peak") {
            peak = std::strtod(next("--peak"), nullptr);
        } else if (a == "--samples") {
            nsamples = (int) std::strtol(next("--samples"), nullptr, 10);
        } else if (a == "--seed") {
            seed = (uint64_t) std::strtoull(next("--seed"), nullptr, 10);
        } else if (a == "--csv") {
            csv_path = next("--csv");
        } else if (a == "--k") {
            ks = parse_list(next("--k"));
        } else if (a == "--m") {
            ms = parse_list(next("--m"));
        } else if (a == "--n") {
            ns = parse_list(next("--n"));
        } else if (a == "--planes") {
            ps = parse_list(next("--planes"));
        } else if (a == "--btype") {
            const char * bt = next("--btype");
            if (std::strcmp(bt, "f32") == 0) {
                btype = GGML_TYPE_F32;
            } else if (std::strcmp(bt, "f16") == 0) {
                btype = GGML_TYPE_F16;
            } else {
                std::fprintf(stderr, "invalid --btype: %s (expected f32 or f16)\n", bt);
                return 1;
            }
        } else if (a == "-h" || a == "--help") {
            usage(argv[0]);
            return 0;
        } else {
            std::fprintf(stderr, "unknown argument: %s\n", a.c_str());
            usage(argv[0]);
            return 1;
        }
    }

    if (iters < 1 || warmup < 0 || nsamples < 1) {
        usage(argv[0]);
        return 1;
    }

    // shape list comes only from --k/--m/--n/--planes
    if (ks.empty() || ms.empty() || ns.empty()) {
        std::fprintf(stderr, "missing --k, --m or --n\n");
        usage(argv[0]);
        return 1;
    }
    if (ps.empty()) {
        ps.push_back(1);
    }

    std::vector<case_desc> cases;
    std::vector<std::string> case_names;
    {
        size_t ncases = ks.size() * ms.size() * ns.size() * ps.size();
        case_names.reserve(ncases);
        cases.reserve(ncases);
        for (long k : ks) {
            for (long m : ms) {
                for (long n : ns) {
                    for (long p : ps) {
                        char buf[128];
                        std::snprintf(buf, sizeof(buf), "C_K%ld_M%ld_N%ld_P%ld", k, m, n, p);
                        case_names.push_back(buf);
                    }
                }
            }
        }
        size_t ci = 0;
        for (long k : ks) {
            for (long m : ms) {
                for (long n : ns) {
                    for (long p : ps) {
                        cases.push_back({ case_names[ci++].c_str(), k, m, n, p, 0, btype });
                    }
                }
            }
        }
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

    const char * btype_name = btype == GGML_TYPE_F16 ? "f16" : "f32";
    std::printf("=== MUL_MAT f32x%s perf: backend %s (%s), peak %.1f TFLOPS, step %s ===\n",
                btype_name, ggml_backend_dev_name(dev), ggml_backend_dev_description(dev), peak, step_tag.c_str());

    FILE * csvf = nullptr;
    if (!csv_path.empty()) {
        FILE * f = std::fopen(csv_path.c_str(), "rb");
        bool need_header = true;
        if (f != nullptr) {
            std::fseek(f, 0, SEEK_END);
            need_header = std::ftell(f) == 0;
            std::fclose(f);
        }
        csvf = std::fopen(csv_path.c_str(), "ab");
        if (csvf != nullptr && need_header) {
            std::fprintf(csvf, "step,btype,case,m,n,k,planes,time_ms,min_ms,median_ms,max_ms,"
                               "gflops,util_pct,bw_gbs,nmse,iters,device\n");
        }
    }

    int nrun = 0;
    int nfail = 0;

    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const case_desc & c = cases[ci];

        const int case_iters = c.iters > 0 ? c.iters : iters;
        bench_result r = run_case(backend, c, case_iters, warmup, nsamples, seed);
        ++nrun;

        if (!r.supported) {
            std::printf("  %-2s unsupported\n", c.name);
            ++nfail;
            continue;
        }
        if (!r.ok) {
            std::printf("  %-2s alloc-fail\n", c.name);
            ++nfail;
            continue;
        }

        const double flops   = 2.0 * (double) c.m * c.n * c.k * c.planes;
        const double gflops  = flops / (r.median_ms * 1.0e6);
        const double util    = 100.0 * (gflops / 1000.0) / peak;
        const double b_elem  = c.btype == GGML_TYPE_F16 ? 2.0 : 4.0;
        const double bytes   = 4.0 * ((double) c.m * c.k + (double) c.planes * c.m * c.n) +
                               b_elem * (double) c.planes * c.n * c.k;
        const double bw_gbs  = bytes / (r.median_ms * 1.0e6);

        std::printf("  %-2s K=%-5ld M=%-6ld N=%-4ld p=%-2ld  med %8.3f ms  min %8.3f  "
                    "max %8.3f  %7.2f GFLOPS  %6.2f%%  %7.1f GB/s  nmse %.2e %s\n",
                    c.name, c.k, c.m, c.n, c.planes, r.median_ms, r.min_ms, r.max_ms,
                    gflops, util, bw_gbs, r.nmse, r.correct ? "OK" : "FAIL");
        if (!r.correct) {
            ++nfail;
        }

        if (csvf != nullptr) {
            std::fprintf(csvf, "%s,%s,%s,%.0f,%.0f,%.0f,%.0f,%.4f,%.4f,%.4f,%.4f,%.4f,%.2f,%.2f,%.3e,%d,%s\n",
                         step_tag.c_str(), btype_name, c.name,
                         (double) c.m, (double) c.n, (double) c.k, (double) c.planes,
                         r.avg_ms, r.min_ms, r.median_ms, r.max_ms,
                         gflops, util, bw_gbs, r.nmse, case_iters,
                         ggml_backend_dev_name(dev));
        }
    }

    if (csvf != nullptr) {
        std::fclose(csvf);
    }

    std::printf("\n  %d case(s), %d failure(s)\n", nrun, nfail);
    ggml_backend_free(backend);

    return nfail == 0 ? 0 : 1;
}
