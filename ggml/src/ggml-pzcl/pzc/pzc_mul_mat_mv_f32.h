#ifndef __PZC_MUL_MAT_MV_F32_H__
#define __PZC_MUL_MAT_MV_F32_H__

#include "pzc_mul_mat_f32.h"

// M == 1 specialization of D = A * B^T.
//
// One PE produces one D element (one row of B), and its 8 threads split K:
// each thread loads its own K slice of A into LM and streams the matching
// slice of B.  A slice is SLICE floats, processed as K_BLOCK-float blocks
// (K_BLOCK is a multiple of the 128 B cache line).  Partial sums are reduced
// pairwise through LM at the end of each output element.
//
// Reduction uses the PE-local barrier __builtin_pz_sync_lv(2), so the 8
// threads of a PE synchronize without waiting for the other PEs in the
// Village.

constexpr int PZ_F32_VM_CACHE_FLOATS = 32;               // 128 B cache line
constexpr int PZ_F32_VM_K_BLOCK      = 2 * PZ_F32_VM_CACHE_FLOATS;
constexpr int PZ_F32_VM_SLICE        = 4 * PZ_F32_VM_K_BLOCK;
constexpr int PZ_F32_VM_A_CHUNK      = 8 * PZ_F32_VM_SLICE;
constexpr int PZ_F32_VM_A_CACHE      = 3840;

struct PzF32VmLocal {
    alignas(64) float a[PZ_F32_VM_A_CACHE];
    alignas(64) float red[2][2][8];
};

static_assert(sizeof(PzF32VmLocal) <= 16384, "LM overflow");

// Load len elements of A into LM as float (half is widened).
template <typename TA>
__attribute__((always_inline))
static inline void pz_f32_vm_load_a(float * dst, const TA * src, int len)
{
    using V4 = typename PzAbtVec4<TA>::type;
    constexpr uintptr_t align_mask = (uintptr_t) (4 * sizeof(TA) - 1);
    int kk = 0;
    if (((uintptr_t) src & align_mask) == 0u) {
        for (; kk + 4 <= len; kk += 4) {
            const V4 v = *(const V4 *) (src + kk);
            *(float4 *) (dst + kk) = pz_to_f4(v);
        }
    }
    for (; kk < len; ++kk) {
        dst[kk] = pz_to_f32(src[kk]);
    }
}

// Prefetch the cache line containing p into L1.
template <typename T>
__attribute__((always_inline))
static inline void pz_f32_vm_prefetch_l1(const T * p)
{
    asm volatile("c.prefetch 1 %[p] 0" :: [p] "r"(p));
}

// Dot product of one (1, len) block with len <= K_BLOCK.  Four lanes are
// accumulated in SIMD registers; the caller sums the vector once per output.
// While consuming one B cache line, prefetch the following one within [b, end).
template <typename TB>
__attribute__((always_inline))
static inline float4 pz_f32_vm_dot_block(const float * a, const TB * b, int len,
                                         const TB * end)
{
    using V4 = typename PzAbtVec4<TB>::type;
    constexpr uintptr_t align_mask = (uintptr_t) (4 * sizeof(TB) - 1);
    constexpr int cache_elems = (int) (128 / sizeof(TB));
    const float4 z = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 c0 = z, c1 = z, c2 = z, c3 = z;
    int kk = 0;
    if (((uintptr_t) b & align_mask) == 0u) {
        // One group issues 8 vector loads (32 elements) before switching
        // threads, which is one full line for f32 and half a line for half.
        for (; kk + 32 <= len; kk += 32) {
            if ((kk % cache_elems) == 0 && b + kk + cache_elems < end) {
                pz_f32_vm_prefetch_l1<TB>(b + kk + cache_elems);
            }
            V4 rb[8];
            float4 ar[8];
            for (int j = 0; j < 8; ++j) {
                rb[j] = *(const V4 *) (b + kk + 4 * j);
                ar[j] = *(const float4 *) (a + kk + 4 * j);
            }
            chgthread();
            for (int j = 0; j < 8; ++j) {
                const float4 bv = pz_to_f4(rb[j]);
                if ((j & 3) == 0) {
                    c0 = ar[j] * bv + c0;
                } else if ((j & 3) == 1) {
                    c1 = ar[j] * bv + c1;
                } else if ((j & 3) == 2) {
                    c2 = ar[j] * bv + c2;
                } else {
                    c3 = ar[j] * bv + c3;
                }
            }
        }
        for (; kk + 8 <= len; kk += 8) {
            const V4 rb0 = *(const V4 *) (b + kk);
            const V4 rb1 = *(const V4 *) (b + kk + 4);
            const float4 ar0 = *(const float4 *) (a + kk);
            const float4 ar1 = *(const float4 *) (a + kk + 4);
            chgthread();
            const float4 b0 = pz_to_f4(rb0);
            const float4 b1 = pz_to_f4(rb1);
            c0 = ar0 * b0 + c0;
            c1 = ar1 * b1 + c1;
        }
        for (; kk + 4 <= len; kk += 4) {
            const V4 rb = *(const V4 *) (b + kk);
            const float4 ar = *(const float4 *) (a + kk);
            chgthread();
            const float4 bv = pz_to_f4(rb);
            c0 = ar * bv + c0;
        }
    }
    for (; kk < len; ++kk) {
        const TB rb = b[kk];
        const float ar = a[kk];
        chgthread();
        c0.x = ar * pz_to_f32(rb) + c0.x;
    }
    return (c0 + c1) + (c2 + c3);
}

// Compute one output row for plane p, row n.  Returns the thread's partial
// sum over its K slices.
template <typename TA, typename TB>
__attribute__((always_inline))
static inline float pz_f32_vm_compute(PzF32VmLocal & L,
                                      const TA * ap, const TB * bp,
                                      int K, int N, int n, int tid,
                                      bool cache_a, int p, int & cur_plane)
{
    if (cache_a && p != cur_plane) {
        for (int k0 = 0; k0 < K; k0 += PZ_F32_VM_A_CHUNK) {
            int kchunk = K - k0;
            if (kchunk > PZ_F32_VM_A_CHUNK) {
                kchunk = PZ_F32_VM_A_CHUNK;
            }
            int seg = (kchunk + 7) / 8;
            seg = (seg + 3) & ~3;
            const int tstart = tid * seg;
            if (tstart >= kchunk) {
                continue;
            }
            int len = kchunk - tstart;
            if (len > seg) {
                len = seg;
            }
            const int kbase = k0 + tstart;
            pz_f32_vm_load_a<TA>(L.a + kbase, ap + kbase, len);
        }
        cur_plane = p;
    }

    const float4 z = {0.0f, 0.0f, 0.0f, 0.0f};
    float4 av = z;
    for (int k0 = 0; k0 < K; k0 += PZ_F32_VM_A_CHUNK) {
        int kchunk = K - k0;
        if (kchunk > PZ_F32_VM_A_CHUNK) {
            kchunk = PZ_F32_VM_A_CHUNK;
        }
        int seg = (kchunk + 7) / 8;
        seg = (seg + 3) & ~3;
        const int tstart = tid * seg;
        if (tstart >= kchunk) {
            continue;
        }
        int len = kchunk - tstart;
        if (len > seg) {
            len = seg;
        }
        const int kbase = k0 + tstart;

        float * al;
        if (cache_a) {
            al = L.a + kbase;
        } else {
            al = L.a + tstart;
            pz_f32_vm_load_a<TA>(al, ap + kbase, len);
        }

        const TB * brow = bp + (long) n * K + kbase;
        for (int kk = 0; kk < len; kk += PZ_F32_VM_K_BLOCK) {
            int blen = len - kk;
            if (blen > PZ_F32_VM_K_BLOCK) {
                blen = PZ_F32_VM_K_BLOCK;
            }
            av = av + pz_f32_vm_dot_block<TB>(al + kk, brow + kk, blen, brow + len);
        }
    }
    return av.x + av.y + av.z + av.w;
}

// Kernel entry for D = A * B^T with M == 1.  Same contract as pz_f32_run_A_BT
// for A/B/D and outer-dimension broadcast; the caller must guarantee M == 1.
template <typename TA, typename TB>
static inline void pz_f32_run_A_BT_vm(const TA * A, ulong a_off,
                                      const TB * B, ulong b_off,
                                      float * D, ulong d_off,
                                      int K, int M, int N,
                                      int a_ne_2, int a_ne_3,
                                      int b_ne_2, int b_ne_3)
{
    static_assert(PzAbtTypeOk<TA>::value && PzAbtTypeOk<TB>::value,
                  "TA and TB must be float or half");
    (void) M;

    const TA  * a = (const TA *)  ((const char *) A + a_off);
    const TB  * b = (const TB *)  ((const char *) B + b_off);
    float     * d = (float *)     ((const char *) D + d_off);

    const int d_ne_2 = (a_ne_2 > b_ne_2) ? a_ne_2 : b_ne_2;
    const int d_ne_3 = (a_ne_3 > b_ne_3) ? a_ne_3 : b_ne_3;
    const long planes = (long) d_ne_2 * d_ne_3;

    PzF32VmLocal & L = *(PzF32VmLocal *) pz_f32_align64(get_local_mem_addr());

    const int npids = get_maxpid();
    const int pid   = get_pid();
    const int tid   = get_tid();

    const long total = planes * (long) N;
    const long chunk = (total + npids - 1) / npids;
    const long item0 = (long) pid * chunk;

    const bool cache_a = (K <= PZ_F32_VM_A_CACHE);
    int cur_plane = -1;
    int rslot = 0;

    for (long it = 0; it < chunk; ) {
        const long item = item0 + it;
        if (item >= total) {
            break;
        }
        const int p = (int) (item / N);
        const int n = (int) (item % N);

        const TA * ap;
        const TB * bp;
        float * dp = 0;
        pz_f32_abt_plane_ptrs<TA, TB>(a, b, d, p, K, 1, N,
                                      a_ne_2, a_ne_3, b_ne_2, b_ne_3,
                                      d_ne_2, d_ne_3, &ap, &bp, &dp);

        const float acc0 = pz_f32_vm_compute<TA, TB>(
            L, ap, bp, K, N, n, tid, cache_a, p, cur_plane);
        const bool pair = (it + 1 < chunk) && (n + 1 < N);
        float acc1 = 0.0f;
        if (pair) {
            acc1 = pz_f32_vm_compute<TA, TB>(
                L, ap, bp, K, N, n + 1, tid, cache_a, p, cur_plane);
        }

        // One barrier reduces a pair of output rows.  Double buffering keeps
        // the next pair from overwriting the slot thread 0 is still reading.
        L.red[rslot][0][tid] = acc0;
        if (pair) {
            L.red[rslot][1][tid] = acc1;
        }
        __builtin_pz_sync_lv(2);
        if (tid == 0) {
            const float * r0 = L.red[rslot][0];
            dp[n] = (r0[0] + r0[1]) + (r0[2] + r0[3]) +
                    (r0[4] + r0[5]) + (r0[6] + r0[7]);
            if (pair) {
                const float * r1 = L.red[rslot][1];
                dp[n + 1] = (r1[0] + r1[1]) + (r1[2] + r1[3]) +
                            (r1[4] + r1[5]) + (r1[6] + r1[7]);
            }
        }
        rslot ^= 1;
        it += pair ? 2 : 1;
    }

    flush();
}

#endif // __PZC_MUL_MAT_MV_F32_H__
