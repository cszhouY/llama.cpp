#ifndef __PZC_MUL_MAT_F32_H__
#define __PZC_MUL_MAT_F32_H__

#include "pzc_common.h"

static inline void * pz_f32_align64(void * p)
{
    return (void *) (((uintptr_t) p + 63u) & ~((uintptr_t) 63u));
}

constexpr int PZ_F32_ABT_THREADS = 8;

template <typename T> struct PzAbtTypeOk           { static constexpr bool value = false; };
template <>           struct PzAbtTypeOk<float>    { static constexpr bool value = true;  };
template <>           struct PzAbtTypeOk<half>     { static constexpr bool value = true;  };

template <typename T> struct PzAbtVec4;
template <> struct PzAbtVec4<float> { using type = float4; };
template <> struct PzAbtVec4<half>  { using type = half4;  };

// Kernel-level tensor contract:
//   A: [K, M, a_ne_2, a_ne_3]
//   B: [K, N, b_ne_2, b_ne_3]
//   D = A * B^T, stored as M x N with rows of N contiguous elements:
//       D[o3, o2][m * N + n], outer dims derived by broadcasting A/B.
// A rows (M) are streamed; B rows (N) are packed into LM as [k][n].
//
// Compile-time local-memory layout. NA == 1 keeps accumulators in registers
// across the whole K loop, so only the packed B stage lives in LM.
// NA > 1 keeps NA 2x32 accumulator layers per thread in LM between K chunks
// and reuses each packed B chunk across all NA layers.
template <int PM, int TM, int KS, int NA>
struct PzF32AbtLocal {
    alignas(64) float b[KS][PM];
    alignas(64) float c[NA][PZ_F32_ABT_THREADS][TM][PM];
};

template <int PM, int TM, int KS>
struct PzF32AbtLocal<PM, TM, KS, 1> {
    alignas(64) float b[KS][PM];
};

template <int PM, int TM, int KS, int NA>
__attribute__((unused))
static constexpr bool pz_f32_abt_local_fits =
    sizeof(PzF32AbtLocal<PM, TM, KS, NA>) <= 16384;
static_assert(pz_f32_abt_local_fits<32, 2, 128, 1>, "LM overflow");
static_assert(pz_f32_abt_local_fits<32, 2, 64, 2>, "LM overflow");
static_assert(pz_f32_abt_local_fits<32, 2, 64, 4>, "LM overflow");

// pack one B row [k] (global, k contiguous) into LM column [k][n];
// half B is widened to float after chgthread
template <typename TB, int PM>
__attribute__((always_inline))
static inline void pz_f32_abt_pack_b_row(float * dst, const TB * src, int Kl)
{
    using V4 = typename PzAbtVec4<TB>::type;
    constexpr uintptr_t align_mask = (uintptr_t) (4 * sizeof(TB) - 1);
    int kk = 0;
    if (((uintptr_t) src & align_mask) == 0u) {
        for (; kk + 32 <= Kl; kk += 32) {
            const V4 r0 = *(const V4 *) (src + kk + 0);
            const V4 r1 = *(const V4 *) (src + kk + 4);
            const V4 r2 = *(const V4 *) (src + kk + 8);
            const V4 r3 = *(const V4 *) (src + kk + 12);
            const V4 r4 = *(const V4 *) (src + kk + 16);
            const V4 r5 = *(const V4 *) (src + kk + 20);
            const V4 r6 = *(const V4 *) (src + kk + 24);
            const V4 r7 = *(const V4 *) (src + kk + 28);
            chgthread();
            const float4 v0 = pz_to_f4(r0);
            const float4 v1 = pz_to_f4(r1);
            const float4 v2 = pz_to_f4(r2);
            const float4 v3 = pz_to_f4(r3);
            const float4 v4 = pz_to_f4(r4);
            const float4 v5 = pz_to_f4(r5);
            const float4 v6 = pz_to_f4(r6);
            const float4 v7 = pz_to_f4(r7);
            float * d = dst + kk * PM;
            d[ 0 * PM] = v0.x; d[ 1 * PM] = v0.y; d[ 2 * PM] = v0.z; d[ 3 * PM] = v0.w;
            d[ 4 * PM] = v1.x; d[ 5 * PM] = v1.y; d[ 6 * PM] = v1.z; d[ 7 * PM] = v1.w;
            d[ 8 * PM] = v2.x; d[ 9 * PM] = v2.y; d[10 * PM] = v2.z; d[11 * PM] = v2.w;
            d[12 * PM] = v3.x; d[13 * PM] = v3.y; d[14 * PM] = v3.z; d[15 * PM] = v3.w;
            d[16 * PM] = v4.x; d[17 * PM] = v4.y; d[18 * PM] = v4.z; d[19 * PM] = v4.w;
            d[20 * PM] = v5.x; d[21 * PM] = v5.y; d[22 * PM] = v5.z; d[23 * PM] = v5.w;
            d[24 * PM] = v6.x; d[25 * PM] = v6.y; d[26 * PM] = v6.z; d[27 * PM] = v6.w;
            d[28 * PM] = v7.x; d[29 * PM] = v7.y; d[30 * PM] = v7.z; d[31 * PM] = v7.w;
        }
        for (; kk + 4 <= Kl; kk += 4) {
            const V4 r = *(const V4 *) (src + kk);
            chgthread();
            const float4 v = pz_to_f4(r);
            float * d = dst + kk * PM;
            d[0 * PM] = v.x; d[1 * PM] = v.y; d[2 * PM] = v.z; d[3 * PM] = v.w;
        }
    }
    for (; kk < Kl; ++kk) {
        dst[kk * PM] = pz_to_f32(src[kk]);
    }
}

// pack B [n][k] (global, k contiguous) into LM [k][n]; invalid rows zeroed
template <typename TB, int PM, int TM, int KS, int NA>
__attribute__((always_inline))
static inline void pz_f32_abt_pack_b(PzF32AbtLocal<PM, TM, KS, NA> & L,
                                    const TB * bplane,
                                    int K, int k0, int Kl, int n0, int nv)
{
    const int tid = get_tid();
    const int j0 = tid * (PM / 8);
    for (int j = j0; j < j0 + PM / 8; ++j) {
        float * dst = &L.b[0][j];
        if (j < nv) {
            const TB * src = bplane + (long) (n0 + j) * K + k0;
            pz_f32_abt_pack_b_row<TB, PM>(dst, src, Kl);
        } else {
            for (int kk = 0; kk < Kl; ++kk) {
                dst[kk * PM] = 0.0f;
            }
        }
    }
}

// Compute one PE output tile: A rows [mt*TN, +TN) against B rows
// [nt*PM, +PM). The packed B stage (KS x PM) is shared by all threads and,
// when NA > 1, reused by NA A-row layers.
template <typename TA, typename TB, int PM, int PN, int TM, int KS, int NA, int CITY_MB, int CITY_NB>
__attribute__((always_inline))
static inline void pz_f32_abt_tile(PzF32AbtLocal<PM, TM, KS, NA> & L,
                                  const TB * b, const TA * a, float * dplane,
                                  int K, int M, int N, int mt, int nt)
{
    static_assert(PM == 32 && TM == 2,
                  "current asm microkernel requires PM=32 and TM=2");
    static_assert(PN == PZ_F32_ABT_THREADS * TM,
                  "PN must equal PZ_F32_ABT_THREADS * TM");
    static_assert(sizeof(PzF32AbtLocal<PM, TM, KS, NA>) <= 16384, "LM overflow");

    using V4A = typename PzAbtVec4<TA>::type;
    constexpr int TN = PN * NA;
    const int tid = get_tid();
    const int r0 = tid * TM;
    const int m0 = mt * TN;
    const int n0 = nt * PM;
    const int nb_valid = (N - n0 < PM) ? N - n0 : PM;

    const int nkchunks = (K + KS - 1) / KS;
    // Only swizzle K chunk order when a row stride is a multiple of the 4 KB
    // L2 set period (otherwise rows already spread across sets).
    const bool row_alias_4k = (((long) K * (long) sizeof(TA)) % 4096 == 0) ||
                              (((long) K * (long) sizeof(TB)) % 4096 == 0);
    const int kstart = (CITY_NB > 1 && row_alias_4k) ? ((nt % CITY_NB) % nkchunks) : 0;
    const int group_bytes = 4 * PM * (int) sizeof(float);
    constexpr uintptr_t a_align_mask = (uintptr_t) (4 * sizeof(TA) - 1);

    const float4 z4 = {0.0f, 0.0f, 0.0f, 0.0f};

#define PZ_F32_ABT_KSTEP(bp, a0, a1) \
    do { \
        c00 = (bp)[0] * (a0) + c00; \
        c01 = (bp)[1] * (a0) + c01; \
        c02 = (bp)[2] * (a0) + c02; \
        c03 = (bp)[3] * (a0) + c03; \
        c04 = (bp)[4] * (a0) + c04; \
        c05 = (bp)[5] * (a0) + c05; \
        c06 = (bp)[6] * (a0) + c06; \
        c07 = (bp)[7] * (a0) + c07; \
        c10 = (bp)[0] * (a1) + c10; \
        c11 = (bp)[1] * (a1) + c11; \
        c12 = (bp)[2] * (a1) + c12; \
        c13 = (bp)[3] * (a1) + c13; \
        c14 = (bp)[4] * (a1) + c14; \
        c15 = (bp)[5] * (a1) + c15; \
        c16 = (bp)[6] * (a1) + c16; \
        c17 = (bp)[7] * (a1) + c17; \
    } while (0)

#define PZ_F32_ABT_ROW(L, H0, H1, H2, H3, N0, N1, N2, N3) \
    "v4f.mad.sc." #L " %[c00], %[b0], %[av0], %[c00];  v2d.eldd %[b4], %[pb], " #H0 "\n" \
    "v4f.mad.sc." #L " %[c01], %[b1], %[av0], %[c01];  v2d.eldd %[b5], %[pb], " #H1 "\n" \
    "v4f.mad.sc." #L " %[c02], %[b2], %[av0], %[c02];  v2d.eldd %[b6], %[pb], " #H2 "\n" \
    "v4f.mad.sc." #L " %[c03], %[b3], %[av0], %[c03];  v2d.eldd %[b7], %[pb], " #H3 "\n" \
    "v4f.mad.sc." #L " %[c10], %[b0], %[av1], %[c10];  v4f.mad.sc." #L " %[c11], %[b1], %[av1], %[c11]\n" \
    "v4f.mad.sc." #L " %[c12], %[b2], %[av1], %[c12];  v4f.mad.sc." #L " %[c13], %[b3], %[av1], %[c13]\n" \
    "v4f.mad.sc." #L " %[c04], %[b4], %[av0], %[c04];  v2d.eldd %[b0], %[pb], " #N0 "\n" \
    "v4f.mad.sc." #L " %[c05], %[b5], %[av0], %[c05];  v2d.eldd %[b1], %[pb], " #N1 "\n" \
    "v4f.mad.sc." #L " %[c06], %[b6], %[av0], %[c06];  v2d.eldd %[b2], %[pb], " #N2 "\n" \
    "v4f.mad.sc." #L " %[c07], %[b7], %[av0], %[c07];  v2d.eldd %[b3], %[pb], " #N3 "\n" \
    "v4f.mad.sc." #L " %[c14], %[b4], %[av1], %[c14];  v4f.mad.sc." #L " %[c15], %[b5], %[av1], %[c15]\n" \
    "v4f.mad.sc." #L " %[c16], %[b6], %[av1], %[c16];  v4f.mad.sc." #L " %[c17], %[b7], %[av1], %[c17]\n"

#define PZ_F32_ABT_ROW_W(H0, H1, H2, H3, N0, N1, N2, N3) \
    "v4f.mad.sc.w %[c00], %[b0], %[av0], %[c00];  v2d.eldd %[b4], %[pb], " #H0 "\n" \
    "v4f.mad.sc.w %[c01], %[b1], %[av0], %[c01];  v2d.eldd %[b5], %[pb], " #H1 "\n" \
    "v4f.mad.sc.w %[c02], %[b2], %[av0], %[c02];  v2d.eldd %[b6], %[pb], " #H2 "\n" \
    "v4f.mad.sc.w %[c03], %[b3], %[av0], %[c03];  v2d.eldd %[b7], %[pb], " #H3 "\n" \
    "v4f.mad.sc.w %[c10], %[b0], %[av1], %[c10];  v4f.mad.sc.w %[c11], %[b1], %[av1], %[c11]\n" \
    "v4f.mad.sc.w %[c12], %[b2], %[av1], %[c12];  v4f.mad.sc.w %[c13], %[b3], %[av1], %[c13]\n" \
    "v4f.mad.sc.w %[c04], %[b4], %[av0], %[c04];  v2d.eldd %[b0], %[pw], " #N0 "\n" \
    "v4f.mad.sc.w %[c05], %[b5], %[av0], %[c05];  v2d.eldd %[b1], %[pw], " #N1 "\n" \
    "v4f.mad.sc.w %[c06], %[b6], %[av0], %[c06];  v2d.eldd %[b2], %[pw], " #N2 "\n" \
    "v4f.mad.sc.w %[c07], %[b7], %[av0], %[c07];  v2d.eldd %[b3], %[pw], " #N3 "\n" \
    "v4f.mad.sc.w %[c14], %[b4], %[av1], %[c14];  v4f.mad.sc.w %[c15], %[b5], %[av1], %[c15]\n" \
    "v4f.mad.sc.w %[c16], %[b6], %[av1], %[c16];  v4f.mad.sc.w %[c17], %[b7], %[av1], %[c17]\n"

    if constexpr (NA == 1) {
        // Accumulators stay in vector registers across the entire K loop.
        const int ma = (M - m0 < PN) ? (M - m0) : PN;
        const int r0s = (r0     < ma) ? r0     : ma - 1;
        const int r1s = (r0 + 1 < ma) ? r0 + 1 : ma - 1;
        const TA * ap0 = a + (long) (m0 + r0s) * K;
        const TA * ap1 = a + (long) (m0 + r1s) * K;

        float4 c00 = z4, c01 = z4, c02 = z4, c03 = z4;
        float4 c04 = z4, c05 = z4, c06 = z4, c07 = z4;
        float4 c10 = z4, c11 = z4, c12 = z4, c13 = z4;
        float4 c14 = z4, c15 = z4, c16 = z4, c17 = z4;

        for (int kc = 0; kc < nkchunks; ++kc) {
            int ki = kc + kstart;
            if (ki >= nkchunks) {
                ki -= nkchunks;
            }
            const int k0 = ki * KS;
            const int Kl = (K - k0 < KS) ? K - k0 : KS;

            __builtin_pz_sync_lv(2);
            pz_f32_abt_pack_b<TB, PM, TM, KS, NA>(L, b, K, k0, Kl, n0, nb_valid);
            __builtin_pz_sync_lv(2);

            const TA * ak0 = ap0 + k0;
            const TA * ak1 = ap1 + k0;
            int kk = 0;
            if ((((uintptr_t) ak0 | (uintptr_t) ak1) & a_align_mask) == 0u) {
                const int groups = Kl / 4;
                if (groups > 0) {
                    const float4 * bq = (const float4 *) &L.b[0][0];
                    float4 b0 = bq[0];
                    float4 b1 = bq[1];
                    float4 b2 = bq[2];
                    float4 b3 = bq[3];
                    const char * pb = (const char *) &L.b[0][0];

                    for (int g = 0; g < groups; ++g) {
                        const float4 av0 = pz_to_f4(*(const V4A *) (ak0 + kk));
                        const float4 av1 = pz_to_f4(*(const V4A *) (ak1 + kk));
                        const char * pw = pb - ((g + 1 == groups) ? group_bytes : 0);
                        float4 b4, b5, b6, b7;
                        asm volatile(
                            PZ_F32_ABT_ROW(x,  64,  80,  96, 112, 128, 144, 160, 176)
                            PZ_F32_ABT_ROW(y, 192, 208, 224, 240, 256, 272, 288, 304)
                            PZ_F32_ABT_ROW(z, 320, 336, 352, 368, 384, 400, 416, 432)
                            PZ_F32_ABT_ROW_W(448, 464, 480, 496, 512, 528, 544, 560)
                            : [c00] "+&w"(c00), [c01] "+&w"(c01), [c02] "+&w"(c02), [c03] "+&w"(c03),
                              [c04] "+&w"(c04), [c05] "+&w"(c05), [c06] "+&w"(c06), [c07] "+&w"(c07),
                              [c10] "+&w"(c10), [c11] "+&w"(c11), [c12] "+&w"(c12), [c13] "+&w"(c13),
                              [c14] "+&w"(c14), [c15] "+&w"(c15), [c16] "+&w"(c16), [c17] "+&w"(c17),
                              [b0] "+&w"(b0), [b1] "+&w"(b1), [b2] "+&w"(b2), [b3] "+&w"(b3),
                              [b4] "=&w"(b4), [b5] "=&w"(b5), [b6] "=&w"(b6), [b7] "=&w"(b7)
                            : [av0] "w"(av0), [av1] "w"(av1), [pb] "r"(pb), [pw] "r"(pw)
                            : "memory");
                        kk += 4;
                        pb += group_bytes;
                    }
                }
            }
            for (; kk < Kl; ++kk) {
                PZ_F32_ABT_KSTEP((const float4 *) L.b[kk], pz_to_f32(ak0[kk]), pz_to_f32(ak1[kk]));
            }
            __builtin_pz_sync_lv(2);
        }

        const bool store_vec = nb_valid == PM && (N & 3) == 0 &&
                               (((uintptr_t) (dplane + (long) m0 * N + n0)) & 15u) == 0u;
        if (store_vec) {
#define PZ_F32_ABT_STORE_ROW(NR, C0, C1, C2, C3, C4, C5, C6, C7) \
            do { \
                const int _nr = (NR); \
                if (_nr < ma) { \
                    float * _dp = dplane + (long) (m0 + _nr) * N + n0; \
                    *(float4 *) (_dp +  0) = (C0); \
                    *(float4 *) (_dp +  4) = (C1); \
                    *(float4 *) (_dp +  8) = (C2); \
                    *(float4 *) (_dp + 12) = (C3); \
                    *(float4 *) (_dp + 16) = (C4); \
                    *(float4 *) (_dp + 20) = (C5); \
                    *(float4 *) (_dp + 24) = (C6); \
                    *(float4 *) (_dp + 28) = (C7); \
                } \
            } while (0)
            PZ_F32_ABT_STORE_ROW(r0,     c00, c01, c02, c03, c04, c05, c06, c07);
            PZ_F32_ABT_STORE_ROW(r0 + 1, c10, c11, c12, c13, c14, c15, c16, c17);
#undef PZ_F32_ABT_STORE_ROW
        } else {
            // B stage is no longer needed after the K loop: reuse it to stage
            // the 2 rows before a scalar tail-shaped store.
            float * stage = &L.b[0][0] + tid * (TM * PM);
            float4 * st4 = (float4 *) stage;
            st4[ 0] = c00; st4[ 1] = c01; st4[ 2] = c02; st4[ 3] = c03;
            st4[ 4] = c04; st4[ 5] = c05; st4[ 6] = c06; st4[ 7] = c07;
            st4[ 8] = c10; st4[ 9] = c11; st4[10] = c12; st4[11] = c13;
            st4[12] = c14; st4[13] = c15; st4[14] = c16; st4[15] = c17;
            for (int i = 0; i < TM; ++i) {
                const int nr = r0 + i;
                if (nr >= ma) {
                    break;
                }
                const float * src = stage + i * PM;
                float * dp = dplane + (long) (m0 + nr) * N + n0;
                for (int n = 0; n < nb_valid; ++n) {
                    dp[n] = src[n];
                }
            }
        }
    } else {
        // Multiple 2x32 accumulator layers per thread, stored in LM between
        // K chunks; each packed B chunk is reused across all NA layers.
        for (int kc = 0; kc < nkchunks; ++kc) {
            int ki = kc + kstart;
            if (ki >= nkchunks) {
                ki -= nkchunks;
            }
            const int k0 = ki * KS;
            const int Kl = (K - k0 < KS) ? K - k0 : KS;

            __builtin_pz_sync_lv(2);
            pz_f32_abt_pack_b<TB, PM, TM, KS, NA>(L, b, K, k0, Kl, n0, nb_valid);
            __builtin_pz_sync_lv(2);

            for (int l = 0; l < NA; ++l) {
                const int mbase = m0 + l * PN;
                if (mbase >= M) {
                    break;
                }
                const int lnv = (M - mbase < PN) ? (M - mbase) : PN;
                const int r0s = (r0     < lnv) ? r0     : lnv - 1;
                const int r1s = (r0 + 1 < lnv) ? r0 + 1 : lnv - 1;
                const TA * ap0 = a + (long) (mbase + r0s) * K;
                const TA * ap1 = a + (long) (mbase + r1s) * K;

                float4 * cst = (float4 *) &L.c[l][tid][0][0];
                float4 c00, c01, c02, c03, c04, c05, c06, c07;
                float4 c10, c11, c12, c13, c14, c15, c16, c17;
                if (kc == 0) {
                    c00 = c01 = c02 = c03 = c04 = c05 = c06 = c07 = z4;
                    c10 = c11 = c12 = c13 = c14 = c15 = c16 = c17 = z4;
                } else {
                    c00 = cst[ 0]; c01 = cst[ 1]; c02 = cst[ 2]; c03 = cst[ 3];
                    c04 = cst[ 4]; c05 = cst[ 5]; c06 = cst[ 6]; c07 = cst[ 7];
                    c10 = cst[ 8]; c11 = cst[ 9]; c12 = cst[10]; c13 = cst[11];
                    c14 = cst[12]; c15 = cst[13]; c16 = cst[14]; c17 = cst[15];
                }

                const TA * ak0 = ap0 + k0;
                const TA * ak1 = ap1 + k0;
                int kk = 0;
                if ((((uintptr_t) ak0 | (uintptr_t) ak1) & a_align_mask) == 0u) {
                    const int groups = Kl / 4;
                    if (groups > 0) {
                        const float4 * bq = (const float4 *) &L.b[0][0];
                        float4 b0 = bq[0];
                        float4 b1 = bq[1];
                        float4 b2 = bq[2];
                        float4 b3 = bq[3];
                        const char * pb = (const char *) &L.b[0][0];

                        for (int g = 0; g < groups; ++g) {
                            const float4 av0 = pz_to_f4(*(const V4A *) (ak0 + kk));
                            const float4 av1 = pz_to_f4(*(const V4A *) (ak1 + kk));
                            const char * pw = pb - ((g + 1 == groups) ? group_bytes : 0);
                            float4 b4, b5, b6, b7;
                            asm volatile(
                                PZ_F32_ABT_ROW(x,  64,  80,  96, 112, 128, 144, 160, 176)
                                PZ_F32_ABT_ROW(y, 192, 208, 224, 240, 256, 272, 288, 304)
                                PZ_F32_ABT_ROW(z, 320, 336, 352, 368, 384, 400, 416, 432)
                                PZ_F32_ABT_ROW_W(448, 464, 480, 496, 512, 528, 544, 560)
                                : [c00] "+&w"(c00), [c01] "+&w"(c01), [c02] "+&w"(c02), [c03] "+&w"(c03),
                                  [c04] "+&w"(c04), [c05] "+&w"(c05), [c06] "+&w"(c06), [c07] "+&w"(c07),
                                  [c10] "+&w"(c10), [c11] "+&w"(c11), [c12] "+&w"(c12), [c13] "+&w"(c13),
                                  [c14] "+&w"(c14), [c15] "+&w"(c15), [c16] "+&w"(c16), [c17] "+&w"(c17),
                                  [b0] "+&w"(b0), [b1] "+&w"(b1), [b2] "+&w"(b2), [b3] "+&w"(b3),
                                  [b4] "=&w"(b4), [b5] "=&w"(b5), [b6] "=&w"(b6), [b7] "=&w"(b7)
                                : [av0] "w"(av0), [av1] "w"(av1), [pb] "r"(pb), [pw] "r"(pw)
                                : "memory");
                            kk += 4;
                            pb += group_bytes;
                        }
                    }
                }
                for (; kk < Kl; ++kk) {
                    PZ_F32_ABT_KSTEP((const float4 *) L.b[kk], pz_to_f32(ak0[kk]), pz_to_f32(ak1[kk]));
                }

                cst[ 0] = c00; cst[ 1] = c01; cst[ 2] = c02; cst[ 3] = c03;
                cst[ 4] = c04; cst[ 5] = c05; cst[ 6] = c06; cst[ 7] = c07;
                cst[ 8] = c10; cst[ 9] = c11; cst[10] = c12; cst[11] = c13;
                cst[12] = c14; cst[13] = c15; cst[14] = c16; cst[15] = c17;
            }

            __builtin_pz_sync_lv(2);
        }

        for (int l = 0; l < NA; ++l) {
            const int mbase = m0 + l * PN;
            if (mbase >= M) {
                break;
            }
            const int lnv = (M - mbase < PN) ? (M - mbase) : PN;
            const bool store_vec = nb_valid == PM && (N & 3) == 0 &&
                                   (((uintptr_t) (dplane + (long) mbase * N + n0)) & 15u) == 0u;
            for (int i = 0; i < TM; ++i) {
                const int rrel = r0 + i;
                if (rrel >= lnv) {
                    break;
                }
                float * dp = dplane + (long) (mbase + rrel) * N + n0;
                if (store_vec) {
                    const float4 * src4 = (const float4 *) &L.c[l][tid][i][0];
                    for (int j = 0; j < 8; ++j) {
                        *(float4 *) (dp + 4 * j) = src4[j];
                    }
                } else {
                    const float * src = &L.c[l][tid][i][0];
                    for (int n = 0; n < nb_valid; ++n) {
                        dp[n] = src[n];
                    }
                }
            }
        }
    }

#undef PZ_F32_ABT_KSTEP
#undef PZ_F32_ABT_ROW
#undef PZ_F32_ABT_ROW_W
}

// Run a single output plane with the compile-time config.
template <typename TA, typename TB, int PM, int PN, int TM, int KS, int NA, int CITY_MB, int CITY_NB>
__attribute__((always_inline))
static inline void pz_f32_run_plane_abt(const TB * b, const TA * a,
                                        float * dplane, int K, int M, int N)
{
    using Local = PzF32AbtLocal<PM, TM, KS, NA>;
    Local & L = *(Local *) pz_f32_align64(get_local_mem_addr());

    constexpr int TN = PN * NA;
    const int npids  = get_maxpid();
    const int pid    = get_pid();
    const int mtiles = (M + TN - 1) / TN; // A row tiles
    const int ntiles = (N + PM - 1) / PM; // B row tiles

    if (mtiles >= CITY_MB && ntiles >= CITY_NB) {
        const int  mbn     = (mtiles + CITY_MB - 1) / CITY_MB;
        const int  nbn     = (ntiles + CITY_NB - 1) / CITY_NB;
        const long nblk    = (long) mbn * nbn;
        const int  ncities = npids / 16;
        const int  city    = pid / 16;
        const int  lane    = pid % 16;
        const int  dm      = lane % CITY_MB;
        const int  dn      = lane / CITY_MB;

        for (long blk = city; blk < nblk; blk += ncities) {
            long q = blk;
            const int mb = (int) (q % mbn);
            const int nb = (int) (q / mbn);
            const int mt = mb * CITY_MB + dm;
            const int nt = nb * CITY_NB + dn;
            if (mt >= mtiles || nt >= ntiles) {
                continue;
            }
            pz_f32_abt_tile<TA, TB, PM, PN, TM, KS, NA, CITY_MB, CITY_NB>(
                L, b, a, dplane, K, M, N, mt, nt);
        }
    } else {
        const long items = (long) mtiles * ntiles;
        for (long item = pid; item < items; item += npids) {
            const int nt = (int) (item % ntiles);
            const int mt = (int) (item / ntiles);
            pz_f32_abt_tile<TA, TB, PM, PN, TM, KS, NA, CITY_MB, CITY_NB>(
                L, b, a, dplane, K, M, N, mt, nt);
        }
    }
}

// Resolve the A/B/D plane pointers for output plane p (p = o3 * d_ne_2 + o2),
// applying outer-dimension broadcast.
template <typename TA, typename TB>
static inline void pz_f32_abt_plane_ptrs(
    const TA * a, const TB * b, float * d,
    int p, int K, int M, int N,
    int a_ne_2, int a_ne_3, int b_ne_2, int b_ne_3,
    int d_ne_2, int d_ne_3,
    const TA ** ap, const TB ** bp, float ** dp)
{
    const int o3 = p / d_ne_2;
    const int o2 = p - o3 * d_ne_2;
    const int ia3 = (a_ne_3 == d_ne_3) ? o3 : (o3 / (d_ne_3 / a_ne_3));
    const int ib3 = (b_ne_3 == d_ne_3) ? o3 : (o3 / (d_ne_3 / b_ne_3));
    const int ia2 = (a_ne_2 == d_ne_2) ? o2 : (o2 / (d_ne_2 / a_ne_2));
    const int ib2 = (b_ne_2 == d_ne_2) ? o2 : (o2 / (d_ne_2 / b_ne_2));

    *ap = a + ((long) ia3 * a_ne_2 + ia2) * (long) M * K;
    *bp = b + ((long) ib3 * b_ne_2 + ib2) * (long) N * K;
    *dp = d + ((long) o3 * d_ne_2 + o2) * (long) M * N;
}

template <typename TA, typename TB, int PM, int PN, int TM, int KS, int NA, int CITY_MB, int CITY_NB>
__attribute__((always_inline))
static inline void pz_f32_run_A_BT_cfg(const TA * A, ulong a_off,
                                       const TB * B, ulong b_off,
                                       float * D, ulong d_off,
                                       int K, int M, int N,
                                       int a_ne_2, int a_ne_3,
                                       int b_ne_2, int b_ne_3)
{
    const TA    * a = (const TA *)    ((const char *) A + a_off);
    const TB    * b = (const TB *)    ((const char *) B + b_off);
    float       * d = (float *)       ((const char *) D + d_off);

    const int d_ne_2 = (a_ne_2 > b_ne_2) ? a_ne_2 : b_ne_2;
    const int d_ne_3 = (a_ne_3 > b_ne_3) ? a_ne_3 : b_ne_3;
    const long planes = (long) d_ne_2 * d_ne_3;

    if (planes == 1) {
        pz_f32_run_plane_abt<TA, TB, PM, PN, TM, KS, NA, CITY_MB, CITY_NB>(b, a, d, K, M, N);
        flush();
        return;
    }

    using Local = PzF32AbtLocal<PM, TM, KS, NA>;
    Local & L = *(Local *) pz_f32_align64(get_local_mem_addr());

    constexpr int TN = PN * NA;
    const int npids  = get_maxpid();
    const int pid    = get_pid();
    const int mtiles = (M + TN - 1) / TN; // A row tiles
    const int ntiles = (N + PM - 1) / PM; // B row tiles

    if (mtiles >= CITY_MB && ntiles >= CITY_NB) {
        const int  mbn     = (mtiles + CITY_MB - 1) / CITY_MB;
        const int  nbn     = (ntiles + CITY_NB - 1) / CITY_NB;
        const long nblk    = (long) mbn * nbn;
        const int  ncities = npids / 16;
        const int  city    = pid / 16;
        const int  lane    = pid % 16;
        const int  dm      = lane % CITY_MB;
        const int  dn      = lane / CITY_MB;
        const long total   = planes * nblk;

        // Priority at City granularity: outer plane dimensions (o2, o3) are
        // the fastest-varying index, so cities spread across planes first;
        // any remaining city parallelism goes to blocks inside a plane.
        for (long item = city; item < total; item += ncities) {
            const int  p   = (int) (item % planes);
            const long blk = item / planes;
            long q = blk;
            const int mb = (int) (q % mbn);
            const int nb = (int) (q / mbn);
            const int mt = mb * CITY_MB + dm;
            const int nt = nb * CITY_NB + dn;
            if (mt >= mtiles || nt >= ntiles) {
                continue;
            }
            const TA    * aplane;
            const TB    * bplane;
            float       * dplane;
            pz_f32_abt_plane_ptrs<TA, TB>(a, b, d, p, K, M, N,
                                  a_ne_2, a_ne_3, b_ne_2, b_ne_3,
                                  d_ne_2, d_ne_3, &aplane, &bplane, &dplane);
            pz_f32_abt_tile<TA, TB, PM, PN, TM, KS, NA, CITY_MB, CITY_NB>(
                L, bplane, aplane, dplane, K, M, N, mt, nt);
        }
    } else {
        const long per_plane = (long) mtiles * ntiles;
        const long total     = planes * per_plane;
        for (long item = pid; item < total; item += npids) {
            const int  p = (int) (item % planes);
            const long t = item / planes;
            const int  nt = (int) (t % ntiles);
            const int  mt = (int) (t / ntiles);
            const TA    * aplane;
            const TB    * bplane;
            float       * dplane;
            pz_f32_abt_plane_ptrs<TA, TB>(a, b, d, p, K, M, N,
                                  a_ne_2, a_ne_3, b_ne_2, b_ne_3,
                                  d_ne_2, d_ne_3, &aplane, &bplane, &dplane);
            pz_f32_abt_tile<TA, TB, PM, PN, TM, KS, NA, CITY_MB, CITY_NB>(
                L, bplane, aplane, dplane, K, M, N, mt, nt);
        }
    }

    flush();
}

// Kernel entry for D = A * B^T with automatic outer-dimension broadcast.
// Outermost runtime dispatch selects a compile-time parameter instantiation
// based on M, N, K.
template <typename TA, typename TB>
static inline void pz_f32_run_A_BT(const TA * A, ulong a_off,
                                   const TB * B, ulong b_off,
                                   float * D, ulong d_off,
                                   int K, int M, int N,
                                   int a_ne_2, int a_ne_3,
                                   int b_ne_2, int b_ne_3)
{
    static_assert(PzAbtTypeOk<TA>::value && PzAbtTypeOk<TB>::value,
                  "TA and TB must be float or half");
    // Estimated City-wave count for a config (packed tile PM = 32 fixed).
    auto waves = [](int M_, int N_, int TN, int CMB, int CNB) -> int {
        const int mtiles = (M_ + TN - 1) / TN;
        const int ntiles = (N_ + 31) / 32;
        if (mtiles < CMB || ntiles < CNB) {
            const long items = (long) mtiles * ntiles;
            return (int) ((items + 511) / 512);
        }
        const int mbn = (mtiles + CMB - 1) / CMB;
        const int nbn = (ntiles + CNB - 1) / CNB;
        const long nblk = (long) mbn * nbn;
        return (int) ((nblk + 31) / 32);
    };

    // Very small shapes are launch/occupancy bound; smallest tile is best.
    if (M < 256 || N < 256) {
        pz_f32_run_A_BT_cfg<TA, TB, 32, 16, 2, 128, 1, 2, 8>(
            A, a_off, B, b_off, D, d_off, K, M, N,
            a_ne_2, a_ne_3, b_ne_2, b_ne_3);
        return;
    }

    if (K >= 4096) {
        if (M >= 2048) {
            pz_f32_run_A_BT_cfg<TA, TB, 32, 16, 2, 64, 4, 2, 8>(
                A, a_off, B, b_off, D, d_off, K, M, N,
                a_ne_2, a_ne_3, b_ne_2, b_ne_3);
        } else {
            pz_f32_run_A_BT_cfg<TA, TB, 32, 16, 2, 128, 1, 4, 4>(
                A, a_off, B, b_off, D, d_off, K, M, N,
                a_ne_2, a_ne_3, b_ne_2, b_ne_3);
        }
        return;
    }

    if (K == 2048) {
        if (M >= 8192 || (N >= 2048 && M >= 2048)) {
            pz_f32_run_A_BT_cfg<TA, TB, 32, 16, 2, 64, 4, 2, 8>(
                A, a_off, B, b_off, D, d_off, K, M, N,
                a_ne_2, a_ne_3, b_ne_2, b_ne_3);
        } else if (M >= 4096) {
            pz_f32_run_A_BT_cfg<TA, TB, 32, 16, 2, 64, 2, 2, 8>(
                A, a_off, B, b_off, D, d_off, K, M, N,
                a_ne_2, a_ne_3, b_ne_2, b_ne_3);
        } else {
            pz_f32_run_A_BT_cfg<TA, TB, 32, 16, 2, 128, 1, 2, 8>(
                A, a_off, B, b_off, D, d_off, K, M, N,
                a_ne_2, a_ne_3, b_ne_2, b_ne_3);
        }
        return;
    }

    // General cost model over the three 2x8 instantiations:
    // A: NA=1 KS=128 TN=16 (cost factor 1.00)
    // C: NA=2 KS=64  TN=32 (cost factor 0.94)
    // E: NA=4 KS=64  TN=64 (cost factor 0.80)
    const long cost_a = (long) waves(M, N, 16, 2, 8) * 16 * 100;
    const long cost_c = (long) waves(M, N, 32, 2, 8) * 32 * 94;
    const long cost_e = (long) waves(M, N, 64, 2, 8) * 64 * 80;
    if (cost_e <= cost_a && cost_e <= cost_c) {
        pz_f32_run_A_BT_cfg<TA, TB, 32, 16, 2, 64, 4, 2, 8>(
            A, a_off, B, b_off, D, d_off, K, M, N,
            a_ne_2, a_ne_3, b_ne_2, b_ne_3);
    } else if (cost_c <= cost_a) {
        pz_f32_run_A_BT_cfg<TA, TB, 32, 16, 2, 64, 2, 2, 8>(
            A, a_off, B, b_off, D, d_off, K, M, N,
            a_ne_2, a_ne_3, b_ne_2, b_ne_3);
    } else {
        pz_f32_run_A_BT_cfg<TA, TB, 32, 16, 2, 128, 1, 2, 8>(
            A, a_off, B, b_off, D, d_off, K, M, N,
            a_ne_2, a_ne_3, b_ne_2, b_ne_3);
    }
}

#endif // __PZC_MUL_MAT_F32_H__
