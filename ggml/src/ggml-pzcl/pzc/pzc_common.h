#pragma once

#include <pzc_builtin.h>

#if !defined(__PZC_KERNEL__)
typedef unsigned short half;
struct half2  { half x, y; };
struct half4  { half x, y, z, w; };
struct half8  { half s0, s1, s2, s3, s4, s5, s6, s7; };
#else  // real kernel compilation expands the vector types below
typedef half half2 __attribute__((ext_vector_type(2)));   // 4 bytes,  2 halfs
typedef half half4 __attribute__((ext_vector_type(4)));   // 8 bytes,  4 halfs
typedef half half8 __attribute__((ext_vector_type(8)));   // 16 bytes, 8 halfs
#endif

// convert 4 half lanes <-> 4 float lanes
#define pz_h2f4(v) __builtin_convertvector((v), float4)
#define pz_f2h4(v) __builtin_convertvector((v), half4)

// widen 4 lanes / 1 element to float (passthrough for float)
static inline float4 pz_to_f4(float4 v) { return v; }
static inline float4 pz_to_f4(half4  v) { return pz_h2f4(v); }
static inline float  pz_to_f32(float v) { return v; }
static inline float  pz_to_f32(half  v) { return (float) v; }

static inline int pz_al8(const void * p) {
    return (((uintptr_t) p) & 7u) == 0u;
}

static inline int pz_al16(const void * p) {
    return (((uintptr_t) p) & 15u) == 0u;
}

// linear work item id over the whole device
static inline long pz_gid(void) {
    return (long) get_pid() * get_maxtid() + get_tid();
}

// total work items of a full-device launch
static inline long pz_nthreads(void) {
    return (long) get_maxpid() * get_maxtid();
}

// split a linear index over a 4d shape, row-major in ggml order
static inline void pz_unravel4(long idx, long ne0, long ne1, long ne2,
                               long * i0, long * i1, long * i2, long * i3) {
    *i0 = idx % ne0; idx /= ne0;
    *i1 = idx % ne1; idx /= ne1;
    *i2 = idx % ne2;
    *i3 = idx / ne2;
}
