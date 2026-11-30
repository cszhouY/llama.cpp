#pragma once

#include <pzc_builtin.h>

// linear work item id over the whole device
static inline long pz_gid(void) {
    return (long) get_pid() * get_maxtid() + get_tid();
}

// split a linear index over a 4d shape, row-major in ggml order
static inline void pz_unravel4(long idx, long ne0, long ne1, long ne2,
                               long * i0, long * i1, long * i2, long * i3) {
    *i0 = idx % ne0; idx /= ne0;
    *i1 = idx % ne1; idx /= ne1;
    *i2 = idx % ne2;
    *i3 = idx / ne2;
}
