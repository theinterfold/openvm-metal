// The LogUp GKR input layer, as `openvm_cpu_backend::logup_zerocheck::prove_zerocheck_and_logup`
// builds it: one fraction (p, q) per (trace row, interaction), at the interaction's slice of the
// input. The host compiles each interaction to sums of `c`, `c x_a` and `c x_a x_b` over the
// row's cells; field arithmetic is exact, so the values equal the CPU's.
//
// Tables are flat uint words (Montgomery form):
// - interaction i, 12 words at 12 i: q0 (4 words: alpha + beta^len (bus + 1) + the constant
//   message terms), p0 (the constant count term), dst (fraction index of row 0), numer_start,
//   numer_count, denom_start, denom_count, 2 unused;
// - count term t, 3 words at 3 t: c, a, b;
// - denominator term t, 6 words at 6 t: c (4 words), a, b.
// b is LOGUP_NONE for a linear term.

constant uint LOGUP_NONE = 0xFFFFFFFFu;

struct LogupParams {
    uint height;
    uint width;
    uint count;
};

// Grid: x = trace row, y = interaction. Threadgroups are 32 rows by 8 interactions, so a SIMD
// group runs one interaction (uniform loops) on 32 consecutive rows (adjacent output fractions).
kernel void logup_input(device const uint* trace [[buffer(0)]],
                        device ef4* dst [[buffer(1)]],
                        device const uint* ints [[buffer(2)]],
                        device const uint* numer [[buffer(3)]],
                        device const uint* denom [[buffer(4)]],
                        constant LogupParams& prm [[buffer(5)]],
                        uint2 gid [[thread_position_in_grid]]) {
    uint r = gid.x;
    uint i = gid.y;
    if (r >= prm.height || i >= prm.count) return;
    device const uint* row = trace + r * prm.width;
    device const uint* it = ints + 12 * i;

    uint p = it[4];
    uint n_start = it[6];
    uint n_count = it[7];
    for (uint t = 0; t < n_count; t++) {
        device const uint* term = numer + 3 * (n_start + t);
        uint m = row[term[1]];
        if (term[2] != LOGUP_NONE) m = bb_mul(m, row[term[2]]);
        p = bb_add(p, bb_mul(term[0], m));
    }

    ef4 q = ef4(it[0], it[1], it[2], it[3]);
    uint d_start = it[8];
    uint d_count = it[9];
    for (uint t = 0; t < d_count; t++) {
        device const uint* term = denom + 6 * (d_start + t);
        uint m = row[term[4]];
        if (term[5] != LOGUP_NONE) m = bb_mul(m, row[term[5]]);
        q = ef_add(q, ef4(bb_mul(term[0], m), bb_mul(term[1], m), bb_mul(term[2], m),
                          bb_mul(term[3], m)));
    }

    uint o = it[5] + r;
    dst[2 * o] = ef4(p, 0u, 0u, 0u);
    dst[2 * o + 1] = q;
}

struct LogupPadParams {
    ef4 alpha;
    uint start;
    uint count;
};

// Fractions no interaction covers: (0, alpha).
kernel void logup_pad(device ef4* dst [[buffer(0)]],
                      constant LogupPadParams& prm [[buffer(1)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.count) return;
    uint o = prm.start + gid;
    dst[2 * o] = ef4(0u);
    dst[2 * o + 1] = prm.alpha;
}
