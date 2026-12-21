// LogUp fractional-sumcheck GKR kernels. They mirror
// `openvm_stark_backend::prover::logup_zerocheck::fractional_sumcheck_gkr` step for step.
//
// A fraction is two ef4 values (p, q). A "row" of a GKR layer is four ef4 values
// (p0, q0, p1, q1): the child fractions 2r and 2r + 1 of tree level j + 1, which is exactly how
// a tree level is laid out in memory. Folding keeps the same four-wide row layout.

// parent[k] = child[2k] + child[2k + 1] in projective coordinates.
kernel void gkr_tree_level(device const ef4* child [[buffer(0)]],
                           device ef4* parent [[buffer(1)]],
                           constant uint& n_parent [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= n_parent) return;
    ef4 p1 = child[4 * gid];
    ef4 q1 = child[4 * gid + 1];
    ef4 p2 = child[4 * gid + 2];
    ef4 q2 = child[4 * gid + 3];
    parent[2 * gid] = ef_add(ef_mul(p1, q2), ef_mul(q1, p2));
    parent[2 * gid + 1] = ef_mul(q1, q2);
}

// One doubling step of evals_eq_hypercube: for b < half_len, out[b + half_len] = out[b] * x and
// out[b] = out[b] * (1 - x).
struct EqStep {
    ef4 x;
    uint half_len;
};

kernel void gkr_eq_step(device ef4* out [[buffer(0)]],
                        constant EqStep& prm [[buffer(1)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.half_len) return;
    ef4 lo = out[gid];
    out[gid + prm.half_len] = ef_mul(lo, prm.x);
    out[gid] = ef_mul(lo, ef_sub(ef_one(), prm.x));
}

struct RoundParams {
    ef4 lambda;
    ef4 r;
    uint half_len; // partials: number of y values (rows / 2); fold: number of output rows
};

// Per-threadgroup partial sums of the round polynomial at X = 1, 2, 3:
//   s(X) = sum_y eq(X, y) * (p0 q1 + p1 q0 + lambda q0 q1)(X, y)
// where every column is interpolated linearly in X between rows 2y and 2y + 1.
// partials[3 * group + i] holds the sum for X = i + 1.
kernel void gkr_round_partials(device const ef4* rows [[buffer(0)]],
                               device const ef4* eq [[buffer(1)]],
                               device ef4* partials [[buffer(2)]],
                               constant RoundParams& prm [[buffer(3)]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint tgid [[threadgroup_position_in_grid]],
                               uint tpg [[threads_per_threadgroup]],
                               uint ngroups [[threadgroups_per_grid]]) {
    threadgroup ef4 scratch[3 * 32];
    ef4 acc[3] = {ef4(0u), ef4(0u), ef4(0u)};
    ef4 lambda = prm.lambda;
    for (uint y = tgid * tpg + tid; y < prm.half_len; y += tpg * ngroups) {
        ef4 e0 = eq[2 * y];
        ef4 e1 = eq[2 * y + 1];
        ef4 de = ef_sub(e1, e0);
        ef4 t[4];
        ef4 d[4];
        for (uint c = 0; c < 4; c++) {
            ef4 a = rows[8 * y + c];
            ef4 b = rows[8 * y + 4 + c];
            t[c] = b;
            d[c] = ef_sub(b, a);
        }
        ef4 e = e1;
        for (uint x = 0; x < 3; x++) {
            if (x > 0) {
                e = ef_add(e, de);
                for (uint c = 0; c < 4; c++) t[c] = ef_add(t[c], d[c]);
            }
            ef4 p_prev = ef_add(ef_mul(t[0], t[3]), ef_mul(t[2], t[1]));
            ef4 q_prev = ef_mul(t[1], t[3]);
            acc[x] = ef_add(acc[x], ef_mul(e, ef_add(p_prev, ef_mul(lambda, q_prev))));
        }
    }
    // Reduce each of the three sums over the threadgroup.
    for (uint i = 0; i < 3; i++) {
        ef4 v = acc[i];
        for (ushort off = 16; off > 0; off >>= 1) {
            v = ef_add(v, simd_shuffle_down(v, off));
        }
        if ((tid & 31u) == 0) scratch[3 * (tid >> 5) + i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        for (uint i = 0; i < 3; i++) {
            ef4 total = ef4(0u);
            for (uint s = 0; s < (tpg >> 5); s++) total = ef_add(total, scratch[3 * s + i]);
            partials[3 * tgid + i] = total;
        }
    }
}

// Folds the lowest variable at r: dst[y] = src[2y] + (src[2y + 1] - src[2y]) * r, for the four
// row columns and for eq. half_len is the number of output rows.
kernel void gkr_fold(device const ef4* src_rows [[buffer(0)]],
                     device const ef4* src_eq [[buffer(1)]],
                     device ef4* dst_rows [[buffer(2)]],
                     device ef4* dst_eq [[buffer(3)]],
                     constant RoundParams& prm [[buffer(4)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.half_len) return;
    ef4 r = prm.r;
    for (uint c = 0; c < 4; c++) {
        ef4 a = src_rows[8 * gid + c];
        ef4 b = src_rows[8 * gid + 4 + c];
        dst_rows[4 * gid + c] = ef_add(a, ef_mul(ef_sub(b, a), r));
    }
    ef4 e0 = src_eq[2 * gid];
    ef4 e1 = src_eq[2 * gid + 1];
    dst_eq[gid] = ef_add(e0, ef_mul(ef_sub(e1, e0), r));
}
