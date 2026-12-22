// LogUp fractional-sumcheck GKR kernels. They mirror
// `openvm_stark_backend::prover::logup_zerocheck::fractional_sumcheck_gkr` step for step.
//
// A fraction is two ef4 values (p, q). A "row" of a GKR layer is four ef4 values
// (p0, q0, p1, q1): the child fractions 2r and 2r + 1 of tree level j + 1, which is exactly how
// a tree level is laid out in memory. Folding keeps the same four-wide row layout.
//
// The round polynomial of round k is s(X) = E * eq(xi_k, X) * t(X), where E is a constant of the
// earlier rounds and t(X) = sum_y w(y) * (P0 q1 + p1 q0)(X, y) has degree 2, with
// P0 = p0 + lambda * q0 and w(y) = eq(xi_{>k}, y). The kernels return t(1) and the X^2
// coefficient of t; the host derives s(1), s(2), s(3). From the first fold on, column 0 of a row
// holds P0 instead of p0. w(y) is the product of two small tables: the low `lo_log` bits of y
// index `eq_lo`, the other bits `eq_hi`. One threadgroup covers one value of the high bits.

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

// lambda and rho come with their ef_wrap, computed on the host.
struct GkrParams {
    ef4 lambda;
    ef4 lambda_w;
    ef4 rho;
    ef4 rho_w;
    uint lo_log; // log2 of the eq_lo table size of the round evaluated by this kernel
    uint first;  // gkr_fold_round: column 0 of the source is p0 and becomes P0 (else it is P0)
    uint pad0;
    uint pad1;
};

// Adds w(y) * (the two terms of t at X = 1 and at infinity) of one y to the accumulators. `u0` and
// `u1` are the rows 2y and 2y + 1, column 0 holding P0.
inline void gkr_terms(thread const ef4* u0, thread const ef4* u1, ef4 w,
                      thread ef4& acc1, thread ef4& acc_inf) {
    ef4 ww = ef_wrap(w);
    ef4 t1 = ef_add(ef_mul(u1[0], u1[3]), ef_mul(u1[2], u1[1]));
    ef4 t_inf = ef_add(ef_mul(ef_sub(u1[0], u0[0]), ef_sub(u1[3], u0[3])),
                       ef_mul(ef_sub(u1[2], u0[2]), ef_sub(u1[1], u0[1])));
    acc1 = ef_add(acc1, ef_mul_wrap(t1, w, ww));
    acc_inf = ef_add(acc_inf, ef_mul_wrap(t_inf, w, ww));
}

// Sums acc1 and acc_inf over the threadgroup, multiplies by eq_hi[group] and stores them at
// partials[2 * group] and partials[2 * group + 1]. `scratch` needs 2 * 32 slots.
inline void gkr_store_partials(ef4 acc1, ef4 acc_inf, threadgroup ef4* scratch,
                               device const ef4* eq_hi, device ef4* partials,
                               uint tid, uint tgid, uint tpg) {
    for (uint i = 0; i < 2; i++) {
        ef4 v = i == 0 ? acc1 : acc_inf;
        for (ushort off = 16; off > 0; off >>= 1) {
            v = ef_add(v, simd_shuffle_down(v, off));
        }
        if ((tid & 31u) == 0) scratch[2 * (tid >> 5) + i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        ef4 h = eq_hi[tgid];
        for (uint i = 0; i < 2; i++) {
            ef4 total = ef4(0u);
            for (uint s = 0; s < (tpg >> 5); s++) total = ef_add(total, scratch[2 * s + i]);
            partials[2 * tgid + i] = ef_mul(total, h);
        }
    }
}

// The first round of a layer, on rows as the tree stores them (column 0 is p0): row pairs
// (2y, 2y + 1), y = (tgid << lo_log) + yl.
kernel void gkr_round0(device const ef4* rows [[buffer(0)]],
                       device const ef4* eq_lo [[buffer(1)]],
                       device const ef4* eq_hi [[buffer(2)]],
                       device ef4* partials [[buffer(3)]],
                       constant GkrParams& prm [[buffer(4)]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint tgid [[threadgroup_position_in_grid]],
                       uint tpg [[threads_per_threadgroup]]) {
    threadgroup ef4 scratch[2 * 32];
    ef4 acc1 = ef4(0u);
    ef4 acc_inf = ef4(0u);
    uint lo_len = 1u << prm.lo_log;
    uint base = tgid << prm.lo_log;
    for (uint yl = tid; yl < lo_len; yl += tpg) {
        uint y = base + yl;
        ef4 u0[4];
        ef4 u1[4];
        for (uint c = 0; c < 4; c++) {
            u0[c] = rows[8 * y + c];
            u1[c] = rows[8 * y + 4 + c];
        }
        u0[0] = ef_add(u0[0], ef_mul_wrap(u0[1], prm.lambda, prm.lambda_w));
        u1[0] = ef_add(u1[0], ef_mul_wrap(u1[1], prm.lambda, prm.lambda_w));
        gkr_terms(u0, u1, eq_lo[yl], acc1, acc_inf);
    }
    gkr_store_partials(acc1, acc_inf, scratch, eq_hi, partials, tid, tgid, tpg);
}

// Folds the lowest variable of a row pair at rho: out = src0 + (src1 - src0) * rho, column by
// column, and with `first` turns column 0 into P0.
inline void gkr_fold_row(device const ef4* src, thread ef4* out, constant GkrParams& prm) {
    for (uint c = 0; c < 4; c++) {
        ef4 a = src[c];
        ef4 b = src[4 + c];
        out[c] = ef_add(a, ef_mul_wrap(ef_sub(b, a), prm.rho, prm.rho_w));
    }
    if (prm.first != 0) {
        out[0] = ef_add(out[0], ef_mul_wrap(out[1], prm.lambda, prm.lambda_w));
    }
}

// Folds a layer's rows at rho into dst (row y' of dst from rows 2y', 2y' + 1 of src), and
// evaluates the next round on the folded rows. Each thread folds the four source rows of one
// y' = (tgid << lo_log) + yl of that round, writes the two folded rows, and adds their terms.
kernel void gkr_fold_round(device const ef4* src [[buffer(0)]],
                           device ef4* dst [[buffer(1)]],
                           device const ef4* eq_lo [[buffer(2)]],
                           device const ef4* eq_hi [[buffer(3)]],
                           device ef4* partials [[buffer(4)]],
                           constant GkrParams& prm [[buffer(5)]],
                           uint tid [[thread_index_in_threadgroup]],
                           uint tgid [[threadgroup_position_in_grid]],
                           uint tpg [[threads_per_threadgroup]]) {
    threadgroup ef4 scratch[2 * 32];
    ef4 acc1 = ef4(0u);
    ef4 acc_inf = ef4(0u);
    uint lo_len = 1u << prm.lo_log;
    uint base = tgid << prm.lo_log;
    for (uint yl = tid; yl < lo_len; yl += tpg) {
        uint y = base + yl;
        ef4 u0[4];
        ef4 u1[4];
        gkr_fold_row(src + 16 * y, u0, prm);
        gkr_fold_row(src + 16 * y + 8, u1, prm);
        for (uint c = 0; c < 4; c++) {
            dst[8 * y + c] = u0[c];
            dst[8 * y + 4 + c] = u1[c];
        }
        gkr_terms(u0, u1, eq_lo[yl], acc1, acc_inf);
    }
    gkr_store_partials(acc1, acc_inf, scratch, eq_hi, partials, tid, tgid, tpg);
}
