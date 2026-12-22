// WHIR opening kernels: the batched MLE conversion and the w_evals accumulation.
// Extension values are 4 Montgomery words (BabyBear's degree-4 binomial extension, ef4).

struct MleParams {
    uint height;     // rows of each column
    uint width;      // columns in this matrix
    uint log_chunk;  // chunk length L = 2^log_chunk, at most 32
    uint accumulate; // 1: add into dst; 0: overwrite dst
};

// dst (row-major ef4, `height` rows) (+)= sum_j mu[j] * (M applied to each L-chunk of column j),
// for a column-major base-field matrix `src`. M is L x L, row-major, Montgomery form.
// One thread per (chunk, extension lane): the map is linear and works lane by lane.
kernel void mle_chunks(device const uint* src [[buffer(0)]],
                       device uint* dst [[buffer(1)]],
                       device const uint* mu [[buffer(2)]],
                       constant uint* mat [[buffer(3)]],
                       constant MleParams& p [[buffer(4)]],
                       uint gid [[thread_position_in_grid]]) {
    uint chunk_len = 1u << p.log_chunk;
    uint chunks = p.height >> p.log_chunk;
    if (gid >= chunks * 4u) return;
    uint lane = gid & 3u;
    uint ch = gid >> 2;
    uint acc[32];
    for (uint k = 0; k < chunk_len; k++) acc[k] = 0u;
    for (uint j = 0; j < p.width; j++) {
        uint m = mu[j * 4u + lane];
        device const uint* column = src + (ulong)j * p.height + (ulong)ch * chunk_len;
        for (uint k = 0; k < chunk_len; k++) acc[k] = bb_add(acc[k], bb_mul(m, column[k]));
    }
    for (uint r = 0; r < chunk_len; r++) {
        uint v = 0u;
        for (uint k = 0; k < chunk_len; k++) v = bb_add(v, bb_mul(mat[r * chunk_len + k], acc[k]));
        ulong at = ((ulong)ch * chunk_len + r) * 4u + lane;
        dst[at] = p.accumulate != 0u ? bb_add(dst[at], v) : v;
    }
}

struct ZetaParams {
    uint height; // rows (ef4 values)
    uint lo;     // first bit of this pass
    uint bits;   // bits in this pass, 1..=5
};

// In place over ef4 rows: for each bit b in [lo, lo + bits), a[i | 2^b] += a[i] for i without bit
// b (Mle::coeffs_to_evals_inplace restricted to those bits). One thread per (group, lane).
kernel void zeta_pass(device uint* buf [[buffer(0)]],
                      constant ZetaParams& p [[buffer(1)]],
                      uint gid [[thread_position_in_grid]]) {
    uint groups = p.height >> p.bits;
    if (gid >= groups * 4u) return;
    uint lane = gid & 3u;
    uint i0 = gid >> 2;
    uint low = i0 & ((1u << p.lo) - 1u);
    uint base = low | ((i0 >> p.lo) << (p.lo + p.bits));
    uint n = 1u << p.bits;
    uint v[32];
    for (uint k = 0; k < n; k++) v[k] = buf[((base + (k << p.lo)) << 2) + lane];
    for (uint q = 0; q < p.bits; q++) {
        uint bit = 1u << q;
        for (uint k = 0; k < n; k++) {
            if ((k & bit) != 0u) v[k] = bb_add(v[k], v[k ^ bit]);
        }
    }
    for (uint k = 0; k < n; k++) buf[((base + (k << p.lo)) << 2) + lane] = v[k];
}

struct EqParams {
    uint dim;   // powers per point in zp
    uint off;   // first power used
    uint bits;  // table length 2^bits
    uint count; // points
};

// out[q * 2^bits + x] = prod_{j < bits} (bit j of x ? zp[q dim + off + j] : 1 - zp[q dim + off + j]).
kernel void eq_table(device const uint* zp [[buffer(0)]],
                     device uint* out [[buffer(1)]],
                     constant EqParams& p [[buffer(2)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid >= (p.count << p.bits)) return;
    uint q = gid >> p.bits;
    uint x = gid & ((1u << p.bits) - 1u);
    device const uint* z = zp + q * p.dim + p.off;
    uint acc = BB_ONE;
    for (uint j = 0; j < p.bits; j++) {
        uint zj = z[j];
        acc = bb_mul(acc, ((x >> j) & 1u) != 0u ? zj : bb_sub(BB_ONE, zj));
    }
    out[gid] = acc;
}

struct WAccParams {
    uint lo_bits; // L: index = a + 2^L * b
    uint hi_bits; // H
    uint count;   // base-field points Q
};

constant uint WT = 32;  // tile side
// Points per step: 16 keeps the static threadgroup memory at 10 KiB (16 x 32 ef4 + 16 x 32 uint).
// Shader validation reserves about as much again, which 32 points would push past 32 KiB.
constant uint WQ = 16;

// out[a + 2^L b] = w[a + 2^L b] + lo0[a] * hi0[b] + sum_q gamma[q] * elo[q][a] * ehi[q][b],
// with ef4 w, lo0, hi0, gamma and base-field elo, ehi. 256 threads per 32 x 32 tile.
kernel void w_accumulate(device const ef4* w [[buffer(0)]],
                         device ef4* out [[buffer(1)]],
                         device const ef4* lo0 [[buffer(2)]],
                         device const ef4* hi0 [[buffer(3)]],
                         device const ef4* gamma [[buffer(4)]],
                         device const uint* elo [[buffer(5)]],
                         device const uint* ehi [[buffer(6)]],
                         constant WAccParams& p [[buffer(7)]],
                         uint2 group [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]]) {
    threadgroup ef4 as[WQ * WT];
    threadgroup uint hs[WQ * WT];
    uint ta = tid & 31u;
    uint tb = tid >> 5;  // 0..7: four b values each
    uint a0 = group.x * WT;
    uint b0 = group.y * WT;
    uint n_lo = 1u << p.lo_bits;
    uint n_hi = 1u << p.hi_bits;
    ef4 acc[4] = {ef4(0u), ef4(0u), ef4(0u), ef4(0u)};
    for (uint q0 = 0; q0 < p.count; q0 += WQ) {
        for (uint e = tid; e < WQ * WT; e += 256u) {
            uint qq = e / WT;
            uint col = e % WT;
            uint q = q0 + qq;
            ef4 av = ef4(0u);
            uint hv = 0u;
            if (q < p.count) {
                uint lo = elo[q * n_lo + a0 + col];
                ef4 g = gamma[q];
                av = ef4(bb_mul(g.x, lo), bb_mul(g.y, lo), bb_mul(g.z, lo), bb_mul(g.w, lo));
                hv = ehi[q * n_hi + b0 + col];
            }
            as[e] = av;
            hs[e] = hv;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint qq = 0; qq < WQ; qq++) {
            ef4 av = as[qq * WT + ta];
            for (uint i = 0; i < 4u; i++) {
                uint h = hs[qq * WT + tb * 4u + i];
                acc[i] = ef_add(acc[i], ef4(bb_mul(av.x, h), bb_mul(av.y, h), bb_mul(av.z, h), bb_mul(av.w, h)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    uint a = a0 + ta;
    ef4 l0 = lo0[a];
    for (uint i = 0; i < 4u; i++) {
        uint b = b0 + tb * 4u + i;
        uint at = a + (b << p.lo_bits);
        out[at] = ef_add(ef_add(w[at], ef_mul(l0, hi0[b])), acc[i]);
    }
}

// ---- Coefficient/moment form --------------------------------------------------------------------
//
// WHIR's sumcheck keeps `f` as multilinear coefficients `c` and `w` as moments
// `m[T] = sum_{x superset of T} w(x)`, so that sum_x f(x) w(x) = sum_T c[T] m[T]. With the lowest
// variable folded first, a pair (c0, c1) = c[2y], c[2y + 1] and (m0, m1) = m[2y], m[2y + 1] gives,
// at X = 1 and X = 2:
//   f_1 = c0 + c1,       w moment m1,
//   f_2 = c0 + 2 c1,     w moment 3 m1 - m0,
// and the fold at alpha is c0 + alpha c1 and (1 - alpha) m0 + (2 alpha - 1) m1.

// Per-threadgroup partial sums of the round polynomial at X = 1, 2 over y < half_len:
// partials[2 * group + i] holds the sum for X = i + 1.
kernel void whir_cm_partials(device const ef4* f [[buffer(0)]],
                             device const ef4* m [[buffer(1)]],
                             device ef4* partials [[buffer(2)]],
                             constant uint& half_len [[buffer(3)]],
                             uint tid [[thread_index_in_threadgroup]],
                             uint tgid [[threadgroup_position_in_grid]],
                             uint tpg [[threads_per_threadgroup]],
                             uint ngroups [[threadgroups_per_grid]]) {
    threadgroup ef4 scratch[2 * 32];
    ef4 acc1 = ef4(0u);
    ef4 acc2 = ef4(0u);
    for (uint y = tgid * tpg + tid; y < half_len; y += tpg * ngroups) {
        ef4 c0 = f[2 * y];
        ef4 c1 = f[2 * y + 1];
        ef4 m0 = m[2 * y];
        ef4 m1 = m[2 * y + 1];
        ef4 f1 = ef_add(c0, c1);
        ef4 f2 = ef_add(f1, c1);
        ef4 m2 = ef_sub(ef_add(ef_add(m1, m1), m1), m0);
        acc1 = ef_add(acc1, ef_mul(f1, m1));
        acc2 = ef_add(acc2, ef_mul(f2, m2));
    }
    for (ushort off = 16; off > 0; off >>= 1) {
        acc1 = ef_add(acc1, simd_shuffle_down(acc1, off));
        acc2 = ef_add(acc2, simd_shuffle_down(acc2, off));
    }
    if ((tid & 31u) == 0) {
        scratch[2 * (tid >> 5)] = acc1;
        scratch[2 * (tid >> 5) + 1] = acc2;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        ef4 t1 = ef4(0u);
        ef4 t2 = ef4(0u);
        for (uint s = 0; s < (tpg >> 5); s++) {
            t1 = ef_add(t1, scratch[2 * s]);
            t2 = ef_add(t2, scratch[2 * s + 1]);
        }
        partials[2 * tgid] = t1;
        partials[2 * tgid + 1] = t2;
    }
}

struct CmFoldParams {
    ef4 alpha;
    ef4 beta0;  // 1 - alpha
    ef4 beta1;  // 2 alpha - 1
    uint half_len; // output values
};

// f_out[y] = f[2y] + alpha f[2y + 1]; m_out[y] = beta0 m[2y] + beta1 m[2y + 1].
kernel void whir_cm_fold(device const ef4* f [[buffer(0)]],
                         device const ef4* m [[buffer(1)]],
                         device ef4* f_out [[buffer(2)]],
                         device ef4* m_out [[buffer(3)]],
                         constant CmFoldParams& p [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= p.half_len) return;
    f_out[gid] = ef_add(f[2 * gid], ef_mul(p.alpha, f[2 * gid + 1]));
    m_out[gid] = ef_add(ef_mul(p.beta0, m[2 * gid]), ef_mul(p.beta1, m[2 * gid + 1]));
}

// out[q * 2^bits + x] = prod_{j < bits, bit j of x} zp[q dim + off + j]: powers of a point whose
// 2^j-th powers are in zp.
kernel void whir_pow_table(device const uint* zp [[buffer(0)]],
                           device uint* out [[buffer(1)]],
                           constant EqParams& p [[buffer(2)]],
                           uint gid [[thread_position_in_grid]]) {
    if (gid >= (p.count << p.bits)) return;
    uint q = gid >> p.bits;
    uint x = gid & ((1u << p.bits) - 1u);
    device const uint* z = zp + q * p.dim + p.off;
    uint acc = BB_ONE;
    for (uint j = 0; j < p.bits; j++) {
        if (((x >> j) & 1u) != 0u) acc = bb_mul(acc, z[j]);
    }
    out[gid] = acc;
}

// One doubling step of evals_eq_hypercube: for b < half_len, out[b + half_len] = out[b] * x and
// out[b] = out[b] * (1 - x).
struct WhirEqStep {
    ef4 x;
    uint half_len;
};

kernel void whir_eq_step(device ef4* out [[buffer(0)]],
                         constant WhirEqStep& prm [[buffer(1)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.half_len) return;
    ef4 lo = out[gid];
    out[gid + prm.half_len] = ef_mul(lo, prm.x);
    out[gid] = ef_mul(lo, ef_sub(ef_one(), prm.x));
}
