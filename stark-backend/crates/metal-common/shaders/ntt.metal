// Batch forward NTT over BabyBear on row-major matrices, and the PLE eval-to-coeff map.
//
// Every root of unity comes from two host tables over g = BabyBear::two_adic_generator(27):
// tw_lo[i] = g^i for i < 2^14 and tw_hi[i] = g^(i * 2^14) for i < 2^13. The host checks that
// two_adic_generator(l) = g^(2^(27 - l)) for every l <= 27, so w_{2^l} below is exactly the root
// the CPU DFT uses, and the outputs are the CPU's field values bit for bit.
//
// The transform is a Stockham (self-sorting) radix-2^t decimation in time: natural order in,
// natural order out, no bit-reversal pass. Each pass does t stages inside threadgroup memory.

// g^e for e < 2^27.
inline uint g27_pow(device const uint* lo, device const uint* hi, uint e) {
    return bb_mul(lo[e & 0x3FFFu], hi[e >> 14]);
}

// w_{2^l}^e for e < 2^l <= 2^27.
inline uint root_pow(device const uint* lo, device const uint* hi, uint e, uint l) {
    return g27_pow(lo, hi, e << (27u - l));
}

struct NttParams {
    uint log_n;     // the transform has n = 2^log_n rows
    uint log_ns;    // a: stages done by earlier passes
    uint t;         // stages in this pass, 1..=13
    uint log_c;     // each threadgroup takes C = 2^log_c consecutive sub-transforms
    uint width;     // words per destination row (and per source row in mode 0)
    uint src_mode;  // 0: rows of `width` words; 1: first pass from a narrow coset source
    uint src_width; // mode 1: words per source row W; column x reads word x % W of coset x / W
    uint log_big;   // mode 1: log2(N), N = n * (width / W); coset r scales row j by w_N^(r * j)
};

// One pass of the batch NTT. Columns are independent transforms of length n.
//
// Before the pass the data holds, for every sub-sequence s of stride n / Ns (Ns = 2^a), its
// length-Ns DFT: row s * Ns + k is frequency k. The pass takes 2^t sub-sequences
// s + u * S (S = n / (Ns * 2^t)) at one frequency k0 and writes
//   row s * Ns * 2^t + k0 + Ns * m  =  sum_u w_{Ns 2^t}^(k0 u) * w_{2^t}^(u m) * in[(s + u S) Ns + k0].
//
// Grid: x = tiles of C consecutive (s, k0) pairs, y = column slices of `threads.x` columns.
// Threadgroup memory: C * 2^t * threads.x words.
kernel void ntt_pass(device const uint* src [[buffer(0)]],
                     device uint* dst [[buffer(1)]],
                     device const uint* tw_lo [[buffer(2)]],
                     device const uint* tw_hi [[buffer(3)]],
                     constant NttParams& p [[buffer(4)]],
                     threadgroup uint* tg [[threadgroup(0)]],
                     uint2 group [[threadgroup_position_in_grid]],
                     uint2 tid [[thread_position_in_threadgroup]],
                     uint2 tdim [[threads_per_threadgroup]]) {
    const uint bt = tdim.x;
    const uint x = group.y * bt + tid.x;
    const bool active = x < p.width;
    const uint big_t = 1u << p.t;
    const uint rows = big_t << p.log_c;
    const uint cmask = (1u << p.log_c) - 1u;
    const uint a = p.log_ns;
    const uint nsmask = (1u << a) - 1u;
    const uint j0base = group.x << p.log_c;
    const uint ustride = 1u << (p.log_n - p.t);
    const uint l = a + p.t;

    uint sx = x;
    uint coset = 0;
    if (p.src_mode == 1u) {
        coset = x / p.src_width;
        sx = x - coset * p.src_width;
    }

    for (uint r = tid.y; r < rows; r += tdim.y) {
        uint c = r & cmask;
        uint u = r >> p.log_c;
        uint j0 = j0base + c;
        uint row = j0 + u * ustride;
        uint v = 0u;
        if (active) {
            if (p.src_mode == 1u) {
                // a = 0 here: the input row is `row` itself.
                v = src[row * p.src_width + sx];
                if (coset != 0u && row != 0u) {
                    v = bb_mul(v, root_pow(tw_lo, tw_hi, coset * row, p.log_big));
                }
            } else {
                v = src[row * p.width + x];
                uint e = (j0 & nsmask) * u;
                if (e != 0u) {
                    v = bb_mul(v, root_pow(tw_lo, tw_hi, e, l));
                }
            }
        }
        uint pos = reverse_bits(u) >> (32u - p.t);
        tg[((c << p.t) + pos) * bt + tid.x] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Decimation in time on bit-reversed input: natural order out. Stages go two at a time in
    // registers (radix 4), so a pair of stages costs one threadgroup round trip and one barrier;
    // an odd last stage is radix 2.
    const uint half_rows = rows >> 1;
    const uint quarter_rows = rows >> 2;
    uint s = 0;
    for (; s + 1u < p.t; s += 2u) {
        const uint h = 1u << s;
        const uint hmask = h - 1u;
        const uint stride = h * bt;
        for (uint q = tid.y; q < quarter_rows; q += tdim.y) {
            uint c = q >> (p.t - 2u);
            uint qq = q & ((big_t >> 2) - 1u);
            uint j = qq & hmask;
            uint p0 = ((qq >> s) << (s + 2u)) | j;
            uint i0 = ((c << p.t) + p0) * bt + tid.x;
            uint e0 = tg[i0];
            uint e1 = tg[i0 + stride];
            uint e2 = tg[i0 + 2u * stride];
            uint e3 = tg[i0 + 3u * stride];
            // Stage s has twiddle w_{2h}^j for both pairs; stage s + 1 has w_{4h}^j and
            // w_{4h}^(j + h). With w_{2h}^j = g^(j 2^(26 - s)) and w_{4h}^j = g^(j 2^(25 - s)),
            // the indices j << (12 - s), j << (11 - s) and (j + h) << (11 - s) are below 2^13
            // for s <= 11, and the low 14 exponent bits are zero.
            uint f0;
            uint f1;
            uint u;
            uint v;
            if (s == 0u) {
                // j = 0: every twiddle but w_4^1 is 1.
                f0 = bb_add(e0, e1);
                f1 = bb_sub(e0, e1);
                u = bb_add(e2, e3);
                v = bb_mul(bb_sub(e2, e3), tw_hi[1u << 11]);
            } else {
                uint w1 = tw_hi[j << (12u - s)];
                uint w2 = tw_hi[j << (11u - s)];
                uint w3 = tw_hi[(j + h) << (11u - s)];
                uint b = bb_mul(e1, w1);
                uint d = bb_mul(e3, w1);
                f0 = bb_add(e0, b);
                f1 = bb_sub(e0, b);
                u = bb_mul(bb_add(e2, d), w2);
                v = bb_mul(bb_sub(e2, d), w3);
            }
            tg[i0] = bb_add(f0, u);
            tg[i0 + 2u * stride] = bb_sub(f0, u);
            tg[i0 + stride] = bb_add(f1, v);
            tg[i0 + 3u * stride] = bb_sub(f1, v);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (s < p.t) {
        const uint h = 1u << s;
        const uint qmask = (big_t >> 1) - 1u;
        for (uint q = tid.y; q < half_rows; q += tdim.y) {
            uint c = q >> (p.t - 1u);
            uint qq = q & qmask;
            uint j = qq & (h - 1u);
            uint p0 = ((qq >> s) << (s + 1u)) | j;
            uint i0 = ((c << p.t) + p0) * bt + tid.x;
            uint i1 = i0 + h * bt;
            // w_{2h}^j = g^(j * 2^(26 - s)); its low 14 exponent bits are zero for s <= 12.
            uint w = tw_hi[j << (12u - s)];
            uint xv = tg[i0];
            uint yv = bb_mul(tg[i1], w);
            tg[i0] = bb_add(xv, yv);
            tg[i1] = bb_sub(xv, yv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Write runs of consecutive destination rows: consecutive k0 first, then m.
    const uint lns = min(a, p.log_c);
    const uint kmask = (1u << lns) - 1u;
    for (uint r = tid.y; r < rows; r += tdim.y) {
        uint k = r & kmask;
        uint m = (r >> lns) & (big_t - 1u);
        uint sl = r >> (lns + p.t);
        uint c = (sl << lns) | k;
        uint j0 = j0base + c;
        uint row = ((j0 >> a) << l) + (j0 & nsmask) + (m << a);
        if (active) {
            dst[row * p.width + x] = tg[((c << p.t) + m) * bt + tid.x];
        }
    }
}

struct PleParams {
    uint height;    // rows of each column, a multiple of the chunk length
    uint width;     // columns
    uint log_chunk; // chunk length L = 2^log_chunk, at most 32
};

// Montgomery form of w^-j for j < 8, with w = two_adic_generator(4) = g^(2^23) (g as above), and
// of 1/16.
constant uint PLE16_WINV[8] = {0x0ffffffeu, 0x67e027cau, 0x02ec07f3u, 0x0a0e0325u,
                               0x5bc72af0u, 0x3209d9abu, 0x3a7ad672u, 0x18f91b80u};
constant uint PLE16_INV16 = 0x10000000u;

// The PLE map of one chunk of 16 values, in place: the inverse DFT over the 16th roots of unity
// (radix-2 decimation in time from bit-reversed order), then the subset-sum transform over the
// four index bits. 17 twiddle multiplications and 16 for the 1/16, against 256 for the matrix.
inline void ple16(thread uint* v) {
    uint a[16];
    for (uint i = 0; i < 16; i++) {
        a[i] = v[reverse_bits(i) >> 28];
    }
    for (uint len = 2; len <= 16; len <<= 1) {
        const uint half_len = len >> 1;
        const uint step = 16 / len;
        for (uint base = 0; base < 16; base += len) {
            for (uint j = 0; j < half_len; j++) {
                uint x = a[base + j];
                uint y = a[base + j + half_len];
                if (j != 0) y = bb_mul(y, PLE16_WINV[j * step]);
                a[base + j] = bb_add(x, y);
                a[base + j + half_len] = bb_sub(x, y);
            }
        }
    }
    for (uint i = 0; i < 16; i++) {
        a[i] = bb_mul(a[i], PLE16_INV16);
    }
    for (uint bit = 1; bit < 16; bit <<= 1) {
        for (uint i = 0; i < 16; i++) {
            if ((i & bit) != 0) a[i] = bb_add(a[i], a[i ^ bit]);
        }
    }
    for (uint i = 0; i < 16; i++) v[i] = a[i];
}

// Column-major `height x width` input to row-major output, applying the same L x L matrix
// (row-major, Montgomery form) to every chunk of L consecutive values of each column:
//   dst[(ch L + r) * width + col] = sum_k mat[r L + k] * src[col * height + ch L + k].
// One thread per (chunk, column). For L = 16 the matrix is the PLE map (what the host passes), and
// `ple16` computes it without reading `mat`.
kernel void ple_rows(device const uint* src [[buffer(0)]],
                     device uint* dst [[buffer(1)]],
                     constant uint* mat [[buffer(2)]],
                     constant PleParams& p [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
    uint chunk_len = 1u << p.log_chunk;
    uint chunks = p.height >> p.log_chunk;
    if (gid >= chunks * p.width) return;
    uint col = gid % p.width;
    uint ch = gid / p.width;
    uint in[32];
    device const uint* column = src + (ulong)col * p.height + (ulong)ch * chunk_len;
    for (uint k = 0; k < chunk_len; k++) in[k] = column[k];
    if (p.log_chunk == 4u) {
        ple16(in);
        for (uint r = 0; r < 16; r++) {
            dst[((ulong)ch * 16 + r) * p.width + col] = in[r];
        }
        return;
    }
    for (uint r = 0; r < chunk_len; r++) {
        uint acc = 0u;
        for (uint k = 0; k < chunk_len; k++) acc = bb_add(acc, bb_mul(mat[r * chunk_len + k], in[k]));
        dst[((ulong)ch * chunk_len + r) * p.width + col] = acc;
    }
}
