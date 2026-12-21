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

    // Radix-2 decimation in time on bit-reversed input: natural order out.
    const uint half_rows = rows >> 1;
    const uint qmask = (big_t >> 1) - 1u;
    for (uint s = 0; s < p.t; s++) {
        uint h = 1u << s;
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

// Column-major `height x width` input to row-major output, applying the same L x L matrix
// (row-major, Montgomery form) to every chunk of L consecutive values of each column:
//   dst[(ch L + r) * width + col] = sum_k mat[r L + k] * src[col * height + ch L + k].
// One thread per (chunk, column).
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
    for (uint r = 0; r < chunk_len; r++) {
        uint acc = 0u;
        for (uint k = 0; k < chunk_len; k++) acc = bb_add(acc, bb_mul(mat[r * chunk_len + k], in[k]));
        dst[((ulong)ch * chunk_len + r) * p.width + col] = acc;
    }
}
