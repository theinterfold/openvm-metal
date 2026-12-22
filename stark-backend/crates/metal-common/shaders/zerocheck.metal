// Zerocheck and LogUp batch-constraint kernels. They compute the values of the row-major CPU
// prover (`openvm_cpu_backend::logup_zerocheck`), bit for bit.
//
// Folded trace data is column-major: ef4 m[col * num_x + x], one block per trace.

struct ZcPleParams {
    uint h_mask;  // trace height - 1 (a power of two minus one)
    uint width;   // columns of the trace matrix
    uint num_x;   // blocks = lifted height / 2^log_l
    uint rot;     // 1 for the rotated view
    uint log_l;   // l_skip
};

// PLE fold at r_0: out[col * num_x + x] = sum_z w[z] * trace[((x << log_l) + z + rot) mod h][col].
// w holds the barycentric weights (with the scaling factor), 4 words each.
// A threadgroup is 32 columns by 8 block rows and handles a 32 x 32 tile: the trace is read along
// columns (adjacent words), and the tile goes through threadgroup memory so that the writes run
// along x (adjacent ef4 values).
kernel void zc_fold_ple(device const uint* trace [[buffer(0)]],
                        device ef4* out [[buffer(1)]],
                        constant ef4* w [[buffer(2)]],
                        constant ZcPleParams& prm [[buffer(3)]],
                        uint2 tg [[threadgroup_position_in_grid]],
                        uint2 t [[thread_position_in_threadgroup]]) {
    threadgroup ef4 tile[32 * 33];
    uint c0 = tg.x * 32;
    uint x0 = tg.y * 32;
    uint col = c0 + t.x;
    uint l = 1u << prm.log_l;
    for (uint s = 0; s < 4; s++) {
        uint xl = t.y + 8 * s;
        uint x = x0 + xl;
        ef4 acc = ef4(0u);
        if (col < prm.width && x < prm.num_x) {
            for (uint z = 0; z < l; z++) {
                uint r = ((x << prm.log_l) + z + prm.rot) & prm.h_mask;
                uint v = trace[r * prm.width + col];
                ef4 wz = w[z];
                acc = ef_add(acc, ef4(bb_mul(wz.x, v), bb_mul(wz.y, v), bb_mul(wz.z, v),
                                      bb_mul(wz.w, v)));
            }
        }
        tile[xl * 33 + t.x] = acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint x = x0 + t.x;
    for (uint s = 0; s < 4; s++) {
        uint cl = t.y + 8 * s;
        uint c = c0 + cl;
        if (c < prm.width && x < prm.num_x) {
            out[c * prm.num_x + x] = tile[t.x * 33 + cl];
        }
    }
}

struct ZcFoldParams {
    ef4 r;
    uint log_half;  // log2 of the output height
    uint total;     // columns * output height
};

// MLE fold of one trace's columns at r: dst[col * half + y] = a + (b - a) * r with a, b the rows
// 2y and 2y + 1 of the column.
kernel void zc_fold_mle(device const ef4* src [[buffer(0)]],
                        device ef4* dst [[buffer(1)]],
                        constant ZcFoldParams& prm [[buffer(2)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.total) return;
    uint col = gid >> prm.log_half;
    uint y = gid & ((1u << prm.log_half) - 1u);
    uint base = (col << (prm.log_half + 1)) + 2 * y;
    ef4 a = src[base];
    ef4 b = src[base + 1];
    dst[gid] = ef_add(a, ef_mul(ef_sub(b, a), prm.r));
}

// ---- MLE-round evaluation: the tape interpreter ------------------------------------------------
//
// One thread per point y of the round (strided). For X = 1..=n_x the inputs are the folded rows
// `row0 + (X - 1) (row1 - row0)` (by additions), the tape (`Tape::gpu_ops`) runs over the
// registers, and every accumulation adds `sum_j w_j reg_j` to the sum of its kind (0 zerocheck, 1
// numerator, 2 denominator). The sums times eq[y] are reduced over the threadgroup; the host adds
// the partials of all groups and the constant terms.
//
// Registers: the inputs, then the constants (ef4 with the base value in the first word), then
// temporaries; as in `Tape`. Ops are four words each (see `Tape::gpu_ops`).

constant uint ZC_SEL_FLAG = 0x80000000u;
constant uint ZC_MAX_X = 6;
constant uint ZC_MAX_SG = 8;

struct ZcEvalParams {
    ef4 first;     // selector values: is_first is `first` in row 0 only,
    ef4 last;      // is_last is `last` in the last row only, is_transition is 1 - is_last
    uint num_y;
    uint num_x;    // rows per column of the matrix, 2 * num_y
    uint n_ops;
    uint n_in;
    uint n_const;
    uint n_x;
    uint w_off0;   // first weight group of each sum
    uint w_off1;
    uint w_off2;
    uint pad0;
    uint pad1;
    uint pad2;
};

inline ef4 zc_scale(ef4 a, uint c) {
    return ef4(bb_mul(a.x, c), bb_mul(a.y, c), bb_mul(a.z, c), bb_mul(a.w, c));
}

inline void zc_eval_body(thread ef4* regs, thread ef4* diff,
                         device const ef4* mat, device const ef4* eq,
                         constant uint4* ops, device const uint* inputs,
                         device const uint* consts, device const ef4* weights,
                         device ef4* partials, constant ZcEvalParams& prm,
                         threadgroup ef4* scratch, uint tid, uint tgid, uint tpg, uint ngroups) {
    uint n_in = prm.n_in;
    uint cbase = n_in;
    uint tbase = n_in + prm.n_const;
    uint n_x = prm.n_x;
    for (uint c = 0; c < prm.n_const; c++) regs[cbase + c] = ef4(consts[c], 0u, 0u, 0u);
    ef4 acc[ZC_MAX_X * 3];
    for (uint i = 0; i < n_x * 3; i++) acc[i] = ef4(0u);
    ef4 zero = ef4(0u);
    ef4 one = ef_one();

    for (uint y = tgid * tpg + tid; y < prm.num_y; y += tpg * ngroups) {
        ef4 e = eq[y];
        for (uint i = 0; i < n_in; i++) {
            uint src = inputs[i];
            ef4 a;
            ef4 b;
            if ((src & ZC_SEL_FLAG) != 0u) {
                uint s = src & 0xffu;
                bool last_pair = (y + 1u == prm.num_y);
                if (s == 0u) {
                    a = (y == 0u) ? prm.first : zero;
                    b = zero;
                } else if (s == 1u) {
                    a = one;
                    b = last_pair ? ef_sub(one, prm.last) : one;
                } else {
                    a = zero;
                    b = last_pair ? prm.last : zero;
                }
            } else {
                uint base = src * prm.num_x + 2u * y;
                a = mat[base];
                b = mat[base + 1u];
            }
            regs[i] = b;
            diff[i] = ef_sub(b, a);
        }
        for (uint x = 0; x < n_x; x++) {
            if (x > 0) {
                for (uint i = 0; i < n_in; i++) regs[i] = ef_add(regs[i], diff[i]);
            }
            ef4 s0 = zero;
            ef4 s1 = zero;
            ef4 s2 = zero;
            for (uint pc = 0; pc < prm.n_ops; pc++) {
                uint4 op = ops[pc];
                uint code = op.x & 0xffu;
                uint a = op.z & 0xffffu;
                uint b = op.z >> 16;
                if (code == 0u) {
                    regs[op.y] = ef_add(regs[a], regs[b]);
                } else if (code == 1u) {
                    regs[op.y] = ef_sub(regs[a], regs[b]);
                } else if (code == 2u) {
                    if (a >= cbase && a < tbase) {
                        regs[op.y] = zc_scale(regs[b], regs[a].x);
                    } else if (b >= cbase && b < tbase) {
                        regs[op.y] = zc_scale(regs[a], regs[b].x);
                    } else {
                        regs[op.y] = ef_mul(regs[a], regs[b]);
                    }
                } else if (code == 3u) {
                    regs[op.y] = ef_sub(zero, regs[a]);
                } else {
                    uint kind = (op.x >> 8) & 0xffu;
                    uint w_off = kind == 0u ? prm.w_off0 : (kind == 1u ? prm.w_off1 : prm.w_off2);
                    device const ef4* w = weights + 4u * (w_off + op.y);
                    ef4 t = ef_add(ef_add(ef_mul(regs[a], w[0]), ef_mul(regs[b], w[1])),
                                   ef_add(ef_mul(regs[op.w & 0xffffu], w[2]),
                                          ef_mul(regs[op.w >> 16], w[3])));
                    if (kind == 0u) {
                        s0 = ef_add(s0, t);
                    } else if (kind == 1u) {
                        s1 = ef_add(s1, t);
                    } else {
                        s2 = ef_add(s2, t);
                    }
                }
            }
            acc[3 * x] = ef_add(acc[3 * x], ef_mul(e, s0));
            acc[3 * x + 1] = ef_add(acc[3 * x + 1], ef_mul(e, s1));
            acc[3 * x + 2] = ef_add(acc[3 * x + 2], ef_mul(e, s2));
        }
    }

    uint n_sums = n_x * 3;
    uint nsg = tpg >> 5;
    for (uint i = 0; i < n_sums; i++) {
        ef4 v = acc[i];
        for (ushort off = 16; off > 0; off >>= 1) v = ef_add(v, simd_shuffle_down(v, off));
        if ((tid & 31u) == 0u) scratch[(tid >> 5) * ZC_MAX_X * 3 + i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n_sums) {
        ef4 total = ef4(0u);
        for (uint s = 0; s < nsg; s++) total = ef_add(total, scratch[s * ZC_MAX_X * 3 + tid]);
        partials[tgid * n_sums + tid] = total;
    }
}

#define ZC_EVAL_KERNEL(NAME, MAX_REGS, MAX_IN)                                                 \
    kernel void NAME(device const ef4* mat [[buffer(0)]], device const ef4* eq [[buffer(1)]], \
                     constant uint4* ops [[buffer(2)]], device const uint* inputs [[buffer(3)]], \
                     device const uint* consts [[buffer(4)]],                                  \
                     device const ef4* weights [[buffer(5)]],                                  \
                     device ef4* partials [[buffer(6)]],                                       \
                     constant ZcEvalParams& prm [[buffer(7)]],                                 \
                     uint tid [[thread_index_in_threadgroup]],                                 \
                     uint tgid [[threadgroup_position_in_grid]],                               \
                     uint tpg [[threads_per_threadgroup]],                                     \
                     uint ngroups [[threadgroups_per_grid]]) {                                 \
        threadgroup ef4 scratch[ZC_MAX_SG * ZC_MAX_X * 3];                                     \
        thread ef4 regs[MAX_REGS];                                                             \
        thread ef4 diff[MAX_IN];                                                               \
        zc_eval_body(regs, diff, mat, eq, ops, inputs, consts, weights, partials, prm, scratch, \
                     tid, tgid, tpg, ngroups);                                                 \
    }

ZC_EVAL_KERNEL(zc_eval_tape_a, 96, 64)
ZC_EVAL_KERNEL(zc_eval_tape_b, 192, 128)

// ---- Round 0 ------------------------------------------------------------------------------------
//
// A threadgroup is one SIMD group (32 threads) and takes 32 / L blocks of L = 2^l_skip rows at a
// time: thread (slot, z) is block `slot`, point `z`. For each block:
//  1. every used column is interpolated on D = <omega> (DIF, as `CosetMap::dif_rows`), threads
//     striding over the columns, and the coefficients go to threadgroup memory;
//  2. for each coset, the columns are twisted and transformed back (DIT, `CosetMap::coset_rows`)
//     into threadgroup memory, then each thread runs the tape at its point (a rotated column is
//     the local one shifted by one point plus `delta * l_last`) and adds `eq * sum` per sum.
// The sums of a point over the blocks come out per threadgroup: partials[group][coset][z][kind].

struct ZcR0Params {
    uint h_mask;
    uint n_blocks;
    uint n_in;
    uint n_const;
    uint n_cols;
    uint n_cosets;
    uint width0;
    uint width1;
    uint width2;
    uint tw_dif;
    uint tw_dit;
    uint tw_twist;
    uint tw_last;
    uint tw_sel;
    uint pad0;
    uint coset_tape[4];  // 0 zerocheck only, 1 LogUp only, 2 all sums
    uint tape_start[3];  // first op of each tape
    uint tape_ops[3];
    uint w_off[9];       // first weight group of [tape * 3 + sum]
};

template <uint LOGL, uint MAXR>
inline void zc_round0_body(device const uint* p0, device const uint* p1, device const uint* p2,
                           device const ef4* eq, constant uint4* ops, device const uint* colinfo,
                           device const uint* fills, device const uint* consts,
                           device const uint* tw, device const ef4* weights,
                           device ef4* partials, constant ZcR0Params& prm,
                           threadgroup uint* smem, uint lane, uint tgid, uint ngroups) {
    const uint L = 1u << LOGL;
    const uint BPG = 32u >> LOGL;
    uint z = lane & (L - 1u);
    uint slot = lane >> LOGL;
    uint W = prm.n_cols;
    threadgroup uint* coef = smem + slot * L * W;
    threadgroup uint* ev = smem + (BPG + slot) * L * W;
    threadgroup uint* delta = smem + 2u * BPG * L * W + slot * W;
    uint n_in = prm.n_in;
    uint n_cosets = prm.n_cosets;

    uint regs[MAXR];
    for (uint c = 0; c < prm.n_const; c++) regs[n_in + c] = consts[c];
    ef4 acc[12];
    for (uint i = 0; i < 12; i++) acc[i] = ef4(0u);
    uint block_groups = (prm.n_blocks + BPG - 1u) / BPG;

    for (uint bg = tgid; bg < block_groups; bg += ngroups) {
        uint x = bg * BPG + slot;
        bool valid = x < prm.n_blocks;
        for (uint t = z; t < W; t += L) {
            uint info = colinfo[t];
            uint part = info >> 24;
            bool rot = ((info >> 23) & 1u) != 0u;
            uint col = info & 0x7fffffu;
            device const uint* m = part == 0u ? p0 : (part == 1u ? p1 : p2);
            uint width = part == 0u ? prm.width0 : (part == 1u ? prm.width1 : prm.width2);
            uint v[L];
            for (uint zz = 0; zz < L; zz++) {
                v[zz] = valid ? m[(((x << LOGL) + zz) & prm.h_mask) * width + col] : 0u;
            }
            if (rot) {
                uint next = valid ? m[((((x + 1u) << LOGL)) & prm.h_mask) * width + col] : 0u;
                delta[t] = bb_sub(next, v[0]);
            }
            // DIF: natural order in, bit-reversed L * coefficients out.
            #pragma clang loop unroll(full)
            for (uint layer = 0; layer < LOGL; layer++) {
                uint half_len = L >> (layer + 1u);
                uint block = L >> layer;
                uint tw_base = prm.tw_dif + (L - (L >> layer));
                #pragma clang loop unroll(full)
                for (uint start = 0; start < L; start += block) {
                    #pragma clang loop unroll(full)
                    for (uint j = 0; j < half_len; j++) {
                        uint u = v[start + j];
                        uint w2 = v[start + j + half_len];
                        v[start + j] = bb_add(u, w2);
                        v[start + j + half_len] = bb_mul(bb_sub(u, w2), tw[tw_base + j]);
                    }
                }
            }
            #pragma clang loop unroll(full)
            for (uint p = 0; p < L; p++) coef[p * W + t] = v[p];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint c = 0; c < n_cosets; c++) {
            for (uint t = z; t < W; t += L) {
                uint v[L];
                #pragma clang loop unroll(full)
                for (uint p = 0; p < L; p++) v[p] = bb_mul(coef[p * W + t], tw[prm.tw_twist + c * L + p]);
                // DIT back to natural order on the coset.
                #pragma clang loop unroll(full)
                for (uint layer = 0; layer < LOGL; layer++) {
                    uint half_len = 1u << layer;
                    uint tw_base = prm.tw_dit + ((1u << layer) - 1u);
                    #pragma clang loop unroll(full)
                    for (uint start = 0; start < L; start += 2u * half_len) {
                        #pragma clang loop unroll(full)
                        for (uint j = 0; j < half_len; j++) {
                            uint u = v[start + j];
                            uint w2 = bb_mul(v[start + j + half_len], tw[tw_base + j]);
                            v[start + j] = bb_add(u, w2);
                            v[start + j + half_len] = bb_sub(u, w2);
                        }
                    }
                }
                #pragma clang loop unroll(full)
                for (uint zz = 0; zz < L; zz++) ev[zz * W + t] = v[zz];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (valid) {
                uint tape = prm.coset_tape[c];
                uint sel_kind = x == 0u ? 0u : (x == prm.n_blocks - 1u ? 1u : 2u);
                uint last = tw[prm.tw_last + c * L + z];
                uint zn = (z + 1u) & (L - 1u);
                for (uint i = 0; i < n_in; i++) {
                    uint f = fills[i];
                    uint idx = f & 0x3fffffffu;
                    uint kind = f >> 30;
                    if (kind == 0u) {
                        regs[i] = ev[z * W + idx];
                    } else if (kind == 1u) {
                        regs[i] = bb_add(ev[zn * W + idx], bb_mul(delta[idx], last));
                    } else {
                        regs[i] = tw[prm.tw_sel + ((sel_kind * n_cosets + c) * L + z) * 3u + idx];
                    }
                }
                ef4 s0 = ef4(0u);
                ef4 s1 = ef4(0u);
                ef4 s2 = ef4(0u);
                uint start = prm.tape_start[tape];
                uint n_ops = prm.tape_ops[tape];
                for (uint pc = 0; pc < n_ops; pc++) {
                    uint4 op = ops[start + pc];
                    uint code = op.x & 0xffu;
                    uint a = op.z & 0xffffu;
                    uint b = op.z >> 16;
                    if (code == 0u) {
                        regs[op.y] = bb_add(regs[a], regs[b]);
                    } else if (code == 1u) {
                        regs[op.y] = bb_sub(regs[a], regs[b]);
                    } else if (code == 2u) {
                        regs[op.y] = bb_mul(regs[a], regs[b]);
                    } else if (code == 3u) {
                        regs[op.y] = bb_sub(0u, regs[a]);
                    } else {
                        uint kind = (op.x >> 8) & 0xffu;
                        device const ef4* w = weights + 4u * (prm.w_off[tape * 3u + kind] + op.y);
                        ef4 t = ef_add(ef_add(zc_scale(w[0], regs[a]), zc_scale(w[1], regs[b])),
                                       ef_add(zc_scale(w[2], regs[op.w & 0xffffu]),
                                              zc_scale(w[3], regs[op.w >> 16])));
                        if (kind == 0u) {
                            s0 = ef_add(s0, t);
                        } else if (kind == 1u) {
                            s1 = ef_add(s1, t);
                        } else {
                            s2 = ef_add(s2, t);
                        }
                    }
                }
                ef4 e = eq[x];
                if (tape != 1u) acc[c * 3u] = ef_add(acc[c * 3u], ef_mul(e, s0));
                if (tape != 0u) {
                    acc[c * 3u + 1u] = ef_add(acc[c * 3u + 1u], ef_mul(e, s1));
                    acc[c * 3u + 2u] = ef_add(acc[c * 3u + 2u], ef_mul(e, s2));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    for (uint c = 0; c < n_cosets; c++) {
        for (uint k = 0; k < 3; k++) {
            ef4 v = acc[c * 3u + k];
            for (ushort off = L; off < 32; off <<= 1) v = ef_add(v, simd_shuffle_xor(v, off));
            if (slot == 0u) partials[((tgid * n_cosets + c) * L + z) * 3u + k] = v;
        }
    }
}

#define ZC_R0_KERNEL(NAME, LOGL, MAXR)                                                          \
    kernel void NAME(device const uint* p0 [[buffer(0)]], device const uint* p1 [[buffer(1)]], \
                     device const uint* p2 [[buffer(2)]], device const ef4* eq [[buffer(3)]],   \
                     constant uint4* ops [[buffer(4)]],                                         \
                     device const uint* colinfo [[buffer(5)]],                                  \
                     device const uint* fills [[buffer(6)]],                                    \
                     device const uint* consts [[buffer(7)]],                                   \
                     device const uint* tw [[buffer(8)]],                                       \
                     device const ef4* weights [[buffer(9)]],                                   \
                     device ef4* partials [[buffer(10)]],                                       \
                     constant ZcR0Params& prm [[buffer(11)]],                                   \
                     threadgroup uint* smem [[threadgroup(0)]],                                 \
                     uint lane [[thread_index_in_threadgroup]],                                 \
                     uint tgid [[threadgroup_position_in_grid]],                                \
                     uint ngroups [[threadgroups_per_grid]]) {                                  \
        zc_round0_body<LOGL, MAXR>(p0, p1, p2, eq, ops, colinfo, fills, consts, tw, weights,   \
                                   partials, prm, smem, lane, tgid, ngroups);                   \
    }

ZC_R0_KERNEL(zc_round0_l2_a, 2, 128)
ZC_R0_KERNEL(zc_round0_l2_b, 2, 256)
ZC_R0_KERNEL(zc_round0_l3_a, 3, 128)
ZC_R0_KERNEL(zc_round0_l3_b, 3, 256)
ZC_R0_KERNEL(zc_round0_l4_a, 4, 128)
ZC_R0_KERNEL(zc_round0_l4_b, 4, 256)
