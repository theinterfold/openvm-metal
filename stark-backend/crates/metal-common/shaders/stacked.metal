// Stacked opening reduction: the three linear passes over the stacked matrix.
// The matrix is column-major base-field words (Montgomery form); a trace is a slice of one column
// made of 2^n_lift blocks of L = 2^log_l words. Extension values are ef4.

struct StkParams {
    uint log_l;  // l_skip
    uint count;  // jobs (stacked_r0, stacked_vt) or threads (stacked_g)
    uint segs;   // segments (stacked_g)
    uint pad;
};

// One trace slice and a range of its blocks, for stacked_r0 and stacked_vt.
struct StkJob {
    uint base;   // word offset of the slice in the matrix
    uint w_off;  // index of the first weight (an ef4) of the slice's height
    uint n_lift; // log2 of the blocks in the slice
    uint x0;     // first block
    uint x1;     // one past the last block
    uint rot;    // 1: the trace has a rotation weight
    uint pad0;
    uint pad1;
    uint4 ma;    // stacked_r0: weight of the plain part
    uint4 mb;    // stacked_r0: weight of the rotation part
};

// One trace of stacked_g.
struct StkTrace {
    uint base;
    uint rot;
    uint pad0;
    uint pad1;
    uint4 lam_eq;
    uint4 lam_rot;
};

// The traces t0..t1 of one commit and height, and where its output goes.
struct StkSeg {
    uint t0;
    uint t1;
    uint n_lift;
    uint out_off;  // first output ef4: 2^n_lift plain values, then 2^n_lift rotation values
    uint start;    // first thread
    uint pad0;
    uint pad1;
    uint pad2;
};

inline ef4 stk_scale(ef4 e, uint q) {
    return ef4(bb_mul(e.x, q), bb_mul(e.y, q), bb_mul(e.z, q), bb_mul(e.w, q));
}

// u = sum_x W[x] q[x, z] and, if want_v, v = sum_x (W[x - 1] - W[x]) q[x, z] over the job's blocks
// (x - 1 wraps inside the slice's 2^n_lift blocks).
inline void stk_wsum(device const uint* src, device const ef4* w, StkJob j, uint z, uint log_l,
                     bool want_v, thread ef4& u, thread ef4& v) {
    device const uint* col = src + j.base + z;
    uint mask = (1u << j.n_lift) - 1u;
    u = ef4(0u);
    v = ef4(0u);
    for (uint x = j.x0; x < j.x1; x++) {
        uint q = col[x << log_l];
        ef4 e = w[j.w_off + x];
        u = ef_add(u, stk_scale(e, q));
        if (want_v) {
            uint xp = x == 0u ? mask : x - 1u;
            ef4 d = ef_sub(w[j.w_off + xp], e);
            v = ef_add(v, stk_scale(d, q));
        }
    }
}

// Per job and column position z: out[job][0] = ma u, out[job][1] = mb u, out[job][2] = mb v, each
// L ef4 values (the last two are zero without a rotation weight). One thread per (job, z).
kernel void stacked_r0(device const uint* src [[buffer(0)]],
                       device const ef4* w [[buffer(1)]],
                       device const StkJob* jobs [[buffer(2)]],
                       device ef4* out [[buffer(3)]],
                       constant StkParams& p [[buffer(4)]],
                       uint gid [[thread_position_in_grid]]) {
    uint l = 1u << p.log_l;
    uint job = gid >> p.log_l;
    if (job >= p.count) return;
    uint z = gid & (l - 1u);
    StkJob j = jobs[job];
    ef4 u, v;
    stk_wsum(src, w, j, z, p.log_l, j.rot != 0u, u, v);
    ulong at = (ulong)job * 3u * l + z;
    out[at] = ef_mul(j.ma, u);
    out[at + l] = j.rot != 0u ? ef_mul(j.mb, u) : ef4(0u);
    out[at + 2u * l] = j.rot != 0u ? ef_mul(j.mb, v) : ef4(0u);
}

// out[job][z] = cz[z] * sum_x W[x] q[x, z]: summed over z and the jobs of a trace, the trace's
// value. One thread per (job, z).
kernel void stacked_vt(device const uint* src [[buffer(0)]],
                       device const ef4* w [[buffer(1)]],
                       device const StkJob* jobs [[buffer(2)]],
                       device const ef4* cz [[buffer(3)]],
                       device ef4* out [[buffer(4)]],
                       constant StkParams& p [[buffer(5)]],
                       uint gid [[thread_position_in_grid]]) {
    uint l = 1u << p.log_l;
    uint job = gid >> p.log_l;
    if (job >= p.count) return;
    uint z = gid & (l - 1u);
    StkJob j = jobs[job];
    ef4 u, v;
    stk_wsum(src, w, j, z, p.log_l, false, u, v);
    out[(ulong)job * l + z] = ef_mul(cz[z], u);
}

// For each segment and block x: out[x] = sum_t lam_eq[t] f_t[x] and, over the traces with a
// rotation weight, out[2^n_lift + x] = sum_t lam_rot[t] f_t[x], where f_t[x] = sum_z cz[z] q_t[x, z].
// One thread per (segment, x).
kernel void stacked_g(device const uint* src [[buffer(0)]],
                      device const StkTrace* traces [[buffer(1)]],
                      device const StkSeg* segs [[buffer(2)]],
                      device const ef4* cz [[buffer(3)]],
                      device ef4* out [[buffer(4)]],
                      constant StkParams& p [[buffer(5)]],
                      uint gid [[thread_position_in_grid]]) {
    if (gid >= p.count) return;
    uint s = 0u;
    while (s + 1u < p.segs && gid >= segs[s + 1u].start) s++;
    StkSeg sg = segs[s];
    uint x = gid - sg.start;
    uint l = 1u << p.log_l;
    ef4 ge = ef4(0u);
    ef4 gr = ef4(0u);
    for (uint t = sg.t0; t < sg.t1; t++) {
        StkTrace tr = traces[t];
        device const uint* q = src + tr.base + (x << p.log_l);
        ef4 f = ef4(0u);
        if (p.log_l >= 2u) {
            device const uint4* q4 = (device const uint4*)q;
            for (uint k = 0u; k < (l >> 2); k++) {
                uint4 qq = q4[k];
                f = ef_add(f, stk_scale(cz[4u * k], qq.x));
                f = ef_add(f, stk_scale(cz[4u * k + 1u], qq.y));
                f = ef_add(f, stk_scale(cz[4u * k + 2u], qq.z));
                f = ef_add(f, stk_scale(cz[4u * k + 3u], qq.w));
            }
        } else {
            for (uint z = 0u; z < l; z++) f = ef_add(f, stk_scale(cz[z], q[z]));
        }
        ge = ef_add(ge, ef_mul(tr.lam_eq, f));
        if (tr.rot != 0u) gr = ef_add(gr, ef_mul(tr.lam_rot, f));
    }
    out[sg.out_off + x] = ge;
    out[sg.out_off + (1u << sg.n_lift) + x] = gr;
}
