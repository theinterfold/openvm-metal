// BabyBear field and its degree-4 binomial extension, bit-compatible with Plonky3 0.4.3.
//
// Values are kept exactly as Plonky3 stores them: Montgomery form with R = 2^32, always reduced
// to [0, P). Every operation below returns a reduced value, so a GPU result has the same bits as
// the CPU result for the same field element.
#include <metal_stdlib>
using namespace metal;

constant uint BB_P = 0x78000001u;
constant uint BB_MU = 0x88000001u; // P^{-1} mod 2^32
constant uint BB_ONE = 268435454u; // Montgomery form of 1
constant uint BB_W = 939524073u;   // Montgomery form of 11: X^4 = 11 in the extension

inline uint bb_add(uint a, uint b) {
    // For s < 2P, s - P wraps to a huge value exactly when s < P.
    uint s = a + b;
    return min(s, s - BB_P);
}

inline uint bb_sub(uint a, uint b) {
    // a - b wraps to a huge value exactly when a < b; then adding P wraps back into [0, P).
    uint d = a - b;
    return min(d, d + BB_P);
}

// Montgomery multiplication: a * b * 2^-32 mod P, matching monty_reduce in p3-monty-31.
inline uint bb_mul(uint a, uint b) {
    uint lo = a * b;
    uint hi = mulhi(a, b);
    // BB_MU = 2^31 + 2^27 + 1.
    uint t = lo + (lo << 27) + (lo << 31);
    uint u_hi = mulhi(t, BB_P);
    // x and t * P agree in the low 32 bits, so x - t * P = (hi - u_hi) * 2^32.
    uint d = hi - u_hi;
    return min(d, d + BB_P);
}

typedef uint4 ef4;

inline ef4 ef_add(ef4 a, ef4 b) {
    return ef4(bb_add(a.x, b.x), bb_add(a.y, b.y), bb_add(a.z, b.z), bb_add(a.w, b.w));
}

inline ef4 ef_sub(ef4 a, ef4 b) {
    return ef4(bb_sub(a.x, b.x), bb_sub(a.y, b.y), bb_sub(a.z, b.z), bb_sub(a.w, b.w));
}

// Montgomery reduction of a sum of at most four products of reduced values: s * 2^-32 mod P, in
// [0, P). Four products stay below 2^64 (4 (P - 1)^2 < 1.76 * 2^63), and the high word is below
// 1.88 P, so one subtraction of P is enough after the Montgomery step.
inline uint bb_reduce_sum(ulong s) {
    uint lo = uint(s);
    uint hi = uint(s >> 32);
    uint u = mulhi(lo * BB_MU, BB_P);
    // lo and t * P agree in the low 32 bits, so s - t * P = (hi - u) * 2^32.
    uint r = hi >= u ? hi - u : hi - u + BB_P;
    return r >= BB_P ? r - BB_P : r;
}

inline ulong bb_wide(uint a, uint b) {
    return ulong(a) * ulong(b);
}

// 11 * b in the y, z and w lanes: X^4 = 11, so the terms of a * b that wrap past X^3 use these.
// Callers that multiply by the same b several times compute it once.
inline ef4 ef_wrap(ef4 b) {
    return ef4(0u, bb_mul(BB_W, b.y), bb_mul(BB_W, b.z), bb_mul(BB_W, b.w));
}

// a * b with `bw = ef_wrap(b)`: every coefficient is one sum of four 64-bit products and one
// reduction, instead of four reduced products.
inline ef4 ef_mul_wrap(ef4 a, ef4 b, ef4 bw) {
    uint c0 = bb_reduce_sum(bb_wide(a.x, b.x) + bb_wide(a.y, bw.w) + bb_wide(a.z, bw.z) +
                            bb_wide(a.w, bw.y));
    uint c1 = bb_reduce_sum(bb_wide(a.x, b.y) + bb_wide(a.y, b.x) + bb_wide(a.z, bw.w) +
                            bb_wide(a.w, bw.z));
    uint c2 = bb_reduce_sum(bb_wide(a.x, b.z) + bb_wide(a.y, b.y) + bb_wide(a.z, b.x) +
                            bb_wide(a.w, bw.w));
    uint c3 = bb_reduce_sum(bb_wide(a.x, b.w) + bb_wide(a.y, b.z) + bb_wide(a.z, b.y) +
                            bb_wide(a.w, b.x));
    return ef4(c0, c1, c2, c3);
}

inline ef4 ef_mul(ef4 a, ef4 b) {
    return ef_mul_wrap(a, b, ef_wrap(b));
}

inline ef4 ef_one() {
    return ef4(BB_ONE, 0u, 0u, 0u);
}

// Sums `v` over the threads of a threadgroup of `tpg` threads (a multiple of 32). The result is
// valid in thread 0 only. `scratch` needs one slot per simdgroup.
inline ef4 ef_threadgroup_sum(ef4 v, threadgroup ef4* scratch, uint tid, uint tpg) {
    for (ushort off = 16; off > 0; off >>= 1) {
        v = ef_add(v, simd_shuffle_down(v, off));
    }
    uint lane = tid & 31u;
    uint sg = tid >> 5;
    if (lane == 0) {
        scratch[sg] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    ef4 total = ef4(0u);
    if (tid == 0) {
        for (uint i = 0; i < (tpg >> 5); i++) {
            total = ef_add(total, scratch[i]);
        }
    }
    return total;
}

// ---- Self-test kernels ------------------------------------------------------------------------

kernel void ef_mul_test(device const ef4* a [[buffer(0)]],
                        device const ef4* b [[buffer(1)]],
                        device ef4* out [[buffer(2)]],
                        constant uint& n [[buffer(3)]],
                        uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    out[3 * gid] = ef_mul(a[gid], b[gid]);
    out[3 * gid + 1] = ef_add(a[gid], b[gid]);
    out[3 * gid + 2] = ef_sub(a[gid], b[gid]);
}
