// BabyBear Poseidon2, width 16, rate 8, as Plonky3 0.4.3's default_babybear_poseidon2_16(), and
// the Merkle hashing the OpenVM CPU backend builds from it (PaddingFreeSponge<16, 8, 8> for rows,
// TruncatedPermutation<2, 8, 16> for inner nodes).
//
// The round constants and the internal diagonal come from the host (Plonky3's own tables, in
// Montgomery form), so this file holds no constants that could drift from the CPU code.

struct P2Consts {
    uint rc_initial[4][16];
    uint rc_internal[13];
    uint rc_terminal[4][16];
    // The internal layer is s -> 1 * sum(s) + diag * s.
    uint diag[16];
};

inline uint bb_pow7(uint x) {
    uint x2 = bb_mul(x, x);
    uint x3 = bb_mul(x2, x);
    uint x6 = bb_mul(x3, x3);
    return bb_mul(x6, x);
}

// Plonky3's MDSMat4: [[2 3 1 1] [1 2 3 1] [1 1 2 3] [3 1 1 2]].
inline void p2_mat4(thread uint* x) {
    uint t01 = bb_add(x[0], x[1]);
    uint t23 = bb_add(x[2], x[3]);
    uint t0123 = bb_add(t01, t23);
    uint t01123 = bb_add(t0123, x[1]);
    uint t01233 = bb_add(t0123, x[3]);
    uint y3 = bb_add(t01233, bb_add(x[0], x[0]));
    uint y1 = bb_add(t01123, bb_add(x[2], x[2]));
    uint y0 = bb_add(t01123, t01);
    uint y2 = bb_add(t01233, t23);
    x[0] = y0;
    x[1] = y1;
    x[2] = y2;
    x[3] = y3;
}

inline void p2_mds_light(thread uint* s) {
    for (uint c = 0; c < 16; c += 4) {
        p2_mat4(s + c);
    }
    uint sums[4];
    for (uint k = 0; k < 4; k++) {
        sums[k] = bb_add(bb_add(s[k], s[4 + k]), bb_add(s[8 + k], s[12 + k]));
    }
    for (uint i = 0; i < 16; i++) {
        s[i] = bb_add(s[i], sums[i & 3]);
    }
}

inline void p2_external_round(thread uint* s, constant uint* rc) {
    for (uint i = 0; i < 16; i++) {
        s[i] = bb_pow7(bb_add(s[i], rc[i]));
    }
    p2_mds_light(s);
}

inline void p2_permute(thread uint* s, constant P2Consts& c) {
    p2_mds_light(s);
    for (uint r = 0; r < 4; r++) {
        p2_external_round(s, c.rc_initial[r]);
    }
    for (uint r = 0; r < 13; r++) {
        s[0] = bb_pow7(bb_add(s[0], c.rc_internal[r]));
        uint sum = s[0];
        for (uint i = 1; i < 16; i++) {
            sum = bb_add(sum, s[i]);
        }
        for (uint i = 0; i < 16; i++) {
            s[i] = bb_add(sum, bb_mul(c.diag[i], s[i]));
        }
    }
    for (uint r = 0; r < 4; r++) {
        p2_external_round(s, c.rc_terminal[r]);
    }
}

// Test kernel: permutes `n` states of 16 words in place.
kernel void p2_permute_test(device uint* states [[buffer(0)]],
                            constant P2Consts& c [[buffer(1)]],
                            constant uint& n [[buffer(2)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    uint s[16];
    for (uint i = 0; i < 16; i++) s[i] = states[16 * gid + i];
    p2_permute(s, c);
    for (uint i = 0; i < 16; i++) states[16 * gid + i] = s[i];
}

struct HashRowsParams {
    uint width;  // row length in field elements
    uint height; // number of rows
};

// digests[r] = PaddingFreeSponge(rows[r]): overwrite the 8 rate words block by block, permute
// after each block; a final partial block keeps the old words in the rest of the rate.
kernel void p2_hash_rows(const device uint* rows [[buffer(0)]],
                         device uint* digests [[buffer(1)]],
                         constant P2Consts& c [[buffer(2)]],
                         constant HashRowsParams& prm [[buffer(3)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.height) return;
    const device uint* row = rows + (ulong)gid * prm.width;
    uint s[16];
    for (uint i = 0; i < 16; i++) s[i] = 0;
    for (uint start = 0; start < prm.width; start += 8) {
        uint end = min(start + 8, prm.width);
        for (uint i = start; i < end; i++) s[i - start] = row[i];
        p2_permute(s, c);
    }
    for (uint i = 0; i < 8; i++) digests[8 * (ulong)gid + i] = s[i];
}

struct CompressParams {
    uint n;  // number of output digests
    uint qs; // query stride: pairs are (2x * qs + y, (2x + 1) * qs + y) for i = x * qs + y
};

// One Merkle layer: next[i] = compress(prev[left(i)], prev[right(i)]).
kernel void p2_compress_layer(const device uint* prev [[buffer(0)]],
                              device uint* next [[buffer(1)]],
                              constant P2Consts& c [[buffer(2)]],
                              constant CompressParams& prm [[buffer(3)]],
                              uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.n) return;
    uint x = gid / prm.qs;
    uint y = gid % prm.qs;
    ulong left = (ulong)(2 * x * prm.qs + y);
    ulong right = left + prm.qs;
    uint s[16];
    for (uint i = 0; i < 8; i++) {
        s[i] = prev[8 * left + i];
        s[8 + i] = prev[8 * right + i];
    }
    p2_permute(s, c);
    for (uint i = 0; i < 8; i++) next[8 * (ulong)gid + i] = s[i];
}
