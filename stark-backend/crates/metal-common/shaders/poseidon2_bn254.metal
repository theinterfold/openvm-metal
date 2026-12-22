// BN254 Poseidon2 and the Merkle hashing the OpenVM CPU backend builds from it with BabyBear
// leaves: rows are packed 8 BabyBear values per BN254 element at 31 bits each and absorbed by the
// width-3 permutation (MultiFieldHasher, rate 16 BabyBear values), inner nodes are the first
// element of the width-2 permutation of two digests (TruncatedPermutation).
//
// A field element is 8 little-endian 32-bit limbs of its Montgomery form (R = 2^256), reduced to
// [0, p): the memory layout of p3-bn254's `Bn254` ([u64; 4]), so digests are written as the CPU
// code stores them. The round constants come from the host in the same form.
//
// The permutations are Plonky3's: width 3 with 4 + 56 + 4 rounds and internal diagonal [1, 1, 2],
// width 2 with 3 + 50 + 3 rounds and internal diagonal [1, 2] (`Poseidon2Bn254Width3`,
// `Poseidon2Bn254Width2` of the SDK); the external linear layer is the circulant (2, 1, ..., 1),
// applied once before the first round.

constant uint FR_P[8] = {0xf0000001u, 0x43e1f593u, 0x79b97091u, 0x2833e848u,
                         0x8181585du, 0xb85045b6u, 0xe131a029u, 0x30644e72u};
// -p^-1 mod 2^32.
constant uint FR_N0 = 0xefffffffu;
// R^2 mod p.
constant uint FR_R2[8] = {0xae216da7u, 0x1bb8e645u, 0xe35c59e3u, 0x53fe3ab1u,
                          0x53bb8085u, 0x8c49833du, 0x7f4e44a5u, 0x0216d0b1u};

// t + a * b + carry as (result, new carry): the 64-bit value always fits.
inline uint fr_mac(uint t, uint a, uint b, thread uint& carry) {
    uint lo = a * b;
    uint hi = mulhi(a, b);
    uint s = lo + t;
    hi += (s < lo) ? 1u : 0u;
    uint s2 = s + carry;
    hi += (s2 < s) ? 1u : 0u;
    carry = hi;
    return s2;
}

// r = x - p if x >= p (x is 8 limbs plus `top`, the bit 256), else x. x < 2p.
inline void fr_reduce_once(thread uint* r, thread const uint* x, uint top) {
    uint d[8];
    uint borrow = 0;
    for (uint j = 0; j < 8; j++) {
        uint y = FR_P[j];
        uint diff = x[j] - y;
        uint b1 = (x[j] < y) ? 1u : 0u;
        uint diff2 = diff - borrow;
        uint b2 = (diff < borrow) ? 1u : 0u;
        d[j] = diff2;
        borrow = b1 | b2;
    }
    bool use_d = (top != 0u) || (borrow == 0u);
    for (uint j = 0; j < 8; j++) {
        r[j] = use_d ? d[j] : x[j];
    }
}

inline void fr_add(thread uint* r, thread const uint* a, thread const uint* b) {
    uint s[8];
    uint carry = 0;
    for (uint j = 0; j < 8; j++) {
        uint t = a[j] + b[j];
        uint c1 = (t < a[j]) ? 1u : 0u;
        uint t2 = t + carry;
        uint c2 = (t2 < t) ? 1u : 0u;
        s[j] = t2;
        carry = c1 | c2;
    }
    // a + b < 2p < 2^255: no carry out of the top limb.
    fr_reduce_once(r, s, 0u);
}

// Montgomery product a * b * R^-1 mod p (CIOS). `r` may alias `a` or `b`.
inline void fr_mul(thread uint* r, thread const uint* a, thread const uint* b) {
    uint t[9];
    for (uint j = 0; j < 9; j++) t[j] = 0;
    for (uint i = 0; i < 8; i++) {
        uint bi = b[i];
        uint carry = 0;
        for (uint j = 0; j < 8; j++) {
            t[j] = fr_mac(t[j], a[j], bi, carry);
        }
        uint top = t[8] + carry;
        uint top_carry = (top < t[8]) ? 1u : 0u;
        // m makes t + m * p divisible by 2^32.
        uint m = t[0] * FR_N0;
        carry = 0;
        (void)fr_mac(t[0], m, FR_P[0], carry);
        for (uint j = 1; j < 8; j++) {
            t[j - 1] = fr_mac(t[j], m, FR_P[j], carry);
        }
        uint s = top + carry;
        uint c = (s < top) ? 1u : 0u;
        t[7] = s;
        t[8] = top_carry + c;
    }
    fr_reduce_once(r, t, t[8]);
}

// x^5.
inline void fr_sbox(thread uint* x) {
    uint x2[8];
    uint x4[8];
    fr_mul(x2, x, x);
    fr_mul(x4, x2, x2);
    fr_mul(x, x4, x);
}

// ---- Width 3 --------------------------------------------------------------------------------

// Round constants of the width-3 permutation, in elements of 8 words: 4 initial rounds of 3, 56
// internal, 4 terminal rounds of 3.
struct Bn254W3Consts {
    uint rc[640];
};

// The circulant (2, 1, 1): every element plus the sum of all.
inline void fr_mds3(thread uint* a, thread uint* b, thread uint* c) {
    uint sum[8];
    fr_add(sum, a, b);
    fr_add(sum, sum, c);
    fr_add(a, a, sum);
    fr_add(b, b, sum);
    fr_add(c, c, sum);
}

// 1 + diag(1, 1, 2).
inline void fr_internal3(thread uint* a, thread uint* b, thread uint* c) {
    uint sum[8];
    fr_add(sum, b, c);
    fr_add(sum, a, sum);
    fr_add(a, a, sum);
    fr_add(b, b, sum);
    fr_add(c, c, c);
    fr_add(c, c, sum);
}

inline void fr_load_rc(thread uint* out, constant uint* rc, uint index) {
    for (uint k = 0; k < 8; k++) out[k] = rc[index * 8 + k];
}

inline void bn254_permute3(thread uint* a, thread uint* b, thread uint* c, constant uint* rc) {
    uint k[8];
    fr_mds3(a, b, c);
    for (uint r = 0; r < 4; r++) {
        fr_load_rc(k, rc, r * 3);
        fr_add(a, a, k);
        fr_sbox(a);
        fr_load_rc(k, rc, r * 3 + 1);
        fr_add(b, b, k);
        fr_sbox(b);
        fr_load_rc(k, rc, r * 3 + 2);
        fr_add(c, c, k);
        fr_sbox(c);
        fr_mds3(a, b, c);
    }
    for (uint r = 0; r < 56; r++) {
        fr_load_rc(k, rc, 12 + r);
        fr_add(a, a, k);
        fr_sbox(a);
        fr_internal3(a, b, c);
    }
    for (uint r = 0; r < 4; r++) {
        fr_load_rc(k, rc, 68 + r * 3);
        fr_add(a, a, k);
        fr_sbox(a);
        fr_load_rc(k, rc, 68 + r * 3 + 1);
        fr_add(b, b, k);
        fr_sbox(b);
        fr_load_rc(k, rc, 68 + r * 3 + 2);
        fr_add(c, c, k);
        fr_sbox(c);
        fr_mds3(a, b, c);
    }
}

// ---- Width 2 --------------------------------------------------------------------------------

// 3 initial rounds of 2, 50 internal, 3 terminal rounds of 2: 62 elements.
struct Bn254W2Consts {
    uint rc[496];
};

inline void fr_mds2(thread uint* a, thread uint* b) {
    uint sum[8];
    fr_add(sum, a, b);
    fr_add(a, a, sum);
    fr_add(b, b, sum);
}

// 1 + diag(1, 2).
inline void fr_internal2(thread uint* a, thread uint* b) {
    uint sum[8];
    fr_add(sum, a, b);
    fr_add(a, a, sum);
    fr_add(b, b, b);
    fr_add(b, b, sum);
}

inline void bn254_permute2(thread uint* a, thread uint* b, constant uint* rc) {
    uint k[8];
    fr_mds2(a, b);
    for (uint r = 0; r < 3; r++) {
        fr_load_rc(k, rc, r * 2);
        fr_add(a, a, k);
        fr_sbox(a);
        fr_load_rc(k, rc, r * 2 + 1);
        fr_add(b, b, k);
        fr_sbox(b);
        fr_mds2(a, b);
    }
    for (uint r = 0; r < 50; r++) {
        fr_load_rc(k, rc, 6 + r);
        fr_add(a, a, k);
        fr_sbox(a);
        fr_internal2(a, b);
    }
    for (uint r = 0; r < 3; r++) {
        fr_load_rc(k, rc, 56 + r * 2);
        fr_add(a, a, k);
        fr_sbox(a);
        fr_load_rc(k, rc, 56 + r * 2 + 1);
        fr_add(b, b, k);
        fr_sbox(b);
        fr_mds2(a, b);
    }
}

// ---- Kernels --------------------------------------------------------------------------------

// Test kernels: permute `n` states in place (3 or 2 elements of 8 words each).
kernel void bn254_permute3_test(device uint* states [[buffer(0)]],
                                constant Bn254W3Consts& c [[buffer(1)]],
                                constant uint& n [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    uint a[8], b[8], d[8];
    for (uint i = 0; i < 8; i++) {
        a[i] = states[24 * gid + i];
        b[i] = states[24 * gid + 8 + i];
        d[i] = states[24 * gid + 16 + i];
    }
    bn254_permute3(a, b, d, c.rc);
    for (uint i = 0; i < 8; i++) {
        states[24 * gid + i] = a[i];
        states[24 * gid + 8 + i] = b[i];
        states[24 * gid + 16 + i] = d[i];
    }
}

kernel void bn254_permute2_test(device uint* states [[buffer(0)]],
                                constant Bn254W2Consts& c [[buffer(1)]],
                                constant uint& n [[buffer(2)]],
                                uint gid [[thread_position_in_grid]]) {
    if (gid >= n) return;
    uint a[8], b[8];
    for (uint i = 0; i < 8; i++) {
        a[i] = states[16 * gid + i];
        b[i] = states[16 * gid + 8 + i];
    }
    bn254_permute2(a, b, c.rc);
    for (uint i = 0; i < 8; i++) {
        states[16 * gid + i] = a[i];
        states[16 * gid + 8 + i] = b[i];
    }
}

// The Montgomery form of the integer sum_i vals[i] 2^(31 i) of `count` (1 to 8) BabyBear values
// in canonical form (below 2^248, so below p).
inline void bn254_pack(thread uint* out, const device uint* vals, uint count) {
    uint canon[8];
    for (uint i = 0; i < 8; i++) canon[i] = 0;
    for (uint i = 0; i < 8; i++) {
        if (i < count) {
            // vals are Montgomery words: multiplying by the plain 1 reduces them to canonical.
            uint v = bb_mul(vals[i], 1u);
            uint limb = (31u * i) >> 5;
            uint shift = (31u * i) & 31u;
            canon[limb] |= v << shift;
            if (shift > 1u) {
                canon[limb + 1] |= v >> (32u - shift);
            }
        }
    }
    uint r2[8];
    for (uint i = 0; i < 8; i++) r2[i] = FR_R2[i];
    fr_mul(out, canon, r2);
}

struct Bn254HashRowsParams {
    uint width;  // row length in BabyBear values
    uint height; // number of rows
};

// digests[r] = MultiFieldHasher(rows[r]): per block of 16 values, the first 8 (and the next
// up to 8, if any) are packed into state elements 0 (and 1), then the state is permuted. A final
// partial block that fits in 8 values leaves element 1 as the last permutation left it.
kernel void bn254_hash_rows(const device uint* rows [[buffer(0)]],
                            device uint* digests [[buffer(1)]],
                            constant Bn254W3Consts& c [[buffer(2)]],
                            constant Bn254HashRowsParams& prm [[buffer(3)]],
                            uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.height) return;
    const device uint* row = rows + (ulong)gid * prm.width;
    uint a[8], b[8], d[8];
    for (uint i = 0; i < 8; i++) {
        a[i] = 0;
        b[i] = 0;
        d[i] = 0;
    }
    for (uint start = 0; start < prm.width; start += 16) {
        uint n = min(16u, prm.width - start);
        bn254_pack(a, row + start, min(n, 8u));
        if (n > 8u) {
            bn254_pack(b, row + start + 8, n - 8u);
        }
        bn254_permute3(a, b, d, c.rc);
    }
    for (uint i = 0; i < 8; i++) digests[8 * (ulong)gid + i] = a[i];
}

struct Bn254CompressParams {
    uint n;  // number of output digests
    uint qs; // query stride, as CompressParams
};

// One Merkle layer: next[i] = permute2(prev[left(i)], prev[right(i)])[0].
kernel void bn254_compress_layer(const device uint* prev [[buffer(0)]],
                                 device uint* next [[buffer(1)]],
                                 constant Bn254W2Consts& c [[buffer(2)]],
                                 constant Bn254CompressParams& prm [[buffer(3)]],
                                 uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.n) return;
    uint x = gid / prm.qs;
    uint y = gid % prm.qs;
    ulong left = (ulong)(2 * x * prm.qs + y);
    ulong right = left + prm.qs;
    uint a[8], b[8];
    for (uint i = 0; i < 8; i++) {
        a[i] = prev[8 * left + i];
        b[i] = prev[8 * right + i];
    }
    bn254_permute2(a, b, c.rc);
    for (uint i = 0; i < 8; i++) next[8 * (ulong)gid + i] = a[i];
}

// ---- Proof-of-work grinding -----------------------------------------------------------------

struct Bn254GrindParams {
    uint state[24]; // canonical limbs of the 3 sponge elements; the one at `slot` is replaced
    uint base[8];   // canonical limbs of the packed values observed before the witness
    uint shift;     // 31 * (number of those values): the witness is packed above them
    uint slot;      // absorb slot of the packed element, below 2
    uint mask;      // 2^bits - 1
    uint start;     // first canonical witness of this batch
    uint count;     // witnesses in this batch; start + count <= BB_P
};

// A witness w is accepted when, after observing w, the next sampled BabyBear value has `bits` zero
// low bits. The transcript (MultiFieldTranscript over the width-3, rate-2 sponge) packs the
// pending values and w into element `slot` (overwrite mode), permutes once, and samples the
// canonical value of element 1 of the result modulo the BabyBear prime (its first base-p digit).
// Thread i tests the canonical witness `start + i` and records the smallest accepting one.
kernel void bn254_grind_search(constant Bn254W3Consts& c [[buffer(0)]],
                               constant Bn254GrindParams& prm [[buffer(1)]],
                               device atomic_uint* best [[buffer(2)]],
                               uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.count) return;
    uint w = prm.start + gid;
    if (atomic_load_explicit(best, memory_order_relaxed) < w) return;

    // The packed value: base | w << shift, over 8 canonical limbs (the bits do not overlap).
    uint limb = prm.shift >> 5;
    uint sh = prm.shift & 31u;
    uint lo = w << sh;
    uint hi = (sh == 0u) ? 0u : (w >> (32u - sh));
    uint canon[8];
    for (uint j = 0; j < 8; j++) {
        uint v = prm.base[j];
        if (j == limb) v |= lo;
        if (j == limb + 1) v |= hi;
        canon[j] = v;
    }
    uint r2[8];
    for (uint j = 0; j < 8; j++) r2[j] = FR_R2[j];
    uint packed[8];
    fr_mul(packed, canon, r2);

    // The state elements in Montgomery form, the one at `slot` replaced by the packed value.
    uint e[3][8];
    for (uint i = 0; i < 3; i++) {
        uint raw[8];
        for (uint j = 0; j < 8; j++) raw[j] = prm.state[8 * i + j];
        fr_mul(e[i], raw, r2);
    }
    for (uint j = 0; j < 8; j++) {
        if (prm.slot == 0u) e[0][j] = packed[j];
        if (prm.slot == 1u) e[1][j] = packed[j];
    }
    bn254_permute3(e[0], e[1], e[2], c.rc);

    // Canonical value of element 1 (Montgomery reduction by the plain 1), then its residue modulo
    // the BabyBear prime, most significant limb first.
    uint one[8];
    for (uint j = 0; j < 8; j++) one[j] = (j == 0) ? 1u : 0u;
    uint out[8];
    fr_mul(out, e[1], one);
    ulong residue = 0;
    for (uint j = 8; j > 0; j--) {
        residue = ((residue << 32) | ulong(out[j - 1])) % ulong(BB_P);
    }
    if ((uint(residue) & prm.mask) == 0u) {
        atomic_fetch_min_explicit(best, w, memory_order_relaxed);
    }
}
