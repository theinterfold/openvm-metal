// Proof-of-work grinding for the BabyBear Poseidon2 duplex transcript (rate 8, width 16).
//
// A witness w is accepted when, after observing w, the next sampled word has `bits` zero low bits
// in its canonical form. For this sponge that sample is word 7 of one permutation of the state
// whose absorb slot holds w, whether or not that slot was the last free rate slot, so one
// permutation tests one witness. Thread i tests the canonical witness `start + i` and records the
// smallest accepting one.

// R^2 mod P: bb_mul(x, GRIND_R2) is the Montgomery form of the canonical value x.
constant uint GRIND_R2 = 0x45dddde3u;

struct GrindParams {
    uint state[16]; // Montgomery words of the sponge state; the word at `slot` is replaced
    uint slot;      // absorb slot of the witness, below 8
    uint mask;      // 2^bits - 1
    uint start;     // first canonical witness of this batch
    uint count;     // witnesses in this batch; start + count <= P
};

kernel void grind_search(constant P2Consts& c [[buffer(0)]],
                         constant GrindParams& prm [[buffer(1)]],
                         device atomic_uint* best [[buffer(2)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= prm.count) return;
    uint w = prm.start + gid;
    // A smaller witness was already found: this one cannot be the smallest.
    if (atomic_load_explicit(best, memory_order_relaxed) < w) return;
    uint s[16];
    for (uint i = 0; i < 16; i++) s[i] = prm.state[i];
    s[prm.slot] = bb_mul(w, GRIND_R2);
    p2_permute(s, c);
    // The canonical value of word 7: Montgomery reduction of the stored word.
    uint sample = bb_mul(s[7], 1u);
    if ((sample & prm.mask) == 0u) {
        atomic_fetch_min_explicit(best, w, memory_order_relaxed);
    }
}
