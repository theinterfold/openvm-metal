// Trace generation for the rv32im chips: one thread turns one execution record into one trace row.
//
// The records are the ones the CPU executors write into the row-major trace arena: the adapter
// record starts at the row's first word and the core record at word `adapter_words`. A kernel reads
// both into registers, computes the whole row in registers and then overwrites the row, so the
// kernels run in place. Field values are Montgomery BabyBear words, as in babybear.metal.
//
// Lookup counts go to histograms with relaxed atomic adds. The sums do not depend on the order of the
// adds, so they equal the CPU chips' counters. A count that would fall outside its histogram sets
// the error word at the end of the range-check histogram; the host then discards the whole result.
//
// Helper names start with tg_ and kernels with tg_ as well, so they cannot clash with the other
// shader files, which are compiled into the same library.
#include <metal_stdlib>
using namespace metal;

constant uint TG_R2 = 1172168163u; // 2^64 mod P

// Constants of one launch.
struct TgArgs {
    ulong head_words;    // words between the start of the bound buffer and the start of row 0
    uint row0;           // first row of this launch
    uint rows;           // rows of this launch
    uint width;          // words per row
    uint adapter_words;  // columns of the adapter: the core record starts at this word
    uint ts_bits;        // timestamp_max_bits
    uint rmax;           // range_max_bits of the variable range checker
    uint rc_len;         // bins of the variable range checker histogram
    uint p0;             // kernel specific
    uint p1;
    uint bw_len;         // bins of one half of the bitwise histogram (range counts, then xor counts)
    uint rt_s1;          // second size of the range tuple checker
    uint rt_len;         // bins of the range tuple histogram
};

// F::from_u32 for any u32.
inline uint tg_mont(uint n) {
    n = n >= BB_P ? n - BB_P : n;
    n = n >= BB_P ? n - BB_P : n;
    return bb_mul(n, TG_R2);
}

// -x
inline uint tg_neg(uint x) {
    return x == 0u ? 0u : BB_P - x;
}

// x^(P-2) in Montgomery form; zero maps to zero like the CPU's `inverse` of zero.
inline uint tg_inv(uint x) {
    uint r = BB_ONE;
    // P - 2 = 0x77ffffff
    for (int bit = 30; bit >= 0; bit--) {
        r = bb_mul(r, r);
        if (((0x77ffffffu >> bit) & 1u) != 0u) {
            r = bb_mul(r, x);
        }
    }
    return r;
}

inline void tg_fail(device atomic_uint* rc, constant TgArgs& A) {
    atomic_store_explicit(&rc[A.rc_len], 1u, memory_order_relaxed);
}

// VariableRangeCheckerChip::add_count
inline void tg_rc_add(device atomic_uint* rc, constant TgArgs& A, uint value, uint bits) {
    uint idx = (1u << bits) + value - 1u;
    if (bits > A.rmax || idx >= A.rc_len) {
        tg_fail(rc, A);
        return;
    }
    atomic_fetch_add_explicit(&rc[idx], 1u, memory_order_relaxed);
}

// VariableRangeCheckerChip::decompose into `n` limbs
inline void tg_rc_decompose(device atomic_uint* rc, constant TgArgs& A, uint value, uint bits,
                            thread uint* limbs, uint n) {
    uint mask = (1u << A.rmax) - 1u;
    uint remaining = bits;
    for (uint i = 0; i < n; i++) {
        uint limb = value & mask;
        limbs[i] = limb;
        uint take = min(remaining, A.rmax);
        tg_rc_add(rc, A, limb, take);
        value >>= A.rmax;
        remaining -= take;
    }
}

// BitwiseOperationLookupChip<8>::request_range
inline void tg_bw_range(device atomic_uint* rc, device atomic_uint* bw, constant TgArgs& A, uint x, uint y) {
    uint idx = x * 256u + y;
    if (x >= 256u || y >= 256u || idx >= A.bw_len) {
        tg_fail(rc, A);
        return;
    }
    atomic_fetch_add_explicit(&bw[idx], 1u, memory_order_relaxed);
}

// BitwiseOperationLookupChip<8>::request_xor
inline void tg_bw_xor(device atomic_uint* rc, device atomic_uint* bw, constant TgArgs& A, uint x, uint y) {
    uint idx = x * 256u + y;
    if (x >= 256u || y >= 256u || idx >= A.bw_len) {
        tg_fail(rc, A);
        return;
    }
    atomic_fetch_add_explicit(&bw[A.bw_len + idx], 1u, memory_order_relaxed);
}

// RangeTupleCheckerChip<2>::add_count
inline void tg_rt_add(device atomic_uint* rc, device atomic_uint* rt, constant TgArgs& A, uint x, uint y) {
    uint idx = x * A.rt_s1 + y;
    if (y >= A.rt_s1 || idx >= A.rt_len) {
        tg_fail(rc, A);
        return;
    }
    atomic_fetch_add_explicit(&rt[idx], 1u, memory_order_relaxed);
}

// ---- Column groups of the memory offline checker ----------------------------------------------

struct TgMemBase {
    uint prev_ts;
    uint lt0;
    uint lt1;
};

struct TgMemWrite {
    TgMemBase base;
    uint prev_data[4];
};

// MemoryAuxColsFactory::fill
inline TgMemBase tg_mem_fill(device atomic_uint* rc, constant TgArgs& A, uint prev, uint ts) {
    uint limbs[2];
    tg_rc_decompose(rc, A, ts - prev - 1u, A.ts_bits, limbs, 2);
    TgMemBase m;
    m.prev_ts = tg_mont(prev);
    m.lt0 = tg_mont(limbs[0]);
    m.lt1 = tg_mont(limbs[1]);
    return m;
}

inline TgMemBase tg_mem_zero() {
    TgMemBase m;
    m.prev_ts = 0u;
    m.lt0 = 0u;
    m.lt1 = 0u;
    return m;
}

// ---- Row access ---------------------------------------------------------------------------------

inline device uint* tg_row(device uint* trace, constant TgArgs& A, uint gid) {
    return trace + (ulong(A.row0 + gid) * ulong(A.width) - A.head_words);
}

inline void tg_store(device uint* dst, thread const uint* src, uint n) {
    for (uint i = 0; i < n; i++) {
        dst[i] = src[i];
    }
}

// ---- tg_save ------------------------------------------------------------------------------------
// Copies the first `p0` words of every row of the launch to a compact buffer, so that the host can
// restore the records if a later step fails.

kernel void tg_save(device const uint* trace [[buffer(0)]],
                    constant TgArgs& A [[buffer(1)]],
                    device uint* saved [[buffer(2)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid >= A.rows) return;
    device const uint* row = trace + (ulong(A.row0 + gid) * ulong(A.width) - A.head_words);
    device uint* out = saved + ulong(gid) * ulong(A.p0);
    for (uint i = 0; i < A.p0; i++) {
        out[i] = row[i];
    }
}

// ---- Adapters -----------------------------------------------------------------------------------

// Rv32BaseAluAdapter: 19 columns, record of 40 bytes.
struct TgAluAdapterRec {
    uint from_pc;
    uint from_ts;
    uint rd_ptr;
    uint rs1_ptr;
    uint rs2;
    uchar rs2_as;
    uint rs1_prev_ts;
    uint rs2_prev_ts;
    uint w_prev_ts;
    uchar w_prev_data[4];
};

struct TgAluAdapterCols {
    uint pc;
    uint ts;
    uint rd_ptr;
    uint rs1_ptr;
    uint rs2;
    uint rs2_as;
    TgMemBase reads0;
    TgMemBase reads1;
    TgMemWrite writes;
};

inline void tg_alu_adapter(device atomic_uint* rc, device atomic_uint* bw, constant TgArgs& A,
                           thread const TgAluAdapterRec& r, thread TgAluAdapterCols& c) {
    c.pc = tg_mont(r.from_pc);
    c.ts = tg_mont(r.from_ts);
    c.rd_ptr = tg_mont(r.rd_ptr);
    c.rs1_ptr = tg_mont(r.rs1_ptr);
    c.rs2 = tg_mont(r.rs2);
    c.rs2_as = tg_mont(uint(r.rs2_as));
    c.reads0 = tg_mem_fill(rc, A, r.rs1_prev_ts, r.from_ts);
    if (r.rs2_as != 0) {
        c.reads1 = tg_mem_fill(rc, A, r.rs2_prev_ts, r.from_ts + 1u);
    } else {
        c.reads1 = tg_mem_zero();
        tg_bw_range(rc, bw, A, r.rs2 & 255u, (r.rs2 >> 8) & 255u);
    }
    for (uint i = 0; i < 4; i++) {
        c.writes.prev_data[i] = tg_mont(uint(r.w_prev_data[i]));
    }
    c.writes.base = tg_mem_fill(rc, A, r.w_prev_ts, r.from_ts + 2u);
}

// ---- Base ALU -----------------------------------------------------------------------------------

struct TgAluCoreRec {
    uchar b[4];
    uchar c[4];
    uchar local_opcode;
};

struct TgAluCoreCols {
    uint a[4];
    uint b[4];
    uint c[4];
    uint add, sub, xr, orr, andd;
};

struct TgAluRow {
    TgAluAdapterCols adapter;
    TgAluCoreCols core;
};

kernel void tg_alu(device uint* trace [[buffer(0)]],
                   constant TgArgs& A [[buffer(1)]],
                   device atomic_uint* rc [[buffer(2)]],
                   device atomic_uint* bw [[buffer(3)]],
                   device atomic_uint* rt [[buffer(4)]],
                   uint gid [[thread_position_in_grid]]) {
    if (gid >= A.rows) return;
    device uint* row = tg_row(trace, A, gid);
    TgAluAdapterRec ar = *(device const TgAluAdapterRec*)(row);
    TgAluCoreRec cr = *(device const TgAluCoreRec*)(row + A.adapter_words);

    TgAluRow out;
    tg_alu_adapter(rc, bw, A, ar, out.adapter);

    uint opc = uint(cr.local_opcode);
    uchar a[4];
    uint carry = 0u;
    for (uint i = 0; i < 4; i++) {
        uint x = uint(cr.b[i]);
        uint y = uint(cr.c[i]);
        uint z;
        if (opc == 0u) {
            uint s = x + y + carry;
            carry = s >> 8;
            z = s & 255u;
        } else if (opc == 1u) {
            uint rhs = y + carry;
            if (x >= rhs) {
                z = x - rhs;
                carry = 0u;
            } else {
                z = x + 256u - rhs;
                carry = 1u;
            }
        } else if (opc == 2u) {
            z = x ^ y;
        } else if (opc == 3u) {
            z = x | y;
        } else {
            z = x & y;
        }
        a[i] = uchar(z);
    }
    for (uint i = 0; i < 4; i++) {
        out.core.a[i] = tg_mont(uint(a[i]));
        out.core.b[i] = tg_mont(uint(cr.b[i]));
        out.core.c[i] = tg_mont(uint(cr.c[i]));
        if (opc == 0u || opc == 1u) {
            tg_bw_xor(rc, bw, A, uint(a[i]), uint(a[i]));
        } else {
            tg_bw_xor(rc, bw, A, uint(cr.b[i]), uint(cr.c[i]));
        }
    }
    out.core.add = opc == 0u ? BB_ONE : 0u;
    out.core.sub = opc == 1u ? BB_ONE : 0u;
    out.core.xr = opc == 2u ? BB_ONE : 0u;
    out.core.orr = opc == 3u ? BB_ONE : 0u;
    out.core.andd = opc == 4u ? BB_ONE : 0u;
    tg_store(row, (thread const uint*)&out, 36);
}

// ---- Less than (shares the ALU adapter) --------------------------------------------------------

struct TgLtCoreRec {
    uchar b[4];
    uchar c[4];
    uchar local_opcode;
};

struct TgLtCoreCols {
    uint b[4];
    uint c[4];
    uint cmp_result;
    uint slt, sltu;
    uint b_msb_f, c_msb_f;
    uint diff_marker[4];
    uint diff_val;
};

struct TgLtRow {
    TgAluAdapterCols adapter;
    TgLtCoreCols core;
};

kernel void tg_lt(device uint* trace [[buffer(0)]],
                  constant TgArgs& A [[buffer(1)]],
                  device atomic_uint* rc [[buffer(2)]],
                  device atomic_uint* bw [[buffer(3)]],
                  device atomic_uint* rt [[buffer(4)]],
                  uint gid [[thread_position_in_grid]]) {
    if (gid >= A.rows) return;
    device uint* row = tg_row(trace, A, gid);
    TgAluAdapterRec ar = *(device const TgAluAdapterRec*)(row);
    TgLtCoreRec cr = *(device const TgLtCoreRec*)(row + A.adapter_words);

    TgLtRow out;
    tg_alu_adapter(rc, bw, A, ar, out.adapter);

    bool is_slt = cr.local_opcode == 0;
    bool b_sign = ((cr.b[3] >> 7) == 1) && is_slt;
    bool c_sign = ((cr.c[3] >> 7) == 1) && is_slt;
    bool cmp_result = false;
    uint diff_idx = 4u;
    for (int i = 3; i >= 0; i--) {
        if (cr.b[i] != cr.c[i]) {
            cmp_result = bool((cr.b[i] < cr.c[i]) ^ b_sign ^ c_sign);
            diff_idx = uint(i);
            break;
        }
    }

    uint b_msb_f, c_msb_f;
    uint b_msb_range, c_msb_range;
    uint b3 = uint(cr.b[3]);
    uint c3 = uint(cr.c[3]);
    if (b_sign) {
        b_msb_f = tg_neg(tg_mont(256u - b3));
        b_msb_range = (b3 - 128u) & 255u;
    } else {
        b_msb_f = tg_mont(b3);
        b_msb_range = (b3 + (is_slt ? 128u : 0u)) & 255u;
    }
    if (c_sign) {
        c_msb_f = tg_neg(tg_mont(256u - c3));
        c_msb_range = (c3 - 128u) & 255u;
    } else {
        c_msb_f = tg_mont(c3);
        c_msb_range = (c3 + (is_slt ? 128u : 0u)) & 255u;
    }

    uint diff_val;
    if (diff_idx == 4u) {
        diff_val = 0u;
    } else if (diff_idx == 3u) {
        diff_val = cmp_result ? bb_sub(c_msb_f, b_msb_f) : bb_sub(b_msb_f, c_msb_f);
    } else if (cmp_result) {
        diff_val = tg_mont((uint(cr.c[diff_idx]) - uint(cr.b[diff_idx])) & 255u);
    } else {
        diff_val = tg_mont((uint(cr.b[diff_idx]) - uint(cr.c[diff_idx])) & 255u);
    }

    tg_bw_range(rc, bw, A, b_msb_range, c_msb_range);
    for (uint i = 0; i < 4; i++) {
        out.core.diff_marker[i] = 0u;
    }
    if (diff_idx != 4u) {
        // The canonical value of diff_val - 1; diff_val is a small positive number.
        uint canon = bb_mul(diff_val, 1u); // out of Montgomery form
        tg_bw_range(rc, bw, A, canon - 1u, 0u);
        out.core.diff_marker[diff_idx] = BB_ONE;
    }

    for (uint i = 0; i < 4; i++) {
        out.core.b[i] = tg_mont(uint(cr.b[i]));
        out.core.c[i] = tg_mont(uint(cr.c[i]));
    }
    out.core.cmp_result = cmp_result ? BB_ONE : 0u;
    out.core.slt = is_slt ? BB_ONE : 0u;
    out.core.sltu = is_slt ? 0u : BB_ONE;
    out.core.b_msb_f = b_msb_f;
    out.core.c_msb_f = c_msb_f;
    out.core.diff_val = diff_val;
    tg_store(row, (thread const uint*)&out, 37);
}

// ---- Shift (shares the ALU adapter) ------------------------------------------------------------

struct TgShiftCoreRec {
    uchar b[4];
    uchar c[4];
    uchar local_opcode;
};

struct TgShiftCoreCols {
    uint a[4];
    uint b[4];
    uint c[4];
    uint sll, srl, sra;
    uint bit_mul_left, bit_mul_right;
    uint b_sign;
    uint bit_shift_marker[8];
    uint limb_shift_marker[4];
    uint bit_shift_carry[4];
};

struct TgShiftRow {
    TgAluAdapterCols adapter;
    TgShiftCoreCols core;
};

kernel void tg_shift(device uint* trace [[buffer(0)]],
                     constant TgArgs& A [[buffer(1)]],
                     device atomic_uint* rc [[buffer(2)]],
                     device atomic_uint* bw [[buffer(3)]],
                     device atomic_uint* rt [[buffer(4)]],
                     uint gid [[thread_position_in_grid]]) {
    if (gid >= A.rows) return;
    device uint* row = tg_row(trace, A, gid);
    TgAluAdapterRec ar = *(device const TgAluAdapterRec*)(row);
    TgShiftCoreRec cr = *(device const TgShiftCoreRec*)(row + A.adapter_words);

    TgShiftRow out;
    tg_alu_adapter(rc, bw, A, ar, out.adapter);

    bool is_sll = cr.local_opcode == 0;
    bool is_srl = cr.local_opcode == 1;
    bool is_sra = cr.local_opcode == 2;

    uint shift = uint(cr.c[0]) % 32u;
    uint limb_shift = shift / 8u;
    uint bit_shift = shift % 8u;

    uint a[4];
    if (is_sll) {
        for (uint i = 0; i < 4; i++) {
            if (i < limb_shift) {
                a[i] = 0u;
            } else if (i > limb_shift) {
                uint high = uint(cr.b[i - limb_shift]) << bit_shift;
                uint low = uint(cr.b[i - limb_shift - 1u]) >> (8u - bit_shift);
                a[i] = (high | low) & 255u;
            } else {
                a[i] = (uint(cr.b[i - limb_shift]) << bit_shift) & 255u;
            }
        }
    } else {
        uint msb = uint(cr.b[3]) >> 7;
        uint fill = is_srl ? 0u : 255u * msb;
        for (uint i = 0; i < 4; i++) {
            a[i] = fill;
        }
        for (uint i = 0; i < 4u - limb_shift; i++) {
            uint part1 = uint(cr.b[i + limb_shift]) >> bit_shift;
            uint part2v = (i + limb_shift + 1u < 4u) ? uint(cr.b[i + limb_shift + 1u]) : fill;
            uint part2 = part2v << (8u - bit_shift);
            a[i] = (part1 | part2) & 255u;
        }
    }

    for (uint i = 0; i < 4; i += 2) {
        tg_bw_range(rc, bw, A, a[i], a[i + 1]);
    }
    // num_bits_log = log2(32) = 5
    tg_rc_add(rc, A, (uint(cr.c[0]) - bit_shift - limb_shift * 8u) >> 5, 8u - 5u);

    uint carry_arr[4];
    if (bit_shift == 0u) {
        for (uint i = 0; i < 4; i++) {
            tg_rc_add(rc, A, 0u, 0u);
            carry_arr[i] = 0u;
        }
    } else {
        for (uint i = 0; i < 4; i++) {
            uint bi = uint(cr.b[i]);
            uint carry = is_sll ? (bi >> (8u - bit_shift)) : (bi & ((1u << bit_shift) - 1u));
            tg_rc_add(rc, A, carry, bit_shift);
            carry_arr[i] = carry;
        }
    }

    for (uint i = 0; i < 4; i++) {
        out.core.bit_shift_carry[i] = tg_mont(carry_arr[i]);
        out.core.limb_shift_marker[i] = i == limb_shift ? BB_ONE : 0u;
        out.core.a[i] = tg_mont(a[i]);
        out.core.b[i] = tg_mont(uint(cr.b[i]));
        out.core.c[i] = tg_mont(uint(cr.c[i]));
    }
    for (uint i = 0; i < 8; i++) {
        out.core.bit_shift_marker[i] = i == bit_shift ? BB_ONE : 0u;
    }
    uint b_sign_val = is_sra ? (uint(cr.b[3]) >> 7) : 0u;
    out.core.b_sign = tg_mont(b_sign_val);
    if (is_sra) {
        tg_bw_xor(rc, bw, A, uint(cr.b[3]), 128u);
    }
    out.core.bit_mul_left = is_sll ? tg_mont(1u << bit_shift) : 0u;
    out.core.bit_mul_right = is_sll ? 0u : tg_mont(1u << bit_shift);
    out.core.sll = is_sll ? BB_ONE : 0u;
    out.core.srl = is_srl ? BB_ONE : 0u;
    out.core.sra = is_sra ? BB_ONE : 0u;
    tg_store(row, (thread const uint*)&out, 53);
}

// ---- Load and store ----------------------------------------------------------------------------

// Rv32LoadStoreAdapter: 23 columns, record of 36 bytes.
struct TgLsAdapterRec {
    uint from_pc;
    uint from_ts;
    uint rs1_ptr;
    uint rs1_val;
    uint rs1_prev_ts;
    uint rd_rs2_ptr;
    uint read_prev_ts;
    ushort imm;
    uchar imm_sign;
    uchar mem_as;
    uint write_prev_ts;
};

struct TgLsAdapterCols {
    uint pc;
    uint ts;
    uint rs1_ptr;
    uint rs1_data[4];
    TgMemBase rs1_aux;
    uint rd_rs2_ptr;
    TgMemBase read_aux;
    uint imm;
    uint imm_sign;
    uint mem_ptr_limbs[2];
    uint mem_as;
    TgMemBase write_aux;
    uint needs_write;
};

struct TgLsCoreRec {
    uchar local_opcode;
    uchar shift;
    uchar read_data[4];
    uint prev_data[4];
};

struct TgLsCoreCols {
    uint flags[4];
    uint is_valid;
    uint is_load;
    uint read_data[4];
    uint prev_data[4];
    uint write_data[4];
};

struct TgLsRow {
    TgLsAdapterCols adapter;
    TgLsCoreCols core;
};

// Rv32LoadStoreOpcode: LOADW, LOADBU, LOADHU, STOREW, STOREH, STOREB
kernel void tg_loadstore(device uint* trace [[buffer(0)]],
                         constant TgArgs& A [[buffer(1)]],
                         device atomic_uint* rc [[buffer(2)]],
                         device atomic_uint* bw [[buffer(3)]],
                         device atomic_uint* rt [[buffer(4)]],
                         uint gid [[thread_position_in_grid]]) {
    if (gid >= A.rows) return;
    device uint* row = tg_row(trace, A, gid);
    TgLsAdapterRec ar = *(device const TgLsAdapterRec*)(row);
    TgLsCoreRec cr = *(device const TgLsCoreRec*)(row + A.adapter_words);

    TgLsRow out;
    uint pointer_max_bits = A.p0;

    out.adapter.pc = tg_mont(ar.from_pc);
    out.adapter.ts = tg_mont(ar.from_ts);
    out.adapter.rs1_ptr = tg_mont(ar.rs1_ptr);
    for (uint i = 0; i < 4; i++) {
        out.adapter.rs1_data[i] = tg_mont((ar.rs1_val >> (8u * i)) & 255u);
    }
    bool needs_write = ar.rd_rs2_ptr != 0xffffffffu;
    out.adapter.rs1_aux = tg_mem_fill(rc, A, ar.rs1_prev_ts, ar.from_ts);
    out.adapter.rd_rs2_ptr = needs_write ? tg_mont(ar.rd_rs2_ptr) : 0u;
    out.adapter.read_aux = tg_mem_fill(rc, A, ar.read_prev_ts, ar.from_ts + 1u);
    out.adapter.imm = tg_mont(uint(ar.imm));
    out.adapter.imm_sign = tg_mont(uint(ar.imm_sign != 0));
    uint ptr = ar.rs1_val + (uint(ar.imm) + (ar.imm_sign != 0 ? 0xffff0000u : 0u));
    uint limb0 = ptr & 0xffffu;
    uint limb1 = ptr >> 16;
    out.adapter.mem_ptr_limbs[0] = tg_mont(limb0);
    out.adapter.mem_ptr_limbs[1] = tg_mont(limb1);
    out.adapter.mem_as = tg_mont(uint(ar.mem_as));
    tg_rc_add(rc, A, limb0 >> 2, 14u);
    tg_rc_add(rc, A, limb1, pointer_max_bits - 16u);
    out.adapter.needs_write = needs_write ? BB_ONE : 0u;
    if (needs_write) {
        out.adapter.write_aux = tg_mem_fill(rc, A, ar.write_prev_ts, ar.from_ts + 2u);
    } else {
        out.adapter.write_aux = tg_mem_zero();
    }

    uint opc = uint(cr.local_opcode);
    uint shift = uint(cr.shift);
    // LOADW = 0, LOADBU = 1, LOADHU = 2, STOREW = 3, STOREH = 4, STOREB = 5
    bool is_load = opc == 0u || opc == 1u || opc == 2u;
    uint write_data[4];
    uint flags[4] = {0u, 0u, 0u, 0u};
    for (uint i = 0; i < 4; i++) {
        write_data[i] = 0u;
    }
    if (opc == 0u) {
        for (uint i = 0; i < 4; i++) write_data[i] = uint(cr.read_data[i]);
        flags[0] = 2u;
    } else if (opc == 2u) {
        for (uint i = 0; i < 2; i++) write_data[i] = uint(cr.read_data[i + shift]);
        if (shift == 0u) flags[1] = 2u;
        else if (shift == 2u) flags[2] = 2u;
    } else if (opc == 1u) {
        write_data[0] = uint(cr.read_data[shift]);
        if (shift == 0u) flags[3] = 2u;
        else if (shift == 1u) flags[0] = 1u;
        else if (shift == 2u) flags[1] = 1u;
        else if (shift == 3u) flags[2] = 1u;
    } else if (opc == 3u) {
        for (uint i = 0; i < 4; i++) write_data[i] = uint(cr.read_data[i]);
        flags[3] = 1u;
    } else if (opc == 4u) {
        for (uint i = 0; i < 4; i++) {
            if (i >= shift && i < 2u + shift) {
                write_data[i] = uint(cr.read_data[i - shift]);
            } else {
                write_data[i] = cr.prev_data[i];
            }
        }
        if (shift == 0u) { flags[0] = 1u; flags[1] = 1u; }
        else if (shift == 2u) { flags[0] = 1u; flags[2] = 1u; }
    } else {
        for (uint i = 0; i < 4; i++) write_data[i] = cr.prev_data[i];
        write_data[shift & 3u] = uint(cr.read_data[0]);
        if (shift == 0u) { flags[0] = 1u; flags[3] = 1u; }
        else if (shift == 1u) { flags[1] = 1u; flags[2] = 1u; }
        else if (shift == 2u) { flags[1] = 1u; flags[3] = 1u; }
        else if (shift == 3u) { flags[2] = 1u; flags[3] = 1u; }
    }
    for (uint i = 0; i < 4; i++) {
        out.core.flags[i] = tg_mont(flags[i]);
        out.core.read_data[i] = tg_mont(uint(cr.read_data[i]));
        out.core.prev_data[i] = tg_mont(cr.prev_data[i]);
        out.core.write_data[i] = tg_mont(write_data[i]);
    }
    out.core.is_valid = BB_ONE;
    out.core.is_load = is_load ? BB_ONE : 0u;
    tg_store(row, (thread const uint*)&out, 41);
}

// ---- Branch adapter ----------------------------------------------------------------------------

// Rv32BranchAdapter: 10 columns, record of 24 bytes.
struct TgBrAdapterRec {
    uint from_pc;
    uint from_ts;
    uint rs1_ptr;
    uint rs2_ptr;
    uint rs1_prev_ts;
    uint rs2_prev_ts;
};

struct TgBrAdapterCols {
    uint pc;
    uint ts;
    uint rs1_ptr;
    uint rs2_ptr;
    TgMemBase reads0;
    TgMemBase reads1;
};

inline void tg_br_adapter(device atomic_uint* rc, constant TgArgs& A,
                          thread const TgBrAdapterRec& r, thread TgBrAdapterCols& c) {
    c.pc = tg_mont(r.from_pc);
    c.ts = tg_mont(r.from_ts);
    c.rs1_ptr = tg_mont(r.rs1_ptr);
    c.rs2_ptr = tg_mont(r.rs2_ptr);
    c.reads0 = tg_mem_fill(rc, A, r.rs1_prev_ts, r.from_ts);
    c.reads1 = tg_mem_fill(rc, A, r.rs2_prev_ts, r.from_ts + 1u);
}

// ---- Branch equal ------------------------------------------------------------------------------

struct TgBeqCoreRec {
    uchar a[4];
    uchar b[4];
    uint imm;
    uchar local_opcode;
};

struct TgBeqCoreCols {
    uint a[4];
    uint b[4];
    uint cmp_result;
    uint imm;
    uint beq, bne;
    uint diff_inv_marker[4];
};

struct TgBeqRow {
    TgBrAdapterCols adapter;
    TgBeqCoreCols core;
};

kernel void tg_beq(device uint* trace [[buffer(0)]],
                   constant TgArgs& A [[buffer(1)]],
                   device atomic_uint* rc [[buffer(2)]],
                   device atomic_uint* bw [[buffer(3)]],
                   device atomic_uint* rt [[buffer(4)]],
                   uint gid [[thread_position_in_grid]]) {
    if (gid >= A.rows) return;
    device uint* row = tg_row(trace, A, gid);
    TgBrAdapterRec ar = *(device const TgBrAdapterRec*)(row);
    TgBeqCoreRec cr = *(device const TgBeqCoreRec*)(row + A.adapter_words);

    TgBeqRow out;
    tg_br_adapter(rc, A, ar, out.adapter);

    uint diff_idx = 4u;
    for (uint i = 0; i < 4; i++) {
        if (cr.a[i] != cr.b[i]) {
            diff_idx = i;
            break;
        }
    }
    bool is_beq = cr.local_opcode == 0;
    bool cmp_result;
    uint diff_inv = 0u;
    if (diff_idx == 4u) {
        cmp_result = is_beq;
        diff_idx = 0u;
    } else {
        cmp_result = !is_beq;
        uint diff = bb_sub(tg_mont(uint(cr.a[diff_idx])), tg_mont(uint(cr.b[diff_idx])));
        diff_inv = tg_inv(diff);
    }
    for (uint i = 0; i < 4; i++) {
        out.core.a[i] = tg_mont(uint(cr.a[i]));
        out.core.b[i] = tg_mont(uint(cr.b[i]));
        out.core.diff_inv_marker[i] = i == diff_idx ? diff_inv : 0u;
    }
    out.core.cmp_result = cmp_result ? BB_ONE : 0u;
    out.core.imm = tg_mont(cr.imm);
    out.core.beq = is_beq ? BB_ONE : 0u;
    out.core.bne = is_beq ? 0u : BB_ONE;
    tg_store(row, (thread const uint*)&out, 26);
}

// ---- Branch less than --------------------------------------------------------------------------

struct TgBltCoreRec {
    uchar a[4];
    uchar b[4];
    uint imm;
    uchar local_opcode;
};

struct TgBltCoreCols {
    uint a[4];
    uint b[4];
    uint cmp_result;
    uint imm;
    uint blt, bltu, bge, bgeu;
    uint a_msb_f, b_msb_f;
    uint cmp_lt;
    uint diff_marker[4];
    uint diff_val;
};

struct TgBltRow {
    TgBrAdapterCols adapter;
    TgBltCoreCols core;
};

kernel void tg_blt(device uint* trace [[buffer(0)]],
                   constant TgArgs& A [[buffer(1)]],
                   device atomic_uint* rc [[buffer(2)]],
                   device atomic_uint* bw [[buffer(3)]],
                   device atomic_uint* rt [[buffer(4)]],
                   uint gid [[thread_position_in_grid]]) {
    if (gid >= A.rows) return;
    device uint* row = tg_row(trace, A, gid);
    TgBrAdapterRec ar = *(device const TgBrAdapterRec*)(row);
    TgBltCoreRec cr = *(device const TgBltCoreRec*)(row + A.adapter_words);

    TgBltRow out;
    tg_br_adapter(rc, A, ar, out.adapter);

    uint opc = uint(cr.local_opcode);
    // BLT = 0, BLTU = 1, BGE = 2, BGEU = 3
    bool signed_op = opc == 0u || opc == 2u;
    bool ge_op = opc == 2u || opc == 3u;
    uint a3 = uint(cr.a[3]);
    uint b3 = uint(cr.b[3]);
    bool a_sign = signed_op && a3 >= 128u;
    bool b_sign = signed_op && b3 >= 128u;

    uint diff_idx = 4u;
    for (int i = 3; i >= 0; i--) {
        if (cr.a[i] != cr.b[i]) {
            diff_idx = uint(i);
            break;
        }
    }
    bool cmp_lt;
    if (diff_idx == 4u) {
        cmp_lt = false;
    } else if (signed_op && diff_idx == 3u) {
        if (a_sign != b_sign) {
            cmp_lt = a_sign;
        } else {
            cmp_lt = cr.a[diff_idx] < cr.b[diff_idx];
        }
    } else {
        cmp_lt = cr.a[diff_idx] < cr.b[diff_idx];
    }
    bool cmp_result = ge_op ? !cmp_lt : cmp_lt;

    uint a_msb_f = a_sign ? tg_neg(tg_mont(256u - a3)) : tg_mont(a3);
    uint b_msb_f = b_sign ? tg_neg(tg_mont(256u - b3)) : tg_mont(b3);
    uint a_msb_range = a_sign ? ((a3 - 128u) & 255u) : ((a3 + (signed_op ? 128u : 0u)) & 255u);
    uint b_msb_range = b_sign ? ((b3 - 128u) & 255u) : ((b3 + (signed_op ? 128u : 0u)) & 255u);

    uint diff_val;
    uint diff_canon = 0u;
    if (diff_idx == 4u) {
        diff_val = 0u;
    } else if (diff_idx == 3u && signed_op) {
        diff_val = cmp_lt ? bb_sub(b_msb_f, a_msb_f) : bb_sub(a_msb_f, b_msb_f);
        diff_canon = bb_mul(diff_val, 1u);
    } else if (cmp_lt) {
        diff_canon = (uint(cr.b[diff_idx]) - uint(cr.a[diff_idx])) & 255u;
        diff_val = tg_mont(diff_canon);
    } else {
        diff_canon = (uint(cr.a[diff_idx]) - uint(cr.b[diff_idx])) & 255u;
        diff_val = tg_mont(diff_canon);
    }

    tg_bw_range(rc, bw, A, a_msb_range, b_msb_range);
    for (uint i = 0; i < 4; i++) {
        out.core.diff_marker[i] = 0u;
    }
    if (diff_idx != 4u) {
        tg_bw_range(rc, bw, A, diff_canon - 1u, 0u);
        out.core.diff_marker[diff_idx] = BB_ONE;
    }
    for (uint i = 0; i < 4; i++) {
        out.core.a[i] = tg_mont(uint(cr.a[i]));
        out.core.b[i] = tg_mont(uint(cr.b[i]));
    }
    out.core.cmp_result = cmp_result ? BB_ONE : 0u;
    out.core.imm = tg_mont(cr.imm);
    out.core.blt = opc == 0u ? BB_ONE : 0u;
    out.core.bltu = opc == 1u ? BB_ONE : 0u;
    out.core.bge = opc == 2u ? BB_ONE : 0u;
    out.core.bgeu = opc == 3u ? BB_ONE : 0u;
    out.core.a_msb_f = a_msb_f;
    out.core.b_msb_f = b_msb_f;
    out.core.cmp_lt = cmp_lt ? BB_ONE : 0u;
    out.core.diff_val = diff_val;
    tg_store(row, (thread const uint*)&out, 32);
}

// ---- Multiplication adapter --------------------------------------------------------------------

// Rv32MultAdapter: 18 columns, record of 36 bytes.
struct TgMulAdapterRec {
    uint from_pc;
    uint from_ts;
    uint rd_ptr;
    uint rs1_ptr;
    uint rs2_ptr;
    uint rs1_prev_ts;
    uint rs2_prev_ts;
    uint w_prev_ts;
    uchar w_prev_data[4];
};

struct TgMulAdapterCols {
    uint pc;
    uint ts;
    uint rd_ptr;
    uint rs1_ptr;
    uint rs2_ptr;
    TgMemBase reads0;
    TgMemBase reads1;
    TgMemWrite writes;
};

inline void tg_mul_adapter(device atomic_uint* rc, constant TgArgs& A,
                           thread const TgMulAdapterRec& r, thread TgMulAdapterCols& c) {
    c.pc = tg_mont(r.from_pc);
    c.ts = tg_mont(r.from_ts);
    c.rd_ptr = tg_mont(r.rd_ptr);
    c.rs1_ptr = tg_mont(r.rs1_ptr);
    c.rs2_ptr = tg_mont(r.rs2_ptr);
    c.reads0 = tg_mem_fill(rc, A, r.rs1_prev_ts, r.from_ts);
    c.reads1 = tg_mem_fill(rc, A, r.rs2_prev_ts, r.from_ts + 1u);
    for (uint i = 0; i < 4; i++) {
        c.writes.prev_data[i] = tg_mont(uint(r.w_prev_data[i]));
    }
    c.writes.base = tg_mem_fill(rc, A, r.w_prev_ts, r.from_ts + 2u);
}

// ---- Multiplication ----------------------------------------------------------------------------

struct TgMulCoreRec {
    uchar b[4];
    uchar c[4];
};

struct TgMulCoreCols {
    uint a[4];
    uint b[4];
    uint c[4];
    uint is_valid;
};

struct TgMulRow {
    TgMulAdapterCols adapter;
    TgMulCoreCols core;
};

kernel void tg_mul(device uint* trace [[buffer(0)]],
                   constant TgArgs& A [[buffer(1)]],
                   device atomic_uint* rc [[buffer(2)]],
                   device atomic_uint* bw [[buffer(3)]],
                   device atomic_uint* rt [[buffer(4)]],
                   uint gid [[thread_position_in_grid]]) {
    if (gid >= A.rows) return;
    device uint* row = tg_row(trace, A, gid);
    TgMulAdapterRec ar = *(device const TgMulAdapterRec*)(row);
    TgMulCoreRec cr = *(device const TgMulCoreRec*)(row + A.adapter_words);

    TgMulRow out;
    tg_mul_adapter(rc, A, ar, out.adapter);

    uint carry_prev = 0u;
    for (uint i = 0; i < 4; i++) {
        uint res = carry_prev;
        for (uint j = 0; j <= i; j++) {
            res += uint(cr.b[j]) * uint(cr.c[i - j]);
        }
        uint carry = res >> 8;
        uint a = res & 255u;
        tg_rt_add(rc, rt, A, a, carry);
        out.core.a[i] = tg_mont(a);
        out.core.b[i] = tg_mont(uint(cr.b[i]));
        out.core.c[i] = tg_mont(uint(cr.c[i]));
        carry_prev = carry;
    }
    out.core.is_valid = BB_ONE;
    tg_store(row, (thread const uint*)&out, 31);
}

// ---- Multiplication high -----------------------------------------------------------------------

struct TgMulhCoreRec {
    uchar b[4];
    uchar c[4];
    uchar local_opcode;
};

struct TgMulhCoreCols {
    uint a[4];
    uint b[4];
    uint c[4];
    uint a_mul[4];
    uint b_ext;
    uint c_ext;
    uint mulh, mulhsu, mulhu;
};

struct TgMulhRow {
    TgMulAdapterCols adapter;
    TgMulhCoreCols core;
};

kernel void tg_mulh(device uint* trace [[buffer(0)]],
                    constant TgArgs& A [[buffer(1)]],
                    device atomic_uint* rc [[buffer(2)]],
                    device atomic_uint* bw [[buffer(3)]],
                    device atomic_uint* rt [[buffer(4)]],
                    uint gid [[thread_position_in_grid]]) {
    if (gid >= A.rows) return;
    device uint* row = tg_row(trace, A, gid);
    TgMulAdapterRec ar = *(device const TgMulAdapterRec*)(row);
    TgMulhCoreRec cr = *(device const TgMulhCoreRec*)(row + A.adapter_words);

    TgMulhRow out;
    tg_mul_adapter(rc, A, ar, out.adapter);

    uint opc = uint(cr.local_opcode);
    // MULH = 0, MULHSU = 1, MULHU = 2
    uint x[4];
    uint y[4];
    for (uint i = 0; i < 4; i++) {
        x[i] = uint(cr.b[i]);
        y[i] = uint(cr.c[i]);
    }

    uint mul[4];
    uint carry[8];
    for (uint i = 0; i < 4; i++) {
        mul[i] = 0u;
        carry[i] = 0u;
        carry[4 + i] = 0u;
    }
    for (uint i = 0; i < 4; i++) {
        if (i > 0) mul[i] = carry[i - 1];
        for (uint j = 0; j <= i; j++) {
            mul[i] += x[j] * y[i - j];
        }
        carry[i] = mul[i] >> 8;
        mul[i] &= 255u;
    }
    uint x_ext = (x[3] >> 7) * (opc == 2u ? 0u : 255u);
    uint y_ext = (y[3] >> 7) * (opc == 0u ? 255u : 0u);
    uint x_prefix = 0u;
    uint y_prefix = 0u;
    uint mulh[4];
    for (uint i = 0; i < 4; i++) {
        x_prefix += x[i];
        y_prefix += y[i];
        // carry[NUM_LIMBS + i - 1]; for i = 0 this is the last carry of the low half
        uint v = carry[3 + i];
        v += x_prefix * y_ext + y_prefix * x_ext;
        for (uint j = i + 1; j < 4; j++) {
            v += x[j] * y[4 + i - j];
        }
        carry[4 + i] = v >> 8;
        mulh[i] = v & 255u;
    }

    for (uint i = 0; i < 4; i++) {
        tg_rt_add(rc, rt, A, mul[i], carry[i]);
        tg_rt_add(rc, rt, A, mulh[i], carry[4 + i]);
    }
    if (opc != 2u) {
        uint b_mask = x_ext == 0u ? 0u : 128u;
        uint c_mask = y_ext == 0u ? 0u : 128u;
        tg_bw_range(rc, bw, A, (x[3] - b_mask) << 1, (y[3] - c_mask) << (opc == 0u ? 1u : 0u));
    }
    for (uint i = 0; i < 4; i++) {
        out.core.a[i] = tg_mont(mulh[i]);
        out.core.b[i] = tg_mont(x[i]);
        out.core.c[i] = tg_mont(y[i]);
        out.core.a_mul[i] = tg_mont(mul[i]);
    }
    out.core.b_ext = tg_mont(x_ext);
    out.core.c_ext = tg_mont(y_ext);
    out.core.mulh = opc == 0u ? BB_ONE : 0u;
    out.core.mulhsu = opc == 1u ? BB_ONE : 0u;
    out.core.mulhu = opc == 2u ? BB_ONE : 0u;
    tg_store(row, (thread const uint*)&out, 39);
}
