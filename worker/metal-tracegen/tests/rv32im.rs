//! Byte-for-byte equality of the Metal chips and the CPU chips on random records.

mod common;

use std::ptr;

use common::*;
use openvm_circuit::{
    arch::AdapterTraceFiller,
    system::memory::offline_checker::{MemoryReadAuxRecord, MemoryWriteAuxRecord},
};
use openvm_metal_tracegen::{
    stats,
    test_hooks::{set_fail_point, FailPoint},
};
use openvm_rv32im_circuit::{adapters::*, *};
use openvm_stark_sdk::config::baby_bear_poseidon2::F;
use rand::{rngs::StdRng, Rng};

/// # Safety
/// `row` must have room for a `T` at `word`.
unsafe fn put<T>(row: &mut [u32], word: usize, value: T) {
    assert!(word * 4 + size_of::<T>() <= row.len() * 4);
    ptr::write(row.as_mut_ptr().add(word) as *mut T, value);
}

fn pc(rng: &mut StdRng) -> u32 {
    rng.random_range(0..1u32 << 30)
}

fn alu_adapter(rng: &mut StdRng, row: &mut [u32]) {
    let (ts, prev) = timestamps(rng);
    let rs2_as = rng.random_range(0..2u8);
    let rs2 = if rs2_as == 1 {
        reg(rng)
    } else {
        match rng.random_range(0..4u32) {
            0 => 0,
            1 => 0xff_ffff,
            _ => rng.random_range(0..1u32 << 24),
        }
    };
    let record = Rv32BaseAluAdapterRecord {
        from_pc: pc(rng),
        from_timestamp: ts,
        rd_ptr: reg(rng),
        rs1_ptr: reg(rng),
        rs2,
        rs2_as,
        reads_aux: [
            MemoryReadAuxRecord {
                prev_timestamp: prev[0],
            },
            MemoryReadAuxRecord {
                prev_timestamp: prev[1],
            },
        ],
        writes_aux: MemoryWriteAuxRecord {
            prev_timestamp: prev[2],
            prev_data: bytes4(rng),
        },
    };
    unsafe { put(row, 0, record) };
}

const ALU_ADAPTER: usize = <Rv32BaseAluAdapterFiller<8> as AdapterTraceFiller<F>>::WIDTH;
const LS_ADAPTER: usize = <Rv32LoadStoreAdapterFiller as AdapterTraceFiller<F>>::WIDTH;
const BRANCH_ADAPTER: usize = <Rv32BranchAdapterFiller as AdapterTraceFiller<F>>::WIDTH;
const MULT_ADAPTER: usize = <Rv32MultAdapterFiller as AdapterTraceFiller<F>>::WIDTH;

fn gen_alu(rng: &mut StdRng, _r: usize, row: &mut [u32]) {
    alu_adapter(rng, row);
    let core = BaseAluCoreRecord::<4> {
        b: bytes4(rng),
        c: bytes4(rng),
        local_opcode: rng.random_range(0..5u8),
    };
    unsafe { put(row, ALU_ADAPTER, core) };
}

fn gen_lt(rng: &mut StdRng, _r: usize, row: &mut [u32]) {
    alu_adapter(rng, row);
    let b = bytes4(rng);
    // Equal operands, and operands that differ only in some limbs, are the interesting cases.
    let mut c = if rng.random_range(0..4u32) == 0 {
        b
    } else {
        bytes4(rng)
    };
    if rng.random_range(0..3u32) == 0 {
        let keep = rng.random_range(0..4usize);
        c[keep..].copy_from_slice(&b[keep..]);
    }
    let core = LessThanCoreRecord::<4, 8> {
        b,
        c,
        local_opcode: rng.random_range(0..2u8),
    };
    unsafe { put(row, ALU_ADAPTER, core) };
}

fn gen_shift(rng: &mut StdRng, _r: usize, row: &mut [u32]) {
    alu_adapter(rng, row);
    let mut c = bytes4(rng);
    if rng.random_range(0..2u32) == 0 {
        c[0] = rng.random_range(0..40u8);
    }
    let core = ShiftCoreRecord::<4, 8> {
        b: bytes4(rng),
        c,
        local_opcode: rng.random_range(0..3u8),
    };
    unsafe { put(row, ALU_ADAPTER, core) };
}

fn gen_loadstore(rng: &mut StdRng, _r: usize, row: &mut [u32]) {
    let (ts, prev) = timestamps(rng);
    let imm: u16 = match rng.random_range(0..4u32) {
        0 => 0,
        1 => 0xffff,
        _ => rng.random(),
    };
    let imm_sign = rng.random_bool(0.5);
    // The pointer must fit `pointer_max_bits` (29).
    let ptr = match rng.random_range(0..4u32) {
        0 => 0,
        1 => (1u32 << 29) - 1,
        _ => rng.random_range(0..1u32 << 29),
    };
    let addend = imm as u32 + imm_sign as u32 * 0xffff_0000;
    let needs_write = rng.random_bool(0.7);
    let adapter = Rv32LoadStoreAdapterRecord {
        from_pc: pc(rng),
        from_timestamp: ts,
        rs1_ptr: reg(rng),
        rs1_val: ptr.wrapping_sub(addend),
        rs1_aux_record: MemoryReadAuxRecord {
            prev_timestamp: prev[0],
        },
        rd_rs2_ptr: if needs_write { reg(rng) } else { u32::MAX },
        read_data_aux: MemoryReadAuxRecord {
            prev_timestamp: prev[1],
        },
        imm,
        imm_sign,
        mem_as: rng.random_range(0..5u8),
        write_prev_timestamp: prev[2],
    };
    unsafe { put(row, 0, adapter) };
    // LOADW, LOADBU, LOADHU, STOREW, STOREH, STOREB with their legal shifts.
    let (opcode, shift) = match rng.random_range(0..6u8) {
        0 => (0u8, 0u8),
        1 => (1, rng.random_range(0..4u8)),
        2 => (2, 2 * rng.random_range(0..2u8)),
        3 => (3, 0),
        4 => (4, 2 * rng.random_range(0..2u8)),
        _ => (5, rng.random_range(0..4u8)),
    };
    let core = LoadStoreCoreRecord::<4> {
        local_opcode: opcode,
        shift_amount: shift,
        read_data: bytes4(rng),
        // A field element, so it can exceed a byte.
        prev_data: std::array::from_fn(|_| match rng.random_range(0..3u32) {
            0 => rng.random_range(0..256u32),
            1 => 0x7800_0000,
            _ => rng.random_range(0..0x7800_0001u32),
        }),
    };
    unsafe { put(row, LS_ADAPTER, core) };
}

fn branch_adapter(rng: &mut StdRng, row: &mut [u32]) {
    let (ts, prev) = timestamps(rng);
    let record = Rv32BranchAdapterRecord {
        from_pc: pc(rng),
        from_timestamp: ts,
        rs1_ptr: reg(rng),
        rs2_ptr: reg(rng),
        reads_aux: [
            MemoryReadAuxRecord {
                prev_timestamp: prev[0],
            },
            MemoryReadAuxRecord {
                prev_timestamp: prev[1],
            },
        ],
    };
    unsafe { put(row, 0, record) };
}

/// A branch offset, as a value of the field's 32-bit representation.
fn imm(rng: &mut StdRng) -> u32 {
    match rng.random_range(0..3u32) {
        0 => rng.random_range(0..1u32 << 13),
        1 => 0x7800_0001 - rng.random_range(1..1u32 << 13),
        _ => rng.random_range(0..0x7800_0001u32),
    }
}

fn pair_of_bytes(rng: &mut StdRng) -> ([u8; 4], [u8; 4]) {
    let a = bytes4(rng);
    let mut b = if rng.random_range(0..4u32) == 0 {
        a
    } else {
        bytes4(rng)
    };
    if rng.random_range(0..3u32) == 0 {
        let keep = rng.random_range(0..4usize);
        b[keep..].copy_from_slice(&a[keep..]);
    }
    (a, b)
}

fn gen_beq(rng: &mut StdRng, _r: usize, row: &mut [u32]) {
    branch_adapter(rng, row);
    let (a, b) = pair_of_bytes(rng);
    let core = BranchEqualCoreRecord::<4> {
        a,
        b,
        imm: imm(rng),
        local_opcode: rng.random_range(0..2u8),
    };
    unsafe { put(row, BRANCH_ADAPTER, core) };
}

fn gen_blt(rng: &mut StdRng, _r: usize, row: &mut [u32]) {
    branch_adapter(rng, row);
    let (a, b) = pair_of_bytes(rng);
    let core = BranchLessThanCoreRecord::<4, 8> {
        a,
        b,
        imm: imm(rng),
        local_opcode: rng.random_range(0..4u8),
    };
    unsafe { put(row, BRANCH_ADAPTER, core) };
}

fn mult_adapter(rng: &mut StdRng, row: &mut [u32]) {
    let (ts, prev) = timestamps(rng);
    let record = Rv32MultAdapterRecord {
        from_pc: pc(rng),
        from_timestamp: ts,
        rd_ptr: reg(rng),
        rs1_ptr: reg(rng),
        rs2_ptr: reg(rng),
        reads_aux: [
            MemoryReadAuxRecord {
                prev_timestamp: prev[0],
            },
            MemoryReadAuxRecord {
                prev_timestamp: prev[1],
            },
        ],
        writes_aux: MemoryWriteAuxRecord {
            prev_timestamp: prev[2],
            prev_data: bytes4(rng),
        },
    };
    unsafe { put(row, 0, record) };
}

fn gen_mul(rng: &mut StdRng, _r: usize, row: &mut [u32]) {
    mult_adapter(rng, row);
    let core = MultiplicationCoreRecord::<4, 8> {
        b: bytes4(rng),
        c: bytes4(rng),
    };
    unsafe { put(row, MULT_ADAPTER, core) };
}

fn gen_mulh(rng: &mut StdRng, _r: usize, row: &mut [u32]) {
    mult_adapter(rng, row);
    let core = MulHCoreRecord::<4, 8> {
        b: bytes4(rng),
        c: bytes4(rng),
        local_opcode: rng.random_range(0..3u8),
    };
    unsafe { put(row, MULT_ADAPTER, core) };
}

/// Heights from one row to a trace of several pages, with and without padding rows.
const ROWS: &[(usize, usize)] = &[
    (1, 1),
    (1, 4),
    (2, 2),
    (3, 4),
    (3, 8),
    (17, 32),
    (100, 128),
    (255, 256),
    (256, 256),
    (1000, 1024),
    (1025, 4096),
    (5000, 8192),
    (20_000, 32_768),
    (65_536, 65_536),
    (70_001, 131_072),
];

fn check(air: &str, gen: fn(&mut StdRng, usize, &mut [u32])) {
    let _guard = serial();
    let pair = build_pair();
    let (index, width) = pair.find(air);
    let before = stats();
    for (i, &(rows, capacity)) in ROWS.iter().enumerate() {
        compare_chip(&pair, index, width, rows, capacity, 1000 + i as u64, &gen);
    }
    let after = stats();
    assert_eq!(after.fallbacks, before.fallbacks, "{air}: GPU steps failed");
    assert_eq!(
        after.gpu_chips - before.gpu_chips,
        ROWS.len() as u64,
        "{air}: every run should use the GPU"
    );
    assert!(after.staged_chips > before.staged_chips);
    assert!(
        after.staged_chips - before.staged_chips < ROWS.len() as u64,
        "{air}: some runs should alias the trace"
    );
}

#[test]
fn air_names() {
    let _guard = serial();
    let pair = build_pair();
    for (i, name) in pair.names.iter().enumerate() {
        let w = openvm_stark_backend::p3_air::BaseAir::<F>::width(
            &*pair.cpu.inventory.airs().ext_airs()[i],
        );
        println!("{i}: {name} width {w}");
    }
}

#[test]
fn base_alu() {
    check(", BaseAluCoreAir", gen_alu);
}

#[test]
fn less_than() {
    check(", LessThanCoreAir", gen_lt);
}

#[test]
fn shift() {
    check(", ShiftCoreAir", gen_shift);
}

#[test]
fn load_store() {
    check(", LoadStoreCoreAir", gen_loadstore);
}

#[test]
fn branch_equal() {
    check(", BranchEqualCoreAir", gen_beq);
}

#[test]
fn branch_less_than() {
    check(", BranchLessThanCoreAir", gen_blt);
}

#[test]
fn multiplication() {
    check(", MultiplicationCoreAir", gen_mul);
}

#[test]
fn multiplication_high() {
    check(", MulHCoreAir", gen_mulh);
}

/// Every injected failure leaves the CPU result, the CPU's counters and no GPU leftovers.
#[test]
fn failures_fall_back_to_the_cpu() {
    let _guard = serial();
    for point in [
        FailPoint::Setup,
        FailPoint::Kernel,
        FailPoint::AfterKernel,
        FailPoint::Check,
    ] {
        let pair = build_pair();
        let (index, width) = pair.find(", BaseAluCoreAir");
        let before = stats();
        set_fail_point(point);
        // Small and large, so that the staged and the in-place paths both fail.
        for (i, &(rows, capacity)) in [(1000usize, 1024usize), (70_001, 131_072)]
            .iter()
            .enumerate()
        {
            compare_chip(&pair, index, width, rows, capacity, 7 + i as u64, &gen_alu);
        }
        set_fail_point(FailPoint::None);
        let after = stats();
        assert_eq!(after.gpu_chips, before.gpu_chips, "{point:?}");
        assert_eq!(after.fallbacks - before.fallbacks, 2, "{point:?}");
    }
}

/// The counters stay equal over several chips and rounds, as in a segment.
#[test]
fn many_chips_in_a_row_keep_equal_counters() {
    let _guard = serial();
    let pair = build_pair();
    let (alu, alu_width) = pair.find(", BaseAluCoreAir");
    let (ls, ls_width) = pair.find(", LoadStoreCoreAir");
    for round in 0..4u64 {
        compare_chip(&pair, alu, alu_width, 5000, 8192, 50 + round, &gen_alu);
        compare_chip(&pair, ls, ls_width, 5000, 8192, 60 + round, &gen_loadstore);
    }
}
