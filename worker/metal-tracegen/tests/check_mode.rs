//! `OPENVM_METAL_CHECK=1` replays the records on the CPU and compares rows and lookup counts. Its own
//! test binary, because the switch is read once per process.

mod common;

use std::panic::{catch_unwind, AssertUnwindSafe};

use common::*;
use openvm_circuit::system::memory::offline_checker::{MemoryReadAuxRecord, MemoryWriteAuxRecord};
use openvm_metal_tracegen::{
    stats,
    test_hooks::{set_fail_point, FailPoint},
};
use openvm_rv32im_circuit::{
    adapters::{Rv32BaseAluAdapterCols, Rv32BaseAluAdapterRecord},
    BaseAluCoreRecord,
};
use rand::{rngs::StdRng, Rng};

fn gen_alu(rng: &mut StdRng, _r: usize, row: &mut [u32]) {
    let (ts, prev) = timestamps(rng);
    let read = |prev_timestamp| MemoryReadAuxRecord { prev_timestamp };
    let adapter = Rv32BaseAluAdapterRecord {
        from_pc: rng.random_range(0..1u32 << 30),
        from_timestamp: ts,
        rd_ptr: reg(rng),
        rs1_ptr: reg(rng),
        rs2: reg(rng),
        rs2_as: 1,
        reads_aux: [read(prev[0]), read(prev[1])],
        writes_aux: MemoryWriteAuxRecord {
            prev_timestamp: prev[2],
            prev_data: bytes4(rng),
        },
    };
    let core = BaseAluCoreRecord::<4> {
        b: bytes4(rng),
        c: bytes4(rng),
        local_opcode: rng.random_range(0..5u8),
    };
    let core_at = Rv32BaseAluAdapterCols::<u8>::width();
    assert!(core_at * 4 + size_of_val(&core) <= row.len() * 4);
    // SAFETY: the adapter record fits before the core record, which fits in the row (checked).
    unsafe {
        std::ptr::write(row.as_mut_ptr().cast(), adapter);
        std::ptr::write(row.as_mut_ptr().add(core_at).cast(), core);
    }
}

#[test]
fn check_mode_compares_rows_and_counts() {
    std::env::set_var("OPENVM_METAL_CHECK", "1");
    let _guard = serial();
    // Small and large: the staged and the in-place path.
    let shapes = [(1000usize, 1024usize), (70_001, 131_072)];

    // The check passes, and leaves the rows and the counters as without it.
    let pair = build_pair();
    let (index, width) = pair.find(", BaseAluCoreAir");
    let before = stats();
    for (i, &(rows, capacity)) in shapes.iter().enumerate() {
        compare_chip(&pair, index, width, rows, capacity, i as u64, &gen_alu);
    }
    assert_eq!(stats().gpu_chips - before.gpu_chips, 2);

    for (point, expected) in [
        (FailPoint::CorruptRow, "differs in row"),
        (FailPoint::CorruptCount, "differs in range checker count"),
    ] {
        for &(rows, capacity) in &shapes {
            let pair = build_pair();
            set_fail_point(point);
            let result = catch_unwind(AssertUnwindSafe(|| {
                compare_chip(&pair, index, width, rows, capacity, 9, &gen_alu)
            }));
            set_fail_point(FailPoint::None);
            let panic = result.expect_err("the check must fail");
            let message = panic.downcast_ref::<String>().expect("a message");
            assert!(message.contains(expected), "{point:?}: {message}");
        }
    }
}
