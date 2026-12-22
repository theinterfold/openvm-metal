//! Shared set-up of the tests: a CPU chip complex and a Metal one over the same config, random
//! records, and byte-for-byte comparison of the traces and the lookup counters.

#![allow(dead_code)]

use std::sync::{atomic::Ordering::Relaxed, Mutex, MutexGuard};

use openvm_circuit::{
    arch::{AirInventory, MatrixRecordArena, VmBuilder, VmChipComplex, VmCircuitConfig},
    system::SystemChipInventory,
};
use openvm_circuit_primitives::{
    bitwise_op_lookup::SharedBitwiseOperationLookupChip, range_tuple::SharedRangeTupleCheckerChip,
    var_range::SharedVariableRangeCheckerChip,
};
use openvm_cpu_backend::CpuBackend;
use openvm_metal_tracegen::SdkVmMetalBuilder;
use openvm_sdk_config::{SdkVmConfig, SdkVmCpuBuilder};
use openvm_stark_backend::{p3_air::BaseAir, p3_matrix::Matrix, prover::AirProvingContext};
use openvm_stark_sdk::config::baby_bear_poseidon2::{
    BabyBearPoseidon2Config, BabyBearPoseidon2CpuEngine, F,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

pub type SC = BabyBearPoseidon2Config;
pub type Engine = BabyBearPoseidon2CpuEngine;
pub type Complex = VmChipComplex<SC, MatrixRecordArena<F>, CpuBackend<SC>, SystemChipInventory<SC>>;

/// The tests share the process-wide failure switch and the Metal context's statistics.
static SERIAL: Mutex<()> = Mutex::new(());

pub fn serial() -> MutexGuard<'static, ()> {
    SERIAL.lock().unwrap_or_else(|e| e.into_inner())
}

pub struct Pair {
    pub cpu: Complex,
    pub metal: Complex,
    /// The AIR names in insertion order, one per chip of the inventory.
    pub names: Vec<String>,
}

pub fn build_pair() -> Pair {
    // Before the Metal context exists: the tests run the GPU on traces of any height.
    static INIT: std::sync::Once = std::sync::Once::new();
    INIT.call_once(|| std::env::set_var("OPENVM_METAL_MIN_LEN", "1"));
    let config = SdkVmConfig::riscv32();
    let airs = || -> AirInventory<SC> { config.create_airs().unwrap() };
    let cpu =
        VmBuilder::<Engine>::create_chip_complex(&SdkVmCpuBuilder, &config, airs(), &()).unwrap();
    let metal =
        VmBuilder::<Engine>::create_chip_complex(&SdkVmMetalBuilder, &config, airs(), &()).unwrap();
    let names = cpu
        .inventory
        .airs()
        .ext_airs()
        .iter()
        .map(|air| air.name())
        .collect();
    assert_eq!(cpu.inventory.chips().len(), metal.inventory.chips().len());
    Pair { cpu, metal, names }
}

impl Pair {
    /// The chip index and the width of the AIR whose name contains `name`.
    pub fn find(&self, name: &str) -> (usize, usize) {
        let matches: Vec<_> = self
            .names
            .iter()
            .enumerate()
            .filter(|(_, n)| n.contains(name))
            .collect();
        assert_eq!(matches.len(), 1, "AIR {name:?} in {:?}", self.names);
        let (i, _) = matches[0];
        let width = BaseAir::<F>::width(&*self.cpu.inventory.airs().ext_airs()[i]);
        (i, width)
    }
}

/// A copy of the records of `arena`.
pub fn clone_arena(arena: &MatrixRecordArena<F>) -> MatrixRecordArena<F> {
    let mut copy = MatrixRecordArena::<F>::with_capacity(0, arena.width);
    copy.trace_buffer = arena.trace_buffer.clone();
    copy.trace_offset = arena.trace_offset;
    copy
}

use openvm_circuit::arch::Arena;

/// An arena of `capacity` rows with `rows` random records written by `gen`.
pub fn random_arena(
    rng: &mut StdRng,
    width: usize,
    rows: usize,
    capacity: usize,
    gen: &dyn Fn(&mut StdRng, usize, &mut [u32]),
) -> MatrixRecordArena<F> {
    let mut arena = MatrixRecordArena::<F>::with_capacity(capacity, width);
    assert!(arena.trace_buffer.len() >= rows * width);
    // SAFETY: `F` is a `repr(transparent)` Montgomery `u32`.
    let words: &mut [u32] = unsafe {
        std::slice::from_raw_parts_mut(
            arena.trace_buffer.as_mut_ptr() as *mut u32,
            arena.trace_buffer.len(),
        )
    };
    for (r, row) in words.chunks_exact_mut(width).take(rows).enumerate() {
        gen(rng, r, row);
    }
    arena.trace_offset = rows * width;
    arena
}

pub struct Counters {
    pub range: Vec<u32>,
    pub bitwise_range: Vec<u32>,
    pub bitwise_xor: Vec<u32>,
    pub tuple: Vec<u32>,
}

pub fn counters(complex: &Complex) -> Counters {
    let range = complex
        .inventory
        .find_chip::<SharedVariableRangeCheckerChip>()
        .next()
        .unwrap();
    let bitwise = complex
        .inventory
        .find_chip::<SharedBitwiseOperationLookupChip<8>>()
        .next();
    let tuple = complex
        .inventory
        .find_chip::<SharedRangeTupleCheckerChip<2>>()
        .next();
    Counters {
        range: range.count.iter().map(|c| c.load(Relaxed)).collect(),
        bitwise_range: bitwise.map_or(vec![], |b| {
            b.count_range.iter().map(|c| c.load(Relaxed)).collect()
        }),
        bitwise_xor: bitwise.map_or(vec![], |b| {
            b.count_xor.iter().map(|c| c.load(Relaxed)).collect()
        }),
        tuple: tuple.map_or(vec![], |t| {
            t.count.iter().map(|c| c.load(Relaxed)).collect()
        }),
    }
}

fn first_diff(a: &[u32], b: &[u32]) -> Option<usize> {
    a.iter().zip(b).position(|(x, y)| x != y)
}

pub fn assert_counters_equal(cpu: &Counters, metal: &Counters, what: &str) {
    for (name, a, b) in [
        ("range checker", &cpu.range, &metal.range),
        ("bitwise range", &cpu.bitwise_range, &metal.bitwise_range),
        ("bitwise xor", &cpu.bitwise_xor, &metal.bitwise_xor),
        ("range tuple", &cpu.tuple, &metal.tuple),
    ] {
        assert_eq!(a.len(), b.len(), "{what}: {name} length");
        if let Some(i) = first_diff(a, b) {
            panic!("{what}: {name} counter {i}: cpu {} metal {}", a[i], b[i]);
        }
    }
}

pub fn words(ctx: &AirProvingContext<CpuBackend<SC>>) -> &[u32] {
    let values = &ctx.common_main.values;
    // SAFETY: `F` is a `repr(transparent)` Montgomery `u32`.
    unsafe { std::slice::from_raw_parts(values.as_ptr() as *const u32, values.len()) }
}

/// Runs chip `index` of both complexes on equal arenas and compares traces and counters.
pub fn compare_chip(
    pair: &Pair,
    index: usize,
    width: usize,
    rows: usize,
    capacity: usize,
    seed: u64,
    gen: &dyn Fn(&mut StdRng, usize, &mut [u32]),
) {
    let mut rng = StdRng::seed_from_u64(seed);
    let arena = random_arena(&mut rng, width, rows, capacity, gen);
    let copy = clone_arena(&arena);
    let what = format!("{} rows {rows} capacity {capacity}", pair.names[index]);
    let cpu_ctx = pair.cpu.inventory.chips()[index].generate_proving_ctx(arena);
    let metal_ctx = pair.metal.inventory.chips()[index].generate_proving_ctx(copy);
    assert_eq!(
        cpu_ctx.common_main.height(),
        metal_ctx.common_main.height(),
        "{what}: height"
    );
    assert_eq!(
        cpu_ctx.public_values, metal_ctx.public_values,
        "{what}: public values"
    );
    let (a, b) = (words(&cpu_ctx), words(&metal_ctx));
    assert_eq!(a.len(), b.len());
    if let Some(i) = first_diff(a, b) {
        panic!(
            "{what}: trace word {i} (row {}, column {}): cpu {:#x} metal {:#x}",
            i / width,
            i % width,
            a[i],
            b[i]
        );
    }
    assert_counters_equal(&counters(&pair.cpu), &counters(&pair.metal), &what);
}

/// A byte with many zeros, ones and 0xff, which exercise carries, signs and equalities.
pub fn byte(rng: &mut StdRng) -> u8 {
    match rng.random_range(0..8u32) {
        0 => 0,
        1 => 0xff,
        2 => 0x80,
        3 => 0x7f,
        4 => 1,
        _ => rng.random(),
    }
}

pub fn bytes4(rng: &mut StdRng) -> [u8; 4] {
    [byte(rng), byte(rng), byte(rng), byte(rng)]
}

/// A timestamp and previous timestamps of the accesses at `ts`, `ts + 1`, `ts + 2`.
pub fn timestamps(rng: &mut StdRng) -> (u32, [u32; 3]) {
    let ts = match rng.random_range(0..6u32) {
        0 => 3,
        1 => (1 << 29) - 4,
        _ => rng.random_range(3..(1u32 << 29) - 4),
    };
    let prev = |rng: &mut StdRng, at: u32| match rng.random_range(0..4u32) {
        0 => at - 1,
        1 => 0,
        _ => rng.random_range(0..at),
    };
    let p = [prev(rng, ts), prev(rng, ts + 1), prev(rng, ts + 2)];
    (ts, p)
}

/// A register pointer.
pub fn reg(rng: &mut StdRng) -> u32 {
    4 * rng.random_range(0..32u32)
}
