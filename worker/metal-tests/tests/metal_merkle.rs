//! openvm-metal: the GPU Poseidon2 and Merkle layers must equal Plonky3's, bit for bit.
#![cfg(target_os = "macos")]

mod common;

use common::{reference_layers, setup};
use openvm_stark_backend::{
    p3_symmetric::Permutation,
    prover::metal::{merkle_layers, poseidon2_permute},
};
use openvm_stark_sdk::p3_baby_bear::{default_babybear_poseidon2_16, BabyBear};
use rand::{rngs::StdRng, Rng, SeedableRng};

#[test]
fn poseidon2_matches_plonky3() {
    let _guard = setup();
    let perm = default_babybear_poseidon2_16();
    let mut rng = StdRng::seed_from_u64(1);
    let mut states: Vec<[BabyBear; 16]> = (0..4096)
        .map(|i| match i {
            0 => [BabyBear::new(0); 16],
            1 => [BabyBear::new(0x7800_0000); 16],
            _ => std::array::from_fn(|_| rng.random()),
        })
        .collect();
    let expected: Vec<_> = states.iter().map(|s| perm.permute(*s)).collect();
    poseidon2_permute(&mut states).expect("Metal is on");
    for (i, (gpu, cpu)) in states.iter().zip(&expected).enumerate() {
        assert_eq!(gpu, cpu, "state {i}");
    }
}

#[test]
fn merkle_matches_reference() {
    let _guard = setup();
    let mut rng = StdRng::seed_from_u64(2);
    // (width, log height, rows per query): widths around the rate of 8 and a wide trace.
    for (width, log_h, rpq) in [
        (1, 8, 1),
        (4, 10, 4),
        (7, 9, 2),
        (8, 10, 1),
        (9, 11, 8),
        (16, 8, 1),
        (100, 12, 4),
        (4, 16, 4),
    ] {
        let height = 1usize << log_h;
        let vals: Vec<BabyBear> = (0..width * height).map(|_| rng.random()).collect();
        let before = openvm_stark_backend::prover::metal::stats().merkle_gpu;
        let gpu = merkle_layers(&vals, width, height, rpq).expect("Metal is on");
        assert_eq!(openvm_stark_backend::prover::metal::stats().merkle_gpu, before + 1);
        let cpu = reference_layers(&vals, width, height, rpq);
        assert_eq!(gpu.len(), cpu.len(), "layer count, width {width}, height {height}");
        for (k, (g, c)) in gpu.iter().zip(&cpu).enumerate() {
            assert_eq!(g, c, "layer {k}, width {width}, height {height}, rpq {rpq}");
        }
    }
}
