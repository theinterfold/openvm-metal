//! openvm-metal: with `OPENVM_METAL_BN254_HASH=0` the BN254 Merkle trees are hashed on the CPU
//! while the RS encodings and WHIR codewords still run on the GPU; the proof verifies, with every
//! GPU step checked against the CPU code (`OPENVM_METAL_CHECK=1`). Its own binary: both switches
//! are read once per process.
#![cfg(target_os = "macos")]

mod common;

use openvm_stark_backend::{
    prover::metal::{gpu_hasher, stats},
    test_utils::{MixtureFixture, TestFixture},
    StarkEngine, StarkProtocolConfig, SystemParams,
};
use openvm_stark_sdk::config::baby_bear_bn254_poseidon2::BabyBearBn254Poseidon2CpuEngine;

#[test]
fn bn254_trees_hashed_on_the_cpu_over_gpu_codewords() {
    let _lock = common::setup();
    std::env::set_var("OPENVM_METAL_BN254_HASH", "0");
    std::env::set_var("OPENVM_METAL_CHECK", "1");
    let engine: BabyBearBn254Poseidon2CpuEngine =
        StarkEngine::new(SystemParams::new_for_testing(16));
    assert!(gpu_hasher(engine.config().hasher()).is_none());
    let fixture = MixtureFixture::standard(12, engine.config().clone());
    let before = stats();
    let (vk, proof) = fixture.keygen_and_prove(&engine);
    let after = stats();
    engine.verify(&vk, &proof).expect("the proof verifies");
    assert!(
        after.ntt_gpu - before.ntt_gpu >= 2,
        "{before:?} -> {after:?}"
    );
    assert_eq!(after.merkle_gpu, before.merkle_gpu, "{after:?}");
    assert_eq!(after.ntt_fallback, before.ntt_fallback, "{after:?}");
}
