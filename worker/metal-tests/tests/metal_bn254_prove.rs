//! openvm-metal: a whole proof with the BN254 Poseidon2 configuration (the root proof's), its RS
//! encodings, WHIR codewords and Merkle trees on the GPU. `OPENVM_METAL_CHECK=1` makes every GPU
//! step compare itself against the CPU code (and panic on a difference); the unmodified verifier
//! must accept the proof. Its own binary: the check switch is read once per process.
#![cfg(target_os = "macos")]

mod common;

use openvm_stark_backend::{
    prover::metal::{stats, test_hooks::set_fail_point, FailPoint},
    test_utils::{MixtureFixture, TestFixture},
    StarkEngine, SystemParams,
};
use openvm_stark_sdk::config::baby_bear_bn254_poseidon2::BabyBearBn254Poseidon2CpuEngine;

#[test]
fn checked_gpu_bn254_proof_verifies() {
    let _lock = common::setup();
    std::env::set_var("OPENVM_METAL_CHECK", "1");
    // Let every proof-of-work search (the test parameters grind few bits) run on the GPU.
    std::env::set_var("OPENVM_METAL_GRIND_MIN_BITS", "1");
    let engine: BabyBearBn254Poseidon2CpuEngine =
        StarkEngine::new(SystemParams::new_for_testing(16));
    let fixture = MixtureFixture::standard(12, engine.config().clone());
    let (pk, vk) = fixture.keygen(&engine);

    // Every GPU step failing in turn: the CPU code takes over and the proof still verifies.
    for fail in [
        FailPoint::None,
        FailPoint::Bn254Hash,
        FailPoint::Ntt,
        FailPoint::Stack,
    ] {
        set_fail_point(fail);
        let before = stats();
        let proof = fixture.prove(&engine, &pk);
        let after = stats();
        set_fail_point(FailPoint::None);
        engine
            .verify(&vk, &proof)
            .unwrap_or_else(|e| panic!("the proof verifies ({fail:?}): {e:?}"));
        if fail == FailPoint::None {
            // Trace commits and WHIR `g` codewords (one per WHIR round but the last) with their
            // trees, and the other GPU steps, none of them falling back.
            assert!(
                after.ntt_gpu - before.ntt_gpu >= 2,
                "{before:?} -> {after:?}"
            );
            assert!(
                after.merkle_gpu - before.merkle_gpu >= 2,
                "{before:?} -> {after:?}"
            );
            assert!(
                after.whir_gpu - before.whir_gpu >= 2,
                "{before:?} -> {after:?}"
            );
            assert!(
                after.grind_gpu > before.grind_gpu,
                "{before:?} -> {after:?}"
            );
            assert_eq!(after.grind_fallback, before.grind_fallback, "{after:?}");
            assert_eq!(after.ntt_fallback, before.ntt_fallback, "{after:?}");
            assert_eq!(after.merkle_fallback, before.merkle_fallback, "{after:?}");
            assert_eq!(after.whir_fallback, before.whir_fallback, "{after:?}");
            assert_eq!(after.stacked_fallback, before.stacked_fallback, "{after:?}");
        } else {
            assert!(
                after.ntt_fallback > before.ntt_fallback,
                "{fail:?}: {after:?}"
            );
        }
    }
}
