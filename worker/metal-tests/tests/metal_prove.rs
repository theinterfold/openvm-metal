//! openvm-metal: a whole proof with the row-major CPU prover, its RS encodings and WHIR steps on
//! the GPU. `OPENVM_METAL_CHECK=1` makes every GPU step compare itself against the CPU code (and
//! panic on a difference); the proof must then verify. Its own binary: the check switch is read
//! once per process.
#![cfg(target_os = "macos")]

mod common;

use openvm_stark_backend::{
    prover::metal::{stats, test_hooks::set_fail_point, FailPoint},
    test_utils::{MixtureFixture, TestFixture},
    StarkEngine, SystemParams,
};
use openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2CpuEngine;

#[test]
fn checked_gpu_proof_verifies() {
    let _lock = common::setup();
    std::env::set_var("OPENVM_METAL_CHECK", "1");
    std::env::set_var("OPENVM_METAL_MIN_LEN", "64");
    let engine: BabyBearPoseidon2CpuEngine = StarkEngine::new(SystemParams::new_for_testing(16));
    let fixture = MixtureFixture::standard(12, engine.config().clone());

    let before = stats();
    let (vk, proof) = fixture.keygen_and_prove(&engine);
    let after = stats();
    engine.verify(&vk, &proof).expect("the proof verifies");

    // Trace commits and WHIR `g` codewords (one per WHIR round but the last) on the GPU, plus the
    // MLE conversion and the `w_evals` updates.
    assert!(
        after.ntt_gpu - before.ntt_gpu >= 2,
        "{before:?} -> {after:?}"
    );
    assert!(
        after.whir_gpu - before.whir_gpu >= 2,
        "{before:?} -> {after:?}"
    );
    assert!(
        after.merkle_gpu - before.merkle_gpu >= 2,
        "{before:?} -> {after:?}"
    );
    // Every interaction trace there has rotations, a cached or preprocessed part, or few rows:
    // its GKR input stays on the CPU (and is checked against the original CPU code).
    assert_eq!(after.gkr_input_gpu, before.gkr_input_gpu, "{after:?}");
    assert_eq!(after.gkr_input_fallback, before.gkr_input_fallback, "{after:?}");
    // Round 0 and the height groups of the stacked reduction, over the common main matrix.
    assert!(
        after.stacked_gpu - before.stacked_gpu >= 2,
        "{before:?} -> {after:?}"
    );
    assert_eq!(after.stacked_fallback, before.stacked_fallback, "{after:?}");
    assert_eq!(after.ntt_fallback, before.ntt_fallback, "{after:?}");
    assert_eq!(after.whir_fallback, before.whir_fallback, "{after:?}");
    assert_eq!(after.merkle_fallback, before.merkle_fallback, "{after:?}");
}

/// The GKR input of degree-2 interaction traces on the GPU, beside CPU traces (rotations, a lifted
/// short trace) in the same input; checked fraction by fraction against the CPU evaluation. Then
/// the same proof with every GPU part failing after it wrote: the CPU rewrites them.
#[test]
fn checked_gpu_gkr_input_proof_verifies() {
    let _lock = common::setup();
    std::env::set_var("OPENVM_METAL_CHECK", "1");
    let engine: BabyBearPoseidon2CpuEngine = StarkEngine::new(SystemParams::new_for_testing(16));
    let fixture = common::LogupFixture {
        // Two GPU traces; a 4-row trace that is lifted to 16 rows and stays on the CPU.
        logup: vec![(41, 10), (6, 9), (6, 2)],
        self_interaction: vec![(5, 8)],
        seed: 7,
    };
    for fail in [false, true] {
        if fail {
            set_fail_point(FailPoint::GkrInputTrace);
        }
        let before = stats();
        let (vk, proof) = fixture.keygen_and_prove(&engine);
        let after = stats();
        set_fail_point(FailPoint::None);
        engine.verify(&vk, &proof).expect("the proof verifies");
        assert_eq!(after.gkr_gpu - before.gkr_gpu, 1, "{before:?} -> {after:?}");
        if fail {
            assert_eq!(after.gkr_input_gpu, before.gkr_input_gpu, "{after:?}");
            assert!(after.gkr_input_fallback - before.gkr_input_fallback >= 2, "{after:?}");
        } else {
            assert_eq!(after.gkr_input_gpu - before.gkr_input_gpu, 2, "{before:?} -> {after:?}");
            assert_eq!(after.gkr_input_fallback, before.gkr_input_fallback, "{after:?}");
        }
    }
}

/// Negative control for the check: a GPU fraction changed after the GPU wrote it must stop the
/// proof with the check's panic.
#[test]
fn checked_gpu_gkr_input_catches_a_wrong_fraction() {
    let _lock = common::setup();
    std::env::set_var("OPENVM_METAL_CHECK", "1");
    let engine: BabyBearPoseidon2CpuEngine = StarkEngine::new(SystemParams::new_for_testing(16));
    let fixture = common::LogupFixture {
        logup: vec![(6, 9)],
        self_interaction: vec![],
        seed: 11,
    };
    set_fail_point(FailPoint::GkrInputCorrupt);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        fixture.keygen_and_prove(&engine)
    }));
    set_fail_point(FailPoint::None);
    let payload = result.err().expect("the check stops the proof");
    let message = payload
        .downcast_ref::<String>()
        .map(String::as_str)
        .or_else(|| payload.downcast_ref::<&str>().copied())
        .unwrap_or_default();
    assert!(message.contains("gkr_input_metal_check"), "{message}");
}
