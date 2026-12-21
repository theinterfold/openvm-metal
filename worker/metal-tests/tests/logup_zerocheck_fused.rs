//! openvm-metal: the fused zerocheck/LogUp pass of the row-major CPU prover. With
//! `OPENVM_METAL_CHECK=1` every round-0 polynomial and MLE-round evaluation compares itself with
//! the original code (and panics on a difference); the proofs must verify, also with the original
//! code alone. (Two proofs of the same input differ anyway: the parallel proof-of-work search
//! returns any witness.) Its own binary: the check switch is read once per process.

mod common;

use std::time::Instant;

use openvm_stark_backend::{
    test_utils::{test_system_params_small, MixtureFixture, TestFixture},
    StarkEngine, SystemParams,
};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::{BabyBearPoseidon2Config, BabyBearPoseidon2CpuEngine},
    openvm_cpu_backend::logup_zerocheck::fused::{fused_stats, set_reference_only, FusedStats},
};

type Engine = BabyBearPoseidon2CpuEngine;

fn engine(l_skip: usize, log_height: usize, max_degree: usize) -> Engine {
    let mut params = test_system_params_small(l_skip, log_height - l_skip, 4);
    params.max_constraint_degree = max_degree;
    StarkEngine::new(params)
}

fn diff(a: FusedStats, b: FusedStats) -> FusedStats {
    FusedStats {
        round0_fused: b.round0_fused - a.round0_fused,
        round0_reference: b.round0_reference - a.round0_reference,
        mle_fused: b.mle_fused - a.mle_fused,
        mle_reference: b.mle_reference - a.mle_reference,
    }
}

/// Proves with the fused pass (checked against the original code), then with the original code
/// alone; both proofs verify and the path counters show which code ran.
fn fused_and_reference<Fx: TestFixture<BabyBearPoseidon2Config>>(
    engine: &Engine,
    fixture: &Fx,
    name: &str,
) {
    let (pk, vk) = fixture.keygen(engine);
    let before = fused_stats();
    let proof = fixture.prove(engine, &pk);
    let fused = diff(before, fused_stats());
    engine
        .verify(&vk, &proof)
        .expect("the fused proof verifies");
    assert!(fused.round0_fused > 0, "{name}: {fused:?}");
    assert_eq!(fused.round0_reference, 0, "{name}: {fused:?}");
    assert_eq!(fused.mle_reference, 0, "{name}: {fused:?}");

    set_reference_only(true);
    let before = fused_stats();
    let reference_proof = fixture.prove(engine, &pk);
    let reference = diff(before, fused_stats());
    set_reference_only(false);
    engine
        .verify(&vk, &reference_proof)
        .expect("the reference proof verifies");
    assert_eq!(reference.round0_fused, 0, "{name}: {reference:?}");
    assert_eq!(reference.mle_fused, 0, "{name}: {reference:?}");
    assert_eq!(
        reference.round0_reference, fused.round0_fused,
        "{name}: {fused:?} {reference:?}"
    );
    assert_eq!(
        reference.mle_reference, fused.mle_fused,
        "{name}: {fused:?} {reference:?}"
    );
}

#[test]
fn fused_pass_matches_the_original_code() {
    let _lock = common::setup();
    std::env::set_var("OPENVM_METAL_CHECK", "1");

    // Rotations, cached and preprocessed parts, interactions; l_skip 4, degree 4.
    let e = Engine::new(SystemParams::new_for_testing(16));
    for log_height in [12, 4, 3] {
        let fx = MixtureFixture::standard(log_height, e.config().clone());
        fused_and_reference(&e, &fx, &format!("mixture 2^{log_height}"));
    }
    // Degree-2 interaction traces (LogUp needs 2 of 4 cosets), lifted short traces down to one
    // row, rotations.
    let logup = common::LogupFixture {
        logup: vec![(41, 10), (6, 9), (6, 2), (7, 0)],
        self_interaction: vec![(5, 8), (3, 1)],
        seed: 11,
    };
    fused_and_reference(&e, &logup, "logup l_skip 4");
    // App-like degree 3 and l_skip 2 / 3 (recursion-like small skip domains).
    for (l_skip, degree) in [(4, 3), (2, 4), (3, 3), (2, 3)] {
        let e = engine(l_skip, 14, degree);
        fused_and_reference(
            &e,
            &logup,
            &format!("logup l_skip {l_skip} degree {degree}"),
        );
        let fx = MixtureFixture::standard(9, e.config().clone());
        fused_and_reference(&e, &fx, &format!("mixture l_skip {l_skip} degree {degree}"));
    }
}

/// Whole-proof time with the fused pass and with the original code (no check), for a rough
/// comparison: `cargo test --release --test logup_zerocheck_fused -- --ignored --nocapture`.
#[test]
#[ignore]
fn fused_pass_timing() {
    let _lock = common::setup();
    let e = Engine::new(SystemParams::new_for_testing(20));
    let fx = common::LogupFixture {
        logup: vec![(64, 18), (32, 17)],
        self_interaction: vec![(16, 18)],
        seed: 3,
    };
    let (pk, vk) = fx.keygen(&e);
    for reference in [false, true, false, true] {
        set_reference_only(reference);
        let start = Instant::now();
        let proof = fx.prove(&e, &pk);
        let took = start.elapsed();
        e.verify(&vk, &proof).expect("verifies");
        println!("reference_only={reference}: {took:?}");
    }
    set_reference_only(false);
}
