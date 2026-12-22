//! openvm-metal: a Metal failure in the GPU zerocheck (buffers, the PLE fold, an MLE fold in the
//! first or a middle round, the hand-off to the CPU) must leave a valid proof: the CPU rebuilds the
//! folded traces from the untouched traces and the challenges seen so far. Without
//! `OPENVM_METAL_CHECK`, so the rebuild itself is what the proof relies on. One test, because the
//! injected failure is global to the process.
#![cfg(target_os = "macos")]

mod common;

use openvm_stark_backend::{
    prover::metal::{
        stats,
        test_hooks::{set_fail_point, set_fail_skip},
        FailPoint,
    },
    test_utils::{MixtureFixture, TestFixture},
    StarkEngine, SystemParams,
};
use openvm_stark_sdk::config::baby_bear_poseidon2::{
    BabyBearPoseidon2Config, BabyBearPoseidon2CpuEngine,
};

type Engine = BabyBearPoseidon2CpuEngine;

fn prove_verify<Fx: TestFixture<BabyBearPoseidon2Config>>(
    e: &Engine,
    fx: &Fx,
    point: FailPoint,
    skip: u64,
    name: &str,
) {
    let (pk, vk) = fx.keygen(e);
    set_fail_skip(skip);
    set_fail_point(point);
    let before = stats();
    let proof = fx.prove(e, &pk);
    set_fail_point(FailPoint::None);
    set_fail_skip(0);
    let after = stats();
    e.verify(&vk, &proof)
        .unwrap_or_else(|err| panic!("{name} ({point:?} after {skip}): invalid proof: {err:?}"));
    let failed = point != FailPoint::None;
    assert_eq!(
        after.zerocheck_fallback - before.zerocheck_fallback,
        u64::from(failed),
        "{name} ({point:?} after {skip}): fallbacks"
    );
    // The GPU ran the folds up to the failure; a failure in the buffers or the PLE fold means no
    // trace ever went to the GPU.
    let early = matches!(point, FailPoint::ZerocheckSetup)
        || (point == FailPoint::ZerocheckFold && skip == 0);
    assert_eq!(
        after.zerocheck_gpu > before.zerocheck_gpu,
        !early,
        "{name} ({point:?} after {skip}): GPU traces"
    );
}

#[test]
fn zerocheck_failures_leave_valid_proofs() {
    // The CPU must rebuild its state from the traces, not take the one the check mode keeps.
    std::env::set_var("OPENVM_METAL_CHECK", "0");
    std::env::set_var("OPENVM_METAL_ZEROCHECK_MIN_ROWS", "1");
    // No early hand-off: every round, and the last one, is on the GPU.
    std::env::set_var("OPENVM_METAL_ZEROCHECK_HANDOFF_LOG", "0");
    let _lock = common::setup();
    let e = Engine::new(SystemParams::new_for_testing(16));
    let fx = MixtureFixture::standard(12, e.config().clone());
    let logup = common::LogupFixture {
        logup: vec![(41, 10), (6, 9), (6, 2), (7, 0)],
        self_interaction: vec![(5, 8), (3, 1)],
        seed: 11,
    };
    for (point, skip) in [
        (FailPoint::None, 0),
        (FailPoint::ZerocheckSetup, 0),
        // Visit 0 is the PLE fold, visit k the fold of round k.
        (FailPoint::ZerocheckFold, 0),
        (FailPoint::ZerocheckFold, 1),
        (FailPoint::ZerocheckFold, 4),
        (FailPoint::ZerocheckHandoff, 0),
        (FailPoint::ZerocheckRound0, 0),
    ] {
        prove_verify(&e, &fx, point, skip, "mixture 2^12");
        prove_verify(&e, &logup, point, skip, "logup");
    }
}
