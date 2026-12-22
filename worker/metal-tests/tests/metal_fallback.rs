//! openvm-metal: when a Metal step fails, the CPU code must take over and give exactly the CPU
//! result, including after the GPU GKR already sampled challenges. One test, because the injected
//! failure is global to the process.
#![cfg(target_os = "macos")]

use openvm_stark_backend::{
    p3_matrix::dense::RowMajorMatrix,
    prover::{
        fractional_sumcheck_gkr::{
            fractional_sumcheck_cpu, fractional_sumcheck_input, Frac, GkrInputEvals,
        },
        metal::{
            merkle_layers, rs_commit, stats, test_hooks::set_fail_point, whir_batched_mle,
            whir_w_accumulate, FailPoint, GpuHasher,
        },
        ColMajorMatrix, TraceCommitter,
    },
    FiatShamirTranscript, StarkEngine, SystemParams,
};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::*, openvm_cpu_backend::CpuDevice, p3_baby_bear::BabyBear,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

type SC = BabyBearPoseidon2Config;

#[test]
fn metal_failures_fall_back_to_the_cpu() {
    std::env::set_var("OPENVM_METAL_MIN_LEN", "64");
    let mut rng = StdRng::seed_from_u64(3);
    let fracs: Vec<Frac<EF>> = (0..1 << 12)
        .map(|_| Frac {
            p: rng.random(),
            q: rng.random(),
        })
        .collect();
    let mut cpu_ts = default_duplex_sponge();
    let cpu = fractional_sumcheck_cpu::<SC, _>(&mut cpu_ts, &fracs, false).unwrap();
    let cpu_next: EF = FiatShamirTranscript::<SC>::sample_ext(&mut cpu_ts);

    // GkrInput: the pooled input fails, so this GKR stays on the CPU without trying Metal again.
    for point in [
        FailPoint::GkrInput,
        FailPoint::GkrSetup,
        FailPoint::GkrMidway,
        FailPoint::GkrXiOne,
        FailPoint::None,
    ] {
        set_fail_point(point);
        let before = stats();
        let mut input = GkrInputEvals::<EF>::zeroed(fracs.len());
        input.copy_from_slice(&fracs);
        let mut ts = default_duplex_sponge();
        let (proof, xi) = fractional_sumcheck_input::<SC, _>(&mut ts, &input, false).unwrap();
        let next: EF = FiatShamirTranscript::<SC>::sample_ext(&mut ts);
        set_fail_point(FailPoint::None);
        let after = stats();

        let failed = point != FailPoint::None;
        assert_eq!(
            after.gkr_fallback - before.gkr_fallback,
            failed as u64,
            "{point:?}"
        );
        assert_eq!(after.gkr_gpu - before.gkr_gpu, !failed as u64, "{point:?}");
        assert_eq!(proof.fractional_sum, cpu.0.fractional_sum, "{point:?}");
        assert_eq!(proof.sumcheck_polys, cpu.0.sumcheck_polys, "{point:?}");
        for (a, b) in proof.claims_per_layer.iter().zip(&cpu.0.claims_per_layer) {
            assert_eq!(
                (a.p_xi_0, a.q_xi_0, a.p_xi_1, a.q_xi_1),
                (b.p_xi_0, b.q_xi_0, b.p_xi_1, b.q_xi_1),
                "{point:?}"
            );
        }
        assert_eq!(xi, cpu.1, "{point:?}");
        assert_eq!(next, cpu_next, "transcript state after {point:?}");
    }

    // Merkle: a failed GPU tree returns None (the caller then builds it on the CPU), and the next
    // tree runs on the GPU again.
    let (width, height) = (8, 1 << 10);
    let vals: Vec<BabyBear> = (0..width * height).map(|_| rng.random()).collect();
    let layers = || {
        merkle_layers::<BabyBear, [BabyBear; 8]>(GpuHasher::baby_bear(), &vals, width, height, 4)
    };
    let good = layers().expect("Metal is on");
    set_fail_point(FailPoint::Merkle);
    let before = stats();
    assert!(layers().is_none());
    set_fail_point(FailPoint::None);
    assert_eq!(stats().merkle_fallback - before.merkle_fallback, 1);
    assert_eq!(layers(), Some(good));

    // RS encoding, WHIR MLE conversion and `w_evals`: each failed step returns None (the caller
    // then runs the CPU code), counts one fallback, leaves its output alone, and the next call
    // runs on the GPU again.
    let (height, width) = (1 << 9, 3);
    let evals: Vec<BabyBear> = (0..height * width).map(|_| rng.random()).collect();
    let commit = || {
        rs_commit::<BabyBear, [BabyBear; 8]>(
            Some(GpuHasher::baby_bear()),
            &evals,
            height,
            width,
            4,
            1,
            4,
        )
    };
    let good = commit().expect("Metal is on");
    set_fail_point(FailPoint::Ntt);
    let before = stats();
    assert!(commit().is_none());
    set_fail_point(FailPoint::None);
    assert_eq!(stats().ntt_fallback - before.ntt_fallback, 1);
    let again = commit().expect("Metal is on");
    assert!(
        again.rows[..] == good.rows[..]
            && again.layers.unwrap().to_vecs() == good.layers.unwrap().to_vecs()
    );

    let mat = ColMajorMatrix::new(evals, width);
    let mats = [(&mat.values[..], width)];
    let mu: Vec<EF> = (0..width).map(|_| rng.random()).collect();
    let good = whir_batched_mle(&mats, &mu, 4).expect("Metal is on");
    set_fail_point(FailPoint::WhirMle);
    let before = stats();
    assert!(whir_batched_mle(&mats, &mu, 4).is_none());
    set_fail_point(FailPoint::None);
    assert_eq!(stats().whir_fallback - before.whir_fallback, 1);
    assert_eq!(whir_batched_mle(&mats, &mu, 4), Some(good));

    let w: Vec<EF> = (0..1 << 10).map(|_| rng.random()).collect();
    let (z0, gamma): (EF, EF) = (rng.random(), rng.random());
    let zs: Vec<BabyBear> = (0..5).map(|_| rng.random()).collect();
    let mut good = w.clone();
    whir_w_accumulate(&mut good, z0, gamma, &zs).expect("Metal is on");
    set_fail_point(FailPoint::WhirW);
    let before = stats();
    let mut failed = w.clone();
    assert!(whir_w_accumulate(&mut failed, z0, gamma, &zs).is_none());
    set_fail_point(FailPoint::None);
    assert_eq!(stats().whir_fallback - before.whir_fallback, 1);
    assert!(failed == w, "a failed GPU step leaves w_evals unchanged");
    let mut again = w;
    whir_w_accumulate(&mut again, z0, gamma, &zs).expect("Metal is on");
    assert!(again == good);

    // Trace commit: a failure after the GPU stacked and encoded (everything is in pooled buffers)
    // gives the CPU stacking and tree, with the same commitment and stacked matrix.
    let engine: BabyBearPoseidon2CpuEngine = StarkEngine::new(SystemParams::new_for_testing(10));
    let device = CpuDevice::new(engine.config().clone());
    let traces: Vec<RowMajorMatrix<BabyBear>> = [(10, 5), (9, 3), (2, 2)]
        .iter()
        .map(|&(log_h, w)| RowMajorMatrix::new((0..w << log_h).map(|_| rng.random()).collect(), w))
        .collect();
    let refs: Vec<_> = traces.iter().collect();
    let (good_root, good) = device.commit(&refs).unwrap();
    assert!(good.matrix.values.is_metal());
    set_fail_point(FailPoint::Stack);
    let before = stats();
    let (root, data) = device.commit(&refs).unwrap();
    set_fail_point(FailPoint::None);
    assert_eq!(stats().ntt_fallback - before.ntt_fallback, 1);
    assert!(!data.matrix.values.is_metal(), "the CPU stacked the matrix");
    assert_eq!(root, good_root);
    assert!(data.matrix.values[..] == good.matrix.values[..]);
    assert!(data.tree.backing_matrix().values[..] == good.tree.backing_matrix().values[..]);
    assert!(data.tree.digest_layers().to_vecs() == good.tree.digest_layers().to_vecs());
}
