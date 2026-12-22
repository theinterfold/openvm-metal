//! openvm-metal: the GPU PLE fold and MLE folds of the batch-constraint sumcheck against the CPU
//! formulas, value by value, and whole proofs with `OPENVM_METAL_CHECK=1` (which compares every
//! GPU state with the CPU code and panics on a difference). Its own binary: the switches below
//! are read once per process.
#![cfg(target_os = "macos")]

mod common;

use openvm_stark_backend::{
    p3_field::{batch_multiplicative_inverse, Field, PrimeCharacteristicRing, TwoAdicField},
    prover::metal::{stats, zerocheck_fold_ple, ZcMat, ZcTrace},
    test_utils::{test_system_params_small, MixtureFixture, TestFixture},
    StarkEngine, SystemParams,
};
use openvm_stark_sdk::{
    config::baby_bear_poseidon2::{BabyBearPoseidon2Config, BabyBearPoseidon2CpuEngine, EF},
    p3_baby_bear::BabyBear,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

type F = BabyBear;
type Engine = BabyBearPoseidon2CpuEngine;

/// The folds are tested without programs: the GPU evaluation (which needs them) is off.
fn switches() {
    std::env::set_var("OPENVM_METAL_ZEROCHECK_MIN_ROWS", "1");
    std::env::set_var("OPENVM_METAL_CHECK", "1");
    std::env::set_var("OPENVM_METAL_ZEROCHECK_EVAL", "0");
}

/// Whole proofs: GPU evaluation on, and `handoff_log` rows (as a power of two) and fewer go back
/// to the CPU.
fn proof_switches(handoff_log: usize) {
    std::env::set_var("OPENVM_METAL_ZEROCHECK_MIN_ROWS", "1");
    std::env::set_var("OPENVM_METAL_CHECK", "1");
    std::env::remove_var("OPENVM_METAL_ZEROCHECK_EVAL");
    std::env::set_var(
        "OPENVM_METAL_ZEROCHECK_HANDOFF_LOG",
        handoff_log.to_string(),
    );
}

/// The barycentric weights of the PLE fold at `r` (with the scaling factor), written plainly.
fn weights(l_skip: usize, r: EF) -> Vec<EF> {
    let l = 1usize << l_skip;
    let omega = F::two_adic_generator(l_skip);
    let pows: Vec<F> = omega.powers().take(l).collect();
    let denoms: Vec<EF> = pows.iter().map(|&x| r - EF::from(x)).collect();
    let inv = batch_multiplicative_inverse(&denoms);
    let scaling = (r.exp_power_of_2(l_skip) - EF::ONE) * EF::from_usize(l).inverse();
    pows.iter()
        .zip(&inv)
        .map(|(&x, &i)| i * x * scaling)
        .collect()
}

struct Case {
    height: usize,
    /// `(width, rot)` per view.
    views: Vec<(usize, bool)>,
}

/// Fills pooled buffers of a few sizes with junk and returns them to the pool, so that the
/// buffers the fold gets hold old data.
fn dirty_pool(bytes: usize) {
    let ctx = openvm_metal_common::context().unwrap();
    for b in [bytes, bytes / 2, bytes * 2] {
        let buf = ctx.pooled(b.max(16)).unwrap();
        // SAFETY: a pooled buffer no GPU work uses.
        unsafe { buf.as_mut_slice::<u8>() }.fill(0xA5);
    }
}

fn run_cases(l_skip: usize, cases: &[Case], rng: &mut StdRng) {
    let l = 1usize << l_skip;
    let r0: EF = rng.random();
    let w = weights(l_skip, r0);
    // One matrix per distinct (width), shared by the view and its rotation.
    let mats: Vec<Vec<Vec<F>>> = cases
        .iter()
        .map(|c| {
            c.views
                .iter()
                .map(|&(width, _)| (0..c.height * width).map(|_| rng.random::<F>()).collect())
                .collect()
        })
        .collect();
    let traces: Vec<Option<ZcTrace<'_, F, EF>>> = cases
        .iter()
        .zip(&mats)
        .map(|(c, ms)| {
            Some(ZcTrace {
                mats: c
                    .views
                    .iter()
                    .zip(ms)
                    .map(|(&(width, rot), values)| ZcMat { values, width, rot })
                    .collect(),
                height: c.height,
                program: None,
            })
        })
        .collect();
    let cells: usize = cases
        .iter()
        .map(|c| c.views.iter().map(|v| v.0).sum::<usize>() * c.height.max(l) / l)
        .sum();
    dirty_pool(cells * 16);
    let mut gpu = zerocheck_fold_ple(l_skip, &traces, &w, &[]).expect("Metal is on");

    // Expected row-major values per trace and view.
    let mut want: Vec<Vec<(Vec<EF>, usize)>> = cases
        .iter()
        .zip(&mats)
        .map(|(c, ms)| {
            let num_x = c.height.max(l) / l;
            c.views
                .iter()
                .zip(ms)
                .map(|(&(width, rot), values)| {
                    let mut out = vec![EF::ZERO; num_x * width];
                    for x in 0..num_x {
                        for z in 0..l {
                            let row = (x * l + z + usize::from(rot)) % c.height;
                            for col in 0..width {
                                out[x * width + col] += w[z] * values[row * width + col];
                            }
                        }
                    }
                    (out, width)
                })
                .collect()
        })
        .collect();
    let check = |gpu: &openvm_stark_backend::prover::metal::ZerocheckGpu<EF>,
                 want: &[Vec<(Vec<EF>, usize)>],
                 what: &str| {
        for (t, want) in want.iter().enumerate() {
            let got = gpu.read_row_major(t).expect("a GPU trace");
            assert!(
                got == *want,
                "{what}: trace {t} (height {}) differs",
                cases[t].height
            );
        }
    };
    check(&gpu, &want, "PLE fold");

    // MLE folds down to height 1, as the CPU fold (`a + (b - a) r`).
    let rounds = cases
        .iter()
        .map(|c| (c.height.max(l) / l).trailing_zeros())
        .max()
        .unwrap();
    for round in 1..=rounds {
        let r: EF = rng.random();
        gpu.fold_mle(r).expect("the fold runs");
        for views in &mut want {
            for (values, width) in views.iter_mut() {
                let rows = values.len() / *width;
                if rows <= 1 {
                    continue;
                }
                let mut next = Vec::with_capacity(values.len() / 2);
                for y in 0..rows / 2 {
                    for c in 0..*width {
                        let (a, b) = (values[2 * y * *width + c], values[(2 * y + 1) * *width + c]);
                        next.push(a + (b - a) * r);
                    }
                }
                *values = next;
            }
        }
        check(&gpu, &want, &format!("MLE fold {round}"));
    }
}

#[test]
fn folds_match_the_cpu_formulas() {
    switches();
    let _lock = common::setup();
    let mut rng = StdRng::seed_from_u64(7);
    for l_skip in [2, 4] {
        let l = 1usize << l_skip;
        // Heights below 2^l_skip are lifted to one block; widths 1, 3, 41 and a wide one.
        let heights = [1, 2, 8, 16, 32, 1 << 12, 1 << 14, 1 << 18];
        for &width in &[1usize, 3, 41] {
            for &rot in &[false, true] {
                // One trace per height at once, so the buffers hold mixed blocks.
                let cases: Vec<Case> = heights
                    .iter()
                    .rev()
                    .map(|&height| Case {
                        height,
                        views: if rot {
                            vec![(width, false), (width, true)]
                        } else {
                            vec![(width, false)]
                        },
                    })
                    .collect();
                run_cases(l_skip, &cases, &mut rng);
            }
        }
        let wide: Vec<Case> = [1usize << 14, 1 << 6, l, l / 2]
            .into_iter()
            .map(|height| Case {
                height,
                views: vec![(300, false), (300, true), (7, false)],
            })
            .collect();
        run_cases(l_skip, &wide, &mut rng);
    }
}

/// A trace that is not one of ours is left to the CPU (`None` in, nothing out).
#[test]
fn ineligible_traces_stay_on_the_cpu() {
    switches();
    let _lock = common::setup();
    let values = vec![F::ONE; 24];
    // Height 8 is a power of two, but 24 values do not make it a matrix of width 4.
    let bad = ZcTrace {
        mats: vec![ZcMat {
            values: &values,
            width: 4,
            rot: false,
        }],
        height: 8,
        program: None,
    };
    let w = weights(2, EF::from_usize(5));
    assert!(zerocheck_fold_ple(2, &[Some(bad), None], &w, &[]).is_none());
}

/// Corrupting one GPU value must make the comparison fail: the check has teeth.
#[test]
fn a_corrupted_gpu_value_is_seen() {
    switches();
    let _lock = common::setup();
    let mut rng = StdRng::seed_from_u64(9);
    let l_skip = 3;
    let height = 1 << 10;
    let values: Vec<F> = (0..height * 5).map(|_| rng.random::<F>()).collect();
    let trace = ZcTrace {
        mats: vec![ZcMat {
            values: &values,
            width: 5,
            rot: false,
        }],
        height,
        program: None,
    };
    let w = weights(l_skip, rng.random());
    let gpu = zerocheck_fold_ple(l_skip, &[Some(trace)], &w, &[]).expect("Metal is on");
    let good = gpu.read_row_major(0).unwrap();
    let block = gpu.block(0).unwrap();
    // SAFETY: no GPU work is running; this test owns the state and flips one value.
    unsafe {
        let p = block.values.as_ptr() as *mut EF;
        *p += EF::ONE;
    }
    assert!(gpu.read_row_major(0).unwrap() != good);
}

fn engine(l_skip: usize, log_height: usize, max_degree: usize) -> Engine {
    let mut params = test_system_params_small(l_skip, log_height - l_skip, 4);
    params.max_constraint_degree = max_degree;
    StarkEngine::new(params)
}

fn prove_and_verify<Fx: TestFixture<BabyBearPoseidon2Config>>(
    engine: &Engine,
    fx: &Fx,
    name: &str,
) {
    let (pk, vk) = fx.keygen(engine);
    let before = stats();
    let proof = fx.prove(engine, &pk);
    let after = stats();
    engine
        .verify(&vk, &proof)
        .unwrap_or_else(|e| panic!("{name}: the proof does not verify: {e:?}"));
    assert!(
        after.zerocheck_gpu > before.zerocheck_gpu,
        "{name}: no trace went through the GPU zerocheck"
    );
    assert!(
        after.zerocheck_round0_gpu > before.zerocheck_round0_gpu,
        "{name}: no trace had its round 0 on the GPU"
    );
    assert_eq!(
        after.zerocheck_fallback, before.zerocheck_fallback,
        "{name}"
    );
}

/// A wrong GPU value in a whole proof must make the check panic.
#[test]
fn a_corrupted_proof_state_fails_the_check() {
    use openvm_stark_backend::prover::metal::{test_hooks::set_fail_point, FailPoint};
    switches();
    let _lock = common::setup();
    let e = Engine::new(SystemParams::new_for_testing(16));
    let fx = MixtureFixture::standard(12, e.config().clone());
    let (pk, _vk) = fx.keygen(&e);
    set_fail_point(FailPoint::ZerocheckCorrupt);
    let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| fx.prove(&e, &pk)));
    set_fail_point(FailPoint::None);
    let message = result.err().expect("the check catches the corrupted value");
    let message = message
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| message.downcast_ref::<&str>().map(|s| s.to_string()))
        .unwrap_or_default();
    assert!(message.contains("zerocheck_gpu_check"), "{message}");
}

/// Whole proofs with every trace on the GPU (`MIN_ROWS = 1`) and every GPU state compared with the
/// CPU code at the PLE fold, after each MLE fold, at each hand-off and in each MLE-round
/// evaluation.
#[test]
fn whole_proofs_match_the_cpu_checks() {
    let _lock = common::setup();
    // The GPU evaluation with every trace on the GPU to the end (hand-off log 0), with hand-offs
    // in the middle (3), at the default (7), and the CPU evaluation of the GPU's columns.
    for (eval, handoff_log) in [(true, 0), (true, 3), (true, 7), (false, 0)] {
        proof_switches(handoff_log);
        if !eval {
            std::env::set_var("OPENVM_METAL_ZEROCHECK_EVAL", "0");
        }
        let tag = format!("eval {eval}, hand-off log {handoff_log}");
        let e = Engine::new(SystemParams::new_for_testing(16));
        for log_height in [12, 4, 3] {
            let fx = MixtureFixture::standard(log_height, e.config().clone());
            prove_and_verify(&e, &fx, &format!("{tag}: mixture 2^{log_height}"));
        }
        let logup = common::LogupFixture {
            logup: vec![(41, 10), (6, 9), (6, 2), (7, 0)],
            self_interaction: vec![(5, 8), (3, 1)],
            seed: 11,
        };
        prove_and_verify(&e, &logup, &format!("{tag}: logup l_skip 4"));
        for (l_skip, degree) in [(4, 3), (2, 4), (3, 3), (2, 3)] {
            let e = engine(l_skip, 14, degree);
            prove_and_verify(
                &e,
                &logup,
                &format!("{tag}: logup l_skip {l_skip} degree {degree}"),
            );
            let fx = MixtureFixture::standard(9, e.config().clone());
            prove_and_verify(
                &e,
                &fx,
                &format!("{tag}: mixture l_skip {l_skip} degree {degree}"),
            );
        }
    }
}
