//! Bench (ignored): `prove_whir_opening_cpu` over one commitment of a stacked matrix
//! `2^PCS_LOG_H x PCS_WIDTH`, with the sumcheck state on the GPU and without it (`PCS_REPS` each,
//! interleaved). Spans are printed on close. The test parameters (few PoW bits) are used unless
//! `PCS_PROD_PARAMS=1`: production PoW dominates the wall time and is the same either way.
#![cfg(target_os = "macos")]

mod common;

use std::time::Instant;

use openvm_stark_backend::{
    p3_matrix::dense::RowMajorMatrix,
    prover::{
        metal::{stats, test_hooks::set_fail_point, FailPoint},
        TraceCommitter,
    },
    StarkEngine, StarkProtocolConfig, SystemParams,
};
use openvm_stark_sdk::{
    config::{app_params_with_100_bits_security, baby_bear_poseidon2::*},
    openvm_cpu_backend::{whir::prove_whir_opening_cpu, CpuDevice},
    p3_baby_bear::BabyBear,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

fn env(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "bench"]
fn whir_bench() {
    let _guard = common::setup();
    let filter = std::env::var("RUST_LOG").unwrap_or_else(|_| "openvm_metal_common=debug".into());
    tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
        .init();
    let (log_h, width, reps) = (
        env("PCS_LOG_H", 20),
        env("PCS_WIDTH", 32),
        env("PCS_REPS", 3),
    );
    let mut rng = StdRng::seed_from_u64(1);
    let traces: Vec<RowMajorMatrix<BabyBear>> = (0..width / 4)
        .map(|k| {
            let w = 4usize << k;
            let values = (0..w << (log_h - k)).map(|_| rng.random()).collect();
            RowMajorMatrix::new(values, w)
        })
        .collect();
    let refs: Vec<_> = traces.iter().collect();
    let engine: BabyBearPoseidon2CpuEngine = StarkEngine::new(if env("PCS_PROD_PARAMS", 0) == 1 {
        app_params_with_100_bits_security(log_h)
    } else {
        SystemParams::new_for_testing(log_h)
    });
    let device = CpuDevice::new(engine.config().clone());
    let params = engine.config().params();
    let (_, data) = device.commit(&refs).unwrap();
    let u: Vec<EF> = (0..params.l_skip + params.n_stack)
        .map(|_| rng.random())
        .collect();
    drop(traces);
    for rep in 0..reps {
        for (name, fail) in [
            ("sumcheck state on the GPU", FailPoint::None),
            (
                "evaluation form (GPU MLE and w update)",
                FailPoint::WhirState,
            ),
        ] {
            set_fail_point(fail);
            let mut ts = default_duplex_sponge();
            let before = stats();
            let start = Instant::now();
            prove_whir_opening_cpu::<SC, _>(
                &mut ts,
                engine.config().hasher(),
                params.l_skip,
                params.log_blowup,
                &params.whir,
                &[(&data.matrix, &data.tree)],
                &u,
            )
            .unwrap();
            println!(
                "whir {rep} [{name}]: {:.1} ms ({:?} -> {:?})",
                start.elapsed().as_secs_f64() * 1e3,
                before.whir_gpu,
                stats().whir_gpu
            );
            set_fail_point(FailPoint::None);
        }
    }
}

type SC = BabyBearPoseidon2Config;
