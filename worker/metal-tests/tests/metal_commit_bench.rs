//! Bench (ignored): the trace commit of a stacked matrix `2^PCS_LOG_H x PCS_WIDTH` made of traces
//! of widths 4, 8, 16, ... at heights `2^PCS_LOG_H`, `2^(PCS_LOG_H - 1)`, ... (4 stacked columns
//! each), `PCS_REPS` times. Prints each commit's wall time; GPU times are the `metal_run` debug
//! events (`RUST_LOG=openvm_metal_common=debug,openvm_stark_backend::prover::metal=debug`).
#![cfg(target_os = "macos")]

mod common;

use std::time::Instant;

use openvm_stark_backend::{prover::TraceCommitter, StarkEngine, StarkProtocolConfig};
use openvm_stark_sdk::{
    config::{app_params_with_100_bits_security, baby_bear_poseidon2::*},
    openvm_cpu_backend::CpuDevice,
};
use rand::{rngs::StdRng, SeedableRng};

fn env(key: &str, default: usize) -> usize {
    std::env::var(key)
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

#[test]
#[ignore = "bench"]
fn commit_bench() {
    let _guard = common::setup();
    common::log_to_terminal("openvm_metal_common=debug");
    let (log_h, width, reps) = (
        env("PCS_LOG_H", 20),
        env("PCS_WIDTH", 32),
        env("PCS_REPS", 3),
    );
    let mut rng = StdRng::seed_from_u64(1);
    let engine: BabyBearPoseidon2CpuEngine =
        StarkEngine::new(app_params_with_100_bits_security(log_h));
    let traces = common::stacking_traces(&mut rng, log_h, width, engine.config().params().l_skip);
    let refs: Vec<_> = traces.iter().collect();
    let device = CpuDevice::new(engine.config().clone());
    for rep in 0..reps {
        let start = Instant::now();
        let (root, data) = device.commit(&refs).unwrap();
        println!(
            "commit {rep}: {:.1} ms (root {:?}, {} stacked columns)",
            start.elapsed().as_secs_f64() * 1e3,
            root[0],
            data.layout.width()
        );
    }
}
