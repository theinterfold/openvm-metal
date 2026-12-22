//! Proves and verifies a synthetic multi-AIR workload (Fibonacci, preprocessed, cached and
//! interaction traces) with the row-major CPU prover, its heavy steps on the Apple GPU. The data
//! is fixed test data; nothing is read from disk.
//!
//! ```text
//! cargo +1.91.1 run --locked --release --manifest-path worker/metal-tests/Cargo.toml --example prove
//! OPENVM_METAL=0 cargo +1.91.1 run --locked --release --manifest-path worker/metal-tests/Cargo.toml --example prove
//! cargo +1.91.1 run --locked --release --manifest-path worker/metal-tests/Cargo.toml --example prove -- --log-height 18
//! ```
//!
//! With Metal on (the default) the run fails when Metal is unavailable, when no step ran on the
//! GPU or when a GPU step fell back to the CPU. `OPENVM_METAL=0` runs the CPU only and fails if
//! anything ran on the GPU. `OPENVM_METAL_CHECK=1` makes every GPU step compare itself with the
//! CPU code; the run then reports no times.

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("This demo needs a Mac with Apple silicon (Metal). Nothing was proved.");
    std::process::exit(2);
}

#[cfg(target_os = "macos")]
fn main() {
    if let Err(e) = mac::run() {
        eprintln!("FAILED: {e}");
        std::process::exit(1);
    }
}

#[cfg(target_os = "macos")]
mod mac {
    use std::time::{Duration, Instant};

    use openvm_stark_backend::{
        prover::metal::{stats, MetalStats},
        test_utils::{MixtureFixture, TestFixture},
        StarkEngine,
    };
    use openvm_stark_sdk::config::{
        app_params_with_100_bits_security, baby_bear_poseidon2::BabyBearPoseidon2CpuEngine,
    };

    /// Traces of 2^16 rows: a few seconds per proof, well inside 16 GB.
    const DEFAULT_LOG_HEIGHT: usize = 16;
    const MAX_LOG_HEIGHT: usize = 18;
    const TIMED_RUNS: usize = 3;

    pub fn run() -> Result<(), String> {
        let log_height = log_height()?;
        let metal_on = std::env::var("OPENVM_METAL").map_or(true, |v| v != "0");
        let check = std::env::var("OPENVM_METAL_CHECK").is_ok_and(|v| v != "0");
        if metal_on && openvm_metal_common::context().is_none() {
            return Err(
                "Metal is unavailable on this machine. OPENVM_METAL=0 runs the CPU only.".into(),
            );
        }
        println!(
            "mode: {}",
            if metal_on {
                "Metal (GPU steps on)"
            } else {
                "CPU only (OPENVM_METAL=0)"
            }
        );
        if check {
            println!(
                "OPENVM_METAL_CHECK=1: every GPU step is compared with the CPU code; times are \
                 not reported"
            );
        }

        let engine: BabyBearPoseidon2CpuEngine =
            StarkEngine::new(app_params_with_100_bits_security(log_height));
        let fixture = MixtureFixture::standard(log_height, engine.config().clone());
        println!(
            "workload: {} AIRs, largest traces 2^{log_height} rows, app parameters (100-bit \
             security)",
            fixture.airs().len()
        );
        let (pk, vk) = fixture.keygen(&engine);

        let before = stats();
        let mut times: Vec<Duration> = Vec::with_capacity(TIMED_RUNS);
        for run in 0..=TIMED_RUNS {
            let start = Instant::now();
            let proof = fixture.prove(&engine, &pk);
            engine
                .verify(&vk, &proof)
                .map_err(|e| format!("proof {run} does not verify: {e:?}"))?;
            let took = start.elapsed();
            if run == 0 {
                if !check {
                    println!("warm-up: proved and verified in {took:.2?}");
                }
            } else {
                times.push(took);
            }
        }
        let d = delta(&before, &stats());
        println!("verification: all {} proofs verified", TIMED_RUNS + 1);
        println!(
            "GPU steps over {} proofs: ntt {}, merkle {}, whir {}, gkr {}, gkr input {}",
            TIMED_RUNS + 1,
            d.ntt_gpu,
            d.merkle_gpu,
            d.whir_gpu,
            d.gkr_gpu,
            d.gkr_input_gpu
        );
        let fallbacks = d.ntt_fallback
            + d.merkle_fallback
            + d.whir_fallback
            + d.stacked_fallback
            + d.zerocheck_fallback
            + d.grind_fallback
            + d.gkr_fallback
            + d.gkr_input_fallback;
        println!("GPU fallbacks to the CPU: {fallbacks}");

        if metal_on {
            if d.ntt_gpu == 0 || d.merkle_gpu == 0 || d.whir_gpu == 0 {
                return Err(format!("expected NTT, Merkle and WHIR steps on the GPU: {d:?}"));
            }
            if fallbacks != 0 {
                return Err(format!("a GPU step fell back to the CPU: {d:?}"));
            }
        } else if d.ntt_gpu + d.merkle_gpu + d.whir_gpu + d.gkr_gpu + d.gkr_input_gpu != 0 {
            return Err(format!("OPENVM_METAL=0, but steps ran on the GPU: {d:?}"));
        }

        if !check {
            times.sort();
            println!(
                "prove + verify: median {:.2?} of {TIMED_RUNS} runs (min {:.2?}, max {:.2?})",
                times[TIMED_RUNS / 2],
                times[0],
                times[TIMED_RUNS - 1]
            );
        }
        println!("OK");
        Ok(())
    }

    fn log_height() -> Result<usize, String> {
        let args: Vec<String> = std::env::args().skip(1).collect();
        match args.as_slice() {
            [] => Ok(DEFAULT_LOG_HEIGHT),
            [flag, value] if flag == "--log-height" => value
                .parse()
                .ok()
                .filter(|h| (DEFAULT_LOG_HEIGHT..=MAX_LOG_HEIGHT).contains(h))
                .ok_or_else(|| {
                    format!("--log-height takes {DEFAULT_LOG_HEIGHT} to {MAX_LOG_HEIGHT}")
                }),
            _ => Err(format!(
                "usage: prove [--log-height {DEFAULT_LOG_HEIGHT}..={MAX_LOG_HEIGHT}]"
            )),
        }
    }

    fn delta(a: &MetalStats, b: &MetalStats) -> MetalStats {
        MetalStats {
            gkr_gpu: b.gkr_gpu - a.gkr_gpu,
            gkr_fallback: b.gkr_fallback - a.gkr_fallback,
            gkr_input_gpu: b.gkr_input_gpu - a.gkr_input_gpu,
            gkr_input_fallback: b.gkr_input_fallback - a.gkr_input_fallback,
            merkle_gpu: b.merkle_gpu - a.merkle_gpu,
            merkle_fallback: b.merkle_fallback - a.merkle_fallback,
            ntt_gpu: b.ntt_gpu - a.ntt_gpu,
            ntt_fallback: b.ntt_fallback - a.ntt_fallback,
            whir_gpu: b.whir_gpu - a.whir_gpu,
            whir_fallback: b.whir_fallback - a.whir_fallback,
            stacked_gpu: b.stacked_gpu - a.stacked_gpu,
            stacked_fallback: b.stacked_fallback - a.stacked_fallback,
            zerocheck_gpu: b.zerocheck_gpu - a.zerocheck_gpu,
            zerocheck_fallback: b.zerocheck_fallback - a.zerocheck_fallback,
            zerocheck_round0_gpu: b.zerocheck_round0_gpu - a.zerocheck_round0_gpu,
            grind_gpu: b.grind_gpu - a.grind_gpu,
            grind_fallback: b.grind_fallback - a.grind_fallback,
        }
    }
}
