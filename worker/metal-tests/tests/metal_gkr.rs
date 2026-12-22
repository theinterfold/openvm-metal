//! openvm-metal: the Metal GKR must produce exactly the CPU proof and transcript, and must really
//! run on the GPU. The GPU-run counters are per process, so the tests take a lock.
#![cfg(target_os = "macos")]

use openvm_stark_backend::{
    p3_field::PrimeCharacteristicRing,
    prover::{
        fractional_sumcheck_gkr::{
            fractional_sumcheck, fractional_sumcheck_cpu, Frac, GkrInputEvals,
        },
        metal::stats,
    },
    transcript::TranscriptHistory,
    FiatShamirTranscript,
};
use openvm_stark_sdk::config::baby_bear_poseidon2::*;
use rand::{rngs::StdRng, Rng, SeedableRng};

type SC = BabyBearPoseidon2Config;

fn random_fracs(log_n: usize, seed: u64) -> Vec<Frac<EF>> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..1usize << log_n)
        .map(|_| Frac {
            p: rng.random(),
            q: rng.random(),
        })
        .collect()
}

/// Serializes the tests: they read process-wide counters.
static COUNTERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

fn setup() -> std::sync::MutexGuard<'static, ()> {
    let guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    // Small enough that every size below exercises GPU levels, GPU rounds and the CPU tail.
    if std::env::var_os("OPENVM_METAL_MIN_LEN").is_none() {
        std::env::set_var("OPENVM_METAL_MIN_LEN", "64");
    }
    guard
}

/// The GPU GKR takes inputs of at least 4 times `OPENVM_METAL_MIN_LEN` (64 unless set).
fn eligible(log_n: usize) -> bool {
    let min: usize = std::env::var("OPENVM_METAL_MIN_LEN").map_or(64, |v| v.parse().unwrap());
    1usize << log_n >= 4 * min
}

/// Every value the transcript observed or sampled, and which were samples.
fn same_transcript(cpu: DuplexSpongeRecorder, gpu: DuplexSpongeRecorder, what: &str) {
    let (cpu, gpu) = (cpu.into_log(), gpu.into_log());
    assert_eq!(cpu.values(), gpu.values(), "transcript values, {what}");
    assert_eq!(
        cpu.samples(),
        gpu.samples(),
        "transcript sample flags, {what}"
    );
}

/// Runs `f` and asserts it made `runs` GPU GKR runs and no Metal fallback.
fn on_gpu<T>(runs: u64, what: &str, f: impl FnOnce() -> T) -> T {
    let before = stats();
    let out = f();
    let after = stats();
    assert_eq!(after.gkr_gpu - before.gkr_gpu, runs, "GPU GKR runs, {what}");
    assert_eq!(
        after.gkr_fallback, before.gkr_fallback,
        "Metal fallbacks, {what}"
    );
    out
}

fn check(log_n: usize, seed: u64) {
    let _lock = setup();
    let fracs = random_fracs(log_n, seed);

    let mut cpu_ts = default_duplex_sponge_recorder();
    let cpu = fractional_sumcheck_cpu::<SC, _>(&mut cpu_ts, &fracs, false).unwrap();
    let cpu_next: EF = FiatShamirTranscript::<SC>::sample_ext(&mut cpu_ts);

    // A plain Vec (copied to the GPU), then the pooled input twice: the second run gets buffers
    // that still hold the first run's data.
    for mode in ["vec", "pooled", "pooled-reused"] {
        let mut gpu_ts = default_duplex_sponge_recorder();
        let what = format!("log_n {log_n}, {mode}");
        let gpu = on_gpu(1, &what, || {
            if mode == "vec" {
                fractional_sumcheck::<SC, _>(&mut gpu_ts, &fracs, false).unwrap()
            } else {
                let mut input = GkrInputEvals::<EF>::zeroed(fracs.len());
                input.copy_from_slice(&fracs);
                fractional_sumcheck::<SC, _>(&mut gpu_ts, &input, false).unwrap()
            }
        });
        let gpu_next: EF = FiatShamirTranscript::<SC>::sample_ext(&mut gpu_ts);
        compare(&cpu, &gpu, cpu_next, gpu_next, &what);
        same_transcript(cpu_ts.clone(), gpu_ts, &what);
    }
}

type Out = (
    openvm_stark_backend::prover::fractional_sumcheck_gkr::FracSumcheckProof<SC>,
    Vec<EF>,
);

fn compare(cpu: &Out, gpu: &Out, cpu_next: EF, gpu_next: EF, what: &str) {
    let ((cpu_proof, cpu_xi), (gpu_proof, gpu_xi)) = (cpu, gpu);
    assert_eq!(
        cpu_proof.fractional_sum, gpu_proof.fractional_sum,
        "root sum, {what}"
    );
    assert_eq!(
        cpu_proof.claims_per_layer.len(),
        gpu_proof.claims_per_layer.len()
    );
    for (layer, (c, g)) in cpu_proof
        .claims_per_layer
        .iter()
        .zip(&gpu_proof.claims_per_layer)
        .enumerate()
    {
        assert_eq!(
            (c.p_xi_0, c.q_xi_0, c.p_xi_1, c.q_xi_1),
            (g.p_xi_0, g.q_xi_0, g.p_xi_1, g.q_xi_1),
            "claims of layer {layer}, {what}"
        );
        if layer > 0 {
            assert_eq!(
                cpu_proof.sumcheck_polys[layer - 1],
                gpu_proof.sumcheck_polys[layer - 1],
                "layer {layer} sumcheck, {what}"
            );
        }
    }
    assert_eq!(cpu_xi, gpu_xi, "xi, {what}");
    assert_eq!(cpu_next, gpu_next, "transcript state, {what}");
}

#[test]
fn metal_gkr_matches_cpu() {
    // Odd and even sizes: both eq splits and both fold targets.
    for log_n in [8, 9, 10, 11, 12, 13, 14, 15, 16] {
        if eligible(log_n) {
            check(log_n, 7 + log_n as u64);
        }
    }
}

/// The prover's own input shape: a pooled input written only in its first `real` slots, the
/// rest left as `Frac::default()`, then `alpha` added to every denominator; numerators cancel in
/// pairs, so the root sum is zero and `assert_zero` holds. Sizes alternate so pooled buffers come
/// back holding other runs' data. The CPU side gets an input built separately.
#[test]
fn metal_gkr_zero_root_with_padding() {
    let _lock = setup();
    for (round, (log_n, real)) in [
        (12, 3000),
        (10, 700),
        (12, 1000),
        (10, 1024),
        (12, 2),
        (13, 5000),
    ]
    .into_iter()
    .enumerate()
    {
        if !eligible(log_n) {
            continue;
        }
        let mut rng = StdRng::seed_from_u64(500 + round as u64);
        let alpha: EF = rng.random();
        let pairs: Vec<(EF, EF)> = (0..real / 2)
            .map(|_| (rng.random(), rng.random()))
            .collect();

        let mut expected = vec![
            Frac {
                p: EF::ZERO,
                q: EF::ZERO
            };
            1 << log_n
        ];
        for (pair, &(p, q)) in expected.chunks_exact_mut(2).zip(&pairs) {
            pair[0] = Frac { p, q: q + alpha };
            pair[1] = Frac {
                p: -p,
                q: q + alpha,
            };
        }
        for frac in &mut expected[real..] {
            frac.q = alpha;
        }

        let mut input = GkrInputEvals::<EF>::zeroed(1 << log_n);
        assert!(
            input.iter().all(|f| f.p == EF::ZERO && f.q == EF::ZERO),
            "a new input is all zero, round {round}"
        );
        for (pair, &(p, q)) in input[..real].chunks_exact_mut(2).zip(&pairs) {
            pair[0] = Frac { p, q };
            pair[1] = Frac { p: -p, q };
        }
        input.iter_mut().for_each(|frac| frac.q += alpha);
        assert!(
            input
                .iter()
                .zip(&expected)
                .all(|(a, b)| a.p == b.p && a.q == b.q),
            "pooled input equals the separately built one, round {round}"
        );

        let mut cpu_ts = default_duplex_sponge_recorder();
        let cpu = fractional_sumcheck_cpu::<SC, _>(&mut cpu_ts, &expected, true).unwrap();
        let cpu_next: EF = FiatShamirTranscript::<SC>::sample_ext(&mut cpu_ts);
        assert_eq!(cpu.0.fractional_sum.0, EF::ZERO);

        let what = format!("zero root, log_n {log_n}, {real} real");
        let mut gpu_ts = default_duplex_sponge_recorder();
        let gpu = on_gpu(1, &what, || {
            fractional_sumcheck::<SC, _>(&mut gpu_ts, &input, true).unwrap()
        });
        let gpu_next: EF = FiatShamirTranscript::<SC>::sample_ext(&mut gpu_ts);
        compare(&cpu, &gpu, cpu_next, gpu_next, &what);
        same_transcript(cpu_ts, gpu_ts, &what);
    }
}

/// A nonzero root with `assert_zero` must fail the same way on both paths.
#[test]
fn metal_gkr_nonzero_root_is_rejected() {
    let _lock = setup();
    let log_n = (10..).find(|&log_n| eligible(log_n)).unwrap();
    let fracs = random_fracs(log_n, 42);
    let mut input = GkrInputEvals::<EF>::zeroed(fracs.len());
    input.copy_from_slice(&fracs);
    let mut cpu_ts = default_duplex_sponge();
    assert!(fractional_sumcheck_cpu::<SC, _>(&mut cpu_ts, &fracs, true).is_err());
    let mut gpu_ts = default_duplex_sponge();
    let gpu = on_gpu(1, "nonzero root", || {
        fractional_sumcheck::<SC, _>(&mut gpu_ts, &input, true)
    });
    assert!(gpu.is_err());
}

#[test]
#[ignore]
fn metal_gkr_matches_cpu_large() {
    let sizes: Vec<usize> = std::env::var("GKR_SIZES")
        .unwrap_or("20,24".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    for log_n in sizes {
        let t = std::time::Instant::now();
        check(log_n, 99 + log_n as u64);
        eprintln!("log_n {log_n}: ok in {:.1} s", t.elapsed().as_secs_f64());
    }
}

/// The GPU extension multiplication, with its lazily reduced sums, against Plonky3: random pairs,
/// and every pair of values whose four words are each 0, 1, 2, P - 2 or P - 1 (the worst case for
/// the 64-bit sums).
#[test]
fn metal_ef_mul_matches_plonky3() {
    use openvm_metal_common::{bytes_of, context, Arg};
    const P: u32 = 0x7800_0001;
    // Sets the hand-over size before the context starts, as the other tests need.
    let _lock = setup();
    let to_ef = |w: [u32; 4]| -> EF { unsafe { std::mem::transmute::<[u32; 4], EF>(w) } };
    let to_words = |e: EF| -> [u32; 4] { unsafe { std::mem::transmute::<EF, [u32; 4]>(e) } };
    let special = [0, 1, 2, P - 2, P - 1];
    let all: Vec<[u32; 4]> = (0..special.len().pow(4))
        .map(|i| std::array::from_fn(|c| special[i / special.len().pow(c as u32) % special.len()]))
        .collect();
    let mut a = Vec::new();
    let mut b = Vec::new();
    for &x in &all {
        for &y in &all {
            a.push(x);
            b.push(y);
        }
    }
    let mut rng = StdRng::seed_from_u64(11);
    for _ in 0..1 << 20 {
        a.push(to_words(rng.random::<EF>()));
        b.push(to_words(rng.random::<EF>()));
    }
    let n = a.len();
    let ctx = context().expect("Metal");
    let (buf_a, buf_b, out) = (
        ctx.pooled(n * 16).unwrap(),
        ctx.pooled(n * 16).unwrap(),
        ctx.pooled(3 * n * 16).unwrap(),
    );
    // SAFETY: no GPU work is pending on these buffers.
    unsafe {
        buf_a.as_mut_slice::<[u32; 4]>()[..n].copy_from_slice(&a);
        buf_b.as_mut_slice::<[u32; 4]>()[..n].copy_from_slice(&b);
    }
    let count = n as u32;
    ctx.run(|batch| unsafe {
        batch.dispatch(
            "ef_mul_test",
            &[
                Arg::Buf(&buf_a, 0),
                Arg::Buf(&buf_b, 0),
                Arg::Buf(&out, 0),
                Arg::Bytes(bytes_of(&count)),
            ],
            n,
        )
    })
    .unwrap();
    // SAFETY: the GPU work finished.
    let got = unsafe { &out.as_slice::<[u32; 4]>()[..3 * n] };
    for i in 0..n {
        let (x, y) = (to_ef(a[i]), to_ef(b[i]));
        assert_eq!(
            got[3 * i],
            to_words(x * y),
            "product of {:?} and {:?}",
            a[i],
            b[i]
        );
        assert_eq!(
            got[3 * i + 1],
            to_words(x + y),
            "sum of {:?} and {:?}",
            a[i],
            b[i]
        );
        assert_eq!(
            got[3 * i + 2],
            to_words(x - y),
            "difference of {:?} and {:?}",
            a[i],
            b[i]
        );
    }
}

/// Adds up the `metal_run` events: command buffers, GPU time and wall time waiting on them.
#[derive(Default)]
struct RunTotals {
    runs: std::sync::atomic::AtomicU64,
    gpu_us: std::sync::atomic::AtomicU64,
    wall_us: std::sync::atomic::AtomicU64,
}

struct RunLayer(std::sync::Arc<RunTotals>);

impl<S: tracing::Subscriber> tracing_subscriber::Layer<S> for RunLayer {
    fn on_event(&self, event: &tracing::Event<'_>, _: tracing_subscriber::layer::Context<'_, S>) {
        use std::sync::atomic::Ordering::Relaxed;
        struct Visit(f64, f64, bool);
        impl tracing::field::Visit for Visit {
            fn record_f64(&mut self, field: &tracing::field::Field, value: f64) {
                match field.name() {
                    "gpu_ms" => self.0 = value,
                    "wall_ms" => self.1 = value,
                    _ => {}
                }
            }
            fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
                if field.name() == "message" && value == "metal_run" {
                    self.2 = true;
                }
            }
            fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
                if field.name() == "message" && format!("{value:?}") == "metal_run" {
                    self.2 = true;
                }
            }
        }
        let mut visit = Visit(0.0, 0.0, false);
        event.record(&mut visit);
        if visit.2 {
            self.0.runs.fetch_add(1, Relaxed);
            self.0.gpu_us.fetch_add((visit.0 * 1e3) as u64, Relaxed);
            self.0.wall_us.fetch_add((visit.1 * 1e3) as u64, Relaxed);
        }
    }
}

/// Wall time and GPU time of the GPU GKR (`GKR_SIZES`, default 24; `GKR_RUNS`, default 3), with
/// the production `OPENVM_METAL_MIN_LEN` default unless the variable is set. Bench: run with
/// --ignored --nocapture.
#[test]
#[ignore = "bench"]
fn metal_gkr_bench() {
    use std::sync::atomic::Ordering::Relaxed;
    use tracing_subscriber::layer::SubscriberExt;
    let _lock = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    let totals = std::sync::Arc::new(RunTotals::default());
    let subscriber = tracing_subscriber::registry()
        .with(RunLayer(totals.clone()))
        .with(tracing_subscriber::EnvFilter::new(
            "openvm_metal_common=debug",
        ));
    tracing::subscriber::set_global_default(subscriber).unwrap();
    let sizes: Vec<usize> = std::env::var("GKR_SIZES")
        .unwrap_or("24".into())
        .split(',')
        .map(|s| s.parse().unwrap())
        .collect();
    let runs: usize = std::env::var("GKR_RUNS").map_or(3, |s| s.parse().unwrap());
    for log_n in sizes {
        let fracs = random_fracs(log_n, 5 + log_n as u64);
        let mut walls = Vec::new();
        for run in 0..runs {
            let mut input = GkrInputEvals::<EF>::zeroed(fracs.len());
            input.copy_from_slice(&fracs);
            let before = (
                totals.runs.load(Relaxed),
                totals.gpu_us.load(Relaxed),
                totals.wall_us.load(Relaxed),
            );
            let mut ts = default_duplex_sponge();
            let t = std::time::Instant::now();
            fractional_sumcheck::<SC, _>(&mut ts, &input, false).unwrap();
            let wall = t.elapsed().as_secs_f64() * 1e3;
            walls.push(wall);
            eprintln!(
                "log_n {log_n} run {run}: wall {wall:.1} ms, {} command buffers, gpu {:.1} ms, waited {:.1} ms",
                totals.runs.load(Relaxed) - before.0,
                (totals.gpu_us.load(Relaxed) - before.1) as f64 / 1e3,
                (totals.wall_us.load(Relaxed) - before.2) as f64 / 1e3,
            );
        }
        walls.sort_by(f64::total_cmp);
        eprintln!(
            "log_n {log_n}: median wall {:.1} ms",
            walls[walls.len() / 2]
        );
    }
}
