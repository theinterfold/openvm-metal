//! Trace generation of one rv32im segment, with the CPU builder and the Metal builder.
//!
//! The guest is the fibonacci example, run for `--n` iterations under the metering limits of the
//! prover, so the first segment is as large as the limits allow. For each builder the harness
//! replays the segment `--reps` times (preflight, then trace generation), prints the wall time of
//! every chip's trace generation and, with `--check`, compares the two builders' traces and
//! checks them with a proof.
//!
//! Usage: cargo run --release --example profile -- [--n 3000000] [--log-stacked 24]
//!        [--builder cpu|metal|both] [--reps 3] [--check] [--prove]
//!
//! Run it with `RUST_LOG=openvm_metal_common=debug` to see every kernel's GPU time (`metal_run`).

use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
    time::Instant,
};

use eyre::{eyre, Result};
use openvm_circuit::arch::{
    execution_mode::Segment, instructions::exe::VmExe, MatrixRecordArena, PreflightExecutionOutput,
    Streams, VirtualMachine, VmBuilder, VmInstance,
};
use openvm_metal_tracegen::{stats, SdkVmMetalBuilder};
use openvm_sdk_config::{SdkVmConfig, SdkVmCpuBuilder, TranspilerConfig};
use openvm_stark_backend::{
    p3_field::{PrimeCharacteristicRing, PrimeField32},
    p3_matrix::Matrix,
    prover::ProvingContext,
    StarkEngine,
};
use openvm_stark_sdk::config::{
    app_params_with_100_bits_security,
    baby_bear_poseidon2::{BabyBearPoseidon2CpuEngine, F},
};
use openvm_transpiler::{elf::Elf, FromElf};
use tracing::{field::Visit, span::Attributes, Event, Id, Subscriber};
use tracing_subscriber::{
    layer::{Context, SubscriberExt},
    registry::LookupSpan,
    util::SubscriberInitExt,
    EnvFilter, Layer,
};

type Engine = BabyBearPoseidon2CpuEngine;

const FIB_ELF: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../../openvm/crates/sdk/programs/examples/fibonacci.elf"
);
/// Guest memory is 2^29 bytes.
const MEM_SIZE: u32 = 1 << 29;

/// Wall time and GPU time of the spans of interest, by name (and AIR).
#[derive(Default)]
struct Timings {
    spans: Mutex<BTreeMap<String, Span>>,
}

/// Milliseconds: wall time, process CPU time, GPU time and wall time of the kernel runs inside.
#[derive(Default, Clone, Copy)]
struct Span {
    wall: f64,
    cpu: f64,
    gpu: f64,
    gpu_wall: f64,
    count: u64,
}

struct SpanData {
    key: String,
    start: Option<(Instant, f64)>,
}

/// User and system CPU time of the whole process, in milliseconds.
fn process_cpu_ms() -> f64 {
    let mut usage = std::mem::MaybeUninit::<libc::rusage>::uninit();
    // SAFETY: `getrusage` fills the struct it is given.
    let usage = unsafe {
        libc::getrusage(libc::RUSAGE_SELF, usage.as_mut_ptr());
        usage.assume_init()
    };
    let ms = |t: libc::timeval| t.tv_sec as f64 * 1e3 + t.tv_usec as f64 / 1e3;
    ms(usage.ru_utime) + ms(usage.ru_stime)
}

#[derive(Default)]
struct AirVisitor {
    air: String,
}

impl Visit for AirVisitor {
    fn record_str(&mut self, field: &tracing::field::Field, value: &str) {
        if field.name() == "air" {
            self.air = value.to_string();
        }
    }
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "air" {
            self.air = format!("{value:?}").trim_matches('"').to_string();
        }
    }
}

#[derive(Default)]
struct GpuVisitor {
    gpu_ms: f64,
    wall_ms: f64,
    is_run: bool,
}

impl Visit for GpuVisitor {
    fn record_f64(&mut self, field: &tracing::field::Field, value: f64) {
        match field.name() {
            "gpu_ms" => self.gpu_ms = value,
            "wall_ms" => self.wall_ms = value,
            _ => {}
        }
    }
    fn record_debug(&mut self, field: &tracing::field::Field, value: &dyn std::fmt::Debug) {
        if field.name() == "message" && format!("{value:?}") == "metal_run" {
            self.is_run = true;
        }
    }
}

struct TimingLayer(Arc<Timings>);

impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for TimingLayer {
    fn on_new_span(&self, attrs: &Attributes<'_>, id: &Id, ctx: Context<'_, S>) {
        let name = attrs.metadata().name();
        let key = match name {
            "single_trace_gen" => {
                let mut v = AirVisitor::default();
                attrs.record(&mut v);
                format!("chip {}", v.air)
            }
            "system_trace_gen" | "trace_gen" | "execute_preflight" => name.to_string(),
            _ => return,
        };
        ctx.span(id)
            .unwrap()
            .extensions_mut()
            .insert(SpanData { key, start: None });
    }

    fn on_enter(&self, id: &Id, ctx: Context<'_, S>) {
        if let Some(d) = ctx.span(id).unwrap().extensions_mut().get_mut::<SpanData>() {
            d.start = Some((Instant::now(), process_cpu_ms()));
        }
    }

    fn on_exit(&self, id: &Id, ctx: Context<'_, S>) {
        let span = ctx.span(id).unwrap();
        let mut ext = span.extensions_mut();
        if let Some(d) = ext.get_mut::<SpanData>() {
            if let Some((start, cpu)) = d.start.take() {
                let mut spans = self.0.spans.lock().unwrap();
                let e = spans.entry(d.key.clone()).or_default();
                e.wall += start.elapsed().as_secs_f64() * 1e3;
                e.cpu += process_cpu_ms() - cpu;
                e.count += 1;
            }
        }
    }

    fn on_event(&self, event: &Event<'_>, ctx: Context<'_, S>) {
        let mut v = GpuVisitor::default();
        event.record(&mut v);
        if !v.is_run {
            return;
        }
        // Attribute the kernel time to the innermost span of interest.
        let mut scope = ctx.event_scope(event);
        if let Some(scope) = scope.as_mut() {
            for span in scope {
                if let Some(d) = span.extensions().get::<SpanData>() {
                    let mut spans = self.0.spans.lock().unwrap();
                    let e = spans.entry(d.key.clone()).or_default();
                    e.gpu += v.gpu_ms;
                    e.gpu_wall += v.wall_ms;
                    return;
                }
            }
        }
    }
}

struct Args {
    n: u64,
    log_stacked: usize,
    builder: String,
    reps: usize,
    check: bool,
    prove: bool,
}

fn args() -> Args {
    let mut a = Args {
        n: 3_000_000,
        log_stacked: 24,
        builder: "both".into(),
        reps: 3,
        check: false,
        prove: false,
    };
    let mut it = std::env::args().skip(1);
    while let Some(arg) = it.next() {
        match arg.as_str() {
            "--n" => a.n = it.next().unwrap().parse().unwrap(),
            "--log-stacked" => a.log_stacked = it.next().unwrap().parse().unwrap(),
            "--builder" => a.builder = it.next().unwrap(),
            "--reps" => a.reps = it.next().unwrap().parse().unwrap(),
            "--check" => a.check = true,
            "--prove" => a.prove = true,
            other => panic!("unknown argument {other}"),
        }
    }
    a
}

struct Run<VB: VmBuilder<Engine>> {
    instance: VmInstance<Engine, VB>,
    pk: openvm_stark_backend::keygen::types::MultiStarkProvingKey<
        openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2Config,
    >,
}

fn make_run<VB>(
    builder: VB,
    config: &SdkVmConfig,
    exe: Arc<VmExe<F>>,
    log_stacked: usize,
) -> Run<VB>
where
    VB: VmBuilder<Engine, VmConfig = SdkVmConfig, RecordArena = MatrixRecordArena<F>>,
{
    let engine = Engine::new(app_params_with_100_bits_security(log_stacked));
    let (vm, pk) = VirtualMachine::new_with_keygen(engine, builder, config.clone()).unwrap();
    let cached = vm.commit_program_on_device(&exe.program);
    let instance = VmInstance::new(vm, exe, cached).unwrap();
    Run { instance, pk }
}

fn input(n: u64) -> Streams<F> {
    let bytes = n.to_le_bytes();
    Streams::new(vec![bytes
        .iter()
        .map(|b| F::from_u8(*b))
        .collect::<Vec<F>>()])
}

fn segments<VB>(run: &mut Run<VB>, n: u64) -> Result<Vec<Segment>>
where
    VB: VmBuilder<Engine, VmConfig = SdkVmConfig, RecordArena = MatrixRecordArena<F>>,
{
    let instance = &mut run.instance;
    instance.reset_state(input(n));
    let exe = instance.exe().clone();
    let vm = &mut instance.vm;
    let ctx = vm.build_metered_ctx(&exe);
    let interpreter = vm.metered_interpreter(&exe)?;
    let (segments, _) = interpreter.execute_metered(input(n), ctx)?;
    Ok(segments)
}

/// Preflight and trace generation of `segment`, which starts at the initial state.
fn trace_segment<VB>(
    run: &mut Run<VB>,
    n: u64,
    segment: &Segment,
) -> Result<(
    ProvingContext<
        openvm_cpu_backend::CpuBackend<
            openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2Config,
        >,
    >,
    f64,
    f64,
)>
where
    VB: VmBuilder<Engine, VmConfig = SdkVmConfig, RecordArena = MatrixRecordArena<F>>,
{
    let instance = &mut run.instance;
    instance.reset_state(input(n));
    let state = instance.state_mut().take().unwrap();
    let vm = &mut instance.vm;
    vm.transport_init_memory_to_device(&state.memory);
    let t = Instant::now();
    let PreflightExecutionOutput {
        system_records,
        record_arenas,
        to_state,
    } = vm.execute_preflight(
        &mut instance.interpreter,
        state,
        Some(segment.num_insns),
        &segment.trace_heights,
    )?;
    let preflight = t.elapsed().as_secs_f64() * 1e3;
    let t = Instant::now();
    let ctx = vm.generate_proving_ctx(system_records, record_arenas)?;
    let tracegen = t.elapsed().as_secs_f64() * 1e3;
    *instance.state_mut() = Some(to_state);
    Ok((ctx, preflight, tracegen))
}

fn report(label: &str, timings: &Timings, reps: usize, cells: usize) {
    let spans = timings.spans.lock().unwrap();
    let r = reps as f64;
    println!("== {label}: per replay (mean of {reps}), ms");
    println!(
        "   {:<68} {:>9} {:>9} {:>8} {:>9}",
        "", "wall", "cpu", "gpu", "gpu run wall"
    );
    let mut chips: Vec<_> = spans
        .iter()
        .filter(|(k, _)| k.starts_with("chip "))
        .map(|(k, v)| (k.clone(), *v))
        .collect();
    chips.sort_by(|a, b| b.1.wall.partial_cmp(&a.1.wall).unwrap());
    let mut total = Span::default();
    for (k, v) in &chips {
        total.wall += v.wall;
        total.cpu += v.cpu;
        total.gpu += v.gpu;
        total.gpu_wall += v.gpu_wall;
        println!(
            "   {:<68} {:>9.1} {:>9.1} {:>8.1} {:>9.1}",
            k.chars().take(68).collect::<String>(),
            v.wall / r,
            v.cpu / r,
            v.gpu / r,
            v.gpu_wall / r
        );
    }
    for k in ["system_trace_gen", "trace_gen", "execute_preflight"] {
        if let Some(v) = spans.get(k) {
            println!(
                "   {:<68} {:>9.1} {:>9.1} {:>8.1} {:>9.1}",
                k,
                v.wall / r,
                v.cpu / r,
                v.gpu / r,
                v.gpu_wall / r
            );
        }
    }
    println!(
        "   chips with records, total {:>9.1} {:>9.1} {:>8.1} {:>9.1}; cells in the segment {cells}",
        total.wall / r,
        total.cpu / r,
        total.gpu / r,
        total.gpu_wall / r
    );
}

fn run_builder<VB>(
    label: &str,
    builder: VB,
    config: &SdkVmConfig,
    exe: Arc<VmExe<F>>,
    args: &Args,
    timings: &Arc<Timings>,
) -> Result<
    ProvingContext<
        openvm_cpu_backend::CpuBackend<
            openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2Config,
        >,
    >,
>
where
    VB: VmBuilder<Engine, VmConfig = SdkVmConfig, RecordArena = MatrixRecordArena<F>>,
{
    let mut run = make_run(builder, config, exe, args.log_stacked);
    let segs = segments(&mut run, args.n)?;
    let segment = segs.first().ok_or_else(|| eyre!("no segment"))?;
    println!(
        "{label}: {} segment(s); first: {} instructions, trace heights {:?}",
        segs.len(),
        segment.num_insns,
        segment.trace_heights
    );
    // A warm-up replay, then the measured ones.
    let (mut last, _, _) = trace_segment(&mut run, args.n, segment)?;
    timings.spans.lock().unwrap().clear();
    let before = stats();
    let (mut pre_sum, mut gen_sum) = (0.0, 0.0);
    for _ in 0..args.reps {
        drop(last);
        let (ctx, pre, gen) = trace_segment(&mut run, args.n, segment)?;
        pre_sum += pre;
        gen_sum += gen;
        last = ctx;
    }
    let cells: usize = last
        .per_trace
        .iter()
        .map(|(_, c)| c.common_main.height() * c.common_main.width())
        .sum();
    let after = stats();
    report(label, timings, args.reps, cells);
    println!(
        "   preflight {:.1} ms, trace generation {:.1} ms (mean of {}); GPU chips {} (staged {}), CPU chips {}, fallbacks {}",
        pre_sum / args.reps as f64,
        gen_sum / args.reps as f64,
        args.reps,
        after.gpu_chips - before.gpu_chips,
        after.staged_chips - before.staged_chips,
        after.cpu_chips - before.cpu_chips,
        after.fallbacks - before.fallbacks,
    );
    if args.prove {
        let vm = &mut run.instance.vm;
        let t = Instant::now();
        let proof = vm.engine.prove(vm.pk(), last_clone(&last))?;
        println!("   proof in {:.1} s", t.elapsed().as_secs_f64());
        vm.engine.verify(&run.pk.get_vk(), &proof)?;
        println!("   proof verified");
    }
    Ok(last)
}

/// A copy of a proving context, so that it can be proved and compared.
fn last_clone(
    ctx: &ProvingContext<
        openvm_cpu_backend::CpuBackend<
            openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2Config,
        >,
    >,
) -> ProvingContext<
    openvm_cpu_backend::CpuBackend<
        openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2Config,
    >,
> {
    ProvingContext::new(
        ctx.per_trace
            .iter()
            .map(|(i, c)| {
                (
                    *i,
                    openvm_stark_backend::prover::AirProvingContext {
                        cached_mains: c.cached_mains.clone(),
                        common_main: c.common_main.clone(),
                        public_values: c.public_values.clone(),
                    },
                )
            })
            .collect(),
    )
}

fn main() -> Result<()> {
    let args = args();
    let timings = Arc::new(Timings::default());
    tracing_subscriber::registry()
        .with(TimingLayer(timings.clone()))
        .with(
            tracing_subscriber::fmt::layer()
                .with_writer(std::io::stderr)
                .with_filter(EnvFilter::from_default_env()),
        )
        .init();

    let mut config = SdkVmConfig::riscv32();
    // The prover's 32 GiB segment budget.
    config.system.config.segmentation_max_memory = 32 << 30;
    let elf = Elf::decode(&std::fs::read(FIB_ELF)?, MEM_SIZE)?;
    let exe = Arc::new(VmExe::from_elf(elf, config.transpiler())?);

    let mut cpu_ctx = None;
    if args.builder == "cpu" || args.builder == "both" {
        cpu_ctx = Some(run_builder(
            "cpu",
            SdkVmCpuBuilder,
            &config,
            exe.clone(),
            &args,
            &timings,
        )?);
    }
    let mut metal_ctx = None;
    if args.builder == "metal" || args.builder == "both" {
        metal_ctx = Some(run_builder(
            "metal",
            SdkVmMetalBuilder,
            &config,
            exe.clone(),
            &args,
            &timings,
        )?);
    }
    if let (true, Some(cpu), Some(metal)) = (args.check, &cpu_ctx, &metal_ctx) {
        assert_eq!(cpu.per_trace.len(), metal.per_trace.len());
        for ((i, a), (j, b)) in cpu.per_trace.iter().zip(&metal.per_trace) {
            assert_eq!(i, j);
            assert_eq!(a.public_values, b.public_values, "AIR {i}: public values");
            if a.common_main.values == b.common_main.values {
                continue;
            }
            // The Poseidon2 periphery chip lists its rows in the order of a concurrent hash map,
            // which varies between runs of the CPU builder as well. Its rows must still be the
            // same.
            let width = a.common_main.width();
            let sorted = |m: &openvm_stark_backend::p3_matrix::dense::RowMajorMatrix<F>| {
                let mut rows: Vec<Vec<F>> = m.values.chunks(width).map(|r| r.to_vec()).collect();
                rows.sort_by_key(|r| r.iter().map(|x| x.as_canonical_u32()).collect::<Vec<_>>());
                rows
            };
            assert!(
                sorted(&a.common_main) == sorted(&b.common_main),
                "AIR {i}: traces differ"
            );
            println!("AIR {i}: equal up to the order of its rows");
        }
        println!("traces of {} AIRs are identical", cpu.per_trace.len());
    }
    Ok(())
}
