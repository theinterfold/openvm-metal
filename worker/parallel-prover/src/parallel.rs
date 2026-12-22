//! Benchmark variant: the same proof as `sdk.app_prover(exe).prove(input)` followed by
//! `sdk.agg_prover().prove_vm(..)`, scheduled over `workers` threads (see `sched.rs`).
//!
//! The producer runs preflight only, one segment after the next, from the segment boundaries a
//! metering thread streams to it. Each worker owns a VM (built on first use), generates the
//! segment's trace from the preflight records and a snapshot of the segment's initial memory, and
//! proves it. Aggregation nodes run on the same workers as soon as their children are done, so
//! leaves start during the application stage. The tree is `AggProver::prove_vm`'s tree.
//!
//! Memory is bounded by `pending` queued segments (each holds a memory snapshot and its preflight
//! records) plus one segment per worker plus the one the producer is building.
use std::{
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc, Arc, Condvar, Mutex, Once,
    },
    time::{Duration, Instant},
};

use eyre::{eyre, Result, WrapErr};
use openvm_circuit::{
    arch::{
        execution_mode::{MeteredCtx, Segment},
        hasher::poseidon2::vm_poseidon2_hasher,
        instructions::exe::VmExe,
        ExecutionError, ExitCode, PreflightExecutionOutput, VmBuilder, VmExecState, VmExecutor,
        VmInstance,
    },
    system::{
        memory::{merkle::public_values::UserPublicValuesProof, online::GuestMemory, CHUNK},
        SystemRecords,
    },
};
use openvm_continuations::{circuit::inner::ProofsType, prover::ChildVkKind};
use openvm_metal_tracegen::SdkVmMetalBuilder;
use openvm_sdk::{
    prover::{
        vm::{new_local_prover, types::VmProvingKey},
        AggProver, InternalLayerMetadata,
    },
    DefaultStarkEngine, StdIn, F, SC,
};
use openvm_sdk_config::SdkVmConfig;
use openvm_stark_backend::{proof::Proof, StarkEngine};
use openvm_verify_stark_host::VmStarkProof;

use crate::{
    sched::{self, Executor, Fanout, Node, NodeKind, Submitter},
    stages,
};

// The scheduler drives the CPU prover (with Metal when OPENVM_METAL=1); a CUDA build would need the
// SDK's GPU builder and aggregation engine. Use the Interfold worker for CUDA.
#[cfg(feature = "cuda")]
compile_error!("worker/parallel-prover supports the CPU/Metal backend only");

type Engine = DefaultStarkEngine;
type Vm = VmInstance<Engine, SdkVmMetalBuilder>;
type RecordArena = <SdkVmMetalBuilder as VmBuilder<Engine>>::RecordArena;
/// The engine `AggProver` uses on a CPU build (sdk/src/prover/agg.rs).
type AggEngine = openvm_stark_sdk::config::baby_bear_poseidon2::BabyBearPoseidon2CpuEngine;

/// What a worker needs to build a segment's trace: the memory the segment starts from and the
/// records its preflight left.
struct SegmentJob {
    memory: GuestMemory,
    records: SystemRecords<F>,
    arenas: Vec<RecordArena>,
}

/// Limits how many segment proofs run at once. A segment proof uses most of the GPU and tens of GiB of
/// buffers, so proofs side by side evict each other's buffers and all of them get slower.
struct Gate {
    free: Mutex<usize>,
    freed: Condvar,
}

/// A place in a [`Gate`], given back when dropped.
struct Place<'a>(&'a Gate);

impl Gate {
    fn new(places: usize) -> Self {
        Self {
            free: Mutex::new(places.max(1)),
            freed: Condvar::new(),
        }
    }

    fn enter(&self) -> Place<'_> {
        let free = self.free.lock().unwrap_or_else(|e| e.into_inner());
        let mut free = self
            .freed
            .wait_while(free, |free| *free == 0)
            .unwrap_or_else(|e| e.into_inner());
        *free -= 1;
        Place(self)
    }
}

impl Drop for Place<'_> {
    fn drop(&mut self) {
        *self.0.free.lock().unwrap_or_else(|e| e.into_inner()) += 1;
        self.0.freed.notify_one();
    }
}

struct SegmentWork<'a> {
    vm_pk: &'a VmProvingKey<SdkVmConfig>,
    exe: Arc<VmExe<F>>,
    agg: &'a AggProver,
    /// The memory top tree after the highest segment traced so far. The last segment's is the final
    /// memory's, which the user public values need.
    top_tree: Mutex<Option<(usize, Vec<[F; CHUNK]>)>>,
    /// When the last application proof finished, in milliseconds since the stage clock started.
    app_done_ms: AtomicU64,
    gate: Gate,
}

fn millis() -> u64 {
    stages::elapsed().as_millis() as u64
}

impl Executor for SegmentWork<'_> {
    type Seg = SegmentJob;
    type Proof = Proof<SC>;
    /// The worker's VM, built when it first gets a segment.
    type Worker = Option<Vm>;

    fn new_worker(&self, _: usize) -> Result<Self::Worker> {
        Ok(None)
    }

    fn prove_segment(
        &self,
        worker: &mut Self::Worker,
        idx: usize,
        job: SegmentJob,
    ) -> Result<Proof<SC>> {
        let started = Instant::now();
        if worker.is_none() {
            let instance: Vm = new_local_prover(SdkVmMetalBuilder, self.vm_pk, self.exe.clone())
                .wrap_err("Cannot build a worker VM")?;
            *worker = Some(instance);
        }
        let vm = &mut worker.as_mut().expect("built above").vm;
        let SegmentJob {
            memory,
            records,
            arenas,
        } = job;
        vm.transport_init_memory_to_device(&memory);
        drop(memory);
        let ctx = vm
            .generate_proving_ctx(records, arenas)
            .wrap_err_with(|| format!("Cannot generate the trace of segment {idx}"))?;
        let traced = started.elapsed();
        if let Some(top) = vm.memory_top_tree() {
            let mut slot = self.top_tree.lock().unwrap_or_else(|e| e.into_inner());
            if slot.as_ref().is_none_or(|(have, _)| *have < idx) {
                *slot = Some((idx, top.to_vec()));
            }
        }
        let place = self.gate.enter();
        let entered = started.elapsed();
        let proof = vm
            .engine
            .prove(vm.pk(), ctx)
            .wrap_err_with(|| format!("Cannot prove segment {idx}"))?;
        drop(place);
        self.app_done_ms.fetch_max(millis(), Ordering::Relaxed);
        stages::line(format_args!(
            "segment {idx} proved: trace {:.1}s, waited {:.1}s, proof {:.1}s",
            traced.as_secs_f64(),
            (entered - traced).as_secs_f64(),
            (started.elapsed() - entered).as_secs_f64()
        ));
        Ok(proof)
    }

    fn aggregate(&self, _: &mut Self::Worker, node: &Node<Proof<SC>>) -> Result<Proof<SC>> {
        static FIRST: Once = Once::new();
        FIRST.call_once(|| eprintln!("OpenVM: aggregating the application proof"));
        let started = Instant::now();
        let (kind, name) = match node.kind {
            NodeKind::Leaf => (ChildVkKind::App, "leaf"),
            NodeKind::InternalForLeaf => (ChildVkKind::Standard, "internal-for-leaf"),
            NodeKind::InternalRecursive { first: true } => {
                (ChildVkKind::Standard, "internal-recursive")
            }
            NodeKind::InternalRecursive { first: false } => {
                (ChildVkKind::RecursiveSelf, "internal-recursive")
            }
        };
        // The provers differ in their const parameter, so each arm names its own.
        let proof = match node.kind {
            NodeKind::Leaf => self
                .agg
                .leaf_prover
                .agg_prove_no_def::<AggEngine>(&node.children, kind),
            NodeKind::InternalForLeaf => self
                .agg
                .internal_for_leaf_prover
                .agg_prove_no_def::<AggEngine>(&node.children, kind),
            NodeKind::InternalRecursive { .. } => self
                .agg
                .internal_recursive_prover
                .agg_prove_no_def::<AggEngine>(&node.children, kind),
        }
        .wrap_err_with(|| format!("Cannot aggregate {name} node {}", node.idx))?;
        stages::line(format_args!(
            "{name} {} (layer {}) aggregated {} proofs: {:.1}s",
            node.idx,
            node.layer,
            node.children.len(),
            started.elapsed().as_secs_f64()
        ));
        Ok(proof)
    }
}

enum Metered {
    Segment(Segment),
    Done,
    Failed(String),
}

/// What the metering thread takes from the producer's VM, which is not `Sync`.
struct MeterJob {
    executor: VmExecutor<F, SdkVmConfig>,
    ctx: MeteredCtx,
    executor_idx_to_air_idx: Vec<usize>,
    input: StdIn<F>,
    workers: usize,
}

/// Metered execution on its own thread. It suspends at every segment boundary and sends the
/// segments found so far, so preflight of segment 0 starts while the guest still runs. A
/// suspension leaves the state slightly past the boundary, so only the segment records are used.
fn meter(
    job: MeterJob,
    exe: &VmExe<F>,
    tx: &mpsc::Sender<Metered>,
    stop: &AtomicBool,
) -> Result<()> {
    let MeterJob {
        executor,
        ctx,
        executor_idx_to_air_idx,
        input,
        workers,
    } = job;
    let started = Instant::now();
    let interpreter = executor.metered_instance(exe, &executor_idx_to_air_idx)?;
    let ctx = ctx.with_suspend_on_segment(true);
    let mut exec = VmExecState::new(interpreter.create_initial_vm_state(input), ctx);
    let mut sent = 0;
    loop {
        exec = interpreter.execute_metered_until_suspend(exec)?;
        let segments = exec.ctx.segments();
        for segment in &segments[sent..] {
            if tx.send(Metered::Segment(segment.clone())).is_err() {
                return Ok(());
            }
        }
        sent = segments.len();
        match exec.exit_code {
            Err(e) => return Err(e.into()),
            Ok(Some(code)) if code != ExitCode::Success as u32 => {
                return Err(ExecutionError::FailedWithExitCode(code).into())
            }
            Ok(Some(_)) => break,
            Ok(None) if stop.load(Ordering::Relaxed) => return Ok(()),
            Ok(None) => {}
        }
    }
    eprintln!("OpenVM: {sent} segments, {workers} proving workers");
    stages::line(format_args!(
        "stage metering: {:.1}s, overlapped with preflight",
        started.elapsed().as_secs_f64()
    ));
    let _ = tx.send(Metered::Done);
    Ok(())
}

#[derive(Default)]
struct ProducerTimes {
    snapshot: Duration,
    preflight: Duration,
    blocked: Duration,
}

#[derive(Clone, Copy, Debug)]
pub struct Settings {
    pub workers: usize,
    /// Segment jobs that may wait for a worker.
    pub pending: usize,
    /// Segment proofs that may run at the same time.
    pub proofs: usize,
}

/// Proves the guest and aggregates the segment proofs into the proof `AggProver::prove_vm`
/// returns. `check` is called before every segment and reports a failure elsewhere (a background
/// load) so the run stops early.
pub fn prove_aggregated(
    vm_pk: &VmProvingKey<SdkVmConfig>,
    agg: &AggProver,
    exe: VmExe<F>,
    input: StdIn<F>,
    settings: Settings,
    mut check: impl FnMut() -> Result<()>,
) -> Result<(VmStarkProof, InternalLayerMetadata)> {
    let workers = settings.workers.max(1);
    let exe = Arc::new(exe);
    let mut instance: Vm = new_local_prover(SdkVmMetalBuilder, vm_pk, exe.clone())?;
    instance.reset_state(input.clone());
    let mut state = instance.state_mut().take();
    let vm = &instance.vm;
    let interpreter = &mut instance.interpreter;

    let work = SegmentWork {
        vm_pk,
        exe: exe.clone(),
        agg,
        top_tree: Mutex::new(None),
        app_done_ms: AtomicU64::new(0),
        gate: Gate::new(settings.proofs),
    };
    let fan = Fanout {
        leaf: agg.agg_tree_config.num_children_leaf,
        internal: agg.agg_tree_config.num_children_internal,
    };
    let producer = |submitter: &mut Submitter<'_, SegmentWork<'_>>| -> Result<_> {
        let (tx, rx) = mpsc::channel();
        let stop = AtomicBool::new(false);
        let mut times = ProducerTimes::default();
        std::thread::scope(|scope| {
            let stop = &stop;
            let exe = &*exe;
            let job = MeterJob {
                executor: vm.executor().clone(),
                ctx: vm.build_metered_ctx(exe),
                executor_idx_to_air_idx: vm.executor_idx_to_air_idx(),
                input,
                workers,
            };
            scope.spawn(move || {
                if let Err(e) = meter(job, exe, &tx, stop) {
                    let _ = tx.send(Metered::Failed(format!("{e:#}")));
                }
            });
            let result = (|| -> Result<()> {
                let mut count = 0;
                loop {
                    check()?;
                    let Segment {
                        num_insns,
                        trace_heights,
                        ..
                    } = match rx.recv() {
                        Ok(Metered::Segment(segment)) => segment,
                        Ok(Metered::Done) => return Ok(()),
                        Ok(Metered::Failed(e)) => return Err(eyre!("Metered execution: {e}")),
                        Err(_) => return Err(eyre!("The metering thread stopped early")),
                    };
                    let from_state = state.take().expect("VmState missing for segment");
                    let t = Instant::now();
                    let memory = from_state.memory.clone();
                    times.snapshot += t.elapsed();
                    let t = Instant::now();
                    let PreflightExecutionOutput {
                        system_records,
                        record_arenas,
                        to_state,
                    } = vm.execute_preflight(
                        interpreter,
                        from_state,
                        Some(num_insns),
                        &trace_heights,
                    )?;
                    times.preflight += t.elapsed();
                    state = Some(to_state);
                    let t = Instant::now();
                    submitter.submit(SegmentJob {
                        memory,
                        records: system_records,
                        arenas: record_arenas,
                    })?;
                    times.blocked += t.elapsed();
                    count += 1;
                    if count == 1 {
                        stages::line("preflight started: the first segment is queued");
                    }
                }
            })();
            stop.store(true, Ordering::Relaxed);
            result
        })?;
        Ok((state.take().expect("final VmState"), times))
    };

    let stage = stages::Stage::begin("application and aggregation");
    let (root, meta, (final_state, times)) =
        sched::run(&work, fan, workers, settings.pending, producer)?;
    stage.end("");
    stages::line(format_args!(
        "application proofs done at +{:.1}s; producer: preflight {:.1}s, memory snapshots {:.1}s, \
         waiting for a free worker {:.1}s",
        work.app_done_ms.load(Ordering::Relaxed) as f64 / 1000.0,
        times.preflight.as_secs_f64(),
        times.snapshot.as_secs_f64(),
        times.blocked.as_secs_f64(),
    ));

    let (_, top_tree) = work
        .top_tree
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .take()
        .ok_or_else(|| eyre!("No worker reported the final memory tree"))?;
    let system = vm.config().as_ref();
    let user_public_values = UserPublicValuesProof::compute(
        system.memory_config.memory_dimensions(),
        system.num_public_values,
        &vm_poseidon2_hasher(),
        &final_state.memory.memory,
        &top_tree,
    );
    Ok((
        VmStarkProof {
            inner: root,
            user_pvs_proof: user_public_values,
            deferral_merkle_proofs: None,
        },
        InternalLayerMetadata {
            internal_recursive_layer: meta.internal_recursive_layer,
            internal_node_idx: meta.internal_node_idx,
            proofs_type: ProofsType::Vm,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use openvm_sdk::{
        config::{AggregationSystemParams, AppConfig, DEFAULT_APP_L_SKIP},
        keygen::AppProvingKey,
        Sdk,
    };
    use openvm_stark_sdk::config::app_params_with_100_bits_security;
    use std::path::PathBuf;

    /// The SDK's fibonacci example: `FIBONACCI_ELF`, the sibling OpenVM checkout, or the SDK
    /// crate in cargo's git checkouts.
    fn fibonacci_elf() -> Option<Vec<u8>> {
        let mut candidates = vec![];
        if let Some(path) = std::env::var_os("FIBONACCI_ELF") {
            candidates.push(PathBuf::from(path));
        }
        let example = "crates/sdk/programs/examples/fibonacci.elf";
        candidates.push(
            PathBuf::from(env!("CARGO_MANIFEST_DIR"))
                .join("../../../openvm")
                .join(example),
        );
        let cargo_home = std::env::var_os("CARGO_HOME")
            .map(PathBuf::from)
            .or_else(|| std::env::var_os("HOME").map(|h| PathBuf::from(h).join(".cargo")));
        if let Some(checkouts) = cargo_home.map(|h| h.join("git/checkouts")) {
            for repo in std::fs::read_dir(checkouts).into_iter().flatten().flatten() {
                for rev in std::fs::read_dir(repo.path())
                    .into_iter()
                    .flatten()
                    .flatten()
                {
                    candidates.push(rev.path().join(example));
                }
            }
        }
        candidates.into_iter().find_map(|p| std::fs::read(p).ok())
    }

    /// An SDK over the SDK's own fibonacci example. A 1 GiB segment memory limit, set on the key
    /// as the worker sets its own, splits the guest into 16 segments; the default limit does not.
    fn fibonacci_sdk(elf: &[u8]) -> (Sdk, Arc<VmExe<F>>, StdIn<F>) {
        let mut app_pk = AppProvingKey::keygen(AppConfig::riscv32(
            app_params_with_100_bits_security(DEFAULT_APP_L_SKIP + 19),
        ))
        .unwrap();
        Arc::get_mut(&mut app_pk.app_vm_pk)
            .unwrap()
            .vm_config
            .system
            .config
            .segmentation_max_memory = 1 << 30;
        let sdk = Sdk::builder()
            .app_pk(app_pk)
            .agg_params(AggregationSystemParams::default())
            .build()
            .unwrap();
        let exe = sdk.convert_to_exe(elf).unwrap();
        let mut stdin = StdIn::default();
        stdin.write(&1000u64);
        (sdk, exe, stdin)
    }

    /// Proves fibonacci(1000) in 16 segments: four leaves, two internal-for-leaf nodes and one
    /// recursive node. The aggregated proof must verify and match what the SDK's sequential
    /// `AggProver::prove_vm` returns for the same application proofs.
    #[test]
    fn the_aggregated_proof_of_a_multi_segment_guest_verifies() {
        let Some(elf) = fibonacci_elf() else {
            eprintln!("skipped: set FIBONACCI_ELF to the SDK's fibonacci.elf");
            return;
        };
        let (sdk, exe, stdin) = fibonacci_sdk(&elf);
        let baseline = sdk.prover(exe.clone()).unwrap().generate_baseline();
        let continuation = sdk
            .app_prover(exe.clone())
            .unwrap()
            .prove(stdin.clone())
            .unwrap();
        assert_eq!(continuation.per_segment.len(), 16);
        let (expected, expected_meta) = sdk.agg_prover().prove_vm(continuation).unwrap();

        let (proof, meta) = prove_aggregated(
            &sdk.app_pk().app_vm_pk,
            &sdk.agg_prover(),
            (*exe).clone(),
            stdin,
            Settings {
                workers: 3,
                pending: 1,
                proofs: 1,
            },
            || Ok(()),
        )
        .unwrap();

        Sdk::verify_proof(sdk.agg_vk().as_ref().clone(), baseline, &proof).unwrap();
        // Four leaves, two internal-for-leaf nodes, one internal-recursive node.
        assert_eq!(expected_meta.internal_recursive_layer, 1);
        assert_eq!(expected_meta.internal_node_idx, 2);
        assert_eq!(
            meta.internal_recursive_layer,
            expected_meta.internal_recursive_layer
        );
        assert_eq!(meta.internal_node_idx, expected_meta.internal_node_idx);
        assert_eq!(
            serde_json::to_value(&proof.user_pvs_proof).unwrap(),
            serde_json::to_value(&expected.user_pvs_proof).unwrap()
        );
    }

    #[test]
    fn a_failing_check_stops_the_run_before_it_proves() {
        let Some(elf) = fibonacci_elf() else {
            eprintln!("skipped: set FIBONACCI_ELF to the SDK's fibonacci.elf");
            return;
        };
        let (sdk, exe, stdin) = fibonacci_sdk(&elf);
        let err = prove_aggregated(
            &sdk.app_pk().app_vm_pk,
            &sdk.agg_prover(),
            (*exe).clone(),
            stdin,
            Settings {
                workers: 2,
                pending: 1,
                proofs: 1,
            },
            || Err(eyre!("the Halo2 key failed to load")),
        )
        .map(|_| ())
        .unwrap_err()
        .to_string();
        assert!(err.contains("the Halo2 key failed to load"), "{err}");
    }
}
