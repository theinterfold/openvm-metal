//! A trace chip that fills its trace on the GPU and keeps the CPU chip as its fallback.

use std::{
    ptr,
    sync::{
        atomic::{AtomicU32, AtomicU64, Ordering::Relaxed},
        LazyLock,
    },
    time::Instant,
};

use openvm_circuit::arch::{RowMajorMatrixArena, TraceFiller, VmChipWrapper};
use openvm_circuit_primitives::{
    bitwise_op_lookup::SharedBitwiseOperationLookupChip, range_tuple::SharedRangeTupleCheckerChip,
    var_range::SharedVariableRangeCheckerChip, Chip,
};
use openvm_cpu_backend::CpuBackend;
use openvm_metal_common::{
    bytes_of, context, parallel_copy, Arg, MetalContext, MetalError, Pod, PooledBuffer, PAGE,
};
use openvm_stark_backend::{
    p3_field::PrimeCharacteristicRing,
    p3_matrix::{dense::RowMajorMatrix, Matrix},
    prover::{metal::check_enabled, AirProvingContext},
};
use openvm_stark_sdk::config::baby_bear_poseidon2::{BabyBearPoseidon2Config, F};
use rayon::prelude::*;

use crate::test_hooks::{injected_failure, FailPoint};

type SC = BabyBearPoseidon2Config;

/// The lookup chips whose counters a kernel feeds.
#[derive(Clone)]
pub struct Lookups {
    pub range_checker: SharedVariableRangeCheckerChip,
    pub bitwise: Option<SharedBitwiseOperationLookupChip<8>>,
    pub range_tuple: Option<SharedRangeTupleCheckerChip<2>>,
}

impl Lookups {
    /// Every counter, chip by chip.
    fn counters(&self) -> impl Iterator<Item = (&'static str, &AtomicU32)> {
        let range = self.range_checker.count.iter();
        let bitwise = self.bitwise.iter();
        let tuple = self.range_tuple.iter();
        range
            .map(|c| ("range checker", c))
            .chain(bitwise.flat_map(|b| {
                let range = b.count_range.iter().map(|c| ("bitwise range", c));
                range.chain(b.count_xor.iter().map(|c| ("bitwise xor", c)))
            }))
            .chain(tuple.flat_map(|t| t.count.iter().map(|c| ("range tuple", &**c))))
    }

    fn counts(&self) -> Vec<u32> {
        self.counters().map(|(_, c)| c.load(Relaxed)).collect()
    }
}

/// What the GPU needs to know about one AIR.
#[derive(Clone)]
pub struct KernelSpec {
    pub kernel: &'static str,
    /// Columns of the adapter. The core record starts at this word of the row.
    pub adapter_words: usize,
    /// Words at the start of a row that hold the record (adapter record and core record).
    pub record_words: usize,
    /// Columns of the AIR, which the kernel was written for.
    pub width: usize,
    /// A constant only the kernel knows about (`pointer_max_bits` for load/store).
    pub param: u32,
    pub timestamp_max_bits: u32,
    pub lookups: Lookups,
}

/// Constants of one launch; the layout is that of `TgArgs` in `tracegen.metal`.
#[repr(C)]
#[derive(Clone, Copy)]
struct KernelArgs {
    head_words: u64,
    row0: u32,
    rows: u32,
    width: u32,
    adapter_words: u32,
    ts_bits: u32,
    rmax: u32,
    rc_len: u32,
    p0: u32,
    p1: u32,
    bw_len: u32,
    rt_s1: u32,
    rt_len: u32,
}

// SAFETY: repr(C) with an 8-byte field first and twelve 4-byte fields after it: no padding.
unsafe impl Pod for KernelArgs {}

/// Counts of the GPU and CPU paths, for tests and logs.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct TracegenStats {
    /// Rows filled by the GPU.
    pub gpu_rows: u64,
    /// Chips that filled their trace on the GPU.
    pub gpu_chips: u64,
    /// The chips among them that ran on a copy of the rows, because the trace was too small to
    /// alias.
    pub staged_chips: u64,
    /// Chips that ran on the CPU because Metal is off, absent or the trace is small.
    pub cpu_chips: u64,
    /// Chips that started on the GPU, failed, and finished on the CPU.
    pub fallbacks: u64,
}

static GPU_ROWS: AtomicU64 = AtomicU64::new(0);
static GPU_CHIPS: AtomicU64 = AtomicU64::new(0);
static STAGED_CHIPS: AtomicU64 = AtomicU64::new(0);
static CPU_CHIPS: AtomicU64 = AtomicU64::new(0);
static FALLBACKS: AtomicU64 = AtomicU64::new(0);

/// The counters since the process started.
pub fn stats() -> TracegenStats {
    TracegenStats {
        gpu_rows: GPU_ROWS.load(Relaxed),
        gpu_chips: GPU_CHIPS.load(Relaxed),
        staged_chips: STAGED_CHIPS.load(Relaxed),
        cpu_chips: CPU_CHIPS.load(Relaxed),
        fallbacks: FALLBACKS.load(Relaxed),
    }
}

/// `OPENVM_METAL_TRACEGEN=0` keeps every chip on the CPU.
fn enabled() -> bool {
    static ON: LazyLock<bool> =
        LazyLock::new(|| std::env::var("OPENVM_METAL_TRACEGEN").map_or(true, |v| v != "0"));
    *ON
}

/// A chip of the rv32im extension whose trace the GPU can fill.
///
/// The records are in the trace arena as the CPU executors wrote them. The GPU turns each record
/// into its row in place; the CPU chip does the same on the CPU and is used when the GPU is off,
/// the trace is small or a step fails.
pub struct MetalChip<FILLER> {
    cpu: VmChipWrapper<F, FILLER>,
    spec: KernelSpec,
    /// Traces with fewer used rows than this are filled on the CPU.
    min_rows: usize,
}

impl<FILLER> MetalChip<FILLER> {
    pub fn new(cpu: VmChipWrapper<F, FILLER>, spec: KernelSpec) -> Self {
        let min_rows = context().map_or(usize::MAX, |ctx| ctx.min_gpu_len);
        Self {
            cpu,
            spec,
            min_rows,
        }
    }

    /// Sets the number of used rows from which the GPU fills a trace (tests use a small value).
    pub fn with_min_rows(mut self, min_rows: usize) -> Self {
        self.min_rows = min_rows;
        self
    }

    pub fn cpu_chip(&self) -> &VmChipWrapper<F, FILLER> {
        &self.cpu
    }
}

enum Outcome {
    /// The GPU filled every used row, on a copy of them if `staged`.
    Filled { staged: bool },
    /// The CPU fills the trace, by choice.
    Skipped,
}

impl<FILLER: TraceFiller<F>> MetalChip<FILLER> {
    fn fill(&self, trace: &mut RowMajorMatrix<F>, rows_used: usize) {
        let width = trace.width();
        // The kernel overwrites the records, so the CPU's copy of them is made first.
        let check = check_enabled().then(|| (trace.clone(), self.spec.lookups.counts()));
        match self.fill_gpu(trace, rows_used) {
            Ok(Outcome::Filled { staged }) => {
                GPU_CHIPS.fetch_add(1, Relaxed);
                if staged {
                    STAGED_CHIPS.fetch_add(1, Relaxed);
                }
                GPU_ROWS.fetch_add(rows_used as u64, Relaxed);
                // The rows past the used ones, as `TraceFiller::fill_trace` does.
                trace.values[rows_used * width..]
                    .par_chunks_exact_mut(width)
                    .for_each(|row| self.cpu.inner.fill_dummy_trace_row(row));
                if let Some((records, counts)) = check {
                    self.check(trace, records, &counts, rows_used);
                }
            }
            Ok(Outcome::Skipped) => {
                CPU_CHIPS.fetch_add(1, Relaxed);
                self.fill_cpu(trace, rows_used);
            }
            Err(e) => {
                tracing::warn!(
                    "openvm-metal: {} trace generation failed on the GPU, using the CPU: {e}",
                    self.spec.kernel
                );
                FALLBACKS.fetch_add(1, Relaxed);
                self.fill_cpu(trace, rows_used);
            }
        }
    }

    /// `OPENVM_METAL_CHECK=1`: fills `records`, the arena as the executors left it, on the CPU and
    /// panics unless its rows and lookup counts equal the GPU's. `before` holds the counters from
    /// before the GPU's counts were added; they end up with this chip's counts added once.
    fn check(
        &self,
        trace: &RowMajorMatrix<F>,
        mut records: RowMajorMatrix<F>,
        before: &[u32],
        rows_used: usize,
    ) {
        let kernel = self.spec.kernel;
        let lookups = &self.spec.lookups;
        let gpu = lookups.counts();
        for ((_, counter), &count) in lookups.counters().zip(before) {
            counter.store(count, Relaxed);
        }
        self.fill_cpu(&mut records, rows_used);
        if let Some(i) = (0..trace.values.len()).find(|&i| trace.values[i] != records.values[i]) {
            let width = trace.width();
            panic!(
                "tracegen_metal_check: {kernel} differs in row {}, column {}",
                i / width,
                i % width
            );
        }
        for (i, ((name, counter), &count)) in lookups.counters().zip(&gpu).enumerate() {
            let cpu = counter.load(Relaxed);
            assert!(
                cpu == count,
                "tracegen_metal_check: {kernel} differs in {name} count (counter {i}): \
                 CPU {cpu}, GPU {count}"
            );
        }
        tracing::info!(
            kernel,
            rows = rows_used,
            "tracegen_metal_check: Metal matches CPU"
        );
    }

    fn fill_cpu(&self, trace: &mut RowMajorMatrix<F>, rows_used: usize) {
        let mem_helper = self.cpu.mem_helper.as_borrowed();
        self.cpu.inner.fill_trace(&mem_helper, trace, rows_used);
    }

    fn fill_gpu(
        &self,
        trace: &mut RowMajorMatrix<F>,
        rows_used: usize,
    ) -> Result<Outcome, MetalError> {
        let Some(ctx) = context().filter(|_| enabled()) else {
            return Ok(Outcome::Skipped);
        };
        if rows_used == 0 || rows_used < self.min_rows {
            return Ok(Outcome::Skipped);
        }
        injected_failure(FailPoint::Setup)?;
        let started = Instant::now();
        let width = trace.width();
        if width != self.spec.width {
            return Err(MetalError(format!(
                "{} expects {} columns, the AIR has {width}",
                self.spec.kernel, self.spec.width
            )));
        }
        let row_bytes = width * size_of::<F>();
        if u32::try_from(rows_used).is_err() {
            return Err(MetalError("more than 2^32 rows in one trace".into()));
        }

        let lookups = &self.spec.lookups;
        let rc_len = lookups.range_checker.count.len();
        let bw_len = lookups.bitwise.as_ref().map_or(0, |b| b.count_range.len());
        let (rt_s1, rt_len) = lookups
            .range_tuple
            .as_ref()
            .map_or((0, 0), |t| (t.sizes()[1], t.count.len()));
        let hist = Histograms::new(ctx, rc_len, bw_len, rt_len)?;
        let t_hist = started.elapsed();

        // SAFETY: `F` is a `repr(transparent)` Montgomery `u32`.
        let words: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(
                trace.values.as_mut_ptr() as *mut u32,
                trace.values.len(),
            )
        };
        let start = words.as_ptr() as usize;
        // The rows that lie inside whole pages run on the GPU in place; the few at either end run
        // on the CPU. The allocator may place the trace anywhere in a page.
        let first_page = start.next_multiple_of(PAGE);
        let end_page = (start + rows_used * row_bytes) / PAGE * PAGE;
        let head_bytes = first_page - start;
        let r0 = head_bytes.div_ceil(row_bytes);
        let r1 = if end_page > first_page {
            (end_page - start) / row_bytes
        } else {
            0
        };
        let in_place = r1 > r0 && r1 - r0 >= self.min_rows;

        let (mut t_alias, mut t_save, mut t_kernel) = Default::default();
        let mut args = KernelArgs {
            head_words: 0,
            row0: 0,
            rows: 0,
            width: width as u32,
            adapter_words: self.spec.adapter_words as u32,
            ts_bits: self.spec.timestamp_max_bits,
            rmax: lookups.range_checker.range_max_bits() as u32,
            rc_len: rc_len as u32,
            p0: self.spec.param,
            p1: 0,
            bw_len: bw_len as u32,
            rt_s1,
            rt_len: rt_len as u32,
        };

        if in_place {
            args.head_words = (head_bytes / 4) as u64;
            args.row0 = r0 as u32;
            args.rows = (r1 - r0) as u32;
            let n = r1 - r0;
            let end_words = (end_page - start) / 4;
            let (alias_words, saved_words) = (
                &mut words[head_bytes / 4..end_words],
                n * self.spec.record_words,
            );
            let alias = ctx.buffer_alias_mut(alias_words)?;
            let saved = ctx.pooled(saved_words * 4)?;
            t_alias = started.elapsed();
            // Save the records first, so that a failing step leaves them as the executor wrote
            // them.
            let save_args = KernelArgs {
                p0: self.spec.record_words as u32,
                ..args
            };
            ctx.run(|batch| {
                // SAFETY: the kernel reads the rows of this launch inside `alias` and writes
                // `saved`, which holds `record_words` words per row.
                unsafe {
                    batch.dispatch(
                        "tg_save",
                        &[
                            Arg::Buf(&alias, 0),
                            Arg::Bytes(bytes_of(&save_args)),
                            Arg::Buf(&saved, 0),
                        ],
                        n,
                    )
                }
            })?;
            t_save = started.elapsed();
            let result = self.run_kernel(ctx, &alias, &args, &hist, n);
            t_kernel = started.elapsed();
            drop(alias);
            let result = result.and_then(|()| hist.check());
            if let Err(e) = result {
                self.restore(trace, &saved, r0, r1);
                return Err(e);
            }
        } else {
            // Too small to alias: run the kernel on a copy of the used rows and copy it back.
            let bytes = rows_used * row_bytes;
            args.rows = rows_used as u32;
            let stage = ctx.pooled(bytes)?;
            // SAFETY: `stage` holds `bytes` bytes and the trace has at least that many; the buffers
            // do not overlap.
            unsafe { parallel_copy(trace.values.as_ptr() as *const u8, stage.contents(), bytes) };
            self.run_kernel(ctx, &stage, &args, &hist, rows_used)?;
            hist.check()?;
            t_kernel = started.elapsed();
            // SAFETY: as above, in the other direction.
            unsafe {
                parallel_copy(
                    stage.contents(),
                    trace.values.as_mut_ptr() as *mut u8,
                    bytes,
                )
            };
        }

        // Tests only: a wrong value or a wrong count that `OPENVM_METAL_CHECK=1` must catch.
        if injected_failure(FailPoint::CorruptRow).is_err() {
            trace.values[(rows_used / 2) * width] += F::ONE;
        }
        if injected_failure(FailPoint::CorruptCount).is_err() {
            lookups.range_checker.count[0].fetch_add(1, Relaxed);
        }
        hist.merge(&self.spec.lookups);
        let t_merge = started.elapsed();

        // The rows the GPU did not take, if any.
        if in_place {
            let mem_helper = self.cpu.mem_helper.as_borrowed();
            for r in (0..r0).chain(r1..rows_used) {
                self.cpu
                    .inner
                    .fill_trace_row(&mem_helper, &mut trace.values[r * width..(r + 1) * width]);
            }
        }
        let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
        tracing::debug!(
            kernel = self.spec.kernel,
            rows = rows_used,
            in_place,
            hist_ms = ms(t_hist),
            alias_ms = ms(t_alias.saturating_sub(t_hist)),
            save_ms = ms(t_save.saturating_sub(t_alias)),
            kernel_ms = ms(t_kernel.saturating_sub(t_save.max(t_hist))),
            merge_ms = ms(t_merge.saturating_sub(t_kernel)),
            total_ms = ms(started.elapsed()),
            "tracegen_chip"
        );
        Ok(Outcome::Filled { staged: !in_place })
    }

    fn run_kernel(
        &self,
        ctx: &'static MetalContext,
        trace: &openvm_metal_common::MetalBuffer,
        args: &KernelArgs,
        hist: &Histograms,
        threads: usize,
    ) -> Result<(), MetalError> {
        injected_failure(FailPoint::Kernel)?;
        ctx.run(|batch| {
            // SAFETY: each thread reads and writes only its own row of `trace`, inside the rows of
            // this launch; the histograms are sized from the chips' counters and the kernel checks
            // every index against them.
            unsafe {
                batch.dispatch(
                    self.spec.kernel,
                    &[
                        Arg::Buf(trace, 0),
                        Arg::Bytes(bytes_of(args)),
                        Arg::Buf(&hist.rc, 0),
                        Arg::Buf(hist.bw.as_deref().unwrap_or(&*hist.rc), 0),
                        Arg::Buf(hist.rt.as_deref().unwrap_or(&*hist.rc), 0),
                    ],
                    threads,
                )
            }
        })?;
        injected_failure(FailPoint::AfterKernel)
    }

    /// Puts the saved records back into rows `r0..r1`.
    fn restore(&self, trace: &mut RowMajorMatrix<F>, saved: &PooledBuffer, r0: usize, r1: usize) {
        let width = trace.width();
        let record_words = self.spec.record_words;
        // SAFETY: `saved` holds `record_words` words for each of the `r1 - r0` rows; the GPU is
        // done.
        let saved: &[u32] = unsafe { saved.as_slice() };
        // SAFETY: `F` is a `repr(transparent)` Montgomery `u32`.
        let values: &mut [u32] = unsafe {
            std::slice::from_raw_parts_mut(
                trace.values.as_mut_ptr() as *mut u32,
                trace.values.len(),
            )
        };
        values[r0 * width..r1 * width]
            .par_chunks_exact_mut(width)
            .zip(saved.par_chunks_exact(record_words))
            .for_each(|(row, record)| row[..record_words].copy_from_slice(record));
    }
}

/// The GPU's counters of the lookup chips a kernel feeds, to be added to the CPU counters.
struct Histograms {
    /// `rc_len` counts and an error word after them.
    rc: PooledBuffer,
    rc_len: usize,
    /// `None` for a kernel that does not feed the chip; the kernel is then bound to `rc` instead.
    bw: Option<PooledBuffer>,
    bw_len: usize,
    rt: Option<PooledBuffer>,
    rt_len: usize,
}

impl Histograms {
    fn new(
        ctx: &'static MetalContext,
        rc_len: usize,
        bw_len: usize,
        rt_len: usize,
    ) -> Result<Self, MetalError> {
        let zeroed = |words: usize| -> Result<PooledBuffer, MetalError> {
            let buf = ctx.pooled(words * 4)?;
            // SAFETY: the buffer holds at least `words` words.
            unsafe { ptr::write_bytes(buf.contents(), 0, words * 4) };
            Ok(buf)
        };
        Ok(Self {
            rc: zeroed(rc_len + 1)?,
            rc_len,
            bw: (bw_len > 0).then(|| zeroed(2 * bw_len)).transpose()?,
            bw_len,
            rt: (rt_len > 0).then(|| zeroed(rt_len)).transpose()?,
            rt_len,
        })
    }

    /// `Err` if a kernel saw a count outside its histogram.
    fn check(&self) -> Result<(), MetalError> {
        injected_failure(FailPoint::Check)?;
        // SAFETY: the kernels are done and the buffer holds `rc_len + 1` words.
        let failed = unsafe { *(self.rc.contents() as *const u32).add(self.rc_len) };
        if failed != 0 {
            return Err(MetalError(
                "a lookup count was outside its histogram".to_string(),
            ));
        }
        Ok(())
    }

    /// Adds the GPU's counts to the chips' counters.
    fn merge(&self, lookups: &Lookups) {
        // SAFETY: the kernels are done; each buffer holds the words read below.
        let rc: &[u32] = unsafe { &self.rc.as_slice::<u32>()[..self.rc_len] };
        add_counts(rc, &lookups.range_checker.count);
        if let (Some(bitwise), Some(bw)) = (&lookups.bitwise, &self.bw) {
            // SAFETY: as above.
            let bw: &[u32] = unsafe { &bw.as_slice::<u32>()[..2 * self.bw_len] };
            add_counts(&bw[..self.bw_len], &bitwise.count_range);
            add_counts(&bw[self.bw_len..], &bitwise.count_xor);
        }
        if let (Some(tuple), Some(rt)) = (&lookups.range_tuple, &self.rt) {
            // SAFETY: as above.
            let rt: &[u32] = unsafe { &rt.as_slice::<u32>()[..self.rt_len] };
            rt.par_chunks(1 << 14)
                .zip(tuple.count.par_chunks(1 << 14))
                .for_each(|(counts, atomics)| {
                    for (&n, atomic) in counts.iter().zip(atomics) {
                        if n != 0 {
                            atomic.fetch_add(n, Relaxed);
                        }
                    }
                });
        }
    }
}

fn add_counts(counts: &[u32], atomics: &[AtomicU32]) {
    counts
        .par_chunks(1 << 14)
        .zip(atomics.par_chunks(1 << 14))
        .for_each(|(counts, atomics)| {
            for (&n, atomic) in counts.iter().zip(atomics) {
                if n != 0 {
                    atomic.fetch_add(n, Relaxed);
                }
            }
        });
}

impl<FILLER, RA> Chip<RA, CpuBackend<SC>> for MetalChip<FILLER>
where
    FILLER: TraceFiller<F>,
    RA: RowMajorMatrixArena<F>,
{
    fn generate_proving_ctx(&self, arena: RA) -> AirProvingContext<CpuBackend<SC>> {
        let rows_used = arena.trace_offset() / arena.width();
        let mut trace = arena.into_matrix();
        self.fill(&mut trace, rows_used);
        AirProvingContext::simple(trace, self.cpu.inner.generate_public_values())
    }
}
