//! openvm-metal: the batch-constraint sumcheck's PLE fold and MLE folds on the GPU.
//!
//! After `r_0` the CPU prover folds every row-major trace matrix (`2^l_skip` rows into one,
//! with barycentric weights) and then halves the height in every MLE round. Here the PLE fold
//! reads the row-major traces through `buffer_view` and writes one column-major block per trace
//! into a pooled buffer, `ef4 m[col * num_x + x]`, with the rotated copies as extra columns after
//! the columns they rotate. The MLE folds ping-pong between two pooled buffers. Dense packing of
//! the blocks in order of decreasing height puts the block of a trace that has folded `k` times at
//! byte offset `offset >> k` of buffer `k % 2`: each trace's regions in later stages lie beyond the
//! blocks of the traces before it, so no stage overwrites data still needed.
//!
//! The MLE-round evaluation runs there too (`zc_eval_tape`): a tape interpreter over the same
//! column-major blocks, one command buffer per round that folds the previous round's challenge
//! and then evaluates, so that the host sees only partial sums. The host adds the constant terms
//! and finishes the round as the CPU code does.
//!
//! Field arithmetic is exact, so every value equals the CPU code's, in the same Montgomery words.
//! Traces the GPU does not take (small, or odd shapes) stay with the CPU code.

use std::{any::TypeId, collections::HashMap, marker::PhantomData, sync::OnceLock};

use openvm_metal_common::{
    bytes_of, Arg, HostView, MetalBuffer, MetalContext, MetalError, Pod, PooledBuffer,
};
use p3_baby_bear::BabyBear;
use p3_field::{extension::BinomialExtensionField, ExtensionField, Field};
use tracing::{debug, info_span};

use super::{
    fallback, injected_failure, FailPoint, GpuBlock, GpuInput, GpuProgram, Path, Round0Fill,
    Round0Trace, ZcTrace, ZEROCHECK_GPU, ZEROCHECK_ROUND0_GPU,
};

type Ef4 = BinomialExtensionField<BabyBear, 4>;

use super::zerocheck_min_rows as min_rows;

/// `OPENVM_METAL_ZEROCHECK_EVAL=0` keeps the MLE-round evaluation on the CPU (reading the GPU's
/// folded columns), for timing comparisons.
fn eval_enabled() -> bool {
    std::env::var("OPENVM_METAL_ZEROCHECK_EVAL").map_or(true, |v| v != "0")
}

/// The shaders index words and values with 32-bit integers.
const MAX_WORDS: usize = 1 << 31;
/// Weights go to the kernel as inline bytes (at most 4 KiB).
const MAX_L_SKIP: usize = 8;
/// `zc_fold_ple` threadgroup: 32 columns by 8 rows of blocks.
const PLE_GROUP: [usize; 2] = [32, 8];
const EF_BYTES: usize = 16;
/// Threads per `zc_eval_tape` threadgroup (at most 256, a multiple of 32), threadgroups per
/// trace and round, and the most points `X` the kernel keeps (`ZC_MAX_X`).
const EVAL_GROUP: usize = 64;
const MAX_GROUPS: usize = 512;
const MAX_X: usize = 6;
/// Section alignment in the program buffer (constant buffers need 256 bytes on some devices).
const SECTION: usize = 256;

/// Mirrors `ZcEvalParams` in zerocheck.metal.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct EvalParams {
    first: [u32; 4],
    last: [u32; 4],
    num_y: u32,
    num_x: u32,
    n_ops: u32,
    n_in: u32,
    n_const: u32,
    n_x: u32,
    w_off: [u32; 3],
    _pad: [u32; 3],
}

/// Mirrors `ZcPleParams` in zerocheck.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct PleParams {
    h_mask: u32,
    width: u32,
    num_x: u32,
    rot: u32,
    log_l: u32,
}

/// Mirrors `ZcFoldParams` in zerocheck.metal.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct FoldParams {
    r: [u32; 4],
    log_half: u32,
    total: u32,
    _pad: [u32; 2],
}

// SAFETY: only u32 fields; the sizes below show there is no padding.
unsafe impl Pod for PleParams {}
unsafe impl Pod for FoldParams {}
unsafe impl Pod for EvalParams {}
const _: () = assert!(std::mem::size_of::<PleParams>() == 20);
const _: () = assert!(std::mem::size_of::<FoldParams>() == 32);
const _: () = assert!(std::mem::size_of::<EvalParams>() == 80);

/// Whether the GPU zerocheck runs in this process: Metal is on, `OPENVM_METAL_ZEROCHECK` is not 0
/// and the kernels fit the device.
pub(super) fn context() -> Option<&'static MetalContext> {
    static ON: OnceLock<bool> = OnceLock::new();
    let ctx = openvm_metal_common::context()?;
    let on = *ON.get_or_init(|| {
        if std::env::var("OPENVM_METAL_ZEROCHECK").is_ok_and(|v| v == "0") {
            return false;
        }
        let group = ctx.max_group_size("zc_fold_ple");
        if group < PLE_GROUP[0] * PLE_GROUP[1] {
            tracing::warn!(
                group,
                "openvm-metal: zerocheck fold kernel needs 256-thread groups"
            );
            return false;
        }
        true
    });
    on.then_some(ctx)
}

fn is_target<F: 'static, EF: 'static>() -> bool {
    TypeId::of::<F>() == TypeId::of::<BabyBear>() && TypeId::of::<EF>() == TypeId::of::<Ef4>()
}

/// The four Montgomery words of an `Ef4` value.
fn ef_words<EF: 'static>(x: &EF) -> [u32; 4] {
    assert!(TypeId::of::<EF>() == TypeId::of::<Ef4>());
    // SAFETY: EF is Ef4, four u32 Montgomery words.
    unsafe { std::ptr::read(x as *const EF as *const [u32; 4]) }
}

/// The folded block of one trace on the GPU.
struct Resident {
    /// Byte offset of the block after the PLE fold.
    off: usize,
    /// log2 of the block's number of rows after the PLE fold.
    log_x: usize,
    cols: usize,
    /// Width of each view; the columns of the views follow each other.
    widths: Vec<usize>,
    /// The tape on the GPU, if the trace has one that fits.
    prog: Option<Prog>,
}

/// One trace's tape in the program buffer, and its partial sums.
struct Prog {
    kernel: &'static str,
    n_ops: usize,
    n_in: usize,
    n_const: usize,
    n_x: usize,
    /// Byte offsets in the program buffer.
    off_ops: usize,
    off_inputs: usize,
    off_consts: usize,
    off_weights: usize,
    /// First weight group of each sum.
    w_off: [u32; 3],
    /// Byte offset of this trace's partial sums, and of its eq tree in the eq buffer.
    part_off: usize,
    eq_off: usize,
}

/// The folded traces on the GPU; see the module documentation.
pub struct ZerocheckGpu<EF> {
    ctx: &'static MetalContext,
    bufs: [PooledBuffer; 2],
    traces: Vec<Option<Resident>>,
    /// MLE folds done.
    stage: usize,
    /// A fold at this challenge that the next [`Self::eval_round`] does first.
    pending: Option<EF>,
    /// The programs of all traces, their eq trees, and the partial sums of each trace's round.
    tables: Option<Tables>,
    _ef: PhantomData<EF>,
}

struct Tables {
    programs: MetalBuffer,
    eq: PooledBuffer,
    partials: PooledBuffer,
}

/// The PLE fold of `traces` (`None`: stays with the CPU) with the barycentric `weights` of
/// `r_0`, one per row of a block. `None`: nothing went to the GPU.
pub(super) fn fold_ple<F, EF>(
    l_skip: usize,
    traces: &[Option<ZcTrace<'_, F, EF>>],
    weights: &[EF],
    eq_trees: &[Vec<EF>],
) -> Option<ZerocheckGpu<EF>>
where
    F: Field,
    EF: ExtensionField<F>,
{
    if !is_target::<F, EF>() {
        return None;
    }
    let ctx = context()?;
    let l = 1usize << l_skip;
    if l_skip > MAX_L_SKIP || weights.len() != l {
        return None;
    }
    // Eligible traces: (index, log_x, columns). A trace shorter than `2^l_skip` rows is lifted
    // to one block.
    let min_rows = min_rows();
    let eval = eval_enabled();
    let mut order: Vec<(usize, usize, usize)> = Vec::new();
    // The kernel of each trace's program, when it has one that fits.
    let mut kernels: Vec<Option<&'static str>> = vec![None; traces.len()];
    for (t, trace) in traces.iter().enumerate() {
        let Some(trace) = trace else { continue };
        let h = trace.height;
        let ok = h >= min_rows
            && h.is_power_of_two()
            && !trace.mats.is_empty()
            && trace.mats.iter().all(|m| {
                m.width > 0
                    && Some(m.values.len()) == h.checked_mul(m.width)
                    && m.values.len() < MAX_WORDS
            });
        if !ok {
            continue;
        }
        let cols: usize = trace.mats.iter().map(|m| m.width).sum();
        let log_x = (h.max(l) / l).trailing_zeros() as usize;
        if cols.saturating_mul(1 << log_x) >= MAX_WORDS {
            continue;
        }
        if eval {
            // With the GPU evaluation every trace on the GPU needs a program that fits.
            let widths: Vec<usize> = trace.mats.iter().map(|m| m.width).collect();
            let tree_ok = eq_trees
                .get(log_x)
                .is_some_and(|tree| tree.len() == (2usize << log_x) - 1);
            match trace
                .program
                .as_ref()
                .filter(|_| tree_ok)
                .and_then(|p| program_kernel(ctx, p, &widths))
            {
                Some(kernel) => kernels[t] = Some(kernel),
                None => continue,
            }
        }
        order.push((t, log_x, cols));
    }
    if order.is_empty() {
        return None;
    }
    // Decreasing height, so that every block offset is a multiple of the block size of each trace
    // after it.
    order.sort_by_key(|&(t, log_x, _)| (std::cmp::Reverse(log_x), t));
    let mut residents: Vec<Option<Resident>> = (0..traces.len()).map(|_| None).collect();
    let mut total = 0usize;
    for &(t, log_x, cols) in &order {
        let trace = traces[t].as_ref().unwrap();
        residents[t] = Some(Resident {
            off: total,
            log_x,
            cols,
            widths: trace.mats.iter().map(|m| m.width).collect(),
            prog: None,
        });
        total = total.checked_add(cols.checked_mul(EF_BYTES << log_x)?)?;
    }
    let tables = if eval {
        match build_tables(ctx, traces, &order, &kernels, &mut residents, eq_trees) {
            Ok(tables) => Some(tables),
            Err(e) => {
                fallback(Path::Zerocheck, "zerocheck programs", &e);
                return None;
            }
        }
    } else {
        None
    };
    if total > ctx.max_buffer_len() {
        return None;
    }
    let _span = info_span!("zerocheck_fold_ple_metal", bytes = total).entered();
    let bufs = match injected_failure(FailPoint::ZerocheckSetup)
        .and_then(|()| Ok([ctx.pooled(total)?, ctx.pooled(total / 2)?]))
    {
        Ok(bufs) => bufs,
        Err(e) => {
            fallback(Path::Zerocheck, "zerocheck buffers", &e);
            return None;
        }
    };

    // One view per distinct matrix (a matrix and its rotation share it).
    let mut view_of: HashMap<usize, usize> = HashMap::new();
    let mut views: Vec<HostView<'_>> = Vec::new();
    for &(t, _, _) in &order {
        for m in &traces[t].as_ref().unwrap().mats {
            let key = m.values.as_ptr() as usize;
            if view_of.contains_key(&key) {
                continue;
            }
            // SAFETY: F is BabyBear, a transparent u32.
            let words = unsafe {
                std::slice::from_raw_parts(m.values.as_ptr() as *const u32, m.values.len())
            };
            match ctx.buffer_view(words) {
                Ok(v) => {
                    view_of.insert(key, views.len());
                    views.push(v);
                }
                Err(e) => {
                    fallback(Path::Zerocheck, "zerocheck trace view", &e);
                    return None;
                }
            }
        }
    }
    let w_words: Vec<u32> = weights.iter().flat_map(ef_words).collect();

    let result = ctx.run(|batch| {
        for &(t, log_x, _) in &order {
            let trace = traces[t].as_ref().unwrap();
            let res = residents[t].as_ref().unwrap();
            let num_x = 1usize << log_x;
            let mut col_base = 0;
            for m in &trace.mats {
                let prm = PleParams {
                    h_mask: (trace.height - 1) as u32,
                    width: m.width as u32,
                    num_x: num_x as u32,
                    rot: u32::from(m.rot),
                    log_l: l_skip as u32,
                };
                let view = &views[view_of[&(m.values.as_ptr() as usize)]];
                // SAFETY: the view holds `height * width` words and every row index is masked
                // below the height; the output range is this view's columns of the trace's block,
                // inside the pooled buffer (its size is the sum of the blocks). The view is only
                // read.
                unsafe {
                    batch.dispatch_tiles(
                        "zc_fold_ple",
                        &[
                            Arg::Buf(view, 0),
                            Arg::Buf(&bufs[0], res.off + col_base * num_x * EF_BYTES),
                            Arg::Bytes(bytemuck_words(&w_words)),
                            Arg::Bytes(bytes_of(&prm)),
                        ],
                        [m.width.div_ceil(PLE_GROUP[0]), num_x.div_ceil(32)],
                        PLE_GROUP,
                        0,
                    )
                };
                col_base += m.width;
            }
        }
    });
    let gpu = match result.and_then(|gpu| injected_failure(FailPoint::ZerocheckFold).map(|()| gpu))
    {
        Ok(gpu) => gpu,
        Err(e) => {
            fallback(Path::Zerocheck, "zerocheck PLE fold", &e);
            return None;
        }
    };
    // Test builds only: a wrong value that `OPENVM_METAL_CHECK=1` must catch.
    #[cfg(feature = "metal-test-hooks")]
    if injected_failure(FailPoint::ZerocheckCorrupt).is_err() {
        let off = residents[order[0].0].as_ref().unwrap().off / 4;
        // SAFETY: the GPU is done and the buffer is ours.
        unsafe { bufs[0].as_mut_slice::<u32>()[off] ^= 1 };
    }
    ZEROCHECK_GPU.fetch_add(order.len() as u64, std::sync::atomic::Ordering::Relaxed);
    debug!(
        gpu_ms = gpu * 1e3,
        traces = order.len(),
        staged = views.iter().filter(|v| v.is_copy()).count(),
        "zerocheck_fold_ple_metal"
    );
    Some(ZerocheckGpu {
        ctx,
        bufs,
        traces: residents,
        stage: 0,
        pending: None,
        tables,
        _ef: PhantomData,
    })
}

/// The kernel for `program`, or `None` if it does not fit: registers, inputs, points, the
/// threadgroup size and its memory.
fn program_kernel<F, EF>(
    ctx: &MetalContext,
    program: &GpuProgram<F, EF>,
    widths: &[usize],
) -> Option<&'static str> {
    let n_in = program.inputs.len();
    let n_regs = program.n_regs;
    let fits = n_regs < 1 << 16
        && n_regs >= n_in + program.consts.len()
        && (1..=MAX_X).contains(&program.n_x)
        && !program.ops.is_empty()
        && program.inputs.iter().all(|i| match *i {
            GpuInput::Col { view, col } => widths.get(view).is_some_and(|&w| col < w),
            GpuInput::Sel(s) => s < 3,
        });
    if !fits {
        return None;
    }
    let kernel = if n_regs <= 96 && n_in <= 64 {
        "zc_eval_tape_a"
    } else if n_regs <= 192 && n_in <= 128 {
        "zc_eval_tape_b"
    } else {
        return None;
    };
    (ctx.max_group_size(kernel) >= EVAL_GROUP
        && ctx.static_tg_memory(kernel) <= ctx.max_tg_memory())
    .then_some(kernel)
}

/// Rounds `n` up to the next section start.
fn section(n: usize) -> usize {
    n.next_multiple_of(SECTION)
}

/// The program, eq-tree and partial-sum buffers of the resident traces with programs; fills in
/// each trace's [`Prog`].
fn build_tables<F, EF>(
    ctx: &'static MetalContext,
    traces: &[Option<ZcTrace<'_, F, EF>>],
    order: &[(usize, usize, usize)],
    kernels: &[Option<&'static str>],
    residents: &mut [Option<Resident>],
    eq_trees: &[Vec<EF>],
) -> Result<Tables, MetalError>
where
    F: Field,
    EF: ExtensionField<F>,
{
    let mut words: Vec<u32> = Vec::new();
    let pad = |words: &mut Vec<u32>| words.resize(section(words.len() * 4) / 4, 0);
    // Eq trees, one per height, in bytes; offsets by log_x.
    let mut eq_off = vec![usize::MAX; eq_trees.len()];
    let mut eq_bytes = 0usize;
    let mut part_bytes = 0usize;
    for &(t, log_x, _) in order {
        let trace = traces[t].as_ref().unwrap();
        let program = trace.program.as_ref().unwrap();
        let res = residents[t].as_mut().unwrap();
        let mut col_base = Vec::with_capacity(res.widths.len());
        let mut cols = 0;
        for &w in &res.widths {
            col_base.push(cols);
            cols += w;
        }
        let off_ops = words.len() * 4;
        words.extend(program.ops.iter().flatten());
        pad(&mut words);
        let off_inputs = words.len() * 4;
        words.extend(program.inputs.iter().map(|i| match *i {
            GpuInput::Col { view, col } => (col_base[view] + col) as u32,
            GpuInput::Sel(s) => 0x8000_0000 | u32::from(s),
        }));
        pad(&mut words);
        let off_consts = words.len() * 4;
        // SAFETY: F is BabyBear, a transparent u32 (the caller checked the types).
        words.extend(
            program
                .consts
                .iter()
                .map(|c| unsafe { *(c as *const F as *const u32) }),
        );
        pad(&mut words);
        let off_weights = words.len() * 4;
        let mut w_off = [0u32; 3];
        let mut groups = 0u32;
        for (kind, ws) in program.weights.iter().enumerate() {
            w_off[kind] = groups;
            groups += ws.len() as u32;
            words.extend(ws.iter().flatten().flat_map(ef_words));
        }
        pad(&mut words);
        if eq_off[log_x] == usize::MAX {
            eq_off[log_x] = eq_bytes;
            eq_bytes += eq_trees[log_x].len() * EF_BYTES;
        }
        res.prog = Some(Prog {
            kernel: kernels[t].unwrap(),
            n_ops: program.ops.len(),
            n_in: program.inputs.len(),
            n_const: program.consts.len(),
            n_x: program.n_x,
            off_ops,
            off_inputs,
            off_consts,
            off_weights,
            w_off,
            part_off: part_bytes,
            eq_off: eq_off[log_x],
        });
        part_bytes += MAX_GROUPS * program.n_x * 3 * EF_BYTES;
    }
    let programs = ctx.buffer(words.len() * 4)?;
    // SAFETY: a new buffer no GPU work uses yet.
    unsafe { programs.as_mut_slice::<u32>() }.copy_from_slice(&words);
    let eq = ctx.pooled(eq_bytes)?;
    for (log_x, &off) in eq_off.iter().enumerate() {
        if off == usize::MAX {
            continue;
        }
        let tree = &eq_trees[log_x];
        // SAFETY: the pooled buffer holds `eq_bytes`; EF is Ef4 (16 bytes of u32 words) and the
        // copy lies in the tree's range.
        unsafe {
            std::ptr::copy_nonoverlapping(
                tree.as_ptr() as *const u8,
                eq.contents().add(off),
                tree.len() * EF_BYTES,
            )
        };
    }
    let partials = ctx.pooled(part_bytes)?;
    Ok(Tables {
        programs,
        eq,
        partials,
    })
}

/// One MLE fold of a trace's block: source `(buffer, byte offset)`, destination, log2 of the
/// output rows and the number of output values.
type FoldJob = ((usize, usize), (usize, usize), usize, usize);

fn fold_jobs(traces: &[Option<Resident>], k: usize) -> Vec<FoldJob> {
    traces
        .iter()
        .flatten()
        .filter(|res| k < res.log_x)
        .map(|res| {
            let half = 1usize << (res.log_x - k - 1);
            (
                (k & 1, res.off >> k),
                ((k + 1) & 1, res.off >> (k + 1)),
                res.log_x - k - 1,
                res.cols * half,
            )
        })
        .collect()
}

fn encode_folds<'b>(
    batch: &mut openvm_metal_common::Batch<'_, 'b>,
    bufs: &'b [PooledBuffer; 2],
    jobs: &[FoldJob],
    r: [u32; 4],
) {
    for &((sb, so), (db, doff), log_half, total) in jobs {
        let prm = FoldParams {
            r,
            log_half: log_half as u32,
            total: total as u32,
            _pad: [0; 2],
        };
        // SAFETY: the source block holds `2 * total` values and the destination `total`, in the
        // two different buffers (see the module documentation).
        unsafe {
            batch.dispatch(
                "zc_fold_mle",
                &[
                    Arg::Buf(&bufs[sb], so),
                    Arg::Buf(&bufs[db], doff),
                    Arg::Bytes(bytes_of(&prm)),
                ],
                total,
            )
        };
    }
}

fn bytemuck_words(words: &[u32]) -> &[u8] {
    // SAFETY: u32 has no padding.
    unsafe { std::slice::from_raw_parts(words.as_ptr() as *const u8, std::mem::size_of_val(words)) }
}

impl<EF: Field + 'static> ZerocheckGpu<EF> {
    pub fn is_resident(&self, t: usize) -> bool {
        self.traces.get(t).is_some_and(|r| r.is_some())
    }

    /// Where trace `t`'s block is after `stage` folds: buffer, byte offset, rows per column.
    fn locate(&self, res: &Resident) -> (usize, usize, usize) {
        let k = self.stage.min(res.log_x);
        (k & 1, res.off >> k, 1usize << (res.log_x - k))
    }

    /// The folded columns of trace `t` as they are now.
    pub fn block(&self, t: usize) -> Option<GpuBlock<'_, EF>> {
        let res = self.traces.get(t)?.as_ref()?;
        let (buf, off, num_x) = self.locate(res);
        // SAFETY: no GPU work is in flight (every `run` waits); EF is Ef4, 16 bytes of u32
        // words, and the block lies inside the buffer.
        let all: &[EF] = unsafe {
            let words = self.bufs[buf].as_slice::<u32>();
            std::slice::from_raw_parts(words.as_ptr().add(off / 4) as *const EF, res.cols * num_x)
        };
        Some(GpuBlock {
            values: all,
            num_x,
            widths: &res.widths,
        })
    }

    /// One MLE fold at `r` of every trace whose height is above 1. On an error the state is as
    /// before the call.
    pub fn fold_mle(&mut self, r: EF) -> Result<(), String>
    where
        EF: 'static,
    {
        let k = self.stage;
        let r_words = ef_words(&r);
        let jobs = fold_jobs(&self.traces, k);
        if jobs.is_empty() {
            self.stage += 1;
            return Ok(());
        }
        let bufs = &self.bufs;
        let run = self
            .ctx
            .run(|batch| encode_folds(batch, bufs, &jobs, r_words));
        let result = run
            .and_then(|gpu| injected_failure(FailPoint::ZerocheckFold).map(|()| gpu))
            .map_err(|e: MetalError| e.0);
        match result {
            Ok(gpu) => {
                debug!(
                    gpu_ms = gpu * 1e3,
                    round = k + 1,
                    "zerocheck_fold_mle_metal"
                );
                self.stage += 1;
                Ok(())
            }
            Err(e) => {
                fallback(Path::Zerocheck, "zerocheck MLE fold", &e);
                Err(e)
            }
        }
    }

    /// Drops trace `t` (handed to the CPU): later folds and rounds skip it.
    pub fn release(&mut self, t: usize) {
        self.traces[t] = None;
    }

    /// Whether every trace on the GPU has a program, so that [`Self::eval_round`] evaluates them
    /// all and [`Self::block`] is not needed.
    pub fn eval_ready(&self) -> bool {
        self.tables.is_some()
    }

    /// Records a fold at `r` that the next [`Self::eval_round`] does in its command buffer.
    pub fn defer_fold(&mut self, r: EF) {
        assert!(self.pending.is_none(), "openvm-metal: two deferred folds");
        self.pending = Some(r);
    }

    /// The deferred fold, if any, and then one MLE round of every trace on the GPU with rows
    /// left to fold: its `[zerocheck, numerator, denominator]` sums at `X = 1..=n_x`, before the
    /// constant terms. `sels[t]` is `[first, last]` of trace `t`'s selectors. On an error the
    /// GPU state is unusable (the caller rebuilds on the CPU).
    pub fn eval_round(&mut self, sels: &[[EF; 2]]) -> Result<Vec<Option<Vec<[EF; 3]>>>, String> {
        let tables = self.tables.as_ref().expect("eval_ready");
        let k0 = self.stage;
        let k1 = k0 + usize::from(self.pending.is_some());
        let fold = self
            .pending
            .map(|r| (fold_jobs(&self.traces, k0), ef_words(&r)));
        struct Job<'a> {
            t: usize,
            prog: &'a Prog,
            buf: usize,
            off: usize,
            num_y: usize,
            groups: usize,
            prm: EvalParams,
        }
        let mut jobs: Vec<Job<'_>> = Vec::new();
        for (t, res) in self.traces.iter().enumerate() {
            let Some(res) = res else { continue };
            let Some(prog) = &res.prog else { continue };
            let k = k1.min(res.log_x);
            if k >= res.log_x {
                continue;
            }
            let num_x = 1usize << (res.log_x - k);
            let num_y = num_x / 2;
            let [first, last] = &sels[t];
            jobs.push(Job {
                t,
                prog,
                buf: k & 1,
                off: res.off >> k,
                num_y,
                groups: num_y.div_ceil(EVAL_GROUP).min(MAX_GROUPS),
                prm: EvalParams {
                    first: ef_words(first),
                    last: ef_words(last),
                    num_y: num_y as u32,
                    num_x: num_x as u32,
                    n_ops: prog.n_ops as u32,
                    n_in: prog.n_in as u32,
                    n_const: prog.n_const as u32,
                    n_x: prog.n_x as u32,
                    w_off: prog.w_off,
                    _pad: [0; 3],
                },
            });
        }
        let bufs = &self.bufs;
        let run = self.ctx.run(|batch| {
            if let Some((fold, r)) = &fold {
                encode_folds(batch, bufs, fold, *r);
            }
            for job in &jobs {
                let p = job.prog;
                // SAFETY: the matrix block holds `cols * num_x` values after the fold above; the
                // eq tree holds `2 num_y - 1` weights from this level on; the tables hold the
                // program (every register index was checked in `build_tape`, the input columns
                // in `program_kernel`) and this trace's partial sums, `groups * n_x * 3` values.
                unsafe {
                    batch.dispatch_groups(
                        p.kernel,
                        &[
                            Arg::Buf(&bufs[job.buf], job.off),
                            Arg::Buf(&tables.eq, p.eq_off + (job.num_y - 1) * EF_BYTES),
                            Arg::Buf(&tables.programs, p.off_ops),
                            Arg::Buf(&tables.programs, p.off_inputs),
                            Arg::Buf(&tables.programs, p.off_consts),
                            Arg::Buf(&tables.programs, p.off_weights),
                            Arg::Buf(&tables.partials, p.part_off),
                            Arg::Bytes(bytes_of(&job.prm)),
                        ],
                        job.groups,
                        EVAL_GROUP,
                    )
                };
            }
        });
        let gpu = run
            .and_then(|gpu| injected_failure(FailPoint::ZerocheckFold).map(|()| gpu))
            .map_err(|e: MetalError| e.0)
            .inspect_err(|e| fallback(Path::Zerocheck, "zerocheck MLE round", e))?;
        // SAFETY: the GPU is done; the partial sums are Ef4 words and EF is Ef4.
        let partials: &[EF] = unsafe {
            std::slice::from_raw_parts(
                tables.partials.contents() as *const EF,
                tables.partials.len() / EF_BYTES,
            )
        };
        let mut out: Vec<Option<Vec<[EF; 3]>>> = (0..self.traces.len()).map(|_| None).collect();
        for job in &jobs {
            let n_x = job.prog.n_x;
            let base = job.prog.part_off / EF_BYTES;
            let sums = (0..n_x)
                .map(|x| {
                    std::array::from_fn(|kind| {
                        (0..job.groups)
                            .map(|g| partials[base + (g * n_x + x) * 3 + kind])
                            .fold(EF::ZERO, |acc, v| acc + v)
                    })
                })
                .collect();
            out[job.t] = Some(sums);
        }
        debug!(
            gpu_ms = gpu * 1e3,
            traces = jobs.len(),
            stage = k1,
            "zerocheck_eval_metal"
        );
        self.stage = k1;
        self.pending = None;
        Ok(out)
    }

    /// Trace `t` row-major, one `(values, width)` per view, as the CPU backend's matrices.
    /// `None`: not a GPU trace, or the hand-off failed (counted as a fallback).
    pub fn read_row_major(&self, t: usize) -> Option<Vec<(Vec<EF>, usize)>> {
        let block = self.block(t)?;
        if let Err(e) = injected_failure(FailPoint::ZerocheckHandoff) {
            fallback(Path::Zerocheck, "zerocheck hand-off", &e);
            return None;
        }
        let mut col = 0;
        Some(
            block
                .widths
                .iter()
                .map(|&width| {
                    let mut values = EF::zero_vec(width * block.num_x);
                    for c in 0..width {
                        let src = &block.values[(col + c) * block.num_x..][..block.num_x];
                        for (x, &v) in src.iter().enumerate() {
                            values[x * width + c] = v;
                        }
                    }
                    col += width;
                    (values, width)
                })
                .collect(),
        )
    }
}

// ---- Round 0 ------------------------------------------------------------------------------------

/// Threadgroups per trace of the round-0 kernel, at most (each loops over block groups).
const MAX_R0_GROUPS: usize = 1024;

/// Mirrors `ZcR0Params` in zerocheck.metal.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct R0Params {
    h_mask: u32,
    n_blocks: u32,
    n_in: u32,
    n_const: u32,
    n_cols: u32,
    n_cosets: u32,
    widths: [u32; 3],
    tw_dif: u32,
    tw_dit: u32,
    tw_twist: u32,
    tw_last: u32,
    tw_sel: u32,
    pad0: u32,
    coset_tape: [u32; 4],
    tape_start: [u32; 3],
    tape_ops: [u32; 3],
    w_off: [u32; 9],
}

// SAFETY: only u32 fields; the size below shows there is no padding.
unsafe impl Pod for R0Params {}
const _: () = assert!(std::mem::size_of::<R0Params>() == 136);

/// `OPENVM_METAL_ZEROCHECK_ROUND0=0` keeps round 0 on the CPU, for timing comparisons.
fn round0_enabled() -> bool {
    std::env::var("OPENVM_METAL_ZEROCHECK_ROUND0").map_or(true, |v| v != "0")
}

/// One trace's round 0 as laid out for the kernel.
struct R0Job {
    t: usize,
    kernel: &'static str,
    groups: usize,
    tg_bytes: usize,
    params: R0Params,
    n_blocks: usize,
    /// Byte offsets in the tables buffer.
    off_ops: usize,
    off_colinfo: usize,
    off_fills: usize,
    off_consts: usize,
    off_tw: usize,
    off_weights: usize,
    /// Byte offsets in the eq and partial-sum buffers, and the sums' length.
    eq_off: usize,
    part_off: usize,
    n_sums: usize,
}

pub(super) fn round0<F, EF>(traces: &[Option<Round0Trace<'_, F, EF>>]) -> Vec<Option<Vec<EF>>>
where
    F: Field,
    EF: ExtensionField<F>,
{
    let mut out: Vec<Option<Vec<EF>>> = (0..traces.len()).map(|_| None).collect();
    if !is_target::<F, EF>() || !round0_enabled() {
        return out;
    }
    let Some(ctx) = context() else { return out };
    let min_rows = min_rows();

    let mut words: Vec<u32> = Vec::new();
    let pad = |words: &mut Vec<u32>| words.resize(section(words.len() * 4) / 4, 0);
    let mut jobs: Vec<R0Job> = Vec::new();
    let (mut eq_bytes, mut part_bytes) = (0usize, 0usize);
    for (t, trace) in traces.iter().enumerate() {
        let Some(trace) = trace else { continue };
        let Some(job) = r0_layout(ctx, trace, min_rows, t, &mut words, &pad) else {
            continue;
        };
        let mut job = job;
        job.eq_off = eq_bytes;
        job.part_off = part_bytes;
        eq_bytes += job.n_blocks * EF_BYTES;
        part_bytes += job.groups * job.n_sums * EF_BYTES;
        jobs.push(job);
    }
    if jobs.is_empty() {
        return out;
    }
    let _span = info_span!("zerocheck_round0_metal", traces = jobs.len()).entered();
    let result = (|| -> Result<(Vec<EF>, f64), MetalError> {
        let tables = ctx.buffer(words.len() * 4)?;
        // SAFETY: a new buffer no GPU work uses yet.
        unsafe { tables.as_mut_slice::<u32>() }.copy_from_slice(&words);
        let eq = ctx.pooled(eq_bytes)?;
        let partials = ctx.pooled(part_bytes)?;
        for job in &jobs {
            let trace = traces[job.t].as_ref().unwrap();
            // SAFETY: the pooled buffer holds every trace's `n_blocks` weights at `eq_off`; EF is
            // Ef4, 16 bytes of u32 words.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    trace.eq.as_ptr() as *const u8,
                    eq.contents().add(job.eq_off),
                    trace.eq.len() * EF_BYTES,
                )
            };
        }
        let mut views: Vec<HostView<'_>> = Vec::new();
        let mut view_of: HashMap<usize, usize> = HashMap::new();
        for job in &jobs {
            for &(values, _) in &traces[job.t].as_ref().unwrap().parts {
                let key = values.as_ptr() as usize;
                if view_of.contains_key(&key) {
                    continue;
                }
                // SAFETY: F is BabyBear, a transparent u32.
                let words = unsafe {
                    std::slice::from_raw_parts(values.as_ptr() as *const u32, values.len())
                };
                view_of.insert(key, views.len());
                views.push(ctx.buffer_view(words)?);
            }
        }
        let gpu = ctx.run(|batch| {
            for job in &jobs {
                let trace = traces[job.t].as_ref().unwrap();
                let part = |i: usize| {
                    let (values, _) = trace.parts[i.min(trace.parts.len() - 1)];
                    &views[view_of[&(values.as_ptr() as usize)]]
                };
                // SAFETY: the parts hold `height * width` words and every row index is masked
                // below the height; the tables, eq weights and partial sums are this trace's
                // ranges of their buffers (see `r0_layout`); the parts are only read.
                unsafe {
                    batch.dispatch_tiles(
                        job.kernel,
                        &[
                            Arg::Buf(part(0), 0),
                            Arg::Buf(part(1), 0),
                            Arg::Buf(part(2), 0),
                            Arg::Buf(&eq, job.eq_off),
                            Arg::Buf(&tables, job.off_ops),
                            Arg::Buf(&tables, job.off_colinfo),
                            Arg::Buf(&tables, job.off_fills),
                            Arg::Buf(&tables, job.off_consts),
                            Arg::Buf(&tables, job.off_tw),
                            Arg::Buf(&tables, job.off_weights),
                            Arg::Buf(&partials, job.part_off),
                            Arg::Bytes(bytes_of(&job.params)),
                        ],
                        [job.groups, 1],
                        [32, 1],
                        job.tg_bytes,
                    )
                };
            }
        })?;
        injected_failure(FailPoint::ZerocheckRound0)?;
        // SAFETY: the GPU is done; the partial sums are Ef4 words and EF is Ef4.
        let sums: &[EF] = unsafe {
            std::slice::from_raw_parts(partials.contents() as *const EF, partials.len() / EF_BYTES)
        };
        let mut all = Vec::new();
        for job in &jobs {
            let base = job.part_off / EF_BYTES;
            all.extend((0..job.n_sums).map(|i| {
                (0..job.groups)
                    .map(|g| sums[base + g * job.n_sums + i])
                    .fold(EF::ZERO, |acc, v| acc + v)
            }));
        }
        Ok((all, gpu))
    })();
    match result {
        Ok((all, gpu)) => {
            let mut at = 0;
            for job in &jobs {
                out[job.t] = Some(all[at..at + job.n_sums].to_vec());
                at += job.n_sums;
            }
            ZEROCHECK_ROUND0_GPU.fetch_add(jobs.len() as u64, std::sync::atomic::Ordering::Relaxed);
            debug!(
                gpu_ms = gpu * 1e3,
                traces = jobs.len(),
                "zerocheck_round0_metal"
            );
        }
        Err(e) => fallback(Path::Zerocheck, "zerocheck round 0", &e),
    }
    out
}

/// The kernel and table layout of one trace's round 0, appending its tables to `words`; `None`
/// if the trace stays on the CPU.
fn r0_layout<F, EF>(
    ctx: &MetalContext,
    trace: &Round0Trace<'_, F, EF>,
    min_rows: usize,
    t: usize,
    words: &mut Vec<u32>,
    pad: &dyn Fn(&mut Vec<u32>),
) -> Option<R0Job>
where
    F: Field,
    EF: ExtensionField<F>,
{
    let p = &trace.program;
    let h = trace.height;
    let l_skip = p.l_skip;
    if !(2..=4).contains(&l_skip) {
        return None;
    }
    let l = 1usize << l_skip;
    let bpg = 32 / l;
    let n_blocks = h.max(l) / l;
    let n_cols = p.cols.len();
    let n_in = p.fills.len();
    let n_cosets = p.n_cosets;
    let parts_ok = (1..=3).contains(&trace.parts.len())
        && trace.parts.iter().all(|&(values, width)| {
            width > 0
                && width < 1 << 23
                && Some(values.len()) == h.checked_mul(width)
                && values.len() < MAX_WORDS
        });
    let tapes_used: Vec<usize> = p.tape_of.iter().flatten().copied().collect();
    let shape_ok = h >= min_rows
        && h.is_power_of_two()
        && trace.eq.len() == n_blocks
        && parts_ok
        && (1..=4).contains(&n_cosets)
        && p.tape_of.len() == n_cosets
        && p.tape_of
            .iter()
            .all(|t| t.is_some_and(|t| p.tapes[t].is_some()))
        && n_cols > 0
        && p.rot.len() == n_cols
        && p.cols
            .iter()
            .all(|&(part, col)| part < trace.parts.len() && col < trace.parts[part].1)
        && p.fills.iter().all(|f| match *f {
            Round0Fill::Local(t) | Round0Fill::Rot(t) => t < n_cols,
            Round0Fill::Sel(s) => s < 3,
        })
        && p.dif_tw.len() == l - 1
        && p.dit_tw.len() == l - 1
        && p.twist.len() == n_cosets * l
        && p.last.len() == n_cosets * l
        && p.sel.len() == 3 * n_cosets * l * 3;
    if !shape_ok {
        return None;
    }
    let max_regs = tapes_used
        .iter()
        .map(|&i| p.tapes[i].as_ref().unwrap().n_regs)
        .max()?;
    let tapes_fit = tapes_used.iter().all(|&i| {
        let tape = p.tapes[i].as_ref().unwrap();
        !tape.ops.is_empty() && tape.n_regs >= n_in + p.consts.len()
    });
    if !tapes_fit || max_regs > 256 {
        return None;
    }
    let big = max_regs > 128;
    let kernel = match (l_skip, big) {
        (2, false) => "zc_round0_l2_a",
        (2, true) => "zc_round0_l2_b",
        (3, false) => "zc_round0_l3_a",
        (3, true) => "zc_round0_l3_b",
        (4, false) => "zc_round0_l4_a",
        _ => "zc_round0_l4_b",
    };
    let tg_bytes = (2 * bpg * l * n_cols + bpg * n_cols) * 4;
    if tg_bytes + ctx.static_tg_memory(kernel) > ctx.max_tg_memory()
        || ctx.max_group_size(kernel) < 32
    {
        return None;
    }

    let mut prm = R0Params {
        h_mask: (h - 1) as u32,
        n_blocks: n_blocks as u32,
        n_in: n_in as u32,
        n_const: p.consts.len() as u32,
        n_cols: n_cols as u32,
        n_cosets: n_cosets as u32,
        ..Default::default()
    };
    for (i, &(values, width)) in trace.parts.iter().enumerate() {
        let _ = values;
        prm.widths[i] = width as u32;
    }
    for (c, tape) in p.tape_of.iter().enumerate() {
        prm.coset_tape[c] = tape.unwrap() as u32;
    }
    // Tables: ops of all tapes, column info, fills, constants, transform tables, weights.
    pad(words);
    let off_ops = words.len() * 4;
    let mut w_groups = 0u32;
    let mut weight_words: Vec<u32> = Vec::new();
    for (i, tape) in p.tapes.iter().enumerate() {
        let Some(tape) = tape else { continue };
        prm.tape_start[i] = (words.len() * 4 - off_ops) as u32 / 16;
        prm.tape_ops[i] = tape.ops.len() as u32;
        words.extend(tape.ops.iter().flatten());
        for (kind, ws) in tape.weights.iter().enumerate() {
            prm.w_off[i * 3 + kind] = w_groups;
            w_groups += ws.len() as u32;
            weight_words.extend(ws.iter().flatten().flat_map(ef_words));
        }
    }
    pad(words);
    let off_colinfo = words.len() * 4;
    words.extend(
        p.cols
            .iter()
            .zip(&p.rot)
            .map(|(&(part, col), &rot)| (part as u32) << 24 | u32::from(rot) << 23 | col as u32),
    );
    pad(words);
    let off_fills = words.len() * 4;
    words.extend(p.fills.iter().map(|f| match *f {
        Round0Fill::Local(t) => t as u32,
        Round0Fill::Rot(t) => 1 << 30 | t as u32,
        Round0Fill::Sel(s) => 2 << 30 | u32::from(s),
    }));
    pad(words);
    let off_consts = words.len() * 4;
    words.extend(p.consts.iter().map(f_word));
    pad(words);
    let off_tw = words.len() * 4;
    let tw_base = words.len();
    prm.tw_dif = 0;
    words.extend(p.dif_tw.iter().map(f_word));
    prm.tw_dit = (words.len() - tw_base) as u32;
    words.extend(p.dit_tw.iter().map(f_word));
    prm.tw_twist = (words.len() - tw_base) as u32;
    words.extend(p.twist.iter().map(f_word));
    prm.tw_last = (words.len() - tw_base) as u32;
    words.extend(p.last.iter().map(f_word));
    prm.tw_sel = (words.len() - tw_base) as u32;
    words.extend(p.sel.iter().map(f_word));
    pad(words);
    let off_weights = words.len() * 4;
    words.extend(&weight_words);
    pad(words);

    let groups = n_blocks.div_ceil(bpg).min(MAX_R0_GROUPS);
    Some(R0Job {
        t,
        kernel,
        groups,
        tg_bytes,
        params: prm,
        n_blocks,
        off_ops,
        off_colinfo,
        off_fills,
        off_consts,
        off_tw,
        off_weights,
        eq_off: 0,
        part_off: 0,
        n_sums: n_cosets * l * 3,
    })
}

/// The Montgomery word of a BabyBear value (`F` is BabyBear: the caller checked the types).
fn f_word<F>(x: &F) -> u32 {
    assert!(std::mem::size_of::<F>() == 4);
    // SAFETY: F is BabyBear, a transparent u32.
    unsafe { *(x as *const F as *const u32) }
}
