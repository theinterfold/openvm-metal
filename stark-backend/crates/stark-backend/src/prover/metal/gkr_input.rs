//! openvm-metal: the LogUp GKR input layer on the GPU.
//!
//! The CPU backend evaluates every interaction of every trace row by walking its expressions,
//! keeps all of these values per trace, then copies them into the GKR input. Here each eligible
//! trace's interactions are first compiled, on the host, to sums of `c`, `c x_a` and `c x_a x_b`
//! over the cells `x` of one row. Beta powers, the bus index and alpha are folded into extension
//! coefficients of the denominator. One kernel then writes every fraction of the trace straight
//! into the pooled GKR input. Field arithmetic is exact, so each fraction is the value the CPU
//! code computes, in the same Montgomery words.
//!
//! Only interactions whose counts and messages use constants and cells of the current row of the
//! common main trace, with degree at most 2 after expansion, are compiled. Every other trace
//! (selectors, public values, rotations, preprocessed or cached traces, lifted short traces,
//! small traces, other fields) goes through the caller's CPU evaluation, as does a trace whose GPU
//! run fails. The input is handed out only after every fraction has been written.

use std::{any::TypeId, collections::BTreeMap, sync::OnceLock};

use openvm_metal_common::{bytes_of, Arg, HostView, MetalContext, MetalError, Pod, PooledBuffer};
use p3_baby_bear::BabyBear;
use p3_field::{extension::BinomialExtensionField, ExtensionField, Field};
use p3_maybe_rayon::prelude::*;
use tracing::{debug, info_span};

use super::{fallback, injected_failure, FailPoint, LogupTrace, Path, GKR_INPUT_GPU};
use crate::{
    air_builders::symbolic::{symbolic_variable::Entry, SymbolicExpressionNode},
    interaction::Interaction,
    prover::{
        fractional_sumcheck_gkr::{Frac, GkrInputEvals},
        logup_zerocheck::metal_gkr,
        stacked_pcs::{StackedLayout, StackedSlice},
    },
};

type Ef4 = BinomialExtensionField<BabyBear, 4>;

/// An absent factor of a monomial.
const NONE: u32 = u32::MAX;
/// Terms of one expanded expression.
const MAX_POLY_TERMS: usize = 256;
/// Count and denominator terms of one trace's program.
const MAX_TRACE_TERMS: usize = 1 << 20;
/// Expression nodes of one AIR the compiler will look at.
const MAX_NODES: usize = 1 << 22;
/// The kernel indexes trace words and fractions with 32-bit integers.
const MAX_WORDS: usize = 1 << 31;
/// `logup_input` threadgroups: 32 rows by 8 interactions.
const GROUP: [usize; 2] = [32, 8];

/// Mirrors `LogupParams` in logup.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct LogupParams {
    height: u32,
    width: u32,
    count: u32,
}

/// Mirrors `LogupPadParams` in logup.metal.
#[repr(C, align(16))]
#[derive(Clone, Copy)]
struct PadParams {
    alpha: [u32; 4],
    start: u32,
    count: u32,
    _pad: [u32; 2],
}

// SAFETY: only u32 fields, and the sizes below show there is no padding.
unsafe impl Pod for LogupParams {}
unsafe impl Pod for PadParams {}
const _: () = assert!(std::mem::size_of::<LogupParams>() == 12);
const _: () = assert!(std::mem::size_of::<PadParams>() == 32);

/// Words per entry of the kernel's tables (see logup.metal).
const INT_WORDS: usize = 12;
const NUMER_WORDS: usize = 3;
const DENOM_WORDS: usize = 6;

// ---- Compiler -------------------------------------------------------------------------------

/// A monomial `x_a x_b` with `a <= b`; [`NONE`] marks an absent factor, so `(NONE, NONE)` is 1
/// and `(a, NONE)` is `x_a`.
type Mono = (u32, u32);

/// A polynomial as nonzero terms sorted by monomial.
type Poly<F> = Vec<(Mono, F)>;

const ONE_MONO: Mono = (NONE, NONE);

fn mono_mul(x: Mono, y: Mono) -> Option<Mono> {
    let mut vars = [x.0, x.1, y.0, y.1].into_iter().filter(|&v| v != NONE);
    let a = vars.next().unwrap_or(NONE);
    let b = vars.next().unwrap_or(NONE);
    if vars.next().is_some() {
        return None;
    }
    Some(if a <= b { (a, b) } else { (b, a) })
}

fn from_map<F: Field>(map: BTreeMap<Mono, F>) -> Result<Poly<F>, &'static str> {
    let poly: Poly<F> = map.into_iter().filter(|(_, c)| !c.is_zero()).collect();
    if poly.len() > MAX_POLY_TERMS {
        return Err("too many terms");
    }
    Ok(poly)
}

fn poly_add<F: Field>(a: &Poly<F>, b: &Poly<F>, sign: F) -> Result<Poly<F>, &'static str> {
    let mut map: BTreeMap<Mono, F> = a.iter().copied().collect();
    for &(m, c) in b {
        *map.entry(m).or_insert(F::ZERO) += sign * c;
    }
    from_map(map)
}

fn poly_mul<F: Field>(a: &Poly<F>, b: &Poly<F>) -> Result<Poly<F>, &'static str> {
    let mut map = BTreeMap::new();
    for &(ma, ca) in a {
        for &(mb, cb) in b {
            let m = mono_mul(ma, mb).ok_or("degree above 2")?;
            *map.entry(m).or_insert(F::ZERO) += ca * cb;
        }
    }
    from_map(map)
}

/// One compiled interaction. `p = p0 + sum c m(row)`, `q = q0 + sum c m(row)`, with alpha,
/// `beta^len (bus + 1)` and the constant message terms in `q0`.
#[derive(Clone, Debug)]
pub(crate) struct CompiledInteraction<F, EF> {
    pub interaction: usize,
    pub p0: F,
    pub numer: Vec<(Mono, F)>,
    pub q0: EF,
    pub denom: Vec<(Mono, EF)>,
}

/// The expansion of every node the interactions use, indexed by node. Nodes must come in
/// topological order (children first), as the DAG builder makes them.
fn expand_nodes<F: Field>(
    nodes: &[SymbolicExpressionNode<F>],
    interactions: &[Interaction<usize>],
    width: usize,
) -> Result<Vec<Option<Poly<F>>>, &'static str> {
    if nodes.len() > MAX_NODES {
        return Err("too many nodes");
    }
    let children = |idx: usize| -> Result<[Option<usize>; 2], &'static str> {
        let kids = match nodes[idx] {
            SymbolicExpressionNode::Add {
                left_idx,
                right_idx,
                ..
            }
            | SymbolicExpressionNode::Sub {
                left_idx,
                right_idx,
                ..
            }
            | SymbolicExpressionNode::Mul {
                left_idx,
                right_idx,
                ..
            } => [Some(left_idx), Some(right_idx)],
            SymbolicExpressionNode::Neg { idx: child, .. } => [Some(child), None],
            _ => [None, None],
        };
        if kids.iter().flatten().any(|&k| k >= idx) {
            return Err("node order is not topological");
        }
        Ok(kids)
    };
    // Mark the nodes the interactions reach.
    let mut reach = vec![false; nodes.len()];
    let mut stack = Vec::new();
    for interaction in interactions {
        stack.extend(interaction.message.iter().copied());
        stack.push(interaction.count);
    }
    while let Some(idx) = stack.pop() {
        if idx >= nodes.len() {
            return Err("node index out of range");
        }
        if !std::mem::replace(&mut reach[idx], true) {
            stack.extend(children(idx)?.into_iter().flatten());
        }
    }
    // Expand them, children first.
    let mut polys: Vec<Option<Poly<F>>> = vec![None; nodes.len()];
    for idx in (0..nodes.len()).filter(|&i| reach[i]) {
        let get = |k: usize| polys[k].as_ref().ok_or("missing child");
        let poly = match &nodes[idx] {
            SymbolicExpressionNode::Variable(var) => match var.entry {
                Entry::Main {
                    part_index: 0,
                    offset: 0,
                } if var.index < width => vec![((var.index as u32, NONE), F::ONE)],
                Entry::Main {
                    part_index: 0,
                    offset: 0,
                } => return Err("column index out of range"),
                Entry::Main { offset: 0, .. } => return Err("not the common main"),
                Entry::Main { .. } | Entry::Preprocessed { .. } => {
                    return Err("rotation or preprocessed")
                }
                Entry::Public => return Err("public value"),
                Entry::Challenge => return Err("challenge"),
            },
            SymbolicExpressionNode::Constant(c) => from_map(BTreeMap::from([(ONE_MONO, *c)]))?,
            SymbolicExpressionNode::IsFirstRow
            | SymbolicExpressionNode::IsLastRow
            | SymbolicExpressionNode::IsTransition => return Err("row selector"),
            SymbolicExpressionNode::Add {
                left_idx,
                right_idx,
                ..
            } => poly_add(get(*left_idx)?, get(*right_idx)?, F::ONE)?,
            SymbolicExpressionNode::Sub {
                left_idx,
                right_idx,
                ..
            } => poly_add(get(*left_idx)?, get(*right_idx)?, F::NEG_ONE)?,
            SymbolicExpressionNode::Neg { idx: child, .. } => {
                poly_add(&Vec::new(), get(*child)?, F::NEG_ONE)?
            }
            SymbolicExpressionNode::Mul {
                left_idx,
                right_idx,
                ..
            } => poly_mul(get(*left_idx)?, get(*right_idx)?)?,
        };
        polys[idx] = Some(poly);
    }
    Ok(polys)
}

/// Compiles the interactions `which` of a trace of `width` columns. An error names the reason the
/// trace stays on the CPU.
pub(crate) fn compile<F: Field, EF: ExtensionField<F>>(
    nodes: &[SymbolicExpressionNode<F>],
    interactions: &[Interaction<usize>],
    which: impl Iterator<Item = usize>,
    width: usize,
    beta_pows: &[EF],
    alpha: EF,
) -> Result<Vec<CompiledInteraction<F, EF>>, &'static str> {
    if width == 0 || width >= NONE as usize {
        return Err("width");
    }
    let polys = expand_nodes(nodes, interactions, width)?;
    let poly = |idx: usize| polys[idx].as_ref().ok_or("missing node");
    let mut total_terms = 0usize;
    let mut out = Vec::new();
    for i in which {
        let interaction = interactions.get(i).ok_or("interaction index")?;
        let msg_len = interaction.message.len();
        let beta_len = *beta_pows
            .get(msg_len)
            .ok_or("message longer than beta powers")?;
        // q = alpha + beta^len (bus + 1) + sum_j beta^j msg_j
        let bus = F::from_u32(interaction.bus_index as u32 + 1);
        let mut q0 = alpha + beta_len * bus;
        let mut denom: BTreeMap<Mono, EF> = BTreeMap::new();
        for (j, &msg) in interaction.message.iter().enumerate() {
            for &(m, c) in poly(msg)? {
                if m == ONE_MONO {
                    q0 += beta_pows[j] * c;
                } else {
                    *denom.entry(m).or_insert(EF::ZERO) += beta_pows[j] * c;
                }
            }
        }
        let denom: Vec<(Mono, EF)> = denom.into_iter().filter(|(_, c)| !c.is_zero()).collect();
        let count = poly(interaction.count)?;
        let p0 = count
            .iter()
            .find(|(m, _)| *m == ONE_MONO)
            .map_or(F::ZERO, |&(_, c)| c);
        let numer: Vec<(Mono, F)> = count
            .iter()
            .copied()
            .filter(|(m, _)| *m != ONE_MONO)
            .collect();
        total_terms += numer.len() + denom.len();
        if total_terms > MAX_TRACE_TERMS {
            return Err("too many terms in the trace");
        }
        out.push(CompiledInteraction {
            interaction: i,
            p0,
            numer,
            q0,
            denom,
        });
    }
    Ok(out)
}

/// The compiled interactions on one row: `(p, q)` each, with `q` including alpha. Only the test
/// hooks use it; the kernel computes the same sums.
#[cfg(feature = "metal-test-hooks")]
pub(crate) fn eval_row<F: Field, EF: ExtensionField<F>>(
    program: &[CompiledInteraction<F, EF>],
    row: &[F],
) -> Vec<(F, EF)> {
    let mono = |m: Mono| -> F {
        let a = row[m.0 as usize];
        if m.1 == NONE {
            a
        } else {
            a * row[m.1 as usize]
        }
    };
    program
        .iter()
        .map(|int| {
            let p = int
                .numer
                .iter()
                .fold(int.p0, |acc, &(m, c)| acc + c * mono(m));
            let q = int
                .denom
                .iter()
                .fold(int.q0, |acc, &(m, c)| acc + c * mono(m));
            (p, q)
        })
        .collect()
}

// ---- GPU driver -----------------------------------------------------------------------------

fn bb_word<F: 'static>(x: F) -> u32 {
    assert_eq!(TypeId::of::<F>(), TypeId::of::<BabyBear>());
    // SAFETY: F is BabyBear (asserted), a repr(transparent) Montgomery u32.
    unsafe { std::mem::transmute_copy(&x) }
}

fn ef_words<EF: 'static>(x: EF) -> [u32; 4] {
    assert_eq!(TypeId::of::<EF>(), TypeId::of::<Ef4>());
    // SAFETY: EF is BinomialExtensionField<BabyBear, 4> (asserted): four Montgomery words.
    unsafe { std::mem::transmute_copy(&x) }
}

/// The kernel's tables for one trace (see logup.metal).
struct Tables {
    ints: Vec<u32>,
    numer: Vec<u32>,
    denom: Vec<u32>,
}

fn tables<F: Field, EF: ExtensionField<F>>(
    program: &[CompiledInteraction<F, EF>],
    dst: &[usize],
) -> Option<Tables> {
    let mut t = Tables {
        ints: Vec::with_capacity(program.len() * INT_WORDS),
        numer: Vec::new(),
        denom: Vec::new(),
    };
    for int in program {
        let q0 = ef_words(int.q0);
        let row0 = u32::try_from(*dst.get(int.interaction)?).ok()?;
        t.ints.extend_from_slice(&q0);
        t.ints.extend_from_slice(&[
            bb_word(int.p0),
            row0,
            u32::try_from(t.numer.len() / NUMER_WORDS).ok()?,
            u32::try_from(int.numer.len()).ok()?,
            u32::try_from(t.denom.len() / DENOM_WORDS).ok()?,
            u32::try_from(int.denom.len()).ok()?,
            0,
            0,
        ]);
        for &((a, b), c) in &int.numer {
            t.numer.extend_from_slice(&[bb_word(c), a, b]);
        }
        for &((a, b), c) in &int.denom {
            t.denom.extend_from_slice(&ef_words(c));
            t.denom.extend_from_slice(&[a, b]);
        }
    }
    debug_assert_eq!(t.ints.len(), program.len() * INT_WORDS);
    Some(t)
}

fn supported(ctx: &MetalContext) -> bool {
    static SUPPORTED: OnceLock<bool> = OnceLock::new();
    *SUPPORTED.get_or_init(|| {
        let group = ctx.max_group_size("logup_input");
        let ok = group >= GROUP[0] * GROUP[1];
        if !ok {
            tracing::warn!(
                group,
                "openvm-metal: GKR input kernel needs 256-thread groups"
            );
        }
        ok
    })
}

fn upload(ctx: &'static MetalContext, words: &[u32]) -> Result<PooledBuffer, MetalError> {
    let buf = ctx.pooled(words.len() * 4)?;
    // SAFETY: a pooled buffer no GPU work uses yet, of at least `words.len()` words.
    unsafe { buf.as_mut_slice::<u32>()[..words.len()].copy_from_slice(words) };
    Ok(buf)
}

/// Bytes of staging copies (traces that are not page-aligned) one command buffer may hold.
const STAGING_LIMIT: usize = 4 << 30;

/// One trace's GPU work: its view of the main trace (a staging copy if it is not page-aligned)
/// and the tables of its interactions, alive until the command buffer using them has run.
struct TraceJob<'a> {
    t: usize,
    view: HostView<'a>,
    ints: PooledBuffer,
    numer: PooledBuffer,
    denom: PooledBuffer,
    prm: LogupParams,
    /// Threadgroups of the dispatch: trace rows and interactions.
    groups: [usize; 2],
    /// Fractions the trace writes.
    fractions: usize,
}

fn stage_trace<'a, F: Field>(
    ctx: &'static MetalContext,
    t: usize,
    trace: &LogupTrace<'a, F>,
    tables: &Tables,
    count: usize,
    fractions: usize,
) -> Result<TraceJob<'a>, MetalError> {
    // SAFETY: F is BabyBear (checked by the caller), a repr(transparent) u32.
    let words: &'a [u32] =
        unsafe { std::slice::from_raw_parts(trace.main.as_ptr().cast::<u32>(), trace.main.len()) };
    Ok(TraceJob {
        t,
        view: ctx.buffer_view(words)?,
        ints: upload(ctx, &tables.ints)?,
        numer: upload(ctx, &tables.numer)?,
        denom: upload(ctx, &tables.denom)?,
        prm: LogupParams {
            height: trace.height as u32,
            width: trace.width as u32,
            count: count as u32,
        },
        groups: [trace.height.div_ceil(GROUP[0]), count.div_ceil(GROUP[1])],
        fractions,
    })
}

/// Writes the fractions of every staged trace, and the padding if `pad` is given, with one
/// command buffer. The tables address only each trace's own slices.
fn run_jobs(
    ctx: &MetalContext,
    dst: &PooledBuffer,
    jobs: &[TraceJob<'_>],
    pad: Option<(&PadParams, usize)>,
) -> Result<(), MetalError> {
    let gpu = ctx.run(|batch| {
        for job in jobs {
            // SAFETY: each thread (row r < height, interaction i < count) reads row r of the view
            // (height * width words, every column index below width), entry i of `ints` and its
            // own terms, and writes fraction `dst_i + r` of `dst`. The caller checked that these
            // fractions are this trace's slices, inside the input. The view is only read.
            unsafe {
                batch.dispatch_tiles(
                    "logup_input",
                    &[
                        Arg::Buf(&job.view, 0),
                        Arg::Buf(dst, 0),
                        Arg::Buf(&job.ints, 0),
                        Arg::Buf(&job.numer, 0),
                        Arg::Buf(&job.denom, 0),
                        Arg::Bytes(bytes_of(&job.prm)),
                    ],
                    job.groups,
                    GROUP,
                    0,
                )
            };
        }
        if let Some((prm, count)) = pad {
            // SAFETY: fractions [start, start + count) lie inside the input (checked by the
            // caller) and no trace writes them.
            unsafe {
                batch.dispatch(
                    "logup_pad",
                    &[Arg::Buf(dst, 0), Arg::Bytes(bytes_of(prm))],
                    count,
                )
            };
        }
    })?;
    debug!(
        gpu_ms = gpu * 1e3,
        traces = jobs.len(),
        staged = jobs.iter().filter(|job| job.view.is_copy()).count(),
        "gkr_input_metal_traces"
    );
    Ok(())
}

/// Runs the staged traces (and the padding) and empties `jobs`. Each trace is marked in `on_gpu`
/// and counted in `written` only if its part succeeded; a failure (also one injected after the
/// GPU wrote) is counted per part, and the caller's CPU code rewrites that part. Returns whether
/// the padding was written.
fn flush(
    ctx: &MetalContext,
    dst: &PooledBuffer,
    jobs: &mut Vec<TraceJob<'_>>,
    pad: Option<(&PadParams, usize)>,
    on_gpu: &mut [bool],
    written: &mut usize,
) -> bool {
    if jobs.is_empty() && pad.is_none() {
        return false;
    }
    if let Err(e) = run_jobs(ctx, dst, jobs, pad) {
        for _ in jobs.drain(..) {
            fallback(Path::GkrInput, "GKR input trace", &e);
        }
        if pad.is_some() {
            fallback(Path::GkrInput, "GKR input padding", &e);
        }
        return false;
    }
    for job in jobs.drain(..) {
        // After the GPU wrote: a failure here must make the CPU rewrite every slice of the trace.
        match injected_failure(FailPoint::GkrInputTrace) {
            Ok(()) => {
                on_gpu[job.t] = true;
                *written += job.fractions;
                GKR_INPUT_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            }
            Err(e) => fallback(Path::GkrInput, "GKR input trace", &e),
        }
    }
    pad.is_some()
        && match injected_failure(FailPoint::GkrInputTrace) {
            Ok(()) => true,
            Err(e) => {
                fallback(Path::GkrInput, "GKR input padding", &e);
                false
            }
        }
}

/// Why a trace runs on the CPU, or `Ok` with its compiled interactions.
fn gpu_program<F: Field, EF: ExtensionField<F>>(
    ctx: &MetalContext,
    trace: &LogupTrace<'_, F>,
    slices: &[(usize, StackedSlice)],
    l_skip: usize,
    input_bytes: usize,
    beta_pows: &[EF],
    alpha: EF,
) -> Result<Vec<CompiledInteraction<F, EF>>, &'static str> {
    if !trace.gpu_eligible {
        return Err("cached or preprocessed trace");
    }
    let words = trace.width.checked_mul(trace.height).ok_or("size")?;
    if words != trace.main.len() || words >= MAX_WORDS || trace.height == 0 {
        return Err("size");
    }
    // A staging copy of the trace, if it is not page-aligned, must fit beside the input.
    if words * 4 > input_bytes.min(ctx.max_buffer_len()) {
        return Err("trace larger than the input");
    }
    if slices.iter().any(|(_, s)| s.len(l_skip) != trace.height) {
        return Err("lifted trace");
    }
    if trace.height.saturating_mul(slices.len()) < ctx.min_gpu_len {
        return Err("small");
    }
    compile(
        &trace.dag.constraints.nodes,
        &trace.dag.interactions,
        slices.iter().map(|&(i, _)| i),
        trace.width,
        beta_pows,
        alpha,
    )
}

/// See [`super::logup_gkr_input`].
pub(super) fn logup_gkr_input<F: Field, EF: ExtensionField<F>>(
    len: usize,
    traces: &[LogupTrace<'_, F>],
    layout: &StackedLayout,
    beta_pows: &[EF],
    alpha: EF,
    cpu_rows: &(dyn Fn(usize) -> Vec<Vec<(F, EF)>> + Sync),
) -> Option<GkrInputEvals<EF>> {
    if TypeId::of::<F>() != TypeId::of::<BabyBear>() || TypeId::of::<EF>() != TypeId::of::<Ef4>() {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    if !supported(ctx) {
        return None;
    }
    let input_bytes = metal_gkr::gpu_input_bytes::<EF>(ctx, len)?;
    let _span = info_span!("gkr_input_metal", len).entered();

    // The slices must tile [0, end) of one column in order; the rest of the input is padding.
    // Each interaction of a trace has one slice: the kernel writes one destination per
    // interaction, so a repeated one would leave its other slice unwritten (old pool contents).
    let l_skip = layout.l_skip();
    let mut slices: Vec<Vec<(usize, StackedSlice)>> = vec![Vec::new(); traces.len()];
    let mut seen: Vec<Vec<bool>> = traces
        .iter()
        .map(|t| vec![false; t.dag.interactions.len()])
        .collect();
    let mut end = 0usize;
    for &(t, i, s) in &layout.sorted_cols {
        let trace = traces.get(t)?;
        // Before `s.len`: a shift past the word size wraps in release builds.
        let log_len = s.log_height().max(l_skip);
        if log_len >= usize::BITS as usize - 1 || (1usize << log_len) > len {
            tracing::warn!("openvm-metal: GKR input slice longer than the input, using the CPU");
            return None;
        }
        if seen[t].get(i).copied().unwrap_or(false) {
            tracing::warn!(
                "openvm-metal: repeated interaction in the GKR input layout, using the CPU"
            );
            return None;
        }
        let slice_len = s.len(l_skip);
        if i >= trace.dag.interactions.len()
            || s.col_idx != 0
            || s.row_idx != end
            || trace.height == 0
            || slice_len < trace.height
            || slice_len % trace.height != 0
        {
            tracing::warn!("openvm-metal: unexpected GKR input layout, using the CPU");
            return None;
        }
        end = end.checked_add(slice_len)?;
        seen[t][i] = true;
        slices[t].push((i, s));
    }
    if end > len {
        tracing::warn!("openvm-metal: GKR input layout past its end, using the CPU");
        return None;
    }

    // The pooled input. Its old contents are never read: every fraction is written below.
    let buf = match injected_failure(FailPoint::GkrInput).and_then(|()| ctx.pooled(input_bytes)) {
        Ok(buf) => buf,
        Err(e) => {
            // The caller's CPU path asks the pool again and counts the failure there.
            debug!("openvm-metal: no pooled GKR input: {e}");
            return None;
        }
    };

    // Eligible traces on the GPU. They share one command buffer with the padding, cut only when
    // the staging copies of unaligned traces reach STAGING_LIMIT.
    let mut on_gpu = vec![false; traces.len()];
    let mut written = 0usize;
    let pad = len - end;
    let pad_prm = PadParams {
        alpha: ef_words(alpha),
        start: end as u32,
        count: pad as u32,
        _pad: [0; 2],
    };
    let mut jobs = Vec::new();
    let mut staged = 0usize;
    for (t, trace) in traces.iter().enumerate() {
        if slices[t].is_empty() {
            continue;
        }
        let program = match gpu_program(
            ctx,
            trace,
            &slices[t],
            l_skip,
            input_bytes,
            beta_pows,
            alpha,
        ) {
            Ok(program) => program,
            Err(reason) => {
                debug!(trace = t, reason, "gkr_input_metal: trace on the CPU");
                continue;
            }
        };
        let mut dst = vec![usize::MAX; trace.dag.interactions.len()];
        for &(i, s) in &slices[t] {
            dst[i] = s.row_idx;
        }
        let Some(tables) = tables(&program, &dst) else {
            continue;
        };
        match stage_trace(
            ctx,
            t,
            trace,
            &tables,
            program.len(),
            trace.height * slices[t].len(),
        ) {
            Ok(job) => {
                if job.view.is_copy() {
                    staged += trace.main.len() * 4;
                }
                jobs.push(job);
            }
            Err(e) => fallback(Path::GkrInput, "GKR input trace", &e),
        }
        if staged >= STAGING_LIMIT {
            flush(ctx, &buf, &mut jobs, None, &mut on_gpu, &mut written);
            staged = 0;
        }
    }

    // Padding: (0, alpha).
    let pad_on_gpu = flush(
        ctx,
        &buf,
        &mut jobs,
        (pad >= ctx.min_gpu_len).then_some((&pad_prm, pad)),
        &mut on_gpu,
        &mut written,
    );

    // SAFETY: the GPU work finished; `buf` holds `len` fractions of plain u32 words (EF is Ef4)
    // and only this function uses it.
    let fracs: &mut [Frac<EF>] =
        unsafe { std::slice::from_raw_parts_mut(buf.contents() as *mut Frac<EF>, len) };
    // Test builds only: a wrong fraction that `OPENVM_METAL_CHECK=1` must catch.
    #[cfg(feature = "metal-test-hooks")]
    if injected_failure(FailPoint::GkrInputCorrupt).is_err() {
        if let Some(t) = on_gpu.iter().position(|&g| g) {
            fracs[slices[t][0].1.row_idx].q += EF::ONE;
        }
    }
    if !pad_on_gpu {
        fracs[end..].par_chunks_mut(1 << 16).for_each(|chunk| {
            chunk.fill(Frac {
                p: EF::ZERO,
                q: alpha,
            })
        });
    }
    written += pad;

    // Every other trace on the CPU, as the CPU backend fills the input.
    let cpu_traces: Vec<usize> = (0..traces.len())
        .filter(|&t| !on_gpu[t] && !slices[t].is_empty())
        .collect();
    let cpu_span = info_span!("gkr_input_cpu_traces", traces = cpu_traces.len()).entered();
    let rows: Vec<_> = cpu_traces.par_iter().map(|&t| (t, cpu_rows(t))).collect();
    for (t, rows) in rows {
        let height = traces[t].height;
        assert_eq!(
            rows.len(),
            height,
            "openvm-metal: CPU interaction rows of trace {t}"
        );
        for &(i, s) in &slices[t] {
            let slice_len = s.len(l_skip);
            let norm_factor = F::from_usize(slice_len / height).inverse();
            fracs[s.row_idx..s.row_idx + slice_len]
                .chunks_exact_mut(height)
                .for_each(|chunk| {
                    chunk.par_iter_mut().zip(&rows).for_each(|(frac, row)| {
                        let (mut numer, denom) = row[i];
                        numer *= norm_factor;
                        *frac = Frac::new(numer.into(), denom + alpha);
                    })
                });
            written += slice_len;
        }
    }
    drop(cpu_span);

    debug!(
        gpu_traces = on_gpu.iter().filter(|&&g| g).count(),
        cpu_traces = cpu_traces.len(),
        pad,
        "gkr_input_metal"
    );
    if written != len {
        tracing::warn!(
            written,
            len,
            "openvm-metal: GKR input not fully written, using the CPU"
        );
        return None;
    }
    Some(GkrInputEvals::from_pooled(buf, len))
}
