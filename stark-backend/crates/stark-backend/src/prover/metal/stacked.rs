//! The stacked opening reduction's three linear passes over the stacked matrix on the GPU, with
//! the CPU backend's field values bit for bit:
//! - round 0: per height, `sum_x E_x q[x, z]` and the rotation sums, weighted per trace;
//! - the height groups: `G[x] = sum_t lambda_t sum_z cz[z] q_t[x, z]`;
//! - per trace, `v = sum_z cz[z] sum_x W[x] q[x, z]`.
//!
//! All are sums of F-linear maps, so the GPU may combine terms in another order: field arithmetic
//! is exact and every value is kept reduced. Each pass is one command buffer; the results are small.

use std::{any::TypeId, sync::OnceLock};

use openvm_metal_common::{bytes_of, Arg, HostView, MetalContext, MetalError, Pod, PooledBuffer};
use p3_baby_bear::BabyBear;
use p3_field::{extension::BinomialExtensionField, Field};
use tracing::info_span;

use super::{injected_failure, FailPoint, StackedSub, StackedTrace};

type Ef4 = BinomialExtensionField<BabyBear, 4>;

/// Words of a job table entry (`StkJob`), of a trace entry (`StkTrace`) and of a segment entry
/// (`StkSeg`).
const JOB_WORDS: usize = 16;
const TRACE_WORDS: usize = 12;
const SEG_WORDS: usize = 8;
/// The most column values one job covers.
const JOB_CELLS: usize = 1 << 16;
/// The largest `l_skip` the kernels take.
const MAX_L_SKIP: usize = 8;
/// A pass over fewer values than `min_gpu_len` times this stays on the CPU.
const CELLS_PER_MIN_LEN: usize = 64;
/// The same for the trace value passes, of which there is one per height: their GPU time is
/// about the cost of a command buffer on a matrix that is not resident, so only the tall heights
/// are worth one. `OPENVM_METAL_STACKED_VT_MIN` sets the number of values instead.
const VALUE_CELLS_PER_MIN_LEN: usize = 4096;

#[repr(C)]
#[derive(Clone, Copy)]
struct Params {
    log_l: u32,
    count: u32,
    segs: u32,
    pad: u32,
}

// SAFETY: only u32 fields, so no padding.
unsafe impl Pod for Params {}

/// The Montgomery words of extension values.
///
/// The caller checks `EF` is `BinomialExtensionField<BabyBear, 4>`.
fn ef_words<EF: 'static>(values: &[EF]) -> &[u32] {
    assert_eq!(TypeId::of::<EF>(), TypeId::of::<Ef4>());
    // SAFETY: EF is BinomialExtensionField<BabyBear, 4>, #[repr(C)] over [BabyBear; 4], and
    // BabyBear is a repr(transparent) u32: 4 words per value.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len() * 4) }
}

fn is_ef4<EF: 'static>() -> bool {
    TypeId::of::<EF>() == TypeId::of::<Ef4>()
}

pub(super) struct Matrix<'a> {
    ctx: &'static MetalContext,
    words: &'a [u32],
    height: usize,
    l_skip: usize,
    /// Values a trace value pass needs to run on the GPU.
    value_min_cells: usize,
    /// Created by the first pass that runs on the GPU.
    view: OnceLock<Result<HostView<'a>, MetalError>>,
}

/// Job table and weights of a round 0 or trace value pass.
struct Jobs {
    table: PooledBuffer,
    weights: PooledBuffer,
    count: usize,
    /// For each sub: its first job and the jobs of each of its traces.
    first: Vec<usize>,
    per_trace: Vec<usize>,
}

impl<'a> Matrix<'a> {
    /// `None`: not BabyBear, or a matrix the kernels do not take, or too small for the GPU.
    pub(super) fn new<F: 'static>(values: &'a [F], height: usize, l_skip: usize) -> Option<Self> {
        if TypeId::of::<F>() != TypeId::of::<BabyBear>() || l_skip > MAX_L_SKIP {
            return None;
        }
        let ctx = openvm_metal_common::context()?;
        // SAFETY: F is BabyBear (checked above), a repr(transparent) u32.
        let words =
            unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len()) };
        if words.len() < ctx.min_gpu_len.saturating_mul(CELLS_PER_MIN_LEN)
            || words.len() >= 1 << 32
            || words.len() * 4 > ctx.max_buffer_len()
            || !height.is_power_of_two()
            || height < 1 << l_skip
            || !words.len().is_multiple_of(height)
        {
            return None;
        }
        Some(Self {
            ctx,
            words,
            height,
            l_skip,
            value_min_cells: std::env::var("OPENVM_METAL_STACKED_VT_MIN")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| ctx.min_gpu_len.saturating_mul(VALUE_CELLS_PER_MIN_LEN)),
            view: OnceLock::new(),
        })
    }

    fn view(&self) -> Result<&HostView<'a>, MetalError> {
        self.view
            .get_or_init(|| self.ctx.buffer_view(self.words))
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Whether every trace lies inside the matrix, aligned to the block size, and (`weighted`) each
    /// sub has one weight per block. Otherwise the kernels must not read it.
    fn valid<EF>(&self, subs: &[StackedSub<'_, EF>], weighted: bool) -> bool {
        let l = 1usize << self.l_skip;
        let width = self.words.len() / self.height;
        subs.iter().all(|s| {
            s.log_blocks < 32
                && (!weighted || s.weights.len() == 1 << s.log_blocks)
                && s.traces.iter().all(|t| {
                    t.col < width
                        && t.row.is_multiple_of(l)
                        && t.row + (l << s.log_blocks) <= self.height
                })
        })
    }

    fn cells<EF>(&self, subs: &[StackedSub<'_, EF>]) -> usize {
        subs.iter()
            .map(|s| {
                s.traces
                    .len()
                    .saturating_mul(1usize << s.log_blocks.min(40))
                    << self.l_skip
            })
            .fold(0, usize::saturating_add)
    }

    fn worthwhile<EF>(&self, subs: &[StackedSub<'_, EF>]) -> bool {
        self.cells(subs) >= self.ctx.min_gpu_len.saturating_mul(CELLS_PER_MIN_LEN)
    }

    fn base(&self, t: &StackedTrace<impl Sized>) -> u32 {
        (t.col * self.height + t.row) as u32
    }

    /// The job table of `subs`: each trace is cut into jobs of at most `JOB_CELLS` values.
    /// `lambdas`: the jobs carry the traces' weights.
    fn jobs<EF: Field + 'static>(
        &self,
        subs: &[StackedSub<'_, EF>],
        lambdas: bool,
    ) -> Result<Jobs, MetalError> {
        let l = 1usize << self.l_skip;
        let per_job = (JOB_CELLS / l).max(1);
        let total_weights: usize = subs.iter().map(|s| s.weights.len()).sum();
        let count: usize = subs
            .iter()
            .map(|s| s.traces.len() * (1usize << s.log_blocks).div_ceil(per_job))
            .sum();
        let weights = self.ctx.pooled(total_weights * 16)?;
        let table = self.ctx.pooled(count * JOB_WORDS * 4)?;
        // SAFETY: buffers no GPU work uses yet.
        let (wbuf, tbuf) = unsafe { (weights.as_mut_slice::<u32>(), table.as_mut_slice::<u32>()) };
        let (mut w_at, mut job) = (0usize, 0usize);
        let (mut first, mut per_trace) = (Vec::new(), Vec::new());
        for sub in subs {
            let blocks = 1usize << sub.log_blocks;
            let per = blocks.div_ceil(per_job);
            first.push(job);
            per_trace.push(per);
            wbuf[w_at * 4..(w_at + sub.weights.len()) * 4].copy_from_slice(ef_words(sub.weights));
            for t in sub.traces {
                let rot = lambdas && t.lambda_rot.is_some();
                let ma = if lambdas { t.lambda_eq } else { EF::ZERO };
                let mb = t.lambda_rot.filter(|_| lambdas).unwrap_or(EF::ZERO);
                for k in 0..per {
                    let words = &mut tbuf[job * JOB_WORDS..(job + 1) * JOB_WORDS];
                    words[..8].copy_from_slice(&[
                        self.base(t),
                        w_at as u32,
                        sub.log_blocks as u32,
                        (k * per_job) as u32,
                        ((k + 1) * per_job).min(blocks) as u32,
                        u32::from(rot),
                        0,
                        0,
                    ]);
                    words[8..12].copy_from_slice(ef_words(std::slice::from_ref(&ma)));
                    words[12..16].copy_from_slice(ef_words(std::slice::from_ref(&mb)));
                    job += 1;
                }
            }
            w_at += sub.weights.len();
        }
        debug_assert_eq!(job, count);
        Ok(Jobs {
            table,
            weights,
            count,
            first,
            per_trace,
        })
    }

    /// Per sub: `[sum lambda_eq u, sum lambda_rot u, sum lambda_rot v]`, each `2^l_skip` values at
    /// position `z`, with `u[z] = sum_x W[x] q[x, z]` and `v[z] = sum_x (W[x - 1] - W[x]) q[x, z]`
    /// over the sub's traces, `W = weights`. `Ok(None)`: not for the GPU.
    pub(super) fn round0<EF: Field + 'static>(
        &self,
        subs: &[StackedSub<'_, EF>],
    ) -> Result<Option<Vec<[Vec<EF>; 3]>>, MetalError> {
        if !is_ef4::<EF>() || !self.valid(subs, true) || !self.worthwhile(subs) {
            return Ok(None);
        }
        let _span = info_span!("stacked_r0_metal", subs = subs.len()).entered();
        let l = 1usize << self.l_skip;
        let jobs = self.jobs(subs, true)?;
        let out = self.ctx.pooled(jobs.count * 3 * l * 16)?;
        let view = self.view()?;
        let prm = Params {
            log_l: self.l_skip as u32,
            count: jobs.count as u32,
            segs: 0,
            pad: 0,
        };
        let gpu = self.ctx.run(|batch| {
            // SAFETY: one thread per (job, z) reads the job's blocks of the matrix (checked by
            // `valid`) and its weights, and writes its three ef4 values of `out`.
            unsafe {
                batch.dispatch(
                    "stacked_r0",
                    &[
                        Arg::Buf(view, 0),
                        Arg::Buf(&jobs.weights, 0),
                        Arg::Buf(&jobs.table, 0),
                        Arg::Buf(&out, 0),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    jobs.count << self.l_skip,
                )
            };
        })?;
        tracing::debug!(gpu_ms = gpu * 1e3, jobs = jobs.count, "stacked_r0_metal");
        injected_failure(FailPoint::Stacked)?;
        // SAFETY: the GPU work finished; `out` holds jobs * 3 * l reduced ef4 values.
        let out = unsafe { out.as_slice::<EF>() };
        Ok(Some(
            subs.iter()
                .enumerate()
                .map(|(s, sub)| {
                    let n_jobs = sub.traces.len() * jobs.per_trace[s];
                    let mut acc = [vec![EF::ZERO; l], vec![EF::ZERO; l], vec![EF::ZERO; l]];
                    for job in jobs.first[s]..jobs.first[s] + n_jobs {
                        for (k, a) in acc.iter_mut().enumerate() {
                            for (z, a) in a.iter_mut().enumerate() {
                                *a += out[(job * 3 + k) * l + z];
                            }
                        }
                    }
                    acc
                })
                .collect(),
        ))
    }

    /// Per sub and trace: `sum_z cz[z] sum_x W[x] q[x, z]`. `Ok(None)`: not for the GPU.
    pub(super) fn trace_values<EF: Field + 'static>(
        &self,
        subs: &[StackedSub<'_, EF>],
        cz: &[EF],
    ) -> Result<Option<Vec<Vec<EF>>>, MetalError> {
        let l = 1usize << self.l_skip;
        if !is_ef4::<EF>()
            || cz.len() != l
            || !self.valid(subs, true)
            || self.cells(subs) < self.value_min_cells
        {
            return Ok(None);
        }
        let _span = info_span!("stacked_vt_metal", subs = subs.len()).entered();
        let jobs = self.jobs(subs, false)?;
        let czbuf = self.upload(ef_words(cz))?;
        let out = self.ctx.pooled(jobs.count * l * 16)?;
        let view = self.view()?;
        let prm = Params {
            log_l: self.l_skip as u32,
            count: jobs.count as u32,
            segs: 0,
            pad: 0,
        };
        let gpu = self.ctx.run(|batch| {
            // SAFETY: as `round0`, with one ef4 value of `out` per thread.
            unsafe {
                batch.dispatch(
                    "stacked_vt",
                    &[
                        Arg::Buf(view, 0),
                        Arg::Buf(&jobs.weights, 0),
                        Arg::Buf(&jobs.table, 0),
                        Arg::Buf(&czbuf, 0),
                        Arg::Buf(&out, 0),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    jobs.count << self.l_skip,
                )
            };
        })?;
        tracing::debug!(gpu_ms = gpu * 1e3, jobs = jobs.count, "stacked_vt_metal");
        injected_failure(FailPoint::Stacked)?;
        // SAFETY: the GPU work finished; `out` holds jobs * l reduced ef4 values.
        let out = unsafe { out.as_slice::<EF>() };
        Ok(Some(
            subs.iter()
                .enumerate()
                .map(|(s, sub)| {
                    let per = jobs.per_trace[s];
                    (0..sub.traces.len())
                        .map(|t| {
                            let start = (jobs.first[s] + t * per) * l;
                            out[start..start + per * l].iter().copied().sum::<EF>()
                        })
                        .collect()
                })
                .collect(),
        ))
    }

    /// Per sub: `[G_eq, G_rot]`, `2^log_blocks` values each, `G_eq[x] = sum_t lambda_eq_t f_t[x]`
    /// and `G_rot[x] = sum_t lambda_rot_t f_t[x]` over the traces with a rotation weight, where
    /// `f_t[x] = sum_z cz[z] q_t[x, z]`. `Ok(None)`: not for the GPU.
    pub(super) fn group_sums<EF: Field + 'static>(
        &self,
        subs: &[StackedSub<'_, EF>],
        cz: &[EF],
    ) -> Result<Option<Vec<[Vec<EF>; 2]>>, MetalError> {
        let l = 1usize << self.l_skip;
        let threads: usize = subs.iter().map(|s| 1usize << s.log_blocks.min(40)).sum();
        let out_len: usize = threads * 2;
        if !is_ef4::<EF>()
            || cz.len() != l
            || !self.valid(subs, false)
            || !self.worthwhile(subs)
            || threads >= 1 << 32
            || out_len * 16 > self.ctx.max_buffer_len()
            // The kernel reads each block as 4-word vectors.
            || (self.l_skip >= 2 && subs.iter().any(|s| s.traces.iter().any(|t| self.base(t) % 4 != 0)))
        {
            return Ok(None);
        }
        let _span = info_span!("stacked_g_metal", subs = subs.len()).entered();
        let n_traces: usize = subs.iter().map(|s| s.traces.len()).sum();
        let traces = self.ctx.pooled(n_traces * TRACE_WORDS * 4)?;
        let segs = self.ctx.pooled(subs.len() * SEG_WORDS * 4)?;
        // SAFETY: buffers no GPU work uses yet.
        let (tbuf, sbuf) = unsafe { (traces.as_mut_slice::<u32>(), segs.as_mut_slice::<u32>()) };
        let (mut t_at, mut out_at, mut start) = (0usize, 0usize, 0usize);
        for (s, sub) in subs.iter().enumerate() {
            let blocks = 1usize << sub.log_blocks;
            sbuf[s * SEG_WORDS..(s + 1) * SEG_WORDS].copy_from_slice(&[
                t_at as u32,
                (t_at + sub.traces.len()) as u32,
                sub.log_blocks as u32,
                out_at as u32,
                start as u32,
                0,
                0,
                0,
            ]);
            for t in sub.traces {
                let words = &mut tbuf[t_at * TRACE_WORDS..(t_at + 1) * TRACE_WORDS];
                let rot = t.lambda_rot.unwrap_or(EF::ZERO);
                words[..4].copy_from_slice(&[
                    self.base(t),
                    u32::from(t.lambda_rot.is_some()),
                    0,
                    0,
                ]);
                words[4..8].copy_from_slice(ef_words(std::slice::from_ref(&t.lambda_eq)));
                words[8..12].copy_from_slice(ef_words(std::slice::from_ref(&rot)));
                t_at += 1;
            }
            out_at += 2 * blocks;
            start += blocks;
        }
        let czbuf = self.upload(ef_words(cz))?;
        let out = self.ctx.pooled(out_len * 16)?;
        let view = self.view()?;
        let prm = Params {
            log_l: self.l_skip as u32,
            count: threads as u32,
            segs: subs.len() as u32,
            pad: 0,
        };
        let gpu = self.ctx.run(|batch| {
            // SAFETY: one thread per (segment, block x) reads block x of each trace of its segment
            // (checked by `valid`) and writes two ef4 values of `out`.
            unsafe {
                batch.dispatch(
                    "stacked_g",
                    &[
                        Arg::Buf(view, 0),
                        Arg::Buf(&traces, 0),
                        Arg::Buf(&segs, 0),
                        Arg::Buf(&czbuf, 0),
                        Arg::Buf(&out, 0),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    threads,
                )
            };
        })?;
        tracing::debug!(gpu_ms = gpu * 1e3, threads, "stacked_g_metal");
        injected_failure(FailPoint::Stacked)?;
        // SAFETY: the GPU work finished; `out` holds `out_len` reduced ef4 values.
        let out = unsafe { out.as_slice::<EF>() };
        let mut at = 0;
        Ok(Some(
            subs.iter()
                .map(|sub| {
                    let blocks = 1usize << sub.log_blocks;
                    let pair = [
                        out[at..at + blocks].to_vec(),
                        out[at + blocks..at + 2 * blocks].to_vec(),
                    ];
                    at += 2 * blocks;
                    pair
                })
                .collect(),
        ))
    }

    fn upload(&self, words: &[u32]) -> Result<PooledBuffer, MetalError> {
        let buf = self.ctx.pooled(words.len() * 4)?;
        // SAFETY: a pooled buffer no GPU work uses yet.
        let dst = unsafe { buf.as_mut_slice::<u32>() };
        dst[..words.len()].copy_from_slice(words);
        Ok(buf)
    }
}
