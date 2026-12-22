//! The trace commit's stacking on the GPU: row-major traces are written straight into the pooled
//! column-major stacked matrix, which then feeds the RS encoding and the Merkle tree in the same
//! command buffer. The stacked matrix, the codeword and the kept digest layers stay in pooled
//! buffers.
//!
//! The stacked matrix equals `stacked_pcs::stacked_matrix` word for word, zero padding included:
//! a trace's columns are contiguous in it (even across stacked-column ends), so a trace is one run
//! `dst[start + c * len + r * stride] = src[r * width + c]`, `stride` 1 unless the trace is
//! shorter than `2^l_skip`.

use std::{any::TypeId, time::Instant};

use openvm_metal_common::{bytes_of, Arg, MetalContext, MetalError, Pod};
use p3_baby_bear::BabyBear;
use p3_util::log2_strict_usize;
use tracing::info_span;

use super::{
    fallback, injected_failure, ntt, store::PcsStore, Committed, FailPoint, GpuHasher, Path,
    StackedCommit,
};
use crate::prover::stacked_pcs::StackedLayout;

/// Tiles hold 1024 values: `tw` columns of `th` rows.
const TILE_WORDS: usize = 1024;
const TILE_MAX_COLS: usize = 32;
/// Traces with fewer words than this are stacked by the host: a dispatch (and, for host memory
/// that cannot be aliased, a staging buffer) costs more than the copy.
const HOST_WORDS: usize = 1 << 16;

/// Mirrors `StackParams` in stack.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct StackParams {
    height: u32,
    width: u32,
    len: u32,
    start: u32,
    tw: u32,
    th: u32,
}

// SAFETY: only u32 fields, so no padding.
unsafe impl Pod for StackParams {}

/// A trace in the stacked matrix: row-major `height x width` at word `start`, columns `len` apart,
/// rows `stride` apart.
struct Placed<'a> {
    values: &'a [u32],
    height: usize,
    width: usize,
    start: usize,
    len: usize,
    stride: usize,
}

/// Where each trace goes, and the number of stacked words they fill (the rest is zero). `None`
/// when `layout` is not the layout of these traces.
fn place<'a>(
    traces: &[(&'a [u32], usize)],
    layout: &StackedLayout,
) -> Option<(Vec<Placed<'a>>, usize)> {
    let l_skip = layout.l_skip();
    let columns: usize = traces.iter().map(|t| t.1).sum();
    if layout.sorted_cols.len() != columns {
        return None;
    }
    let mut cols = layout.sorted_cols.iter();
    let mut placed = Vec::with_capacity(traces.len());
    // Slices follow each other, so each starts where the one before it ended.
    let mut next = 0usize;
    for (mat, &(values, width)) in traces.iter().enumerate() {
        if width == 0 {
            if !values.is_empty() {
                return None;
            }
            continue;
        }
        if values.len() % width != 0 || !(values.len() / width).is_power_of_two() {
            return None;
        }
        let height = values.len() / width;
        let start = next;
        let mut len = 0;
        for col in 0..width {
            let &(m, c, s) = cols.next()?;
            len = s.len(l_skip);
            if (m, c) != (mat, col)
                || s.log_height() != log2_strict_usize(height)
                || s.col_idx * layout.height() + s.row_idx != next
            {
                return None;
            }
            next += len;
        }
        placed.push(Placed {
            values,
            height,
            width,
            start,
            len,
            stride: 1 << l_skip.saturating_sub(log2_strict_usize(height)),
        });
    }
    (next <= layout.height() * layout.width()).then_some((placed, next))
}

/// Stacks `traces` (row-major values and width, in `layout`'s order) and commits the stacked
/// matrix: its RS codeword with blowup `2^log_blowup` and, when `gpu` is a hash the GPU runs, the
/// Merkle tree of the codeword.
/// `None`: not for the GPU, or a Metal failure (counted); the caller stacks and commits on the
/// CPU. The traces are only read.
pub(super) fn stack_commit<F: Copy + Send + Sync + 'static, D: Copy>(
    gpu: Option<GpuHasher<'_, D>>,
    traces: &[(&[F], usize)],
    layout: &StackedLayout,
    log_blowup: usize,
    rows_per_query: usize,
) -> Option<StackedCommit<F, D>> {
    if TypeId::of::<F>() != TypeId::of::<BabyBear>() {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    let (height, width, l_skip) = (layout.height(), layout.width(), layout.l_skip());
    let (plan, mplan) =
        ntt::commit_plans(ctx, gpu, height, width, l_skip, log_blowup, rows_per_query)?;
    // SAFETY: F is BabyBear (checked above), a repr(transparent) u32.
    let words: Vec<(&[u32], usize)> = traces
        .iter()
        .map(|&(v, w)| {
            (
                unsafe { std::slice::from_raw_parts(v.as_ptr().cast::<u32>(), v.len()) },
                w,
            )
        })
        .collect();
    let (placed, used) = place(&words, layout)?;
    match gpu_stack_commit(
        ctx,
        &plan,
        mplan.as_ref(),
        &placed,
        used,
        layout,
        rows_per_query,
    ) {
        Ok(out) => {
            ntt::count_commit(out.layers.is_some());
            Some(out)
        }
        Err(e) => {
            fallback(Path::Ntt, "stacking and RS encoding", &e);
            None
        }
    }
}

fn gpu_stack_commit<F: Copy, D: Copy>(
    ctx: &'static MetalContext,
    plan: &ntt::NttPlan,
    mplan: Option<&super::merkle::MerklePlan<D>>,
    placed: &[Placed<'_>],
    used: usize,
    layout: &StackedLayout,
    rows_per_query: usize,
) -> Result<StackedCommit<F, D>, MetalError> {
    let (height, width, l_skip) = (layout.height(), layout.width(), layout.l_skip());
    let codeword_height = 1usize << plan.log_big;
    let _span = info_span!("rs_metal", width, height, codeword_height, stacked = true).entered();
    let begin = Instant::now();
    injected_failure(FailPoint::Ntt)?;
    let tw = ntt::twiddles(ctx)?;
    let ple = ntt::ple_matrix(l_skip);
    let total = height * width;
    let matrix = ctx.pooled(total * 4)?;

    // Short and small traces on the host, straight into the pooled matrix.
    let host_start = Instant::now();
    // SAFETY: a pooled buffer no GPU work uses yet.
    let dst = unsafe { matrix.as_mut_slice::<u32>() };
    let (host, gpu): (Vec<&Placed>, Vec<&Placed>) = placed
        .iter()
        .partition(|p| p.stride > 1 || p.values.len() < HOST_WORDS);
    for p in host {
        let out = &mut dst[p.start..p.start + p.len * p.width];
        if p.stride > 1 {
            // Only every stride-th row of the slice is a trace row.
            out.fill(0);
        }
        for (r, row) in p.values.chunks_exact(p.width).enumerate() {
            for (c, &v) in row.iter().enumerate() {
                out[c * p.len + r * p.stride] = v;
            }
        }
    }
    let views = gpu
        .iter()
        .map(|p| ctx.buffer_view(p.values))
        .collect::<Result<Vec<_>, _>>()?;
    tracing::debug!(
        host_ms = host_start.elapsed().as_secs_f64() * 1e3,
        staged = views.iter().filter(|v| v.is_copy()).count(),
        gpu_traces = gpu.len(),
        "rs_metal_stack_input"
    );

    let views_ms = host_start.elapsed().as_secs_f64() * 1e3;
    let bufs = ntt::CommitBufs::new(ctx, plan, mplan)?;
    let setup_ms = begin.elapsed().as_secs_f64() * 1e3;
    let mut result = 0;
    let gpu_time = ctx.run(|batch| {
        let tail = [used as u32, (total - used) as u32];
        // SAFETY: one thread per word of dst[used .. total), which no trace writes.
        unsafe {
            batch.dispatch(
                "stack_zero",
                &[Arg::Buf(&matrix, 0), Arg::Bytes(bytes_of(&tail))],
                total - used,
            )
        };
        for (p, view) in gpu.iter().zip(&views) {
            let tile_cols = p.width.min(TILE_MAX_COLS);
            let tile_rows = TILE_WORDS / tile_cols;
            let prm = StackParams {
                height: p.height as u32,
                width: p.width as u32,
                len: p.len as u32,
                start: p.start as u32,
                tw: tile_cols as u32,
                th: tile_rows as u32,
            };
            // SAFETY: each tile reads rows r0.. of the trace (height * width words in `view`)
            // and writes its columns' rows in dst[start .. start + width * len), a range of the
            // stacked matrix that no other trace or the zero fill touches; all indices are below
            // `total` < 2^31 (checked by the plan).
            unsafe {
                batch.dispatch_tiles(
                    "stack_tile",
                    &[
                        Arg::Buf(view, 0),
                        Arg::Buf(&matrix, 0),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    [p.height.div_ceil(tile_rows), p.width.div_ceil(tile_cols)],
                    [256, 1],
                    0,
                )
            };
        }
        result = ntt::encode_commit(
            batch,
            plan,
            tw,
            &ple,
            &matrix,
            &bufs,
            height,
            width,
            l_skip,
            rows_per_query,
        );
    })?;
    tracing::debug!(
        gpu_ms = gpu_time * 1e3,
        views_ms,
        setup_ms,
        run_ms = (begin.elapsed().as_secs_f64() * 1e3) - setup_ms,
        "rs_metal_gpu"
    );
    drop(views);
    injected_failure(FailPoint::Stack)?;
    bufs.check_tree()?;
    // SAFETY: the GPU work finished. The codeword holds codeword_height * width BabyBear values,
    // the matrix `total`; F is BabyBear (checked by the caller).
    let Committed {
        rows: codeword,
        layers,
    } = unsafe { bufs.finish::<F>(result, codeword_height * width) };
    let matrix = unsafe { PcsStore::from_pooled(matrix, total) };
    Ok(StackedCommit {
        matrix,
        codeword,
        layers,
    })
}
