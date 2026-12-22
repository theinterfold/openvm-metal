//! Stacked opening reduction for [CpuBackend].
//!
//! The reference ([`openvm_stark_backend::prover::stacked_reduction::StackedReductionCpu`]) folds
//! every stacked column by `u_0` and then folds all of them in every round. The result is a
//! linear function of the stacked matrix, and all columns of one height share their `eq` and
//! `kappa_rot` weights, so this implementation batches instead. Write `q_t[x, z]` for block `x`
//! of trace `t` and `c_z` for the weights of the PLE fold at `u_0` (`fold_weights`):
//!
//! - After `u_0`, per height `h` (with `n` hypercube variables, `n_lift`), one vector of
//!   `2^n` values per weight kind: `G_eq[x] = sum_t lambda_eq_t sum_z c_z q_t[x, z]`, and `G_rot`
//!   with `lambda_rot_t` over the traces with a rotation weight. For `round <= n` the round
//!   polynomial of the height is `sum_y G_eq(X, y) eq(X, y) + G_rot(X, y) kappa_rot(X, y)`, and
//!   `G_eq`, `G_rot`, `eq` and `kappa_rot` fold together.
//! - After round `n`, each trace of the height is the scalar `v_t = sum_x w[x] sum_z c_z q_t[x, z]`,
//!   `w = eq(u_1..u_n, .)`. The later rounds fold a sparse vector per stacked column that holds
//!   only such scalars: the sibling of a block that just became a scalar only holds shorter
//!   traces, as slices are aligned to their height.
//!
//! Field arithmetic is exact, so every value equals the reference's. Round 0, the `G` vectors and
//! the `v_t` are the three linear passes over the stacked matrix; they run on the GPU when the
//! matrix is large (`OPENVM_METAL_CHECK=1` compares them with the CPU code).

use std::{collections::HashMap, ops::Range};

use itertools::Itertools;
use openvm_stark_backend::{
    poly_common::{eval_eq_uni, eval_eq_uni_at_one, eval_in_uni, UnivariatePoly},
    prover::{
        metal::{check_enabled, StackedGpu, StackedSub, StackedTrace},
        stacked_pcs::StackedSlice,
        stacked_reduction::StackedReductionProver,
        sumcheck::sumcheck_round0_deg,
        MatrixDimensions, ProverBackend,
    },
    StarkProtocolConfig,
};
use p3_field::{
    batch_multiplicative_inverse, ExtensionField, Field, PackedValue, PrimeCharacteristicRing,
    TwoAdicField,
};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use p3_util::log2_strict_usize;

use crate::{
    backend::CpuBackend,
    device::CpuDevice,
    pcs_data::CpuStackedPcsData,
    stacked_round0::{self, block_sums, rot_prev},
};

/// Blocks per parallel work item of the CPU passes over a column.
const ITEM_BLOCKS: usize = 1 << 10;
/// Pairs (or values) per task of the parallel loops over the folded vectors.
const CHUNK: usize = 1 << 15;
/// Loops over fewer pairs than this run on the calling thread: the whole loop is a few
/// milliseconds there, less than a fork-join costs when the machine is busy.
const PAR_PAIRS: usize = 1 << 17;

/// `c_z = omega^z / (r - omega^z) * (r^N - 1) / N` with `N = 2^l_skip`: the PLE fold of a block of
/// `N` evaluations at `r` is `sum_z c_z f_z`.
fn fold_weights<F: TwoAdicField, EF: ExtensionField<F>>(l_skip: usize, r: EF) -> Vec<EF> {
    let n = 1usize << l_skip;
    let omega_pows: Vec<F> = F::two_adic_generator(l_skip).powers().take(n).collect();
    let denoms: Vec<EF> = omega_pows.iter().map(|&w| r - EF::from(w)).collect();
    let inv_denoms = batch_multiplicative_inverse(&denoms);
    let vanishing = r.exp_power_of_2(l_skip) - EF::ONE;
    let mut n_ef = EF::ONE;
    for _ in 0..l_skip {
        n_ef += n_ef;
    }
    let scale = vanishing * n_ef.inverse();
    omega_pows
        .iter()
        .zip(&inv_denoms)
        .map(|(&w, &inv_d)| inv_d * w * scale)
        .collect()
}

/// `sum_z cz[z] block[z]` for blocks of `2^l_skip` base values, in packed lanes.
struct BlockFold<F: Field, EF> {
    cz: Vec<EF>,
    /// Coordinate-major packed copies of `cz`; empty if a block is not a whole number of lanes.
    packed: Vec<F::Packing>,
    lanes: usize,
}

impl<F: Field, EF: ExtensionField<F>> BlockFold<F, EF> {
    fn new(l_skip: usize, cz: Vec<EF>) -> Self {
        let width = F::Packing::WIDTH;
        let n = 1usize << l_skip;
        let lanes = n / width;
        let packed = if n.is_multiple_of(width) {
            (0..EF::DIMENSION)
                .flat_map(|k| (0..lanes).map(move |l| (k, l)))
                .map(|(k, l)| {
                    F::Packing::from_fn(|i| cz[l * width + i].as_basis_coefficients_slice()[k])
                })
                .collect()
        } else {
            Vec::new()
        };
        Self { cz, packed, lanes }
    }

    #[inline]
    fn fold(&self, block: &[F]) -> EF {
        if self.packed.is_empty() {
            return self
                .cz
                .iter()
                .zip(block)
                .fold(EF::ZERO, |acc, (&c, &q)| acc + c * q);
        }
        let q = F::Packing::pack_slice(block);
        EF::from_basis_coefficients_fn(|k| {
            let mut acc = F::Packing::ZERO;
            for (&c, &q) in self.packed[k * self.lanes..(k + 1) * self.lanes]
                .iter()
                .zip(q)
            {
                acc += c * q;
            }
            acc.as_slice().iter().copied().sum::<F>()
        })
    }
}

/// One trace of a height group on one column of a stacked matrix.
struct ColRef<'c, F, EF> {
    col: &'c [F],
    lambda_eq: EF,
    lambda_rot: Option<EF>,
}

/// `g_eq[x] += sum_t lambda_eq_t f_t[x]` and `g_rot[x] += sum_t lambda_rot_t f_t[x]` (rotation
/// weights only), `f_t[x] = sum_z cz[z] q_t[x, z]`. `g_rot` is `None` if no trace has a rotation
/// weight.
fn accumulate_g<F: Field, EF: ExtensionField<F>>(
    l_skip: usize,
    fold: &BlockFold<F, EF>,
    cols: &[ColRef<'_, F, EF>],
    g_eq: &mut [EF],
    g_rot: Option<&mut [EF]>,
) {
    let chunk = ITEM_BLOCKS;
    let body = |i: usize, ge: &mut [EF], mut gr: Option<&mut [EF]>| {
        let x0 = i * chunk;
        for c in cols {
            for (dx, ge) in ge.iter_mut().enumerate() {
                let x = x0 + dx;
                let f = fold.fold(&c.col[x << l_skip..(x + 1) << l_skip]);
                *ge += c.lambda_eq * f;
                if let (Some(lr), Some(gr)) = (c.lambda_rot, gr.as_deref_mut()) {
                    gr[dx] += lr * f;
                }
            }
        }
    };
    match g_rot {
        Some(g_rot) => g_eq
            .par_chunks_mut(chunk)
            .zip(g_rot.par_chunks_mut(chunk))
            .enumerate()
            .for_each(|(i, (ge, gr))| body(i, ge, Some(gr))),
        None => g_eq
            .par_chunks_mut(chunk)
            .enumerate()
            .for_each(|(i, ge)| body(i, ge, None)),
    }
}

/// `sum_z cz[z] sum_x w[x] q[x, z]` for each column of `2^log2(w.len())` blocks.
fn trace_values_cpu<F: Field, EF: ExtensionField<F>>(
    l_skip: usize,
    cz: &[EF],
    cols: &[&[F]],
    w: &[EF],
) -> Vec<EF> {
    let n_lift = log2_strict_usize(w.len());
    let blocks = 1usize << n_lift;
    let per_col = blocks.div_ceil(ITEM_BLOCKS);
    let item = |i: usize| -> EF {
        let (t, k) = (i / per_col, i % per_col);
        let xs = k * ITEM_BLOCKS..((k + 1) * ITEM_BLOCKS).min(blocks);
        let (u, _) = block_sums(cols[t], l_skip, xs, w, n_lift, false);
        cz.iter()
            .zip(&u)
            .fold(EF::ZERO, |acc, (&c, &u)| acc + c * u)
    };
    let n_items = cols.len() * per_col;
    let partials: Vec<EF> = if n_items * ITEM_BLOCKS.min(blocks) << l_skip < 1 << 16 {
        (0..n_items).map(item).collect()
    } else {
        (0..n_items).into_par_iter().map(item).collect()
    };
    partials
        .chunks(per_col)
        .map(|p| p.iter().copied().sum())
        .collect()
}

/// `a += b`, or `a = b` if `a` is empty.
fn merge<EF: Field>(a: &mut Vec<EF>, b: Vec<EF>) {
    if a.is_empty() {
        *a = b;
    } else {
        debug_assert_eq!(a.len(), b.len());
        let add = |a: &mut [EF], b: &[EF]| a.iter_mut().zip(b).for_each(|(a, &b)| *a += b);
        if a.len() < PAR_PAIRS {
            add(a, &b);
        } else {
            a.par_chunks_mut(CHUNK)
                .zip(b.par_chunks(CHUNK))
                .for_each(|(a, b)| add(a, b));
        }
    }
}

/// `out[i] = f(i)`.
fn fill<EF: Send>(out: &mut [EF], f: impl Fn(usize) -> EF + Sync) {
    if out.len() < PAR_PAIRS {
        for (i, o) in out.iter_mut().enumerate() {
            *o = f(i);
        }
    } else {
        out.par_chunks_mut(CHUNK)
            .enumerate()
            .for_each(|(c, chunk)| {
                for (j, o) in chunk.iter_mut().enumerate() {
                    *o = f(c * CHUNK + j);
                }
            });
    }
}

/// Folds `v` (evaluations on `H_n`, lowest bit first) at `r`. A long `v` folds into `scratch` and
/// swaps with it, so the buffers keep being reused instead of new pages being touched every round.
fn fold_vec<EF: Field>(v: &mut Vec<EF>, r: EF, scratch: &mut Vec<EF>) {
    let half = v.len() / 2;
    if half < PAR_PAIRS {
        for y in 0..half {
            v[y] = v[2 * y] + (v[2 * y + 1] - v[2 * y]) * r;
        }
        v.truncate(half);
    } else {
        scratch.clear();
        scratch.resize(half, EF::ZERO);
        fill(scratch, |y| v[2 * y] + (v[2 * y + 1] - v[2 * y]) * r);
        std::mem::swap(v, scratch);
    }
}

/// `eq(x_0..x_k, .)` from `t = eq(x_0..x_{k-1}, .)`: the new variable is the highest bit.
fn eq_extend<EF: Field>(t: &mut Vec<EF>, x: EF) {
    let len = t.len();
    t.resize(2 * len, EF::ZERO);
    let (lo, hi) = t.split_at_mut(len);
    let one_minus = EF::ONE - x;
    let body = |lo: &mut [EF], hi: &mut [EF]| {
        for (l, h) in lo.iter_mut().zip(hi) {
            *h = *l * x;
            *l *= one_minus;
        }
    };
    if len < PAR_PAIRS {
        body(lo, hi);
    } else {
        lo.par_chunks_mut(CHUNK)
            .zip(hi.par_chunks_mut(CHUNK))
            .for_each(|(lo, hi)| body(lo, hi));
    }
}

/// `eq(x[..n], .)` for each `n` in `ns` (increasing), built together.
fn eq_tables<EF: Field>(x: &[EF], ns: &[usize]) -> Vec<Vec<EF>> {
    let mut table = vec![EF::ONE];
    let mut out = Vec::with_capacity(ns.len());
    for &n in ns {
        while table.len() < 1 << n {
            let var = log2_strict_usize(table.len());
            eq_extend(&mut table, x[var]);
        }
        out.push(table.clone());
    }
    out
}

/// Evaluations at `X = 1` and `X = 2` of `sum_y G_eq(X, y) eq(X, y) + G_rot(X, y) k_rot(X, y)`,
/// each factor the linear interpolation of its pairs `(2y, 2y + 1)`. `g_rot` is empty if no trace
/// has a rotation weight.
fn group_round_evals<EF: Field>(eq: &[EF], k_rot: &[EF], g_eq: &[EF], g_rot: &[EF]) -> [EF; 2] {
    let has_rot = !g_rot.is_empty();
    // The value at X = 2 of the line through (0, a) and (1, b).
    let at2 = |v: &[EF], y: usize| v[2 * y + 1].double() - v[2 * y];
    let pair = |y: usize| -> [EF; 2] {
        let mut s1 = g_eq[2 * y + 1] * eq[2 * y + 1];
        let mut s2 = at2(g_eq, y) * at2(eq, y);
        if has_rot {
            s1 += g_rot[2 * y + 1] * k_rot[2 * y + 1];
            s2 += at2(g_rot, y) * at2(k_rot, y);
        }
        [s1, s2]
    };
    let half = eq.len() / 2;
    let add = |a: [EF; 2], b: [EF; 2]| [a[0] + b[0], a[1] + b[1]];
    if half < PAR_PAIRS {
        return (0..half).map(pair).fold([EF::ZERO; 2], add);
    }
    (0..half.div_ceil(CHUNK))
        .into_par_iter()
        .map(|c| {
            (c * CHUNK..((c + 1) * CHUNK).min(half))
                .map(pair)
                .fold([EF::ZERO; 2], add)
        })
        .reduce(|| [EF::ZERO; 2], add)
}

/// The entry of the sparse vector `tail` (sorted by index) at `idx`.
fn tail_get<EF: Field>(tail: &[(usize, EF)], idx: usize) -> EF {
    tail.binary_search_by_key(&idx, |e| e.0)
        .map_or(EF::ZERO, |i| tail[i].1)
}

/// Folds a sparse vector at `r`; missing entries are zero.
fn tail_fold<EF: Field>(tail: &mut Vec<(usize, EF)>, r: EF) {
    let (mut out, mut i) = (0, 0);
    while i < tail.len() {
        let (idx, v) = tail[i];
        let (t0, t1, step) = if idx & 1 == 1 {
            (EF::ZERO, v, 1)
        } else if i + 1 < tail.len() && tail[i + 1].0 == idx + 1 {
            (v, tail[i + 1].1, 2)
        } else {
            (v, EF::ZERO, 1)
        };
        tail[out] = (idx >> 1, t0 + (t1 - t0) * r);
        out += 1;
        i += step;
    }
    tail.truncate(out);
}

/// The traces of one height.
struct Group<EF> {
    log_height: usize,
    n_lift: usize,
    /// Indices into `trace_views`, increasing.
    traces: Vec<usize>,
    has_rot: bool,
    /// `eq(r[1..], .)` and `kappa_rot(r[1..], .)`, folded as the rounds go; from `u_0` on they
    /// carry the univariate factors too.
    eq: Vec<EF>,
    k_rot: Vec<EF>,
    /// `G_eq` and `G_rot` (empty without rotation weights) until the group is a scalar per trace.
    g_eq: Vec<EF>,
    g_rot: Vec<EF>,
}

pub struct StackedReductionCpuNew<'a, SC: StarkProtocolConfig> {
    l_skip: usize,
    omega_skip: SC::F,

    r_0: SC::EF,
    lambda_pows: Vec<SC::EF>,
    eq_const: SC::EF,

    stacked_per_commit: Vec<&'a CpuStackedPcsData<SC::F, SC::Digest>>,
    gpu: Vec<Option<StackedGpu<'a>>>,
    trace_views: Vec<TraceViewMeta>,
    /// Windows of consecutive trace views of one height, as `trace_views` offsets.
    ht_diff_idxs: Vec<usize>,
    groups: Vec<Group<SC::EF>>,

    // After round 0:
    /// `c_z` of the fold at `u_0`.
    fold: Option<BlockFold<SC::F, SC::EF>>,
    /// A buffer the long folds swap with.
    scratch: Vec<SC::EF>,
    /// `eq(u_1..u_round, .)`, kept while some height still needs it.
    eq_u: Vec<SC::EF>,
    /// Per stacked column, the scalar traces folded to the current round, as `(index, value)`
    /// sorted by index.
    tails: Vec<Vec<Vec<(usize, SC::EF)>>>,
    /// `lambda * eq(u[1+n_T..round], b_{T,j})` per trace, for the rounds after its height.
    w_eq: Vec<SC::EF>,
    w_rot: Vec<SC::EF>,
}

struct TraceViewMeta {
    com_idx: usize,
    slice: StackedSlice,
    lambda_eq_idx: usize,
    lambda_rot_idx: Option<usize>,
}

impl<'a, SC: StarkProtocolConfig> StackedReductionCpuNew<'a, SC>
where
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
{
    fn n_lift(&self, t: usize) -> usize {
        self.trace_views[t]
            .slice
            .log_height()
            .saturating_sub(self.l_skip)
    }

    fn column(&self, t: usize) -> &'a [SC::F] {
        let tv = &self.trace_views[t];
        let s = tv.slice;
        let q: &'a CpuStackedPcsData<SC::F, SC::Digest> = self.stacked_per_commit[tv.com_idx];
        &q.matrix.column(s.col_idx)[s.row_idx..s.row_idx + s.len(self.l_skip)]
    }

    fn stacked_trace(&self, t: usize) -> StackedTrace<SC::EF> {
        let tv = &self.trace_views[t];
        StackedTrace {
            col: tv.slice.col_idx,
            row: tv.slice.row_idx,
            lambda_eq: self.lambda_pows[tv.lambda_eq_idx],
            lambda_rot: tv.lambda_rot_idx.map(|i| self.lambda_pows[i]),
        }
    }

    fn col_ref(&self, t: usize) -> ColRef<'a, SC::F, SC::EF> {
        let tv = &self.trace_views[t];
        ColRef {
            col: self.column(t),
            lambda_eq: self.lambda_pows[tv.lambda_eq_idx],
            lambda_rot: tv.lambda_rot_idx.map(|i| self.lambda_pows[i]),
        }
    }

    fn group_idx(&self, log_height: usize) -> usize {
        self.groups
            .iter()
            .position(|g| g.log_height == log_height)
            .expect("every trace height has a group")
    }

    /// Records `v` as the value of trace `t` at level `n_lift`, the round its height finished.
    fn set_scalar(&mut self, t: usize, v: SC::EF) {
        let tv = &self.trace_views[t];
        let idx = tv.slice.row_idx >> (self.l_skip + self.n_lift(t));
        self.tails[tv.com_idx][tv.slice.col_idx].push((idx, v));
    }

    fn sort_tails(&mut self) {
        for tails in &mut self.tails {
            for tail in tails {
                tail.sort_unstable_by_key(|e| e.0);
                debug_assert!(tail.windows(2).all(|w| w[0].0 < w[1].0));
            }
        }
    }

    /// The `G` vectors of the groups with `n_lift >= 1`.
    fn compute_g(&mut self) {
        let l_skip = self.l_skip;
        let fold = self.fold.as_ref().expect("fold weights are set");
        let mut done = vec![false; self.trace_views.len()];
        for (com, gpu) in self.gpu.iter().enumerate() {
            let Some(gpu) = gpu else { continue };
            // One sub per group with traces on this commit.
            let pieces: Vec<(usize, Vec<usize>, Vec<StackedTrace<SC::EF>>)> = self
                .groups
                .iter()
                .enumerate()
                .filter(|(_, g)| g.n_lift >= 1)
                .filter_map(|(gi, g)| {
                    let ts = g
                        .traces
                        .iter()
                        .copied()
                        .filter(|&t| self.trace_views[t].com_idx == com)
                        .collect_vec();
                    (!ts.is_empty()).then(|| {
                        let st = ts.iter().map(|&t| self.stacked_trace(t)).collect_vec();
                        (gi, ts, st)
                    })
                })
                .collect();
            let subs = pieces
                .iter()
                .map(|(gi, _, st)| StackedSub {
                    log_blocks: self.groups[*gi].n_lift,
                    weights: &[],
                    traces: st,
                })
                .collect_vec();
            let Some(res) = gpu.group_sums(&subs, &fold.cz) else {
                continue;
            };
            drop(subs);
            for ((gi, ts, _), [g_eq, g_rot]) in pieces.into_iter().zip(res) {
                let blocks = 1usize << self.groups[gi].n_lift;
                if check_enabled() {
                    let cols = ts.iter().map(|&t| self.col_ref(t)).collect_vec();
                    let has_rot = cols.iter().any(|c| c.lambda_rot.is_some());
                    let mut cpu_eq = vec![SC::EF::ZERO; blocks];
                    let mut cpu_rot = vec![SC::EF::ZERO; blocks];
                    accumulate_g(l_skip, fold, &cols, &mut cpu_eq, Some(&mut cpu_rot));
                    assert!(
                        cpu_eq == g_eq && cpu_rot == g_rot,
                        "stacked_g_check: log_height {} differs (rotations: {has_rot})",
                        self.groups[gi].log_height
                    );
                }
                let g = &mut self.groups[gi];
                merge(&mut g.g_eq, g_eq);
                if g.has_rot {
                    merge(&mut g.g_rot, g_rot);
                }
                for t in ts {
                    done[t] = true;
                }
            }
        }
        for g in self.groups.iter_mut().filter(|g| g.n_lift >= 1) {
            let cols = g
                .traces
                .iter()
                .filter(|&&t| !done[t])
                .map(|&t| {
                    let tv = &self.trace_views[t];
                    let s = tv.slice;
                    let q = &self.stacked_per_commit[tv.com_idx].matrix;
                    ColRef {
                        col: &q.column(s.col_idx)[s.row_idx..s.row_idx + s.len(l_skip)],
                        lambda_eq: self.lambda_pows[tv.lambda_eq_idx],
                        lambda_rot: tv.lambda_rot_idx.map(|i| self.lambda_pows[i]),
                    }
                })
                .collect_vec();
            let blocks = 1usize << g.n_lift;
            if g.g_eq.is_empty() {
                g.g_eq = vec![SC::EF::ZERO; blocks];
                if g.has_rot {
                    g.g_rot = vec![SC::EF::ZERO; blocks];
                }
            }
            if !cols.is_empty() {
                let rot = g.has_rot.then_some(g.g_rot.as_mut_slice());
                accumulate_g(l_skip, fold, &cols, &mut g.g_eq, rot);
            }
        }
    }

    /// The values of the traces of group `gi` at `w` (the weights of its blocks), in the order of
    /// `groups[gi].traces`.
    fn group_values(&self, gi: usize, w: &[SC::EF]) -> Vec<SC::EF> {
        let g = &self.groups[gi];
        let fold = self.fold.as_ref().expect("fold weights are set");
        let mut values: Vec<Option<SC::EF>> = vec![None; g.traces.len()];
        for (com, gpu) in self.gpu.iter().enumerate() {
            let Some(gpu) = gpu else { continue };
            let at = (0..g.traces.len())
                .filter(|&i| self.trace_views[g.traces[i]].com_idx == com)
                .collect_vec();
            if at.is_empty() {
                continue;
            }
            let st = at
                .iter()
                .map(|&i| self.stacked_trace(g.traces[i]))
                .collect_vec();
            let sub = StackedSub {
                log_blocks: g.n_lift,
                weights: w,
                traces: &st,
            };
            let Some(res) = gpu.trace_values(&[sub], &fold.cz) else {
                continue;
            };
            if check_enabled() {
                let cols = at.iter().map(|&i| self.column(g.traces[i])).collect_vec();
                let cpu = trace_values_cpu(self.l_skip, &fold.cz, &cols, w);
                assert!(
                    cpu == res[0],
                    "stacked_vt_check: log_height {} differs",
                    g.log_height
                );
            }
            for (&i, &v) in at.iter().zip(&res[0]) {
                values[i] = Some(v);
            }
        }
        let rest = (0..g.traces.len())
            .filter(|&i| values[i].is_none())
            .collect_vec();
        if !rest.is_empty() {
            let cols = rest.iter().map(|&i| self.column(g.traces[i])).collect_vec();
            let cpu = trace_values_cpu(self.l_skip, &fold.cz, &cols, w);
            for (&i, v) in rest.iter().zip(cpu) {
                values[i] = Some(v);
            }
        }
        values.into_iter().map(Option::unwrap).collect()
    }
}

impl<'a, SC: StarkProtocolConfig> StackedReductionProver<'a, CpuBackend<SC>, CpuDevice<SC>>
    for StackedReductionCpuNew<'a, SC>
where
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
    CpuBackend<SC>: ProverBackend<
        Val = SC::F,
        Challenge = SC::EF,
        PcsData = CpuStackedPcsData<SC::F, SC::Digest>,
    >,
{
    fn new(
        device: &CpuDevice<SC>,
        stacked_per_commit: Vec<&'a CpuStackedPcsData<SC::F, SC::Digest>>,
        need_rot_per_commit: Vec<Vec<bool>>,
        r: &[SC::EF],
        lambda: SC::EF,
    ) -> Self {
        let l_skip = device.params().l_skip;
        let omega_skip = SC::F::two_adic_generator(l_skip);

        let mut trace_views = Vec::new();
        let mut lambda_idx = 0usize;
        for (com_idx, d) in stacked_per_commit.iter().enumerate() {
            let need_rot_for_commit = &need_rot_per_commit[com_idx];
            debug_assert_eq!(need_rot_for_commit.len(), d.layout.mat_starts.len());
            for &(mat_idx, _col_idx, slice) in &d.layout.sorted_cols {
                let lambda_eq_idx = lambda_idx;
                lambda_idx += 1;
                let lambda_rot_idx = if need_rot_for_commit[mat_idx] {
                    Some(lambda_idx)
                } else {
                    None
                };
                lambda_idx += 1;
                trace_views.push(TraceViewMeta {
                    com_idx,
                    slice,
                    lambda_eq_idx,
                    lambda_rot_idx,
                });
            }
        }
        let lambda_pows = lambda.powers().take(lambda_idx).collect_vec();

        let mut n_lifts = trace_views
            .iter()
            .map(|tv| tv.slice.log_height().saturating_sub(l_skip))
            .collect_vec();
        n_lifts.sort_unstable();
        n_lifts.dedup();
        let mut tables: HashMap<usize, Vec<SC::EF>> = n_lifts
            .iter()
            .copied()
            .zip(eq_tables(&r[1..], &n_lifts))
            .collect();
        let mut ht_diff_idxs = Vec::new();
        let mut groups: Vec<Group<SC::EF>> = Vec::new();
        let mut group_of: HashMap<usize, usize> = HashMap::new();
        let mut last_height = 0;
        for (i, tv) in trace_views.iter().enumerate() {
            let log_height = tv.slice.log_height();
            let n_lift = log_height.saturating_sub(l_skip);
            if i == 0 || log_height != last_height {
                ht_diff_idxs.push(i);
                last_height = log_height;
            }
            let gi = *group_of.entry(log_height).or_insert_with(|| {
                groups.push(Group {
                    log_height,
                    n_lift,
                    traces: Vec::new(),
                    has_rot: false,
                    // Heights below `l_skip` share the table of one block.
                    eq: tables.remove(&n_lift).unwrap_or_else(|| {
                        debug_assert_eq!(n_lift, 0);
                        vec![SC::EF::ONE]
                    }),
                    k_rot: Vec::new(),
                    g_eq: Vec::new(),
                    g_rot: Vec::new(),
                });
                groups.len() - 1
            });
            groups[gi].traces.push(i);
            groups[gi].has_rot |= tv.lambda_rot_idx.is_some();
        }
        ht_diff_idxs.push(trace_views.len());

        let eq_const = eval_eq_uni_at_one(l_skip, r[0] * omega_skip);
        let gpu = stacked_per_commit
            .iter()
            .copied()
            .map(|d| StackedGpu::new(&d.matrix.values, d.matrix.height(), l_skip))
            .collect();
        let tails = stacked_per_commit
            .iter()
            .map(|d| vec![Vec::new(); d.matrix.width()])
            .collect();
        let w_eq = trace_views
            .iter()
            .map(|tv| lambda_pows[tv.lambda_eq_idx])
            .collect();
        let w_rot = trace_views
            .iter()
            .map(|tv| tv.lambda_rot_idx.map_or(SC::EF::ZERO, |i| lambda_pows[i]))
            .collect();

        Self {
            l_skip,
            omega_skip,
            r_0: r[0],
            lambda_pows,
            eq_const,
            stacked_per_commit,
            gpu,
            trace_views,
            ht_diff_idxs,
            groups,
            fold: None,
            scratch: Vec::new(),
            eq_u: vec![SC::EF::ONE],
            tails,
            w_eq,
            w_rot,
        }
    }

    fn batch_sumcheck_uni_round0_poly(&mut self) -> UnivariatePoly<SC::EF> {
        let _span = tracing::info_span!("stacked_round0").entered();
        let l_skip = self.l_skip;
        let omega_skip = self.omega_skip;
        let r_0 = self.r_0;
        let eq_const = self.eq_const;
        let n_skip = 1usize << l_skip;
        let d = 2usize;
        let d_n = d << l_skip;
        let s_0_deg = sumcheck_round0_deg(l_skip, d);
        let g = SC::F::GENERATOR;
        let coset_shifts: Vec<SC::F> = g.powers().skip(1).take(d).collect_vec();

        let windows: Vec<Range<usize>> = self.ht_diff_idxs.windows(2).map(|w| w[0]..w[1]).collect();
        // The window sums the GPU made, and the traces they cover.
        let mut gpu_sums: Vec<Option<[Vec<SC::EF>; 3]>> = vec![None; windows.len()];
        let mut on_gpu = vec![false; self.trace_views.len()];
        for (com, gpu) in self.gpu.iter().enumerate() {
            let Some(gpu) = gpu else { continue };
            let pieces: Vec<(usize, Vec<usize>, Vec<StackedTrace<SC::EF>>)> = windows
                .iter()
                .enumerate()
                .filter_map(|(w, range)| {
                    let ts = range
                        .clone()
                        .filter(|&t| self.trace_views[t].com_idx == com)
                        .collect_vec();
                    (!ts.is_empty()).then(|| {
                        let st = ts.iter().map(|&t| self.stacked_trace(t)).collect_vec();
                        (w, ts, st)
                    })
                })
                .collect();
            let subs = pieces
                .iter()
                .map(|(w, _, st)| {
                    let group = &self.groups
                        [self.group_idx(self.trace_views[windows[*w].start].slice.log_height())];
                    StackedSub {
                        log_blocks: group.n_lift,
                        weights: group.eq.as_slice(),
                        traces: st,
                    }
                })
                .collect_vec();
            let Some(res) = gpu.round0(&subs) else {
                continue;
            };
            drop(subs);
            for ((w, ts, _), sums) in pieces.into_iter().zip(res) {
                if check_enabled() {
                    let group = &self.groups
                        [self.group_idx(self.trace_views[windows[w].start].slice.log_height())];
                    let cols = ts.iter().map(|&t| self.column(t)).collect_vec();
                    let lam_eq = ts
                        .iter()
                        .map(|&t| self.lambda_pows[self.trace_views[t].lambda_eq_idx])
                        .collect_vec();
                    let lam_rot = ts
                        .iter()
                        .map(|&t| {
                            self.trace_views[t]
                                .lambda_rot_idx
                                .map(|i| self.lambda_pows[i])
                        })
                        .collect_vec();
                    let cpu =
                        stacked_round0::window_sums(l_skip, &cols, &group.eq, &lam_eq, &lam_rot);
                    assert!(
                        cpu == sums,
                        "stacked_r0_check: window at trace {} differs",
                        windows[w].start
                    );
                }
                for t in ts {
                    on_gpu[t] = true;
                }
                match &mut gpu_sums[w] {
                    Some(acc) => {
                        for (a, s) in acc.iter_mut().zip(sums) {
                            for (a, s) in a.iter_mut().zip(s) {
                                *a += s;
                            }
                        }
                    }
                    slot => *slot = Some(sums),
                }
            }
        }

        let this = &*self;
        let (gpu_sums, on_gpu) = (&gpu_sums, &on_gpu);
        let s_0_polys: Vec<[UnivariatePoly<SC::EF>; 2]> = windows
            .par_iter()
            .enumerate()
            .map(|(w, range)| {
                let t_window = &this.trace_views[range.clone()];
                let log_height = t_window[0].slice.log_height();
                let n = log_height as isize - l_skip as isize;
                let n_lift = n.max(0) as usize;
                let eq_rs = this.groups[this.group_idx(log_height)].eq.as_slice();
                debug_assert_eq!(eq_rs.len(), 1 << n_lift);

                // Precompute z-dependent scalars (d_n values, independent of x)
                let omega_pows: Vec<SC::F> = omega_skip.powers().take(n_skip).collect();
                let (l, omega_l, r_uni) = if n.is_negative() {
                    (
                        l_skip.wrapping_add_signed(n),
                        omega_skip.exp_power_of_2(-n as usize),
                        r_0.exp_power_of_2(-n as usize),
                    )
                } else {
                    (l_skip, omega_skip, r_0)
                };
                // pre_z[rm_idx] = (pre_eq, pre_rot, pre_1) where rm_idx = z_idx * d + c_idx
                let mut pre_z = Vec::with_capacity(d_n);
                for z_idx in 0..n_skip {
                    for &shift in &coset_shifts {
                        let z_val: SC::F = shift * omega_pows[z_idx];
                        let ind = eval_in_uni(l_skip, n, z_val);
                        let eq_r0: SC::EF = eval_eq_uni(l, z_val.into(), r_uni);
                        let eq_r0_rot: SC::EF = eval_eq_uni(l, z_val.into(), r_uni * omega_l);
                        let eq_1: SC::F = eval_eq_uni_at_one(l_skip, z_val);
                        pre_z.push((eq_r0 * ind, eq_r0_rot * ind, eq_const * eq_1 * ind));
                    }
                }

                let lambda_eq_of = |t: usize| this.lambda_pows[this.trace_views[t].lambda_eq_idx];
                let lambda_rot_of = |t: usize| {
                    this.trace_views[t]
                        .lambda_rot_idx
                        .map(|i| this.lambda_pows[i])
                };
                let cpu_ts = range.clone().filter(|&t| !on_gpu[t]).collect_vec();
                let mut sums = match &gpu_sums[w] {
                    Some(sums) => sums.clone(),
                    None => std::array::from_fn(|_| vec![SC::EF::ZERO; n_skip]),
                };
                if !cpu_ts.is_empty() {
                    let cols = cpu_ts.iter().map(|&t| this.column(t)).collect_vec();
                    let lam_eq = cpu_ts.iter().map(|&t| lambda_eq_of(t)).collect_vec();
                    let lam_rot = cpu_ts.iter().map(|&t| lambda_rot_of(t)).collect_vec();
                    let cpu = stacked_round0::window_sums(l_skip, &cols, eq_rs, &lam_eq, &lam_rot);
                    for (a, c) in sums.iter_mut().zip(cpu) {
                        for (a, c) in a.iter_mut().zip(c) {
                            *a += c;
                        }
                    }
                }
                let has_rot = range.clone().any(|t| lambda_rot_of(t).is_some());
                let evals =
                    stacked_round0::window_finish(l_skip, &sums, has_rot, &pre_z, &coset_shifts);
                if check_enabled() {
                    let cols = range.clone().map(|t| this.column(t)).collect_vec();
                    let lam_eq = range.clone().map(lambda_eq_of).collect_vec();
                    let lam_rot = range.clone().map(lambda_rot_of).collect_vec();
                    let reference = stacked_round0::window_evals_reference(
                        l_skip,
                        &cols,
                        eq_rs,
                        &lam_eq,
                        &lam_rot,
                        &pre_z,
                        &coset_shifts,
                    );
                    assert!(
                        evals == reference,
                        "stacked_round0_check: log_height {log_height} differs"
                    );
                }

                // Convert accumulated coset evaluations to polynomial coefficients
                std::array::from_fn(|wd| {
                    let values: Vec<SC::EF> = evals.iter().map(|v| v[wd]).collect();
                    UnivariatePoly::from_geometric_cosets_evals_idft(
                        RowMajorMatrix::new(values, d),
                        g,
                        g,
                    )
                })
            })
            .collect();

        let s_0_coeffs = (0..=s_0_deg)
            .map(|i| {
                s_0_polys
                    .iter()
                    .flat_map(|ps| ps.iter())
                    .map(|p| p.coeffs().get(i).copied().unwrap_or(SC::EF::ZERO))
                    .sum::<SC::EF>()
            })
            .collect_vec();
        UnivariatePoly::new(s_0_coeffs)
    }

    fn fold_ple_evals(&mut self, u_0: SC::EF) {
        let _span = tracing::info_span!("stacked_fold_ple").entered();
        let l_skip = self.l_skip;
        let r_0 = self.r_0;
        let omega_skip = self.omega_skip;
        self.fold = Some(BlockFold::new(
            l_skip,
            fold_weights::<SC::F, SC::EF>(l_skip, u_0),
        ));
        // fold PLEs into MLEs for \eq and \kappa_\rot, using u_0
        let eq_uni_u0r0 = eval_eq_uni(l_skip, u_0, r_0);
        let eq_uni_u0r0_rot = eval_eq_uni(l_skip, u_0, r_0 * omega_skip);
        let eq_uni_u01 = eval_eq_uni_at_one(l_skip, u_0);
        let eq_const = self.eq_const;
        for group in &mut self.groups {
            let n = group.log_height as isize - l_skip as isize;
            let n_lift = group.n_lift;
            debug_assert_eq!(group.eq.len(), 1 << n_lift);
            let ind = eval_in_uni(l_skip, n, u_0);
            let (eq_uni, eq_uni_rot) = if n.is_negative() {
                let omega = omega_skip.exp_power_of_2(-n as usize);
                let r = r_0.exp_power_of_2(-n as usize);
                let l = l_skip.wrapping_add_signed(n);
                (eval_eq_uni(l, u_0, r), eval_eq_uni(l, u_0, r * omega))
            } else {
                (eq_uni_u0r0, eq_uni_u0r0_rot)
            };
            // folded \kappa_\rot evals
            let eq = &group.eq;
            let mut k_rot = vec![SC::EF::ZERO; 1 << n_lift];
            fill(&mut k_rot, |x| {
                let eq_cube = eq[x];
                let k_rot_cube = eq[rot_prev(x, n_lift)];
                ind * (eq_uni_rot * eq_cube + eq_const * eq_uni_u01 * (k_rot_cube - eq_cube))
            });
            group.k_rot = k_rot;
            // update \eq with the univariate factor:
            let scale = ind * eq_uni;
            if group.eq.len() < PAR_PAIRS {
                group.eq.iter_mut().for_each(|v| *v *= scale);
            } else {
                group
                    .eq
                    .par_chunks_mut(CHUNK)
                    .for_each(|c| c.iter_mut().for_each(|v| *v *= scale));
            }
        }

        self.compute_g();

        // Traces of at most one block are scalars from the start.
        let scalars = (0..self.trace_views.len())
            .filter(|&t| self.n_lift(t) == 0)
            .map(|t| {
                let fold = self.fold.as_ref().expect("fold weights are set");
                (t, fold.fold(self.column(t)))
            })
            .collect_vec();
        for (t, v) in scalars {
            self.set_scalar(t, v);
        }
        self.sort_tails();
    }

    fn batch_sumcheck_poly_eval(&mut self, round: usize, _u_prev: SC::EF) -> [SC::EF; 2] {
        let _span = tracing::info_span!("stacked_round_eval").entered();
        let l_skip = self.l_skip;
        let mut total = [SC::EF::ZERO; 2];
        for g in &self.groups {
            if g.n_lift >= round {
                debug_assert_eq!(g.eq.len(), 1 << (g.n_lift - round + 1));
                let s = group_round_evals(&g.eq, &g.k_rot, &g.g_eq, &g.g_rot);
                total[0] += s[0];
                total[1] += s[1];
                continue;
            }
            // Every trace of the group is a scalar. With the pair `(q0, q1)` of its column at
            // this level and `b` the bit of its block, its terms at X = 1, 2 are
            // `w * q(X) * eq_mle(X, b)` with `q(X) = q0 + (q1 - q0) X`.
            let (mut acc_eq, mut acc_rot) = ([SC::EF::ZERO; 2], [SC::EF::ZERO; 2]);
            for &t in &g.traces {
                let tv = &self.trace_views[t];
                let s = tv.slice;
                let tail = &self.tails[tv.com_idx][s.col_idx];
                let pair = s.row_idx >> (l_skip + round);
                let q0 = tail_get(tail, 2 * pair);
                let q1 = tail_get(tail, 2 * pair + 1);
                let q2 = q1.double() - q0;
                let terms = if (s.row_idx >> (l_skip + round - 1)) & 1 == 1 {
                    [q1, q2.double()]
                } else {
                    [SC::EF::ZERO, -q2]
                };
                for (i, term) in terms.into_iter().enumerate() {
                    acc_eq[i] += self.w_eq[t] * term;
                    if tv.lambda_rot_idx.is_some() {
                        acc_rot[i] += self.w_rot[t] * term;
                    }
                }
            }
            let eq0 = g.eq[0];
            let k_rot0 = g.k_rot[0];
            for i in 0..2 {
                total[i] += eq0 * acc_eq[i] + k_rot0 * acc_rot[i];
            }
        }
        total
    }

    fn fold_mle_evals(&mut self, round: usize, u_round: SC::EF) {
        let _span = tracing::info_span!("stacked_fold_mle").entered();
        let l_skip = self.l_skip;
        if self.groups.iter().any(|g| g.n_lift >= round) {
            eq_extend(&mut self.eq_u, u_round);
        }
        for tails in &mut self.tails {
            for tail in tails {
                tail_fold(tail, u_round);
            }
        }
        for g in &mut self.groups {
            if g.n_lift >= round {
                fold_vec(&mut g.eq, u_round, &mut self.scratch);
                fold_vec(&mut g.k_rot, u_round, &mut self.scratch);
                fold_vec(&mut g.g_eq, u_round, &mut self.scratch);
                fold_vec(&mut g.g_rot, u_round, &mut self.scratch);
            }
        }
        let one_minus = SC::EF::ONE - u_round;
        for (t, tv) in self.trace_views.iter().enumerate() {
            let s = tv.slice;
            if round > s.log_height().saturating_sub(l_skip) {
                // eq(u_round, b) for the bit of the trace's block
                let f = if (s.row_idx >> (l_skip + round - 1)) & 1 == 1 {
                    u_round
                } else {
                    one_minus
                };
                self.w_eq[t] *= f;
                if tv.lambda_rot_idx.is_some() {
                    self.w_rot[t] *= f;
                }
            }
        }
        // The groups that just became scalars, at level `round`.
        for gi in 0..self.groups.len() {
            if self.groups[gi].n_lift != round {
                continue;
            }
            let _span = tracing::info_span!("stacked_trace_values", round).entered();
            let values = self.group_values(gi, &self.eq_u);
            let traces = std::mem::take(&mut self.groups[gi].traces);
            for (&t, v) in traces.iter().zip(values) {
                self.set_scalar(t, v);
            }
            let g = &mut self.groups[gi];
            g.traces = traces;
            g.g_eq = Vec::new();
            g.g_rot = Vec::new();
        }
        self.sort_tails();
    }

    fn into_stacked_openings(self) -> Vec<Vec<SC::EF>> {
        self.tails
            .into_iter()
            .map(|tails| {
                tails
                    .into_iter()
                    .map(|tail| {
                        debug_assert!(tail.len() <= 1 && tail.iter().all(|e| e.0 == 0));
                        tail_get(&tail, 0)
                    })
                    .collect()
            })
            .collect()
    }
}
