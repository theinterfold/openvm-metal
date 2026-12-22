//! openvm-metal: one pass for the zerocheck and LogUp sums of the batch-constraint sumcheck.
//!
//! **Round 0.** For block `x` and coset `c` the original code takes every column's `L = 2^l_skip`
//! rows, interpolates them and evaluates on the coset `g^(c+1) D` (twice for a rotated column),
//! then walks the DAG at each coset point: once packed for the zerocheck (`d - 1` cosets) and once
//! per interaction expression tree for LogUp (`d` cosets). Here `W` blocks share the packed lanes:
//!
//! * each used column is interpolated once (DIF, then per coset a twist and a DIT);
//! * the rotated column comes from the same values: with `P` the block's interpolant, `R(Z) =
//!   P(omega Z) + delta * l_last(Z)`, where `delta = row((x+1) L mod h) - row(x L mod h)` and
//!   `l_last` is the Lagrange polynomial of `omega^(L-1)` (zero for lifted traces);
//! * one tape ([`super::program`]) evaluates the DAG once per point for all three sums;
//! * LogUp needs only `k = max(deg, 1)` cosets: its sum is a polynomial of degree `< k L` (every
//!   input has degree `< L`), so `k L` points interpolate it exactly; the coefficients are padded
//!   back to `d L`.
//!
//! **MLE rounds.** For `y` and `X = 1..=d` the original code builds every column's row
//! `row0 + X (row1 - row0)` and walks the DAG and the interaction trees. Here `W` values of `y`
//! share the lanes of `EF::ExtensionPacking`, the inputs step by `row1 - row0`, and one tape
//! gives all three sums.
//!
//! Field arithmetic is exact, so both return the original values; `OPENVM_METAL_CHECK=1`
//! compares them with the original code.

use std::{
    iter::zip,
    sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed},
};

use itertools::Itertools;
use openvm_stark_backend::{
    air_builders::symbolic::SymbolicConstraintsDag,
    poly_common::UnivariatePoly,
    prover::metal::{GpuInput, GpuProgram, Round0Fill, Round0Program, Round0Tape},
};
use p3_field::{
    BasedVectorSpace, ExtensionField, Field, PackedFieldExtension, PackedValue,
    PrimeCharacteristicRing, TwoAdicField,
};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use p3_util::reverse_bits_len;

use super::{
    program::{Input, Program, Tape, DEN, NUM, PAD, TAPE_BOTH, TAPE_LOGUP, TAPE_ZC, ZC},
    EfMat, Sels,
};

static ROUND0_FUSED: AtomicU64 = AtomicU64::new(0);
static ROUND0_REFERENCE: AtomicU64 = AtomicU64::new(0);
static MLE_FUSED: AtomicU64 = AtomicU64::new(0);
static MLE_REFERENCE: AtomicU64 = AtomicU64::new(0);
static REFERENCE_ONLY: AtomicBool = AtomicBool::new(false);

/// Traces per path since the process started.
#[doc(hidden)]
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FusedStats {
    /// Round-0 traces done by the fused pass.
    pub round0_fused: u64,
    /// Round-0 traces done by the original code (a shape the fused pass refuses).
    pub round0_reference: u64,
    /// MLE-round evaluations (trace and round) done by the fused pass.
    pub mle_fused: u64,
    /// MLE-round evaluations done by the original code.
    pub mle_reference: u64,
}

#[doc(hidden)]
pub fn fused_stats() -> FusedStats {
    FusedStats {
        round0_fused: ROUND0_FUSED.load(Relaxed),
        round0_reference: ROUND0_REFERENCE.load(Relaxed),
        mle_fused: MLE_FUSED.load(Relaxed),
        mle_reference: MLE_REFERENCE.load(Relaxed),
    }
}

/// Makes every trace of later proofs use the original code. A deliberate, supported fallback
/// (for timing comparisons and as an escape hatch): both paths give the same values.
#[doc(hidden)]
pub fn set_reference_only(on: bool) {
    REFERENCE_ONLY.store(on, Relaxed);
}

pub(crate) fn reference_only() -> bool {
    REFERENCE_ONLY.load(Relaxed)
}

pub(crate) fn count_round0(fused: bool) {
    if fused {
        &ROUND0_FUSED
    } else {
        &ROUND0_REFERENCE
    }
    .fetch_add(1, Relaxed);
}

pub(crate) fn count_mle(fused: bool) {
    if fused { &MLE_FUSED } else { &MLE_REFERENCE }.fetch_add(1, Relaxed);
}

/// Whether the fused pass accepts this DAG (for tests of the refused shapes).
#[doc(hidden)]
pub fn compiles<F: Field>(
    dag: &SymbolicConstraintsDag<F>,
    public_values: &[F],
    widths: &[usize],
    has_preprocessed: bool,
    needs_next: bool,
) -> bool {
    super::program::compile(dag, public_values, widths, has_preprocessed, needs_next).is_some()
}

// ============================================================================
// Row-wise transforms of length L over `[z][t]` buffers
// ============================================================================

/// Interpolation on `D = <omega>` and evaluation on the cosets `g^(c+1) D`, applied to the rows
/// of a `[z][t]` buffer (row `z`, `width` values each).
pub(crate) struct CosetMap<F> {
    log_l: usize,
    /// DIF twiddles per layer (powers of `omega^-1`).
    dif_tw: Vec<Vec<F>>,
    /// DIT twiddles per layer (powers of `omega`).
    dit_tw: Vec<Vec<F>>,
    /// Per coset: `L^-1 * s_c^rev(p)` for bit-reversed position `p`.
    twist: Vec<Vec<F>>,
    /// Per coset: `l_last(s_c omega^z)`.
    pub last: Vec<Vec<F>>,
}

impl<F: TwoAdicField> CosetMap<F> {
    pub(crate) fn new(log_l: usize, num_cosets: usize) -> Self {
        let l = 1usize << log_l;
        let omega = F::two_adic_generator(log_l);
        let omega_inv = omega.inverse();
        let dif_tw = (0..log_l)
            .map(|layer| {
                let half = l >> (layer + 1);
                omega_inv
                    .exp_power_of_2(layer)
                    .powers()
                    .take(half)
                    .collect()
            })
            .collect();
        let dit_tw = (0..log_l)
            .map(|layer| {
                let half = 1usize << layer;
                omega
                    .exp_power_of_2(log_l - 1 - layer)
                    .powers()
                    .take(half)
                    .collect()
            })
            .collect();
        let l_inv = F::from_usize(l).inverse();
        let twist = F::GENERATOR
            .powers()
            .skip(1)
            .take(num_cosets)
            .map(|s| {
                let pows = s.powers().take(l).collect_vec();
                (0..l)
                    .map(|p| l_inv * pows[reverse_bits_len(p, log_l)])
                    .collect()
            })
            .collect();
        let mut map = Self {
            log_l,
            dif_tw,
            dit_tw,
            twist,
            last: vec![],
        };
        let mut e_last = vec![F::ZERO; l];
        e_last[l - 1] = F::ONE;
        map.last = map.coset_evals(&e_last, 1);
        map
    }

    pub(crate) fn num_cosets(&self) -> usize {
        self.twist.len()
    }

    /// Natural order in, bit-reversed `L * coefficients` out.
    pub(crate) fn dif_rows<P: p3_field::Algebra<F> + Copy>(&self, buf: &mut [P], width: usize) {
        let l = 1usize << self.log_l;
        debug_assert_eq!(buf.len(), l * width);
        let mut block = l;
        for tw in &self.dif_tw {
            let half = block >> 1;
            for start in (0..l).step_by(block) {
                for (j, &w) in tw.iter().enumerate() {
                    let (lo, hi) = buf.split_at_mut((start + j + half) * width);
                    let a = &mut lo[(start + j) * width..(start + j + 1) * width];
                    let b = &mut hi[..width];
                    if j == 0 {
                        for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                            let (u, v) = (*x, *y);
                            *x = u + v;
                            *y = u - v;
                        }
                    } else {
                        for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                            let (u, v) = (*x, *y);
                            *x = u + v;
                            *y = (u - v) * w;
                        }
                    }
                }
            }
            block = half;
        }
    }

    /// `dst` = the coset-`c` values of the interpolant, from the [`Self::dif_rows`] output `src`.
    pub(crate) fn coset_rows<P: p3_field::Algebra<F> + Copy>(
        &self,
        c: usize,
        src: &[P],
        dst: &mut [P],
        width: usize,
    ) {
        let l = 1usize << self.log_l;
        debug_assert_eq!(src.len(), l * width);
        debug_assert_eq!(dst.len(), l * width);
        for (p, (d_row, s_row)) in dst
            .chunks_exact_mut(width)
            .zip(src.chunks_exact(width))
            .enumerate()
        {
            let w = self.twist[c][p];
            for (d, &s) in d_row.iter_mut().zip(s_row) {
                *d = s * w;
            }
        }
        let mut half = 1usize;
        for tw in &self.dit_tw {
            let block = half << 1;
            for start in (0..l).step_by(block) {
                for (j, &w) in tw.iter().enumerate() {
                    let (lo, hi) = dst.split_at_mut((start + j + half) * width);
                    let a = &mut lo[(start + j) * width..(start + j + 1) * width];
                    let b = &mut hi[..width];
                    if j == 0 {
                        for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                            let (u, v) = (*x, *y);
                            *x = u + v;
                            *y = u - v;
                        }
                    } else {
                        for (x, y) in a.iter_mut().zip(b.iter_mut()) {
                            let (u, v) = (*x, *y * w);
                            *x = u + v;
                            *y = u - v;
                        }
                    }
                }
            }
            half = block;
        }
    }

    /// Coset values `[c][z * width + t]` of the `[z][t]` values `vals`, for the first
    /// `num_cosets` cosets.
    pub(crate) fn coset_evals<P: p3_field::Algebra<F> + Copy>(
        &self,
        vals: &[P],
        width: usize,
    ) -> Vec<Vec<P>> {
        let mut src = vals.to_vec();
        self.dif_rows(&mut src, width);
        (0..self.num_cosets())
            .map(|c| {
                let mut dst = src.clone();
                self.coset_rows(c, &src, &mut dst, width);
                dst
            })
            .collect()
    }
}

/// The coset values of every column of `vals` (`[z][t]`, `L` rows) on the first `num_cosets`
/// cosets: `[c][z * width + t]`. For tests of the transform.
#[doc(hidden)]
pub fn coset_values<F: TwoAdicField>(
    log_l: usize,
    num_cosets: usize,
    vals: &[F],
    width: usize,
) -> Vec<Vec<F>> {
    CosetMap::new(log_l, num_cosets).coset_evals(vals, width)
}

/// Element-wise sum, for the parallel reduction.
#[cfg(feature = "parallel")]
fn add_packed<P: Copy + std::ops::AddAssign>(mut a: Vec<P>, b: Vec<P>) -> Vec<P> {
    for (x, y) in a.iter_mut().zip(b) {
        *x += y;
    }
    a
}

// ============================================================================
// Round 0
// ============================================================================

/// What fills an input register at a round-0 point.
#[derive(Clone, Copy)]
pub(crate) enum Fill {
    Local(u32),
    Rot(u32),
    Sel(u8),
}

/// How round 0 evaluates one trace: the cosets each sum needs, the distinct columns to transform
/// and what fills each input register.
pub(crate) struct Round0Plan {
    pub has_zc: bool,
    pub has_logup: bool,
    /// Cosets of the zerocheck sum and of the LogUp sums; `n_cosets` is the larger.
    pub n_zc: usize,
    pub n_lu: usize,
    pub n_cosets: usize,
    /// The tape of each coset: none when the coset needs neither sum.
    pub tape_of: Vec<Option<usize>>,
    /// Distinct `(part, column)` to transform.
    pub cols: Vec<(u32, u32)>,
    pub fills: Vec<Fill>,
    /// Indices into `cols` of the columns some input reads at the next row.
    pub rot_cols: Vec<u32>,
}

/// The plan for a trace with parts of `part_widths` columns and constraint degree `d`. `None`
/// for a shape this pass does not handle.
pub(crate) fn round0_plan<F: Field>(
    prog: &Program<F>,
    part_widths: &[usize],
    d: usize,
) -> Option<Round0Plan> {
    if d == 0 {
        return None;
    }
    let has_zc = prog.n_constraints > 0;
    let has_logup = !prog.buses.is_empty();
    let n_zc = d - 1;
    let n_lu = if has_logup {
        prog.deg_logup.max(1).min(d)
    } else {
        0
    };
    let n_cosets = n_zc.max(n_lu);
    // The tape of coset `c`: none when the coset needs neither sum (an AIR without constraints).
    let tape_of = (0..n_cosets)
        .map(|c| match (has_zc && c < n_zc, c < n_lu) {
            (true, true) => Some(TAPE_BOTH),
            (true, false) => Some(TAPE_ZC),
            (false, true) => Some(TAPE_LOGUP),
            (false, false) => None,
        })
        .collect_vec();
    if tape_of
        .iter()
        .any(|t| t.is_some_and(|t| prog.tapes[t].is_none()))
    {
        return None;
    }
    // Transformed columns and the register fills.
    let mut cols: Vec<(u32, u32)> = Vec::new();
    let mut fills = Vec::with_capacity(prog.inputs.len());
    let mut rot_cols: Vec<u32> = Vec::new();
    for input in &prog.inputs {
        let fill = match *input {
            Input::Sel(s) => Fill::Sel(s),
            Input::Col { part, col, rot } => {
                if part as usize >= part_widths.len() || col as usize >= part_widths[part as usize]
                {
                    return None;
                }
                let t = match cols.iter().position(|&pc| pc == (part, col)) {
                    Some(t) => t,
                    None => {
                        cols.push((part, col));
                        cols.len() - 1
                    }
                } as u32;
                if rot {
                    if !rot_cols.contains(&t) {
                        rot_cols.push(t);
                    }
                    Fill::Rot(t)
                } else {
                    Fill::Local(t)
                }
            }
        };
        fills.push(fill);
    }
    Some(Round0Plan {
        has_zc,
        has_logup,
        n_zc,
        n_lu,
        n_cosets,
        tape_of,
        cols,
        fills,
        rot_cols,
    })
}

/// Round-0 sums of one trace, before the zerocheck post-processing and the LogUp numerator's
/// normalization: `(q, numer, denom)` as the original `sumcheck_uni_round0_zerocheck_packed`
/// (`d - 1` cosets) and `sumcheck_uni_round0_batch` (`d` cosets) return them. `parts` are the
/// trace parts in [`Input::Col`] order, `eq_xi` has one weight per block and is a full eq table,
/// so its weights sum to 1. `None` for a shape this pass does not handle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn round0_trace<F, EF>(
    prog: &Program<F>,
    l_skip: usize,
    parts: &[&RowMajorMatrix<F>],
    eq_xi: &[EF],
    d: usize,
    lambda_pows: &[EF],
    eq_3bs: &[EF],
    beta_pows: &[EF],
) -> Option<(UnivariatePoly<EF>, [UnivariatePoly<EF>; 2])>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
{
    let n_blocks = eq_xi.len();
    if l_skip >= 16 || d == 0 || !n_blocks.is_power_of_two() || parts.iter().any(|m| m.width == 0) {
        return None;
    }
    let l = 1usize << l_skip;
    let h = parts.first()?.values.len() / parts[0].width;
    if !h.is_power_of_two()
        || parts
            .iter()
            .any(|m| h.checked_mul(m.width) != Some(m.values.len()))
        || n_blocks.checked_mul(l) != Some(h.max(l))
    {
        return None;
    }
    let part_widths = parts.iter().map(|m| m.width).collect_vec();
    let Round0Plan {
        has_zc: _,
        has_logup,
        n_zc,
        n_lu,
        n_cosets,
        tape_of,
        cols,
        fills,
        rot_cols,
    } = round0_plan(prog, &part_widths, d)?;
    let tape_of = |c: usize| tape_of[c];
    let lanes = <F::Packing as PackedValue>::WIDTH;
    let dim = <EF as BasedVectorSpace<F>>::DIMENSION;
    let width = cols.len();
    // The scratch buffers below hold `l * width` and `n_cosets * l * 3` values.
    l.checked_mul(width)?.checked_mul(n_cosets.max(3))?;
    let map = CosetMap::<F>::new(l_skip, n_cosets);

    // Selector values per block kind (first block, last block, any other) and coset.
    let sel_block = |x: usize| -> Vec<F> {
        (0..l)
            .flat_map(|z| {
                let row = (x * l + z) % h;
                [row == 0, row != h - 1, row == h - 1].map(F::from_bool)
            })
            .collect()
    };
    let kinds = [0, n_blocks - 1, 1.min(n_blocks - 1)];
    let sel_evals: Vec<Vec<Vec<F>>> = kinds
        .iter()
        .map(|&x| map.coset_evals(&sel_block(x), 3))
        .collect();
    let kind_of = |x: usize| {
        if x == 0 {
            0
        } else if x == n_blocks - 1 {
            1
        } else {
            2
        }
    };

    // Root weights, broadcast for `dot_product`: per tape and sum, `[group][k][lane]`.
    let slot_w = &prog.slot_weights(lambda_pows, eq_3bs, beta_pows);
    let consts = prog.const_terms(lambda_pows, eq_3bs, beta_pows);
    let packed_w: Vec<[Vec<F::Packing>; 3]> = prog
        .tapes
        .iter()
        .map(|tape| {
            std::array::from_fn(|kind| {
                let Some(tape) = tape else { return vec![] };
                tape.groups(kind)
                    .iter()
                    .flat_map(|group| {
                        (0..dim).flat_map(move |k| {
                            group.map(|slot| {
                                let w = if slot == PAD {
                                    F::ZERO
                                } else {
                                    slot_w[kind][slot as usize].as_basis_coefficients_slice()[k]
                                };
                                F::Packing::from(w)
                            })
                        })
                    })
                    .collect()
            })
        })
        .collect();
    let n_regs = prog
        .tapes
        .iter()
        .flatten()
        .map(|t| t.n_regs())
        .max()
        .unwrap_or(0);
    let n_in = prog.inputs.len();

    struct Scratch<PF, PE> {
        buf: Vec<PF>,
        evals: Vec<PF>,
        delta: Vec<PF>,
        regs: Vec<PF>,
        sums: Vec<PF>,
        /// `[c][z][kind]`
        acc: Vec<PE>,
    }
    let new_scratch = || Scratch::<F::Packing, EF::ExtensionPacking> {
        buf: vec![F::Packing::ZERO; l * width],
        evals: vec![F::Packing::ZERO; l * width],
        delta: vec![F::Packing::ZERO; width],
        regs: {
            let mut regs = vec![F::Packing::ZERO; n_regs.max(n_in + prog.consts.len())];
            for (r, &c) in regs[n_in..].iter_mut().zip(&prog.consts) {
                *r = F::Packing::from(c);
            }
            regs
        },
        sums: vec![F::Packing::ZERO; 3 * dim],
        acc: vec![EF::ExtensionPacking::ZERO; n_cosets * l * 3],
    };

    let n_groups = n_blocks.div_ceil(lanes);
    let process = |s: &mut Scratch<F::Packing, EF::ExtensionPacking>, g: usize| {
        let xs = (0..lanes).map(|i| g * lanes + i).collect_vec();
        let x_of = |lane: usize| if xs[lane] < n_blocks { xs[lane] } else { 0 };
        let eq_lanes = (0..lanes)
            .map(|i| {
                if xs[i] < n_blocks {
                    eq_xi[xs[i]]
                } else {
                    EF::ZERO
                }
            })
            .collect_vec();
        let eq = EF::ExtensionPacking::from_ext_slice(&eq_lanes);

        // Gather the block rows.
        for lane in 0..lanes {
            let x = x_of(lane);
            for z in 0..l {
                let row = (x * l + z) % h;
                let dst = &mut s.buf[z * width..(z + 1) * width];
                for (t, &(part, col)) in cols.iter().enumerate() {
                    let m = parts[part as usize];
                    dst[t].as_slice_mut()[lane] = m.values[row * m.width + col as usize];
                }
            }
            let (first, next) = ((x * l) % h, ((x + 1) * l) % h);
            for &t in &rot_cols {
                let (part, col) = cols[t as usize];
                let m = parts[part as usize];
                s.delta[t as usize].as_slice_mut()[lane] = m.values[next * m.width + col as usize]
                    - m.values[first * m.width + col as usize];
            }
        }
        map.dif_rows(&mut s.buf, width);

        for c in 0..n_cosets {
            let Some(tape_idx) = tape_of(c) else { continue };
            let tape: &Tape = prog.tapes[tape_idx].as_ref().unwrap();
            let w = &packed_w[tape_idx];
            let kinds: &[usize] = match tape_idx {
                TAPE_BOTH => &[ZC, NUM, DEN],
                TAPE_ZC => &[ZC],
                _ => &[NUM, DEN],
            };
            map.coset_rows(c, &s.buf, &mut s.evals, width);
            for z in 0..l {
                let zn = (z + 1) & (l - 1);
                let last = map.last[c][z];
                for (r, fill) in s.regs[..n_in].iter_mut().zip(&fills) {
                    *r = match *fill {
                        Fill::Local(t) => s.evals[z * width + t as usize],
                        Fill::Rot(t) => {
                            s.evals[zn * width + t as usize] + s.delta[t as usize] * last
                        }
                        Fill::Sel(k) => F::Packing::from_fn(|lane| {
                            sel_evals[kind_of(x_of(lane))][c][z * 3 + k as usize]
                        }),
                    };
                }
                s.sums.fill(F::Packing::ZERO);
                let sums = &mut s.sums;
                tape.run(&mut s.regs, |kind, group, v| {
                    let wg = &w[kind][group * dim * 4..(group + 1) * dim * 4];
                    for k in 0..dim {
                        let wk: &[F::Packing; 4] = wg[k * 4..k * 4 + 4].try_into().unwrap();
                        sums[kind * dim + k] += F::Packing::dot_product::<4>(&v, wk);
                    }
                });
                let acc = &mut s.acc[(c * l + z) * 3..(c * l + z) * 3 + 3];
                for &kind in kinds {
                    let sum = <EF::ExtensionPacking as BasedVectorSpace<F::Packing>>::from_basis_coefficients_fn(
                        |k| sums[kind * dim + k],
                    );
                    acc[kind] += sum * eq;
                }
            }
        }
    };

    cfg_if::cfg_if! {
        if #[cfg(feature = "parallel")] {
            let acc = (0..n_groups)
                .into_par_iter()
                .fold(new_scratch, |mut s, g| {
                    process(&mut s, g);
                    s
                })
                .map(|s| s.acc)
                .reduce(|| vec![EF::ExtensionPacking::ZERO; n_cosets * l * 3], add_packed);
        } else {
            let mut s = new_scratch();
            for g in 0..n_groups {
                process(&mut s, g);
            }
            let acc = s.acc;
        }
    }

    let lane_sum = |pe: &EF::ExtensionPacking| -> EF { (0..lanes).map(|i| pe.extract(i)).sum() };
    Some(round0_finish::<F, EF>(
        l_skip,
        d,
        n_zc,
        n_lu,
        has_logup,
        consts,
        |c, z, kind| lane_sum(&acc[(c * l + z) * 3 + kind]),
    ))
}

/// The round-0 polynomials from the sums over the blocks: `sum(c, z, kind)` is the sum of
/// `eq * tape sum` over the blocks at point `z` of coset `c` (before the constant terms `consts`,
/// which this adds: the `eq` weights sum to 1).
pub(crate) fn round0_finish<F, EF>(
    l_skip: usize,
    d: usize,
    n_zc: usize,
    n_lu: usize,
    has_logup: bool,
    consts: [EF; 3],
    sum: impl Fn(usize, usize, usize) -> EF,
) -> (UnivariatePoly<EF>, [UnivariatePoly<EF>; 2])
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
{
    let l = 1usize << l_skip;
    let g = F::GENERATOR;
    let q = if n_zc == 0 {
        UnivariatePoly::new(vec![])
    } else {
        let zinv = g
            .powers()
            .skip(1)
            .take(n_zc)
            .map(|s| (s.exp_power_of_2(l_skip) - F::ONE).inverse())
            .collect_vec();
        let vals = (0..l)
            .flat_map(|z| {
                let zinv = &zinv;
                let sum = &sum;
                (0..n_zc).map(move |c| (sum(c, z, ZC) + consts[ZC]) * zinv[c])
            })
            .collect_vec();
        UnivariatePoly::from_geometric_cosets_evals_idft(RowMajorMatrix::new(vals, n_zc), g, g)
    };
    let logup = if !has_logup {
        [UnivariatePoly::new(vec![]), UnivariatePoly::new(vec![])]
    } else {
        [NUM, DEN].map(|kind| {
            let vals = (0..l)
                .flat_map(|z| {
                    let sum = &sum;
                    (0..n_lu).map(move |c| sum(c, z, kind) + consts[kind])
                })
                .collect_vec();
            let mut coeffs = UnivariatePoly::from_geometric_cosets_evals_idft(
                RowMajorMatrix::new(vals, n_lu),
                g,
                g,
            )
            .into_coeffs();
            coeffs.resize(d * l, EF::ZERO);
            UnivariatePoly::new(coeffs)
        })
    };
    (q, logup)
}

/// The round-0 program of `prog` for the GPU kernel: the plan, the tapes with the proof's
/// weights, the constants and the transform tables, plus what the host adds back: the constant
/// terms and the numbers of cosets. `None` when [`round0_plan`] refuses the shape or the trace
/// is too wide for the kernel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn round0_gpu_program<F, EF>(
    prog: &Program<F>,
    l_skip: usize,
    part_widths: &[usize],
    h: usize,
    d: usize,
    lambda_pows: &[EF],
    eq_3bs: &[EF],
    beta_pows: &[EF],
) -> Option<(Round0Program<F, EF>, Round0Finish<EF>)>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
{
    let plan = round0_plan(prog, part_widths, d)?;
    if l_skip >= 16 || !h.is_power_of_two() {
        return None;
    }
    let l = 1usize << l_skip;
    let n_blocks = h.max(l) / l;
    let map = CosetMap::<F>::new(l_skip, plan.n_cosets);
    let slot_w = prog.slot_weights(lambda_pows, eq_3bs, beta_pows);
    let consts = prog.const_terms(lambda_pows, eq_3bs, beta_pows);
    let tapes: [Option<Round0Tape<EF>>; 3] = std::array::from_fn(|i| {
        let tape = prog.tapes[i].as_ref()?;
        Some(Round0Tape {
            ops: tape.gpu_ops(),
            n_regs: tape.n_regs().max(prog.inputs.len() + prog.consts.len()),
            weights: std::array::from_fn(|kind| {
                tape.groups(kind)
                    .iter()
                    .map(|group| {
                        group.map(|slot| {
                            if slot == PAD {
                                EF::ZERO
                            } else {
                                slot_w[kind][slot as usize]
                            }
                        })
                    })
                    .collect()
            }),
        })
    });
    // Selector values per block kind (first block, last block, any other) and coset.
    let sel_block = |x: usize| -> Vec<F> {
        (0..l)
            .flat_map(|z| {
                let row = (x * l + z) % h;
                [row == 0, row != h - 1, row == h - 1].map(F::from_bool)
            })
            .collect()
    };
    let kinds = [0, n_blocks - 1, 1.min(n_blocks - 1)];
    let sel: Vec<F> = kinds
        .iter()
        .flat_map(|&x| map.coset_evals(&sel_block(x), 3))
        .flatten()
        .collect();
    let program = Round0Program {
        l_skip,
        n_cosets: plan.n_cosets,
        cols: plan
            .cols
            .iter()
            .map(|&(part, col)| (part as usize, col as usize))
            .collect(),
        rot: (0..plan.cols.len())
            .map(|t| plan.rot_cols.contains(&(t as u32)))
            .collect(),
        fills: plan
            .fills
            .iter()
            .map(|f| match *f {
                Fill::Local(t) => Round0Fill::Local(t as usize),
                Fill::Rot(t) => Round0Fill::Rot(t as usize),
                Fill::Sel(s) => Round0Fill::Sel(s),
            })
            .collect(),
        consts: prog.consts.clone(),
        tapes,
        tape_of: plan.tape_of.clone(),
        dif_tw: map.dif_tw.iter().flatten().copied().collect(),
        dit_tw: map.dit_tw.iter().flatten().copied().collect(),
        twist: map.twist.iter().flatten().copied().collect(),
        last: map.last.iter().flatten().copied().collect(),
        sel,
    };
    Some((
        program,
        Round0Finish {
            n_zc: plan.n_zc,
            n_lu: plan.n_lu,
            has_logup: plan.has_logup,
            consts,
        },
    ))
}

/// What the host needs of a [`Round0Program`] to finish a trace's round 0.
pub(crate) struct Round0Finish<EF> {
    pub n_zc: usize,
    pub n_lu: usize,
    pub has_logup: bool,
    pub consts: [EF; 3],
}

// ============================================================================
// MLE rounds
// ============================================================================

/// How the MLE rounds evaluate one trace: its tape, the points `X = 1..=n_x` it evaluates (the
/// rest is extrapolated) and the source of each input register.
pub(crate) struct MlePlan<'p> {
    pub tape: Option<&'p Tape>,
    pub n_x: usize,
    /// Per input register: `(view, column)` of the folded views, or `(usize::MAX, selector)`.
    pub srcs: Vec<(usize, usize)>,
}

/// The plan for a trace whose folded views have `widths` columns, in `view_mats_rowmaj` order.
/// `None` for a shape the fused pass does not handle.
pub(crate) fn mle_plan<'p, F: Field>(
    prog: &'p Program<F>,
    needs_next: bool,
    widths: &[usize],
    sp_deg: usize,
) -> Option<MlePlan<'p>> {
    let has_zc = prog.n_constraints > 0;
    let has_logup = !prog.buses.is_empty();
    let tape_idx = match (has_zc, has_logup) {
        (true, true) => Some(TAPE_BOTH),
        (true, false) => Some(TAPE_ZC),
        (false, true) => Some(TAPE_LOGUP),
        (false, false) => None,
    };
    let tape = match tape_idx {
        Some(i) => Some(prog.tapes[i].as_ref()?),
        None => None,
    };
    // Each sum is a polynomial in X of degree at most the roots' degree (every input is linear
    // in X): evaluate `deg + 1` points and extrapolate the rest.
    let deg = match tape_idx {
        Some(TAPE_BOTH) => prog.deg_zc.max(prog.deg_logup),
        Some(TAPE_ZC) => prog.deg_zc,
        Some(_) => prog.deg_logup,
        None => 0,
    };
    let n_x = deg.saturating_add(1).min(sp_deg);
    let srcs = prog
        .inputs
        .iter()
        .map(|input| match *input {
            Input::Sel(s) => Some((usize::MAX, s as usize)),
            Input::Col { part, col, rot } => {
                let v = if needs_next {
                    2 * part as usize + usize::from(rot)
                } else if rot {
                    return None;
                } else {
                    part as usize
                };
                (v < widths.len() && (col as usize) < widths[v]).then_some((v, col as usize))
            }
        })
        .collect::<Option<Vec<_>>>()?;
    Some(MlePlan { tape, n_x, srcs })
}

/// The values at `X = 1..=sp_deg` of each sum, from `sum(x, kind)` at `X = x + 1` for
/// `x < n_x` (before the constant terms `consts`, which this adds): the missing points are
/// extrapolated.
pub(crate) fn mle_finish<F, EF>(
    n_x: usize,
    sp_deg: usize,
    consts: [EF; 3],
    sum: impl Fn(usize, usize) -> EF,
) -> [Vec<EF>; 3]
where
    F: Field,
    EF: ExtensionField<F>,
{
    let extrapolation = (n_x + 1..=sp_deg)
        .map(|x| lagrange_at::<F>(n_x, x))
        .collect_vec();
    std::array::from_fn(|kind| {
        let mut evals = (0..n_x).map(|x| sum(x, kind) + consts[kind]).collect_vec();
        for coeffs in &extrapolation {
            let v = zip(coeffs, &evals[..n_x]).map(|(&c, &e)| e * c).sum();
            evals.push(v);
        }
        evals
    })
}

/// The tape of `prog` for the GPU kernel with the proof's weights, the points it evaluates and
/// the constant terms the host adds. `None` when [`mle_plan`] refuses the shape or the trace
/// has no tape.
#[allow(clippy::too_many_arguments)]
pub(crate) fn gpu_program<F, EF>(
    prog: &Program<F>,
    needs_next: bool,
    widths: &[usize],
    sp_deg: usize,
    lambda_pows: &[EF],
    eq_3bs: &[EF],
    beta_pows: &[EF],
) -> Option<(GpuProgram<F, EF>, [EF; 3])>
where
    F: Field,
    EF: ExtensionField<F>,
{
    let MlePlan { tape, n_x, srcs } = mle_plan(prog, needs_next, widths, sp_deg)?;
    let tape = tape?;
    let slot_w = prog.slot_weights(lambda_pows, eq_3bs, beta_pows);
    let consts = prog.const_terms(lambda_pows, eq_3bs, beta_pows);
    let weights = std::array::from_fn(|kind| {
        tape.groups(kind)
            .iter()
            .map(|group| {
                group.map(|slot| {
                    if slot == PAD {
                        EF::ZERO
                    } else {
                        slot_w[kind][slot as usize]
                    }
                })
            })
            .collect()
    });
    let program = GpuProgram {
        ops: tape.gpu_ops(),
        n_regs: tape.n_regs().max(prog.inputs.len() + prog.consts.len()),
        inputs: srcs
            .iter()
            .map(|&(v, c)| {
                if v == usize::MAX {
                    GpuInput::Sel(c as u8)
                } else {
                    GpuInput::Col { view: v, col: c }
                }
            })
            .collect(),
        consts: prog.consts.clone(),
        weights,
        n_x,
    };
    Some((program, consts))
}

/// One MLE round of one trace with `num_y` points: the zerocheck, numerator and denominator
/// evaluations at `X = 1..=sp_deg` before the numerator's normalization, as the original
/// `sumcheck_round_poly_evals_rm` calls return them. `mats` are the folded trace views in
/// `view_mats_rowmaj` order, `sels` the folded selectors, `eq_xi` the level of a full eq table
/// (its `num_y` weights sum to 1). `None` for a shape this pass does not handle.
#[allow(clippy::too_many_arguments)]
pub(crate) fn mle_trace<F, EF>(
    prog: &Program<F>,
    mats: &[EfMat<'_, EF>],
    sels: &Sels<EF>,
    needs_next: bool,
    eq_xi: &[EF],
    num_y: usize,
    sp_deg: usize,
    lambda_pows: &[EF],
    eq_3bs: &[EF],
    beta_pows: &[EF],
) -> Option<[Vec<EF>; 3]>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
{
    let rows = num_y.checked_mul(2)?;
    if num_y == 0
        || eq_xi.len() < num_y
        || mats
            .iter()
            .any(|m| m.width == 0 || rows.checked_mul(m.width) != Some(m.values.len()))
    {
        return None;
    }
    let widths = mats.iter().map(|m| m.width).collect_vec();
    let MlePlan { tape, n_x, srcs } = mle_plan(prog, needs_next, &widths, sp_deg)?;

    let lanes = <F::Packing as PackedValue>::WIDTH;
    let slot_w = prog.slot_weights(lambda_pows, eq_3bs, beta_pows);
    let consts = prog.const_terms(lambda_pows, eq_3bs, beta_pows);
    let weights: [Vec<[EF; 4]>; 3] = std::array::from_fn(|kind| match tape {
        Some(tape) => tape
            .groups(kind)
            .iter()
            .map(|group| {
                group.map(|slot| {
                    if slot == PAD {
                        EF::ZERO
                    } else {
                        slot_w[kind][slot as usize]
                    }
                })
            })
            .collect(),
        None => vec![],
    });
    let n_in = prog.inputs.len();
    let n_regs = tape.map_or(0, |t| t.n_regs()).max(n_in + prog.consts.len());

    struct Scratch<P> {
        row1: Vec<P>,
        diff: Vec<P>,
        regs: Vec<P>,
        /// `[X - 1][kind]`
        acc: Vec<P>,
    }
    let new_scratch = || Scratch::<EF::ExtensionPacking> {
        row1: vec![EF::ExtensionPacking::ZERO; n_in],
        diff: vec![EF::ExtensionPacking::ZERO; n_in],
        regs: {
            let mut regs = vec![EF::ExtensionPacking::ZERO; n_regs];
            for (r, &c) in regs[n_in..].iter_mut().zip(&prog.consts) {
                *r = EF::ExtensionPacking::from(EF::from(c));
            }
            regs
        },
        acc: vec![EF::ExtensionPacking::ZERO; n_x * 3],
    };
    let n_groups = num_y.div_ceil(lanes);
    let process = |s: &mut Scratch<EF::ExtensionPacking>, g: usize| {
        let ys = (0..lanes)
            .map(|i| {
                if g * lanes + i < num_y {
                    g * lanes + i
                } else {
                    0
                }
            })
            .collect_vec();
        let eq_lanes = (0..lanes)
            .map(|i| {
                if g * lanes + i < num_y {
                    eq_xi[g * lanes + i]
                } else {
                    EF::ZERO
                }
            })
            .collect_vec();
        let eq = EF::ExtensionPacking::from_ext_slice(&eq_lanes);
        let mut r0 = vec![EF::ZERO; lanes];
        let mut r1 = vec![EF::ZERO; lanes];
        for (i, &(m, col)) in srcs.iter().enumerate() {
            if m == usize::MAX {
                for (lane, &y) in ys.iter().enumerate() {
                    (r0[lane], r1[lane]) = sels.pair(col, y, num_y);
                }
            } else {
                let mat = &mats[m];
                for (lane, &y) in ys.iter().enumerate() {
                    r0[lane] = mat.at(2 * y, col);
                    r1[lane] = mat.at(2 * y + 1, col);
                }
            }
            let a = EF::ExtensionPacking::from_ext_slice(&r0);
            let b = EF::ExtensionPacking::from_ext_slice(&r1);
            s.row1[i] = b;
            s.diff[i] = b - a;
        }
        let Some(tape) = tape else { return };
        s.regs[..n_in].copy_from_slice(&s.row1);
        for x in 0..n_x {
            if x > 0 {
                for (r, &dv) in s.regs[..n_in].iter_mut().zip(&s.diff) {
                    *r += dv;
                }
            }
            let mut sums = [EF::ExtensionPacking::ZERO; 3];
            tape.run(&mut s.regs, |kind, group, v| {
                let w = &weights[kind][group];
                sums[kind] += v[0] * w[0] + v[1] * w[1] + v[2] * w[2] + v[3] * w[3];
            });
            for (a, sum) in s.acc[x * 3..x * 3 + 3].iter_mut().zip(sums) {
                *a += sum * eq;
            }
        }
    };
    cfg_if::cfg_if! {
        if #[cfg(feature = "parallel")] {
            let acc = (0..n_groups)
                .into_par_iter()
                .fold(new_scratch, |mut s, g| {
                    process(&mut s, g);
                    s
                })
                .map(|s| s.acc)
                .reduce(|| vec![EF::ExtensionPacking::ZERO; n_x * 3], add_packed);
        } else {
            let mut s = new_scratch();
            for g in 0..n_groups {
                process(&mut s, g);
            }
            let acc = s.acc;
        }
    }
    Some(mle_finish::<F, EF>(n_x, sp_deg, consts, |x, kind| {
        let pe = acc[x * 3 + kind];
        (0..lanes).map(|i| pe.extract(i)).sum::<EF>()
    }))
}

/// The weights `c_i` with `f(x) = sum_i c_i f(i)` (`i = 1..=n`) for every `f` of degree `< n`.
pub(crate) fn lagrange_at<F: Field>(n: usize, x: usize) -> Vec<F> {
    (1..=n)
        .map(|i| {
            let (num, den) = (1..=n)
                .filter(|&j| j != i)
                .fold((F::ONE, F::ONE), |(num, den), j| {
                    (
                        num * (F::from_usize(x) - F::from_usize(j)),
                        den * (F::from_usize(i) - F::from_usize(j)),
                    )
                });
            num * den.inverse()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use openvm_stark_sdk::config::baby_bear_poseidon2::F;
    use p3_field::{Field, PrimeCharacteristicRing, TwoAdicField};

    use super::*;

    fn values(n: usize, seed: u32) -> Vec<F> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                F::from_u32(s >> 1)
            })
            .collect()
    }

    /// The interpolant of `v` on `<omega>`, evaluated at `point`, by the definition.
    fn naive(v: &[F], point: F) -> F {
        let l = v.len();
        let omega = F::two_adic_generator(l.trailing_zeros() as usize);
        let l_inv = F::from_usize(l).inverse();
        (0..l)
            .map(|k| {
                let a_k: F = (0..l)
                    .map(|z| v[z] * omega.exp_u64((z * k) as u64).inverse())
                    .sum();
                a_k * l_inv * point.exp_u64(k as u64)
            })
            .sum()
    }

    #[test]
    fn coset_values_match_the_definition() {
        for log_l in [1, 2, 4] {
            let l = 1 << log_l;
            let width = 3;
            let vals = values(l * width, log_l as u32);
            let got = coset_values(log_l, 3, &vals, width);
            let omega = F::two_adic_generator(log_l);
            for (c, s) in F::GENERATOR.powers().skip(1).take(3).enumerate() {
                for t in 0..width {
                    let col = (0..l).map(|z| vals[z * width + t]).collect::<Vec<_>>();
                    for z in 0..l {
                        let point = s * omega.exp_u64(z as u64);
                        assert_eq!(got[c][z * width + t], naive(&col, point), "{log_l} {c} {z}");
                    }
                }
            }
        }
    }

    /// The rotated block's coset values from the local block's: shift by one point and add
    /// `delta * l_last`.
    #[test]
    fn rotation_from_local_values() {
        let log_l = 4;
        let l = 1 << log_l;
        let map = CosetMap::<F>::new(log_l, 3);
        for h in [4usize, 16, 64] {
            let col = values(h, h as u32);
            for x in 0..h.max(l) / l {
                let local = (0..l).map(|z| col[(x * l + z) % h]).collect::<Vec<_>>();
                let rot = (0..l).map(|z| col[(x * l + z + 1) % h]).collect::<Vec<_>>();
                let delta = col[((x + 1) * l) % h] - col[(x * l) % h];
                let e_local = map.coset_evals(&local, 1);
                let e_rot = map.coset_evals(&rot, 1);
                for c in 0..3 {
                    for z in 0..l {
                        assert_eq!(
                            e_rot[c][z],
                            e_local[c][(z + 1) % l] + delta * map.last[c][z],
                            "h {h} x {x} c {c} z {z}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn extrapolation_is_exact_below_the_degree() {
        for n in 1..=5 {
            let coeffs = values(n, n as u32);
            let f = |x: usize| -> F {
                coeffs
                    .iter()
                    .rev()
                    .fold(F::ZERO, |acc, &c| acc * F::from_usize(x) + c)
            };
            let at: Vec<F> = (1..=n).map(f).collect();
            for x in n + 1..n + 4 {
                let w = lagrange_at::<F>(n, x);
                let got: F = zip(&w, &at).map(|(&w, &v)| w * v).sum();
                assert_eq!(got, f(x), "n {n} x {x}");
            }
        }
    }
}
