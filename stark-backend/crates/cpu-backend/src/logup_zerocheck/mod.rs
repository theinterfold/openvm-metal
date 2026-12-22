//! Row-major LogupZerocheck implementation.
//!
//! Optimizations over the reference backend:
//! 1. Eliminates full row-major → col-major conversion for round 0 sumcheck
//! 2. Uses batch DFT on extracted row-major blocks, leveraging SIMD through plonky3's butterfly
//!    operations (PackedField in apply_to_rows)
//! 3. Direct row-major access for constraint/interaction evaluation

use std::{
    cmp::max,
    iter::{self, zip},
    mem::take,
    ops::{Add, Mul, Neg, Sub},
};

use itertools::{izip, Itertools};
use openvm_stark_backend::{
    air_builders::symbolic::{
        symbolic_expression::SymbolicEvaluator,
        symbolic_variable::{Entry, SymbolicVariable},
        SymbolicConstraints, SymbolicExpressionDag, SymbolicExpressionNode,
    },
    calculate_n_logup,
    dft::Radix2BowersSerial,
    interaction::SymbolicInteraction,
    poly_common::{eq_uni_poly, eval_eq_mle, eval_eq_sharp_uni, eval_eq_uni, UnivariatePoly},
    proof::{column_openings_by_rot, BatchConstraintProof, GkrProof},
    prover::{
        error::LogupZerocheckError,
        fractional_sumcheck_gkr::{fractional_sumcheck_input, Frac, GkrInputEvals},
        metal::{self, LogupTrace},
        poly::eq_sharp_uni_poly,
        stacked_pcs::StackedLayout,
        sumcheck::sumcheck_round0_deg,
        AirProvingContext, DeviceMultiStarkProvingKey, MatrixDimensions, ProverBackend,
        ProvingContext,
    },
    FiatShamirTranscript, StarkProtocolConfig,
};
use p3_dft::TwoAdicSubgroupDft;
use p3_field::{
    batch_multiplicative_inverse, ExtensionField, Field, PackedValue, PrimeCharacteristicRing,
    TwoAdicField,
};
use p3_matrix::dense::RowMajorMatrix;
use p3_maybe_rayon::prelude::*;
use p3_util::log2_strict_usize;
use tracing::{debug, info, info_span, instrument};

use crate::backend::CpuBackend;

#[doc(hidden)]
pub mod fused;
mod program;
#[doc(hidden)]
pub mod testing;

// ============================================================================
// Batch DFT helpers for row-major sumcheck
// ============================================================================

/// Extract `2^l_skip` rows from a row-major matrix for hypercube point `x`.
/// Returns a RowMajorMatrix suitable for batch DFT.
///
/// For the hyperprism D_n evaluation, the rows for point `x` are:
///   row[(x << l_skip) + z + offset] for z = 0..2^l_skip
/// where offset=1 for rotation, 0 otherwise.
#[inline]
fn extract_rm_block<F: TwoAdicField>(
    rm: &RowMajorMatrix<F>,
    x: usize,
    l_skip: usize,
    offset: usize,
) -> RowMajorMatrix<F> {
    let height = rm.values.len() / rm.width;
    let w = rm.width;
    let sz = 1usize << l_skip;
    let base = x << l_skip;
    let mut vals = Vec::with_capacity(sz * w);
    for z in 0..sz {
        let r = (base + z + offset) % height;
        let start = r * w;
        vals.extend_from_slice(&rm.values[start..start + w]);
    }
    RowMajorMatrix::new(vals, w)
}

/// Batch coset DFT: given iDFT'd coefficients in a RowMajorMatrix,
/// evaluate on the coset `shift * D` where D = <omega_skip>.
///
/// Steps: 1. Multiply row i by shift^i (twisting)
///        2. Forward batch DFT
#[inline]
fn batch_coset_dft<F: TwoAdicField>(coeffs: &RowMajorMatrix<F>, shift: F) -> RowMajorMatrix<F> {
    let w = coeffs.width;
    let mut mat = coeffs.clone();
    // Twist: multiply row i by shift^i
    let mut s = F::ONE;
    for chunk in mat.values.chunks_exact_mut(w) {
        if s != F::ONE {
            for v in chunk.iter_mut() {
                *v *= s;
            }
        }
        s *= shift;
    }
    Radix2BowersSerial.dft_batch(mat)
}

/// Extract blocks from selector/trace matrices, iDFT them, and compute coset evaluations.
///
/// Shared between `sumcheck_uni_round0_batch` and `sumcheck_uni_round0_zerocheck_packed`.
fn extract_and_dft_blocks<F: TwoAdicField>(
    x: usize,
    l_skip: usize,
    rm_mats: &[(&RowMajorMatrix<F>, bool)],
    sels_rm: &RowMajorMatrix<F>,
    coset_shifts: &[F],
) -> (Vec<RowMajorMatrix<F>>, Vec<Vec<RowMajorMatrix<F>>>) {
    let dft = Radix2BowersSerial;

    let sels_block = extract_rm_block(sels_rm, x, l_skip, 0);
    let sels_coeffs = dft.idft_batch(sels_block);
    let sels_cosets = coset_shifts
        .iter()
        .map(|&shift| batch_coset_dft(&sels_coeffs, shift))
        .collect();

    let mat_coeffs: Vec<RowMajorMatrix<F>> = rm_mats
        .iter()
        .map(|(rm, is_rot)| {
            let block = extract_rm_block(rm, x, l_skip, usize::from(*is_rot));
            dft.idft_batch(block)
        })
        .collect();
    let mat_cosets = mat_coeffs
        .iter()
        .map(|coeffs| {
            coset_shifts
                .iter()
                .map(|&shift| batch_coset_dft(coeffs, shift))
                .collect()
        })
        .collect();

    (sels_cosets, mat_cosets)
}

/// One trace's MLE-round values: the zerocheck evaluations and the numerator and denominator.
type TraceEval<EF> = (Vec<EF>, [Vec<EF>; 2]);

/// One trace's round-0 sums before the post-processing: `(q, [numer, denom])`.
type RawRound0<EF> = (UnivariatePoly<EF>, [UnivariatePoly<EF>; 2]);

/// One folded matrix, row-major (a CPU matrix) or column-major (a block the GPU folded).
#[derive(Clone, Copy)]
pub(crate) struct EfMat<'a, EF> {
    values: &'a [EF],
    width: usize,
    col_major: bool,
}

impl<'a, EF: Field> EfMat<'a, EF> {
    fn row_major(m: &'a RowMajorMatrix<EF>) -> Self {
        Self {
            values: &m.values,
            width: m.width,
            col_major: false,
        }
    }

    /// The views of a GPU block, in order.
    fn from_block(block: &metal::GpuBlock<'a, EF>) -> Vec<Self> {
        let mut col = 0;
        block
            .widths
            .iter()
            .map(|&width| {
                let values = &block.values[col * block.num_x..(col + width) * block.num_x];
                col += width;
                Self {
                    values,
                    width,
                    col_major: true,
                }
            })
            .collect()
    }

    fn rows(&self) -> usize {
        self.values.len() / self.width
    }

    #[inline]
    fn at(&self, row: usize, col: usize) -> EF {
        if self.col_major {
            self.values[col * self.rows() + row]
        } else {
            self.values[row * self.width + col]
        }
    }

    fn to_row_major(&self) -> RowMajorMatrix<EF> {
        let rows = self.rows();
        let mut values = EF::zero_vec(rows * self.width);
        for r in 0..rows {
            for c in 0..self.width {
                values[r * self.width + c] = self.at(r, c);
            }
        }
        RowMajorMatrix::new(values, self.width)
    }
}

/// The weights of the PLE fold at `r`: `w[z] = (r^N - 1) / N * omega^z / (r - omega^z)` with
/// `N = 2^l_skip` (barycentric interpolation, as in p3-interpolation).
fn ple_weights<F, EF>(l_skip: usize, r: EF) -> Vec<EF>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
{
    let skip_sz = 1usize << l_skip;
    let omega = F::two_adic_generator(l_skip);
    let omega_pows: Vec<F> = omega.powers().take(skip_sz).collect_vec();
    let denoms: Vec<EF> = omega_pows
        .iter()
        .map(|&x_i| r - EF::from(x_i))
        .collect_vec();
    let inv_denoms = batch_multiplicative_inverse(&denoms);
    let scaling_factor = (r.exp_power_of_2(l_skip) - EF::ONE) * EF::from_usize(skip_sz).inverse();
    omega_pows
        .iter()
        .zip(&inv_denoms)
        .map(|(&sg, &diff_inv)| diff_inv * sg * scaling_factor)
        .collect_vec()
}

/// Fold PLE evaluations directly from row-major data, avoiding the O(n*m) transpose.
///
/// Barycentric interpolation with the weights `w` of [`ple_weights`]: for each column j,
///   result[j] = sum_z w[z] * mat[row_z, j]
///
/// Since rows are contiguous in row-major layout, this is a weighted sum of rows
/// — extremely cache-friendly compared to column-major interpolation. Every task writes its
/// rows of one preallocated output.
fn fold_ple_evals_rowmajor<F, EF>(
    l_skip: usize,
    rm: &RowMajorMatrix<F>,
    is_rot: bool,
    w: &[EF],
) -> RowMajorMatrix<EF>
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
{
    let height = rm.values.len() / rm.width;
    let width = rm.width;
    let lifted_height = height.max(1 << l_skip);
    let skip_sz = 1usize << l_skip;
    let new_height = lifted_height >> l_skip;
    let offset = usize::from(is_rot);

    // Output is row-major: values[x * width + col] for each (x, col)
    let mut values = EF::zero_vec(new_height * width);
    let fold_row = |(x, result): (usize, &mut [EF])| {
        // For this x-point, compute weighted sum of 2^l_skip rows
        for z in 0..skip_sz {
            let row_idx = ((x << l_skip) + z + offset) % height;
            let row_start = row_idx * width;
            let row = &rm.values[row_start..row_start + width];
            let w = w[z];
            for (r, &val) in result.iter_mut().zip(row) {
                *r += w * val;
            }
        }
    };
    if new_height <= 1 {
        values
            .chunks_exact_mut(width)
            .enumerate()
            .for_each(fold_row);
    } else {
        values
            .par_chunks_exact_mut(width)
            .enumerate()
            .for_each(fold_row);
    }
    RowMajorMatrix::new(values, width)
}

/// The three selector columns of a trace, folded: `is_first` is nonzero only in the first row,
/// `is_last` only in the last row, and `is_transition = 1 - is_last` (a fold of the constant 1
/// is 1). The PLE fold takes their weighted sums over the first and the last block; each MLE
/// round scales them by `1 - r` and `r`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Sels<EF> {
    first: EF,
    last: EF,
}

impl<EF: Field> Sels<EF> {
    /// The PLE fold of the selectors of a trace of `2^(l_skip + n)` rows (lifted to `2^l_skip`
    /// rows if shorter), with the weights `w` of [`ple_weights`].
    fn fold_ple(l_skip: usize, n: isize, w: &[EF]) -> Self {
        let height = 1usize << l_skip.checked_add_signed(n).unwrap();
        let l = 1usize << l_skip;
        let n_blocks = height.max(l) >> l_skip;
        let sum = |x: usize, target: usize| {
            (0..l)
                .filter(|z| (x * l + z) % height == target)
                .fold(EF::ZERO, |acc, z| acc + w[z])
        };
        Self {
            first: sum(0, 0),
            last: sum(n_blocks - 1, height - 1),
        }
    }

    /// One MLE round on a matrix of height at least 2.
    fn fold(&mut self, r: EF) {
        self.first *= EF::ONE - r;
        self.last *= r;
    }

    /// Rows `2y` and `2y + 1` of selector column `s` in a matrix of `2 * num_y` rows.
    fn pair(&self, s: usize, y: usize, num_y: usize) -> (EF, EF) {
        let in_last_pair = y + 1 == num_y;
        match s {
            0 => (if y == 0 { self.first } else { EF::ZERO }, EF::ZERO),
            1 => (
                EF::ONE,
                if in_last_pair {
                    EF::ONE - self.last
                } else {
                    EF::ONE
                },
            ),
            _ => (EF::ZERO, if in_last_pair { self.last } else { EF::ZERO }),
        }
    }

    /// The single row of height 1: `[is_first, is_transition, is_last]`.
    fn row(&self) -> [EF; 3] {
        [self.first, EF::ONE - self.last, self.last]
    }

    /// The selector matrix of `rows >= 1` rows (row-major, 3 columns).
    fn matrix(&self, rows: usize) -> RowMajorMatrix<EF> {
        let mut vals = EF::zero_vec(3 * rows);
        for row in vals.chunks_exact_mut(3) {
            row[1] = EF::ONE;
        }
        vals[0] = self.first;
        vals[3 * (rows - 1) + 1] = EF::ONE - self.last;
        vals[3 * (rows - 1) + 2] = self.last;
        RowMajorMatrix::new(vals, 3)
    }
}

/// The unfolded selector matrix of a trace with `n = log_height - l_skip`: each row is
/// `[is_first, is_transition, is_last]`, over `max(height, 2^l_skip)` rows.
fn selector_matrix<F: Field>(l_skip: usize, n: isize) -> RowMajorMatrix<F> {
    let log_height = l_skip.checked_add_signed(n).unwrap();
    let height = 1 << log_height;
    let lifted_height = height.max(1 << l_skip);
    let mut vals = F::zero_vec(3 * lifted_height);
    for i in 0..lifted_height {
        let row_in_period = i % height;
        vals[i * 3] = F::from_bool(row_in_period == 0); // is_first
        vals[i * 3 + 1] = F::from_bool(row_in_period != height - 1); // is_transition
        vals[i * 3 + 2] = F::from_bool(row_in_period == height - 1); // is_last
    }
    RowMajorMatrix::new(vals, 3)
}

/// Eq tree of `evals_eq_hypercubes` over `xi.iter().rev()` (`2^(k+1) - 1` weights, level `i` at
/// offset `2^i - 1`); the large levels are built in parallel.
fn eq_tree<EF: Field>(xi: &[EF]) -> Vec<EF> {
    let mut out = EF::zero_vec((2usize << xi.len()) - 1);
    out[0] = EF::ONE;
    for (i, &x) in xi.iter().rev().enumerate() {
        let (lo, hi) = out.split_at_mut((1 << (i + 1)) - 1);
        let prev = &lo[(1 << i) - 1..];
        let next = &mut hi[..2 << i];
        let one_minus_x = EF::ONE - x;
        let step = |(pair, &p): (&mut [EF], &EF)| {
            pair[0] = p * one_minus_x;
            pair[1] = p * x;
        };
        if i < 12 {
            next.chunks_exact_mut(2).zip(prev).for_each(step);
        } else {
            next.par_chunks_exact_mut(2)
                .zip(prev.par_iter())
                .for_each(step);
        }
    }
    out
}

/// Level `level` (`2^level` weights) of an eq tree.
fn tree_level<EF>(tree: &[EF], level: usize) -> &[EF] {
    &tree[(1 << level) - 1..(2 << level) - 1]
}

/// Run the round-0 sumcheck using batch DFT from row-major data.
///
/// This replaces the pattern of: to_col_major_owned → sumcheck_uni_round0_poly
/// with direct row-major block extraction → batch iDFT → batch coset DFT → callback.
///
/// Key optimizations:
/// 1. No full matrix transpose (saves ~100-200ms allocation + O(n) work)
/// 2. Batch DFT processes all columns at once; butterfly `apply_to_rows` uses PackedField SIMD
/// 3. Row extraction from row-major is contiguous (cache-friendly)
fn sumcheck_uni_round0_batch<F, EF, FN, const WD: usize>(
    l_skip: usize,
    n: usize,
    d: usize,
    rm_mats: &[(&RowMajorMatrix<F>, bool)],
    sels_rm: &RowMajorMatrix<F>,
    w: FN,
) -> [UnivariatePoly<EF>; WD]
where
    F: TwoAdicField,
    EF: ExtensionField<F> + TwoAdicField,
    FN: Fn(F, usize, &[Vec<F>]) -> [EF; WD] + Sync,
{
    if d == 0 {
        return std::array::from_fn(|_| UnivariatePoly::new(vec![]));
    }
    let g = F::GENERATOR;
    let omega_skip = F::two_adic_generator(l_skip);
    let coset_shifts: Vec<F> = g.powers().skip(1).take(d).collect_vec();
    let skip_sz = 1usize << l_skip;

    // Map-Reduce over x ∈ H_n
    let evals = (0..1usize << n).into_par_iter().map(|x| {
        let (sels_cosets, mat_cosets) =
            extract_and_dft_blocks(x, l_skip, rm_mats, sels_rm, &coset_shifts);

        // Pre-allocate row_parts buffers: reused across all z-points to avoid
        // per-z-point allocation (saves ~1.4GB of allocations for keccakf)
        let sels_w = sels_cosets[0].width;
        let mut row_parts: Vec<Vec<F>> = Vec::with_capacity(1 + mat_cosets.len());
        row_parts.push(vec![F::ZERO; sels_w]);
        for mc in &mat_cosets {
            row_parts.push(vec![F::ZERO; mc[0].width]);
        }

        // Evaluate callback at each z-point across all cosets
        let mut results = Vec::with_capacity(d * skip_sz);
        for (z_idx, z) in omega_skip.powers().take(skip_sz).enumerate() {
            for (ci, &shift) in coset_shifts.iter().enumerate() {
                // Copy into pre-allocated buffers (no new allocation)
                let ss = z_idx * sels_w;
                row_parts[0].copy_from_slice(&sels_cosets[ci].values[ss..ss + sels_w]);

                for (mat_idx, mc) in mat_cosets.iter().enumerate() {
                    let mw = mc[ci].width;
                    let ms = z_idx * mw;
                    row_parts[1 + mat_idx].copy_from_slice(&mc[ci].values[ms..ms + mw]);
                }

                results.push(w(shift * z, x, &row_parts));
            }
        }
        results
    });

    // Reduce: sum over H_n
    let hypercube_sum = |mut acc: Vec<[EF; WD]>, x: Vec<[EF; WD]>| {
        for (acc_i, x_i) in acc.iter_mut().zip(x) {
            for (a, b) in acc_i.iter_mut().zip(x_i) {
                *a += b;
            }
        }
        acc
    };
    cfg_if::cfg_if! {
        if #[cfg(feature = "parallel")] {
            let evals = evals.reduce(
                || vec![[EF::ZERO; WD]; d << l_skip],
                hypercube_sum,
            );
        } else {
            let evals: Vec<_> = evals.collect();
            let evals = evals.into_iter().fold(
                vec![[EF::ZERO; WD]; d << l_skip],
                hypercube_sum,
            );
        }
    }

    // Assemble polynomial from coset evaluations
    std::array::from_fn(|i| {
        let values: Vec<EF> = evals.iter().map(|x| x[i]).collect_vec();
        UnivariatePoly::from_geometric_cosets_evals_idft(RowMajorMatrix::new(values, d), g, g)
    })
}

/// Packed SIMD zerocheck round 0: evaluates the constraint DAG for WIDTH
/// z-points simultaneously using F::Packing, reducing DAG walks by WIDTH×.
///
/// On aarch64/NEON (WIDTH=4): reduces 32 DAG walks to 8 per x-point.
/// On x86/AVX2 (WIDTH=8): reduces 32 DAG walks to 4 per x-point.
///
/// The zerofier `(shift*z)^(2^l_skip) - 1 = shift^(2^l_skip) - 1` is
/// constant per coset (since z^(2^l_skip) = 1 for z in D_{l_skip}),
/// so we precompute zerofier_inv per coset.
fn sumcheck_uni_round0_zerocheck_packed<SC>(
    l_skip: usize,
    n: usize,
    d: usize,
    rm_mats: &[(&RowMajorMatrix<SC::F>, bool)],
    sels_rm: &RowMajorMatrix<SC::F>,
    helper: &RowMajorEvalHelper<'_, SC>,
    eq_xi: &[SC::EF],
    lambda_pows: &[SC::EF],
) -> UnivariatePoly<SC::EF>
where
    SC: StarkProtocolConfig,
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
{
    if d == 0 {
        return UnivariatePoly::new(vec![]);
    }
    let g = SC::F::GENERATOR;
    let coset_shifts: Vec<SC::F> = g.powers().skip(1).take(d).collect_vec();
    let skip_sz = 1usize << l_skip;
    let width = <SC::F as Field>::Packing::WIDTH;

    // Precompute zerofier_inv per coset: shift^(2^l_skip) - 1 is constant per coset
    let zerofier_invs: Vec<SC::F> = coset_shifts
        .iter()
        .map(|&shift| (shift.exp_power_of_2(l_skip) - SC::F::ONE).inverse())
        .collect();

    // Map-Reduce over x ∈ H_n
    let evals = (0..1usize << n).into_par_iter().map(|x| {
        let eq = eq_xi[x];

        let (sels_cosets, mat_cosets) =
            extract_and_dft_blocks(x, l_skip, rm_mats, sels_rm, &coset_shifts);

        // Pre-allocate packed row_parts buffers
        let sels_w = sels_cosets[0].width;
        let mut packed_row_parts: Vec<Vec<<SC::F as Field>::Packing>> =
            Vec::with_capacity(1 + mat_cosets.len());
        packed_row_parts.push(vec![<SC::F as Field>::Packing::default(); sels_w]);
        for mc in &mat_cosets {
            packed_row_parts.push(vec![<SC::F as Field>::Packing::default(); mc[0].width]);
        }

        // Pre-allocate DAG node buffer (reused across all packed evaluations)
        let mut node_buf: Vec<<SC::F as Field>::Packing> =
            Vec::with_capacity(helper.constraints_dag.nodes.len());

        // Results: d * skip_sz evaluations in EF
        let mut results: Vec<SC::EF> = vec![SC::EF::ZERO; d * skip_sz];

        // Process z-points in packs of WIDTH
        for z_base in (0..skip_sz).step_by(width) {
            let z_count = width.min(skip_sz - z_base);

            for (ci, &zerofier_inv) in zerofier_invs.iter().enumerate() {
                // Pack WIDTH z-points' column values into F::Packing vectors
                // Selectors (3 columns)
                for col in 0..sels_w {
                    packed_row_parts[0][col] = <SC::F as Field>::Packing::from_fn(|lane| {
                        if lane < z_count {
                            sels_cosets[ci].values[(z_base + lane) * sels_w + col]
                        } else {
                            SC::F::ZERO
                        }
                    });
                }

                // Trace matrices
                for (mat_idx, mc) in mat_cosets.iter().enumerate() {
                    let mw = mc[ci].width;
                    for col in 0..mw {
                        packed_row_parts[1 + mat_idx][col] =
                            <SC::F as Field>::Packing::from_fn(|lane| {
                                if lane < z_count {
                                    mc[ci].values[(z_base + lane) * mw + col]
                                } else {
                                    SC::F::ZERO
                                }
                            });
                    }
                }

                // Evaluate DAG once for WIDTH z-points simultaneously
                let evaluator = helper.evaluator_packed(&packed_row_parts);
                eval_nodes_into(&evaluator, &helper.constraints_dag.nodes, &mut node_buf);

                // Unpack lanes: accumulate constraint_eval per lane, multiply by eq * zerofier_inv
                for lane in 0..z_count {
                    let constraint_eval: SC::EF =
                        zip(lambda_pows, &helper.constraints_dag.constraint_idx)
                            .fold(SC::EF::ZERO, |acc, (&lp, &idx)| {
                                acc + lp * node_buf[idx].as_slice()[lane]
                            });
                    let z_idx = z_base + lane;
                    results[z_idx * d + ci] += eq * constraint_eval * zerofier_inv;
                }
            }
        }
        results
    });

    // Reduce: sum over H_n
    let hypercube_sum = |mut acc: Vec<SC::EF>, x: Vec<SC::EF>| {
        for (a, b) in acc.iter_mut().zip(x) {
            *a += b;
        }
        acc
    };
    cfg_if::cfg_if! {
        if #[cfg(feature = "parallel")] {
            let evals = evals.reduce(
                || vec![SC::EF::ZERO; d << l_skip],
                hypercube_sum,
            );
        } else {
            let evals: Vec<_> = evals.collect();
            let evals = evals.into_iter().fold(
                vec![SC::EF::ZERO; d << l_skip],
                hypercube_sum,
            );
        }
    }

    // Assemble polynomial from coset evaluations
    let values: Vec<SC::EF> = evals;
    UnivariatePoly::from_geometric_cosets_evals_idft(RowMajorMatrix::new(values, d), g, g)
}

// ============================================================================
// Constraint evaluator (duplicated from stark-backend since it's pub(super))
// ============================================================================

struct ViewPair<T> {
    local: *const T,
    next: Option<*const T>,
}

// SAFETY: ViewPair is safe to send between threads as long as the underlying
// data (pointed to by the raw pointers) is valid and shared immutably.
unsafe impl<T: Send> Send for ViewPair<T> {}
unsafe impl<T: Sync> Sync for ViewPair<T> {}

impl<T> ViewPair<T> {
    fn new(local: &[T], next: Option<&[T]>) -> Self {
        Self {
            local: local.as_ptr(),
            next: next.map(|nxt| nxt.as_ptr()),
        }
    }

    /// SAFETY: no matrix bounds checks are done.
    unsafe fn get(&self, row_offset: usize, column_idx: usize) -> &T {
        match row_offset {
            0 => &*self.local.add(column_idx),
            1 => &*self.next.unwrap_unchecked().add(column_idx),
            _ => panic!("row offset {row_offset} not supported"),
        }
    }
}

struct ConstraintEvaluator<'a, F, EF> {
    preprocessed: Option<ViewPair<EF>>,
    partitioned_main: Vec<ViewPair<EF>>,
    is_first_row: EF,
    is_last_row: EF,
    is_transition: EF,
    public_values: &'a [F],
}

impl<F: Field, EF: ExtensionField<F>> SymbolicEvaluator<F, EF> for ConstraintEvaluator<'_, F, EF> {
    fn eval_const(&self, c: F) -> EF {
        c.into()
    }
    fn eval_is_first_row(&self) -> EF {
        self.is_first_row
    }
    fn eval_is_last_row(&self) -> EF {
        self.is_last_row
    }
    fn eval_is_transition(&self) -> EF {
        self.is_transition
    }

    fn eval_var(&self, symbolic_var: SymbolicVariable<F>) -> EF {
        let index = symbolic_var.index;
        match symbolic_var.entry {
            Entry::Preprocessed { offset } => unsafe {
                *self
                    .preprocessed
                    .as_ref()
                    .unwrap_unchecked()
                    .get(offset, index)
            },
            Entry::Main { part_index, offset } => unsafe {
                *self.partitioned_main[part_index].get(offset, index)
            },
            Entry::Public => unsafe { EF::from(*self.public_values.get_unchecked(index)) },
            Entry::Challenge => unreachable!("challenge not supported"),
        }
    }
}

// ============================================================================
// Packed constraint evaluator (SIMD: evaluates DAG in F::Packing)
// ============================================================================

/// Evaluates the constraint DAG using packed base field (F::Packing), processing
/// WIDTH independent evaluations simultaneously via SIMD.
///
/// On aarch64/NEON: WIDTH=4, on x86/AVX2: WIDTH=8, scalar fallback: WIDTH=1.
/// This reduces the number of DAG walks from N to ceil(N/WIDTH), cutting
/// cache misses on the ~30K-node DAG by WIDTH×.
struct PackedConstraintEvaluator<'a, F: Field> {
    preprocessed: Option<ViewPair<F::Packing>>,
    partitioned_main: Vec<ViewPair<F::Packing>>,
    is_first_row: F::Packing,
    is_last_row: F::Packing,
    is_transition: F::Packing,
    public_values: &'a [F],
}

impl<F: Field> SymbolicEvaluator<F, F::Packing> for PackedConstraintEvaluator<'_, F> {
    fn eval_const(&self, c: F) -> F::Packing {
        F::Packing::from_fn(|_| c)
    }
    fn eval_is_first_row(&self) -> F::Packing {
        self.is_first_row
    }
    fn eval_is_last_row(&self) -> F::Packing {
        self.is_last_row
    }
    fn eval_is_transition(&self) -> F::Packing {
        self.is_transition
    }

    fn eval_var(&self, symbolic_var: SymbolicVariable<F>) -> F::Packing {
        let index = symbolic_var.index;
        match symbolic_var.entry {
            Entry::Preprocessed { offset } => unsafe {
                *self
                    .preprocessed
                    .as_ref()
                    .unwrap_unchecked()
                    .get(offset, index)
            },
            Entry::Main { part_index, offset } => unsafe {
                *self.partitioned_main[part_index].get(offset, index)
            },
            Entry::Public => unsafe {
                F::Packing::from_fn(|_| *self.public_values.get_unchecked(index))
            },
            Entry::Challenge => unreachable!("challenge not supported"),
        }
    }
}

/// Evaluate DAG nodes into a pre-allocated buffer, avoiding per-call allocation.
/// The buffer is cleared and reused across calls, saving ~120KB allocation per
/// invocation for typical KeccakAir DAGs (~30K nodes).
#[inline]
fn eval_nodes_into<F, E>(
    evaluator: &impl SymbolicEvaluator<F, E>,
    nodes: &[SymbolicExpressionNode<F>],
    buf: &mut Vec<E>,
) where
    F: Field,
    E: Add<E, Output = E> + Sub<E, Output = E> + Mul<E, Output = E> + Neg<Output = E> + Clone,
{
    buf.clear();
    for node in nodes {
        let val = match *node {
            SymbolicExpressionNode::Variable(var) => evaluator.eval_var(var),
            SymbolicExpressionNode::Constant(c) => evaluator.eval_const(c),
            SymbolicExpressionNode::Add {
                left_idx,
                right_idx,
                ..
            } => buf[left_idx].clone() + buf[right_idx].clone(),
            SymbolicExpressionNode::Sub {
                left_idx,
                right_idx,
                ..
            } => buf[left_idx].clone() - buf[right_idx].clone(),
            SymbolicExpressionNode::Neg { idx, .. } => -buf[idx].clone(),
            SymbolicExpressionNode::Mul {
                left_idx,
                right_idx,
                ..
            } => buf[left_idx].clone() * buf[right_idx].clone(),
            SymbolicExpressionNode::IsFirstRow => evaluator.eval_is_first_row(),
            SymbolicExpressionNode::IsLastRow => evaluator.eval_is_last_row(),
            SymbolicExpressionNode::IsTransition => evaluator.eval_is_transition(),
        };
        buf.push(val);
    }
}

// ============================================================================
// RowMajorEvalHelper
// ============================================================================

/// Evaluation helper for a single AIR, storing preprocessed trace as row-major.
pub(crate) struct RowMajorEvalHelper<'a, SC: StarkProtocolConfig> {
    pub constraints_dag: &'a SymbolicExpressionDag<SC::F>,
    pub interactions: Vec<SymbolicInteraction<SC::F>>,
    pub public_values: Vec<SC::F>,
    pub preprocessed_trace: Option<&'a RowMajorMatrix<SC::F>>,
    pub needs_next: bool,
    pub constraint_degree: u8,
    /// openvm-metal: the compiled DAG of the fused pass; `None` uses the original evaluators.
    pub(crate) program: Option<program::Program<SC::F>>,
}

impl<'a, SC: StarkProtocolConfig> RowMajorEvalHelper<'a, SC>
where
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
{
    pub fn has_preprocessed(&self) -> bool {
        self.preprocessed_trace.is_some()
    }

    /// Returns list of (&RowMajorMatrix, is_rot) in order:
    /// - (if preprocessed) (preprocessed, false), (preprocessed, true)
    /// - for each cached: (cached_i, false), (cached_i, true)
    /// - (common, false), (common, true)
    pub fn view_mats_rowmaj(
        &self,
        ctx: &'a AirProvingContext<CpuBackend<SC>>,
    ) -> Vec<(&'a RowMajorMatrix<SC::F>, bool)> {
        let base_mats = usize::from(self.has_preprocessed()) + 1 + ctx.cached_mains.len();
        let cap = if self.needs_next {
            2 * base_mats
        } else {
            base_mats
        };
        let mut mats = Vec::with_capacity(cap);
        if let Some(pp) = self.preprocessed_trace {
            mats.push((pp, false));
            if self.needs_next {
                mats.push((pp, true));
            }
        }
        for cd in &ctx.cached_mains {
            mats.push((&cd.trace, false));
            if self.needs_next {
                mats.push((&cd.trace, true));
            }
        }
        mats.push((&ctx.common_main, false));
        if self.needs_next {
            mats.push((&ctx.common_main, true));
        }
        mats
    }

    /// Build view pairs from row_parts, splitting preprocessed from main partitions.
    fn build_view_pairs<T>(&self, row_parts: &[Vec<T>]) -> (Option<ViewPair<T>>, Vec<ViewPair<T>>) {
        let mut view_pairs = if self.needs_next {
            let mut chunks = row_parts[1..].chunks_exact(2);
            let pairs = chunks
                .by_ref()
                .map(|pair| ViewPair::new(&pair[0], Some(&pair[1][..])))
                .collect_vec();
            debug_assert!(chunks.remainder().is_empty());
            pairs
        } else {
            row_parts[1..]
                .iter()
                .map(|part| ViewPair::new(part, None))
                .collect_vec()
        };
        let preprocessed = if self.has_preprocessed() {
            Some(view_pairs.remove(0))
        } else {
            None
        };
        (preprocessed, view_pairs)
    }

    fn evaluator<FF: ExtensionField<SC::F>>(
        &self,
        row_parts: &[Vec<FF>],
    ) -> ConstraintEvaluator<'_, SC::F, FF> {
        let sels = &row_parts[0];
        let (preprocessed, partitioned_main) = self.build_view_pairs(row_parts);
        ConstraintEvaluator {
            preprocessed,
            partitioned_main,
            is_first_row: sels[0],
            is_transition: sels[1],
            is_last_row: sels[2],
            public_values: &self.public_values,
        }
    }

    pub fn acc_constraints<FF: ExtensionField<SC::F>, EF: ExtensionField<FF>>(
        &self,
        row_parts: &[Vec<FF>],
        lambda_pows: &[EF],
    ) -> EF {
        let evaluator = self.evaluator(row_parts);
        let nodes = evaluator.eval_nodes(&self.constraints_dag.nodes);
        zip(lambda_pows, &self.constraints_dag.constraint_idx)
            .fold(EF::ZERO, |acc, (&lambda_pow, &idx)| {
                acc + lambda_pow * nodes[idx]
            })
    }

    fn evaluator_packed(
        &self,
        row_parts: &[Vec<<SC::F as Field>::Packing>],
    ) -> PackedConstraintEvaluator<'_, SC::F> {
        let sels = &row_parts[0];
        let (preprocessed, partitioned_main) = self.build_view_pairs(row_parts);
        PackedConstraintEvaluator {
            preprocessed,
            partitioned_main,
            is_first_row: sels[0],
            is_transition: sels[1],
            is_last_row: sels[2],
            public_values: &self.public_values,
        }
    }

    pub fn acc_interactions<FF, EF>(
        &self,
        row_parts: &[Vec<FF>],
        beta_pows: &[EF],
        eq_3bs: &[EF],
    ) -> [EF; 2]
    where
        FF: ExtensionField<SC::F>,
        EF: ExtensionField<FF> + ExtensionField<SC::F>,
    {
        let interaction_evals = self.eval_interactions(row_parts, beta_pows);
        let mut numer = EF::ZERO;
        let mut denom = EF::ZERO;
        for (&eq_3b, eval) in zip(eq_3bs, interaction_evals) {
            numer += eq_3b * eval.0;
            denom += eq_3b * eval.1;
        }
        [numer, denom]
    }

    pub fn eval_interactions<FF, EF>(
        &self,
        row_parts: &[Vec<FF>],
        beta_pows: &[EF],
    ) -> Vec<(FF, EF)>
    where
        FF: ExtensionField<SC::F>,
        EF: ExtensionField<FF> + ExtensionField<SC::F>,
    {
        let evaluator = self.evaluator(row_parts);
        self.interactions
            .iter()
            .map(|interaction| {
                let b = SC::F::from_u32(interaction.bus_index as u32 + 1);
                let msg_len = interaction.message.len();
                assert!(msg_len <= beta_pows.len());
                let denom = zip(&interaction.message, beta_pows).fold(
                    beta_pows[msg_len] * b,
                    |h_beta, (msg_j, &beta_j)| {
                        let msg_j_eval = evaluator.eval_expr(msg_j);
                        h_beta + beta_j * msg_j_eval
                    },
                );
                let numer = evaluator.eval_expr(&interaction.count);
                (numer, denom)
            })
            .collect()
    }

    /// Build row_parts from row-major matrices for a given row index.
    /// This is the performance-critical row-major access pattern:
    /// each row is contiguous in memory.
    fn build_row_parts(
        mats: &[(&RowMajorMatrix<SC::F>, bool)],
        row_idx: usize,
        height: usize,
    ) -> Vec<Vec<SC::F>> {
        let is_first = SC::F::from_bool(row_idx == 0);
        let is_transition = SC::F::from_bool(row_idx != height - 1);
        let is_last = SC::F::from_bool(row_idx == height - 1);

        let mut row_parts = Vec::with_capacity(mats.len() + 1);
        row_parts.push(vec![is_first, is_transition, is_last]);

        for &(mat, is_rot) in mats {
            let mat_height = mat.values.len() / mat.width;
            let idx = if is_rot {
                (row_idx + 1) % mat_height
            } else {
                row_idx % mat_height
            };
            let start = idx * mat.width;
            // Contiguous row access — the key cache locality optimization
            row_parts.push(mat.values[start..start + mat.width].to_vec());
        }
        row_parts
    }
}

// ============================================================================
// LogupZerocheckRowMajor
// ============================================================================

pub(crate) struct LogupZerocheckRowMajor<'a, SC: StarkProtocolConfig> {
    pub beta_pows: Vec<SC::EF>,

    pub l_skip: usize,
    pub n_logup: usize,

    pub omega_skip_pows: Vec<SC::F>,

    pub interactions_layout: StackedLayout,
    pub(crate) eval_helpers: Vec<RowMajorEvalHelper<'a, SC>>,
    pub constraint_degree: usize,
    pub n_per_trace: Vec<isize>,
    max_num_constraints: usize,

    pub xi: Vec<SC::EF>,
    lambda_pows: Vec<SC::EF>,
    /// The eq trees (layout of `evals_eq_hypercubes`), indexed by `n_lift`. Traces of one height
    /// share a tree; entries of heights no trace has stay empty. The MLE rounds read level
    /// `n_lift - round` and need no truncation.
    eq_trees: Vec<Vec<SC::EF>>,
    eq_3b_per_trace: Vec<Vec<SC::EF>>,
    /// The folded matrices of the traces on the CPU (the GPU ones are empty until handed off;
    /// `OPENVM_METAL_CHECK=1` keeps a CPU copy of every trace).
    pub mat_evals_per_trace: Vec<Vec<RowMajorMatrix<SC::EF>>>,
    pub sels_per_trace: Vec<Sels<SC::EF>>,
    /// The traces folded on the GPU, and which of them still live there.
    gpu: Option<metal::ZerocheckGpu<SC::EF>>,
    on_gpu: Vec<bool>,
    /// Per trace: the points the GPU evaluates and the constant terms the host adds.
    gpu_eval: Vec<Option<(usize, [SC::EF; 3])>>,
    /// `r_0, r_1, ..`: lets the CPU rebuild the folded traces if the GPU fails.
    r_history: Vec<SC::EF>,
    pub(crate) zerocheck_tilde_evals: Vec<SC::EF>,
    pub(crate) logup_tilde_evals: Vec<[SC::EF; 2]>,

    pub(crate) prev_s_eval: SC::EF,
    pub(crate) eq_ns: Vec<SC::EF>,
    pub(crate) eq_sharp_ns: Vec<SC::EF>,
}

impl<'a, SC: StarkProtocolConfig> LogupZerocheckRowMajor<'a, SC>
where
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
    CpuBackend<SC>: ProverBackend<Val = SC::F, Matrix = RowMajorMatrix<SC::F>>,
{
    pub fn new(
        pk: &'a DeviceMultiStarkProvingKey<CpuBackend<SC>>,
        ctx: &ProvingContext<CpuBackend<SC>>,
        n_logup: usize,
        interactions_layout: StackedLayout,
        _alpha_logup: SC::EF,
        beta_logup: SC::EF,
    ) -> Self {
        let l_skip = pk.params.l_skip;
        let omega_skip = SC::F::two_adic_generator(l_skip);
        let omega_skip_pows = omega_skip.powers().take(1 << l_skip).collect_vec();
        let num_airs_present = ctx.per_trace.len();

        let constraint_degree = pk.max_constraint_degree;
        let max_interaction_length = ctx
            .per_trace
            .iter()
            .flat_map(|(air_idx, _)| {
                pk.per_air[*air_idx]
                    .vk
                    .symbolic_constraints
                    .interactions
                    .iter()
                    .map(|i| i.message.len())
            })
            .max()
            .unwrap_or(0);
        let beta_pows = beta_logup
            .powers()
            .take(max_interaction_length + 1)
            .collect_vec();

        let n_per_trace: Vec<isize> = ctx
            .common_main_traces()
            .map(|(_, t)| log2_strict_usize(MatrixDimensions::height(t)) as isize - l_skip as isize)
            .collect_vec();
        let n_max: usize = n_per_trace[0].max(0) as usize;

        let eval_helpers: Vec<RowMajorEvalHelper<SC>> = ctx
            .per_trace
            .iter()
            .map(|(air_idx, trace_ctx)| {
                let pk = &pk.per_air[*air_idx];
                let constraints = &pk.vk.symbolic_constraints.constraints;
                let public_values = trace_ctx.public_values.clone();
                let preprocessed_trace: Option<&RowMajorMatrix<SC::F>> =
                    pk.preprocessed_data.as_ref().map(|cd| &cd.trace);
                // Validate index bounds
                let mut rotation = 0;
                for node in &constraints.nodes {
                    if let SymbolicExpressionNode::Variable(var) = node {
                        match var.entry {
                            Entry::Preprocessed { offset } => {
                                rotation = max(rotation, offset);
                                assert!(
                                    var.index < preprocessed_trace.unwrap().width,
                                    "col_index={} >= preprocessed width={}",
                                    var.index,
                                    preprocessed_trace.unwrap().width
                                );
                            }
                            Entry::Main { part_index, offset } => {
                                rotation = max(rotation, offset);
                                // Get width of the partition
                                let part_width = if part_index < trace_ctx.cached_mains.len() {
                                    trace_ctx.cached_mains[part_index].trace.width
                                } else {
                                    trace_ctx.common_main.width
                                };
                                assert!(
                                    var.index < part_width,
                                    "col_index={} >= main partition {} width={}",
                                    var.index,
                                    part_index,
                                    part_width
                                );
                            }
                            Entry::Public => {
                                assert!(var.index < public_values.len());
                            }
                            Entry::Challenge => unreachable!("challenge not supported"),
                        }
                    }
                }
                let needs_next = pk.vk.params.need_rot;
                debug_assert_eq!(needs_next, rotation > 0);
                let symbolic_constraints = SymbolicConstraints::from(&pk.vk.symbolic_constraints);
                let program = if fused::reference_only() {
                    None
                } else {
                    let widths = preprocessed_trace
                        .map(|pp| pp.width)
                        .into_iter()
                        .chain(trace_ctx.cached_mains.iter().map(|cd| cd.trace.width))
                        .chain(iter::once(trace_ctx.common_main.width))
                        .collect_vec();
                    program::compile(
                        &pk.vk.symbolic_constraints,
                        &public_values,
                        &widths,
                        preprocessed_trace.is_some(),
                        needs_next,
                    )
                };
                RowMajorEvalHelper {
                    constraints_dag: &pk.vk.symbolic_constraints.constraints,
                    interactions: symbolic_constraints.interactions,
                    public_values,
                    preprocessed_trace,
                    needs_next,
                    constraint_degree: pk.vk.max_constraint_degree,
                    program,
                }
            })
            .collect();

        let max_num_constraints = pk
            .per_air
            .iter()
            .map(|pk| pk.vk.symbolic_constraints.constraints.constraint_idx.len())
            .max()
            .unwrap_or(0);

        let zerocheck_tilde_evals = vec![SC::EF::ZERO; num_airs_present];
        let logup_tilde_evals = vec![[SC::EF::ZERO; 2]; num_airs_present];
        Self {
            beta_pows,
            l_skip,
            n_logup,
            omega_skip_pows,
            interactions_layout,
            constraint_degree,
            max_num_constraints,
            n_per_trace,
            eval_helpers,
            xi: vec![],
            lambda_pows: vec![],
            eq_trees: vec![],
            eq_3b_per_trace: vec![],
            gpu: None,
            on_gpu: vec![],
            gpu_eval: vec![],
            r_history: vec![],
            mat_evals_per_trace: vec![],
            sels_per_trace: vec![],
            zerocheck_tilde_evals,
            logup_tilde_evals,
            prev_s_eval: SC::EF::ZERO,
            eq_ns: Vec::with_capacity(n_max + 1),
            eq_sharp_ns: Vec::with_capacity(n_max + 1),
        }
    }

    /// The round-0 polynomials: the fused pass ([`fused`]) for every trace it accepts, the
    /// original code for the rest. `OPENVM_METAL_CHECK=1` compares all of them with
    /// [`Self::sumcheck_uni_round0_polys_reference`].
    pub fn sumcheck_uni_round0_polys(
        &mut self,
        ctx: &ProvingContext<CpuBackend<SC>>,
        lambda: SC::EF,
    ) -> Vec<UnivariatePoly<SC::EF>> {
        self.round0_setup(lambda);
        let l_skip = self.l_skip;
        let raws = self.round0_raw(ctx);
        let per_trace = self
            .eval_helpers
            .par_iter()
            .zip(raws)
            .enumerate()
            .map(|(trace_idx, (helper, (q, [mut numer, denom])))| {
                let trace_ctx = &ctx.per_trace[trace_idx].1;
                let log_height = log2_strict_usize(trace_ctx.height());
                let d = helper.constraint_degree as usize;
                let zerocheck = if d == 0 {
                    UnivariatePoly::new(vec![])
                } else {
                    let sp_0_deg = sumcheck_round0_deg(l_skip, d);
                    let coeffs = (0..=sp_0_deg)
                        .map(|i| {
                            let mut c = -*q.coeffs().get(i).unwrap_or(&SC::EF::ZERO);
                            if i >= 1 << l_skip {
                                c += q.coeffs()[i - (1 << l_skip)];
                            }
                            c
                        })
                        .collect_vec();
                    debug_assert_eq!(
                        coeffs.iter().step_by(1 << l_skip).copied().sum::<SC::EF>(),
                        SC::EF::ZERO,
                        "Zerocheck sum is not zero for air_id: {}",
                        ctx.per_trace[trace_idx].0
                    );
                    UnivariatePoly::new(coeffs)
                };
                if !helper.interactions.is_empty() {
                    let norm_factor_denom = 1 << l_skip.saturating_sub(log_height);
                    let norm_factor = SC::F::from_usize(norm_factor_denom).inverse();
                    for p in numer.coeffs_mut() {
                        *p *= norm_factor;
                    }
                }
                (zerocheck, [numer, denom])
            })
            .collect::<Vec<_>>();
        let mut logups = Vec::with_capacity(2 * per_trace.len());
        let mut zerochecks = Vec::with_capacity(per_trace.len());
        for (zerocheck, logup) in per_trace {
            logups.extend(logup);
            zerochecks.push(zerocheck);
        }
        let polys: Vec<_> = logups.into_iter().chain(zerochecks).collect();
        if metal::check_enabled() {
            let reference = self.sumcheck_uni_round0_polys_reference(ctx, lambda);
            assert_eq!(
                polys.len(),
                reference.len(),
                "logup_zerocheck_round0_check: count"
            );
            for (i, (got, want)) in zip(&polys, &reference).enumerate() {
                assert!(
                    got.coeffs() == want.coeffs(),
                    "logup_zerocheck_round0_check: polynomial {i} differs"
                );
            }
            debug!("logup_zerocheck_round0_check: fused matches the original");
        }
        polys
    }

    /// Every trace's round-0 sums `(q, [numer, denom])`: the GPU for the large traces it takes
    /// (while the CPU does the others), the fused pass or the original code for the rest.
    fn round0_raw(&self, ctx: &ProvingContext<CpuBackend<SC>>) -> Vec<RawRound0<SC::EF>> {
        let l_skip = self.l_skip;
        let cpu = |trace_idx: usize| -> RawRound0<SC::EF> {
            let helper = &self.eval_helpers[trace_idx];
            let trace_ctx = &ctx.per_trace[trace_idx].1;
            let n_lift = log2_strict_usize(trace_ctx.height()).saturating_sub(l_skip);
            let eq_xi = self.eq_level(n_lift, n_lift);
            let eq_3bs = &self.eq_3b_per_trace[trace_idx];
            let d = helper.constraint_degree as usize;
            let parts = helper
                .preprocessed_trace
                .into_iter()
                .chain(trace_ctx.cached_mains.iter().map(|cd| &cd.trace))
                .chain(iter::once(&trace_ctx.common_main))
                .collect_vec();
            let fused_polys = helper.program.as_ref().and_then(|prog| {
                fused::round0_trace(
                    prog,
                    l_skip,
                    &parts,
                    eq_xi,
                    d,
                    &self.lambda_pows,
                    eq_3bs,
                    &self.beta_pows,
                )
            });
            fused::count_round0(fused_polys.is_some());
            fused_polys.unwrap_or_else(|| self.round0_trace_original(ctx, trace_idx))
        };
        let num_traces = self.eval_helpers.len();

        // Large traces with a compiled program: the GPU, with its tables from the program.
        let min_rows = metal::zerocheck_min_rows();
        let (gpu_in, finish): (Vec<_>, Vec<_>) = (0..num_traces)
            .map(|t| {
                let helper = &self.eval_helpers[t];
                let trace_ctx = &ctx.per_trace[t].1;
                let height = MatrixDimensions::height(&trace_ctx.common_main);
                let prog = helper.program.as_ref().filter(|_| height >= min_rows);
                let parts = helper
                    .preprocessed_trace
                    .into_iter()
                    .chain(trace_ctx.cached_mains.iter().map(|cd| &cd.trace))
                    .chain(iter::once(&trace_ctx.common_main))
                    .collect_vec();
                let widths = parts.iter().map(|m| m.width).collect_vec();
                let built = prog.and_then(|prog| {
                    fused::round0_gpu_program(
                        prog,
                        l_skip,
                        &widths,
                        height,
                        helper.constraint_degree as usize,
                        &self.lambda_pows,
                        &self.eq_3b_per_trace[t],
                        &self.beta_pows,
                    )
                });
                match built {
                    Some((program, finish)) => {
                        let n_lift = log2_strict_usize(height).saturating_sub(l_skip);
                        let trace = metal::Round0Trace {
                            parts: parts
                                .iter()
                                .map(|m| (m.values.as_slice(), m.width))
                                .collect(),
                            height,
                            eq: self.eq_level(n_lift, n_lift),
                            program,
                        };
                        (Some(trace), Some(finish))
                    }
                    None => (None, None),
                }
            })
            .unzip();
        let tried = gpu_in.iter().map(Option::is_some).collect_vec();
        if !tried.contains(&true) {
            return (0..num_traces).into_par_iter().map(cpu).collect();
        }
        let (gpu_out, mut raws) = std::thread::scope(|scope| {
            let job = scope.spawn(|| metal::zerocheck_round0(&gpu_in));
            let raws = (0..num_traces)
                .into_par_iter()
                .map(|t| (!tried[t]).then(|| cpu(t)))
                .collect::<Vec<_>>();
            (job.join().expect("the GPU round 0 does not panic"), raws)
        });
        // The traces the GPU took are finished here; the ones it declined or failed on run on
        // the CPU now.
        let l = 1usize << l_skip;
        let declined = (0..num_traces)
            .filter(|&t| tried[t] && gpu_out[t].is_none())
            .collect_vec();
        for t in (0..num_traces).filter(|&t| tried[t]) {
            let (Some(acc), Some(f)) = (&gpu_out[t], &finish[t]) else {
                continue;
            };
            fused::count_round0(true);
            raws[t] = Some(fused::round0_finish::<SC::F, SC::EF>(
                l_skip,
                self.eval_helpers[t].constraint_degree as usize,
                f.n_zc,
                f.n_lu,
                f.has_logup,
                f.consts,
                |c, z, kind| acc[(c * l + z) * 3 + kind],
            ));
        }
        let redo = declined
            .into_par_iter()
            .map(|t| (t, cpu(t)))
            .collect::<Vec<_>>();
        for (t, raw) in redo {
            raws[t] = Some(raw);
        }
        raws.into_iter().map(|raw| raw.unwrap()).collect()
    }

    /// The challenge-dependent tables of round 0 (as the original code computes them).
    fn round0_setup(&mut self, lambda: SC::EF) {
        let n_logup = self.n_logup;
        let l_skip = self.l_skip;
        let xi = &self.xi;
        self.lambda_pows = lambda.powers().take(self.max_num_constraints).collect_vec();

        self.eq_3b_per_trace = self
            .eval_helpers
            .par_iter()
            .zip(&self.n_per_trace)
            .enumerate()
            .map(|(trace_idx, (helper, &n))| {
                let n_lift = n.max(0) as usize;
                if helper.interactions.is_empty() {
                    return vec![];
                }
                let mut b_vec = vec![SC::F::ZERO; n_logup - n_lift];
                (0..helper.interactions.len())
                    .map(|i| {
                        let stacked_idx =
                            self.interactions_layout.get(trace_idx, i).unwrap().row_idx;
                        debug_assert!(stacked_idx.trailing_zeros() as usize >= n_lift + l_skip);
                        let mut b_int = stacked_idx >> (l_skip + n_lift);
                        for b in &mut b_vec {
                            *b = SC::F::from_bool(b_int & 1 == 1);
                            b_int >>= 1;
                        }
                        eval_eq_mle(&xi[l_skip + n_lift..l_skip + n_logup], &b_vec)
                    })
                    .collect_vec()
            })
            .collect::<Vec<_>>();

        // One tree per distinct height.
        let mut n_lifts = self
            .n_per_trace
            .iter()
            .map(|&n| n.max(0) as usize)
            .collect_vec();
        n_lifts.sort_unstable();
        n_lifts.dedup();
        let built = n_lifts
            .par_iter()
            .map(|&n| (n, eq_tree(&xi[l_skip..l_skip + n])))
            .collect::<Vec<_>>();
        let mut trees = vec![vec![]; n_lifts.last().map_or(0, |&n| n + 1)];
        for (n, tree) in built {
            trees[n] = tree;
        }
        self.eq_trees = trees;
    }

    /// Level `level` of the eq tree of height `n_lift` (`2^level` weights).
    fn eq_level(&self, n_lift: usize, level: usize) -> &[SC::EF] {
        &self.eq_trees[n_lift][(1 << level) - 1..(2 << level) - 1]
    }

    /// One trace's round-0 sums by the original code, before the zerocheck post-processing and
    /// the numerator's normalization: `(q, [numer, denom])`.
    fn round0_trace_original(
        &self,
        ctx: &ProvingContext<CpuBackend<SC>>,
        trace_idx: usize,
    ) -> (UnivariatePoly<SC::EF>, [UnivariatePoly<SC::EF>; 2]) {
        let l_skip = self.l_skip;
        let helper = &self.eval_helpers[trace_idx];
        let trace_ctx = &ctx.per_trace[trace_idx].1;
        let n_lift = log2_strict_usize(trace_ctx.height()).saturating_sub(l_skip);
        let rm_mats = helper.view_mats_rowmaj(trace_ctx);
        let eq_xi = self.eq_level(n_lift, n_lift);
        let sels_cm = &selector_matrix::<SC::F>(l_skip, self.n_per_trace[trace_idx]);
        let constraint_deg = helper.constraint_degree as usize;
        let q = if constraint_deg == 0 {
            UnivariatePoly::new(vec![])
        } else {
            sumcheck_uni_round0_zerocheck_packed::<SC>(
                l_skip,
                n_lift,
                constraint_deg - 1,
                &rm_mats,
                sels_cm,
                helper,
                eq_xi,
                &self.lambda_pows,
            )
        };
        if helper.interactions.is_empty() {
            return (q, [(); 2].map(|_| UnivariatePoly::new(vec![])));
        }
        let eq_3bs = &self.eq_3b_per_trace[trace_idx];
        let [numer, denom] = sumcheck_uni_round0_batch::<SC::F, SC::EF, _, 2>(
            l_skip,
            n_lift,
            constraint_deg,
            &rm_mats,
            sels_cm,
            |_z, x, row_parts| {
                let eq = eq_xi[x];
                let [numer, denom] = helper.acc_interactions(row_parts, &self.beta_pows, eq_3bs);
                [eq * numer, eq * denom]
            },
        );
        (q, [numer, denom])
    }

    /// The original round-0 code, kept for `OPENVM_METAL_CHECK=1` and as the reference of the
    /// fused pass.
    pub fn sumcheck_uni_round0_polys_reference(
        &mut self,
        ctx: &ProvingContext<CpuBackend<SC>>,
        lambda: SC::EF,
    ) -> Vec<UnivariatePoly<SC::EF>> {
        self.round0_setup(lambda);
        let l_skip = self.l_skip;
        let sels_base = self
            .n_per_trace
            .iter()
            .map(|&n| selector_matrix::<SC::F>(l_skip, n))
            .collect_vec();

        // Zerocheck round 0 — uses batch DFT from row-major data
        let sp_0_zerochecks = self
            .eval_helpers
            .par_iter()
            .enumerate()
            .map(|(trace_idx, helper)| {
                let trace_ctx = &ctx.per_trace[trace_idx].1;
                let n_lift = log2_strict_usize(trace_ctx.height()).saturating_sub(l_skip);
                let rm_mats = helper.view_mats_rowmaj(trace_ctx);
                let eq_xi = self.eq_level(n_lift, n_lift);
                let sels_cm = &sels_base[trace_idx];

                let constraint_deg = helper.constraint_degree as usize;
                if constraint_deg == 0 {
                    return UnivariatePoly::new(vec![]);
                }
                let num_cosets = constraint_deg - 1;
                let q = sumcheck_uni_round0_zerocheck_packed::<SC>(
                    l_skip,
                    n_lift,
                    num_cosets,
                    &rm_mats,
                    sels_cm,
                    helper,
                    eq_xi,
                    &self.lambda_pows,
                );
                let sp_0_deg = sumcheck_round0_deg(l_skip, constraint_deg);
                let coeffs = (0..=sp_0_deg)
                    .map(|i| {
                        let mut c = -*q.coeffs().get(i).unwrap_or(&SC::EF::ZERO);
                        if i >= 1 << l_skip {
                            c += q.coeffs()[i - (1 << l_skip)];
                        }
                        c
                    })
                    .collect_vec();
                debug_assert_eq!(
                    coeffs.iter().step_by(1 << l_skip).copied().sum::<SC::EF>(),
                    SC::EF::ZERO,
                    "Zerocheck sum is not zero for air_id: {}",
                    ctx.per_trace[trace_idx].0
                );
                UnivariatePoly::new(coeffs)
            })
            .collect::<Vec<_>>();

        // Logup round 0 — uses batch DFT from row-major data
        let sp_0_logups = self
            .eval_helpers
            .par_iter()
            .enumerate()
            .flat_map(|(trace_idx, helper)| {
                if helper.interactions.is_empty() {
                    return [(); 2].map(|_| UnivariatePoly::new(vec![]));
                }
                let trace_ctx = &ctx.per_trace[trace_idx].1;
                let log_height = log2_strict_usize(trace_ctx.height());
                let n_lift = log_height.saturating_sub(l_skip);
                let rm_mats = helper.view_mats_rowmaj(trace_ctx);
                let eq_xi = self.eq_level(n_lift, n_lift);
                let eq_3bs = &self.eq_3b_per_trace[trace_idx];
                let sels_cm = &sels_base[trace_idx];
                let norm_factor_denom = 1 << l_skip.saturating_sub(log_height);
                let norm_factor = SC::F::from_usize(norm_factor_denom).inverse();

                let [mut numer, denom] = sumcheck_uni_round0_batch::<SC::F, SC::EF, _, 2>(
                    l_skip,
                    n_lift,
                    helper.constraint_degree as usize,
                    &rm_mats,
                    sels_cm,
                    |_z, x, row_parts| {
                        let eq = eq_xi[x];
                        let [numer, denom] =
                            helper.acc_interactions(row_parts, &self.beta_pows, eq_3bs);
                        [eq * numer, eq * denom]
                    },
                );
                for p in numer.coeffs_mut() {
                    *p *= norm_factor;
                }
                [numer, denom]
            })
            .collect::<Vec<_>>();

        sp_0_logups.into_iter().chain(sp_0_zerochecks).collect()
    }

    /// Fold PLE evaluations using randomness r_0.
    /// Reads directly from row-major matrices via barycentric interpolation,
    /// avoiding the O(n*m) transpose to col-major (saves ~3s for keccakf).
    pub fn fold_ple_evals(&mut self, ctx: &ProvingContext<CpuBackend<SC>>, r_0: SC::EF) {
        let l_skip = self.l_skip;
        let check = metal::check_enabled();
        let weights = ple_weights::<SC::F, SC::EF>(l_skip, r_0);
        self.r_history = vec![r_0];
        // Large traces with a compiled program: folded on the GPU into column-major buffers.
        let mut gpu_eval = vec![None; self.eval_helpers.len()];
        let gpu_in: Vec<Option<metal::ZcTrace<'_, SC::F, SC::EF>>> =
            zip(&self.eval_helpers, &ctx.per_trace)
                .enumerate()
                .map(|(t, (helper, (_, trace_ctx)))| {
                    let prog = helper.program.as_ref()?;
                    let mats = helper.view_mats_rowmaj(trace_ctx);
                    let widths = mats.iter().map(|(rm, _)| rm.width).collect_vec();
                    let program = fused::gpu_program(
                        prog,
                        helper.needs_next,
                        &widths,
                        self.constraint_degree,
                        &self.lambda_pows,
                        &self.eq_3b_per_trace[t],
                        &self.beta_pows,
                    )
                    .map(|(program, consts)| {
                        gpu_eval[t] = Some((program.n_x, consts));
                        program
                    });
                    Some(metal::ZcTrace {
                        mats: mats
                            .into_iter()
                            .map(|(rm, rot)| metal::ZcMat {
                                values: &rm.values,
                                width: rm.width,
                                rot,
                            })
                            .collect(),
                        height: MatrixDimensions::height(&trace_ctx.common_main),
                        program,
                    })
                })
                .collect();
        self.gpu = metal::zerocheck_fold_ple(l_skip, &gpu_in, &weights, &self.eq_trees);
        drop(gpu_in);
        self.gpu_eval = gpu_eval;
        self.on_gpu = (0..self.eval_helpers.len())
            .map(|t| self.gpu.as_ref().is_some_and(|g| g.is_resident(t)))
            .collect();
        let on_gpu = &self.on_gpu;
        self.mat_evals_per_trace = self
            .eval_helpers
            .par_iter()
            .zip(ctx.per_trace.par_iter())
            .enumerate()
            .map(|(t, (helper, (_, trace_ctx)))| {
                if on_gpu[t] && !check {
                    return vec![];
                }
                let rm_mats = helper.view_mats_rowmaj(trace_ctx);
                rm_mats
                    .into_iter()
                    .map(|(rm, is_rot)| fold_ple_evals_rowmajor(l_skip, rm, is_rot, &weights))
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        if check {
            for t in (0..on_gpu.len()).filter(|&t| on_gpu[t]) {
                self.check_gpu_trace(t, "PLE fold");
            }
        }
        self.sels_per_trace = self
            .n_per_trace
            .iter()
            .map(|&n| Sels::fold_ple(l_skip, n, &weights))
            .collect();
        if metal::check_enabled() {
            for (&n, sels) in zip(&self.n_per_trace, &self.sels_per_trace) {
                let base = selector_matrix::<SC::F>(l_skip, n);
                let want = fold_ple_evals_rowmajor(l_skip, &base, false, &weights);
                assert!(
                    want.values == sels.matrix(want.values.len() / 3).values,
                    "fold_ple_check: closed-form selectors differ"
                );
            }
        }
        let eq_r0 = eval_eq_uni(l_skip, self.xi[0], r_0);
        let eq_sharp_r0 = eval_eq_sharp_uni(&self.omega_skip_pows, &self.xi[..l_skip], r_0);
        self.eq_ns.push(eq_r0);
        self.eq_sharp_ns.push(eq_sharp_r0);
        self.handoff_small(ctx, 0);
    }

    /// The MLE-round evaluations: the fused pass ([`fused`]) for every trace it accepts, the
    /// original code for the rest. `OPENVM_METAL_CHECK=1` compares them, and the tail values,
    /// with [`Self::sumcheck_polys_eval_reference`].
    pub fn sumcheck_polys_eval(
        &mut self,
        ctx: &ProvingContext<CpuBackend<SC>>,
        round: usize,
        r_prev: SC::EF,
    ) -> Vec<Vec<SC::EF>> {
        let check = metal::check_enabled().then(|| {
            let tilde = (
                self.zerocheck_tilde_evals.clone(),
                self.logup_tilde_evals.clone(),
            );
            let reference = self.sumcheck_polys_eval_reference(round, r_prev);
            let after = (
                take(&mut self.zerocheck_tilde_evals),
                take(&mut self.logup_tilde_evals),
            );
            (self.zerocheck_tilde_evals, self.logup_tilde_evals) = tilde;
            (reference, after)
        });
        let sp_deg = self.constraint_degree;
        let num_traces = self.on_gpu.len();
        // Traces the GPU evaluates (the CPU evaluates the others meanwhile).
        let gpu_mode = self.gpu.as_ref().is_some_and(|gpu| gpu.eval_ready());
        let on_gpu = (0..num_traces)
            .map(|t| gpu_mode && self.on_gpu[t] && self.gpu_eval[t].is_some())
            .collect_vec();
        let per_trace = if on_gpu.contains(&true) {
            let mut gpu = self.gpu.take().unwrap();
            let sels = self
                .sels_per_trace
                .iter()
                .map(|s| [s.first, s.last])
                .collect_vec();
            let (out, mut per_trace) = std::thread::scope(|scope| {
                let job = scope.spawn(|| gpu.eval_round(&sels));
                let cpu = self.eval_cpu_pass(round, r_prev, &on_gpu);
                (job.join().expect("the GPU round does not panic"), cpu)
            });
            self.gpu = Some(gpu);
            match out {
                Ok(mut sums) => {
                    for t in (0..num_traces).filter(|&t| on_gpu[t]) {
                        let (n_x, consts) = self.gpu_eval[t].unwrap();
                        let sums = sums[t].take().expect("the GPU evaluated the trace");
                        let [zc, mut numer, denom] =
                            fused::mle_finish::<SC::F, SC::EF>(n_x, sp_deg, consts, |x, kind| {
                                sums[x][kind]
                            });
                        fused::count_mle(true);
                        per_trace[t] = if self.eval_helpers[t].interactions.is_empty() {
                            (zc, [vec![SC::EF::ZERO; sp_deg], vec![SC::EF::ZERO; sp_deg]])
                        } else {
                            let norm_factor_denom = 1 << (-self.n_per_trace[t]).max(0);
                            let norm_factor = SC::F::from_usize(norm_factor_denom).inverse();
                            for p in &mut numer {
                                *p *= norm_factor;
                            }
                            (zc, [numer, denom])
                        };
                    }
                }
                Err(_) => {
                    self.rebuild_on_cpu(ctx);
                    let mut redo = self.eval_cpu_pass(
                        round,
                        r_prev,
                        &on_gpu.iter().map(|&g| !g).collect_vec(),
                    );
                    for t in (0..num_traces).filter(|&t| on_gpu[t]) {
                        per_trace[t] = take(&mut redo[t]);
                    }
                }
            }
            per_trace
        } else {
            self.eval_cpu_pass(round, r_prev, &on_gpu)
        };
        let mut logups = Vec::with_capacity(2 * per_trace.len());
        let mut zerochecks = Vec::with_capacity(per_trace.len());
        for (zc, logup) in per_trace {
            logups.extend(logup);
            zerochecks.push(zc);
        }
        let evals: Vec<Vec<SC::EF>> = logups.into_iter().chain(zerochecks).collect();
        if let Some((reference, (zc_tilde, logup_tilde))) = check {
            assert!(
                evals == reference,
                "logup_zerocheck_mle_check: round {round} evaluations differ"
            );
            assert!(
                self.zerocheck_tilde_evals == zc_tilde && self.logup_tilde_evals == logup_tilde,
                "logup_zerocheck_mle_check: round {round} tail values differ"
            );
        }
        evals
    }

    /// The CPU evaluation of one round for the traces with `skip[t] == false` (the others give
    /// empty values), on the CPU matrices or, for a GPU trace, the GPU's columns.
    fn eval_cpu_pass(
        &mut self,
        round: usize,
        r_prev: SC::EF,
        skip: &[bool],
    ) -> Vec<TraceEval<SC::EF>> {
        let sp_deg = self.constraint_degree;
        let eq_r_acc = self.eq_ns.last().copied();
        let eq_sharp_r_acc = self.eq_sharp_ns.last().copied();
        let lambda_pows = &self.lambda_pows;
        let beta_pows = &self.beta_pows;
        let eq_trees = &self.eq_trees;
        let blocks = (0..self.on_gpu.len())
            .map(|t| {
                self.gpu
                    .as_ref()
                    .filter(|_| self.on_gpu[t] && !skip[t])
                    .and_then(|gpu| gpu.block(t))
            })
            .collect_vec();
        izip!(
            &self.eval_helpers,
            &mut self.zerocheck_tilde_evals,
            &mut self.logup_tilde_evals,
            &self.n_per_trace,
            &self.mat_evals_per_trace,
            &self.sels_per_trace,
            &self.eq_3b_per_trace,
            &blocks,
            skip
        )
        .collect_vec()
        .into_par_iter()
        .map(
            |(helper, zc_tilde, logup_tilde, &n, mats, sels, eq_3bs, block, &skip)| {
                if skip {
                    return Default::default();
                }
                let n_lift = n.max(0) as usize;
                let has_logup = !helper.interactions.is_empty();
                let norm_factor_denom = 1 << (-n).max(0);
                let norm_factor = SC::F::from_usize(norm_factor_denom).inverse();
                if round > n_lift {
                    if round == n_lift + 1 {
                        // Height is 1 — extract single row as Vec
                        let parts: Vec<Vec<SC::EF>> = iter::once(sels.row().to_vec())
                            .chain(mats.iter().map(|mat| mat.values.to_vec()))
                            .collect();
                        *zc_tilde = eq_r_acc.unwrap() * helper.acc_constraints(&parts, lambda_pows);
                        if has_logup {
                            *logup_tilde = helper
                                .acc_interactions(&parts, beta_pows, eq_3bs)
                                .map(|x| eq_sharp_r_acc.unwrap() * x);
                            logup_tilde[0] *= norm_factor;
                        }
                    } else {
                        *zc_tilde *= r_prev;
                        if has_logup {
                            for x in logup_tilde.iter_mut() {
                                *x *= r_prev;
                            }
                        }
                    }
                    let logup = if has_logup {
                        logup_tilde.map(|tilde_eval| vec![tilde_eval])
                    } else {
                        [vec![SC::EF::ZERO; sp_deg], vec![SC::EF::ZERO; sp_deg]]
                    };
                    return (vec![*zc_tilde], logup);
                }
                let log_num_y = n_lift - round;
                let num_y = 1 << log_num_y;
                let eq_xi = tree_level(&eq_trees[n_lift], log_num_y);
                let mat_refs = match block {
                    Some(block) => EfMat::from_block(block),
                    None => mats.iter().map(EfMat::row_major).collect_vec(),
                };
                let fused_evals = helper.program.as_ref().and_then(|prog| {
                    fused::mle_trace(
                        prog,
                        &mat_refs,
                        sels,
                        helper.needs_next,
                        eq_xi,
                        num_y,
                        sp_deg,
                        lambda_pows,
                        eq_3bs,
                        beta_pows,
                    )
                });
                fused::count_mle(fused_evals.is_some());
                let (zc, [mut numer, denom]) = match fused_evals {
                    Some([zc, numer, denom]) => (zc, [numer, denom]),
                    None => {
                        // A GPU trace the fused pass refuses: the original code, on a row-major
                        // copy.
                        let gpu_mats: Vec<RowMajorMatrix<SC::EF>> = match block {
                            Some(block) => EfMat::from_block(block)
                                .iter()
                                .map(EfMat::to_row_major)
                                .collect(),
                            None => vec![],
                        };
                        let mats = if block.is_some() { &gpu_mats } else { mats };
                        let sels_matrix = sels.matrix(2 * num_y);
                        let parts_vec: Vec<&RowMajorMatrix<SC::EF>> =
                            iter::once(&sels_matrix).chain(mats.iter()).collect();
                        let [zc] = crate::row_major_ops::sumcheck_round_poly_evals_rm(
                            log_num_y + 1,
                            sp_deg,
                            &parts_vec,
                            |_x, y, row_parts| {
                                let eq = eq_xi[y];
                                [eq * helper.acc_constraints(row_parts, lambda_pows)]
                            },
                        );
                        let logup = if has_logup {
                            crate::row_major_ops::sumcheck_round_poly_evals_rm(
                                log_num_y + 1,
                                sp_deg,
                                &parts_vec,
                                |_x, y, row_parts| {
                                    let eq = eq_xi[y];
                                    helper
                                        .acc_interactions(row_parts, beta_pows, eq_3bs)
                                        .map(|eval| eq * eval)
                                },
                            )
                        } else {
                            [vec![], vec![]]
                        };
                        (zc, logup)
                    }
                };
                if !has_logup {
                    return (zc, [vec![SC::EF::ZERO; sp_deg], vec![SC::EF::ZERO; sp_deg]]);
                }
                for p in &mut numer {
                    *p *= norm_factor;
                }
                (zc, [numer, denom])
            },
        )
        .collect::<Vec<_>>()
    }

    /// The original MLE-round code, kept for `OPENVM_METAL_CHECK=1` and as the reference of the
    /// fused pass.
    pub fn sumcheck_polys_eval_reference(
        &mut self,
        round: usize,
        r_prev: SC::EF,
    ) -> Vec<Vec<SC::EF>> {
        let sp_deg = self.constraint_degree;
        let eq_trees = &self.eq_trees;
        let sp_zerocheck_evals: Vec<Vec<SC::EF>> = izip!(
            &self.eval_helpers,
            &mut self.zerocheck_tilde_evals,
            &self.n_per_trace,
            &self.mat_evals_per_trace,
            &self.sels_per_trace
        )
        .map(|(helper, tilde_eval, &n, mats, sels)| {
            let n_lift = n.max(0) as usize;
            if round > n_lift {
                if round == n_lift + 1 {
                    // Height is 1 — extract single row as Vec
                    let parts: Vec<Vec<SC::EF>> = iter::once(sels.row().to_vec())
                        .chain(mats.iter().map(|mat| mat.values.to_vec()))
                        .collect();
                    let eq_r_acc = *self.eq_ns.last().unwrap();
                    *tilde_eval = eq_r_acc * helper.acc_constraints(&parts, &self.lambda_pows);
                } else {
                    *tilde_eval *= r_prev;
                };
                vec![*tilde_eval]
            } else {
                let log_num_y = n_lift - round;
                let num_y = 1 << log_num_y;
                let eq_xi = tree_level(&eq_trees[n_lift], log_num_y);
                let sels_matrix = sels.matrix(2 * num_y);
                let parts_vec: Vec<&RowMajorMatrix<SC::EF>> =
                    iter::once(&sels_matrix).chain(mats.iter()).collect();
                let [s] = crate::row_major_ops::sumcheck_round_poly_evals_rm(
                    log_num_y + 1,
                    sp_deg,
                    &parts_vec,
                    |_x, y, row_parts| {
                        let eq = eq_xi[y];
                        let constraint_eval = helper.acc_constraints(row_parts, &self.lambda_pows);
                        [eq * constraint_eval]
                    },
                );
                s
            }
        })
        .collect();

        let sp_logup_evals: Vec<Vec<SC::EF>> = izip!(
            &self.eval_helpers,
            &mut self.logup_tilde_evals,
            &self.n_per_trace,
            &self.mat_evals_per_trace,
            &self.sels_per_trace,
            &self.eq_3b_per_trace
        )
        .flat_map(|(helper, tilde_eval, &n, mats, sels, eq_3bs)| {
            if helper.interactions.is_empty() {
                return [vec![SC::EF::ZERO; sp_deg], vec![SC::EF::ZERO; sp_deg]];
            }
            let n_lift = n.max(0) as usize;
            let norm_factor_denom = 1 << (-n).max(0);
            let norm_factor = SC::F::from_usize(norm_factor_denom).inverse();
            if round > n_lift {
                if round == n_lift + 1 {
                    // Height is 1 — extract single row as Vec
                    let parts: Vec<Vec<SC::EF>> = iter::once(sels.row().to_vec())
                        .chain(mats.iter().map(|mat| mat.values.to_vec()))
                        .collect();
                    let eq_sharp_r_acc = *self.eq_sharp_ns.last().unwrap();
                    *tilde_eval = helper
                        .acc_interactions(&parts, &self.beta_pows, eq_3bs)
                        .map(|x| eq_sharp_r_acc * x);
                    tilde_eval[0] *= norm_factor;
                } else {
                    for x in tilde_eval.iter_mut() {
                        *x *= r_prev;
                    }
                };
                tilde_eval.map(|tilde_eval| vec![tilde_eval])
            } else {
                let log_num_y = n_lift - round;
                let num_y = 1 << log_num_y;
                let sels_matrix = sels.matrix(2 * num_y);
                let parts_vec: Vec<&RowMajorMatrix<SC::EF>> =
                    iter::once(&sels_matrix).chain(mats.iter()).collect();
                let eq_xi = tree_level(&eq_trees[n_lift], log_num_y);
                let [mut numer, denom] = crate::row_major_ops::sumcheck_round_poly_evals_rm(
                    log_num_y + 1,
                    sp_deg,
                    &parts_vec,
                    |_x, y, row_parts| {
                        let eq = eq_xi[y];
                        helper
                            .acc_interactions(row_parts, &self.beta_pows, eq_3bs)
                            .map(|eval| eq * eval)
                    },
                );
                for p in &mut numer {
                    *p *= norm_factor;
                }
                [numer, denom]
            }
        })
        .collect();

        sp_logup_evals
            .into_iter()
            .chain(sp_zerocheck_evals)
            .collect()
    }

    /// `OPENVM_METAL_CHECK=1`: the GPU's folded trace `t` against the CPU copy, value by value.
    fn check_gpu_trace(&self, t: usize, what: &str) {
        let got = self.gpu.as_ref().unwrap().read_row_major(t).unwrap();
        let want = &self.mat_evals_per_trace[t];
        assert_eq!(got.len(), want.len(), "zerocheck_gpu_check: {what}: views");
        for (v, ((values, width), want)) in zip(&got, want).enumerate() {
            assert!(
                *width == want.width && *values == want.values,
                "zerocheck_gpu_check: {what}: trace {t} view {v} differs"
            );
        }
    }

    /// Moves every GPU trace with at most `2^handoff_log` rows left after `round` folds to the
    /// CPU matrices: the last rounds are too small for a command buffer each.
    fn handoff_small(&mut self, ctx: &ProvingContext<CpuBackend<SC>>, round: usize) {
        let check = metal::check_enabled();
        let limit = round.saturating_add(metal::zerocheck_handoff_log());
        for t in 0..self.on_gpu.len() {
            if !self.on_gpu[t] || (self.n_per_trace[t].max(0) as usize) > limit {
                continue;
            }
            if check {
                self.check_gpu_trace(t, "hand-off");
            } else {
                let Some(rows) = self.gpu.as_ref().unwrap().read_row_major(t) else {
                    self.rebuild_on_cpu(ctx);
                    return;
                };
                self.mat_evals_per_trace[t] = rows
                    .into_iter()
                    .map(|(values, width)| RowMajorMatrix::new(values, width))
                    .collect();
            }
            self.on_gpu[t] = false;
            if let Some(gpu) = self.gpu.as_mut() {
                gpu.release(t);
            }
        }
        if self.gpu.is_some() && !self.on_gpu.contains(&true) {
            self.gpu = None;
        }
    }

    /// The GPU failed: rebuild the folded traces it still held on the CPU from the traces and
    /// `r_0, r_1, ..` (the folds done so far), and carry on there.
    fn rebuild_on_cpu(&mut self, ctx: &ProvingContext<CpuBackend<SC>>) {
        let l_skip = self.l_skip;
        if !metal::check_enabled() {
            let weights = ple_weights::<SC::F, SC::EF>(l_skip, self.r_history[0]);
            let rs = &self.r_history[1..];
            let on_gpu = &self.on_gpu;
            let rebuilt = zip(&self.eval_helpers, &ctx.per_trace)
                .enumerate()
                .filter(|&(t, _)| on_gpu[t])
                .collect_vec()
                .into_par_iter()
                .map(|(t, (helper, (_, trace_ctx)))| {
                    let mut mats = helper
                        .view_mats_rowmaj(trace_ctx)
                        .into_iter()
                        .map(|(rm, rot)| fold_ple_evals_rowmajor(l_skip, rm, rot, &weights))
                        .collect_vec();
                    for &r in rs {
                        mats = crate::row_major_ops::batch_fold_mle_evals_rm(mats, r);
                    }
                    (t, mats)
                })
                .collect::<Vec<_>>();
            for (t, mats) in rebuilt {
                self.mat_evals_per_trace[t] = mats;
            }
        }
        self.on_gpu.fill(false);
        self.gpu = None;
    }

    pub fn fold_mle_evals(
        &mut self,
        ctx: &ProvingContext<CpuBackend<SC>>,
        round: usize,
        r_round: SC::EF,
    ) {
        // openvm-metal: `OPENVM_METAL_CHECK=1` compares every fold with the original one,
        // computed per trace just before its fold (no copy of the whole state).
        let check = metal::check_enabled();
        self.r_history.push(r_round);
        // The GPU folds with the next round's evaluation (one command buffer) unless a trace is
        // to be handed over now or the CPU copy is being compared.
        let limit = round.saturating_add(metal::zerocheck_handoff_log());
        let handoff_due = (0..self.on_gpu.len())
            .any(|t| self.on_gpu[t] && (self.n_per_trace[t].max(0) as usize) <= limit);
        let mut gpu = self.gpu.take();
        let defer = gpu
            .as_ref()
            .is_some_and(|gpu| gpu.eval_ready() && !handoff_due && !check);
        if defer {
            gpu.as_mut().unwrap().defer_fold(r_round);
        }
        let fold_now = !defer && gpu.is_some();
        let fold = |mats: Vec<RowMajorMatrix<SC::EF>>, what: &str| {
            let want = check.then(|| {
                mats.iter()
                    .map(|m| crate::row_major_ops::fold_mle_evals_rm_reference(m, r_round))
                    .collect_vec()
            });
            let got = crate::row_major_ops::batch_fold_mle_evals_rm(mats, r_round);
            if let Some(want) = want {
                for (g, w) in zip(&got, want) {
                    assert!(
                        g.width == w.width && g.values == w.values,
                        "fold_mle_check: round {round} {what} fold differs"
                    );
                }
            }
            got
        };
        let cpu_mats = take(&mut self.mat_evals_per_trace);
        let (gpu_failed, cpu_mats) = std::thread::scope(|scope| {
            let job = gpu
                .as_mut()
                .filter(|_| fold_now)
                .map(|gpu| scope.spawn(move || gpu.fold_mle(r_round).is_err()));
            let cpu_mats = cpu_mats
                .into_par_iter()
                .map(|mats| fold(mats, "trace"))
                .collect::<Vec<_>>();
            let failed = job.is_some_and(|job| job.join().expect("the GPU fold does not panic"));
            (failed, cpu_mats)
        });
        self.mat_evals_per_trace = cpu_mats;
        self.gpu = gpu;
        if gpu_failed {
            self.rebuild_on_cpu(ctx);
        } else if check {
            for t in (0..self.on_gpu.len()).filter(|&t| self.on_gpu[t]) {
                self.check_gpu_trace(t, &format!("MLE fold, round {round}"));
            }
        }
        for (&n, sels) in zip(&self.n_per_trace, &mut self.sels_per_trace) {
            let n_lift = n.max(0) as usize;
            if round > n_lift {
                continue;
            }
            let rows = 2usize << (n_lift - round);
            let want = check.then(|| {
                crate::row_major_ops::fold_mle_evals_rm_reference(&sels.matrix(rows), r_round)
            });
            sels.fold(r_round);
            if let Some(want) = want {
                assert!(
                    want.values == sels.matrix(rows / 2).values,
                    "fold_mle_check: round {round} selector fold differs"
                );
            }
        }
        let xi = self.xi[self.l_skip + round - 1];
        let eq_r = eval_eq_mle(&[xi], &[r_round]);
        self.eq_ns.push(self.eq_ns[round - 1] * eq_r);
        self.eq_sharp_ns.push(self.eq_sharp_ns[round - 1] * eq_r);
        self.handoff_small(ctx, round);
    }

    pub fn into_column_openings(
        &mut self,
        ctx: &ProvingContext<CpuBackend<SC>>,
    ) -> Vec<Vec<Vec<SC::EF>>> {
        self.handoff_small(ctx, usize::MAX);
        self.gpu = None;
        let num_airs_present = self.mat_evals_per_trace.len();
        let mut column_openings = Vec::with_capacity(num_airs_present);
        for (helper, mut mat_evals) in self
            .eval_helpers
            .iter()
            .zip(take(&mut self.mat_evals_per_trace))
        {
            // All matrices have height 1 at this point — values IS the single row
            let openings_of_air: Vec<Vec<SC::EF>> = if helper.needs_next {
                let common_main_rot = mat_evals.pop().unwrap();
                let common_main = mat_evals.pop().unwrap();
                iter::once(&[common_main, common_main_rot] as &[_])
                    .chain(mat_evals.chunks_exact(2))
                    .map(|pair| {
                        pair[0]
                            .values
                            .iter()
                            .zip(pair[1].values.iter())
                            .flat_map(|(&claim, &claim_rot)| [claim, claim_rot])
                            .collect_vec()
                    })
                    .collect_vec()
            } else {
                let common_main = mat_evals.pop().unwrap();
                iter::once(common_main)
                    .chain(mat_evals.into_iter())
                    .map(|mat| mat.values)
                    .collect_vec()
            };
            column_openings.push(openings_of_air);
        }
        column_openings
    }
}

// ============================================================================
// openvm-metal: GKR input
// ============================================================================

/// Each row's `(count, denominator without alpha)` for every interaction of one trace: what the
/// CPU input build below evaluates.
fn interaction_rows<SC: StarkProtocolConfig>(
    prover: &LogupZerocheckRowMajor<'_, SC>,
    ctx: &ProvingContext<CpuBackend<SC>>,
    trace_idx: usize,
) -> Vec<Vec<(SC::F, SC::EF)>>
where
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
    CpuBackend<SC>: ProverBackend<Val = SC::F, Matrix = RowMajorMatrix<SC::F>>,
{
    let helper = &prover.eval_helpers[trace_idx];
    let trace_ctx = &ctx.per_trace[trace_idx].1;
    let mats = helper.view_mats_rowmaj(trace_ctx);
    let height = MatrixDimensions::height(&trace_ctx.common_main);
    (0..height)
        .into_par_iter()
        .map(|i| {
            let row_parts = RowMajorEvalHelper::<SC>::build_row_parts(&mats, i, height);
            helper.eval_interactions(&row_parts, &prover.beta_pows)
        })
        .collect()
}

/// openvm-metal: the GKR input with large traces evaluated on the GPU, written straight into the
/// pooled GKR input (see `prover::metal::logup_gkr_input`). The other traces are evaluated here,
/// as the CPU build does. `None`: build the input on the CPU.
fn metal_gkr_input<SC: StarkProtocolConfig>(
    prover: &LogupZerocheckRowMajor<'_, SC>,
    mpk: &DeviceMultiStarkProvingKey<CpuBackend<SC>>,
    ctx: &ProvingContext<CpuBackend<SC>>,
    len: usize,
    alpha: SC::EF,
) -> Option<GkrInputEvals<SC::EF>>
where
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
    CpuBackend<SC>: ProverBackend<Val = SC::F, Matrix = RowMajorMatrix<SC::F>>,
{
    let traces: Vec<LogupTrace<'_, SC::F>> = zip(&ctx.per_trace, &prover.eval_helpers)
        .map(|((air_idx, trace_ctx), helper)| LogupTrace {
            dag: &mpk.per_air[*air_idx].vk.symbolic_constraints,
            main: &trace_ctx.common_main.values,
            width: trace_ctx.common_main.width,
            height: MatrixDimensions::height(&trace_ctx.common_main),
            gpu_eligible: trace_ctx.cached_mains.is_empty() && !helper.has_preprocessed(),
        })
        .collect();
    let cpu_rows = |trace_idx: usize| interaction_rows(prover, ctx, trace_idx);
    let evals = metal::logup_gkr_input(
        len,
        &traces,
        &prover.interactions_layout,
        &prover.beta_pows,
        alpha,
        &cpu_rows,
    )?;
    if metal::check_enabled() {
        check_gkr_input(prover, ctx, &evals, alpha);
    }
    Some(evals)
}

/// `OPENVM_METAL_CHECK=1`: compares every fraction of a GPU-built input with the CPU evaluation,
/// trace by trace, and the padding with `(0, alpha)`. Panics at the first difference.
fn check_gkr_input<SC: StarkProtocolConfig>(
    prover: &LogupZerocheckRowMajor<'_, SC>,
    ctx: &ProvingContext<CpuBackend<SC>>,
    evals: &[Frac<SC::EF>],
    alpha: SC::EF,
) where
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
    CpuBackend<SC>: ProverBackend<Val = SC::F, Matrix = RowMajorMatrix<SC::F>>,
{
    let _span = info_span!("gkr_input_metal_check").entered();
    let layout = &prover.interactions_layout;
    let mut end = 0;
    for trace_idx in 0..ctx.per_trace.len() {
        let slices = layout
            .sorted_cols
            .iter()
            .filter(|(t, _, _)| *t == trace_idx)
            .collect_vec();
        if slices.is_empty() {
            continue;
        }
        let rows = interaction_rows(prover, ctx, trace_idx);
        let height = rows.len();
        for &&(_, i, s) in &slices {
            let slice_len = s.len(layout.l_skip());
            let norm_factor = SC::F::from_usize(slice_len / height).inverse();
            (0..slice_len).into_par_iter().for_each(|k| {
                let (numer, denom) = rows[k % height][i];
                let got = evals[s.row_idx + k];
                let p: SC::EF = (numer * norm_factor).into();
                assert!(
                    got.p == p && got.q == denom + alpha,
                    "gkr_input_metal_check: trace {trace_idx} interaction {i} fraction {k} differs"
                );
            });
            end = max(end, s.row_idx + slice_len);
        }
    }
    assert!(
        evals[end..]
            .par_iter()
            .all(|f| f.p == SC::EF::ZERO && f.q == alpha),
        "gkr_input_metal_check: padding differs"
    );
    info!(
        len = evals.len(),
        "gkr_input_metal_check: Metal matches CPU"
    );
}

// ============================================================================
// prove_zerocheck_and_logup
// ============================================================================

#[instrument(level = "info", skip_all)]
pub fn prove_zerocheck_and_logup<SC: StarkProtocolConfig, TS>(
    transcript: &mut TS,
    mpk: &DeviceMultiStarkProvingKey<CpuBackend<SC>>,
    ctx: &ProvingContext<CpuBackend<SC>>,
) -> Result<(GkrProof<SC>, BatchConstraintProof<SC>, Vec<SC::EF>), LogupZerocheckError>
where
    TS: FiatShamirTranscript<SC>,
    SC::F: TwoAdicField,
    SC::EF: TwoAdicField + ExtensionField<SC::F>,
    CpuBackend<SC>: ProverBackend<Val = SC::F, Matrix = RowMajorMatrix<SC::F>>,
{
    let l_skip = mpk.params.l_skip;
    let constraint_degree = mpk.max_constraint_degree;
    let num_traces = ctx.per_trace.len();

    let n_max = log2_strict_usize(MatrixDimensions::height(&ctx.per_trace[0].1.common_main))
        .saturating_sub(l_skip);
    let mut total_interactions = 0u64;
    let interactions_meta: Vec<_> = ctx
        .per_trace
        .iter()
        .map(|(air_idx, trace_ctx)| {
            let pk = &mpk.per_air[*air_idx];
            let num_interactions = pk.vk.symbolic_constraints.interactions.len();
            let height = MatrixDimensions::height(&trace_ctx.common_main);
            let log_height = log2_strict_usize(height);
            let log_lifted_height = log_height.max(l_skip);
            total_interactions += (num_interactions as u64) << log_lifted_height;
            (num_interactions, log_lifted_height)
        })
        .collect();
    let n_logup = calculate_n_logup(l_skip, total_interactions);
    debug!(%n_logup);
    let interactions_layout = StackedLayout::new(0, l_skip + n_logup, interactions_meta)?;

    let logup_pow_witness = transcript.grind(mpk.params.logup.pow_bits);
    let alpha_logup = transcript.sample_ext();
    let beta_logup = transcript.sample_ext();
    debug!(%alpha_logup, %beta_logup);

    let mut prover = LogupZerocheckRowMajor::new(
        mpk,
        ctx,
        n_logup,
        interactions_layout,
        alpha_logup,
        beta_logup,
    );

    // GKR: compute logup input layer using row-major access
    let has_interactions = !prover.interactions_layout.sorted_cols.is_empty();
    let gkr_input_evals = if !has_interactions {
        GkrInputEvals::zeroed(0)
    } else if let Some(evals) =
        metal_gkr_input(&prover, mpk, ctx, 1 << (l_skip + n_logup), alpha_logup)
    {
        evals
    } else {
        // Per trace: row-major interaction evaluations using contiguous row access
        let eval_span = info_span!("gkr_input_eval_interactions").entered();
        let unstacked_interaction_evals = prover
            .eval_helpers
            .par_iter()
            .enumerate()
            .map(|(trace_idx, helper)| {
                let trace_ctx = &ctx.per_trace[trace_idx].1;
                let mats = helper.view_mats_rowmaj(trace_ctx);
                let height = MatrixDimensions::height(&trace_ctx.common_main);
                (0..height)
                    .into_par_iter()
                    .map(|i| {
                        // Build row_parts from contiguous row-major memory
                        let row_parts = RowMajorEvalHelper::<SC>::build_row_parts(&mats, i, height);
                        helper.eval_interactions(&row_parts, &prover.beta_pows)
                    })
                    .collect::<Vec<_>>()
            })
            .collect::<Vec<_>>();
        drop(eval_span);
        let alloc_span = info_span!("gkr_input_alloc", log_n = l_skip + n_logup).entered();
        let mut evals = GkrInputEvals::<SC::EF>::zeroed(1 << (l_skip + n_logup));
        drop(alloc_span);
        let fill_span = info_span!("gkr_input_fill").entered();
        for (trace_idx, interaction_idx, s) in
            prover.interactions_layout.sorted_cols.iter().copied()
        {
            let pq_evals = &unstacked_interaction_evals[trace_idx];
            let height = pq_evals.len();
            debug_assert_eq!(s.col_idx, 0);
            debug_assert_eq!(1 << s.log_height(), s.len(0));
            debug_assert_eq!(s.len(0) % height, 0);
            let norm_factor_denom = s.len(0) / height;
            let norm_factor = SC::F::from_usize(norm_factor_denom).inverse();
            evals[s.row_idx..s.row_idx + s.len(0)]
                .chunks_exact_mut(height)
                .for_each(|evals| {
                    evals
                        .par_iter_mut()
                        .zip(pq_evals)
                        .for_each(|(pq_eval, evals_at_z)| {
                            let (mut numer, denom) = evals_at_z[interaction_idx];
                            numer *= norm_factor;
                            *pq_eval = Frac::new(numer.into(), denom);
                        });
                });
        }
        evals.par_iter_mut().for_each(|frac| frac.q += alpha_logup);
        drop(fill_span);
        evals
    };

    let (frac_sum_proof, mut xi) =
        fractional_sumcheck_input::<SC, _>(transcript, &gkr_input_evals, true)?;
    drop(gkr_input_evals);

    let n_global = max(n_max, n_logup);
    debug!(%n_global);
    while xi.len() != l_skip + n_global {
        xi.push(transcript.sample_ext());
    }
    debug!(?xi);
    prover.xi = xi;

    // Begin batch sumcheck
    let mut sumcheck_round_polys = Vec::with_capacity(n_max);
    let mut r = Vec::with_capacity(n_max + 1);
    let lambda = transcript.sample_ext();
    debug!(%lambda);

    let round0_span = info_span!("zerocheck_round0_polys").entered();
    let sp_0_polys = prover.sumcheck_uni_round0_polys(ctx, lambda);
    drop(round0_span);
    let sp_0_deg = sumcheck_round0_deg(l_skip, constraint_degree);
    let s_deg = constraint_degree + 1;
    let s_0_deg = sumcheck_round0_deg(l_skip, s_deg);
    let large_uni_domain = (s_0_deg + 1).next_power_of_two();
    let dft = Radix2BowersSerial;
    let s_0_logup_polys = {
        let eq_sharp_uni = eq_sharp_uni_poly(&prover.xi[..l_skip]);
        let mut eq_coeffs = eq_sharp_uni.into_coeffs();
        eq_coeffs.resize(large_uni_domain, SC::EF::ZERO);
        let eq_evals = dft.dft(eq_coeffs);

        let width = 2 * num_traces;
        let mut sp_coeffs_mat = SC::EF::zero_vec(width * large_uni_domain);
        for (i, coeffs) in sp_0_polys[..2 * num_traces].iter().enumerate() {
            for (j, &c_j) in coeffs.coeffs().iter().enumerate().take(sp_0_deg + 1) {
                unsafe {
                    *sp_coeffs_mat.get_unchecked_mut(j * width + i) = c_j;
                }
            }
        }
        let mut s_evals = dft.dft_batch(RowMajorMatrix::new(sp_coeffs_mat, width));
        for (eq, row) in zip(eq_evals, s_evals.values.chunks_mut(width)) {
            for x in row {
                *x *= eq;
            }
        }
        dft.idft_batch(s_evals)
    };

    let skip_domain_size = SC::F::from_usize(1 << l_skip);
    let (numerator_term_per_air, denominator_term_per_air): (Vec<_>, Vec<_>) = (0..num_traces)
        .map(|trace_idx| {
            let [sum_claim_p, sum_claim_q] = [0, 1].map(|is_denom| {
                (0..=s_0_deg)
                    .step_by(1 << l_skip)
                    .map(|j| unsafe {
                        *s_0_logup_polys
                            .values
                            .get_unchecked(j * 2 * num_traces + 2 * trace_idx + is_denom)
                    })
                    .sum::<SC::EF>()
                    * skip_domain_size
            });
            transcript.observe_ext(sum_claim_p);
            transcript.observe_ext(sum_claim_q);
            (sum_claim_p, sum_claim_q)
        })
        .unzip();

    let mu = transcript.sample_ext();
    debug!(%mu);
    let mu_pows = mu.powers().take(3 * num_traces).collect_vec();

    let s_0_zc_poly = {
        let eq_uni = eq_uni_poly::<SC::F, _>(l_skip, prover.xi[0]);
        let mut eq_coeffs = eq_uni.into_coeffs();
        eq_coeffs.resize(large_uni_domain, SC::EF::ZERO);
        let eq_evals = dft.dft(eq_coeffs);

        let mut sp_coeffs = SC::EF::zero_vec(large_uni_domain);
        let mus = &mu_pows[2 * num_traces..];
        let polys = &sp_0_polys[2 * num_traces..];
        for (j, batch_coeff) in sp_coeffs.iter_mut().enumerate().take(sp_0_deg + 1) {
            for (&mu, poly) in zip(mus, polys) {
                *batch_coeff += mu * *poly.coeffs().get(j).unwrap_or(&SC::EF::ZERO);
            }
        }
        let mut s_evals = dft.dft(sp_coeffs);
        for (eq, x) in zip(eq_evals, &mut s_evals) {
            *x *= eq;
        }
        dft.idft(s_evals)
    };

    let s_0_poly = UnivariatePoly::new(
        zip(
            s_0_logup_polys.values.chunks_exact(2 * num_traces),
            s_0_zc_poly,
        )
        .take(s_0_deg + 1)
        .map(|(logup_row, batched_zc)| {
            let coeff = batched_zc
                + zip(&mu_pows, logup_row)
                    .map(|(&mu_j, &x)| mu_j * x)
                    .sum::<SC::EF>();
            transcript.observe_ext(coeff);
            coeff
        })
        .collect(),
    );

    let r_0 = transcript.sample_ext();
    r.push(r_0);
    debug!(round = 0, r_round = %r_0);
    prover.prev_s_eval = s_0_poly.eval_at_point(r_0);
    debug!("s_0(r_0) = {}", prover.prev_s_eval);

    info_span!("zerocheck_fold_ple").in_scope(|| prover.fold_ple_evals(ctx, r_0));

    // MLE rounds
    let _mle_rounds_span =
        info_span!("prover.batch_constraints.mle_rounds", phase = "prover").entered();
    debug!(%s_deg);
    for round in 1..=n_max {
        let sp_round_evals = prover.sumcheck_polys_eval(ctx, round, r[round - 1]);
        let tail_start = prover
            .n_per_trace
            .iter()
            .find_position(|&&n| round as isize > n)
            .map(|(i, _)| i)
            .unwrap_or(num_traces);
        let mut sp_head_zc = vec![SC::EF::ZERO; constraint_degree];
        let mut sp_head_logup = vec![SC::EF::ZERO; constraint_degree];
        let mut sp_tail = SC::EF::ZERO;
        for trace_idx in 0..num_traces {
            let zc_idx = 2 * num_traces + trace_idx;
            let numer_idx = 2 * trace_idx;
            let denom_idx = numer_idx + 1;
            if trace_idx < tail_start {
                for i in 0..constraint_degree {
                    sp_head_zc[i] += mu_pows[zc_idx] * sp_round_evals[zc_idx][i];
                    sp_head_logup[i] += mu_pows[numer_idx] * sp_round_evals[numer_idx][i]
                        + mu_pows[denom_idx] * sp_round_evals[denom_idx][i];
                }
            } else {
                sp_tail += mu_pows[zc_idx] * sp_round_evals[zc_idx][0]
                    + mu_pows[numer_idx] * sp_round_evals[numer_idx][0]
                    + mu_pows[denom_idx] * sp_round_evals[denom_idx][0];
            }
        }
        let mut sp_head_evals = vec![SC::EF::ZERO; s_deg];
        for i in 0..constraint_degree {
            sp_head_evals[i + 1] = prover.eq_ns[round - 1] * sp_head_zc[i]
                + prover.eq_sharp_ns[round - 1] * sp_head_logup[i];
        }
        let xi_cur = prover.xi[l_skip + round - 1];
        {
            let eq_xi_0 = SC::EF::ONE - xi_cur;
            let eq_xi_1 = xi_cur;
            sp_head_evals[0] =
                (prover.prev_s_eval - eq_xi_1 * sp_head_evals[1] - sp_tail) * eq_xi_0.inverse();
        }
        let sp_head = UnivariatePoly::lagrange_interpolate(
            &(0..s_deg).map(SC::F::from_usize).collect_vec(),
            &sp_head_evals,
        );
        let batch_s = {
            let mut coeffs = sp_head.into_coeffs();
            coeffs.push(SC::EF::ZERO);
            let b = SC::EF::ONE - xi_cur;
            let a = xi_cur - b;
            for i in (0..s_deg).rev() {
                coeffs[i + 1] = a * coeffs[i] + b * coeffs[i + 1];
            }
            coeffs[0] *= b;
            coeffs[1] += sp_tail;
            UnivariatePoly::new(coeffs)
        };
        let batch_s_evals = (1..=s_deg)
            .map(|i| batch_s.eval_at_point(SC::EF::from_usize(i)))
            .collect_vec();
        for &eval in &batch_s_evals {
            transcript.observe_ext(eval);
        }
        sumcheck_round_polys.push(batch_s_evals);

        let r_round = transcript.sample_ext();
        debug!(%round, %r_round);
        r.push(r_round);
        prover.prev_s_eval = batch_s.eval_at_point(r_round);

        prover.fold_mle_evals(ctx, round, r_round);
    }
    drop(_mle_rounds_span);
    assert_eq!(r.len(), n_max + 1);

    let column_openings = prover.into_column_openings(ctx);

    // Observe openings
    for (helper, openings) in prover.eval_helpers.iter().zip(column_openings.iter()) {
        for (claim, claim_rot) in column_openings_by_rot(&openings[0], helper.needs_next) {
            transcript.observe_ext(claim);
            transcript.observe_ext(claim_rot);
        }
    }
    for (helper, openings) in prover.eval_helpers.iter().zip(column_openings.iter()) {
        for part in openings.iter().skip(1) {
            for (claim, claim_rot) in column_openings_by_rot(part, helper.needs_next) {
                transcript.observe_ext(claim);
                transcript.observe_ext(claim_rot);
            }
        }
    }

    let batch_constraint_proof = BatchConstraintProof::<SC> {
        numerator_term_per_air,
        denominator_term_per_air,
        univariate_round_coeffs: s_0_poly.into_coeffs(),
        sumcheck_round_polys,
        column_openings,
    };
    let gkr_proof = GkrProof::<SC> {
        logup_pow_witness,
        q0_claim: frac_sum_proof.fractional_sum.1,
        claims_per_layer: frac_sum_proof.claims_per_layer,
        sumcheck_polys: frac_sum_proof.sumcheck_polys,
    };
    Ok((gkr_proof, batch_constraint_proof, r))
}
