//! Round 0 of the stacked opening reduction, one window of equal-height columns at a time.
//!
//! For column `t` and block `x`, write `q_t[x, z] = col_t[(x << l_skip) + z]`, `E_x = eq_rs[x]`
//! and `D_x = eq_rs[rot_prev(x)] - E_x`. Let `T_c` be the base-field map "iDFT, then the DFT on
//! coset `c`" of length `L = 2^l_skip`. The original loop ([`window_evals_reference`]) applies
//! `T_c` to every column block and weights the results. `T_c` is linear over the base field, so
//! the same sums come from three length-`L` extension vectors:
//!
//! ```text
//! A[z] = sum_t lambda_eq_t  sum_x E_x q_t[x, z]
//! B[z] = sum_t lambda_rot_t sum_x E_x q_t[x, z]
//! C[z] = sum_t lambda_rot_t sum_x D_x q_t[x, z]
//! evals[z d + c] = [pre_eq * T_c(A)[z], pre_rot * T_c(B)[z] + pre_1 * T_c(C)[z]]
//! ```
//!
//! with `T_c` applied to each basis coordinate. Field arithmetic is exact, so [`window_evals`]
//! returns the reference's values.

use std::ops::Range;

use p3_field::{ExtensionField, Field, PackedValue, PrimeCharacteristicRing, TwoAdicField};
use p3_maybe_rayon::prelude::*;
use p3_util::log2_strict_usize;

use crate::two_adic::DftTwiddles;

/// Column values per parallel work item.
const ITEM_LEN: usize = 1 << 14;

/// `x_int` is the integer representation of point on H_n.
pub(crate) fn rot_prev(x_int: usize, n: usize) -> usize {
    debug_assert!(x_int < (1 << n));
    if x_int == 0 {
        (1 << n) - 1
    } else {
        x_int - 1
    }
}

/// The coset values of one window: `d * 2^l_skip` pairs `[eq part, rotation part]` at
/// `z * d + c`, for `d = coset_shifts.len()`. `q_cols` are the window's stacked column slices,
/// `eq_rs` has `2^n_lift` values, and `pre_z[z * d + c]` holds `(pre_eq, pre_rot, pre_1)`.
pub fn window_evals<F, EF>(
    l_skip: usize,
    q_cols: &[&[F]],
    eq_rs: &[EF],
    lambda_eqs: &[EF],
    lambda_rots: &[Option<EF>],
    pre_z: &[(EF, EF, EF)],
    coset_shifts: &[F],
) -> Vec<[EF; 2]>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
{
    let n_skip = 1usize << l_skip;
    let n_lift = log2_strict_usize(eq_rs.len());
    let d = coset_shifts.len();
    if q_cols.iter().any(|col| col.len() != n_skip << n_lift)
        || lambda_eqs.len() != q_cols.len()
        || lambda_rots.len() != q_cols.len()
        || pre_z.len() != d * n_skip
    {
        // Not the shape the stacked layout gives; the original loop handles any shape.
        return window_evals_reference(
            l_skip,
            q_cols,
            eq_rs,
            lambda_eqs,
            lambda_rots,
            pre_z,
            coset_shifts,
        );
    }
    let sums = window_sums(l_skip, q_cols, eq_rs, lambda_eqs, lambda_rots);
    let has_rot = lambda_rots.iter().any(Option::is_some);
    window_finish(l_skip, &sums, has_rot, pre_z, coset_shifts)
}

/// The three length-`2^l_skip` vectors `[A, B, C]` of a window (see the module comment): the
/// window's columns must have `2^n_lift` blocks, `eq_rs.len() == 2^n_lift`.
pub fn window_sums<F, EF>(
    l_skip: usize,
    q_cols: &[&[F]],
    eq_rs: &[EF],
    lambda_eqs: &[EF],
    lambda_rots: &[Option<EF>],
) -> [Vec<EF>; 3]
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
{
    let n_skip = 1usize << l_skip;
    let n_lift = log2_strict_usize(eq_rs.len());
    let blocks = 1usize << n_lift;
    let blocks_per_item = (ITEM_LEN >> l_skip).clamp(1, blocks);
    let items_per_col = blocks.div_ceil(blocks_per_item);
    let zero = || vec![EF::ZERO; n_skip];
    (0..q_cols.len() * items_per_col)
        .into_par_iter()
        .par_fold_reduce(
            || [zero(), zero(), zero()],
            |mut acc, item| {
                let (t, chunk) = (item / items_per_col, item % items_per_col);
                let xs = chunk * blocks_per_item..((chunk + 1) * blocks_per_item).min(blocks);
                let rot = lambda_rots[t];
                let (u, v) = block_sums(q_cols[t], l_skip, xs, eq_rs, n_lift, rot.is_some());
                let le = lambda_eqs[t];
                for z in 0..n_skip {
                    acc[0][z] += le * u[z];
                }
                if let Some(lr) = rot {
                    for z in 0..n_skip {
                        acc[1][z] += lr * u[z];
                        acc[2][z] += lr * v[z];
                    }
                }
                acc
            },
            |mut acc, other| {
                for (x, y) in acc.iter_mut().zip(&other) {
                    for (x, &y) in x.iter_mut().zip(y) {
                        *x += y;
                    }
                }
                acc
            },
        )
}

/// The coset values of a window from its [`window_sums`]; `has_rot`: some column has a rotation
/// lambda.
pub fn window_finish<F, EF>(
    l_skip: usize,
    sums: &[Vec<EF>; 3],
    has_rot: bool,
    pre_z: &[(EF, EF, EF)],
    coset_shifts: &[F],
) -> Vec<[EF; 2]>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
{
    let n_skip = 1usize << l_skip;
    let d = coset_shifts.len();
    let [a, b, c] = sums;
    let twiddles = DftTwiddles::new(l_skip);
    let mut evals = vec![[EF::ZERO; 2]; d * n_skip];
    let ta = coset_transforms(a, &twiddles, coset_shifts);
    for (c_idx, values) in ta.iter().enumerate() {
        for (z, &v) in values.iter().enumerate() {
            evals[z * d + c_idx][0] = pre_z[z * d + c_idx].0 * v;
        }
    }
    if has_rot {
        let tb = coset_transforms(b, &twiddles, coset_shifts);
        let tc = coset_transforms(c, &twiddles, coset_shifts);
        for c_idx in 0..d {
            for z in 0..n_skip {
                let (_, pr, p1) = pre_z[z * d + c_idx];
                evals[z * d + c_idx][1] = pr * tb[c_idx][z] + p1 * tc[c_idx][z];
            }
        }
    }
    evals
}

/// `u[z] = sum_{x in xs} E_x q[x, z]` and, if `rot`, `v[z] = sum_{x in xs} D_x q[x, z]`, one
/// basis coordinate of `E_x` and `D_x` at a time in packed base-field lanes.
pub(crate) fn block_sums<F: Field, EF: ExtensionField<F>>(
    col: &[F],
    l_skip: usize,
    xs: Range<usize>,
    eq_rs: &[EF],
    n_lift: usize,
    rot: bool,
) -> (Vec<EF>, Vec<EF>) {
    let n_skip = 1usize << l_skip;
    let width = F::Packing::WIDTH;
    if !n_skip.is_multiple_of(width) {
        let mut u = vec![EF::ZERO; n_skip];
        let mut v = vec![EF::ZERO; n_skip];
        for x in xs {
            let e = eq_rs[x];
            let block = &col[x << l_skip..(x + 1) << l_skip];
            for (u, &q) in u.iter_mut().zip(block) {
                *u += e * q;
            }
            if rot {
                let dx = eq_rs[rot_prev(x, n_lift)] - e;
                for (v, &q) in v.iter_mut().zip(block) {
                    *v += dx * q;
                }
            }
        }
        return (u, v);
    }
    let lanes = n_skip / width;
    let dim = EF::DIMENSION;
    let mut acc_u = vec![F::Packing::ZERO; dim * lanes];
    let mut acc_v = vec![F::Packing::ZERO; if rot { dim * lanes } else { 0 }];
    let accumulate = |acc: &mut [F::Packing], weight: EF, q: &[F::Packing]| {
        for (coord, &w) in acc
            .chunks_exact_mut(lanes)
            .zip(weight.as_basis_coefficients_slice())
        {
            let w = F::Packing::from(w);
            for (a, &q) in coord.iter_mut().zip(q) {
                *a += w * q;
            }
        }
    };
    for x in xs {
        let q = F::Packing::pack_slice(&col[x << l_skip..(x + 1) << l_skip]);
        let e = eq_rs[x];
        accumulate(&mut acc_u, e, q);
        if rot {
            accumulate(&mut acc_v, eq_rs[rot_prev(x, n_lift)] - e, q);
        }
    }
    let unpack = |acc: &[F::Packing]| -> Vec<EF> {
        (0..n_skip)
            .map(|z| {
                EF::from_basis_coefficients_fn(|k| acc[k * lanes + z / width].as_slice()[z % width])
            })
            .collect()
    };
    let v = if rot { unpack(&acc_v) } else { Vec::new() };
    (unpack(&acc_u), v)
}

/// `T_c(values)` for each coset shift: the original base iDFT, then the coset DFT, on each basis
/// coordinate of `values`.
fn coset_transforms<F: TwoAdicField, EF: ExtensionField<F>>(
    values: &[EF],
    twiddles: &DftTwiddles<F>,
    shifts: &[F],
) -> Vec<Vec<EF>> {
    let coeffs: Vec<Vec<F>> = (0..EF::DIMENSION)
        .map(|k| {
            let mut coord: Vec<F> = values
                .iter()
                .map(|v| v.as_basis_coefficients_slice()[k])
                .collect();
            twiddles.idft_inplace(&mut coord);
            coord
        })
        .collect();
    shifts
        .iter()
        .map(|&shift| {
            let cosets: Vec<Vec<F>> = coeffs
                .iter()
                .map(|coord| {
                    let mut coset = coord.clone();
                    twiddles.coset_dft_inplace(&mut coset, shift);
                    coset
                })
                .collect();
            (0..values.len())
                .map(|z| EF::from_basis_coefficients_fn(|k| cosets[k][z]))
                .collect()
        })
        .collect()
}

/// The original round-0 loop over every block of every column, kept as the reference for
/// [`window_evals`] (`OPENVM_METAL_CHECK=1` and the differential tests).
pub fn window_evals_reference<F, EF>(
    l_skip: usize,
    q_cols: &[&[F]],
    eq_rs: &[EF],
    lambda_eqs: &[EF],
    lambda_rots: &[Option<EF>],
    pre_z: &[(EF, EF, EF)],
    coset_shifts: &[F],
) -> Vec<[EF; 2]>
where
    F: TwoAdicField,
    EF: ExtensionField<F>,
{
    let n_skip = 1usize << l_skip;
    let d = coset_shifts.len();
    let d_n = d * n_skip;
    let n_lift = log2_strict_usize(eq_rs.len());
    let twiddles = DftTwiddles::new(l_skip);
    let num_traces = q_cols.len();

    // Parallel fold-reduce over x-points in H_{n_lift}.
    // Each thread reuses its own DFT and weighted-sum buffers.
    type Acc<F, EF> = (Vec<[EF; 2]>, Vec<F>, Vec<F>, Vec<EF>, Vec<EF>);
    let (evals, _, _, _, _): Acc<F, EF> = (0..1usize << n_lift).into_par_iter().par_fold_reduce(
        || -> Acc<F, EF> {
            (
                vec![[EF::ZERO; 2]; d_n],
                vec![F::ZERO; n_skip],
                vec![F::ZERO; n_skip],
                vec![EF::ZERO; d_n],
                vec![EF::ZERO; d_n],
            )
        },
        |(mut result, mut coeffs, mut coset, mut w_eq, mut w_rot), x| {
            // Zero out per-x weighted sums
            for v in w_eq.iter_mut() {
                *v = EF::ZERO;
            }
            for v in w_rot.iter_mut() {
                *v = EF::ZERO;
            }

            // Phase 1: For each trace, iDFT + coset DFTs, accumulate weighted sums
            for t in 0..num_traces {
                let col = q_cols[t];
                let height = col.len();

                // Read n_skip evaluations from column at block x
                for z in 0..n_skip {
                    coeffs[z] = col[((x << l_skip) + z) % height];
                }
                twiddles.idft_inplace(&mut coeffs);

                let le = lambda_eqs[t];
                let lr = lambda_rots[t];
                for (c_idx, &shift) in coset_shifts.iter().enumerate() {
                    coset.copy_from_slice(&coeffs);
                    twiddles.coset_dft_inplace(&mut coset, shift);

                    for z_idx in 0..n_skip {
                        let rm_idx = z_idx * d + c_idx;
                        let q = coset[z_idx];
                        w_eq[rm_idx] += le * q;
                        if let Some(lr) = lr {
                            w_rot[rm_idx] += lr * q;
                        }
                    }
                }
            }

            // Phase 2: Multiply weighted sums by precomputed z-scalars and
            // x-dependent eq evaluations
            let eq_cube = eq_rs[x];
            let k_rot_cube = eq_rs[rot_prev(x, n_lift)];
            let delta = k_rot_cube - eq_cube;

            for rm_idx in 0..d_n {
                let (pe, pr, p1) = pre_z[rm_idx];
                result[rm_idx][0] += (pe * eq_cube) * w_eq[rm_idx];
                result[rm_idx][1] += (pr * eq_cube + p1 * delta) * w_rot[rm_idx];
            }
            (result, coeffs, coset, w_eq, w_rot)
        },
        |(mut a_result, a1, a2, a3, a4), (b_result, _, _, _, _)| {
            for (ai, bi) in a_result.iter_mut().zip(b_result.iter()) {
                ai[0] += bi[0];
                ai[1] += bi[1];
            }
            (a_result, a1, a2, a3, a4)
        },
    );
    evals
}
