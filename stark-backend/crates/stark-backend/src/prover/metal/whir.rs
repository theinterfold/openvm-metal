//! WHIR opening steps on the GPU, with the CPU backend's field values bit for bit:
//! - the batched MLE `sum_j mu^j * coeffs_to_evals(eval_to_coeff_rs_message(column_j))`;
//! - the `w_evals` update with one extension point and many base-field points.
//!
//! Both are sums of F-linear maps, so the GPU may combine terms in another order: field
//! arithmetic is exact and every value is kept reduced.

use std::any::TypeId;

use openvm_metal_common::{bytes_of, Arg, MetalContext, MetalError, Pod};
use p3_baby_bear::BabyBear;
use p3_field::{extension::BinomialExtensionField, ExtensionField, Field, PrimeCharacteristicRing};
use p3_util::log2_strict_usize;
use tracing::info_span;

use super::{fallback, injected_failure, word, FailPoint, Path, WHIR_GPU};
use crate::prover::{
    poly::{eval_to_coeff_rs_message, Mle},
    ColMajorMatrix, MatrixDimensions,
};

type Ef4 = BinomialExtensionField<BabyBear, 4>;

/// The chunk map keeps one chunk in 32 registers.
const MAX_LOG_CHUNK: usize = 5;
/// Bits per in-place zeta pass (32 registers per thread).
const ZETA_BITS: usize = 5;
/// `w_accumulate` tiles are 32 x 32, with 256 threads per tile.
const W_TILE_BITS: usize = 5;
const W_GROUP: usize = 256;

#[repr(C)]
#[derive(Clone, Copy)]
struct MleParams {
    height: u32,
    width: u32,
    log_chunk: u32,
    accumulate: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct ZetaParams {
    height: u32,
    lo: u32,
    bits: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct EqParams {
    dim: u32,
    off: u32,
    bits: u32,
    count: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct WAccParams {
    lo_bits: u32,
    hi_bits: u32,
    count: u32,
}

// SAFETY: only u32 fields, so no padding.
unsafe impl Pod for MleParams {}
unsafe impl Pod for ZetaParams {}
unsafe impl Pod for EqParams {}
unsafe impl Pod for WAccParams {}

fn is_babybear<F: 'static, EF: 'static>() -> bool {
    TypeId::of::<F>() == TypeId::of::<BabyBear>() && TypeId::of::<EF>() == TypeId::of::<Ef4>()
}

/// The Montgomery words of extension values.
///
/// The caller checks `EF` is `BinomialExtensionField<BabyBear, 4>`.
fn ef_words<EF: 'static>(values: &[EF]) -> &[u32] {
    assert_eq!(TypeId::of::<EF>(), TypeId::of::<Ef4>());
    // SAFETY: EF is BinomialExtensionField<BabyBear, 4>, #[repr(C)] over [BabyBear; 4], and
    // BabyBear is a repr(transparent) u32: 4 words per value.
    unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len() * 4) }
}

/// The `L x L` map each chunk gets: `eval_to_coeff_rs_message`, then `coeffs_to_evals` over the
/// chunk's bits (the low bits of the full `coeffs_to_evals`), row-major in Montgomery form.
fn mle_chunk_matrix(l_skip: usize) -> [u32; 1024] {
    let len = 1usize << l_skip;
    let mut mat = [0u32; 1024];
    for k in 0..len {
        let mut unit = vec![BabyBear::ZERO; len];
        unit[k] = BabyBear::ONE;
        let mut col = eval_to_coeff_rs_message(l_skip, &unit);
        Mle::coeffs_to_evals_inplace(&mut col);
        for (r, v) in col.into_iter().enumerate() {
            mat[r * len + k] = word(v);
        }
    }
    mat
}

pub(super) fn batched_mle<F, EF>(
    mats: &[&ColMajorMatrix<F>],
    mu_powers: &[EF],
    l_skip: usize,
) -> Option<Vec<EF>>
where
    F: Field,
    EF: ExtensionField<F>,
{
    // l_skip first: the chunk size 1 << l_skip below must not overflow.
    if !is_babybear::<F, EF>() || mats.is_empty() || l_skip > MAX_LOG_CHUNK {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    let height = mats[0].height();
    let total_width = mats
        .iter()
        .try_fold(0usize, |acc, m| acc.checked_add(m.width()))?;
    if total_width == 0
        || !height.is_power_of_two()
        || height < ctx.min_gpu_len.max(1 << l_skip)
        || total_width != mu_powers.len()
        || height.checked_mul(4)? >= 1 << 31
        || height * 16 > ctx.max_buffer_len()
        // `values` is public (and deserialized): the dimensions must describe it.
        || mats.iter().any(|m| {
            m.height() != height
                || m.height().checked_mul(m.width()) != Some(m.values.len())
                || m.values.len() >= 1 << 31
                || m.values.len() * 4 > ctx.max_buffer_len()
        })
    {
        return None;
    }
    match gpu_batched_mle(ctx, mats, mu_powers, l_skip, height) {
        Ok(out) => {
            WHIR_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(out)
        }
        Err(e) => {
            fallback(Path::Whir, "WHIR MLE conversion", &e);
            None
        }
    }
}

fn gpu_batched_mle<F: Field, EF: ExtensionField<F>>(
    ctx: &'static MetalContext,
    mats: &[&ColMajorMatrix<F>],
    mu_powers: &[EF],
    l_skip: usize,
    height: usize,
) -> Result<Vec<EF>, MetalError> {
    let _span = info_span!("whir_mle_metal", height, columns = mu_powers.len()).entered();
    injected_failure(FailPoint::WhirMle)?;
    let chunk = 1usize << l_skip;
    let mat = mle_chunk_matrix(l_skip);
    let mu = ctx.pooled(mu_powers.len() * 16)?;
    // SAFETY: a buffer no GPU work uses yet.
    let mu_words = unsafe { mu.as_mut_slice::<u32>() };
    mu_words[..mu_powers.len() * 4].copy_from_slice(ef_words(mu_powers));
    let views = mats
        .iter()
        .filter(|m| m.width() > 0)
        .map(|m| {
            // SAFETY: F is BabyBear (checked by the caller), a repr(transparent) u32.
            let words = unsafe {
                std::slice::from_raw_parts(m.values.as_ptr().cast::<u32>(), m.values.len())
            };
            Ok((ctx.buffer_view(words)?, m.width()))
        })
        .collect::<Result<Vec<_>, MetalError>>()?;
    let dst = ctx.pooled(height * 16)?;
    let log_height = log2_strict_usize(height);
    let gpu = ctx.run(|batch| {
        let mut col = 0;
        for (i, (view, width)) in views.iter().enumerate() {
            let prm = MleParams {
                height: height as u32,
                width: *width as u32,
                log_chunk: l_skip as u32,
                accumulate: u32::from(i > 0),
            };
            // SAFETY: one thread per (chunk, lane) reads its chunk of each of `width` columns
            // (height * width words), `width` mu values from offset `col`, and writes or adds
            // its `chunk` lane words of `dst` (height ef4 values). The views are only read.
            unsafe {
                batch.dispatch(
                    "mle_chunks",
                    &[
                        Arg::Buf(view, 0),
                        Arg::Buf(&dst, 0),
                        Arg::Buf(&mu, col * 16),
                        Arg::Bytes(&bytes_of(&mat)[..chunk * chunk * 4]),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    (height / chunk) * 4,
                )
            };
            col += width;
        }
        let mut lo = l_skip;
        while lo < log_height {
            let bits = ZETA_BITS.min(log_height - lo);
            let prm = ZetaParams {
                height: height as u32,
                lo: lo as u32,
                bits: bits as u32,
            };
            // SAFETY: each thread owns the 2^bits rows of its group in one lane of `dst`.
            unsafe {
                batch.dispatch(
                    "zeta_pass",
                    &[Arg::Buf(&dst, 0), Arg::Bytes(bytes_of(&prm))],
                    (height >> bits) * 4,
                )
            };
            lo += bits;
        }
    })?;
    tracing::debug!(gpu_ms = gpu * 1e3, "whir_mle_metal");
    drop(views);
    // SAFETY: the GPU work finished; dst holds `height` reduced ef4 values, the layout of EF.
    Ok(unsafe { dst.as_slice::<EF>() }[..height].to_vec())
}

pub(super) fn w_accumulate<F, EF>(w: &mut [EF], z0: EF, gamma: EF, zs: &[F]) -> Option<()>
where
    F: Field,
    EF: ExtensionField<F>,
{
    if !is_babybear::<F, EF>() || !w.len().is_power_of_two() {
        return None;
    }
    let ctx = openvm_metal_common::context()?;
    let dim = log2_strict_usize(w.len());
    let lo_bits = dim / 2;
    let hi_bits = dim - lo_bits;
    // `dispatch_tiles` asserts the 256-thread groups fit the pipeline; the kernel's static
    // threadgroup arrays must fit the device's threadgroup memory.
    if w.len() < ctx.min_gpu_len
        || ctx.max_group_size("w_accumulate") < W_GROUP
        || ctx.static_tg_memory("w_accumulate") > ctx.max_tg_memory()
        || lo_bits < W_TILE_BITS
        || w.len() * 16 > ctx.max_buffer_len()
        || zs.len().checked_mul(dim)? >= 1 << 31
        || (zs.len() << hi_bits) >= 1 << 31
    {
        return None;
    }
    match gpu_w_accumulate(ctx, w, z0, gamma, zs, dim, lo_bits, hi_bits) {
        Ok(out) => {
            // Only now, with every GPU step done, does `w` change.
            w.copy_from_slice(&out);
            WHIR_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
            Some(())
        }
        Err(e) => {
            fallback(Path::Whir, "WHIR w_evals", &e);
            None
        }
    }
}

/// `prod_{j < bits} (bit j of x ? z[j] : 1 - z[j])` for every `x < 2^bits`, times `scale`.
fn eq_table<EF: Field>(z: &[EF], scale: EF) -> Vec<EF> {
    let mut eq = vec![scale];
    for &zj in z {
        let one_minus = EF::ONE - zj;
        eq = eq
            .iter()
            .map(|&e| e * one_minus)
            .chain(eq.iter().map(|&e| e * zj))
            .collect();
    }
    eq
}

#[allow(clippy::too_many_arguments)]
fn gpu_w_accumulate<F: Field, EF: ExtensionField<F>>(
    ctx: &'static MetalContext,
    w: &[EF],
    z0: EF,
    gamma: EF,
    zs: &[F],
    dim: usize,
    lo_bits: usize,
    hi_bits: usize,
) -> Result<Vec<EF>, MetalError> {
    let _span = info_span!("whir_w_metal", dim, points = zs.len()).entered();
    // The extension point's tables on the host (2^lo_bits + 2^hi_bits values), with gamma folded
    // into the low one.
    let z0_pows: Vec<EF> = std::iter::successors(Some(z0), |z| Some(z.square()))
        .take(dim)
        .collect();
    let lo0 = eq_table(&z0_pows[..lo_bits], gamma);
    let hi0 = eq_table(&z0_pows[lo_bits..], EF::ONE);
    // Base points: z^(2^j) for j < dim, and gamma^(q + 2).
    assert_eq!(TypeId::of::<F>(), TypeId::of::<BabyBear>());
    // SAFETY: F is BabyBear (asserted above).
    let zs_bb: &[BabyBear] = unsafe { std::slice::from_raw_parts(zs.as_ptr().cast(), zs.len()) };
    let zp: Vec<u32> = zs_bb
        .iter()
        .flat_map(|&z| {
            std::iter::successors(Some(z), |z| Some(z.square()))
                .take(dim)
                .map(word)
        })
        .collect();
    let gammas: Vec<EF> = gamma.powers().skip(2).take(zs.len()).collect();

    let upload = |words: &[u32]| -> Result<_, MetalError> {
        let buf = ctx.pooled(words.len() * 4)?;
        // SAFETY: a pooled buffer no GPU work uses yet.
        let dst = unsafe { buf.as_mut_slice::<u32>() };
        dst[..words.len()].copy_from_slice(words);
        Ok(buf)
    };
    let lo0 = upload(ef_words(&lo0))?;
    let hi0 = upload(ef_words(&hi0))?;
    let gam = upload(ef_words(&gammas))?;
    let zp = upload(&zp)?;
    let w_in = ctx.buffer_view(ef_words(w))?;
    let out = ctx.pooled(w.len() * 16)?;
    let elo = ctx.pooled((zs.len() << lo_bits) * 4)?;
    let ehi = ctx.pooled((zs.len() << hi_bits) * 4)?;
    let gpu = ctx.run(|batch| {
        for (table, off, bits) in [(&elo, 0, lo_bits), (&ehi, lo_bits, hi_bits)] {
            let prm = EqParams {
                dim: dim as u32,
                off: off as u32,
                bits: bits as u32,
                count: zs.len() as u32,
            };
            // SAFETY: one thread per (point, index) reads `bits` powers of its point in `zp`
            // (count * dim words) and writes one word of `table` (count * 2^bits words).
            unsafe {
                batch.dispatch(
                    "eq_table",
                    &[
                        Arg::Buf(&zp, 0),
                        Arg::Buf(table, 0),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    zs.len() << bits,
                )
            };
        }
        let prm = WAccParams {
            lo_bits: lo_bits as u32,
            hi_bits: hi_bits as u32,
            count: zs.len() as u32,
        };
        // SAFETY: each 32 x 32 tile reads its rows of the tables and of `w_in` and writes its
        // own 1024 values of `out` (2^dim ef4 values); `w_in` is only read.
        unsafe {
            batch.dispatch_tiles(
                "w_accumulate",
                &[
                    Arg::Buf(&w_in, 0),
                    Arg::Buf(&out, 0),
                    Arg::Buf(&lo0, 0),
                    Arg::Buf(&hi0, 0),
                    Arg::Buf(&gam, 0),
                    Arg::Buf(&elo, 0),
                    Arg::Buf(&ehi, 0),
                    Arg::Bytes(bytes_of(&prm)),
                ],
                [1 << (lo_bits - W_TILE_BITS), 1 << (hi_bits - W_TILE_BITS)],
                [W_GROUP, 1],
                0,
            )
        };
    })?;
    tracing::debug!(gpu_ms = gpu * 1e3, "whir_w_metal");
    drop(w_in);
    injected_failure(FailPoint::WhirW)?;
    // SAFETY: the GPU work finished; `out` holds 2^dim reduced ef4 values, the layout of EF.
    Ok(unsafe { out.as_slice::<EF>() }[..w.len()].to_vec())
}
