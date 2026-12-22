//! WHIR opening steps on the GPU, with the CPU backend's field values bit for bit:
//! - the batched MLE `sum_j mu^j * coeffs_to_evals(eval_to_coeff_rs_message(column_j))`;
//! - the `w_evals` update with one extension point and many base-field points.
//!
//! Both are sums of F-linear maps, so the GPU may combine terms in another order: field
//! arithmetic is exact and every value is kept reduced.

use std::any::TypeId;

use openvm_metal_common::{
    bytes_of, Arg, Batch, MetalBuffer, MetalContext, MetalError, Pod, PooledBuffer,
};
use p3_baby_bear::BabyBear;
use p3_field::{extension::BinomialExtensionField, ExtensionField, Field, PrimeCharacteristicRing};
use p3_util::log2_strict_usize;
use tracing::info_span;

use super::{fallback, injected_failure, word, FailPoint, Path, WHIR_GPU};
use crate::prover::poly::{eval_to_coeff_rs_message, Mle};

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
    mats: &[(&[F], usize)],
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
    let height = mats[0].0.len().checked_div(mats[0].1)?;
    let total_width = mats
        .iter()
        .try_fold(0usize, |acc, m| acc.checked_add(m.1))?;
    if total_width == 0
        || !height.is_power_of_two()
        || height < ctx.min_gpu_len.max(1 << l_skip)
        || total_width != mu_powers.len()
        || height.checked_mul(4)? >= 1 << 31
        || height * 16 > ctx.max_buffer_len()
        // `values` is public (and deserialized): the dimensions must describe it.
        || mats.iter().any(|m| {
            height.checked_mul(m.1) != Some(m.0.len())
                || m.0.len() >= 1 << 31
                || m.0.len() * 4 > ctx.max_buffer_len()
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
    mats: &[(&[F], usize)],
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
        .filter(|m| m.1 > 0)
        .map(|&(values, width)| {
            // SAFETY: F is BabyBear (checked by the caller), a repr(transparent) u32.
            let words =
                unsafe { std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len()) };
            Ok((ctx.buffer_view(words)?, width))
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

/// Whether `w_accumulate`'s tiles fit a `w` of `len` values and `points` base-field points.
fn w_shape_ok(ctx: &MetalContext, len: usize, points: usize) -> bool {
    if !len.is_power_of_two() {
        return false;
    }
    let dim = log2_strict_usize(len);
    let lo_bits = dim / 2;
    let hi_bits = dim - lo_bits;
    // `dispatch_tiles` asserts the 256-thread groups fit the pipeline; the kernel's static
    // threadgroup arrays must fit the device's threadgroup memory.
    len >= ctx.min_gpu_len
        && ctx.max_group_size("w_accumulate") >= W_GROUP
        && ctx.static_tg_memory("w_accumulate") <= ctx.max_tg_memory()
        && lo_bits >= W_TILE_BITS
        && len * 16 <= ctx.max_buffer_len()
        && points.checked_mul(dim).is_some_and(|n| n < 1 << 31)
        && (points << hi_bits) < 1 << 31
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
    if !w_shape_ok(ctx, w.len(), zs.len()) {
        return None;
    }
    match gpu_w_accumulate(ctx, w, z0, gamma, zs) {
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

/// `scale * z^x` for every `x < n`.
fn pow_table<EF: Field>(z: EF, scale: EF, n: usize) -> Vec<EF> {
    z.powers().take(n).map(|p| p * scale).collect()
}

/// The tables of one `w_accumulate` run, `w[a + 2^L b] += lo0[a] hi0[b] + sum_q gamma[q] elo[q][a]
/// ehi[q][b]`. For `w_evals` the factors are the eq tables of the points. For moments they are the
/// powers `z^(a + 2^L b)`.
struct WTables {
    lo0: PooledBuffer,
    hi0: PooledBuffer,
    gam: PooledBuffer,
    /// Each point's powers `z^(2^j)`, `j < dim`.
    zp: PooledBuffer,
    elo: PooledBuffer,
    ehi: PooledBuffer,
    points: usize,
    lo_bits: usize,
    hi_bits: usize,
    dim: usize,
    moments: bool,
}

impl WTables {
    fn new<F: Field, EF: ExtensionField<F>>(
        ctx: &'static MetalContext,
        z0: EF,
        gamma: EF,
        zs: &[F],
        dim: usize,
        moments: bool,
    ) -> Result<Self, MetalError> {
        let lo_bits = dim / 2;
        let hi_bits = dim - lo_bits;
        // The extension point's tables on the host (2^lo_bits + 2^hi_bits values), with gamma
        // folded into the low one.
        let (lo0, hi0) = if moments {
            (
                pow_table(z0, gamma, 1 << lo_bits),
                pow_table(z0.exp_power_of_2(lo_bits), EF::ONE, 1 << hi_bits),
            )
        } else {
            let z0_pows: Vec<EF> = std::iter::successors(Some(z0), |z| Some(z.square()))
                .take(dim)
                .collect();
            (
                eq_table(&z0_pows[..lo_bits], gamma),
                eq_table(&z0_pows[lo_bits..], EF::ONE),
            )
        };
        // Base points: z^(2^j) for j < dim, and gamma^(q + 2).
        assert_eq!(TypeId::of::<F>(), TypeId::of::<BabyBear>());
        // SAFETY: F is BabyBear (asserted above).
        let zs_bb: &[BabyBear] =
            unsafe { std::slice::from_raw_parts(zs.as_ptr().cast(), zs.len()) };
        let zp: Vec<u32> = zs_bb
            .iter()
            .flat_map(|&z| {
                std::iter::successors(Some(z), |z| Some(z.square()))
                    .take(dim)
                    .map(word)
            })
            .collect();
        let gammas: Vec<EF> = gamma.powers().skip(2).take(zs.len()).collect();

        let upload = |words: &[u32]| -> Result<PooledBuffer, MetalError> {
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
        let elo = ctx.pooled((zs.len() << lo_bits) * 4)?;
        let ehi = ctx.pooled((zs.len() << hi_bits) * 4)?;
        Ok(Self {
            lo0,
            hi0,
            gam,
            zp,
            elo,
            ehi,
            points: zs.len(),
            lo_bits,
            hi_bits,
            dim,
            moments,
        })
    }

    /// Records the per-point tables and `out = w_in + tables` for `2^dim` extension values.
    ///
    /// # Safety
    /// `w_in` and `out` hold `2^dim` extension values and are different buffers.
    unsafe fn encode<'b>(
        &'b self,
        batch: &mut Batch<'_, 'b>,
        w_in: &'b MetalBuffer,
        out: &'b MetalBuffer,
    ) {
        let kernel = if self.moments {
            "whir_pow_table"
        } else {
            "eq_table"
        };
        for (table, off, bits) in [
            (&self.elo, 0, self.lo_bits),
            (&self.ehi, self.lo_bits, self.hi_bits),
        ] {
            let prm = EqParams {
                dim: self.dim as u32,
                off: off as u32,
                bits: bits as u32,
                count: self.points as u32,
            };
            // SAFETY: one thread per (point, index) reads `bits` powers of its point in `zp`
            // (count * dim words) and writes one word of `table` (count * 2^bits words).
            unsafe {
                batch.dispatch(
                    kernel,
                    &[
                        Arg::Buf(&self.zp, 0),
                        Arg::Buf(table, 0),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    self.points << bits,
                )
            };
        }
        let prm = WAccParams {
            lo_bits: self.lo_bits as u32,
            hi_bits: self.hi_bits as u32,
            count: self.points as u32,
        };
        // SAFETY: each 32 x 32 tile reads its rows of the tables and of `w_in` and writes its
        // own 1024 values of `out` (2^dim ef4 values); `w_in` is only read.
        unsafe {
            batch.dispatch_tiles(
                "w_accumulate",
                &[
                    Arg::Buf(w_in, 0),
                    Arg::Buf(out, 0),
                    Arg::Buf(&self.lo0, 0),
                    Arg::Buf(&self.hi0, 0),
                    Arg::Buf(&self.gam, 0),
                    Arg::Buf(&self.elo, 0),
                    Arg::Buf(&self.ehi, 0),
                    Arg::Bytes(bytes_of(&prm)),
                ],
                [
                    1 << (self.lo_bits - W_TILE_BITS),
                    1 << (self.hi_bits - W_TILE_BITS),
                ],
                [W_GROUP, 1],
                0,
            )
        };
    }
}

fn gpu_w_accumulate<F: Field, EF: ExtensionField<F>>(
    ctx: &'static MetalContext,
    w: &[EF],
    z0: EF,
    gamma: EF,
    zs: &[F],
) -> Result<Vec<EF>, MetalError> {
    let dim = log2_strict_usize(w.len());
    let _span = info_span!("whir_w_metal", dim, points = zs.len()).entered();
    let tables = WTables::new(ctx, z0, gamma, zs, dim, false)?;
    let w_in = ctx.buffer_view(ef_words(w))?;
    let out = ctx.pooled(w.len() * 16)?;
    // SAFETY: both hold 2^dim ef4 values and are different buffers.
    let gpu = ctx.run(|batch| unsafe { tables.encode(batch, &w_in, &out) })?;
    tracing::debug!(gpu_ms = gpu * 1e3, "whir_w_metal");
    drop(w_in);
    injected_failure(FailPoint::WhirW)?;
    // SAFETY: the GPU work finished; `out` holds 2^dim reduced ef4 values, the layout of EF.
    Ok(unsafe { out.as_slice::<EF>() }[..w.len()].to_vec())
}

// ---- Resident sumcheck state -------------------------------------------------------------------

/// Threads per group of the partial-sum kernel, and the most groups it launches.
const CM_GROUP: usize = 256;
const CM_MAX_GROUPS: usize = 1024;

/// Mirrors `CmFoldParams` in whir.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct CmFoldParams {
    alpha: [u32; 4],
    beta0: [u32; 4],
    beta1: [u32; 4],
    half_len: u32,
    _pad: [u32; 3],
}

/// Mirrors `EqStep` in gkr.metal.
#[repr(C)]
#[derive(Clone, Copy)]
struct EqStep {
    x: [u32; 4],
    half_len: u32,
    _pad: [u32; 3],
}

// SAFETY: only u32 fields (explicit padding), so no padding bytes.
unsafe impl Pod for CmFoldParams {}
unsafe impl Pod for EqStep {}

/// The four words of an extension value.
fn words_of<EF: 'static>(x: &EF) -> [u32; 4] {
    ef_words(std::slice::from_ref(x)).try_into().unwrap()
}

/// WHIR's batched polynomial `f` and the weight polynomial `w` in GPU buffers, in the form the
/// sumcheck rounds use: `f` as its multilinear coefficients and `w` as its moments (see
/// whir.metal). The values are the CPU code's, by the identities
/// `f_coeffs = sum_j mu^j eval_to_coeff_rs_message(column_j)`, `moments = evals_eq_hypercube(u)`
/// at the start, and both folds and the `w` update act linearly on them.
///
/// Every step leaves the state unchanged when it fails, so the caller can read it back with
/// [`Self::into_host`] and go on with the same values.
pub struct WhirState<F, EF> {
    ctx: &'static MetalContext,
    /// Ping-pong buffers of extension values; `f[cf]` and `m[cm]` hold the state, `len` values
    /// of each. A fold moves both, a `w` update only the moments.
    f: [PooledBuffer; 2],
    m: [PooledBuffer; 2],
    cf: usize,
    cm: usize,
    len: usize,
    /// The current round's partial sums are in `partials[cp]`. The GPU writes the next round's into
    /// the other buffer, so a failed step leaves the current ones.
    partials: [PooledBuffer; 2],
    cp: usize,
    /// Groups of the latest partial sums, 0 when there are none for the current state.
    groups: usize,
    _types: std::marker::PhantomData<(F, EF)>,
}

/// Whether a state of `len` values runs on the GPU.
fn state_len_ok(ctx: &MetalContext, len: usize) -> bool {
    len >= ctx.min_gpu_len.max(4) && len * 16 <= ctx.max_buffer_len()
}

impl<F: Field + 'static, EF: ExtensionField<F>> WhirState<F, EF> {
    /// `f = sum_j mu_powers[j] * ple(column_j)` over the columns of `mats` in order (each
    /// column-major values and its width) and `w` with moments `eq(u, .)`, and the first round's
    /// partial sums. `None`: not for the GPU (or a Metal failure, counted); nothing was changed.
    pub(super) fn start(
        mats: &[(&[F], usize)],
        mu_powers: &[EF],
        u: &[EF],
        l_skip: usize,
    ) -> Option<Self> {
        // l_skip first: the chunk size 1 << l_skip below must not overflow.
        if !is_babybear::<F, EF>() || mats.is_empty() || l_skip > MAX_LOG_CHUNK {
            return None;
        }
        let ctx = openvm_metal_common::context()?;
        let height = mats[0].0.len().checked_div(mats[0].1)?;
        let total_width = mats
            .iter()
            .try_fold(0usize, |acc, m| acc.checked_add(m.1))?;
        if total_width == 0
            || !height.is_power_of_two()
            || !state_len_ok(ctx, height.max(1 << l_skip))
            || height < 1 << l_skip
            || total_width != mu_powers.len()
            || u.len() != log2_strict_usize(height)
            || height.checked_mul(4)? >= 1 << 31
            || mats.iter().any(|m| {
                height.checked_mul(m.1) != Some(m.0.len())
                    || m.0.len() >= 1 << 31
                    || m.0.len() * 4 > ctx.max_buffer_len()
            })
        {
            return None;
        }
        match Self::gpu_start(ctx, mats, mu_powers, u, l_skip, height) {
            Ok(state) => {
                WHIR_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                Some(state)
            }
            Err(e) => {
                fallback(Path::Whir, "WHIR resident state", &e);
                None
            }
        }
    }

    fn gpu_start(
        ctx: &'static MetalContext,
        mats: &[(&[F], usize)],
        mu_powers: &[EF],
        u: &[EF],
        l_skip: usize,
        height: usize,
    ) -> Result<Self, MetalError> {
        let _span = info_span!("whir_state_metal", height, columns = mu_powers.len()).entered();
        injected_failure(FailPoint::WhirMle)?;
        injected_failure(FailPoint::WhirState)?;
        let chunk = 1usize << l_skip;
        let ple = super::ntt::ple_matrix(l_skip);
        let mu = ctx.pooled(mu_powers.len() * 16)?;
        // SAFETY: a buffer no GPU work uses yet.
        let mu_words = unsafe { mu.as_mut_slice::<u32>() };
        mu_words[..mu_powers.len() * 4].copy_from_slice(ef_words(mu_powers));
        let views = mats
            .iter()
            .filter(|m| m.1 > 0)
            .map(|&(values, width)| {
                // SAFETY: F is BabyBear (checked by the caller), a repr(transparent) u32.
                let words = unsafe {
                    std::slice::from_raw_parts(values.as_ptr().cast::<u32>(), values.len())
                };
                Ok((ctx.buffer_view(words)?, width))
            })
            .collect::<Result<Vec<_>, MetalError>>()?;
        let bytes = height * 16;
        let state = Self {
            ctx,
            f: [ctx.pooled(bytes)?, ctx.pooled(bytes)?],
            m: [ctx.pooled(bytes)?, ctx.pooled(bytes)?],
            cf: 0,
            cm: 0,
            len: height,
            partials: [
                ctx.pooled(2 * CM_MAX_GROUPS * 16)?,
                ctx.pooled(2 * CM_MAX_GROUPS * 16)?,
            ],
            cp: 0,
            groups: 0,
            _types: std::marker::PhantomData,
        };
        // SAFETY: a buffer no GPU work uses yet; the eq doubling below starts from m[0] = 1.
        let one = unsafe { state.m[0].as_mut_slice::<u32>() };
        one[..4].copy_from_slice(&words_of(&EF::ONE));
        let mut groups = 0;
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
                // its `chunk` lane words of f[0] (height ef4 values). The views are only read.
                unsafe {
                    batch.dispatch(
                        "mle_chunks",
                        &[
                            Arg::Buf(view, 0),
                            Arg::Buf(&state.f[0], 0),
                            Arg::Buf(&mu, col * 16),
                            Arg::Bytes(&bytes_of(&ple)[..chunk * chunk * 4]),
                            Arg::Bytes(bytes_of(&prm)),
                        ],
                        (height / chunk) * 4,
                    )
                };
                col += width;
            }
            for (i, x) in u.iter().enumerate() {
                let step = EqStep {
                    x: words_of(x),
                    half_len: 1 << i,
                    _pad: [0; 3],
                };
                // SAFETY: step i writes m[0] values [2^i, 2^(i+1)), inside its `height` values.
                unsafe {
                    batch.dispatch(
                        "whir_eq_step",
                        &[Arg::Buf(&state.m[0], 0), Arg::Bytes(bytes_of(&step))],
                        1 << i,
                    )
                };
            }
            groups = state.encode_partials(
                batch,
                &state.f[0],
                &state.m[0],
                &state.partials[0],
                height / 2,
            );
        })?;
        tracing::debug!(gpu_ms = gpu * 1e3, "whir_state_metal");
        drop(views);
        let mut state = state;
        state.groups = groups;
        Ok(state)
    }

    /// Records the partial sums of the round polynomial for `half` pairs; returns the groups used.
    fn encode_partials<'b>(
        &'b self,
        batch: &mut Batch<'_, 'b>,
        f: &'b MetalBuffer,
        m: &'b MetalBuffer,
        partials: &'b MetalBuffer,
        half: usize,
    ) -> usize {
        let groups = half.div_ceil(CM_GROUP).min(CM_MAX_GROUPS);
        let half = half as u32;
        // SAFETY: the kernel reads 2 * half values of f and m and writes 2 values per group of
        // `partials`, which has room for CM_MAX_GROUPS groups.
        unsafe {
            batch.dispatch_groups(
                "whir_cm_partials",
                &[
                    Arg::Buf(f, 0),
                    Arg::Buf(m, 0),
                    Arg::Buf(partials, 0),
                    Arg::Bytes(bytes_of(&half)),
                ],
                groups,
                CM_GROUP,
            )
        };
        groups
    }

    /// Values in the state.
    pub fn len(&self) -> usize {
        self.len
    }

    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// `f`'s multilinear coefficients. The slice starts the pooled buffer, so `buffer_view` of it
    /// is the buffer itself.
    pub fn f(&self) -> &[EF] {
        // SAFETY: the GPU work finished; the buffer holds `len` ef4 values, the layout of EF.
        unsafe { &self.f[self.cf].as_slice::<EF>()[..self.len] }
    }

    /// `w`'s moments.
    pub fn m(&self) -> &[EF] {
        // SAFETY: as in `f`.
        unsafe { &self.m[self.cm].as_slice::<EF>()[..self.len] }
    }

    /// The round polynomial at 1 and 2: `sum_y f(X, y) w(X, y)`. The latest `start`, `fold`
    /// (with `next`) or `accumulate` computed it.
    pub fn round_evals(&self) -> [EF; 2] {
        assert!(
            self.groups > 0,
            "openvm-metal: no partial sums for this state"
        );
        // SAFETY: the GPU work finished; `groups` pairs of ef4 values were written.
        let sums = unsafe { &self.partials[self.cp].as_slice::<EF>()[..2 * self.groups] };
        let mut s = [EF::ZERO; 2];
        for group in sums.chunks_exact(2) {
            s[0] += group[0];
            s[1] += group[1];
        }
        s
    }

    /// Folds the lowest variable at `alpha`, and (`next`) computes the next round's partial sums in
    /// the same command buffer. `false`: the state is unchanged (too short for the GPU, or a Metal
    /// failure, counted).
    pub fn fold(&mut self, alpha: EF, next: bool) -> bool {
        let half = self.len / 2;
        if !state_len_ok(self.ctx, half) {
            return false;
        }
        match self.gpu_fold(alpha, next, half) {
            Ok(groups) => {
                self.cf ^= 1;
                self.cm ^= 1;
                self.cp ^= 1;
                self.len = half;
                self.groups = groups;
                true
            }
            Err(e) => {
                fallback(Path::Whir, "WHIR fold", &e);
                false
            }
        }
    }

    fn gpu_fold(&self, alpha: EF, next: bool, half: usize) -> Result<usize, MetalError> {
        let (fs, ms) = (self.cf, self.cm);
        let prm = CmFoldParams {
            alpha: words_of(&alpha),
            beta0: words_of(&(EF::ONE - alpha)),
            beta1: words_of(&(alpha.double() - EF::ONE)),
            half_len: half as u32,
            _pad: [0; 3],
        };
        let mut groups = 0;
        let gpu = self.ctx.run(|batch| {
            // SAFETY: one thread per output value reads two values of each source and writes one
            // of each destination buffer; source and destination are different buffers.
            unsafe {
                batch.dispatch(
                    "whir_cm_fold",
                    &[
                        Arg::Buf(&self.f[fs], 0),
                        Arg::Buf(&self.m[ms], 0),
                        Arg::Buf(&self.f[fs ^ 1], 0),
                        Arg::Buf(&self.m[ms ^ 1], 0),
                        Arg::Bytes(bytes_of(&prm)),
                    ],
                    half,
                )
            };
            if next && half >= 2 {
                groups = self.encode_partials(
                    batch,
                    &self.f[fs ^ 1],
                    &self.m[ms ^ 1],
                    &self.partials[self.cp ^ 1],
                    half / 2,
                );
            }
        })?;
        tracing::debug!(gpu_ms = gpu * 1e3, half, "whir_fold_metal");
        injected_failure(FailPoint::WhirFold)?;
        Ok(groups)
    }

    /// `m[T] += gamma z0^T + sum_q gamma^(q + 2) zs[q]^T` (the moments of the `w_evals` update),
    /// then the next round's partial sums. `false`: the state is unchanged (shape not for the
    /// GPU, or a Metal failure, counted).
    pub fn accumulate(&mut self, z0: EF, gamma: EF, zs: &[F]) -> bool {
        if !w_shape_ok(self.ctx, self.len, zs.len()) || self.len < 4 {
            return false;
        }
        match self.gpu_accumulate(z0, gamma, zs) {
            Ok(groups) => {
                self.cm ^= 1;
                self.cp ^= 1;
                self.groups = groups;
                WHIR_GPU.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
                true
            }
            Err(e) => {
                fallback(Path::Whir, "WHIR moments", &e);
                false
            }
        }
    }

    fn gpu_accumulate(&self, z0: EF, gamma: EF, zs: &[F]) -> Result<usize, MetalError> {
        let dim = log2_strict_usize(self.len);
        let _span = info_span!("whir_w_metal", dim, points = zs.len()).entered();
        let tables = WTables::new(self.ctx, z0, gamma, zs, dim, true)?;
        let (src, dst) = (self.cm, self.cm ^ 1);
        let mut groups = 0;
        let gpu = self.ctx.run(|batch| {
            // SAFETY: both hold `len` ef4 values and are different buffers.
            unsafe { tables.encode(batch, &self.m[src], &self.m[dst]) };
            groups = self.encode_partials(
                batch,
                &self.f[self.cf],
                &self.m[dst],
                &self.partials[self.cp ^ 1],
                self.len / 2,
            );
        })?;
        tracing::debug!(gpu_ms = gpu * 1e3, "whir_w_metal");
        injected_failure(FailPoint::WhirW)?;
        Ok(groups)
    }

    /// The state on the host: `f` coefficients and `w` moments.
    pub fn into_host(self) -> (Vec<EF>, Vec<EF>) {
        (self.f().to_vec(), self.m().to_vec())
    }
}
