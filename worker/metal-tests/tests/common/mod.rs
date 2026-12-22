//! Shared by the Metal test binaries: the counter lock and the plain CPU Merkle reference.
#![allow(dead_code)]

use openvm_stark_backend::p3_symmetric::{
    CryptographicHasher, PaddingFreeSponge, PseudoCompressionFunction, TruncatedPermutation,
};
use openvm_stark_sdk::p3_baby_bear::{default_babybear_poseidon2_16, BabyBear};

pub type Digest = [BabyBear; 8];

/// Serializes the tests of one binary: they read process-wide counters.
static COUNTERS: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Takes the counter lock and lets small inputs reach the GPU.
pub fn setup() -> std::sync::MutexGuard<'static, ()> {
    let guard = COUNTERS.lock().unwrap_or_else(|e| e.into_inner());
    if std::env::var_os("OPENVM_METAL_MIN_LEN").is_none() {
        std::env::set_var("OPENVM_METAL_MIN_LEN", "64");
    }
    guard
}

/// Logs to the terminal with `RUST_LOG`, or `default` without it. Several benches of one binary may
/// call it: the first call wins.
pub fn log_to_terminal(default: &str) {
    let filter = std::env::var("RUST_LOG").unwrap_or_else(|_| default.into());
    let _ = tracing_subscriber::fmt()
        .with_env_filter(tracing_subscriber::EnvFilter::new(filter))
        .with_span_events(tracing_subscriber::fmt::format::FmtSpan::CLOSE)
        .try_init();
}

/// Random traces that stack into exactly `width` columns of `2^log_h` rows (`width` a multiple of
/// 4): each is twice as wide and half as high as the one before, down to `2^l_skip` rows, below which
/// stacking would pad them.
pub fn stacking_traces(
    rng: &mut rand::rngs::StdRng,
    log_h: usize,
    width: usize,
    l_skip: usize,
) -> Vec<RowMajorMatrix<BabyBear>> {
    use rand::Rng;
    assert!(
        width >= 4 && width.is_multiple_of(4),
        "a width of 4, 8, 12, ..."
    );
    assert!(log_h >= l_skip, "at least 2^{l_skip} rows");
    (0..width / 4)
        .map(|k| {
            let k = k.min(log_h - l_skip);
            let w = 4usize << k;
            let values = (0..w << (log_h - k)).map(|_| rng.random()).collect();
            RowMajorMatrix::new(values, w)
        })
        .collect()
}

/// The CPU backend's tree, written plainly: leaves are sponge hashes of rows; the first
/// log2(rows_per_query) layers pair digests `query_stride` apart; the rest pair neighbours.
pub fn reference_layers(
    vals: &[BabyBear],
    width: usize,
    height: usize,
    rpq: usize,
) -> Vec<Vec<Digest>> {
    let perm = default_babybear_poseidon2_16();
    let sponge = PaddingFreeSponge::<_, 16, 8, 8>::new(perm.clone());
    let compress = TruncatedPermutation::<_, 2, 8, 16>::new(perm);
    let mut layer: Vec<Digest> = (0..height)
        .map(|r| sponge.hash_slice(&vals[r * width..(r + 1) * width]))
        .collect();
    let qs = height / rpq;
    for _ in 0..rpq.trailing_zeros() {
        layer = (0..layer.len() / 2)
            .map(|i| {
                let (x, y) = (i / qs, i % qs);
                compress.compress([layer[2 * x * qs + y], layer[(2 * x + 1) * qs + y]])
            })
            .collect();
    }
    let mut layers = vec![layer];
    while layers.last().unwrap().len() > 1 {
        let next = layers
            .last()
            .unwrap()
            .chunks_exact(2)
            .map(|p| compress.compress([p[0], p[1]]))
            .collect();
        layers.push(next);
    }
    layers
}

// ---- LogUp GKR input -----------------------------------------------------------------------

use std::sync::Arc;

use openvm_stark_backend::{
    interaction::{BusIndex, InteractionBuilder},
    p3_air::{Air, BaseAir, BaseAirWithPublicValues},
    p3_field::PrimeCharacteristicRing,
    p3_matrix::{dense::RowMajorMatrix, Matrix},
    prover::{AirProvingContext, ColMajorMatrix, CpuColMajorBackend, ProvingContext},
    test_utils::{
        dummy_airs::interaction::self_interaction_air::{SelfInteractionAir, SelfInteractionChip},
        TestFixture,
    },
    AirRef, PartitionedBaseAir, StarkProtocolConfig,
};
use rand::{rngs::StdRng, Rng, SeedableRng};

/// Interactions of degree 2 over the current row only, as most interaction volume in OpenVM
/// segments: a count and a message with products, constants and repeated monomials that the GKR
/// input compiler merges, and one pair per column. Every interaction is sent and received on the
/// same row, so the LogUp sum is zero for any trace.
#[derive(Clone, Copy, Debug)]
pub struct LogupAir {
    pub width: usize,
    pub bus: BusIndex,
}

impl<F> BaseAir<F> for LogupAir {
    fn width(&self) -> usize {
        self.width
    }
}
impl<F> BaseAirWithPublicValues<F> for LogupAir {}
impl<F> PartitionedBaseAir<F> for LogupAir {}

impl<AB: InteractionBuilder> Air<AB> for LogupAir {
    fn eval(&self, builder: &mut AB) {
        assert!(self.width >= 6);
        let main = builder.main();
        let local = main.row_slice(0).expect("one row");
        let x: Vec<AB::Expr> = (*local).iter().map(|&v| v.into()).collect();
        let c = |n: u32| AB::Expr::from_u32(n);
        let count =
            x[0].clone() * x[1].clone() + x[2].clone() - x[1].clone() * x[0].clone() * c(3) + c(5);
        let message = vec![
            x[0].clone() + x[1].clone() * c(2),
            x[2].clone() * x[3].clone() - x[3].clone() * x[2].clone() * c(2) + x[5].clone(),
            c(7),
            (x[4].clone() + AB::Expr::ONE) * (x[5].clone() - x[4].clone()),
        ];
        builder.push_interaction(self.bus, message.clone(), count.clone(), 1);
        builder.push_interaction(self.bus, message, -count, 1);
        for (i, xi) in x.iter().enumerate() {
            let message = vec![xi.clone(), c(i as u32)];
            builder.push_interaction(self.bus + 1, message.clone(), xi.clone(), 1);
            builder.push_interaction(self.bus + 1, message, -xi.clone(), 1);
        }
    }
}

/// [`LogupAir`] traces of the given `(width, log_height)` (random values), then
/// [`SelfInteractionAir`] traces (rotations, so their GKR input stays on the CPU).
pub struct LogupFixture {
    pub logup: Vec<(usize, usize)>,
    pub self_interaction: Vec<(usize, usize)>,
    pub seed: u64,
}

impl<SC: StarkProtocolConfig> TestFixture<SC> for LogupFixture {
    fn airs(&self) -> Vec<AirRef<SC>> {
        let logup = self.logup.iter().enumerate().map(|(i, &(width, _))| {
            Arc::new(LogupAir {
                width,
                bus: 2 * i as BusIndex,
            }) as AirRef<SC>
        });
        let rot = self.self_interaction.iter().map(|&(width, _)| {
            Arc::new(SelfInteractionAir {
                width,
                bus_index: 100,
            }) as AirRef<SC>
        });
        logup.chain(rot).collect()
    }

    fn generate_proving_ctx(&self) -> ProvingContext<CpuColMajorBackend<SC>> {
        let mut rng = StdRng::seed_from_u64(self.seed);
        let logup = self.logup.iter().map(|&(width, log_height)| {
            let values = (0..width << log_height)
                .map(|_| SC::F::from_u32(rng.random_range(0..1 << 30)))
                .collect();
            let trace = RowMajorMatrix::new(values, width);
            AirProvingContext::simple_no_pis(ColMajorMatrix::from_row_major(&trace))
        });
        let logup: Vec<_> = logup.collect();
        let rot = self.self_interaction.iter().map(|&(width, log_height)| {
            SelfInteractionChip { width, log_height }.generate_proving_ctx::<SC>()
        });
        ProvingContext {
            per_trace: logup.into_iter().chain(rot).enumerate().collect(),
        }
    }
}
