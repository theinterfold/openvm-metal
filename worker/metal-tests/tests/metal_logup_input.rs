//! openvm-metal: the LogUp GKR input built on the GPU. The compiler is checked row by row against
//! a plain evaluation of the expression DAG, without the GPU; the GPU input fraction by fraction
//! against the same evaluation, including CPU traces, padding, a pooled buffer full of invalid
//! words, failures after the GPU wrote, and layouts it must refuse.
#![cfg(target_os = "macos")]

mod common;

use openvm_stark_backend::{
    air_builders::symbolic::{
        symbolic_variable::{Entry, SymbolicVariable},
        SymbolicConstraintsDag, SymbolicExpressionDag, SymbolicExpressionNode,
    },
    interaction::Interaction,
    p3_field::{Field, PrimeCharacteristicRing},
    prover::{
        fractional_sumcheck_gkr::{Frac, GkrInputEvals},
        metal::{
            logup_gkr_input, stats,
            test_hooks::{logup_compiled_row, set_fail_point},
            FailPoint, LogupTrace,
        },
        stacked_pcs::{StackedLayout, StackedSlice},
    },
    test_utils::TestFixture,
    StarkEngine, SystemParams,
};
use openvm_stark_sdk::{config::baby_bear_poseidon2::*, p3_baby_bear::BabyBear};
use rand::{rngs::StdRng, Rng, SeedableRng};

type F = BabyBear;
type Dag = SymbolicConstraintsDag<F>;

const L_SKIP: usize = 4;

/// `(count, denominator without alpha)` of every interaction on one row, by evaluating every DAG
/// node in order, as the CPU prover's evaluator does.
fn reference_row(dag: &Dag, row: &[F], beta_pows: &[EF]) -> Vec<(F, EF)> {
    let mut vals: Vec<F> = Vec::with_capacity(dag.constraints.nodes.len());
    for node in &dag.constraints.nodes {
        let v = match *node {
            SymbolicExpressionNode::Variable(var) => match var.entry {
                Entry::Main {
                    part_index: 0,
                    offset: 0,
                } => row[var.index],
                _ => panic!("the reference evaluates local main cells only"),
            },
            SymbolicExpressionNode::Constant(c) => c,
            SymbolicExpressionNode::Add {
                left_idx,
                right_idx,
                ..
            } => vals[left_idx] + vals[right_idx],
            SymbolicExpressionNode::Sub {
                left_idx,
                right_idx,
                ..
            } => vals[left_idx] - vals[right_idx],
            SymbolicExpressionNode::Neg { idx, .. } => -vals[idx],
            SymbolicExpressionNode::Mul {
                left_idx,
                right_idx,
                ..
            } => vals[left_idx] * vals[right_idx],
            _ => panic!("the reference evaluates no selectors"),
        };
        vals.push(v);
    }
    dag.interactions
        .iter()
        .map(|int| {
            let b = F::from_u32(int.bus_index as u32 + 1);
            let denom = int
                .message
                .iter()
                .zip(beta_pows)
                .fold(beta_pows[int.message.len()] * b, |acc, (&m, &beta)| {
                    acc + beta * vals[m]
                });
            (vals[int.count], denom)
        })
        .collect()
}

fn random_ef(rng: &mut StdRng) -> EF {
    rng.random()
}

fn beta_pows(rng: &mut StdRng, n: usize) -> Vec<EF> {
    random_ef(rng).powers().take(n).collect()
}

/// The keygen DAGs of the fixture's AIRs.
fn dags(fixture: &common::LogupFixture) -> Vec<Dag> {
    let engine: BabyBearPoseidon2CpuEngine = StarkEngine::new(SystemParams::new_for_testing(16));
    let (pk, _) = engine.keygen(&TestFixture::<BabyBearPoseidon2Config>::airs(fixture));
    pk.per_air
        .into_iter()
        .map(|air| air.vk.symbolic_constraints)
        .collect()
}

#[test]
fn compiler_matches_the_dag_on_random_rows() {
    let fixture = common::LogupFixture {
        logup: vec![(41, 4), (6, 4)],
        self_interaction: vec![(5, 4)],
        seed: 0,
    };
    let dags = dags(&fixture);
    let mut rng = StdRng::seed_from_u64(1);
    let betas = beta_pows(&mut rng, 8);
    let alpha = random_ef(&mut rng);
    for (dag, width) in dags.iter().zip([41, 6]) {
        for _ in 0..64 {
            let row: Vec<F> = (0..width).map(|_| rng.random()).collect();
            let got = logup_compiled_row(dag, width, &betas, alpha, &row).expect("supported");
            let want = reference_row(dag, &row, &betas);
            assert_eq!(got.len(), want.len());
            for (i, ((p, q), (count, denom))) in got.iter().zip(&want).enumerate() {
                assert_eq!(*p, *count, "count of interaction {i}");
                assert_eq!(*q, *denom + alpha, "denominator of interaction {i}");
            }
        }
    }
    // Rotations stay on the CPU.
    let row = vec![F::ONE; 5];
    assert_eq!(
        logup_compiled_row(&dags[2], 5, &betas, alpha, &row).unwrap_err(),
        "rotation or preprocessed"
    );
}

/// A DAG over `nodes` with one interaction: count `count`, message `message`.
fn dag(nodes: Vec<SymbolicExpressionNode<F>>, count: usize, message: Vec<usize>) -> Dag {
    SymbolicConstraintsDag {
        constraints: SymbolicExpressionDag {
            nodes,
            constraint_idx: vec![],
        },
        interactions: vec![Interaction {
            message,
            count,
            bus_index: 3,
            count_weight: 1,
        }],
    }
}

fn var(entry: Entry, index: usize) -> SymbolicExpressionNode<F> {
    SymbolicExpressionNode::Variable(SymbolicVariable::new(entry, index))
}

fn main_var(index: usize) -> SymbolicExpressionNode<F> {
    var(
        Entry::Main {
            part_index: 0,
            offset: 0,
        },
        index,
    )
}

fn mul(l: usize, r: usize) -> SymbolicExpressionNode<F> {
    SymbolicExpressionNode::Mul {
        left_idx: l,
        right_idx: r,
        degree_multiple: 0,
    }
}

fn add(l: usize, r: usize) -> SymbolicExpressionNode<F> {
    SymbolicExpressionNode::Add {
        left_idx: l,
        right_idx: r,
        degree_multiple: 0,
    }
}

#[test]
fn compiler_refuses_what_the_gpu_cannot_do() {
    let mut rng = StdRng::seed_from_u64(2);
    let betas = beta_pows(&mut rng, 4);
    let alpha = random_ef(&mut rng);
    let width = 4;
    let row: Vec<F> = (0..width).map(|_| rng.random()).collect();
    let refuse = |d: &Dag, betas: &[EF], reason: &str| {
        assert_eq!(
            logup_compiled_row(d, width, betas, alpha, &row).unwrap_err(),
            reason
        );
    };
    let x = main_var;
    refuse(&dag(vec![x(4)], 0, vec![0]), &betas, "column index out of range");
    refuse(
        &dag(vec![x(0), SymbolicExpressionNode::IsFirstRow, mul(0, 1)], 2, vec![0]),
        &betas,
        "row selector",
    );
    refuse(&dag(vec![x(0), var(Entry::Public, 0)], 0, vec![1]), &betas, "public value");
    let other_part = Entry::Main {
        part_index: 1,
        offset: 0,
    };
    refuse(&dag(vec![var(other_part, 0)], 0, vec![0]), &betas, "not the common main");
    let next = Entry::Main {
        part_index: 0,
        offset: 1,
    };
    refuse(&dag(vec![var(next, 0)], 0, vec![0]), &betas, "rotation or preprocessed");
    let pre = Entry::Preprocessed { offset: 0 };
    refuse(&dag(vec![var(pre, 0)], 0, vec![0]), &betas, "rotation or preprocessed");
    // x0 * x1 * x2 has degree 3.
    refuse(
        &dag(vec![x(0), x(1), x(2), mul(0, 1), mul(3, 2)], 4, vec![0]),
        &betas,
        "degree above 2",
    );
    // A child after its parent, and node indices past the end.
    refuse(&dag(vec![add(1, 1), x(0)], 0, vec![1]), &betas, "node order is not topological");
    refuse(&dag(vec![x(0)], 7, vec![0]), &betas, "node index out of range");
    // A message as long as the beta powers.
    refuse(&dag(vec![x(0)], 0, vec![0, 0, 0, 0]), &betas, "message longer than beta powers");
    // (x0 + x1 + x2 + x3 + 1)^2 expands to 15 terms, within bounds; 64 columns squared does not.
    let mut nodes = vec![x(0), x(1), x(2), x(3), SymbolicExpressionNode::Constant(F::ONE)];
    nodes.extend([add(0, 1), add(5, 2), add(6, 3), add(7, 4), mul(8, 8)]);
    let ok = dag(nodes, 9, vec![8, 9]);
    let got = logup_compiled_row(&ok, width, &betas, alpha, &row).unwrap();
    let want = reference_row(&ok, &row, &betas);
    assert_eq!(got, vec![(want[0].0, want[0].1 + alpha)]);
    let wide = 64;
    let mut nodes: Vec<_> = (0..wide).map(main_var).collect();
    nodes.push(add(0, 1));
    for i in 2..wide {
        nodes.push(add(wide + i - 2, i));
    }
    let sum = nodes.len() - 1;
    nodes.push(mul(sum, sum));
    let big = dag(nodes.clone(), sum + 1, vec![0]);
    let wide_row = vec![F::ONE; wide];
    assert_eq!(
        logup_compiled_row(&big, wide, &betas, alpha, &wide_row).unwrap_err(),
        "too many terms"
    );
    // Terms that cancel: x0 - x0 + 0 is the zero count.
    let nodes = vec![
        x(0),
        SymbolicExpressionNode::Sub {
            left_idx: 0,
            right_idx: 0,
            degree_multiple: 0,
        },
    ];
    let zero = dag(nodes, 1, vec![0]);
    let got = logup_compiled_row(&zero, width, &betas, alpha, &row).unwrap();
    assert_eq!(got[0].0, F::ZERO);
}

/// A GKR input setup: traces sorted by height (as the prover sorts them), their layout, and the
/// reference fractions.
struct Input {
    dags: Vec<Dag>,
    mains: Vec<(Vec<F>, usize, usize)>,
    eligible: Vec<bool>,
    layout: StackedLayout,
    len: usize,
    betas: Vec<EF>,
    alpha: EF,
}

impl Input {
    fn new(seed: u64) -> Self {
        // GPU: (41 columns, 2^9 rows), (6, 2^8) and the third trace (6, 2^7), unless it is
        // marked ineligible; CPU: a 4-row trace lifted to 16 rows, a trace with rotations.
        let fixture = common::LogupFixture {
            logup: vec![(41, 9), (6, 8), (6, 7), (6, 2)],
            self_interaction: vec![(5, 6)],
            seed,
        };
        let dags = dags(&fixture);
        let mut rng = StdRng::seed_from_u64(seed);
        let shapes = [(41, 9), (6, 8), (6, 7), (6, 2), (5, 6)];
        let mains: Vec<(Vec<F>, usize, usize)> = shapes
            .iter()
            .map(|&(w, log_h)| ((0..w << log_h).map(|_| rng.random()).collect(), w, 1 << log_h))
            .collect();
        let meta: Vec<(usize, usize)> = dags
            .iter()
            .zip(&shapes)
            .map(|(d, &(_, log_h))| (d.interactions.len(), log_h.max(L_SKIP)))
            .collect();
        let total: usize = meta.iter().map(|&(n, log_h)| n << log_h).sum();
        // Room for GPU padding.
        let log_len = (total + 4096).next_power_of_two().ilog2() as usize;
        let layout = StackedLayout::new(0, log_len, meta).unwrap();
        let betas = beta_pows(&mut rng, 8);
        let alpha = random_ef(&mut rng);
        Input {
            dags,
            mains,
            eligible: vec![true, true, false, true, true],
            layout,
            len: 1 << log_len,
            betas,
            alpha,
        }
    }

    fn traces(&self) -> Vec<LogupTrace<'_, F>> {
        self.dags
            .iter()
            .zip(&self.mains)
            .zip(&self.eligible)
            .map(|((dag, (main, width, height)), &gpu_eligible)| LogupTrace {
                dag,
                main,
                width: *width,
                height: *height,
                gpu_eligible,
            })
            .collect()
    }

    fn rows(&self, t: usize) -> Vec<Vec<(F, EF)>> {
        let (main, width, _) = &self.mains[t];
        main.chunks_exact(*width)
            .map(|row| {
                if self.dags[t].constraints.nodes.iter().any(|n| {
                    matches!(n, SymbolicExpressionNode::Variable(v) if v.entry.offset() == Some(1))
                }) {
                    // The rotation trace: its count and message use the next row too, which
                    // the CPU prover evaluates; any fixed values do for the layout test.
                    vec![(F::ONE, EF::ONE); self.dags[t].interactions.len()]
                } else {
                    reference_row(&self.dags[t], row, &self.betas)
                }
            })
            .collect()
    }

    fn build(&self) -> Option<GkrInputEvals<EF>> {
        let rows = |t: usize| self.rows(t);
        logup_gkr_input(
            self.len,
            &self.traces(),
            &self.layout,
            &self.betas,
            self.alpha,
            &rows,
        )
    }

    /// The input as the CPU prover builds it.
    fn reference(&self) -> Vec<Frac<EF>> {
        let mut out = vec![
            Frac {
                p: EF::ZERO,
                q: self.alpha
            };
            self.len
        ];
        let rows: Vec<_> = (0..self.dags.len()).map(|t| self.rows(t)).collect();
        for &(t, i, s) in &self.layout.sorted_cols {
            let height = self.mains[t].2;
            let len = s.len(0);
            let norm = F::from_usize(len / height).inverse();
            for k in 0..len {
                let (count, denom) = rows[t][k % height][i];
                out[s.row_idx + k] = Frac {
                    p: (count * norm).into(),
                    q: denom + self.alpha,
                };
            }
        }
        out
    }
}

fn assert_same(got: &[Frac<EF>], want: &[Frac<EF>], what: &str) {
    assert_eq!(got.len(), want.len());
    for (k, (a, b)) in got.iter().zip(want).enumerate() {
        assert!(a.p == b.p && a.q == b.q, "{what}: fraction {k} differs");
    }
}

/// Leaves a pooled buffer of the input's size full of words that are not field values, so the
/// next input gets it back.
fn poison_pool(len: usize) {
    let mut evals = GkrInputEvals::<EF>::zeroed(len);
    // SAFETY: `len` fractions of 8 u32 words each; nothing else uses them.
    let words =
        unsafe { std::slice::from_raw_parts_mut(evals.as_mut_ptr().cast::<u32>(), len * 8) };
    words.fill(u32::MAX);
}

#[test]
fn gpu_input_matches_the_cpu_input() {
    let _lock = common::setup();
    let input = Input::new(11);
    let want = input.reference();
    for round in 0..3 {
        if round == 2 {
            poison_pool(input.len);
        }
        let before = stats();
        let got = input.build().expect("a GPU input");
        let after = stats();
        assert_same(&got, &want, &format!("round {round}"));
        // The 41- and 6-column traces; not the ineligible, lifted or rotation ones.
        assert_eq!(after.gkr_input_gpu - before.gkr_input_gpu, 2, "{after:?}");
        assert_eq!(after.gkr_input_fallback, before.gkr_input_fallback, "{after:?}");
    }
}

#[test]
fn gpu_input_failures_fall_back_to_the_cpu() {
    let _lock = common::setup();
    let input = Input::new(12);
    let want = input.reference();

    // Every GPU part fails after it wrote: the CPU rewrites both traces and the padding.
    set_fail_point(FailPoint::GkrInputTrace);
    let before = stats();
    let got = input.build();
    set_fail_point(FailPoint::None);
    let after = stats();
    assert_same(&got.expect("a CPU-written input"), &want, "after GPU failures");
    assert_eq!(after.gkr_input_gpu, before.gkr_input_gpu, "{after:?}");
    assert_eq!(after.gkr_input_fallback - before.gkr_input_fallback, 3, "{after:?}");

    // No pooled buffer: nothing is built here.
    set_fail_point(FailPoint::GkrInput);
    let got = input.build();
    set_fail_point(FailPoint::None);
    assert!(got.is_none());
}

#[test]
fn gpu_input_refuses_unexpected_layouts() {
    let _lock = common::setup();
    let input = Input::new(13);
    let before = stats();

    // A gap between two slices.
    let mut gap = Input::new(13);
    gap.layout.sorted_cols[1].2.row_idx += 1;
    assert!(gap.build().is_none(), "gap");
    // A trace index past the traces.
    let mut bad = Input::new(13);
    bad.layout.sorted_cols[0].0 = 99;
    assert!(bad.build().is_none(), "trace index");
    // A length the GPU GKR does not take (not a power of two).
    let mut odd = Input::new(13);
    odd.len -= 1;
    assert!(odd.build().is_none(), "length");
    // A main trace shorter than width * height goes to the CPU (here: the reference rows).
    let mut short = Input::new(13);
    let (main, width, height) = &mut short.mains[0];
    main.truncate(*width * *height - 1);
    let rows_ok = Input::new(13);
    let got = {
        let rows = |t: usize| rows_ok.rows(t);
        logup_gkr_input(
            short.len,
            &short.traces(),
            &short.layout,
            &short.betas,
            short.alpha,
            &rows,
        )
    };
    assert_same(&got.expect("an input"), &input.reference(), "short main");

    let after = stats();
    assert_eq!(
        after.gkr_input_fallback, before.gkr_input_fallback,
        "{after:?}"
    );
    // Only the 6-column GPU trace of the short-main input ran on the GPU.
    assert_eq!(after.gkr_input_gpu - before.gkr_input_gpu, 1, "{after:?}");
}

/// A layout with one interaction placed twice (at successive addresses) or with a slice longer
/// than the input: the GPU must refuse it before writing anything, without a fallback count, and
/// without a shift that wraps in release builds.
#[test]
fn gpu_input_refuses_repeated_or_huge_slices() {
    let _lock = common::setup();
    let before = stats();

    // The second slice of trace 0 names the first slice's interaction again. Both slices are
    // contiguous, so only the per-trace check catches it.
    let mut dup = Input::new(14);
    let (t0, i0, _) = dup.layout.sorted_cols[0];
    assert_eq!(
        dup.layout.sorted_cols[1].0, t0,
        "the first two slices are trace 0's"
    );
    dup.layout.sorted_cols[1].1 = i0;
    assert!(dup.build().is_none(), "repeated interaction");

    // A repeated interaction later in the layout, after other interactions of the trace.
    let mut late = Input::new(14);
    let (t0, i0, _) = late.layout.sorted_cols[0];
    let k = late
        .layout
        .sorted_cols
        .iter()
        .rposition(|&(t, _, _)| t == t0)
        .unwrap();
    assert!(k > 1);
    late.layout.sorted_cols[k].1 = i0;
    assert!(late.build().is_none(), "repeated interaction, later");

    // Log heights whose shift does not fit a word (wraps to a plausible length in release), and
    // one that fits a word but not the input.
    for log_height in [usize::MAX, 64 + 9, 63, 62, 40] {
        let mut huge = Input::new(14);
        let s = huge.layout.sorted_cols[0].2;
        huge.layout.sorted_cols[0].2 = StackedSlice::new(s.col_idx, s.row_idx, log_height);
        assert!(huge.build().is_none(), "log height {log_height}");
    }

    let after = stats();
    assert_eq!(after.gkr_input_gpu, before.gkr_input_gpu, "{after:?}");
    assert_eq!(
        after.gkr_input_fallback, before.gkr_input_fallback,
        "{after:?}"
    );
}
