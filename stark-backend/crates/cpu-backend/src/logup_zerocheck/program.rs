//! openvm-metal: one AIR's constraint and interaction DAG as a register tape.
//!
//! The original evaluators walk every DAG node (zerocheck) or every interaction expression tree
//! (LogUp) at each point. This module compiles the DAG once per proof into straight-line register
//! code that evaluates each live node once for all three sums:
//!
//! ```text
//! ZC  = sum_k lambda^k C_k
//! NUM = sum_i eq_3b[i] count_i
//! DEN = sum_i eq_3b[i] (beta^len_i (bus_i + 1) + sum_j beta^j msg_ij)
//! ```
//!
//! Each sum is a linear combination of DAG roots, so the weights stay on the roots: a node that
//! is a root several times (also of several sums) is evaluated once and its weights are added.
//! Roots that are constants (also through public values) and the bus term go into a constant
//! that the caller multiplies by the sum of the `eq` weights. Field arithmetic is exact, so the
//! sums equal the original ones.

use std::collections::HashMap;

use openvm_stark_backend::air_builders::symbolic::{
    symbolic_variable::Entry, SymbolicConstraintsDag, SymbolicExpressionNode,
};
use p3_field::Field;

/// The zerocheck sum.
pub(crate) const ZC: usize = 0;
/// The LogUp numerator.
pub(crate) const NUM: usize = 1;
/// The LogUp denominator.
pub(crate) const DEN: usize = 2;

/// Tape with only the zerocheck roots.
pub(crate) const TAPE_ZC: usize = 0;
/// Tape with only the LogUp roots.
pub(crate) const TAPE_LOGUP: usize = 1;
/// Tape with all roots.
pub(crate) const TAPE_BOTH: usize = 2;

/// A value the caller writes into an input register before each evaluation.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Input {
    /// `is_first_row` (0), `is_transition` (1) or `is_last_row` (2).
    Sel(u8),
    /// Column `col` of trace part `part` (the preprocessed trace first if the AIR has one, then
    /// the cached mains, then the common main), at the next row when `rot`.
    Col { part: u32, col: u32, rot: bool },
}

/// One tape step. Registers are indices into the evaluation's register file.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Op {
    Add(u32, u32, u32),
    Sub(u32, u32, u32),
    Mul(u32, u32, u32),
    Neg(u32, u32),
    /// Add the four registers, times the weights of `group`, to sum `kind`.
    Acc {
        kind: u8,
        group: u32,
        regs: [u32; 4],
    },
}

/// How one weight term of a root comes from the proof's challenges.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Term {
    /// `lambda^k` for constraint `k`.
    Lambda(u32),
    /// `eq_3b[i]` for the count of interaction `i`.
    Eq3b(u32),
    /// `eq_3b[i] * beta^j` for message field `j` of interaction `i`.
    Eq3bBeta(u32, u32),
}

/// Straight-line code for one set of sums. The fields stay private: [`Tape::run`] relies on
/// `build_tape`'s check of every register index.
pub(crate) struct Tape {
    ops: Vec<Op>,
    /// Registers: the inputs, then the constants, then temporaries.
    n_regs: usize,
    /// Per sum: groups of four root slots; [`PAD`] marks a weight of zero.
    groups: [Vec<[u32; 4]>; 3],
}

/// Slot of a padding lane in [`Tape::groups`].
pub(crate) const PAD: u32 = u32::MAX;

/// One AIR's compiled DAG.
pub(crate) struct Program<F> {
    /// Input registers `0..inputs.len()`.
    pub inputs: Vec<Input>,
    /// Constant registers, right after the inputs.
    pub consts: Vec<F>,
    /// Per sum: the number of root slots and each slot's weight terms `(slot, term)`.
    pub n_slots: [usize; 3],
    pub slot_terms: [Vec<(u32, Term)>; 3],
    /// Roots with a constant value: `(sum, value, term)`.
    pub const_roots: Vec<(u8, F, Term)>,
    /// Per interaction: `(message length, bus index)`, for the denominator's constant.
    pub buses: Vec<(u32, u32)>,
    /// Tapes indexed by [`TAPE_ZC`], [`TAPE_LOGUP`], [`TAPE_BOTH`]; `None` when that tape has no
    /// sums.
    pub tapes: [Option<Tape>; 3],
    /// Degree bound of the zerocheck roots, with every input of degree 1.
    pub deg_zc: usize,
    /// Degree bound of the interaction roots.
    pub deg_logup: usize,
    pub n_constraints: usize,
}

/// A node's value: a constant, an input register or a computed node.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum V {
    Const(u32),
    In(u32),
    Node(u32),
}

#[derive(Clone, Copy, Debug)]
enum VOp {
    Add(u32, V, V),
    Sub(u32, V, V),
    Mul(u32, V, V),
    Neg(u32, V),
}

impl VOp {
    fn operands(&self) -> [Option<V>; 2] {
        match *self {
            VOp::Add(_, a, b) | VOp::Sub(_, a, b) | VOp::Mul(_, a, b) => [Some(a), Some(b)],
            VOp::Neg(_, a) => [Some(a), None],
        }
    }
}

#[derive(Default)]
struct Pool<F> {
    consts: Vec<F>,
    const_ids: HashMap<F, u32>,
    inputs: Vec<Input>,
    input_ids: HashMap<Input, u32>,
}

impl<F: Field> Pool<F> {
    fn konst(&mut self, c: F) -> V {
        let next = self.consts.len() as u32;
        let consts = &mut self.consts;
        V::Const(*self.const_ids.entry(c).or_insert_with(|| {
            consts.push(c);
            next
        }))
    }

    fn input(&mut self, i: Input) -> V {
        let next = self.inputs.len() as u32;
        let inputs = &mut self.inputs;
        V::In(*self.input_ids.entry(i).or_insert_with(|| {
            inputs.push(i);
            next
        }))
    }
}

enum Emit {
    Op(VOp),
    Acc { kind: u8, group: u32, vals: [V; 4] },
}

/// Compiles `dag` for a trace with parts of `widths` (preprocessed first if `has_preprocessed`).
/// Returns `None` for shapes the original evaluators handle and this one does not: challenges,
/// rotations other than 0 and 1, a rotation without `needs_next`, out-of-range indices or a DAG
/// that is not in topological order.
pub(crate) fn compile<F: Field>(
    dag: &SymbolicConstraintsDag<F>,
    public_values: &[F],
    widths: &[usize],
    has_preprocessed: bool,
    needs_next: bool,
) -> Option<Program<F>> {
    let nodes = &dag.constraints.nodes;
    // Every index below is narrowed to u32.
    let fits = |n: usize| u32::try_from(n).is_ok();
    if !fits(nodes.len())
        || !fits(dag.constraints.constraint_idx.len())
        || !fits(dag.interactions.len())
        || dag.interactions.iter().any(|i| !fits(i.message.len()))
        || !fits(widths.len())
    {
        return None;
    }
    let mut pool = Pool::<F>::default();
    let mut vals: Vec<V> = Vec::with_capacity(nodes.len());
    let mut degs: Vec<usize> = Vec::with_capacity(nodes.len());
    let mut vops: Vec<Option<VOp>> = Vec::with_capacity(nodes.len());

    for (n, node) in nodes.iter().enumerate() {
        let operand = |idx: usize| (idx < n).then(|| (vals[idx], degs[idx]));
        let (val, deg, vop) = match *node {
            SymbolicExpressionNode::Variable(var) => {
                let (part, offset) = match var.entry {
                    Entry::Preprocessed { offset } => {
                        if !has_preprocessed {
                            return None;
                        }
                        (0, offset)
                    }
                    Entry::Main { part_index, offset } => (
                        usize::from(has_preprocessed).checked_add(part_index)?,
                        offset,
                    ),
                    Entry::Public => {
                        let v = *public_values.get(var.index)?;
                        vals.push(pool.konst(v));
                        degs.push(0);
                        vops.push(None);
                        continue;
                    }
                    Entry::Challenge => return None,
                };
                if offset > 1 || (offset == 1 && !needs_next) || var.index >= *widths.get(part)? {
                    return None;
                }
                let v = pool.input(Input::Col {
                    part: u32::try_from(part).ok()?,
                    col: u32::try_from(var.index).ok()?,
                    rot: offset == 1,
                });
                (v, 1, None)
            }
            SymbolicExpressionNode::IsFirstRow => (pool.input(Input::Sel(0)), 1, None),
            SymbolicExpressionNode::IsTransition => (pool.input(Input::Sel(1)), 1, None),
            SymbolicExpressionNode::IsLastRow => (pool.input(Input::Sel(2)), 1, None),
            SymbolicExpressionNode::Constant(c) => (pool.konst(c), 0, None),
            SymbolicExpressionNode::Add {
                left_idx,
                right_idx,
                ..
            }
            | SymbolicExpressionNode::Sub {
                left_idx,
                right_idx,
                ..
            }
            | SymbolicExpressionNode::Mul {
                left_idx,
                right_idx,
                ..
            } => {
                let (a, da) = operand(left_idx)?;
                let (b, db) = operand(right_idx)?;
                let ca = match a {
                    V::Const(i) => Some(pool.consts[i as usize]),
                    _ => None,
                };
                let cb = match b {
                    V::Const(i) => Some(pool.consts[i as usize]),
                    _ => None,
                };
                match node {
                    SymbolicExpressionNode::Add { .. } => match (ca, cb) {
                        (Some(x), Some(y)) => (pool.konst(x + y), 0, None),
                        (Some(x), None) if x.is_zero() => (b, db, None),
                        (None, Some(y)) if y.is_zero() => (a, da, None),
                        _ => (
                            V::Node(n as u32),
                            da.max(db),
                            Some(VOp::Add(n as u32, a, b)),
                        ),
                    },
                    SymbolicExpressionNode::Sub { .. } => match (ca, cb) {
                        (Some(x), Some(y)) => (pool.konst(x - y), 0, None),
                        (None, Some(y)) if y.is_zero() => (a, da, None),
                        _ => (
                            V::Node(n as u32),
                            da.max(db),
                            Some(VOp::Sub(n as u32, a, b)),
                        ),
                    },
                    _ => match (ca, cb) {
                        (Some(x), Some(y)) => (pool.konst(x * y), 0, None),
                        (Some(x), None) | (None, Some(x)) if x.is_zero() => {
                            (pool.konst(F::ZERO), 0, None)
                        }
                        (Some(x), None) if x.is_one() => (b, db, None),
                        (None, Some(y)) if y.is_one() => (a, da, None),
                        _ => (
                            V::Node(n as u32),
                            da.saturating_add(db),
                            Some(VOp::Mul(n as u32, a, b)),
                        ),
                    },
                }
            }
            SymbolicExpressionNode::Neg { idx, .. } => {
                let (a, da) = operand(idx)?;
                match a {
                    V::Const(i) => (pool.konst(-pool.consts[i as usize]), 0, None),
                    _ => (V::Node(n as u32), da, Some(VOp::Neg(n as u32, a))),
                }
            }
        };
        vals.push(val);
        degs.push(deg);
        vops.push(vop);
    }

    // Roots, deduplicated per sum by value.
    let mut n_slots = [0usize; 3];
    let mut slot_terms: [Vec<(u32, Term)>; 3] = Default::default();
    let mut slot_of: [HashMap<V, u32>; 3] = Default::default();
    // Per sum: slot -> value, in slot order.
    let mut slot_vals: [Vec<V>; 3] = Default::default();
    let mut const_roots = Vec::new();
    let mut deg = [0usize; 3];
    let mut add_root = |kind: usize, idx: usize, term: Term| -> Option<()> {
        let v = *vals.get(idx)?;
        if let V::Const(i) = v {
            const_roots.push((kind as u8, pool.consts[i as usize], term));
            return Some(());
        }
        deg[kind] = deg[kind].max(degs[idx]);
        let next = n_slots[kind] as u32;
        let slot = *slot_of[kind].entry(v).or_insert_with(|| {
            slot_vals[kind].push(v);
            next
        });
        if slot == next {
            n_slots[kind] += 1;
        }
        slot_terms[kind].push((slot, term));
        Some(())
    };
    for (k, &idx) in dag.constraints.constraint_idx.iter().enumerate() {
        add_root(ZC, idx, Term::Lambda(k as u32))?;
    }
    let mut buses = Vec::with_capacity(dag.interactions.len());
    for (i, interaction) in dag.interactions.iter().enumerate() {
        add_root(NUM, interaction.count, Term::Eq3b(i as u32))?;
        for (j, &idx) in interaction.message.iter().enumerate() {
            add_root(DEN, idx, Term::Eq3bBeta(i as u32, j as u32))?;
        }
        buses.push((
            interaction.message.len() as u32,
            interaction.bus_index as u32,
        ));
    }

    let Pool { consts, inputs, .. } = pool;
    let n_in = inputs.len();
    let n_const = consts.len();
    let has_zc = !dag.constraints.constraint_idx.is_empty();
    let has_logup = !dag.interactions.is_empty();
    let tape = |kinds: &[usize]| -> Option<Tape> {
        build_tape(&vops, &slot_vals, kinds, n_in, n_const, nodes.len())
    };
    let tapes = [
        if has_zc { tape(&[ZC]) } else { None },
        if has_logup { tape(&[NUM, DEN]) } else { None },
        if has_zc && has_logup {
            tape(&[ZC, NUM, DEN])
        } else {
            None
        },
    ];
    Some(Program {
        inputs,
        consts,
        n_slots,
        slot_terms,
        const_roots,
        buses,
        tapes,
        deg_zc: deg[ZC],
        deg_logup: deg[NUM].max(deg[DEN]),
        n_constraints: dag.constraints.constraint_idx.len(),
    })
}

/// Dead-code elimination, root grouping and register allocation for the roots of `kinds`.
fn build_tape(
    vops: &[Option<VOp>],
    slot_vals: &[Vec<V>; 3],
    kinds: &[usize],
    n_in: usize,
    n_const: usize,
    n_nodes: usize,
) -> Option<Tape> {
    // Live nodes: reachable from the roots of `kinds`.
    let mut live = vec![false; n_nodes];
    let mut stack: Vec<u32> = Vec::new();
    for &kind in kinds {
        for v in &slot_vals[kind] {
            if let V::Node(n) = *v {
                stack.push(n);
            }
        }
    }
    while let Some(n) = stack.pop() {
        if std::mem::replace(&mut live[n as usize], true) {
            continue;
        }
        let vop = vops[n as usize]?;
        for v in vop.operands().into_iter().flatten() {
            if let V::Node(m) = v {
                if !live[m as usize] {
                    stack.push(m);
                }
            }
        }
    }

    // Root slots of each node, per sum, for the accumulation right after it is computed.
    let mut node_roots: HashMap<u32, Vec<(usize, u32)>> = HashMap::new();
    let mut emits: Vec<Emit> = Vec::new();
    let mut groups: [Vec<[u32; 4]>; 3] = Default::default();
    let mut pending: [Vec<(u32, V)>; 3] = Default::default();
    let push_root = |kind: usize,
                     slot: u32,
                     v: V,
                     pending: &mut [Vec<(u32, V)>; 3],
                     groups: &mut [Vec<[u32; 4]>; 3],
                     emits: &mut Vec<Emit>| {
        pending[kind].push((slot, v));
        if pending[kind].len() == 4 {
            let p = std::mem::take(&mut pending[kind]);
            emits.push(Emit::Acc {
                kind: kind as u8,
                group: groups[kind].len() as u32,
                vals: [p[0].1, p[1].1, p[2].1, p[3].1],
            });
            groups[kind].push([p[0].0, p[1].0, p[2].0, p[3].0]);
        }
    };
    for &kind in kinds {
        for (slot, v) in slot_vals[kind].iter().enumerate() {
            match *v {
                // Inputs are there from the start.
                V::In(_) => push_root(kind, slot as u32, *v, &mut pending, &mut groups, &mut emits),
                V::Node(n) => node_roots.entry(n).or_default().push((kind, slot as u32)),
                V::Const(_) => unreachable!("constant roots are folded"),
            }
        }
    }
    for (n, vop) in vops.iter().enumerate() {
        if !live[n] {
            continue;
        }
        let vop = (*vop)?;
        emits.push(Emit::Op(vop));
        if let Some(roots) = node_roots.get(&(n as u32)) {
            for &(kind, slot) in roots {
                push_root(
                    kind,
                    slot,
                    V::Node(n as u32),
                    &mut pending,
                    &mut groups,
                    &mut emits,
                );
            }
        }
    }
    for &kind in kinds {
        let p = std::mem::take(&mut pending[kind]);
        if p.is_empty() {
            continue;
        }
        let mut vals = [p[0].1; 4];
        let mut slots = [PAD; 4];
        for (i, &(slot, v)) in p.iter().enumerate() {
            vals[i] = v;
            slots[i] = slot;
        }
        emits.push(Emit::Acc {
            kind: kind as u8,
            group: groups[kind].len() as u32,
            vals,
        });
        groups[kind].push(slots);
    }

    // Last use of each node value.
    let mut last_use = vec![usize::MAX; n_nodes];
    for (p, e) in emits.iter().enumerate() {
        let mut mark = |v: V| {
            if let V::Node(m) = v {
                last_use[m as usize] = p;
            }
        };
        match e {
            Emit::Op(vop) => vop.operands().into_iter().flatten().for_each(&mut mark),
            Emit::Acc { vals, .. } => vals.iter().copied().for_each(&mut mark),
        }
    }

    // Linear-scan registers: operands are read before the result is written, so the result may
    // take an operand's register when that was its last use.
    let base = (n_in + n_const) as u32;
    let mut reg_of = vec![u32::MAX; n_nodes];
    let mut free: Vec<u32> = Vec::new();
    let mut next = base;
    let reg = |v: V, reg_of: &[u32]| -> u32 {
        match v {
            V::In(i) => i,
            V::Const(c) => n_in as u32 + c,
            V::Node(m) => reg_of[m as usize],
        }
    };
    let mut ops = Vec::with_capacity(emits.len());
    for (p, e) in emits.iter().enumerate() {
        let release = |vs: &[V], free: &mut Vec<u32>, reg_of: &mut [u32]| {
            for v in vs {
                if let V::Node(m) = *v {
                    if last_use[m as usize] == p && reg_of[m as usize] != u32::MAX {
                        free.push(reg_of[m as usize]);
                        // Released once, also when both operands are the same node.
                        reg_of[m as usize] = u32::MAX;
                    }
                }
            }
        };
        match *e {
            Emit::Op(vop) => {
                let [a, b] = vop.operands();
                let ra = reg(a.unwrap(), &reg_of);
                let rb = b.map(|b| reg(b, &reg_of));
                let operands: Vec<V> = [a, b].into_iter().flatten().collect();
                release(&operands, &mut free, &mut reg_of);
                let dst = free.pop().unwrap_or_else(|| {
                    next += 1;
                    next - 1
                });
                let (n, op) = match vop {
                    VOp::Add(n, ..) => (n, Op::Add(dst, ra, rb.unwrap())),
                    VOp::Sub(n, ..) => (n, Op::Sub(dst, ra, rb.unwrap())),
                    VOp::Mul(n, ..) => (n, Op::Mul(dst, ra, rb.unwrap())),
                    VOp::Neg(n, _) => (n, Op::Neg(dst, ra)),
                };
                reg_of[n as usize] = dst;
                ops.push(op);
            }
            Emit::Acc { kind, group, vals } => {
                let regs = vals.map(|v| reg(v, &reg_of));
                release(&vals, &mut free, &mut reg_of);
                ops.push(Op::Acc { kind, group, regs });
            }
        }
    }
    let n_regs = next as usize;
    // Every register index is in range: the interpreter relies on it.
    let in_range = |r: u32| (r as usize) < n_regs;
    let ok = ops.iter().all(|op| match *op {
        Op::Add(d, a, b) | Op::Sub(d, a, b) | Op::Mul(d, a, b) => {
            in_range(d) && in_range(a) && in_range(b) && d >= base
        }
        Op::Neg(d, a) => in_range(d) && in_range(a) && d >= base,
        Op::Acc { regs, .. } => regs.iter().all(|&r| in_range(r)),
    });
    ok.then_some(Tape {
        ops,
        n_regs,
        groups,
    })
}

impl Tape {
    /// Registers [`Tape::run`] needs.
    pub(crate) fn n_regs(&self) -> usize {
        self.n_regs
    }

    /// Groups of four root slots of sum `kind`.
    pub(crate) fn groups(&self, kind: usize) -> &[[u32; 4]] {
        &self.groups[kind]
    }

    /// The ops as four words each, for the GPU interpreter (`zc_eval_tape`): the first word is
    /// the opcode (0 add, 1 sub, 2 mul, 3 neg, 4 accumulate) and, for an accumulation, the sum in
    /// bits 8..16; the second is the destination register (the group for an accumulation); the
    /// third and fourth hold the operand registers in 16 bits each (`a | b << 16` for a binary
    /// op, `r0 | r1 << 16` and `r2 | r3 << 16` for an accumulation). Register indices fit in 16
    /// bits: the caller checks [`Tape::n_regs`].
    pub(crate) fn gpu_ops(&self) -> Vec<[u32; 4]> {
        self.ops
            .iter()
            .map(|op| match *op {
                Op::Add(d, a, b) => [0, d, a | b << 16, 0],
                Op::Sub(d, a, b) => [1, d, a | b << 16, 0],
                Op::Mul(d, a, b) => [2, d, a | b << 16, 0],
                Op::Neg(d, a) => [3, d, a, 0],
                Op::Acc { kind, group, regs } => [
                    4 | (kind as u32) << 8,
                    group,
                    regs[0] | regs[1] << 16,
                    regs[2] | regs[3] << 16,
                ],
            })
            .collect()
    }

    /// Runs the tape over `regs` (inputs and constants already written), calling `acc` for every
    /// group of four roots.
    #[inline]
    pub(crate) fn run<T, A>(&self, regs: &mut [T], mut acc: A)
    where
        T: Copy
            + std::ops::Add<Output = T>
            + std::ops::Sub<Output = T>
            + std::ops::Mul<Output = T>
            + std::ops::Neg<Output = T>,
        A: FnMut(usize, usize, [T; 4]),
    {
        assert!(regs.len() >= self.n_regs);
        // SAFETY: `build_tape` checked every register index against `n_regs`.
        unsafe {
            for op in &self.ops {
                match *op {
                    Op::Add(d, a, b) => {
                        *regs.get_unchecked_mut(d as usize) =
                            *regs.get_unchecked(a as usize) + *regs.get_unchecked(b as usize)
                    }
                    Op::Sub(d, a, b) => {
                        *regs.get_unchecked_mut(d as usize) =
                            *regs.get_unchecked(a as usize) - *regs.get_unchecked(b as usize)
                    }
                    Op::Mul(d, a, b) => {
                        *regs.get_unchecked_mut(d as usize) =
                            *regs.get_unchecked(a as usize) * *regs.get_unchecked(b as usize)
                    }
                    Op::Neg(d, a) => {
                        *regs.get_unchecked_mut(d as usize) = -*regs.get_unchecked(a as usize)
                    }
                    Op::Acc {
                        kind,
                        group,
                        regs: r,
                    } => acc(
                        kind as usize,
                        group as usize,
                        r.map(|i| *regs.get_unchecked(i as usize)),
                    ),
                }
            }
        }
    }
}

impl<F: Field> Program<F> {
    /// Each sum's slot weights for the proof's challenges: `lambda_pows[k]`, `eq_3bs[i]`,
    /// `beta_pows[j]`.
    pub(crate) fn slot_weights<EF: p3_field::ExtensionField<F>>(
        &self,
        lambda_pows: &[EF],
        eq_3bs: &[EF],
        beta_pows: &[EF],
    ) -> [Vec<EF>; 3] {
        let mut w: [Vec<EF>; 3] = std::array::from_fn(|k| vec![EF::ZERO; self.n_slots[k]]);
        for (kind, terms) in self.slot_terms.iter().enumerate() {
            for &(slot, term) in terms {
                w[kind][slot as usize] += term_value(term, lambda_pows, eq_3bs, beta_pows);
            }
        }
        w
    }

    /// The constant part of each sum: constant roots and the denominator's bus terms.
    pub(crate) fn const_terms<EF: p3_field::ExtensionField<F>>(
        &self,
        lambda_pows: &[EF],
        eq_3bs: &[EF],
        beta_pows: &[EF],
    ) -> [EF; 3] {
        let mut c = [EF::ZERO; 3];
        for &(kind, value, term) in &self.const_roots {
            c[kind as usize] += term_value(term, lambda_pows, eq_3bs, beta_pows) * value;
        }
        for (i, &(len, bus)) in self.buses.iter().enumerate() {
            c[DEN] += eq_3bs[i] * beta_pows[len as usize] * F::from_u32(bus + 1);
        }
        c
    }
}

#[inline]
fn term_value<EF: Copy + std::ops::Mul<Output = EF>>(
    term: Term,
    lambda_pows: &[EF],
    eq_3bs: &[EF],
    beta_pows: &[EF],
) -> EF {
    match term {
        Term::Lambda(k) => lambda_pows[k as usize],
        Term::Eq3b(i) => eq_3bs[i as usize],
        Term::Eq3bBeta(i, j) => eq_3bs[i as usize] * beta_pows[j as usize],
    }
}

#[cfg(test)]
mod tests {
    use openvm_stark_backend::{
        air_builders::symbolic::{
            symbolic_variable::{Entry, SymbolicVariable},
            SymbolicConstraintsDag, SymbolicExpressionDag, SymbolicExpressionNode as N,
        },
        interaction::Interaction,
    };
    use openvm_stark_sdk::config::baby_bear_poseidon2::F;
    use p3_field::PrimeCharacteristicRing;

    use super::*;
    use crate::logup_zerocheck::fused::compiles;

    fn var(part_index: usize, offset: usize, index: usize) -> N<F> {
        N::Variable(SymbolicVariable::new(
            Entry::Main { part_index, offset },
            index,
        ))
    }

    fn dag(
        nodes: Vec<N<F>>,
        constraint_idx: Vec<usize>,
        interactions: Vec<(usize, Vec<usize>, u16)>,
    ) -> SymbolicConstraintsDag<F> {
        SymbolicConstraintsDag {
            constraints: SymbolicExpressionDag {
                nodes,
                constraint_idx,
            },
            interactions: interactions
                .into_iter()
                .map(|(count, message, bus_index)| Interaction {
                    message,
                    count,
                    bus_index,
                    count_weight: 1,
                })
                .collect(),
        }
    }

    /// A DAG with folding, aliases, duplicate and constant roots, input roots and a rotation.
    fn sample() -> SymbolicConstraintsDag<F> {
        let add = |l, r| N::Add {
            left_idx: l,
            right_idx: r,
            degree_multiple: 0,
        };
        let mul = |l, r| N::Mul {
            left_idx: l,
            right_idx: r,
            degree_multiple: 0,
        };
        let nodes = vec![
            var(0, 0, 0),                // 0
            var(0, 0, 1),                // 1
            var(0, 1, 0),                // 2: next row
            N::IsFirstRow,               // 3
            N::Constant(F::from_u32(3)), // 4
            mul(0, 1),                   // 5
            add(5, 4),                   // 6
            N::Sub {
                left_idx: 6,
                right_idx: 2,
                degree_multiple: 0,
            }, // 7
            mul(7, 3),                   // 8
            N::Neg {
                idx: 8,
                degree_multiple: 0,
            }, // 9
            N::Variable(SymbolicVariable::new(Entry::Public, 0)), // 10
            mul(10, 4),                  // 11: constant
            add(0, 11),                  // 12
            N::Constant(F::ZERO),        // 13
            add(13, 1),                  // 14: alias of 1
            mul(1, 1),                   // 15
            var(1, 0, 2),                // 16: second part
            mul(16, 15),                 // 17
            N::IsLastRow,                // 18
            N::IsTransition,             // 19
            mul(18, 19),                 // 20
        ];
        dag(
            nodes,
            vec![9, 7, 12, 15, 9, 11, 0, 17, 20],
            vec![
                (3, vec![0, 14, 12], 5),
                (11, vec![9], 2),
                (0, vec![], 0),
                (20, vec![17, 2, 16, 1, 0], 7),
            ],
        )
    }

    fn eval_nodes(
        dag: &SymbolicConstraintsDag<F>,
        inputs: &dyn Fn(&N<F>) -> F,
        publics: &[F],
    ) -> Vec<F> {
        let mut v: Vec<F> = Vec::new();
        for node in &dag.constraints.nodes {
            let x = match *node {
                N::Variable(var) if var.entry == Entry::Public => publics[var.index],
                N::Variable(_) | N::IsFirstRow | N::IsLastRow | N::IsTransition => inputs(node),
                N::Constant(c) => c,
                N::Add {
                    left_idx,
                    right_idx,
                    ..
                } => v[left_idx] + v[right_idx],
                N::Sub {
                    left_idx,
                    right_idx,
                    ..
                } => v[left_idx] - v[right_idx],
                N::Mul {
                    left_idx,
                    right_idx,
                    ..
                } => v[left_idx] * v[right_idx],
                N::Neg { idx, .. } => -v[idx],
            };
            v.push(x);
        }
        v
    }

    #[test]
    fn tapes_match_direct_evaluation() {
        let dag = sample();
        let publics = [F::from_u32(17)];
        let prog = compile(&dag, &publics, &[2, 3], false, true).expect("compiles");
        assert_eq!(prog.deg_zc, 3);
        assert_eq!(prog.deg_logup, 3);
        let lambda: Vec<F> = F::from_u32(7).powers().take(9).collect();
        let eq_3bs: Vec<F> = (0..4).map(|i| F::from_u32(100 + i)).collect();
        let beta: Vec<F> = F::from_u32(5).powers().take(6).collect();
        let w = prog.slot_weights(&lambda, &eq_3bs, &beta);
        let consts = prog.const_terms(&lambda, &eq_3bs, &beta);

        let mut seed = 1u32;
        for _ in 0..20 {
            let mut next = || {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12_345);
                F::from_u32(seed >> 1)
            };
            let cols = [next(), next(), next(), next(), next(), next(), next()];
            let value = |input: &Input| match *input {
                Input::Sel(s) => cols[4 + s as usize],
                Input::Col { part: 0, col, rot } => cols[col as usize + 2 * usize::from(rot)],
                Input::Col {
                    part: 1,
                    col: 2,
                    rot: false,
                } => cols[3],
                _ => unreachable!(),
            };
            let direct_input = |node: &N<F>| match *node {
                N::Variable(v) => match v.entry {
                    Entry::Main {
                        part_index: 0,
                        offset,
                    } => cols[v.index + 2 * offset],
                    Entry::Main { part_index: 1, .. } => cols[3],
                    _ => unreachable!(),
                },
                N::IsFirstRow => cols[4],
                N::IsTransition => cols[5],
                N::IsLastRow => cols[6],
                _ => unreachable!(),
            };
            let v = eval_nodes(&dag, &direct_input, &publics);
            let mut want = [F::ZERO; 3];
            for (k, &idx) in dag.constraints.constraint_idx.iter().enumerate() {
                want[ZC] += lambda[k] * v[idx];
            }
            for (i, int) in dag.interactions.iter().enumerate() {
                want[NUM] += eq_3bs[i] * v[int.count];
                let mut den = beta[int.message.len()] * F::from_u32(int.bus_index as u32 + 1);
                for (j, &m) in int.message.iter().enumerate() {
                    den += beta[j] * v[m];
                }
                want[DEN] += eq_3bs[i] * den;
            }

            for (t, kinds) in [
                (TAPE_ZC, &[ZC][..]),
                (TAPE_LOGUP, &[NUM, DEN][..]),
                (TAPE_BOTH, &[ZC, NUM, DEN][..]),
            ] {
                let tape = prog.tapes[t].as_ref().unwrap();
                let mut regs = vec![F::ZERO; tape.n_regs()];
                for (r, input) in regs.iter_mut().zip(&prog.inputs) {
                    *r = value(input);
                }
                for (r, &c) in regs[prog.inputs.len()..].iter_mut().zip(&prog.consts) {
                    *r = c;
                }
                let mut sums = [F::ZERO; 3];
                tape.run(&mut regs, |kind, group, vals| {
                    for (slot, val) in tape.groups(kind)[group].iter().zip(vals) {
                        if *slot != PAD {
                            sums[kind] += w[kind][*slot as usize] * val;
                        }
                    }
                });
                for &kind in kinds {
                    assert_eq!(sums[kind] + consts[kind], want[kind], "tape {t} sum {kind}");
                }
            }
        }
    }

    #[test]
    fn refused_shapes() {
        let ok = |nodes: Vec<N<F>>, widths: &[usize], has_pre: bool, needs_next: bool| {
            let d = dag(nodes, vec![0], vec![]);
            compiles(&d, &[F::ONE], widths, has_pre, needs_next)
        };
        assert!(ok(vec![var(0, 0, 1)], &[2], false, false));
        // A challenge, a rotation of 2, a rotation without `needs_next`, a column out of range.
        let challenge = N::Variable(SymbolicVariable::new(Entry::Challenge, 0));
        assert!(!ok(vec![challenge], &[2], false, false));
        assert!(!ok(vec![var(0, 2, 0)], &[2], false, true));
        assert!(!ok(vec![var(0, 1, 0)], &[2], false, false));
        assert!(!ok(vec![var(0, 0, 2)], &[2], false, false));
        // A part that does not exist, a preprocessed column without a preprocessed trace.
        assert!(!ok(vec![var(1, 0, 0)], &[2], false, false));
        let pre = N::Variable(SymbolicVariable::new(Entry::Preprocessed { offset: 0 }, 0));
        assert!(!ok(vec![pre], &[2], false, false));
        // A public value out of range.
        let public = N::Variable(SymbolicVariable::new(Entry::Public, 1));
        assert!(!ok(vec![public], &[2], false, false));
        // An operand that is not before its node.
        let self_ref = N::Add {
            left_idx: 0,
            right_idx: 0,
            degree_multiple: 0,
        };
        assert!(!ok(vec![self_ref], &[2], false, false));
        // `part_index` that wraps past the preprocessed part, a column past u32.
        assert!(!ok(vec![var(usize::MAX, 0, 0)], &[2, 2], true, false));
        assert!(!ok(
            vec![var(0, 0, u32::MAX as usize + 1)],
            &[usize::MAX],
            false,
            false
        ));
        // Roots out of range.
        let d = dag(vec![var(0, 0, 0)], vec![1], vec![]);
        assert!(!compiles(&d, &[], &[2], false, false));
        let d = dag(vec![var(0, 0, 0)], vec![], vec![(0, vec![3], 0)]);
        assert!(!compiles(&d, &[], &[2], false, false));
    }
}
