use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::process::{Command, Stdio};

use kres_bitblast::{CmpOp, ObligationVc, Prop, PropId, SsaId, Term, TermId};
use kres_lang::proof_codec::ObligationEntry;
use kres_lang::verify::arith::{BitAxiomKind, BvBoundKind};

use crate::bv_prover::wait_with_stdin_and_timeout;
use crate::ProveConfig;

const OP_FARKAS: u8 = 0x01;
const OP_SPLIT_OR: u8 = 0x02;
const OP_BV_BOUND: u8 = 0x04;
const OP_BIT_AXIOM: u8 = 0x05;
const OP_CONTRADICT: u8 = 0x06;
const OP_UNPACK: u8 = 0x07;
const OP_ITE_AXIOM: u8 = 0x08;

const MAX_SPLIT_DEPTH: u8 = 8;
const U64_MAX_I128: i128 = u64::MAX as i128;
const U64_MAX_PLUS_1_I128: i128 = (u64::MAX as i128) + 1;
const U32_MAX_I128: i128 = u32::MAX as i128;

pub enum ArithResult {
    Proved(Vec<u8>),
    Counterexample(Vec<u64>),
    Escalate(String),
}

/// Returns `true` when linear arithmetic + bounded case splits is worth trying
/// before escalating to bit-blasted SAT.
pub fn is_arith_candidate(vc: &ObligationVc) -> bool {
    // Reject obligations dominated by opaque bitwise/variable-shift ops.
    for t in &vc.terms {
        match *t {
            Term::BitXor(_, _) | Term::AddU32(_, _) | Term::RolU32(_, _) => return false,
            Term::Shl(_, _) => return false,
            Term::Shr(_, s) => {
                if !matches!(vc.terms.get(s.0 as usize), Some(Term::Const(k)) if *k <= 63) {
                    return false;
                }
            }
            _ => {}
        }
    }
    true
}

pub fn prove_arith(entry: &ObligationEntry, cfg: &ProveConfig) -> ArithResult {
    let mut drv = ArithDriver::new(&entry.vc, cfg);
    let mut tape = Vec::new();
    match drv.solve_branch(&mut tape, 0) {
        Ok(()) => ArithResult::Proved(tape),
        Err(BranchFail::Counterexample(m)) => ArithResult::Counterexample(m),
        Err(BranchFail::Escalate(msg)) => ArithResult::Escalate(msg),
    }
}

// ---------------------------------------------------------------------------
// Fact-Table Mirror (Matches `verify::arith::ArithCtx` Index-for-Index)
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct MirrorLin {
    terms: Vec<(u32, i128)>,
    constant: i128,
}

impl MirrorLin {
    fn zero() -> Self {
        Self {
            terms: Vec::new(),
            constant: 0,
        }
    }
    fn from_term(terms: &[Term], tid: TermId) -> Self {
        match terms[tid.0 as usize] {
            Term::Const(c) => Self {
                terms: Vec::new(),
                constant: c as i128,
            },
            _ => Self {
                terms: vec![(tid.0, 1)],
                constant: 0,
            },
        }
    }
    fn add_scaled(&mut self, other: &Self, s: i128) {
        self.constant += other.constant * s;
        for &(v, c) in &other.terms {
            let delta = c * s;
            if delta == 0 {
                continue;
            }
            match self.terms.binary_search_by_key(&v, |&(x, _)| x) {
                Ok(i) => {
                    self.terms[i].1 += delta;
                    if self.terms[i].1 == 0 {
                        self.terms.remove(i);
                    }
                }
                Err(i) => self.terms.insert(i, (v, delta)),
            }
        }
    }
    /// Canonical SMT-LIB2 inequality string: `(<= <lhs> 0)` matching Z3's leaf output.
    fn to_smt_sexpr(&self) -> SExpr {
        let mut args = Vec::new();
        for &(var, coeff) in &self.terms {
            let sym = SExpr::Atom(format!("t{var}"));
            if coeff == 1 {
                args.push(sym);
            } else {
                args.push(SExpr::List(vec![
                    SExpr::Atom("*".into()),
                    smt_int(coeff),
                    sym,
                ]));
            }
        }
        if self.constant != 0 || args.is_empty() {
            args.push(smt_int(self.constant));
        }
        let lhs = if args.len() == 1 {
            args.pop().unwrap()
        } else {
            let mut sum = vec![SExpr::Atom("+".into())];
            sum.extend(args);
            SExpr::List(sum)
        };
        SExpr::List(vec![SExpr::Atom("<=".into()), lhs, SExpr::Atom("0".into())])
    }
}

#[derive(Clone, Debug)]
enum MirrorFact {
    Prop(PropId),
    Lin(MirrorLin),
}

enum BranchFail {
    Counterexample(Vec<u64>),
    Escalate(String),
}

struct ArithDriver<'a> {
    cfg: &'a ProveConfig,
    sym_count: u32,
    terms: Vec<Term>,
    props: Vec<Prop>,
    facts: Vec<MirrorFact>,
    /// True if all operators in this VC are exact in Z (safe to trust Z3 SAT counterexamples).
    is_exact_linear: bool,
}

impl<'a> ArithDriver<'a> {
    fn new(vc: &ObligationVc, cfg: &'a ProveConfig) -> Self {
        let is_exact_linear = vc
            .terms
            .iter()
            .all(|t| matches!(t, Term::Const(_) | Term::Sym(_) | Term::Ite(_, _, _)));
        let mut props = vc.props.clone();
        let not_goal = PropId(props.len() as u32);
        props.push(Prop::Not(vc.goal));

        Self {
            cfg,
            sym_count: vc.sym_count,
            terms: vc.terms.clone(),
            props,
            facts: vec![MirrorFact::Prop(vc.premise), MirrorFact::Prop(not_goal)],
            is_exact_linear,
        }
    }

    fn push_prop(&mut self, p: Prop) -> PropId {
        let id = PropId(self.props.len() as u32);
        self.props.push(p);
        id
    }

    fn solve_branch(&mut self, tape: &mut Vec<u8>, depth: u8) -> Result<(), BranchFail> {
        // 1. Eagerly unpack conjunctions, double negations, and equalities in `facts`.
        let mut unpacked: BTreeSet<u32> = BTreeSet::new();
        let mut ite_expanded: BTreeSet<u32> = BTreeSet::new();

        loop {
            let mut progressed = false;
            let len = self.facts.len();
            for fid in 0..len as u32 {
                if unpacked.contains(&fid) {
                    continue;
                }
                let MirrorFact::Prop(pid) = self.facts[fid as usize] else {
                    continue;
                };
                match self.props[pid.0 as usize] {
                    Prop::False => {
                        emit_contradict(tape, fid, fid);
                        return Ok(());
                    }
                    Prop::And(a, b) => {
                        unpacked.insert(fid);
                        emit_unpack(tape, fid, 0);
                        self.facts.push(MirrorFact::Prop(a));
                        emit_unpack(tape, fid, 1);
                        self.facts.push(MirrorFact::Prop(b));
                        progressed = true;
                    }
                    Prop::Cmp(CmpOp::Eq, a, b) => {
                        unpacked.insert(fid);
                        emit_unpack(tape, fid, 0);
                        self.facts.push(MirrorFact::Lin(self.lin_diff(a, b, 0)));
                        emit_unpack(tape, fid, 1);
                        self.facts.push(MirrorFact::Lin(self.lin_diff(b, a, 0)));
                        progressed = true;
                    }
                    Prop::Not(inner) => match self.props[inner.0 as usize] {
                        Prop::True => {
                            emit_contradict(tape, fid, fid);
                            return Ok(());
                        }
                        Prop::Not(a) => {
                            unpacked.insert(fid);
                            emit_unpack(tape, fid, 0);
                            self.facts.push(MirrorFact::Prop(a));
                            progressed = true;
                        }
                        Prop::Or(a, b) => {
                            unpacked.insert(fid);
                            let na = self.push_prop(Prop::Not(a));
                            emit_unpack(tape, fid, 0);
                            self.facts.push(MirrorFact::Prop(na));
                            let nb = self.push_prop(Prop::Not(b));
                            emit_unpack(tape, fid, 1);
                            self.facts.push(MirrorFact::Prop(nb));
                            progressed = true;
                        }
                        Prop::Implies(a, b) => {
                            unpacked.insert(fid);
                            emit_unpack(tape, fid, 0);
                            self.facts.push(MirrorFact::Prop(a));
                            let nb = self.push_prop(Prop::Not(b));
                            emit_unpack(tape, fid, 1);
                            self.facts.push(MirrorFact::Prop(nb));
                            progressed = true;
                        }
                        Prop::Cmp(CmpOp::Ne, a, b) => {
                            unpacked.insert(fid);
                            emit_unpack(tape, fid, 0);
                            self.facts.push(MirrorFact::Lin(self.lin_diff(a, b, 0)));
                            emit_unpack(tape, fid, 1);
                            self.facts.push(MirrorFact::Lin(self.lin_diff(b, a, 0)));
                            progressed = true;
                        }
                        _ => {}
                    },
                    _ => {}
                }
            }

            // Expand any reachable `Term::Ite` not yet expanded.
            for tid in 0..self.terms.len() as u32 {
                if ite_expanded.contains(&tid) {
                    continue;
                }
                if let Term::Ite(c, t, e) = self.terms[tid as usize] {
                    ite_expanded.insert(tid);
                    emit_ite_axiom(tape, tid);
                    let eq_t = self.push_prop(Prop::Cmp(CmpOp::Eq, TermId(tid), t));
                    let left = self.push_prop(Prop::And(c, eq_t));
                    let not_c = self.push_prop(Prop::Not(c));
                    let eq_e = self.push_prop(Prop::Cmp(CmpOp::Eq, TermId(tid), e));
                    let right = self.push_prop(Prop::And(not_c, eq_e));
                    let disj = self.push_prop(Prop::Or(left, right));
                    self.facts.push(MirrorFact::Prop(disj));
                    progressed = true;
                }
            }

            if !progressed {
                break;
            }
        }

        // 2. If any splittable disjunction exists, emit `0x02 SplitOr` and recurse on both halves.
        if let Some((or_fid, left_p, right_p)) = self.find_splittable() {
            if depth >= MAX_SPLIT_DEPTH {
                return Err(BranchFail::Escalate("max SplitOr depth reached".into()));
            }
            let saved_facts = self.facts.len();

            let mut left_tape = Vec::new();
            self.facts.push(MirrorFact::Prop(left_p));
            self.solve_branch(&mut left_tape, depth + 1)?;
            self.facts.truncate(saved_facts);

            let mut right_tape = Vec::new();
            self.facts.push(MirrorFact::Prop(right_p));
            self.solve_branch(&mut right_tape, depth + 1)?;
            self.facts.truncate(saved_facts);

            emit_split_or(tape, or_fid, &left_tape, &right_tape);
            return Ok(());
        }

        // 3. Flat linear leaf: materialize BvBound + guarded BitAxiom facts, then call Z3.
        self.materialize_term_axioms(tape);

        // Quick constant-contradiction check (`0 + c <= 0` with `c > 0`).
        for (fid, f) in self.facts.iter().enumerate() {
            if let Some(lin) = self.fact_as_lin(f) {
                if lin.terms.is_empty() && lin.constant > 0 {
                    emit_contradict(tape, fid as u32, fid as u32);
                    return Ok(());
                }
            }
        }

        self.refute_leaf_with_z3(tape)
    }

    fn find_splittable(&mut self) -> Option<(u32, PropId, PropId)> {
        for fid in 0..self.facts.len() {
            let MirrorFact::Prop(pid) = self.facts[fid] else {
                continue;
            };
            match self.props[pid.0 as usize] {
                Prop::Or(a, b) => return Some((fid as u32, a, b)),
                Prop::Implies(a, b) => {
                    let na = self.push_prop(Prop::Not(a));
                    return Some((fid as u32, na, b));
                }
                Prop::Cmp(CmpOp::Ne, a, b) => {
                    let lt = self.push_prop(Prop::Cmp(CmpOp::Lt, a, b));
                    let gt = self.push_prop(Prop::Cmp(CmpOp::Gt, a, b));
                    return Some((fid as u32, lt, gt));
                }
                Prop::Not(inner) => match self.props[inner.0 as usize] {
                    Prop::And(a, b) => {
                        let na = self.push_prop(Prop::Not(a));
                        let nb = self.push_prop(Prop::Not(b));
                        return Some((fid as u32, na, nb));
                    }
                    Prop::Cmp(CmpOp::Eq, a, b) => {
                        let lt = self.push_prop(Prop::Cmp(CmpOp::Lt, a, b));
                        let gt = self.push_prop(Prop::Cmp(CmpOp::Gt, a, b));
                        return Some((fid as u32, lt, gt));
                    }
                    _ => {}
                },
                _ => {}
            }
        }
        None
    }

    /// Emits `BvBound` and sound `BitAxiom` facts for terms present in the obligation.
    fn materialize_term_axioms(&mut self, tape: &mut Vec<u8>) {
        for tid_u32 in 0..self.terms.len() as u32 {
            let tid = TermId(tid_u32);
            let t = self.terms[tid_u32 as usize].clone();
            if matches!(t, Term::Const(_)) {
                continue;
            }

            // Always emit 0 <= term <= U64_MAX for symbolic atoms.
            emit_bv_bound(tape, tid_u32, BvBoundKind::LowerZero);
            let mut lo = MirrorLin::zero();
            lo.add_scaled(&MirrorLin::from_term(&self.terms, tid), -1);
            self.facts.push(MirrorFact::Lin(lo));

            emit_bv_bound(tape, tid_u32, BvBoundKind::UpperU64);
            let mut hi = MirrorLin::from_term(&self.terms, tid);
            hi.constant -= U64_MAX_I128;
            self.facts.push(MirrorFact::Lin(hi));

            match t {
                Term::BitAnd(a, b) => {
                    emit_bv_bound(tape, tid_u32, BvBoundKind::BitAndLeLeft);
                    self.facts.push(MirrorFact::Lin(self.lin_diff(tid, a, 0)));
                    emit_bv_bound(tape, tid_u32, BvBoundKind::BitAndLeRight);
                    self.facts.push(MirrorFact::Lin(self.lin_diff(tid, b, 0)));
                }
                Term::BitOr(a, b) => {
                    emit_bv_bound(tape, tid_u32, BvBoundKind::BitOrGeLeft);
                    self.facts.push(MirrorFact::Lin(self.lin_diff(a, tid, 0)));
                    emit_bv_bound(tape, tid_u32, BvBoundKind::BitOrGeRight);
                    self.facts.push(MirrorFact::Lin(self.lin_diff(b, tid, 0)));
                }
                Term::AddU32(_, _) | Term::RolU32(_, _) => {
                    emit_bv_bound(tape, tid_u32, BvBoundKind::UpperU32);
                    let mut u32_hi = MirrorLin::from_term(&self.terms, tid);
                    u32_hi.constant -= U32_MAX_I128;
                    self.facts.push(MirrorFact::Lin(u32_hi));
                }
                Term::Shr(x, s) => {
                    if let Term::Const(k) = self.terms[s.0 as usize] {
                        if k <= 63 {
                            let scale = 1i128 << k;
                            emit_bit_axiom(tape, BitAxiomKind::ShrConstLo, tid_u32, 0);
                            let mut f_lo = MirrorLin::zero();
                            f_lo.add_scaled(&MirrorLin::from_term(&self.terms, tid), scale);
                            f_lo.add_scaled(&MirrorLin::from_term(&self.terms, x), -1);
                            self.facts.push(MirrorFact::Lin(f_lo));

                            emit_bit_axiom(tape, BitAxiomKind::ShrConstHi, tid_u32, 0);
                            let mut f_hi = MirrorLin::from_term(&self.terms, x);
                            f_hi.add_scaled(&MirrorLin::from_term(&self.terms, tid), -scale);
                            f_hi.constant -= scale - 1;
                            self.facts.push(MirrorFact::Lin(f_hi));
                        }
                    }
                }
                Term::Div(x, c_id) => {
                    if let Term::Const(c) = self.terms[c_id.0 as usize] {
                        if c >= 1 {
                            let scale = c as i128;
                            emit_bit_axiom(tape, BitAxiomKind::DivConstLo, tid_u32, 0);
                            let mut f_lo = MirrorLin::zero();
                            f_lo.add_scaled(&MirrorLin::from_term(&self.terms, tid), scale);
                            f_lo.add_scaled(&MirrorLin::from_term(&self.terms, x), -1);
                            self.facts.push(MirrorFact::Lin(f_lo));

                            emit_bit_axiom(tape, BitAxiomKind::DivConstHi, tid_u32, 0);
                            let mut f_hi = MirrorLin::from_term(&self.terms, x);
                            f_hi.add_scaled(&MirrorLin::from_term(&self.terms, tid), -scale);
                            f_hi.constant -= scale - 1;
                            self.facts.push(MirrorFact::Lin(f_hi));
                        }
                    }
                }
                Term::Rem(_, c_id) => {
                    if let Term::Const(c) = self.terms[c_id.0 as usize] {
                        if c >= 1 {
                            emit_bit_axiom(tape, BitAxiomKind::RemConstBound, tid_u32, 0);
                            let mut f_rem = MirrorLin::from_term(&self.terms, tid);
                            f_rem.constant -= (c - 1) as i128;
                            self.facts.push(MirrorFact::Lin(f_rem));
                        }
                    }
                }
                Term::Add(a, b) => {
                    if let Some(guard_fid) = self.find_no_add_ovf_guard(a, b) {
                        emit_bit_axiom(tape, BitAxiomKind::AddExactLe, tid_u32, guard_fid);
                        let mut le = MirrorLin::from_term(&self.terms, tid);
                        le.add_scaled(&MirrorLin::from_term(&self.terms, a), -1);
                        le.add_scaled(&MirrorLin::from_term(&self.terms, b), -1);
                        self.facts.push(MirrorFact::Lin(le));

                        emit_bit_axiom(tape, BitAxiomKind::AddExactGe, tid_u32, guard_fid);
                        let mut ge = MirrorLin::from_term(&self.terms, a);
                        ge.add_scaled(&MirrorLin::from_term(&self.terms, b), 1);
                        ge.add_scaled(&MirrorLin::from_term(&self.terms, tid), -1);
                        self.facts.push(MirrorFact::Lin(ge));
                    }
                }
                Term::Sub(a, b) => {
                    if let Some(guard_fid) = self.find_no_sub_udf_guard(a, b) {
                        emit_bit_axiom(tape, BitAxiomKind::SubExactLe, tid_u32, guard_fid);
                        let mut le = MirrorLin::from_term(&self.terms, tid);
                        le.add_scaled(&MirrorLin::from_term(&self.terms, a), -1);
                        le.add_scaled(&MirrorLin::from_term(&self.terms, b), 1);
                        self.facts.push(MirrorFact::Lin(le));

                        emit_bit_axiom(tape, BitAxiomKind::SubExactGe, tid_u32, guard_fid);
                        let mut ge = MirrorLin::from_term(&self.terms, a);
                        ge.add_scaled(&MirrorLin::from_term(&self.terms, b), -1);
                        ge.add_scaled(&MirrorLin::from_term(&self.terms, tid), -1);
                        self.facts.push(MirrorFact::Lin(ge));
                    }
                }
                _ => {}
            }
        }
    }

    fn find_no_add_ovf_guard(&self, a: TermId, b: TermId) -> Option<u32> {
        for (fid, f) in self.facts.iter().enumerate() {
            if let MirrorFact::Prop(pid) = *f {
                if let Prop::NoAddOverflow(x, y) = self.props[pid.0 as usize] {
                    if (x == a && y == b) || (x == b && y == a) {
                        return Some(fid as u32);
                    }
                }
            }
        }
        None
    }

    fn find_no_sub_udf_guard(&self, a: TermId, b: TermId) -> Option<u32> {
        for (fid, f) in self.facts.iter().enumerate() {
            let MirrorFact::Prop(pid) = *f else {
                continue;
            };
            match self.props[pid.0 as usize] {
                Prop::NoSubUnderflow(x, y) if x == a && y == b => return Some(fid as u32),
                Prop::Cmp(CmpOp::Ge | CmpOp::Gt | CmpOp::Eq, x, y) if x == a && y == b => {
                    return Some(fid as u32)
                }
                Prop::Cmp(CmpOp::Le | CmpOp::Lt, x, y) if x == b && y == a => {
                    return Some(fid as u32)
                }
                _ => {}
            }
        }
        None
    }

    fn fact_as_lin(&self, f: &MirrorFact) -> Option<MirrorLin> {
        match f {
            MirrorFact::Lin(l) => Some(l.clone()),
            MirrorFact::Prop(pid) => self.prop_as_lin(*pid, false),
        }
    }

    fn prop_as_lin(&self, pid: PropId, neg: bool) -> Option<MirrorLin> {
        match self.props[pid.0 as usize] {
            Prop::Not(inner) => self.prop_as_lin(inner, !neg),
            Prop::Cmp(op, a, b) => {
                let eff = if neg { negate_cmp(op) } else { op };
                match eff {
                    CmpOp::Le => Some(self.lin_diff(a, b, 0)),
                    CmpOp::Lt => Some(self.lin_diff(a, b, 1)),
                    CmpOp::Ge => Some(self.lin_diff(b, a, 0)),
                    CmpOp::Gt => Some(self.lin_diff(b, a, 1)),
                    CmpOp::Eq | CmpOp::Ne => None,
                }
            }
            Prop::NoAddOverflow(a, b) => {
                let mut acc = MirrorLin::zero();
                if !neg {
                    acc.add_scaled(&MirrorLin::from_term(&self.terms, a), 1);
                    acc.add_scaled(&MirrorLin::from_term(&self.terms, b), 1);
                    acc.constant -= U64_MAX_I128;
                } else {
                    acc.add_scaled(&MirrorLin::from_term(&self.terms, a), -1);
                    acc.add_scaled(&MirrorLin::from_term(&self.terms, b), -1);
                    acc.constant += U64_MAX_PLUS_1_I128;
                }
                Some(acc)
            }
            Prop::NoSubUnderflow(a, b) => {
                if !neg {
                    Some(self.lin_diff(b, a, 0))
                } else {
                    Some(self.lin_diff(a, b, 1))
                }
            }
            Prop::InShiftRange(s) => {
                let mut acc = MirrorLin::zero();
                let ls = MirrorLin::from_term(&self.terms, s);
                if !neg {
                    acc.add_scaled(&ls, 1);
                    acc.constant -= 63;
                } else {
                    acc.add_scaled(&ls, -1);
                    acc.constant += 64;
                }
                Some(acc)
            }
            _ => None,
        }
    }

    fn lin_diff(&self, a: TermId, b: TermId, c: i128) -> MirrorLin {
        let mut acc = MirrorLin::from_term(&self.terms, a);
        acc.add_scaled(&MirrorLin::from_term(&self.terms, b), -1);
        acc.constant += c;
        acc
    }

    // -----------------------------------------------------------------------
    // Z3 Legacy-Simplex Farkas Invocation & Extraction
    // -----------------------------------------------------------------------

    fn refute_leaf_with_z3(&self, tape: &mut Vec<u8>) -> Result<(), BranchFail> {
        let mut vars: BTreeSet<u32> = BTreeSet::new();
        let mut expr_to_fid: HashMap<SExpr, u32> = HashMap::new();
        let mut smt = String::with_capacity(2048);

        smt.push_str("(set-option :produce-proofs true)\n");
        smt.push_str("(set-option :produce-models true)\n");
        smt.push_str("(set-option :auto_config false)\n");
        smt.push_str("(set-option :smt.arith.solver 2)\n");
        smt.push_str("(set-option :smt.arith.auto_config_simplex false)\n");

        let mut leaf_lines: Vec<(u32, SExpr)> = Vec::new();
        for (fid, fact) in self.facts.iter().enumerate() {
            if let Some(lin) = self.fact_as_lin(fact) {
                for &(v, _) in &lin.terms {
                    vars.insert(v);
                }
                let sexpr = lin.to_smt_sexpr();
                expr_to_fid.entry(sexpr.clone()).or_insert(fid as u32);
                leaf_lines.push((fid as u32, sexpr));
            }
        }

        // Declare variables as `Real` so Z3 uses pure rational Farkas (never Gomory cuts).
        for &v in &vars {
            smt.push_str(&format!("(declare-const t{v} Real)\n"));
        }
        for (_, sexpr) in &leaf_lines {
            smt.push_str("(assert ");
            sexpr.write_to(&mut smt);
            smt.push_str(")\n");
        }
        smt.push_str("(check-sat)\n(get-proof)\n");

        let stdout = run_z3(&self.cfg.z3_bin, &smt, self.cfg.timeout)?;
        let mut lines = stdout.lines();
        let status = lines.next().unwrap_or("").trim();

        if status == "sat" {
            if self.is_exact_linear {
                if let Some(model) = self.query_z3_int_model(&vars, &leaf_lines) {
                    return Err(BranchFail::Counterexample(model));
                }
            }
            return Err(BranchFail::Escalate(
                "z3 leaf SAT (over-approximated or integer gap)".into(),
            ));
        }
        if status != "unsat" {
            return Err(BranchFail::Escalate(format!("z3 returned `{status}`")));
        }

        let proof_text: String = lines.collect::<Vec<_>>().join("\n");
        let parsed = parse_sexpr(&proof_text)
            .map_err(|e| BranchFail::Escalate(format!("failed parsing z3 proof: {e}")))?;

        let raw_weights = extract_farkas_lemma(&parsed, &expr_to_fid)
            .ok_or_else(|| BranchFail::Escalate("no matching (:farkas) lemma in z3 proof".into()))?;
        let norm_pairs = normalize_farkas_weights(&raw_weights)
            .map_err(|e| BranchFail::Escalate(format!("farkas weight normalization failed: {e}")))?;

        emit_farkas(tape, &norm_pairs);
        Ok(())
    }

    fn query_z3_int_model(&self, vars: &BTreeSet<u32>, leaf: &[(u32, SExpr)]) -> Option<Vec<u64>> {
        let mut smt = String::from("(set-option :produce-models true)\n");
        for &v in vars {
            smt.push_str(&format!("(declare-const t{v} Int)\n"));
        }
        for (_, sexpr) in leaf {
            smt.push_str("(assert ");
            sexpr.write_to(&mut smt);
            smt.push_str(")\n");
        }
        smt.push_str("(check-sat)\n(get-value (");
        let mut sym_tid: BTreeMap<u32, u32> = BTreeMap::new();
        for (tid, t) in self.terms.iter().enumerate() {
            if let Term::Sym(SsaId(sid)) = *t {
                if vars.contains(&(tid as u32)) {
                    sym_tid.insert(sid, tid as u32);
                    smt.push_str(&format!(" t{tid}"));
                }
            }
        }
        smt.push_str("))\n");

        let out = run_z3(&self.cfg.z3_bin, &smt, self.cfg.timeout).ok()?;
        let mut lines = out.lines();
        if lines.next()?.trim() != "sat" {
            return None;
        }
        let val_sexpr = parse_sexpr(&lines.collect::<Vec<_>>().join(" ")).ok()?;
        let mut model = vec![0u64; self.sym_count as usize];
        if let SExpr::List(pairs) = val_sexpr {
            for pair in pairs {
                if let SExpr::List(kv) = pair {
                    if let (Some(SExpr::Atom(name)), Some(SExpr::Atom(num))) =
                        (kv.first(), kv.get(1))
                    {
                        if let Some(tid) = name.strip_prefix('t').and_then(|s| s.parse::<u32>().ok())
                        {
                            if let Ok(v) = num.parse::<u64>() {
                                for (&sid, &st) in &sym_tid {
                                    if st == tid {
                                        model[sid as usize] = v;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
        Some(model)
    }
}

fn run_z3(
    z3_bin: &std::path::Path,
    smt: &str,
    timeout: std::time::Duration,
) -> Result<String, BranchFail> {
    let child = Command::new(z3_bin)
        .args(["-in", "-smt2"])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .map_err(|e| BranchFail::Escalate(format!("failed spawning z3: {e}")))?;

    let output = wait_with_stdin_and_timeout(child, Some(smt.as_bytes().to_vec()), timeout)
        .map_err(BranchFail::Escalate)?;
    Ok(String::from_utf8_lossy(&output.stdout).into_owned())
}

// ---------------------------------------------------------------------------
// Minimal S-Expression Parser & Z3 `th-lemma arith farkas` Extractor
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
enum SExpr {
    Atom(String),
    List(Vec<SExpr>),
}

impl SExpr {
    fn write_to(&self, out: &mut String) {
        match self {
            SExpr::Atom(s) => out.push_str(s),
            SExpr::List(items) => {
                out.push('(');
                for (i, it) in items.iter().enumerate() {
                    if i > 0 {
                        out.push(' ');
                    }
                    it.write_to(out);
                }
                out.push(')');
            }
        }
    }
}

fn smt_int(v: i128) -> SExpr {
    if v >= 0 {
        SExpr::Atom(v.to_string())
    } else {
        SExpr::List(vec![SExpr::Atom("-".into()), SExpr::Atom((-v).to_string())])
    }
}

fn parse_sexpr(src: &str) -> Result<SExpr, &'static str> {
    let mut tokens: Vec<&str> = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b' ' | b'\t' | b'\r' | b'\n' => i += 1,
            b'(' => {
                tokens.push("(");
                i += 1;
            }
            b')' => {
                tokens.push(")");
                i += 1;
            }
            b';' => {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
            }
            _ => {
                let start = i;
                while i < bytes.len()
                    && !matches!(bytes[i], b' ' | b'\t' | b'\r' | b'\n' | b'(' | b')')
                {
                    i += 1;
                }
                tokens.push(&src[start..i]);
            }
        }
    }
    let mut pos = 0;
    parse_one(&tokens, &mut pos)
}

fn parse_one(toks: &[&str], pos: &mut usize) -> Result<SExpr, &'static str> {
    let tok = *toks.get(*pos).ok_or("unexpected EOF in sexpr")?;
    *pos += 1;
    if tok == "(" {
        let mut items = Vec::new();
        while *toks.get(*pos).ok_or("unclosed '('")? != ")" {
            items.push(parse_one(toks, pos)?);
        }
        *pos += 1; // consume ')'
        Ok(SExpr::List(items))
    } else if tok == ")" {
        Err("unexpected ')'")
    } else {
        Ok(SExpr::Atom(tok.to_owned()))
    }
}

#[derive(Clone, Copy, Debug)]
struct Rat {
    num: u128,
    den: u128,
}

fn parse_rat(expr: &SExpr) -> Option<Rat> {
    match expr {
        SExpr::Atom(s) => {
            let trimmed = s.strip_suffix(".0").unwrap_or(s);
            let n = trimmed.parse::<u128>().ok()?;
            Some(Rat { num: n, den: 1 })
        }
        SExpr::List(items) if items.len() == 3 => {
            if matches!(&items[0], SExpr::Atom(op) if op == "/") {
                let a = parse_rat(&items[1])?;
                let b = parse_rat(&items[2])?;
                Some(Rat {
                    num: a.num.checked_mul(b.den)?,
                    den: a.den.checked_mul(b.num)?,
                })
            } else {
                None
            }
        }
        _ => None,
    }
}

/// Walks Z3's proof S-expression, resolves `(let ((@xN ...)) ...)` aliases, and locates
/// `((_ th-lemma arith farkas w0 w1 ...) (not L0) (not L1) ...)`.
fn extract_farkas_lemma(
    root: &SExpr,
    expr_to_fid: &HashMap<SExpr, u32>,
) -> Option<Vec<(u32, Rat)>> {
    let mut env: HashMap<String, SExpr> = HashMap::new();
    walk_for_farkas(root, &mut env, expr_to_fid)
}

fn expand_let(expr: &SExpr, env: &HashMap<String, SExpr>) -> SExpr {
    match expr {
        SExpr::Atom(a) => env.get(a).cloned().unwrap_or_else(|| expr.clone()),
        SExpr::List(items) => {
            SExpr::List(items.iter().map(|it| expand_let(it, env)).collect())
        }
    }
}

fn walk_for_farkas(
    node: &SExpr,
    env: &mut HashMap<String, SExpr>,
    expr_to_fid: &HashMap<SExpr, u32>,
) -> Option<Vec<(u32, Rat)>> {
    let SExpr::List(items) = node else {
        return None;
    };
    if items.is_empty() {
        return None;
    }

    // Handle `(let ((k1 v1) ...) body)`.
    if matches!(&items[0], SExpr::Atom(h) if h == "let") && items.len() == 3 {
        if let SExpr::List(bindings) = &items[1] {
            let mut inserted = Vec::new();
            for b in bindings {
                if let SExpr::List(kv) = b {
                    if let (Some(SExpr::Atom(k)), Some(v)) = (kv.first(), kv.get(1)) {
                        let expanded = expand_let(v, env);
                        let prev = env.insert(k.clone(), expanded);
                        inserted.push((k.clone(), prev));
                    }
                }
            }
            let res = walk_for_farkas(&items[2], env, expr_to_fid);
            for (k, prev) in inserted.into_iter().rev() {
                match prev {
                    Some(old) => {
                        env.insert(k, old);
                    }
                    None => {
                        env.remove(&k);
                    }
                }
            }
            return res;
        }
    }

    // Match `((_ th-lemma arith farkas w0 w1 ...) (not L0) (not L1) ...)`.
    if let SExpr::List(head) = &items[0] {
        let is_farkas = head.len() >= 5
            && matches!(&head[0], SExpr::Atom(s) if s == "_")
            && matches!(&head[1], SExpr::Atom(s) if s == "th-lemma")
            && matches!(&head[2], SExpr::Atom(s) if s == "arith")
            && matches!(&head[3], SExpr::Atom(s) if s == "farkas");

        if is_farkas {
            let weights: Vec<Rat> = head[4..].iter().filter_map(parse_rat).collect();
            let lits = &items[1..];
            if weights.len() == lits.len() {
                let mut pairs = Vec::with_capacity(weights.len());
                let mut all_matched = true;
                for (w, lit_node) in weights.into_iter().zip(lits.iter()) {
                    let expanded = expand_let(lit_node, env);
                    let inner = match &expanded {
                        SExpr::List(l)
                            if l.len() == 2 && matches!(&l[0], SExpr::Atom(s) if s == "not") =>
                        {
                            &l[1]
                        }
                        other => other,
                    };
                    if let Some(&fid) = expr_to_fid.get(inner) {
                        pairs.push((fid, w));
                    } else {
                        all_matched = false;
                        break;
                    }
                }
                if all_matched && !pairs.is_empty() {
                    return Some(pairs);
                }
            }
        }
    }

    for child in items {
        if let Some(found) = walk_for_farkas(child, env, expr_to_fid) {
            return Some(found);
        }
    }
    None
}

// ---------------------------------------------------------------------------
// Rational Farkas Weight Normalization (u128 LCM/GCD -> Positive u64)
// ---------------------------------------------------------------------------

fn gcd_u128(mut a: u128, mut b: u128) -> u128 {
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a
}

fn normalize_farkas_weights(raw: &[(u32, Rat)]) -> Result<Vec<(u32, u64)>, &'static str> {
    let mut denom_lcm: u128 = 1;
    for &(_, r) in raw {
        if r.num == 0 || r.den == 0 {
            return Err("zero farkas weight");
        }
        let g = gcd_u128(r.num, r.den);
        let rd = r.den / g;
        let lg = gcd_u128(denom_lcm, rd);
        denom_lcm = (denom_lcm / lg).checked_mul(rd).ok_or("lcm overflow")?;
    }

    let mut scaled: Vec<(u32, u128)> = Vec::with_capacity(raw.len());
    let mut all_gcd: u128 = 0;
    for &(fid, r) in raw {
        let g = gcd_u128(r.num, r.den);
        let w = (denom_lcm / (r.den / g))
            .checked_mul(r.num / g)
            .ok_or("weight scale overflow")?;
        all_gcd = if all_gcd == 0 { w } else { gcd_u128(all_gcd, w) };
        scaled.push((fid, w));
    }

    let mut out = Vec::with_capacity(scaled.len());
    for (fid, w) in scaled {
        let w64 = u64::try_from(w / all_gcd).map_err(|_| "u64 weight overflow")?;
        out.push((fid, w64));
    }
    Ok(out)
}

// ---------------------------------------------------------------------------
// Tape Emitters (Exact Match to `verify::arith`)
// ---------------------------------------------------------------------------

fn emit_farkas(out: &mut Vec<u8>, pairs: &[(u32, u64)]) {
    out.push(OP_FARKAS);
    out.extend_from_slice(&(pairs.len() as u16).to_le_bytes());
    for &(fid, w) in pairs {
        out.extend_from_slice(&fid.to_le_bytes());
        out.extend_from_slice(&w.to_le_bytes());
    }
}

fn emit_split_or(out: &mut Vec<u8>, or_fid: u32, left: &[u8], right: &[u8]) {
    out.push(OP_SPLIT_OR);
    out.extend_from_slice(&or_fid.to_le_bytes());
    out.extend_from_slice(&(left.len() as u32).to_le_bytes());
    out.extend_from_slice(left);
    out.extend_from_slice(&(right.len() as u32).to_le_bytes());
    out.extend_from_slice(right);
}

fn emit_bv_bound(out: &mut Vec<u8>, tid: u32, kind: BvBoundKind) {
    out.push(OP_BV_BOUND);
    out.extend_from_slice(&tid.to_le_bytes());
    out.push(kind as u8);
}

fn emit_bit_axiom(out: &mut Vec<u8>, axiom: BitAxiomKind, tid: u32, aux_fid: u32) {
    out.push(OP_BIT_AXIOM);
    out.push(axiom as u8);
    out.extend_from_slice(&tid.to_le_bytes());
    out.extend_from_slice(&aux_fid.to_le_bytes());
}

fn emit_contradict(out: &mut Vec<u8>, a_id: u32, b_id: u32) {
    out.push(OP_CONTRADICT);
    out.extend_from_slice(&a_id.to_le_bytes());
    out.extend_from_slice(&b_id.to_le_bytes());
}

fn emit_unpack(out: &mut Vec<u8>, fid: u32, which: u8) {
    out.push(OP_UNPACK);
    out.extend_from_slice(&fid.to_le_bytes());
    out.push(which);
}

fn emit_ite_axiom(out: &mut Vec<u8>, tid: u32) {
    out.push(OP_ITE_AXIOM);
    out.extend_from_slice(&tid.to_le_bytes());
}

#[inline]
fn negate_cmp(op: CmpOp) -> CmpOp {
    match op {
        CmpOp::Eq => CmpOp::Ne,
        CmpOp::Ne => CmpOp::Eq,
        CmpOp::Lt => CmpOp::Ge,
        CmpOp::Le => CmpOp::Gt,
        CmpOp::Gt => CmpOp::Le,
        CmpOp::Ge => CmpOp::Lt,
    }
}
