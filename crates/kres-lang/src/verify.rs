//! Reconciled zero-dependency TCB proof verifier for Kres ring 0 (`I-9`).
//!
//! Dispatches:
//! - `0x00` (`Trivial`): empty payload, constant-folded false premise or true goal.
//! - `0x01` (`ArithRewrite`): checked `i128` Farkas + bounded `SplitOr` + `EqSub` + `BvBound` + `BitAxiom` + `Contradict`.
//! - `0x02` (`BvLrat`): shared `kres-bitblast` CNF + CaDiCaL-compatible binary LRAT RUP verifier.

use std::fmt;

use kres_bitblast::{BlastLimits, ObligationVc, PropId};

pub use arith::{
    verify_arith_obligation, ArithError, ArithLimits, ArithStats, BitAxiomKind, BvBoundKind,
    LinIneq,
};
pub use lrat::{
    verify_binary_lrat, verify_bv_lrat_obligation, LratError, LratLimits, LratStats,
};

#[derive(Clone, Copy, PartialEq, Eq, Debug, Default)]
pub struct VerifyLimits {
    pub arith: ArithLimits,
    pub blast: BlastLimits,
    pub lrat: LratLimits,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum VerifyError {
    NotTrivial,
    NonEmptyTrivialPayload { bytes: usize },
    UnknownProofKind(u8),
    Arith(ArithError),
    Lrat(LratError),
}

impl fmt::Display for VerifyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::NotTrivial => write!(f, "obligation is not syntactically or constantly trivial"),
            Self::NonEmptyTrivialPayload { bytes } => {
                write!(
                    f,
                    "0x00 Trivial proof must have empty payload, got {bytes} bytes"
                )
            }
            Self::UnknownProofKind(k) => write!(f, "unknown proof kind 0x{k:02x}"),
            Self::Arith(e) => write!(f, "ArithRewrite failed: {e}"),
            Self::Lrat(e) => write!(f, "BvLrat failed: {e}"),
        }
    }
}

impl std::error::Error for VerifyError {}

/// Default-limits entry point called by `proof_gate.rs` and `kres-prove`.
pub fn verify_obligation(
    oblig: &ObligationVc,
    kind: u8,
    payload: &[u8],
) -> Result<(), VerifyError> {
    verify_obligation_with_limits(oblig, kind, payload, VerifyLimits::default())
}

/// Resource-bounded obligation verifier across all three proof kinds (`0x00..=0x02`).
pub fn verify_obligation_with_limits(
    oblig: &ObligationVc,
    kind: u8,
    payload: &[u8],
    limits: VerifyLimits,
) -> Result<(), VerifyError> {
    match kind {
        0x00 => {
            if !payload.is_empty() {
                return Err(VerifyError::NonEmptyTrivialPayload {
                    bytes: payload.len(),
                });
            }
            if oblig.premise == PropId::FALSE
                || oblig.goal == PropId::TRUE
                || arith::is_const_trivial(oblig, limits.arith.max_ast_depth)
                    .map_err(VerifyError::Arith)?
            {
                Ok(())
            } else {
                Err(VerifyError::NotTrivial)
            }
        }
        0x01 => verify_arith_obligation(oblig, payload, limits.arith)
            .map(|_| ())
            .map_err(VerifyError::Arith),
        0x02 => verify_bv_lrat_obligation(oblig, payload, limits.blast, limits.lrat)
            .map(|_| ())
            .map_err(VerifyError::Lrat),
        other => Err(VerifyError::UnknownProofKind(other)),
    }
}

// ===========================================================================
// Module 1: `0x01 ArithRewrite` (Checked i128 Farkas + SplitOr + BitAxiom)
// ===========================================================================

pub mod arith {
    use std::fmt;

    use kres_bitblast::{CmpOp, ObligationVc, Prop, PropId, Term, TermId};

    const OP_FARKAS: u8 = 0x01;
    const OP_SPLIT_OR: u8 = 0x02;
    const OP_EQ_SUB: u8 = 0x03;
    const OP_BV_BOUND: u8 = 0x04;
    const OP_BIT_AXIOM: u8 = 0x05;
    const OP_CONTRADICT: u8 = 0x06;
    const OP_UNPACK: u8 = 0x07;
    const OP_ITE_AXIOM: u8 = 0x08;

    const U64_MAX_I128: i128 = u64::MAX as i128;
    const U64_MAX_PLUS_1_I128: i128 = (u64::MAX as i128) + 1;
    const U32_MAX_I128: i128 = u32::MAX as i128;

    #[repr(u8)]
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum BvBoundKind {
        LowerZero = 0,
        UpperU64 = 1,
        BitAndLeLeft = 2,
        BitAndLeRight = 3,
        ShrConstUpper = 4,
        UpperU32 = 5,
        BitOrGeLeft = 6,
        BitOrGeRight = 7,
    }

    impl BvBoundKind {
        fn from_u8(v: u8) -> Option<Self> {
            match v {
                0 => Some(Self::LowerZero),
                1 => Some(Self::UpperU64),
                2 => Some(Self::BitAndLeLeft),
                3 => Some(Self::BitAndLeRight),
                4 => Some(Self::ShrConstUpper),
                5 => Some(Self::UpperU32),
                6 => Some(Self::BitOrGeLeft),
                7 => Some(Self::BitOrGeRight),
                _ => None,
            }
        }
    }

    #[repr(u8)]
    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub enum BitAxiomKind {
        XorSelf = 0x01,
        XorZero = 0x02,
        XorCancel = 0x03,
        AndZero = 0x04,
        AndSelf = 0x05,
        OrZero = 0x06,
        OrSelf = 0x07,
        ShrZero = 0x08,
        ShlZero = 0x09,
        ShrConstLo = 0x0A,
        ShrConstHi = 0x0B,
        DivConstLo = 0x0C,
        DivConstHi = 0x0D,
        RemConstBound = 0x0E,
        AddExactLe = 0x10,
        AddExactGe = 0x11,
        SubExactLe = 0x12,
        SubExactGe = 0x13,
        MulConstExactLe = 0x14,
        MulConstExactGe = 0x15,
    }

    impl BitAxiomKind {
        fn from_u8(v: u8) -> Option<Self> {
            match v {
                0x01 => Some(Self::XorSelf),
                0x02 => Some(Self::XorZero),
                0x03 => Some(Self::XorCancel),
                0x04 => Some(Self::AndZero),
                0x05 => Some(Self::AndSelf),
                0x06 => Some(Self::OrZero),
                0x07 => Some(Self::OrSelf),
                0x08 => Some(Self::ShrZero),
                0x09 => Some(Self::ShlZero),
                0x0A => Some(Self::ShrConstLo),
                0x0B => Some(Self::ShrConstHi),
                0x0C => Some(Self::DivConstLo),
                0x0D => Some(Self::DivConstHi),
                0x0E => Some(Self::RemConstBound),
                0x10 => Some(Self::AddExactLe),
                0x11 => Some(Self::AddExactGe),
                0x12 => Some(Self::SubExactLe),
                0x13 => Some(Self::SubExactGe),
                0x14 => Some(Self::MulConstExactLe),
                0x15 => Some(Self::MulConstExactGe),
                _ => None,
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct ArithLimits {
        pub max_steps: usize,
        pub max_split_depth: u8,
        pub max_facts: usize,
        pub max_farkas_terms: usize,
        pub max_arena_nodes: usize,
        pub max_ast_depth: u16,
    }

    impl Default for ArithLimits {
        fn default() -> Self {
            Self {
                max_steps: 16_384,
                max_split_depth: 8,
                max_facts: 16_384,
                max_farkas_terms: 1_024,
                max_arena_nodes: 32_768,
                max_ast_depth: 128,
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct ArithStats {
        pub steps_executed: usize,
        pub farkas_leaves: usize,
        pub contradict_leaves: usize,
        pub max_split_depth_reached: u8,
    }

    #[derive(Clone, PartialEq, Eq, Debug)]
    pub enum ArithError {
        UnexpectedEof,
        UnknownOpcode { step: usize, op: u8 },
        StepLimitExceeded,
        FactLimitExceeded,
        ArenaLimitExceeded,
        AstDepthExceeded,
        SplitDepthExceeded { depth: u8 },
        BadFactId { step: usize, id: u32 },
        BadTermId { step: usize, id: u32 },
        BadPropId { id: u32 },
        EmptyFarkas { step: usize },
        FarkasTermLimitExceeded { step: usize },
        ZeroFarkasWeight { step: usize },
        FactNotLinear { step: usize, fact_id: u32 },
        ProofOverflow { step: usize },
        InvalidFarkasRefutation { step: usize },
        FactNotSplittable { step: usize, fact_id: u32 },
        FactNotEquality { step: usize, fact_id: u32 },
        InvalidEqSub { step: usize },
        InvalidBvBound { step: usize, kind: u8 },
        InvalidBitAxiom { step: usize, axiom_id: u8 },
        InvalidUnpack { step: usize, fact_id: u32, which: u8 },
        NotAnIteTerm { step: usize, term_id: u32 },
        InvalidContradiction { step: usize, a_id: u32, b_id: u32 },
        BranchNotClosed,
        TrailingBytes { remaining: usize },
    }

    impl fmt::Display for ArithError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "{self:?}")
        }
    }

    impl std::error::Error for ArithError {}

    /// Canonical linear inequality: `sum(coeff * TermId) + constant <= 0`.
    #[derive(Clone, PartialEq, Eq, Debug)]
    pub struct LinIneq {
        pub terms: Vec<(u32, i128)>,
        pub constant: i128,
    }

    impl LinIneq {
        fn zero() -> Self {
            Self {
                terms: Vec::new(),
                constant: 0,
            }
        }

        fn from_term(ctx: &ArithCtx, tid: TermId) -> Result<Self, ArithError> {
            let term = ctx
                .terms
                .get(tid.0 as usize)
                .ok_or(ArithError::BadTermId { step: 0, id: tid.0 })?;
            match term {
                Term::Const(c) => Ok(Self {
                    terms: Vec::new(),
                    constant: *c as i128,
                }),
                _ => Ok(Self {
                    terms: vec![(tid.0, 1)],
                    constant: 0,
                }),
            }
        }

        fn add_scaled(
            &mut self,
            other: &LinIneq,
            scale: i128,
            step: usize,
        ) -> Result<(), ArithError> {
            let dc = other
                .constant
                .checked_mul(scale)
                .ok_or(ArithError::ProofOverflow { step })?;
            self.constant = self
                .constant
                .checked_add(dc)
                .ok_or(ArithError::ProofOverflow { step })?;
            for &(var, coeff) in &other.terms {
                let scaled = coeff
                    .checked_mul(scale)
                    .ok_or(ArithError::ProofOverflow { step })?;
                add_term_checked(&mut self.terms, var, scaled, step)?;
            }
            Ok(())
        }

        fn add_const(&mut self, delta: i128, step: usize) -> Result<(), ArithError> {
            self.constant = self
                .constant
                .checked_add(delta)
                .ok_or(ArithError::ProofOverflow { step })?;
            Ok(())
        }
    }

    fn add_term_checked(
        terms: &mut Vec<(u32, i128)>,
        var: u32,
        delta: i128,
        step: usize,
    ) -> Result<(), ArithError> {
        if delta == 0 {
            return Ok(());
        }
        match terms.binary_search_by_key(&var, |&(v, _)| v) {
            Ok(idx) => {
                let next = terms[idx]
                    .1
                    .checked_add(delta)
                    .ok_or(ArithError::ProofOverflow { step })?;
                if next == 0 {
                    terms.remove(idx);
                } else {
                    terms[idx].1 = next;
                }
            }
            Err(idx) => {
                terms.insert(idx, (var, delta));
            }
        }
        Ok(())
    }

    #[derive(Clone, Debug)]
    enum Fact {
        Prop(PropId),
        LinIneq(LinIneq),
    }

    /// Checks whether an obligation is trivially valid by pure constant evaluation
    /// (used by `0x00 Trivial` proofs with empty payload, e.g., `InShiftRange(Const(1))`).
    pub fn is_const_trivial(oblig: &ObligationVc, max_depth: u16) -> Result<bool, ArithError> {
        let limits = ArithLimits {
            max_ast_depth: max_depth,
            ..ArithLimits::default()
        };
        let ctx = ArithCtx::new(oblig, limits)?;
        Ok(ctx.eval_const_prop(oblig.premise, 0)? == Some(false)
            || ctx.eval_const_prop(oblig.goal, 0)? == Some(true))
    }

    /// Entry point for `0x01 ArithRewrite` obligations.
    pub fn verify_arith_obligation(
        oblig: &ObligationVc,
        tape: &[u8],
        limits: ArithLimits,
    ) -> Result<ArithStats, ArithError> {
        let mut ctx = ArithCtx::new(oblig, limits)?;
        ctx.verify_branch(tape, 0)?;
        Ok(ctx.stats)
    }

    struct ArithCtx {
        terms: Vec<Term>,
        props: Vec<Prop>,
        facts: Vec<Fact>,
        limits: ArithLimits,
        stats: ArithStats,
    }

    impl ArithCtx {
        fn new(oblig: &ObligationVc, limits: ArithLimits) -> Result<Self, ArithError> {
            if oblig.terms.len() + oblig.props.len() > limits.max_arena_nodes {
                return Err(ArithError::ArenaLimitExceeded);
            }
            if (oblig.premise.0 as usize) >= oblig.props.len() {
                return Err(ArithError::BadPropId { id: oblig.premise.0 });
            }
            if (oblig.goal.0 as usize) >= oblig.props.len() {
                return Err(ArithError::BadPropId { id: oblig.goal.0 });
            }

            let mut ctx = Self {
                terms: oblig.terms.clone(),
                props: oblig.props.clone(),
                facts: Vec::with_capacity(64),
                limits,
                stats: ArithStats {
                    steps_executed: 0,
                    farkas_leaves: 0,
                    contradict_leaves: 0,
                    max_split_depth_reached: 0,
                },
            };

            let not_goal = ctx.push_prop(Prop::Not(oblig.goal))?;
            ctx.push_fact(Fact::Prop(oblig.premise))?;
            ctx.push_fact(Fact::Prop(not_goal))?;
            Ok(ctx)
        }

        fn push_term(&mut self, t: Term) -> Result<TermId, ArithError> {
            if self.terms.len() + self.props.len() >= self.limits.max_arena_nodes {
                return Err(ArithError::ArenaLimitExceeded);
            }
            let id = TermId(self.terms.len() as u32);
            self.terms.push(t);
            Ok(id)
        }

        fn push_prop(&mut self, p: Prop) -> Result<PropId, ArithError> {
            if self.terms.len() + self.props.len() >= self.limits.max_arena_nodes {
                return Err(ArithError::ArenaLimitExceeded);
            }
            let id = PropId(self.props.len() as u32);
            self.props.push(p);
            Ok(id)
        }

        fn push_fact(&mut self, f: Fact) -> Result<(), ArithError> {
            if self.facts.len() >= self.limits.max_facts {
                return Err(ArithError::FactLimitExceeded);
            }
            self.facts.push(f);
            Ok(())
        }

        fn get_term(&self, step: usize, id: TermId) -> Result<&Term, ArithError> {
            self.terms
                .get(id.0 as usize)
                .ok_or(ArithError::BadTermId { step, id: id.0 })
        }

        fn get_prop(&self, id: PropId) -> Result<&Prop, ArithError> {
            self.props
                .get(id.0 as usize)
                .ok_or(ArithError::BadPropId { id: id.0 })
        }

        fn get_fact(&self, step: usize, id: u32) -> Result<&Fact, ArithError> {
            self.facts
                .get(id as usize)
                .ok_or(ArithError::BadFactId { step, id })
        }

        fn const_u64(&self, id: TermId) -> Option<u64> {
            match self.terms.get(id.0 as usize)? {
                Term::Const(c) => Some(*c),
                _ => None,
            }
        }

        fn verify_branch(&mut self, tape: &[u8], split_depth: u8) -> Result<(), ArithError> {
            if split_depth > self.stats.max_split_depth_reached {
                self.stats.max_split_depth_reached = split_depth;
            }
            let mut r = TapeReader::new(tape);
            let mut closed = false;

            while !r.is_eof() {
                if closed {
                    return Err(ArithError::TrailingBytes {
                        remaining: r.remaining(),
                    });
                }
                self.stats.steps_executed += 1;
                let step = self.stats.steps_executed;
                if step > self.limits.max_steps {
                    return Err(ArithError::StepLimitExceeded);
                }

                let op = r.read_u8()?;
                match op {
                    OP_FARKAS => {
                        self.exec_farkas(step, &mut r)?;
                        self.stats.farkas_leaves += 1;
                        closed = true;
                    }
                    OP_SPLIT_OR => {
                        self.exec_split_or(step, split_depth, &mut r)?;
                        closed = true;
                    }
                    OP_EQ_SUB => self.exec_eq_sub(step, &mut r)?,
                    OP_BV_BOUND => self.exec_bv_bound(step, &mut r)?,
                    OP_BIT_AXIOM => self.exec_bit_axiom(step, &mut r)?,
                    OP_CONTRADICT => {
                        self.exec_contradict(step, &mut r)?;
                        self.stats.contradict_leaves += 1;
                        closed = true;
                    }
                    OP_UNPACK => self.exec_unpack(step, &mut r)?,
                    OP_ITE_AXIOM => self.exec_ite_axiom(step, &mut r)?,
                    other => return Err(ArithError::UnknownOpcode { step, op: other }),
                }
            }

            if closed {
                Ok(())
            } else {
                Err(ArithError::BranchNotClosed)
            }
        }

        fn exec_farkas(&self, step: usize, r: &mut TapeReader<'_>) -> Result<(), ArithError> {
            let count = r.read_u16()? as usize;
            if count == 0 {
                return Err(ArithError::EmptyFarkas { step });
            }
            if count > self.limits.max_farkas_terms {
                return Err(ArithError::FarkasTermLimitExceeded { step });
            }

            let mut acc = LinIneq::zero();
            for _ in 0..count {
                let fid = r.read_u32()?;
                let weight = r.read_u64()?;
                if weight == 0 {
                    return Err(ArithError::ZeroFarkasWeight { step });
                }
                let ineq = self.fact_as_lin_ineq(step, fid)?;
                acc.add_scaled(&ineq, weight as i128, step)?;
            }

            if acc.terms.is_empty() && acc.constant > 0 {
                Ok(())
            } else {
                Err(ArithError::InvalidFarkasRefutation { step })
            }
        }

        fn fact_as_lin_ineq(&self, step: usize, fid: u32) -> Result<LinIneq, ArithError> {
            match self.get_fact(step, fid)? {
                Fact::LinIneq(ineq) => Ok(ineq.clone()),
                Fact::Prop(pid) => self
                    .prop_to_lin_ineq(step, *pid, false)?
                    .ok_or(ArithError::FactNotLinear { step, fact_id: fid }),
            }
        }

        fn prop_to_lin_ineq(
            &self,
            step: usize,
            pid: PropId,
            negated: bool,
        ) -> Result<Option<LinIneq>, ArithError> {
            match self.get_prop(pid)? {
                Prop::Not(inner) => self.prop_to_lin_ineq(step, *inner, !negated),
                Prop::Cmp(op, a, b) => {
                    let eff = if negated { negate_cmp(*op) } else { *op };
                    match eff {
                        CmpOp::Le => self.lin_diff(step, *a, *b, 0).map(Some),
                        CmpOp::Lt => self.lin_diff(step, *a, *b, 1).map(Some),
                        CmpOp::Ge => self.lin_diff(step, *b, *a, 0).map(Some),
                        CmpOp::Gt => self.lin_diff(step, *b, *a, 1).map(Some),
                        CmpOp::Eq | CmpOp::Ne => Ok(None),
                    }
                }
                Prop::NoAddOverflow(a, b) => {
                    if !negated {
                        self.lin_sum(step, *a, *b, -U64_MAX_I128).map(Some)
                    } else {
                        self.lin_neg_sum(step, *a, *b, U64_MAX_PLUS_1_I128)
                            .map(Some)
                    }
                }
                Prop::NoSubUnderflow(a, b) => {
                    if !negated {
                        self.lin_diff(step, *b, *a, 0).map(Some)
                    } else {
                        self.lin_diff(step, *a, *b, 1).map(Some)
                    }
                }
                Prop::InShiftRange(s) => {
                    let mut acc = LinIneq::zero();
                    let ls = LinIneq::from_term(self, *s)?;
                    if !negated {
                        acc.add_scaled(&ls, 1, step)?;
                        acc.add_const(-63, step)?;
                    } else {
                        acc.add_scaled(&ls, -1, step)?;
                        acc.add_const(64, step)?;
                    }
                    Ok(Some(acc))
                }
                _ => Ok(None),
            }
        }

        fn lin_diff(
            &self,
            step: usize,
            a: TermId,
            b: TermId,
            c: i128,
        ) -> Result<LinIneq, ArithError> {
            let mut acc = LinIneq::zero();
            let la = LinIneq::from_term(self, a)?;
            let lb = LinIneq::from_term(self, b)?;
            acc.add_scaled(&la, 1, step)?;
            acc.add_scaled(&lb, -1, step)?;
            acc.add_const(c, step)?;
            Ok(acc)
        }

        fn lin_sum(
            &self,
            step: usize,
            a: TermId,
            b: TermId,
            c: i128,
        ) -> Result<LinIneq, ArithError> {
            let mut acc = LinIneq::zero();
            let la = LinIneq::from_term(self, a)?;
            let lb = LinIneq::from_term(self, b)?;
            acc.add_scaled(&la, 1, step)?;
            acc.add_scaled(&lb, 1, step)?;
            acc.add_const(c, step)?;
            Ok(acc)
        }

        fn lin_neg_sum(
            &self,
            step: usize,
            a: TermId,
            b: TermId,
            c: i128,
        ) -> Result<LinIneq, ArithError> {
            let mut acc = LinIneq::zero();
            let la = LinIneq::from_term(self, a)?;
            let lb = LinIneq::from_term(self, b)?;
            acc.add_scaled(&la, -1, step)?;
            acc.add_scaled(&lb, -1, step)?;
            acc.add_const(c, step)?;
            Ok(acc)
        }

        fn exec_split_or(
            &mut self,
            step: usize,
            split_depth: u8,
            r: &mut TapeReader<'_>,
        ) -> Result<(), ArithError> {
            if split_depth >= self.limits.max_split_depth {
                return Err(ArithError::SplitDepthExceeded {
                    depth: split_depth + 1,
                });
            }
            let or_fid = r.read_u32()?;
            let left_len = r.read_u32()? as usize;
            let left_tape = r.read_slice(left_len)?;
            let right_len = r.read_u32()? as usize;
            let right_tape = r.read_slice(right_len)?;

            let pid = match self.get_fact(step, or_fid)? {
                Fact::Prop(p) => *p,
                Fact::LinIneq(_) => {
                    return Err(ArithError::FactNotSplittable {
                        step,
                        fact_id: or_fid,
                    })
                }
            };

            let (left_prop, right_prop) = self.extract_disjuncts(step, pid, or_fid)?;

            let saved_facts = self.facts.len();
            self.push_fact(Fact::Prop(left_prop))?;
            self.verify_branch(left_tape, split_depth + 1)?;
            self.facts.truncate(saved_facts);

            self.push_fact(Fact::Prop(right_prop))?;
            self.verify_branch(right_tape, split_depth + 1)?;
            self.facts.truncate(saved_facts);

            Ok(())
        }

        fn extract_disjuncts(
            &mut self,
            step: usize,
            pid: PropId,
            or_fid: u32,
        ) -> Result<(PropId, PropId), ArithError> {
            let prop = *self.get_prop(pid)?;
            match prop {
                Prop::Or(a, b) => Ok((a, b)),
                Prop::Implies(a, b) => {
                    let not_a = self.push_prop(Prop::Not(a))?;
                    Ok((not_a, b))
                }
                Prop::Cmp(CmpOp::Ne, a, b) => {
                    let lt = self.push_prop(Prop::Cmp(CmpOp::Lt, a, b))?;
                    let gt = self.push_prop(Prop::Cmp(CmpOp::Gt, a, b))?;
                    Ok((lt, gt))
                }
                Prop::Not(inner) => {
                    let inner_prop = *self.get_prop(inner)?;
                    match inner_prop {
                        Prop::And(a, b) => {
                            let na = self.push_prop(Prop::Not(a))?;
                            let nb = self.push_prop(Prop::Not(b))?;
                            Ok((na, nb))
                        }
                        Prop::Cmp(CmpOp::Eq, a, b) => {
                            let lt = self.push_prop(Prop::Cmp(CmpOp::Lt, a, b))?;
                            let gt = self.push_prop(Prop::Cmp(CmpOp::Gt, a, b))?;
                            Ok((lt, gt))
                        }
                        _ => Err(ArithError::FactNotSplittable {
                            step,
                            fact_id: or_fid,
                        }),
                    }
                }
                _ => Err(ArithError::FactNotSplittable {
                    step,
                    fact_id: or_fid,
                }),
            }
        }

        fn exec_eq_sub(&mut self, step: usize, r: &mut TapeReader<'_>) -> Result<(), ArithError> {
            let eq_fid = r.read_u32()?;
            let target_fid = r.read_u32()?;
            let dir = r.read_u8()?;
            if dir > 1 {
                return Err(ArithError::InvalidEqSub { step });
            }

            let (lhs, rhs) =
                self.extract_equality(step, eq_fid)?
                    .ok_or(ArithError::FactNotEquality {
                        step,
                        fact_id: eq_fid,
                    })?;
            let (from_t, to_t) = if dir == 0 { (lhs, rhs) } else { (rhs, lhs) };

            let target = self.get_fact(step, target_fid)?.clone();
            match target {
                Fact::Prop(pid) => {
                    let new_pid = self.subst_prop(pid, from_t, to_t, 0)?;
                    self.push_fact(Fact::Prop(new_pid))
                }
                Fact::LinIneq(mut ineq) => {
                    if self.const_u64(from_t).is_some() {
                        return Err(ArithError::InvalidEqSub { step });
                    }
                    if let Ok(idx) = ineq.terms.binary_search_by_key(&from_t.0, |&(v, _)| v) {
                        let coeff = ineq.terms.remove(idx).1;
                        let repl = LinIneq::from_term(self, to_t)?;
                        ineq.add_scaled(&repl, coeff, step)?;
                    }
                    self.push_fact(Fact::LinIneq(ineq))
                }
            }
        }

        fn extract_equality(
            &self,
            step: usize,
            fid: u32,
        ) -> Result<Option<(TermId, TermId)>, ArithError> {
            let Fact::Prop(pid) = self.get_fact(step, fid)? else {
                return Ok(None);
            };
            match self.get_prop(*pid)? {
                Prop::Cmp(CmpOp::Eq, a, b) => Ok(Some((*a, *b))),
                Prop::Not(inner) => match self.props.get(inner.0 as usize) {
                    Some(Prop::Cmp(CmpOp::Ne, a, b)) => Ok(Some((*a, *b))),
                    _ => Ok(None),
                },
                _ => Ok(None),
            }
        }

        fn subst_term(
            &mut self,
            tid: TermId,
            from: TermId,
            to: TermId,
            depth: u16,
        ) -> Result<TermId, ArithError> {
            if depth > self.limits.max_ast_depth {
                return Err(ArithError::AstDepthExceeded);
            }
            if self.terms_eq(tid, from, 0)? {
                return Ok(to);
            }
            let d = depth + 1;
            let orig = *self.get_term(0, tid)?;
            let rebuilt = match orig {
                Term::Const(_) | Term::Sym(_) => return Ok(tid),
                Term::Add(a, b) => {
                    Term::Add(self.subst_term(a, from, to, d)?, self.subst_term(b, from, to, d)?)
                }
                Term::Sub(a, b) => {
                    Term::Sub(self.subst_term(a, from, to, d)?, self.subst_term(b, from, to, d)?)
                }
                Term::Mul(a, b) => {
                    Term::Mul(self.subst_term(a, from, to, d)?, self.subst_term(b, from, to, d)?)
                }
                Term::Div(a, b) => {
                    Term::Div(self.subst_term(a, from, to, d)?, self.subst_term(b, from, to, d)?)
                }
                Term::Rem(a, b) => {
                    Term::Rem(self.subst_term(a, from, to, d)?, self.subst_term(b, from, to, d)?)
                }
                Term::BitAnd(a, b) => Term::BitAnd(
                    self.subst_term(a, from, to, d)?,
                    self.subst_term(b, from, to, d)?,
                ),
                Term::BitOr(a, b) => Term::BitOr(
                    self.subst_term(a, from, to, d)?,
                    self.subst_term(b, from, to, d)?,
                ),
                Term::BitXor(a, b) => Term::BitXor(
                    self.subst_term(a, from, to, d)?,
                    self.subst_term(b, from, to, d)?,
                ),
                Term::Shl(a, b) => {
                    Term::Shl(self.subst_term(a, from, to, d)?, self.subst_term(b, from, to, d)?)
                }
                Term::Shr(a, b) => {
                    Term::Shr(self.subst_term(a, from, to, d)?, self.subst_term(b, from, to, d)?)
                }
                Term::AddU32(a, b) => Term::AddU32(
                    self.subst_term(a, from, to, d)?,
                    self.subst_term(b, from, to, d)?,
                ),
                Term::RolU32(a, b) => Term::RolU32(
                    self.subst_term(a, from, to, d)?,
                    self.subst_term(b, from, to, d)?,
                ),
                Term::Ite(c, t, e) => Term::Ite(
                    self.subst_prop(c, from, to, d)?,
                    self.subst_term(t, from, to, d)?,
                    self.subst_term(e, from, to, d)?,
                ),
            };
            if rebuilt == orig {
                Ok(tid)
            } else {
                self.push_term(rebuilt)
            }
        }

        fn subst_prop(
            &mut self,
            pid: PropId,
            from: TermId,
            to: TermId,
            depth: u16,
        ) -> Result<PropId, ArithError> {
            if depth > self.limits.max_ast_depth {
                return Err(ArithError::AstDepthExceeded);
            }
            let d = depth + 1;
            let orig = *self.get_prop(pid)?;
            let rebuilt = match orig {
                Prop::True | Prop::False => return Ok(pid),
                Prop::Cmp(op, a, b) => Prop::Cmp(
                    op,
                    self.subst_term(a, from, to, d)?,
                    self.subst_term(b, from, to, d)?,
                ),
                Prop::NoAddOverflow(a, b) => Prop::NoAddOverflow(
                    self.subst_term(a, from, to, d)?,
                    self.subst_term(b, from, to, d)?,
                ),
                Prop::NoSubUnderflow(a, b) => Prop::NoSubUnderflow(
                    self.subst_term(a, from, to, d)?,
                    self.subst_term(b, from, to, d)?,
                ),
                Prop::NoMulOverflow(a, b) => Prop::NoMulOverflow(
                    self.subst_term(a, from, to, d)?,
                    self.subst_term(b, from, to, d)?,
                ),
                Prop::InShiftRange(s) => Prop::InShiftRange(self.subst_term(s, from, to, d)?),
                Prop::Not(p) => Prop::Not(self.subst_prop(p, from, to, d)?),
                Prop::And(a, b) => {
                    Prop::And(self.subst_prop(a, from, to, d)?, self.subst_prop(b, from, to, d)?)
                }
                Prop::Or(a, b) => {
                    Prop::Or(self.subst_prop(a, from, to, d)?, self.subst_prop(b, from, to, d)?)
                }
                Prop::Implies(a, b) => Prop::Implies(
                    self.subst_prop(a, from, to, d)?,
                    self.subst_prop(b, from, to, d)?,
                ),
            };
            if rebuilt == orig {
                Ok(pid)
            } else {
                self.push_prop(rebuilt)
            }
        }

        fn exec_bv_bound(&mut self, step: usize, r: &mut TapeReader<'_>) -> Result<(), ArithError> {
            let tid = TermId(r.read_u32()?);
            let raw_kind = r.read_u8()?;
            let kind = BvBoundKind::from_u8(raw_kind)
                .ok_or(ArithError::InvalidBvBound { step, kind: raw_kind })?;
            let term = *self.get_term(step, tid)?;

            let ineq = match kind {
                BvBoundKind::LowerZero => {
                    let mut acc = LinIneq::zero();
                    let lt = LinIneq::from_term(self, tid)?;
                    acc.add_scaled(&lt, -1, step)?;
                    acc
                }
                BvBoundKind::UpperU64 => {
                    let mut acc = LinIneq::from_term(self, tid)?;
                    acc.add_const(-U64_MAX_I128, step)?;
                    acc
                }
                BvBoundKind::BitAndLeLeft => match term {
                    Term::BitAnd(a, _) => self.lin_diff(step, tid, a, 0)?,
                    _ => {
                        return Err(ArithError::InvalidBvBound {
                            step,
                            kind: raw_kind,
                        })
                    }
                },
                BvBoundKind::BitAndLeRight => match term {
                    Term::BitAnd(_, b) => self.lin_diff(step, tid, b, 0)?,
                    _ => {
                        return Err(ArithError::InvalidBvBound {
                            step,
                            kind: raw_kind,
                        })
                    }
                },
                BvBoundKind::ShrConstUpper => match term {
                    Term::Shr(_, s_id) => {
                        let Some(k) = self.const_u64(s_id).filter(|&k| k <= 63) else {
                            return Err(ArithError::InvalidBvBound {
                                step,
                                kind: raw_kind,
                            });
                        };
                        let mut acc = LinIneq::from_term(self, tid)?;
                        acc.add_const(-((u64::MAX >> k) as i128), step)?;
                        acc
                    }
                    _ => {
                        return Err(ArithError::InvalidBvBound {
                            step,
                            kind: raw_kind,
                        })
                    }
                },
                BvBoundKind::UpperU32 => match term {
                    Term::AddU32(_, _) | Term::RolU32(_, _) => {
                        let mut acc = LinIneq::from_term(self, tid)?;
                        acc.add_const(-U32_MAX_I128, step)?;
                        acc
                    }
                    _ => {
                        return Err(ArithError::InvalidBvBound {
                            step,
                            kind: raw_kind,
                        })
                    }
                },
                BvBoundKind::BitOrGeLeft => match term {
                    Term::BitOr(a, _) => self.lin_diff(step, a, tid, 0)?,
                    _ => {
                        return Err(ArithError::InvalidBvBound {
                            step,
                            kind: raw_kind,
                        })
                    }
                },
                BvBoundKind::BitOrGeRight => match term {
                    Term::BitOr(_, b) => self.lin_diff(step, b, tid, 0)?,
                    _ => {
                        return Err(ArithError::InvalidBvBound {
                            step,
                            kind: raw_kind,
                        })
                    }
                },
            };

            self.push_fact(Fact::LinIneq(ineq))
        }

        fn exec_bit_axiom(&mut self, step: usize, r: &mut TapeReader<'_>) -> Result<(), ArithError> {
            let raw_id = r.read_u8()?;
            let tid = TermId(r.read_u32()?);
            let aux_fid = r.read_u32()?;
            let axiom = BitAxiomKind::from_u8(raw_id).ok_or(ArithError::InvalidBitAxiom {
                step,
                axiom_id: raw_id,
            })?;
            let term = *self.get_term(step, tid)?;
            let bad = || ArithError::InvalidBitAxiom {
                step,
                axiom_id: raw_id,
            };

            match axiom {
                BitAxiomKind::XorSelf => match term {
                    Term::BitXor(a, b) if self.terms_eq(a, b, 0)? => {
                        let z = self.push_term(Term::Const(0))?;
                        let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, z))?;
                        self.push_fact(Fact::Prop(eq))
                    }
                    _ => Err(bad()),
                },
                BitAxiomKind::XorZero => match term {
                    Term::BitXor(a, b) if self.const_u64(b) == Some(0) => {
                        let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, a))?;
                        self.push_fact(Fact::Prop(eq))
                    }
                    Term::BitXor(a, b) if self.const_u64(a) == Some(0) => {
                        let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, b))?;
                        self.push_fact(Fact::Prop(eq))
                    }
                    _ => Err(bad()),
                },
                BitAxiomKind::XorCancel => {
                    let Term::BitXor(l, r_t) = term else {
                        return Err(bad());
                    };
                    let l_term = *self.get_term(step, l)?;
                    let r_term = *self.get_term(step, r_t)?;
                    let cancelled = if let Term::BitXor(a, b) = l_term {
                        if self.terms_eq(b, r_t, 0)? {
                            Some(a)
                        } else if self.terms_eq(a, r_t, 0)? {
                            Some(b)
                        } else {
                            None
                        }
                    } else if let Term::BitXor(a, b) = r_term {
                        if self.terms_eq(b, l, 0)? {
                            Some(a)
                        } else if self.terms_eq(a, l, 0)? {
                            Some(b)
                        } else {
                            None
                        }
                    } else {
                        None
                    };
                    let Some(res) = cancelled else {
                        return Err(bad());
                    };
                    let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, res))?;
                    self.push_fact(Fact::Prop(eq))
                }
                BitAxiomKind::AndZero => match term {
                    Term::BitAnd(a, b)
                        if self.const_u64(a) == Some(0) || self.const_u64(b) == Some(0) =>
                    {
                        let z = self.push_term(Term::Const(0))?;
                        let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, z))?;
                        self.push_fact(Fact::Prop(eq))
                    }
                    _ => Err(bad()),
                },
                BitAxiomKind::AndSelf => match term {
                    Term::BitAnd(a, b) if self.terms_eq(a, b, 0)? => {
                        let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, a))?;
                        self.push_fact(Fact::Prop(eq))
                    }
                    _ => Err(bad()),
                },
                BitAxiomKind::OrZero => match term {
                    Term::BitOr(a, b) if self.const_u64(b) == Some(0) => {
                        let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, a))?;
                        self.push_fact(Fact::Prop(eq))
                    }
                    Term::BitOr(a, b) if self.const_u64(a) == Some(0) => {
                        let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, b))?;
                        self.push_fact(Fact::Prop(eq))
                    }
                    _ => Err(bad()),
                },
                BitAxiomKind::OrSelf => match term {
                    Term::BitOr(a, b) if self.terms_eq(a, b, 0)? => {
                        let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, a))?;
                        self.push_fact(Fact::Prop(eq))
                    }
                    _ => Err(bad()),
                },
                BitAxiomKind::ShrZero => match term {
                    Term::Shr(a, s) if self.const_u64(s) == Some(0) => {
                        let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, a))?;
                        self.push_fact(Fact::Prop(eq))
                    }
                    _ => Err(bad()),
                },
                BitAxiomKind::ShlZero => match term {
                    Term::Shl(a, s) if self.const_u64(s) == Some(0) => {
                        let eq = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, a))?;
                        self.push_fact(Fact::Prop(eq))
                    }
                    _ => Err(bad()),
                },
                BitAxiomKind::ShrConstLo | BitAxiomKind::ShrConstHi => {
                    let Term::Shr(x, s) = term else {
                        return Err(bad());
                    };
                    let Some(k) = self.const_u64(s).filter(|&k| k <= 63) else {
                        return Err(bad());
                    };
                    let scale = 1i128 << k;
                    let lt = LinIneq::from_term(self, tid)?;
                    let lx = LinIneq::from_term(self, x)?;
                    let mut acc = LinIneq::zero();
                    if axiom == BitAxiomKind::ShrConstLo {
                        acc.add_scaled(&lt, scale, step)?;
                        acc.add_scaled(&lx, -1, step)?;
                    } else {
                        acc.add_scaled(&lx, 1, step)?;
                        acc.add_scaled(&lt, -scale, step)?;
                        acc.add_const(-(scale - 1), step)?;
                    }
                    self.push_fact(Fact::LinIneq(acc))
                }
                BitAxiomKind::DivConstLo | BitAxiomKind::DivConstHi => {
                    let Term::Div(x, c_id) = term else {
                        return Err(bad());
                    };
                    let Some(c) = self.const_u64(c_id).filter(|&c| c >= 1) else {
                        return Err(bad());
                    };
                    let scale = c as i128;
                    let lt = LinIneq::from_term(self, tid)?;
                    let lx = LinIneq::from_term(self, x)?;
                    let mut acc = LinIneq::zero();
                    if axiom == BitAxiomKind::DivConstLo {
                        acc.add_scaled(&lt, scale, step)?;
                        acc.add_scaled(&lx, -1, step)?;
                    } else {
                        acc.add_scaled(&lx, 1, step)?;
                        acc.add_scaled(&lt, -scale, step)?;
                        acc.add_const(-(scale - 1), step)?;
                    }
                    self.push_fact(Fact::LinIneq(acc))
                }
                BitAxiomKind::RemConstBound => {
                    let Term::Rem(_, c_id) = term else {
                        return Err(bad());
                    };
                    let Some(c) = self.const_u64(c_id).filter(|&c| c >= 1) else {
                        return Err(bad());
                    };
                    let mut acc = LinIneq::from_term(self, tid)?;
                    acc.add_const(-((c - 1) as i128), step)?;
                    self.push_fact(Fact::LinIneq(acc))
                }
                BitAxiomKind::AddExactLe | BitAxiomKind::AddExactGe => {
                    let Term::Add(a, b) = term else {
                        return Err(bad());
                    };
                    if !self.fact_proves_no_add_overflow(step, aux_fid, a, b)? {
                        return Err(bad());
                    }
                    let lt = LinIneq::from_term(self, tid)?;
                    let la = LinIneq::from_term(self, a)?;
                    let lb = LinIneq::from_term(self, b)?;
                    let mut acc = LinIneq::zero();
                    if axiom == BitAxiomKind::AddExactLe {
                        acc.add_scaled(&lt, 1, step)?;
                        acc.add_scaled(&la, -1, step)?;
                        acc.add_scaled(&lb, -1, step)?;
                    } else {
                        acc.add_scaled(&la, 1, step)?;
                        acc.add_scaled(&lb, 1, step)?;
                        acc.add_scaled(&lt, -1, step)?;
                    }
                    self.push_fact(Fact::LinIneq(acc))
                }
                BitAxiomKind::SubExactLe | BitAxiomKind::SubExactGe => {
                    let Term::Sub(a, b) = term else {
                        return Err(bad());
                    };
                    if !self.fact_proves_no_sub_underflow(step, aux_fid, a, b)? {
                        return Err(bad());
                    }
                    let lt = LinIneq::from_term(self, tid)?;
                    let la = LinIneq::from_term(self, a)?;
                    let lb = LinIneq::from_term(self, b)?;
                    let mut acc = LinIneq::zero();
                    if axiom == BitAxiomKind::SubExactLe {
                        acc.add_scaled(&lt, 1, step)?;
                        acc.add_scaled(&la, -1, step)?;
                        acc.add_scaled(&lb, 1, step)?;
                    } else {
                        acc.add_scaled(&la, 1, step)?;
                        acc.add_scaled(&lb, -1, step)?;
                        acc.add_scaled(&lt, -1, step)?;
                    }
                    self.push_fact(Fact::LinIneq(acc))
                }
                BitAxiomKind::MulConstExactLe | BitAxiomKind::MulConstExactGe => {
                    let Term::Mul(a, b) = term else {
                        return Err(bad());
                    };
                    let (c, x) = if let Some(ca) = self.const_u64(a) {
                        (ca, b)
                    } else if let Some(cb) = self.const_u64(b) {
                        (cb, a)
                    } else {
                        return Err(bad());
                    };
                    if !self.fact_proves_no_mul_overflow(step, aux_fid, a, b, c)? {
                        return Err(bad());
                    }
                    let scale = c as i128;
                    let lt = LinIneq::from_term(self, tid)?;
                    let lx = LinIneq::from_term(self, x)?;
                    let mut acc = LinIneq::zero();
                    if axiom == BitAxiomKind::MulConstExactLe {
                        acc.add_scaled(&lt, 1, step)?;
                        acc.add_scaled(&lx, -scale, step)?;
                    } else {
                        acc.add_scaled(&lx, scale, step)?;
                        acc.add_scaled(&lt, -1, step)?;
                    }
                    self.push_fact(Fact::LinIneq(acc))
                }
            }
        }

        fn fact_proves_no_add_overflow(
            &self,
            step: usize,
            fid: u32,
            a: TermId,
            b: TermId,
        ) -> Result<bool, ArithError> {
            if let (Some(ca), Some(cb)) = (self.const_u64(a), self.const_u64(b)) {
                if ca.checked_add(cb).is_some() {
                    return Ok(true);
                }
            }
            if let Fact::Prop(pid) = self.get_fact(step, fid)? {
                if let Some(Prop::NoAddOverflow(x, y)) = self.props.get(pid.0 as usize) {
                    return Ok((self.terms_eq(*x, a, 0)? && self.terms_eq(*y, b, 0)?)
                        || (self.terms_eq(*x, b, 0)? && self.terms_eq(*y, a, 0)?));
                }
            }
            Ok(false)
        }

        fn fact_proves_no_sub_underflow(
            &self,
            step: usize,
            fid: u32,
            a: TermId,
            b: TermId,
        ) -> Result<bool, ArithError> {
            if let (Some(ca), Some(cb)) = (self.const_u64(a), self.const_u64(b)) {
                if ca >= cb {
                    return Ok(true);
                }
            }
            let Fact::Prop(pid) = self.get_fact(step, fid)? else {
                return Ok(false);
            };
            match self.get_prop(*pid)? {
                Prop::NoSubUnderflow(x, y) => {
                    Ok(self.terms_eq(*x, a, 0)? && self.terms_eq(*y, b, 0)?)
                }
                Prop::Cmp(CmpOp::Ge | CmpOp::Gt | CmpOp::Eq, x, y) => {
                    Ok(self.terms_eq(*x, a, 0)? && self.terms_eq(*y, b, 0)?)
                }
                Prop::Cmp(CmpOp::Le | CmpOp::Lt, x, y) => {
                    Ok(self.terms_eq(*x, b, 0)? && self.terms_eq(*y, a, 0)?)
                }
                Prop::Not(inner) => match self.props.get(inner.0 as usize) {
                    Some(Prop::Cmp(CmpOp::Lt, x, y)) => {
                        Ok(self.terms_eq(*x, a, 0)? && self.terms_eq(*y, b, 0)?)
                    }
                    Some(Prop::Cmp(CmpOp::Gt, x, y)) => {
                        Ok(self.terms_eq(*x, b, 0)? && self.terms_eq(*y, a, 0)?)
                    }
                    _ => Ok(false),
                },
                _ => Ok(false),
            }
        }

        fn fact_proves_no_mul_overflow(
            &self,
            step: usize,
            fid: u32,
            a: TermId,
            b: TermId,
            const_factor: u64,
        ) -> Result<bool, ArithError> {
            if const_factor <= 1 {
                return Ok(true);
            }
            if let (Some(ca), Some(cb)) = (self.const_u64(a), self.const_u64(b)) {
                if ca.checked_mul(cb).is_some() {
                    return Ok(true);
                }
            }
            if let Fact::Prop(pid) = self.get_fact(step, fid)? {
                if let Some(Prop::NoMulOverflow(x, y)) = self.props.get(pid.0 as usize) {
                    return Ok((self.terms_eq(*x, a, 0)? && self.terms_eq(*y, b, 0)?)
                        || (self.terms_eq(*x, b, 0)? && self.terms_eq(*y, a, 0)?));
                }
            }
            Ok(false)
        }

        fn exec_contradict(&self, step: usize, r: &mut TapeReader<'_>) -> Result<(), ArithError> {
            let a_id = r.read_u32()?;
            let b_id = r.read_u32()?;
            let fa = self.get_fact(step, a_id)?;
            let fb = self.get_fact(step, b_id)?;

            if matches!(fa, Fact::LinIneq(i) if i.terms.is_empty() && i.constant > 0)
                || matches!(fb, Fact::LinIneq(i) if i.terms.is_empty() && i.constant > 0)
            {
                return Ok(());
            }

            let (Fact::Prop(pa), Fact::Prop(pb)) = (fa, fb) else {
                return Err(ArithError::InvalidContradiction { step, a_id, b_id });
            };

            if self.eval_const_prop(*pa, 0)? == Some(false)
                || self.eval_const_prop(*pb, 0)? == Some(false)
            {
                return Ok(());
            }

            if let Prop::Not(inner) = self.get_prop(*pa)? {
                if self.props_eq(*inner, *pb, 0)? {
                    return Ok(());
                }
            }
            if let Prop::Not(inner) = self.get_prop(*pb)? {
                if self.props_eq(*inner, *pa, 0)? {
                    return Ok(());
                }
            }

            if let (Some((op1, x1, y1)), Some((op2, x2, y2))) =
                (self.as_effective_cmp(*pa), self.as_effective_cmp(*pb))
            {
                if self.terms_eq(x1, x2, 0)?
                    && self.terms_eq(y1, y2, 0)?
                    && cmps_contradict(op1, op2)
                {
                    return Ok(());
                }
                if self.terms_eq(x1, y2, 0)?
                    && self.terms_eq(y1, x2, 0)?
                    && cmps_contradict(op1, flip_cmp(op2))
                {
                    return Ok(());
                }
                if op1 == CmpOp::Eq && op2 == CmpOp::Eq {
                    if let (Some((v1, c1)), Some((v2, c2))) =
                        (self.as_var_eq_const(x1, y1), self.as_var_eq_const(x2, y2))
                    {
                        if c1 != c2 && self.terms_eq(v1, v2, 0)? {
                            return Ok(());
                        }
                    }
                }
            }

            Err(ArithError::InvalidContradiction { step, a_id, b_id })
        }

        fn as_effective_cmp(&self, pid: PropId) -> Option<(CmpOp, TermId, TermId)> {
            match self.props.get(pid.0 as usize)? {
                Prop::Cmp(op, a, b) => Some((*op, *a, *b)),
                Prop::Not(inner) => match self.props.get(inner.0 as usize)? {
                    Prop::Cmp(op, a, b) => Some((negate_cmp(*op), *a, *b)),
                    _ => None,
                },
                _ => None,
            }
        }

        fn as_var_eq_const(&self, a: TermId, b: TermId) -> Option<(TermId, u64)> {
            if let Some(c) = self.const_u64(b) {
                Some((a, c))
            } else if let Some(c) = self.const_u64(a) {
                Some((b, c))
            } else {
                None
            }
        }

        fn eval_const_prop(&self, pid: PropId, depth: u16) -> Result<Option<bool>, ArithError> {
            if depth > self.limits.max_ast_depth {
                return Err(ArithError::AstDepthExceeded);
            }
            let d = depth + 1;
            Ok(match self.get_prop(pid)? {
                Prop::True => Some(true),
                Prop::False => Some(false),
                Prop::Not(p) => self.eval_const_prop(*p, d)?.map(|b| !b),
                Prop::Cmp(op, a, b) => match (self.const_u64(*a), self.const_u64(*b)) {
                    (Some(ca), Some(cb)) => Some(match op {
                        CmpOp::Eq => ca == cb,
                        CmpOp::Ne => ca != cb,
                        CmpOp::Lt => ca < cb,
                        CmpOp::Le => ca <= cb,
                        CmpOp::Gt => ca > cb,
                        CmpOp::Ge => ca >= cb,
                    }),
                    _ => None,
                },
                Prop::NoAddOverflow(a, b) => match (self.const_u64(*a), self.const_u64(*b)) {
                    (Some(ca), Some(cb)) => Some(ca.checked_add(cb).is_some()),
                    _ => None,
                },
                Prop::NoSubUnderflow(a, b) => match (self.const_u64(*a), self.const_u64(*b)) {
                    (Some(ca), Some(cb)) => Some(ca >= cb),
                    _ => None,
                },
                Prop::NoMulOverflow(a, b) => match (self.const_u64(*a), self.const_u64(*b)) {
                    (Some(ca), Some(cb)) => Some(ca.checked_mul(cb).is_some()),
                    _ => None,
                },
                Prop::InShiftRange(s) => self.const_u64(*s).map(|cs| cs < 64),
                Prop::And(a, b) => {
                    match (self.eval_const_prop(*a, d)?, self.eval_const_prop(*b, d)?) {
                        (Some(false), _) | (_, Some(false)) => Some(false),
                        (Some(true), Some(true)) => Some(true),
                        _ => None,
                    }
                }
                Prop::Or(a, b) => {
                    match (self.eval_const_prop(*a, d)?, self.eval_const_prop(*b, d)?) {
                        (Some(true), _) | (_, Some(true)) => Some(true),
                        (Some(false), Some(false)) => Some(false),
                        _ => None,
                    }
                }
                Prop::Implies(a, b) => {
                    match (self.eval_const_prop(*a, d)?, self.eval_const_prop(*b, d)?) {
                        (Some(false), _) | (_, Some(true)) => Some(true),
                        (Some(true), Some(false)) => Some(false),
                        _ => None,
                    }
                }
            })
        }

        fn exec_unpack(&mut self, step: usize, r: &mut TapeReader<'_>) -> Result<(), ArithError> {
            let fid = r.read_u32()?;
            let which = r.read_u8()?;
            let bad = || ArithError::InvalidUnpack {
                step,
                fact_id: fid,
                which,
            };
            if which > 1 {
                return Err(bad());
            }
            let Fact::Prop(pid) = *self.get_fact(step, fid)? else {
                return Err(bad());
            };
            let prop = *self.get_prop(pid)?;
            match prop {
                Prop::And(a, b) => self.push_fact(Fact::Prop(if which == 0 { a } else { b })),
                Prop::Cmp(CmpOp::Eq, a, b) => {
                    let ineq = if which == 0 {
                        self.lin_diff(step, a, b, 0)?
                    } else {
                        self.lin_diff(step, b, a, 0)?
                    };
                    self.push_fact(Fact::LinIneq(ineq))
                }
                Prop::Not(inner) => {
                    let inner_prop = *self.get_prop(inner)?;
                    match inner_prop {
                        Prop::Not(a) if which == 0 => self.push_fact(Fact::Prop(a)),
                        Prop::Or(a, b) => {
                            let target = if which == 0 { a } else { b };
                            let neg = self.push_prop(Prop::Not(target))?;
                            self.push_fact(Fact::Prop(neg))
                        }
                        Prop::Implies(a, b) => {
                            let out = if which == 0 {
                                a
                            } else {
                                self.push_prop(Prop::Not(b))?
                            };
                            self.push_fact(Fact::Prop(out))
                        }
                        Prop::Cmp(CmpOp::Ne, a, b) => {
                            let ineq = if which == 0 {
                                self.lin_diff(step, a, b, 0)?
                            } else {
                                self.lin_diff(step, b, a, 0)?
                            };
                            self.push_fact(Fact::LinIneq(ineq))
                        }
                        _ => Err(bad()),
                    }
                }
                _ => Err(bad()),
            }
        }

        fn exec_ite_axiom(&mut self, step: usize, r: &mut TapeReader<'_>) -> Result<(), ArithError> {
            let tid = TermId(r.read_u32()?);
            let Term::Ite(c, t, e) = *self.get_term(step, tid)? else {
                return Err(ArithError::NotAnIteTerm {
                    step,
                    term_id: tid.0,
                });
            };
            let eq_t = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, t))?;
            let left = self.push_prop(Prop::And(c, eq_t))?;
            let not_c = self.push_prop(Prop::Not(c))?;
            let eq_e = self.push_prop(Prop::Cmp(CmpOp::Eq, tid, e))?;
            let right = self.push_prop(Prop::And(not_c, eq_e))?;
            let disj = self.push_prop(Prop::Or(left, right))?;
            self.push_fact(Fact::Prop(disj))
        }

        fn terms_eq(&self, a: TermId, b: TermId, depth: u16) -> Result<bool, ArithError> {
            if a == b {
                return Ok(true);
            }
            if depth > self.limits.max_ast_depth {
                return Err(ArithError::AstDepthExceeded);
            }
            let d = depth + 1;
            let ta = self.get_term(0, a)?;
            let tb = self.get_term(0, b)?;
            Ok(match (ta, tb) {
                (Term::Const(x), Term::Const(y)) => x == y,
                (Term::Sym(x), Term::Sym(y)) => x == y,
                (Term::Add(a1, a2), Term::Add(b1, b2))
                | (Term::Sub(a1, a2), Term::Sub(b1, b2))
                | (Term::Mul(a1, a2), Term::Mul(b1, b2))
                | (Term::Div(a1, a2), Term::Div(b1, b2))
                | (Term::Rem(a1, a2), Term::Rem(b1, b2))
                | (Term::BitAnd(a1, a2), Term::BitAnd(b1, b2))
                | (Term::BitOr(a1, a2), Term::BitOr(b1, b2))
                | (Term::BitXor(a1, a2), Term::BitXor(b1, b2))
                | (Term::Shl(a1, a2), Term::Shl(b1, b2))
                | (Term::Shr(a1, a2), Term::Shr(b1, b2))
                | (Term::AddU32(a1, a2), Term::AddU32(b1, b2))
                | (Term::RolU32(a1, a2), Term::RolU32(b1, b2)) => {
                    self.terms_eq(*a1, *b1, d)? && self.terms_eq(*a2, *b2, d)?
                }
                (Term::Ite(c1, t1, e1), Term::Ite(c2, t2, e2)) => {
                    self.props_eq(*c1, *c2, d)?
                        && self.terms_eq(*t1, *t2, d)?
                        && self.terms_eq(*e1, *e2, d)?
                }
                _ => false,
            })
        }

        fn props_eq(&self, a: PropId, b: PropId, depth: u16) -> Result<bool, ArithError> {
            if a == b {
                return Ok(true);
            }
            if depth > self.limits.max_ast_depth {
                return Err(ArithError::AstDepthExceeded);
            }
            let d = depth + 1;
            let pa = self.get_prop(a)?;
            let pb = self.get_prop(b)?;
            Ok(match (pa, pb) {
                (Prop::True, Prop::True) | (Prop::False, Prop::False) => true,
                (Prop::Cmp(o1, a1, a2), Prop::Cmp(o2, b1, b2)) => {
                    o1 == o2 && self.terms_eq(*a1, *b1, d)? && self.terms_eq(*a2, *b2, d)?
                }
                (Prop::NoAddOverflow(a1, a2), Prop::NoAddOverflow(b1, b2))
                | (Prop::NoSubUnderflow(a1, a2), Prop::NoSubUnderflow(b1, b2))
                | (Prop::NoMulOverflow(a1, a2), Prop::NoMulOverflow(b1, b2)) => {
                    self.terms_eq(*a1, *b1, d)? && self.terms_eq(*a2, *b2, d)?
                }
                (Prop::InShiftRange(s1), Prop::InShiftRange(s2)) => self.terms_eq(*s1, *s2, d)?,
                (Prop::Not(p1), Prop::Not(p2)) => self.props_eq(*p1, *p2, d)?,
                (Prop::And(a1, a2), Prop::And(b1, b2))
                | (Prop::Or(a1, a2), Prop::Or(b1, b2))
                | (Prop::Implies(a1, a2), Prop::Implies(b1, b2)) => {
                    self.props_eq(*a1, *b1, d)? && self.props_eq(*a2, *b2, d)?
                }
                _ => false,
            })
        }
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

    #[inline]
    fn flip_cmp(op: CmpOp) -> CmpOp {
        match op {
            CmpOp::Eq => CmpOp::Eq,
            CmpOp::Ne => CmpOp::Ne,
            CmpOp::Lt => CmpOp::Gt,
            CmpOp::Le => CmpOp::Ge,
            CmpOp::Gt => CmpOp::Lt,
            CmpOp::Ge => CmpOp::Le,
        }
    }

    #[inline]
    fn cmps_contradict(a: CmpOp, b: CmpOp) -> bool {
        matches!(
            (a, b),
            (CmpOp::Eq, CmpOp::Ne | CmpOp::Lt | CmpOp::Gt)
                | (CmpOp::Ne, CmpOp::Eq)
                | (CmpOp::Lt, CmpOp::Eq | CmpOp::Gt | CmpOp::Ge)
                | (CmpOp::Le, CmpOp::Gt)
                | (CmpOp::Gt, CmpOp::Eq | CmpOp::Lt | CmpOp::Le)
                | (CmpOp::Ge, CmpOp::Lt)
        )
    }

    struct TapeReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> TapeReader<'a> {
        #[inline]
        fn new(data: &'a [u8]) -> Self {
            Self { data, pos: 0 }
        }
        #[inline]
        fn is_eof(&self) -> bool {
            self.pos >= self.data.len()
        }
        #[inline]
        fn remaining(&self) -> usize {
            self.data.len().saturating_sub(self.pos)
        }
        #[inline]
        fn read_u8(&mut self) -> Result<u8, ArithError> {
            let b = *self.data.get(self.pos).ok_or(ArithError::UnexpectedEof)?;
            self.pos += 1;
            Ok(b)
        }
        #[inline]
        fn read_u16(&mut self) -> Result<u16, ArithError> {
            let s = self.read_slice(2)?;
            Ok(u16::from_le_bytes([s[0], s[1]]))
        }
        #[inline]
        fn read_u32(&mut self) -> Result<u32, ArithError> {
            let s = self.read_slice(4)?;
            Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
        }
        #[inline]
        fn read_u64(&mut self) -> Result<u64, ArithError> {
            let s = self.read_slice(8)?;
            Ok(u64::from_le_bytes([
                s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7],
            ]))
        }
        #[inline]
        fn read_slice(&mut self, len: usize) -> Result<&'a [u8], ArithError> {
            let end = self.pos.checked_add(len).ok_or(ArithError::UnexpectedEof)?;
            if end > self.data.len() {
                return Err(ArithError::UnexpectedEof);
            }
            let s = &self.data[self.pos..end];
            self.pos = end;
            Ok(s)
        }
    }
}

// ===========================================================================
// Module 2: `0x02 BvLrat` (CaDiCaL-Compatible Binary LRAT RUP Verifier)
// ===========================================================================

pub mod lrat {
    use std::fmt;

    use kres_bitblast::{blast_refutation, BlastError, BlastLimits, CnfFormula, ObligationVc};

    const TAG_ADD: u8 = b'a';
    const TAG_DEL: u8 = b'd';
    const SLOT_ABSENT: u32 = u32::MAX;

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct LratLimits {
        pub max_steps: usize,
        pub max_clause_id: usize,
        pub max_active_clauses: usize,
        pub max_pool_lits: usize,
        pub max_clause_len: usize,
        pub max_hints: usize,
    }

    impl Default for LratLimits {
        fn default() -> Self {
            Self {
                max_steps: 250_000,
                max_clause_id: 500_000,
                max_active_clauses: 250_000,
                max_pool_lits: 2_000_000,
                max_clause_len: 4_096,
                max_hints: 8_192,
            }
        }
    }

    #[derive(Clone, Copy, PartialEq, Eq, Debug)]
    pub struct LratStats {
        pub add_steps: usize,
        pub del_steps: usize,
        pub empty_clause_id: u64,
        pub peak_active_clauses: usize,
    }

    #[derive(Clone, PartialEq, Eq, Debug)]
    pub enum LratError {
        BitBlast(BlastError),
        UnexpectedEof,
        UnknownRecordTag { offset: usize, tag: u8 },
        Leb128Overflow { offset: usize },
        InvalidSignedZero { offset: usize },
        InvalidClauseId { step: usize, id: i64 },
        ClauseIdLimitExceeded { step: usize, id: u64 },
        DuplicateClauseId { step: usize, id: u64 },
        MissingClause { step: usize, id: u64 },
        LiteralOutOfRange { step: usize, lit: i32, max_var: u32 },
        UnsupportedRatHint { step: usize, hint: i64 },
        HintNotUnit { step: usize, clause_id: u64, hint_id: u64 },
        NoConflictDerived { step: usize, clause_id: u64 },
        EmptyClauseNotDerived,
        StepLimitExceeded,
        ActiveClauseLimitExceeded,
        PoolLimitExceeded,
        ClauseLenLimitExceeded { step: usize },
        HintLimitExceeded { step: usize },
        TrailingBytesAfterEmptyClause { remaining: usize },
    }

    impl fmt::Display for LratError {
        fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
            write!(f, "{self:?}")
        }
    }

    impl std::error::Error for LratError {}

    pub fn verify_bv_lrat_obligation(
        oblig: &ObligationVc,
        lrat_bytes: &[u8],
        blast_limits: BlastLimits,
        lrat_limits: LratLimits,
    ) -> Result<LratStats, LratError> {
        let cnf = blast_refutation(oblig, blast_limits).map_err(LratError::BitBlast)?;
        verify_binary_lrat(&cnf, lrat_bytes, lrat_limits)
    }

    pub fn verify_binary_lrat(
        cnf: &CnfFormula,
        lrat_bytes: &[u8],
        limits: LratLimits,
    ) -> Result<LratStats, LratError> {
        let mut db = ClauseDb::from_cnf(cnf, limits)?;
        let mut assign = vec![0i8; (cnf.num_vars as usize) + 1];
        let mut trail: Vec<usize> = Vec::with_capacity(256);
        let mut lits_buf: Vec<i32> = Vec::with_capacity(64);
        let mut hints_buf: Vec<u64> = Vec::with_capacity(64);

        let mut reader = BinReader::new(lrat_bytes);
        let mut step: usize = 0;
        let mut add_steps: usize = 0;
        let mut del_steps: usize = 0;

        while !reader.is_eof() {
            step += 1;
            if step > limits.max_steps {
                return Err(LratError::StepLimitExceeded);
            }

            let tag_offset = reader.pos;
            let tag = reader.read_byte()?;
            match tag {
                TAG_ADD => {
                    add_steps += 1;
                    let raw_id = reader.read_signed_id()?;
                    if raw_id <= 0 {
                        return Err(LratError::InvalidClauseId { step, id: raw_id });
                    }
                    let clause_id = raw_id as u64;
                    if clause_id as usize > limits.max_clause_id {
                        return Err(LratError::ClauseIdLimitExceeded { step, id: clause_id });
                    }
                    if db.is_active(clause_id) {
                        return Err(LratError::DuplicateClauseId { step, id: clause_id });
                    }

                    lits_buf.clear();
                    loop {
                        let lit = reader.read_signed_lit()?;
                        if lit == 0 {
                            break;
                        }
                        let var = lit.unsigned_abs();
                        if var == 0 || var > cnf.num_vars {
                            return Err(LratError::LiteralOutOfRange {
                                step,
                                lit,
                                max_var: cnf.num_vars,
                            });
                        }
                        if lits_buf.len() >= limits.max_clause_len {
                            return Err(LratError::ClauseLenLimitExceeded { step });
                        }
                        lits_buf.push(lit);
                    }

                    hints_buf.clear();
                    loop {
                        let hint = reader.read_signed_id()?;
                        if hint == 0 {
                            break;
                        }
                        if hint < 0 {
                            return Err(LratError::UnsupportedRatHint { step, hint });
                        }
                        if hints_buf.len() >= limits.max_hints {
                            return Err(LratError::HintLimitExceeded { step });
                        }
                        hints_buf.push(hint as u64);
                    }

                    check_rup_step(
                        step,
                        clause_id,
                        &db,
                        &mut assign,
                        &mut trail,
                        &lits_buf,
                        &hints_buf,
                    )?;

                    if lits_buf.is_empty() {
                        let remaining = reader.remaining();
                        if remaining != 0 {
                            return Err(LratError::TrailingBytesAfterEmptyClause { remaining });
                        }
                        return Ok(LratStats {
                            add_steps,
                            del_steps,
                            empty_clause_id: clause_id,
                            peak_active_clauses: db.peak_active,
                        });
                    }

                    db.insert(step, clause_id, &lits_buf, limits)?;
                }
                TAG_DEL => {
                    del_steps += 1;
                    loop {
                        let raw_id = reader.read_signed_id()?;
                        if raw_id == 0 {
                            break;
                        }
                        if raw_id < 0 {
                            return Err(LratError::InvalidClauseId { step, id: raw_id });
                        }
                        let del_id = raw_id as u64;
                        if !db.delete(del_id) {
                            return Err(LratError::MissingClause { step, id: del_id });
                        }
                    }
                }
                other => {
                    return Err(LratError::UnknownRecordTag {
                        offset: tag_offset,
                        tag: other,
                    });
                }
            }
        }

        Err(LratError::EmptyClauseNotDerived)
    }

    #[inline]
    fn eval_lit(assign: &[i8], lit: i32) -> i8 {
        let v = assign[lit.unsigned_abs() as usize];
        if lit > 0 { v } else { -v }
    }

    #[inline]
    fn assign_lit(assign: &mut [i8], trail: &mut Vec<usize>, lit: i32) -> bool {
        let var = lit.unsigned_abs() as usize;
        let want: i8 = if lit > 0 { 1 } else { -1 };
        let cur = assign[var];
        if cur == 0 {
            assign[var] = want;
            trail.push(var);
            false
        } else {
            cur != want
        }
    }

    #[inline]
    fn undo_trail(assign: &mut [i8], trail: &mut Vec<usize>) {
        for &var in trail.iter() {
            assign[var] = 0;
        }
        trail.clear();
    }

    fn check_rup_step(
        step: usize,
        clause_id: u64,
        db: &ClauseDb,
        assign: &mut [i8],
        trail: &mut Vec<usize>,
        new_lits: &[i32],
        hints: &[u64],
    ) -> Result<(), LratError> {
        trail.clear();
        let mut conflict = false;

        for &lit in new_lits {
            if assign_lit(assign, trail, -lit) {
                conflict = true;
                break;
            }
        }

        if !conflict {
            for &hint_id in hints {
                let Some(clause) = db.get(hint_id) else {
                    undo_trail(assign, trail);
                    return Err(LratError::MissingClause { step, id: hint_id });
                };

                let mut satisfied = false;
                let mut unassigned_count: u32 = 0;
                let mut unit_lit: i32 = 0;

                for &lit in clause {
                    match eval_lit(assign, lit) {
                        1 => {
                            satisfied = true;
                            break;
                        }
                        0 => {
                            unassigned_count += 1;
                            unit_lit = lit;
                            if unassigned_count > 1 {
                                undo_trail(assign, trail);
                                return Err(LratError::HintNotUnit {
                                    step,
                                    clause_id,
                                    hint_id,
                                });
                            }
                        }
                        _ => {}
                    }
                }

                if satisfied {
                    continue;
                }
                if unassigned_count == 0 {
                    conflict = true;
                    break;
                }
                if assign_lit(assign, trail, unit_lit) {
                    conflict = true;
                    break;
                }
            }
        }

        undo_trail(assign, trail);
        if conflict {
            Ok(())
        } else {
            Err(LratError::NoConflictDerived { step, clause_id })
        }
    }

    #[derive(Clone, Copy, Debug)]
    struct ClauseSlot {
        start: u32,
        len: u32,
    }

    impl ClauseSlot {
        const EMPTY: Self = Self {
            start: SLOT_ABSENT,
            len: 0,
        };
        #[inline]
        fn is_active(self) -> bool {
            self.start != SLOT_ABSENT
        }
    }

    struct ClauseDb {
        lit_pool: Vec<i32>,
        slots: Vec<ClauseSlot>,
        active_count: usize,
        peak_active: usize,
    }

    impl ClauseDb {
        fn from_cnf(cnf: &CnfFormula, limits: LratLimits) -> Result<Self, LratError> {
            let orig_count = cnf.clauses.len();
            if orig_count > limits.max_clause_id {
                return Err(LratError::ClauseIdLimitExceeded {
                    step: 0,
                    id: orig_count as u64,
                });
            }
            if orig_count > limits.max_active_clauses {
                return Err(LratError::ActiveClauseLimitExceeded);
            }
            let total_orig_lits: usize = cnf.clauses.iter().map(Vec::len).sum();
            if total_orig_lits > limits.max_pool_lits {
                return Err(LratError::PoolLimitExceeded);
            }

            let mut lit_pool = Vec::with_capacity(total_orig_lits.saturating_mul(2));
            let mut slots = Vec::with_capacity(orig_count + 1);
            slots.push(ClauseSlot::EMPTY);

            for clause in &cnf.clauses {
                let start = lit_pool.len() as u32;
                for &lit in clause {
                    let var = lit.unsigned_abs();
                    if var == 0 || var > cnf.num_vars {
                        return Err(LratError::LiteralOutOfRange {
                            step: 0,
                            lit,
                            max_var: cnf.num_vars,
                        });
                    }
                    lit_pool.push(lit);
                }
                slots.push(ClauseSlot {
                    start,
                    len: clause.len() as u32,
                });
            }

            Ok(Self {
                lit_pool,
                slots,
                active_count: orig_count,
                peak_active: orig_count,
            })
        }

        #[inline]
        fn is_active(&self, id: u64) -> bool {
            self.slots.get(id as usize).is_some_and(|s| s.is_active())
        }

        #[inline]
        fn get(&self, id: u64) -> Option<&[i32]> {
            let slot = *self.slots.get(id as usize)?;
            if !slot.is_active() {
                return None;
            }
            let start = slot.start as usize;
            Some(&self.lit_pool[start..start + slot.len as usize])
        }

        fn insert(
            &mut self,
            step: usize,
            id: u64,
            lits: &[i32],
            limits: LratLimits,
        ) -> Result<(), LratError> {
            let idx = id as usize;
            if idx > limits.max_clause_id {
                return Err(LratError::ClauseIdLimitExceeded { step, id });
            }
            if self.active_count >= limits.max_active_clauses {
                return Err(LratError::ActiveClauseLimitExceeded);
            }
            if self.lit_pool.len().saturating_add(lits.len()) > limits.max_pool_lits {
                return Err(LratError::PoolLimitExceeded);
            }
            if idx >= self.slots.len() {
                self.slots.resize(idx + 1, ClauseSlot::EMPTY);
            }
            if self.slots[idx].is_active() {
                return Err(LratError::DuplicateClauseId { step, id });
            }
            let start = self.lit_pool.len() as u32;
            self.lit_pool.extend_from_slice(lits);
            self.slots[idx] = ClauseSlot {
                start,
                len: lits.len() as u32,
            };
            self.active_count += 1;
            if self.active_count > self.peak_active {
                self.peak_active = self.active_count;
            }
            Ok(())
        }

        #[inline]
        fn delete(&mut self, id: u64) -> bool {
            let Some(slot) = self.slots.get_mut(id as usize) else {
                return false;
            };
            if !slot.is_active() {
                return false;
            }
            *slot = ClauseSlot::EMPTY;
            self.active_count -= 1;
            true
        }
    }

    struct BinReader<'a> {
        data: &'a [u8],
        pos: usize,
    }

    impl<'a> BinReader<'a> {
        #[inline]
        fn new(data: &'a [u8]) -> Self {
            Self { data, pos: 0 }
        }
        #[inline]
        fn is_eof(&self) -> bool {
            self.pos >= self.data.len()
        }
        #[inline]
        fn remaining(&self) -> usize {
            self.data.len().saturating_sub(self.pos)
        }
        #[inline]
        fn read_byte(&mut self) -> Result<u8, LratError> {
            let b = *self.data.get(self.pos).ok_or(LratError::UnexpectedEof)?;
            self.pos += 1;
            Ok(b)
        }
        fn read_uleb128(&mut self) -> Result<(u64, usize), LratError> {
            let start = self.pos;
            let mut acc: u64 = 0;
            let mut shift: u32 = 0;
            loop {
                let b = self.read_byte()?;
                let low = (b & 0x7F) as u64;
                if shift >= 64 || (shift == 63 && low > 1) {
                    return Err(LratError::Leb128Overflow { offset: start });
                }
                acc |= low << shift;
                if (b & 0x80) == 0 {
                    return Ok((acc, start));
                }
                shift += 7;
            }
        }
        fn read_signed_id(&mut self) -> Result<i64, LratError> {
            let (raw, offset) = self.read_uleb128()?;
            if raw == 0 {
                return Ok(0);
            }
            let mag = raw >> 1;
            if mag == 0 {
                return Err(LratError::InvalidSignedZero { offset });
            }
            let mag_i64 = i64::try_from(mag).map_err(|_| LratError::Leb128Overflow { offset })?;
            Ok(if (raw & 1) != 0 { -mag_i64 } else { mag_i64 })
        }
        fn read_signed_lit(&mut self) -> Result<i32, LratError> {
            let (raw, offset) = self.read_uleb128()?;
            if raw == 0 {
                return Ok(0);
            }
            let mag = raw >> 1;
            if mag == 0 {
                return Err(LratError::InvalidSignedZero { offset });
            }
            let mag_i32 = i32::try_from(mag).map_err(|_| LratError::Leb128Overflow { offset })?;
            Ok(if (raw & 1) != 0 { -mag_i32 } else { mag_i32 })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kres_bitblast::{Prop, Term, TermId};

    #[test]
    fn test_trivial_const_shift_and_unknown_kind() {
        let oblig = ObligationVc {
            sym_count: 0,
            terms: vec![Term::Const(1)],
            props: vec![Prop::True, Prop::False, Prop::InShiftRange(TermId(0))],
            premise: PropId::TRUE,
            goal: PropId(2),
        };
        assert_eq!(verify_obligation(&oblig, 0x00, &[]), Ok(()));
        assert_eq!(
            verify_obligation(&oblig, 0x00, &[1]),
            Err(VerifyError::NonEmptyTrivialPayload { bytes: 1 })
        );
        assert_eq!(
            verify_obligation(&oblig, 0x99, &[]),
            Err(VerifyError::UnknownProofKind(0x99))
        );
    }
}
