//! Path-conditioned SSA VC-Gen for Kres ring 0 functions, aligned 1-for-1 with
//! `kres-bitblast` trap predicates and `proof_codec::build_fn_vc_bundle`.
//!
//! Includes:
//! - Expression lowering with U32 lane overflow & shift-32 checks (`L26032–26242`)
//! - `VcBuilder::prop` idempotent dedup & constant `Cmp` folding
//! - Data-parallel kernel contracts (`par-fold` / `par-scan`)
//! - Full `ring 0` statement, `match`, `looping` (unroll <= 16 & Floyd-Hoare
//!   invariant induction), and modular callee-contract VC-Gen (`L27253–28649`).

use std::collections::{BTreeMap, BTreeSet};

use kres_bitblast::{CmpOp, ObligationVc, Prop, PropId, SsaId, Term, TermId};

use crate::proof_codec::{build_fn_vc_bundle, CodecError, FnVcBundle, ObligKind};

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct VarId(pub u32);

impl VarId {
    pub const FUEL: VarId = VarId(u32::MAX - 1);
    pub const LOOP_ITER: VarId = VarId(u32::MAX);
}

pub type VcEnv = BTreeMap<VarId, TermId>;

#[derive(Clone, Debug)]
pub struct RawObligation {
    pub kind: ObligKind,
    pub line: u32,
    pub premise: PropId,
    pub goal: PropId,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    AddU32,
    RolU32,
    Cmp(CmpOp),
    And,
    Or,
}

#[derive(Clone, Debug)]
pub enum Ring0Expr {
    Const(u64),
    Var(VarId),
    Bin {
        line: u32,
        op: BinOp,
        lhs: Box<Ring0Expr>,
        rhs: Box<Ring0Expr>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LaneWidth {
    U32,
    U64,
}

impl LaneWidth {
    #[inline]
    pub fn max_val(self) -> u64 {
        match self {
            Self::U32 => u32::MAX as u64,
            Self::U64 => u64::MAX,
        }
    }
}

pub struct VcBuilder {
    pub terms: Vec<Term>,
    pub props: Vec<Prop>,
    pub obligations: Vec<RawObligation>,
    pub no_trap: bool,
    pub has_fuel: bool,
    pub lane_width: LaneWidth,
    next_ssa: u32,
    loop_stack: Vec<Vec<(PropId, VcEnv)>>,
}

impl VcBuilder {
    pub fn new(no_trap: bool, has_fuel: bool) -> Self {
        Self {
            terms: Vec::new(),
            props: vec![Prop::True, Prop::False],
            obligations: Vec::new(),
            no_trap,
            has_fuel,
            lane_width: LaneWidth::U64,
            next_ssa: 0,
            loop_stack: Vec::new(),
        }
    }

    pub fn fresh_sym(&mut self) -> TermId {
        let id = SsaId(self.next_ssa);
        self.next_ssa += 1;
        self.term(Term::Sym(id))
    }

    pub fn term(&mut self, t: Term) -> TermId {
        let id = TermId(self.terms.len() as u32);
        self.terms.push(t);
        id
    }

    fn const_u64(&self, id: TermId) -> Option<u64> {
        match self.terms.get(id.0 as usize)? {
            Term::Const(c) => Some(*c),
            _ => None,
        }
    }

    /// Smart proposition constructor that folds constant trap checks, constant
    /// comparisons, idempotent conjunctions/disjunctions, and dead paths immediately
    /// so trivial guards (e.g. `>> 1`) never bloat `.kvc` or `.kproof`.
    pub fn prop(&mut self, p: Prop) -> PropId {
        match p {
            Prop::True => PropId::TRUE,
            Prop::False => PropId::FALSE,
            Prop::Not(PropId::TRUE) => PropId::FALSE,
            Prop::Not(PropId::FALSE) => PropId::TRUE,
            Prop::And(PropId::FALSE, _) | Prop::And(_, PropId::FALSE) => PropId::FALSE,
            Prop::And(PropId::TRUE, x) | Prop::And(x, PropId::TRUE) => x,
            Prop::And(x, y) if x == y => x,
            Prop::Or(PropId::TRUE, _) | Prop::Or(_, PropId::TRUE) => PropId::TRUE,
            Prop::Or(PropId::FALSE, x) | Prop::Or(x, PropId::FALSE) => x,
            Prop::Or(x, y) if x == y => x,
            Prop::Implies(PropId::FALSE, _) | Prop::Implies(_, PropId::TRUE) => PropId::TRUE,
            Prop::Implies(PropId::TRUE, x) => x,
            Prop::NoAddOverflow(a, b) if self.const_u64(a).zip(self.const_u64(b)).is_some() => {
                let (ca, cb) = (self.const_u64(a).unwrap(), self.const_u64(b).unwrap());
                if ca.checked_add(cb).is_some() {
                    PropId::TRUE
                } else {
                    PropId::FALSE
                }
            }
            Prop::NoSubUnderflow(a, b) if self.const_u64(a).zip(self.const_u64(b)).is_some() => {
                if self.const_u64(a).unwrap() >= self.const_u64(b).unwrap() {
                    PropId::TRUE
                } else {
                    PropId::FALSE
                }
            }
            Prop::NoMulOverflow(a, b) if self.const_u64(a).zip(self.const_u64(b)).is_some() => {
                let (ca, cb) = (self.const_u64(a).unwrap(), self.const_u64(b).unwrap());
                if ca.checked_mul(cb).is_some() {
                    PropId::TRUE
                } else {
                    PropId::FALSE
                }
            }
            Prop::InShiftRange(s) if self.const_u64(s).is_some() => {
                if self.const_u64(s).unwrap() < 64 {
                    PropId::TRUE
                } else {
                    PropId::FALSE
                }
            }
            Prop::Cmp(op, a, b) if self.const_u64(a).zip(self.const_u64(b)).is_some() => {
                let (ca, cb) = (self.const_u64(a).unwrap(), self.const_u64(b).unwrap());
                let holds = match op {
                    CmpOp::Eq => ca == cb,
                    CmpOp::Ne => ca != cb,
                    CmpOp::Lt => ca < cb,
                    CmpOp::Le => ca <= cb,
                    CmpOp::Gt => ca > cb,
                    CmpOp::Ge => ca >= cb,
                };
                if holds {
                    PropId::TRUE
                } else {
                    PropId::FALSE
                }
            }
            other => {
                let id = PropId(self.props.len() as u32);
                self.props.push(other);
                id
            }
        }
    }

    pub fn and(&mut self, a: PropId, b: PropId) -> PropId {
        self.prop(Prop::And(a, b))
    }
    pub fn or(&mut self, a: PropId, b: PropId) -> PropId {
        self.prop(Prop::Or(a, b))
    }
    pub fn not(&mut self, a: PropId) -> PropId {
        self.prop(Prop::Not(a))
    }
    pub fn cmp(&mut self, op: CmpOp, a: TermId, b: TermId) -> PropId {
        self.prop(Prop::Cmp(op, a, b))
    }

    pub fn emit_oblig(&mut self, kind: ObligKind, line: u32, premise: PropId, goal: PropId) {
        if premise == PropId::FALSE || goal == PropId::TRUE {
            return;
        }
        self.obligations.push(RawObligation {
            kind,
            line,
            premise,
            goal,
        });
    }

    /// Lowers a pure `ring 0` expression with exact trap-101 overflow/underflow/shift
    /// predicates aligned with both `verify::arith` and `kres-bitblast`.
    /// When `self.lane_width == LaneWidth::U32`, checked `Add`/`Mul` also enforce 32-bit
    /// lane bounds, shifts check `s < 32`, and `Shl` truncates to 32 bits.
    pub fn lower_expr(&mut self, expr: &Ring0Expr, pc: PropId, env: &VcEnv) -> (TermId, PropId) {
        match expr {
            Ring0Expr::Const(c) => (self.term(Term::Const(*c)), pc),
            Ring0Expr::Var(v) => (env[v], pc),
            Ring0Expr::Bin { line, op, lhs, rhs } => {
                let (a, pc1) = self.lower_expr(lhs, pc, env);
                let (b, mut pc2) = self.lower_expr(rhs, pc1, env);

                match *op {
                    BinOp::Add => {
                        let guard64 = self.prop(Prop::NoAddOverflow(a, b));
                        let sum = self.term(Term::Add(a, b));
                        let guard = if self.lane_width == LaneWidth::U32 {
                            let max32 = self.term(Term::Const(u32::MAX as u64));
                            let in32 = self.cmp(CmpOp::Le, sum, max32);
                            self.and(guard64, in32)
                        } else {
                            guard64
                        };
                        if self.no_trap {
                            self.emit_oblig(ObligKind::TrapAddOverflow, *line, pc2, guard);
                        }
                        pc2 = self.and(pc2, guard);
                        (sum, pc2)
                    }
                    BinOp::Sub => {
                        let guard = self.prop(Prop::NoSubUnderflow(a, b));
                        if self.no_trap {
                            self.emit_oblig(ObligKind::TrapSubUnderflow, *line, pc2, guard);
                        }
                        pc2 = self.and(pc2, guard);
                        (self.term(Term::Sub(a, b)), pc2)
                    }
                    BinOp::Mul => {
                        let guard64 = self.prop(Prop::NoMulOverflow(a, b));
                        let prod = self.term(Term::Mul(a, b));
                        let guard = if self.lane_width == LaneWidth::U32 {
                            let max32 = self.term(Term::Const(u32::MAX as u64));
                            let in32 = self.cmp(CmpOp::Le, prod, max32);
                            self.and(guard64, in32)
                        } else {
                            guard64
                        };
                        if self.no_trap {
                            self.emit_oblig(ObligKind::TrapMulOverflow, *line, pc2, guard);
                        }
                        pc2 = self.and(pc2, guard);
                        (prod, pc2)
                    }
                    BinOp::Div | BinOp::Rem => {
                        let one = self.term(Term::Const(1));
                        let guard = self.cmp(CmpOp::Ge, b, one);
                        if self.no_trap {
                            self.emit_oblig(ObligKind::TrapDivByZero, *line, pc2, guard);
                        }
                        pc2 = self.and(pc2, guard);
                        let t = if *op == BinOp::Div {
                            Term::Div(a, b)
                        } else {
                            Term::Rem(a, b)
                        };
                        (self.term(t), pc2)
                    }
                    BinOp::Shl | BinOp::Shr => {
                        let guard = if self.lane_width == LaneWidth::U32 {
                            let c32 = self.term(Term::Const(32));
                            self.cmp(CmpOp::Lt, b, c32)
                        } else {
                            self.prop(Prop::InShiftRange(b))
                        };
                        if self.no_trap {
                            self.emit_oblig(ObligKind::TrapShiftRange, *line, pc2, guard);
                        }
                        pc2 = self.and(pc2, guard);
                        let raw = if *op == BinOp::Shl {
                            self.term(Term::Shl(a, b))
                        } else {
                            self.term(Term::Shr(a, b))
                        };
                        // 32-bit lane left shift truncates bits >= 32 (matches AVX2/NEON/WGSL).
                        let out = if *op == BinOp::Shl && self.lane_width == LaneWidth::U32 {
                            let mask32 = self.term(Term::Const(u32::MAX as u64));
                            self.term(Term::BitAnd(raw, mask32))
                        } else {
                            raw
                        };
                        (out, pc2)
                    }
                    // Wrapping ARX ops never trap 101.
                    BinOp::AddU32 => (self.term(Term::AddU32(a, b)), pc2),
                    BinOp::RolU32 => (self.term(Term::RolU32(a, b)), pc2),
                    BinOp::BitAnd => (self.term(Term::BitAnd(a, b)), pc2),
                    BinOp::BitOr => (self.term(Term::BitOr(a, b)), pc2),
                    BinOp::BitXor => (self.term(Term::BitXor(a, b)), pc2),
                    BinOp::Cmp(cop) => {
                        let p = self.cmp(cop, a, b);
                        let one = self.term(Term::Const(1));
                        let zero = self.term(Term::Const(0));
                        (self.term(Term::Ite(p, one, zero)), pc2)
                    }
                    BinOp::And => {
                        let zero = self.term(Term::Const(0));
                        let one = self.term(Term::Const(1));
                        let pa = self.cmp(CmpOp::Ne, a, zero);
                        let pb = self.cmp(CmpOp::Ne, b, zero);
                        let p = self.and(pa, pb);
                        (self.term(Term::Ite(p, one, zero)), pc2)
                    }
                    BinOp::Or => {
                        let zero = self.term(Term::Const(0));
                        let one = self.term(Term::Const(1));
                        let pa = self.cmp(CmpOp::Ne, a, zero);
                        let pb = self.cmp(CmpOp::Ne, b, zero);
                        let p = self.or(pa, pb);
                        (self.term(Term::Ite(p, one, zero)), pc2)
                    }
                }
            }
        }
    }

    /// Lowers a boolean contract expression (`requires`, `ensures`, `invariant`) directly
    /// to a `PropId` without introducing redundant `ite(..., 1, 0)` wrappers.
    pub fn lower_contract_prop(&mut self, expr: &Ring0Expr, env: &VcEnv) -> PropId {
        match expr {
            Ring0Expr::Bin {
                op: BinOp::Cmp(cop),
                lhs,
                rhs,
                ..
            } => {
                let (a, _) = self.lower_expr(lhs, PropId::TRUE, env);
                let (b, _) = self.lower_expr(rhs, PropId::TRUE, env);
                self.cmp(*cop, a, b)
            }
            Ring0Expr::Bin {
                op: BinOp::And,
                lhs,
                rhs,
                ..
            } => {
                let pa = self.lower_contract_prop(lhs, env);
                let pb = self.lower_contract_prop(rhs, env);
                self.and(pa, pb)
            }
            Ring0Expr::Bin {
                op: BinOp::Or,
                lhs,
                rhs,
                ..
            } => {
                let pa = self.lower_contract_prop(lhs, env);
                let pb = self.lower_contract_prop(rhs, env);
                self.or(pa, pb)
            }
            other => {
                let (val, _) = self.lower_expr(other, PropId::TRUE, env);
                let zero = self.term(Term::Const(0));
                self.cmp(CmpOp::Ne, val, zero)
            }
        }
    }

    /// Captures a `break` exit for the innermost `looping` block.
    pub fn lower_break(&mut self, pc: PropId, env: &VcEnv) -> (PropId, VcEnv) {
        if pc != PropId::FALSE {
            if let Some(frame) = self.loop_stack.last_mut() {
                frame.push((pc, env.clone()));
            }
        }
        (PropId::FALSE, env.clone())
    }

    /// Canonicalizes and hashes every emitted obligation into a `.kvc`-ready `FnVcBundle`.
    pub fn finish_bundle(
        &self,
        fn_name: impl Into<String>,
        max_depth: u16,
    ) -> Result<FnVcBundle, CodecError> {
        let materialized: Vec<(ObligKind, u32, ObligationVc)> = self
            .obligations
            .iter()
            .map(|ob| {
                (
                    ob.kind,
                    ob.line,
                    ObligationVc {
                        sym_count: self.next_ssa,
                        terms: self.terms.clone(),
                        props: self.props.clone(),
                        premise: ob.premise,
                        goal: ob.goal,
                    },
                )
            })
            .collect();

        let refs: Vec<(ObligKind, u32, &ObligationVc)> = materialized
            .iter()
            .map(|(k, line, vc)| (*k, *line, vc))
            .collect();

        build_fn_vc_bundle(fn_name, &refs, max_depth)
    }

    /// Helper: restricts a child branch environment to keys present in `outer`.
    pub fn restrict_env(child: &VcEnv, outer: &VcEnv) -> VcEnv {
        let keys: BTreeSet<VarId> = outer.keys().copied().collect();
        keys.into_iter().map(|k| (k, child[&k])).collect()
    }
}

// ---------------------------------------------------------------------------
// Data-Parallel Kernel Contracts (`par-fold` / `par-scan`)
// ---------------------------------------------------------------------------

/// Minimal statement IR for pure binary `ring 0` parallel kernels
/// (matching `set-val`, `add-u32`, `rol-u32`, `add-val`/`sub-val`, and `if`/`else`).
#[derive(Clone, Debug)]
pub enum KernelStmt {
    SetVal {
        dst: VarId,
        expr: Ring0Expr,
    },
    MutOp {
        line: u32,
        op: BinOp,
        target: VarId,
        rhs: Ring0Expr,
    },
    If {
        cond: Ring0Expr,
        then_body: Vec<KernelStmt>,
        else_body: Vec<KernelStmt>,
    },
}

/// Metadata + body for a binary `ring 0` kernel annotated for `par-fold` / `par-scan`.
#[derive(Clone, Debug)]
pub struct ParKernelSpec {
    pub name: String,
    pub decl_line: u32,
    pub width: LaneWidth,
    pub is_ring_0: bool,
    pub has_mut_param: bool,
    pub has_requires: bool,
    pub no_trap: bool,
    pub associative: bool,
    pub identity: Option<u64>,
    pub param_a: VarId,
    pub param_b: VarId,
    pub out_var: VarId,
    pub body: Vec<KernelStmt>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum KernelContractError {
    NotRing0,
    HasMutParam,
    DisallowedRequires,
    RequiresNoTrap,
    IdentityOutOfLaneRange { width: LaneWidth, init: u64 },
    MissingOutputBinding(VarId),
}

impl std::fmt::Display for KernelContractError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for KernelContractError {}

impl VcBuilder {
    /// Emits `Trap*`, optional `LaneRange` (`U32` closure), `Associative`, and
    /// two-sided `Identity` obligations for a `par-fold` / `par-scan` kernel.
    pub fn emit_par_kernel_obligations(
        &mut self,
        spec: &ParKernelSpec,
    ) -> Result<(), KernelContractError> {
        if !spec.is_ring_0 {
            return Err(KernelContractError::NotRing0);
        }
        if spec.has_mut_param {
            return Err(KernelContractError::HasMutParam);
        }
        if spec.has_requires {
            return Err(KernelContractError::DisallowedRequires);
        }
        if (spec.associative || spec.identity.is_some()) && !spec.no_trap {
            return Err(KernelContractError::RequiresNoTrap);
        }
        if let Some(init) = spec.identity {
            if init > spec.width.max_val() {
                return Err(KernelContractError::IdentityOutOfLaneRange {
                    width: spec.width,
                    init,
                });
            }
        }

        // 1. Base domain: emit canonical Trap* obligations once for arbitrary (a, b) in lane width,
        //    plus `U32` output closure when not syntactically guaranteed <= u32::MAX.
        let a = self.fresh_sym();
        let b = self.fresh_sym();
        let dom_ab = self.lane_domain_prop(spec.width, &[a, b]);
        let (t_ab, pc_ab) = self.lower_kernel_call(spec, a, b, dom_ab, spec.no_trap)?;

        if spec.width == LaneWidth::U32 {
            let mut bounded_u32: BTreeSet<TermId> = [a, b].into_iter().collect();
            self.collect_u32_bounds(pc_ab, &mut bounded_u32);
            if !self.is_u32_guaranteed(t_ab, &bounded_u32) {
                let max_u32 = self.term(Term::Const(u32::MAX as u64));
                let in_u32 = self.cmp(CmpOp::Le, t_ab, max_u32);
                self.emit_oblig(ObligKind::LaneRange, spec.decl_line, pc_ab, in_u32);
            }
        }

        // 2. Associativity: op(op(a, b), c) == op(a, op(b, c)) for all (a, b, c) in lane width.
        if spec.associative {
            let c = self.fresh_sym();
            let dom_abc = self.lane_domain_prop(spec.width, &[a, b, c]);

            let (t_ab_3, pc_ab_3) = self.lower_kernel_call(spec, a, b, dom_abc, false)?;
            let (t_lhs, pc_l) = self.lower_kernel_call(spec, t_ab_3, c, pc_ab_3, false)?;

            let (t_bc_3, pc_bc_3) = self.lower_kernel_call(spec, b, c, dom_abc, false)?;
            let (t_rhs, pc_r) = self.lower_kernel_call(spec, a, t_bc_3, pc_bc_3, false)?;

            let assoc_prem = self.and(pc_l, pc_r);
            let assoc_goal = self.cmp(CmpOp::Eq, t_lhs, t_rhs);
            self.emit_oblig(ObligKind::Associative, spec.decl_line, assoc_prem, assoc_goal);
        }

        // 3. Two-sided Identity: op(init, x) == x && op(x, init) == x for all x in lane width.
        if let Some(init) = spec.identity {
            let x = self.fresh_sym();
            let init_t = self.term(Term::Const(init));
            let dom_x = self.lane_domain_prop(spec.width, &[x]);

            let (t_left, pc_left) = self.lower_kernel_call(spec, init_t, x, dom_x, false)?;
            let (t_right, pc_right) = self.lower_kernel_call(spec, x, init_t, dom_x, false)?;

            let id_prem = self.and(pc_left, pc_right);
            let eq_left = self.cmp(CmpOp::Eq, t_left, x);
            let eq_right = self.cmp(CmpOp::Eq, t_right, x);
            let id_goal = self.and(eq_left, eq_right);
            self.emit_oblig(ObligKind::Identity, spec.decl_line, id_prem, id_goal);
        }

        Ok(())
    }

    /// Lowers one symbolic invocation of `spec` with `(arg_a, arg_b)` while restoring
    /// `self.no_trap` and `self.lane_width` unconditionally even on error.
    fn lower_kernel_call(
        &mut self,
        spec: &ParKernelSpec,
        arg_a: TermId,
        arg_b: TermId,
        pc_in: PropId,
        emit_traps: bool,
    ) -> Result<(TermId, PropId), KernelContractError> {
        let mut env = VcEnv::new();
        env.insert(spec.param_a, arg_a);
        env.insert(spec.param_b, arg_b);

        let saved_no_trap = self.no_trap;
        let saved_width = self.lane_width;
        self.no_trap = emit_traps;
        self.lane_width = spec.width;
        let pc_out = self.lower_kernel_block(&spec.body, pc_in, &mut env);
        self.no_trap = saved_no_trap;
        self.lane_width = saved_width;

        let out_term = env
            .get(&spec.out_var)
            .copied()
            .ok_or(KernelContractError::MissingOutputBinding(spec.out_var))?;
        Ok((out_term, pc_out))
    }

    fn lower_kernel_block(
        &mut self,
        stmts: &[KernelStmt],
        mut pc: PropId,
        env: &mut VcEnv,
    ) -> PropId {
        for stmt in stmts {
            if pc == PropId::FALSE {
                break;
            }
            match stmt {
                KernelStmt::SetVal { dst, expr } => {
                    let (val, pc_next) = self.lower_expr(expr, pc, env);
                    pc = pc_next;
                    env.insert(*dst, val);
                }
                KernelStmt::MutOp {
                    line,
                    op,
                    target,
                    rhs,
                } => {
                    let lhs_expr = Ring0Expr::Var(*target);
                    let bin_expr = Ring0Expr::Bin {
                        line: *line,
                        op: *op,
                        lhs: Box::new(lhs_expr),
                        rhs: Box::new(rhs.clone()),
                    };
                    let (val, pc_next) = self.lower_expr(&bin_expr, pc, env);
                    pc = pc_next;
                    env.insert(*target, val);
                }
                KernelStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    let (c_true, pc_c) = self.lower_cond_prop(cond, pc, env);
                    let c_false = self.not(c_true);

                    let mut then_env = env.clone();
                    let pc_t_in = self.and(pc_c, c_true);
                    let pc_t = self.lower_kernel_block(then_body, pc_t_in, &mut then_env);

                    let mut else_env = env.clone();
                    let pc_e_in = self.and(pc_c, c_false);
                    let pc_e = self.lower_kernel_block(else_body, pc_e_in, &mut else_env);

                    match (pc_t == PropId::FALSE, pc_e == PropId::FALSE) {
                        (true, true) => pc = PropId::FALSE,
                        (true, false) => {
                            *env = Self::restrict_env(&else_env, env);
                            pc = pc_e;
                        }
                        (false, true) => {
                            *env = Self::restrict_env(&then_env, env);
                            pc = pc_t;
                        }
                        (false, false) => {
                            let mut merged = VcEnv::new();
                            for &var in env.keys() {
                                let vt = then_env[&var];
                                let ve = else_env[&var];
                                let val = if vt == ve {
                                    vt
                                } else {
                                    self.term(Term::Ite(c_true, vt, ve))
                                };
                                merged.insert(var, val);
                            }
                            *env = merged;
                            pc = self.or(pc_t, pc_e);
                        }
                    }
                }
            }
        }
        pc
    }

    fn lower_cond_prop(&mut self, expr: &Ring0Expr, pc: PropId, env: &VcEnv) -> (PropId, PropId) {
        match expr {
            Ring0Expr::Bin {
                op: BinOp::Cmp(cop),
                lhs,
                rhs,
                ..
            } => {
                let (a, pc1) = self.lower_expr(lhs, pc, env);
                let (b, pc2) = self.lower_expr(rhs, pc1, env);
                (self.cmp(*cop, a, b), pc2)
            }
            Ring0Expr::Bin {
                op: BinOp::And,
                lhs,
                rhs,
                ..
            } => {
                let (pa, pc1) = self.lower_cond_prop(lhs, pc, env);
                let (pb, pc2) = self.lower_cond_prop(rhs, pc1, env);
                (self.and(pa, pb), pc2)
            }
            Ring0Expr::Bin {
                op: BinOp::Or,
                lhs,
                rhs,
                ..
            } => {
                let (pa, pc1) = self.lower_cond_prop(lhs, pc, env);
                let (pb, pc2) = self.lower_cond_prop(rhs, pc1, env);
                (self.or(pa, pb), pc2)
            }
            other => {
                let (val, pc1) = self.lower_expr(other, pc, env);
                let zero = self.term(Term::Const(0));
                (self.cmp(CmpOp::Ne, val, zero), pc1)
            }
        }
    }

    fn lane_domain_prop(&mut self, width: LaneWidth, syms: &[TermId]) -> PropId {
        if width == LaneWidth::U64 {
            return PropId::TRUE;
        }
        let max_u32 = self.term(Term::Const(u32::MAX as u64));
        let mut acc = PropId::TRUE;
        for &s in syms {
            let bound = self.cmp(CmpOp::Le, s, max_u32);
            acc = self.and(acc, bound);
        }
        acc
    }

    /// Collects terms known to be `<= u32::MAX` from top-level conjuncts of `pc`.
    fn collect_u32_bounds(&self, pc: PropId, out: &mut BTreeSet<TermId>) {
        match self.props.get(pc.0 as usize) {
            Some(Prop::And(l, r)) => {
                self.collect_u32_bounds(*l, out);
                self.collect_u32_bounds(*r, out);
            }
            Some(Prop::Cmp(CmpOp::Le, t, c)) if self.const_u64(*c) == Some(u32::MAX as u64) => {
                out.insert(*t);
            }
            _ => {}
        }
    }

    fn is_u32_guaranteed(&self, tid: TermId, u32_bounded: &BTreeSet<TermId>) -> bool {
        if u32_bounded.contains(&tid) {
            return true;
        }
        match self.terms.get(tid.0 as usize) {
            Some(Term::Const(c)) => *c <= u32::MAX as u64,
            Some(Term::AddU32(_, _) | Term::RolU32(_, _)) => true,
            Some(Term::BitAnd(a, b)) => {
                self.is_u32_guaranteed(*a, u32_bounded) || self.is_u32_guaranteed(*b, u32_bounded)
            }
            Some(Term::BitOr(a, b) | Term::BitXor(a, b)) => {
                self.is_u32_guaranteed(*a, u32_bounded) && self.is_u32_guaranteed(*b, u32_bounded)
            }
            Some(Term::Shr(a, _)) => self.is_u32_guaranteed(*a, u32_bounded),
            Some(Term::Ite(_, t, e)) => {
                self.is_u32_guaranteed(*t, u32_bounded) && self.is_u32_guaranteed(*e, u32_bounded)
            }
            _ => false,
        }
    }
}

// ---------------------------------------------------------------------------
// Full Ring 0 Statement, Loop, Match, Callee-Contract & Function VC-Gen
// ---------------------------------------------------------------------------

/// Constant loops with trip count <= 16 and no explicit invariant unroll exactly.
pub const MAX_UNROLL_TRIPS: u64 = 16;

#[derive(Clone, Debug)]
pub struct MatchArm {
    pub tag: u64,
    pub body: Vec<Ring0Stmt>,
}

#[derive(Clone, Debug)]
pub enum Ring0Stmt {
    SetVal {
        dst: VarId,
        expr: Ring0Expr,
    },
    MutOp {
        line: u32,
        op: BinOp,
        target: VarId,
        rhs: Ring0Expr,
    },
    If {
        cond: Ring0Expr,
        then_body: Vec<Ring0Stmt>,
        else_body: Vec<Ring0Stmt>,
    },
    Match {
        line: u32,
        scrutinee: Ring0Expr,
        /// Total variants in the matched enum (`0` if matching raw `U64` tags).
        enum_variant_count: u64,
        arms: Vec<MatchArm>,
        default_arm: Option<Vec<Ring0Stmt>>,
    },
    Looping {
        line: u32,
        /// `Some(k)` for `looping of <const k>`, `None` for dynamic / unbounded `looping`.
        trip_count: Option<u64>,
        /// Fuel capability binding consumed (`1` per iteration), if any.
        fuel_var: Option<VarId>,
        /// Required when `trip_count` is `None` or `> MAX_UNROLL_TRIPS`.
        invariant: Option<Ring0Expr>,
        body: Vec<Ring0Stmt>,
    },
    Break {
        line: u32,
    },
    Abort {
        line: u32,
    },
    Call {
        line: u32,
        callee: String,
        in_arg: Option<Ring0Expr>,
        in2_arg: Option<Ring0Expr>,
        mut_arg: Option<VarId>,
        out_var: Option<VarId>,
        fuel_var: Option<VarId>,
    },
}

/// Modular contract summary for a `ring 0` callee `def-fn`.
#[derive(Clone, Debug)]
pub struct CalleeContract {
    pub name: String,
    pub is_ring_0: bool,
    pub no_trap: bool,
    pub in_param: Option<VarId>,
    pub in2_param: Option<VarId>,
    pub mut_param: Option<VarId>,
    pub out_param: Option<VarId>,
    pub fuel_param: Option<VarId>,
    /// Static worst-case fuel consumed by the callee (if bounded).
    pub max_fuel_cost: Option<u64>,
    pub requires: Vec<Ring0Expr>,
    pub ensures: Vec<Ring0Expr>,
    /// Optional pure body used for exact inlining when `ensures` is empty.
    pub inline_body: Option<Vec<Ring0Stmt>>,
}

/// Full `ring 0` function definition for VC-Gen.
#[derive(Clone, Debug)]
pub struct Ring0FnDef {
    pub name: String,
    pub decl_line: u32,
    pub is_ring_0: bool,
    pub no_trap: bool,
    pub in_param: Option<VarId>,
    pub in2_param: Option<VarId>,
    pub mut_param: Option<VarId>,
    pub out_param: Option<VarId>,
    pub fuel_param: Option<VarId>,
    pub requires: Vec<Ring0Expr>,
    pub ensures: Vec<Ring0Expr>,
    pub body: Vec<Ring0Stmt>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum VcGenError {
    NotRing0 { fn_name: String },
    MissingLoopInvariant { line: u32 },
    BreakOutsideLoop { line: u32 },
    UnknownCallee { line: u32, callee: String },
    CalleeNotRing0 { line: u32, callee: String },
    CalleeNotNoTrap { line: u32, callee: String },
    MissingCalleeArg { line: u32, callee: String, role: &'static str },
    UndefinedVar { line: u32, var: VarId },
    MissingOutputBinding { fn_name: String, out_var: VarId },
    CallInlineDepthExceeded { line: u32, callee: String },
}

impl std::fmt::Display for VcGenError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for VcGenError {}

const MAX_INLINE_DEPTH: u8 = 8;

impl VcBuilder {
    /// Emits all `Trap*`, `LoopInv*`, `CalleeRequires`, and `Ensures` obligations
    /// for a general `ring 0` `def-fn`.
    pub fn emit_fn_obligations(
        &mut self,
        fn_def: &Ring0FnDef,
        callees: &BTreeMap<String, CalleeContract>,
    ) -> Result<(), VcGenError> {
        if !fn_def.is_ring_0 {
            return Err(VcGenError::NotRing0 {
                fn_name: fn_def.name.clone(),
            });
        }

        let saved_no_trap = self.no_trap;
        let saved_fuel = self.has_fuel;
        self.no_trap = fn_def.no_trap;
        self.has_fuel = fn_def.fuel_param.is_some();

        let result = self.emit_fn_obligations_inner(fn_def, callees);

        self.no_trap = saved_no_trap;
        self.has_fuel = saved_fuel;
        result
    }

    fn emit_fn_obligations_inner(
        &mut self,
        fn_def: &Ring0FnDef,
        callees: &BTreeMap<String, CalleeContract>,
    ) -> Result<(), VcGenError> {
        let mut env = VcEnv::new();
        for param in [
            fn_def.in_param,
            fn_def.in2_param,
            fn_def.mut_param,
            fn_def.fuel_param,
        ]
        .into_iter()
        .flatten()
        {
            let sym = self.fresh_sym();
            env.insert(param, sym);
        }

        let mut pc = PropId::TRUE;
        for req in &fn_def.requires {
            let p = self.lower_contract_prop(req, &env);
            pc = self.and(pc, p);
        }

        let (pc_end, env_end) = self.lower_stmt_block(&fn_def.body, pc, env, callees, 0)?;

        if pc_end != PropId::FALSE {
            if let Some(out_var) = fn_def.out_param {
                if !env_end.contains_key(&out_var) {
                    return Err(VcGenError::MissingOutputBinding {
                        fn_name: fn_def.name.clone(),
                        out_var,
                    });
                }
            }
            for ens in &fn_def.ensures {
                let goal = self.lower_contract_prop(ens, &env_end);
                self.emit_oblig(ObligKind::Ensures, fn_def.decl_line, pc_end, goal);
            }
        }

        Ok(())
    }

    /// Lowers a sequential block of `Ring0Stmt`s, returning `(pc_out, env_out)`.
    pub fn lower_stmt_block(
        &mut self,
        stmts: &[Ring0Stmt],
        mut pc: PropId,
        mut env: VcEnv,
        callees: &BTreeMap<String, CalleeContract>,
        inline_depth: u8,
    ) -> Result<(PropId, VcEnv), VcGenError> {
        for stmt in stmts {
            if pc == PropId::FALSE {
                break;
            }
            let (next_pc, next_env) = self.lower_stmt(stmt, pc, env, callees, inline_depth)?;
            pc = next_pc;
            env = next_env;
        }
        Ok((pc, env))
    }

    fn lower_stmt(
        &mut self,
        stmt: &Ring0Stmt,
        pc: PropId,
        mut env: VcEnv,
        callees: &BTreeMap<String, CalleeContract>,
        inline_depth: u8,
    ) -> Result<(PropId, VcEnv), VcGenError> {
        match stmt {
            Ring0Stmt::SetVal { dst, expr } => {
                let (val, pc_next) = self.lower_expr(expr, pc, &env);
                env.insert(*dst, val);
                Ok((pc_next, env))
            }
            Ring0Stmt::MutOp {
                line,
                op,
                target,
                rhs,
            } => {
                if !env.contains_key(target) {
                    return Err(VcGenError::UndefinedVar {
                        line: *line,
                        var: *target,
                    });
                }
                let bin = Ring0Expr::Bin {
                    line: *line,
                    op: *op,
                    lhs: Box::new(Ring0Expr::Var(*target)),
                    rhs: Box::new(rhs.clone()),
                };
                let (val, pc_next) = self.lower_expr(&bin, pc, &env);
                env.insert(*target, val);
                Ok((pc_next, env))
            }
            Ring0Stmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let (c_true, pc_c) = self.lower_cond_prop(cond, pc, &env);
                let c_false = self.not(c_true);

                let pc_t_in = self.and(pc_c, c_true);
                let (pc_t, env_t) = self.lower_stmt_block(
                    then_body,
                    pc_t_in,
                    env.clone(),
                    callees,
                    inline_depth,
                )?;
                let pc_e_in = self.and(pc_c, c_false);
                let (pc_e, env_e) = self.lower_stmt_block(
                    else_body,
                    pc_e_in,
                    env.clone(),
                    callees,
                    inline_depth,
                )?;

                Ok(self.merge_disjoint_paths(&[(pc_t, env_t), (pc_e, env_e)], &env))
            }
            Ring0Stmt::Match {
                line,
                scrutinee,
                enum_variant_count,
                arms,
                default_arm,
            } => self.lower_match(
                *line,
                scrutinee,
                *enum_variant_count,
                arms,
                default_arm.as_deref(),
                pc,
                env,
                callees,
                inline_depth,
            ),
            Ring0Stmt::Looping {
                line,
                trip_count,
                fuel_var,
                invariant,
                body,
            } => self.lower_looping(
                *line,
                *trip_count,
                *fuel_var,
                invariant.as_ref(),
                body,
                pc,
                env,
                callees,
                inline_depth,
            ),
            Ring0Stmt::Break { line } => {
                if self.loop_stack.is_empty() {
                    return Err(VcGenError::BreakOutsideLoop { line: *line });
                }
                Ok(self.lower_break(pc, &env))
            }
            Ring0Stmt::Abort { line } => {
                if self.no_trap {
                    self.emit_oblig(ObligKind::Ensures, *line, pc, PropId::FALSE);
                }
                Ok((PropId::FALSE, env))
            }
            Ring0Stmt::Call {
                line,
                callee,
                in_arg,
                in2_arg,
                mut_arg,
                out_var,
                fuel_var,
            } => self.lower_call(
                *line,
                callee,
                in_arg.as_ref(),
                in2_arg.as_ref(),
                *mut_arg,
                *out_var,
                *fuel_var,
                pc,
                env,
                callees,
                inline_depth,
            ),
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_match(
        &mut self,
        line: u32,
        scrutinee: &Ring0Expr,
        enum_variant_count: u64,
        arms: &[MatchArm],
        default_arm: Option<&[Ring0Stmt]>,
        pc: PropId,
        env: VcEnv,
        callees: &BTreeMap<String, CalleeContract>,
        inline_depth: u8,
    ) -> Result<(PropId, VcEnv), VcGenError> {
        let (tag_term, mut pc_s) = self.lower_expr(scrutinee, pc, &env);

        if default_arm.is_none() {
            let in_range =
                if enum_variant_count > 0 && is_dense_enum_arms(arms, enum_variant_count) {
                    let bound = self.term(Term::Const(enum_variant_count));
                    self.cmp(CmpOp::Lt, tag_term, bound)
                } else {
                    let mut acc = PropId::FALSE;
                    for arm in arms {
                        let c = self.term(Term::Const(arm.tag));
                        let eq = self.cmp(CmpOp::Eq, tag_term, c);
                        acc = self.or(acc, eq);
                    }
                    acc
                };

            if self.no_trap {
                self.emit_oblig(ObligKind::TrapEnumTagRange, line, pc_s, in_range);
            }
            pc_s = self.and(pc_s, in_range);
        }

        let mut surviving: Vec<(PropId, VcEnv)> = Vec::with_capacity(arms.len() + 1);
        let mut unmatched = PropId::TRUE;

        for arm in arms {
            let c = self.term(Term::Const(arm.tag));
            let eq = self.cmp(CmpOp::Eq, tag_term, c);
            let arm_guard = self.and(unmatched, eq);
            let arm_pc_in = self.and(pc_s, arm_guard);

            let (arm_pc_out, arm_env_out) =
                self.lower_stmt_block(&arm.body, arm_pc_in, env.clone(), callees, inline_depth)?;
            if arm_pc_out != PropId::FALSE {
                surviving.push((arm_pc_out, arm_env_out));
            }

            let neq = self.not(eq);
            unmatched = self.and(unmatched, neq);
        }

        if let Some(def_body) = default_arm {
            let def_pc_in = self.and(pc_s, unmatched);
            let (def_pc_out, def_env_out) =
                self.lower_stmt_block(def_body, def_pc_in, env.clone(), callees, inline_depth)?;
            if def_pc_out != PropId::FALSE {
                surviving.push((def_pc_out, def_env_out));
            }
        }

        Ok(self.merge_disjoint_paths(&surviving, &env))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_looping(
        &mut self,
        line: u32,
        trip_count: Option<u64>,
        fuel_var: Option<VarId>,
        invariant: Option<&Ring0Expr>,
        body: &[Ring0Stmt],
        pc: PropId,
        env: VcEnv,
        callees: &BTreeMap<String, CalleeContract>,
        inline_depth: u8,
    ) -> Result<(PropId, VcEnv), VcGenError> {
        let eff_fuel = fuel_var.or_else(|| {
            if self.has_fuel && env.contains_key(&VarId::FUEL) {
                Some(VarId::FUEL)
            } else {
                None
            }
        });

        if let (Some(trips), None) = (trip_count, invariant) {
            if trips <= MAX_UNROLL_TRIPS {
                return self.lower_looping_unroll(
                    line,
                    trips,
                    eff_fuel,
                    body,
                    pc,
                    env,
                    callees,
                    inline_depth,
                );
            }
            return Err(VcGenError::MissingLoopInvariant { line });
        }

        let Some(inv_expr) = invariant else {
            return Err(VcGenError::MissingLoopInvariant { line });
        };

        self.lower_looping_inductive(
            line,
            trip_count,
            eff_fuel,
            inv_expr,
            body,
            pc,
            env,
            callees,
            inline_depth,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_looping_unroll(
        &mut self,
        line: u32,
        trips: u64,
        fuel_var: Option<VarId>,
        body: &[Ring0Stmt],
        mut pc: PropId,
        mut env: VcEnv,
        callees: &BTreeMap<String, CalleeContract>,
        inline_depth: u8,
    ) -> Result<(PropId, VcEnv), VcGenError> {
        if trips == 0 {
            return Ok((pc, env));
        }

        let outer_snapshot = env.clone();
        let had_iter = env.contains_key(&VarId::LOOP_ITER);
        self.loop_stack.push(Vec::new());

        for iter in 0..trips {
            if pc == PropId::FALSE {
                break;
            }
            if let Some(fv) = fuel_var {
                let (next_pc, next_fuel) = self.consume_loop_fuel(line, fv, pc, &env)?;
                pc = next_pc;
                env.insert(fv, next_fuel);
            }
            let iter_t = self.term(Term::Const(iter));
            env.insert(VarId::LOOP_ITER, iter_t);

            let (next_pc, next_env) =
                self.lower_stmt_block(body, pc, env, callees, inline_depth)?;
            pc = next_pc;
            env = next_env;
        }

        let breaks = self.loop_stack.pop().unwrap_or_default();
        let mut all_exits = breaks;
        if pc != PropId::FALSE {
            all_exits.push((pc, env));
        }

        let (merged_pc, mut merged_env) = self.merge_disjoint_paths(&all_exits, &outer_snapshot);
        if !had_iter {
            merged_env.remove(&VarId::LOOP_ITER);
        }
        Ok((merged_pc, merged_env))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_looping_inductive(
        &mut self,
        line: u32,
        trip_count: Option<u64>,
        fuel_var: Option<VarId>,
        inv_expr: &Ring0Expr,
        body: &[Ring0Stmt],
        pc: PropId,
        env: VcEnv,
        callees: &BTreeMap<String, CalleeContract>,
        inline_depth: u8,
    ) -> Result<(PropId, VcEnv), VcGenError> {
        let had_iter = env.contains_key(&VarId::LOOP_ITER);

        let mut init_env = env.clone();
        if trip_count.is_some() {
            let zero = self.term(Term::Const(0));
            init_env.insert(VarId::LOOP_ITER, zero);
        }
        let inv_init = self.lower_contract_prop(inv_expr, &init_env);
        self.emit_oblig(ObligKind::LoopInvInit, line, pc, inv_init);

        let mut modified = BTreeSet::new();
        collect_modified_vars(body, &mut modified);
        if let Some(fv) = fuel_var {
            modified.insert(fv);
        }

        let mut inv_env = env.clone();
        for &var in &modified {
            if inv_env.contains_key(&var) {
                let fresh = self.fresh_sym();
                inv_env.insert(var, fresh);
            }
        }

        let mut step_pc = pc;
        let iter_sym = if let Some(k) = trip_count {
            let it = self.fresh_sym();
            inv_env.insert(VarId::LOOP_ITER, it);
            let k_t = self.term(Term::Const(k));
            let in_bounds = self.cmp(CmpOp::Lt, it, k_t);
            step_pc = self.and(step_pc, in_bounds);
            Some(it)
        } else {
            None
        };

        let inv_step = self.lower_contract_prop(inv_expr, &inv_env);
        step_pc = self.and(step_pc, inv_step);

        let mut body_pc = step_pc;
        let mut body_env = inv_env;
        if let Some(fv) = fuel_var {
            let (next_pc, next_fuel) = self.consume_loop_fuel(line, fv, body_pc, &body_env)?;
            body_pc = next_pc;
            body_env.insert(fv, next_fuel);
        }

        self.loop_stack.push(Vec::new());
        let (end_pc, mut end_env) =
            self.lower_stmt_block(body, body_pc, body_env, callees, inline_depth)?;
        let breaks = self.loop_stack.pop().unwrap_or_default();

        if end_pc != PropId::FALSE {
            if let Some(it) = iter_sym {
                let one = self.term(Term::Const(1));
                let next_it = self.term(Term::Add(it, one));
                end_env.insert(VarId::LOOP_ITER, next_it);
            }
            let inv_next = self.lower_contract_prop(inv_expr, &end_env);
            self.emit_oblig(ObligKind::LoopInvPreserve, line, end_pc, inv_next);
        }

        let mut exit_paths: Vec<(PropId, VcEnv)> = Vec::new();
        let break_merged = if breaks.is_empty() {
            None
        } else {
            Some(self.merge_disjoint_paths(&breaks, &env))
        };

        let fallthrough = if let Some(k) = trip_count {
            if end_pc != PropId::FALSE {
                let mut exit_env = env.clone();
                for &var in &modified {
                    if exit_env.contains_key(&var) {
                        let fresh = self.fresh_sym();
                        exit_env.insert(var, fresh);
                    }
                }
                let k_t = self.term(Term::Const(k));
                exit_env.insert(VarId::LOOP_ITER, k_t);
                let inv_exit = self.lower_contract_prop(inv_expr, &exit_env);
                Some((self.and(pc, inv_exit), exit_env))
            } else {
                None
            }
        } else {
            None
        };

        match (break_merged, fallthrough) {
            (None, None) => return Ok((PropId::FALSE, env)),
            (Some((b_pc, b_env)), None) => exit_paths.push((b_pc, b_env)),
            (None, Some((f_pc, f_env))) => exit_paths.push((f_pc, f_env)),
            (Some((b_pc, b_env)), Some((f_pc, f_env))) => {
                let choice_sym = self.fresh_sym();
                let zero = self.term(Term::Const(0));
                let chose_break = self.cmp(CmpOp::Ne, choice_sym, zero);
                let chose_fall = self.not(chose_break);
                exit_paths.push((self.and(chose_break, b_pc), b_env));
                exit_paths.push((self.and(chose_fall, f_pc), f_env));
            }
        }

        let (post_pc, mut post_env) = self.merge_disjoint_paths(&exit_paths, &env);
        if !had_iter {
            post_env.remove(&VarId::LOOP_ITER);
        }
        Ok((post_pc, post_env))
    }

    fn consume_loop_fuel(
        &mut self,
        line: u32,
        fuel_var: VarId,
        pc: PropId,
        env: &VcEnv,
    ) -> Result<(PropId, TermId), VcGenError> {
        let Some(&fuel_t) = env.get(&fuel_var) else {
            return Err(VcGenError::UndefinedVar {
                line,
                var: fuel_var,
            });
        };
        let one = self.term(Term::Const(1));
        let has_step = self.cmp(CmpOp::Ge, fuel_t, one);
        if self.no_trap {
            self.emit_oblig(ObligKind::TrapFuelExhausted, line, pc, has_step);
        }
        let pc_next = self.and(pc, has_step);
        let fuel_next = self.term(Term::Sub(fuel_t, one));
        Ok((pc_next, fuel_next))
    }

    #[allow(clippy::too_many_arguments)]
    fn lower_call(
        &mut self,
        line: u32,
        callee_name: &str,
        in_arg: Option<&Ring0Expr>,
        in2_arg: Option<&Ring0Expr>,
        mut_arg: Option<VarId>,
        out_var: Option<VarId>,
        fuel_var: Option<VarId>,
        mut pc: PropId,
        mut env: VcEnv,
        callees: &BTreeMap<String, CalleeContract>,
        inline_depth: u8,
    ) -> Result<(PropId, VcEnv), VcGenError> {
        let Some(callee) = callees.get(callee_name).cloned() else {
            return Err(VcGenError::UnknownCallee {
                line,
                callee: callee_name.to_owned(),
            });
        };
        if !callee.is_ring_0 {
            return Err(VcGenError::CalleeNotRing0 {
                line,
                callee: callee.name,
            });
        }

        let mut callee_env = VcEnv::new();
        if let Some(p_in) = callee.in_param {
            let expr = in_arg.ok_or_else(|| VcGenError::MissingCalleeArg {
                line,
                callee: callee.name.clone(),
                role: "of/from",
            })?;
            let (v, pc1) = self.lower_expr(expr, pc, &env);
            pc = pc1;
            callee_env.insert(p_in, v);
        }
        if let Some(p_in2) = callee.in2_param {
            let expr = in2_arg.ok_or_else(|| VcGenError::MissingCalleeArg {
                line,
                callee: callee.name.clone(),
                role: "against",
            })?;
            let (v, pc1) = self.lower_expr(expr, pc, &env);
            pc = pc1;
            callee_env.insert(p_in2, v);
        }
        if let Some(p_mut) = callee.mut_param {
            let mv = mut_arg.ok_or_else(|| VcGenError::MissingCalleeArg {
                line,
                callee: callee.name.clone(),
                role: "!mut",
            })?;
            let &v = env.get(&mv).ok_or(VcGenError::UndefinedVar { line, var: mv })?;
            callee_env.insert(p_mut, v);
        }
        if let Some(p_fuel) = callee.fuel_param {
            let fv = fuel_var.ok_or_else(|| VcGenError::MissingCalleeArg {
                line,
                callee: callee.name.clone(),
                role: "fuel",
            })?;
            let &v = env.get(&fv).ok_or(VcGenError::UndefinedVar { line, var: fv })?;
            callee_env.insert(p_fuel, v);
        }

        for req in &callee.requires {
            let goal = self.lower_contract_prop(req, &callee_env);
            self.emit_oblig(ObligKind::CalleeRequires, line, pc, goal);
        }

        if callee.ensures.is_empty() {
            if let Some(body) = &callee.inline_body {
                if inline_depth >= MAX_INLINE_DEPTH {
                    return Err(VcGenError::CallInlineDepthExceeded {
                        line,
                        callee: callee.name,
                    });
                }
                let (pc_after, c_end) =
                    self.lower_stmt_block(body, pc, callee_env, callees, inline_depth + 1)?;
                if let (Some(p_out), Some(dst)) = (callee.out_param, out_var) {
                    let &v = c_end.get(&p_out).ok_or(VcGenError::MissingOutputBinding {
                        fn_name: callee.name.clone(),
                        out_var: p_out,
                    })?;
                    env.insert(dst, v);
                }
                if let (Some(p_mut), Some(mv)) = (callee.mut_param, mut_arg) {
                    if let Some(&v) = c_end.get(&p_mut) {
                        env.insert(mv, v);
                    }
                }
                if let (Some(p_fuel), Some(fv)) = (callee.fuel_param, fuel_var) {
                    if let Some(&v) = c_end.get(&p_fuel) {
                        env.insert(fv, v);
                    }
                }
                return Ok((pc_after, env));
            }
        }

        if self.no_trap && !callee.no_trap {
            return Err(VcGenError::CalleeNotNoTrap {
                line,
                callee: callee.name,
            });
        }

        if let (Some(p_fuel), Some(fv)) = (callee.fuel_param, fuel_var) {
            let fuel_in = callee_env[&p_fuel];
            if let Some(cost) = callee.max_fuel_cost {
                if cost > 0 {
                    let cost_t = self.term(Term::Const(cost));
                    let enough = self.cmp(CmpOp::Ge, fuel_in, cost_t);
                    if self.no_trap {
                        self.emit_oblig(ObligKind::TrapFuelExhausted, line, pc, enough);
                    }
                    pc = self.and(pc, enough);
                    let fuel_out = self.term(Term::Sub(fuel_in, cost_t));
                    callee_env.insert(p_fuel, fuel_out);
                    env.insert(fv, fuel_out);
                }
            } else {
                let fuel_out = self.fresh_sym();
                let mono = self.cmp(CmpOp::Le, fuel_out, fuel_in);
                pc = self.and(pc, mono);
                callee_env.insert(p_fuel, fuel_out);
                env.insert(fv, fuel_out);
            }
        }

        if let (Some(p_mut), Some(mv)) = (callee.mut_param, mut_arg) {
            let mut_out = self.fresh_sym();
            callee_env.insert(p_mut, mut_out);
            env.insert(mv, mut_out);
        }
        if let Some(p_out) = callee.out_param {
            let res = self.fresh_sym();
            callee_env.insert(p_out, res);
            if let Some(dst) = out_var {
                env.insert(dst, res);
            }
        }

        for ens in &callee.ensures {
            let post = self.lower_contract_prop(ens, &callee_env);
            pc = self.and(pc, post);
        }

        Ok((pc, env))
    }

    fn merge_disjoint_paths(
        &mut self,
        paths: &[(PropId, VcEnv)],
        fallback_env: &VcEnv,
    ) -> (PropId, VcEnv) {
        let live: Vec<&(PropId, VcEnv)> =
            paths.iter().filter(|(p, _)| *p != PropId::FALSE).collect();
        if live.is_empty() {
            return (PropId::FALSE, fallback_env.clone());
        }
        if live.len() == 1 {
            return (live[0].0, live[0].1.clone());
        }

        let mut common_keys: BTreeSet<VarId> = live[0].1.keys().copied().collect();
        for (_, e) in &live[1..] {
            common_keys.retain(|k| e.contains_key(k));
        }

        let mut merged_env = VcEnv::new();
        for var in common_keys {
            let mut acc = live.last().unwrap().1[&var];
            for &(p_i, ref e_i) in live[..live.len() - 1].iter().rev() {
                let v_i = e_i[&var];
                if v_i != acc {
                    acc = self.term(Term::Ite(*p_i, v_i, acc));
                }
            }
            merged_env.insert(var, acc);
        }

        let mut merged_pc = PropId::FALSE;
        for &(p_i, _) in &live {
            merged_pc = self.or(merged_pc, *p_i);
        }
        (merged_pc, merged_env)
    }
}

fn is_dense_enum_arms(arms: &[MatchArm], variant_count: u64) -> bool {
    if variant_count == 0 || (arms.len() as u64) < variant_count {
        return false;
    }
    let mut seen = BTreeSet::new();
    for arm in arms {
        if arm.tag < variant_count {
            seen.insert(arm.tag);
        }
    }
    (seen.len() as u64) == variant_count
}

fn collect_modified_vars(stmts: &[Ring0Stmt], out: &mut BTreeSet<VarId>) {
    for stmt in stmts {
        match stmt {
            Ring0Stmt::SetVal { dst, .. } => {
                out.insert(*dst);
            }
            Ring0Stmt::MutOp { target, .. } => {
                out.insert(*target);
            }
            Ring0Stmt::If {
                then_body,
                else_body,
                ..
            } => {
                collect_modified_vars(then_body, out);
                collect_modified_vars(else_body, out);
            }
            Ring0Stmt::Match {
                arms, default_arm, ..
            } => {
                for arm in arms {
                    collect_modified_vars(&arm.body, out);
                }
                if let Some(def) = default_arm {
                    collect_modified_vars(def, out);
                }
            }
            Ring0Stmt::Looping { fuel_var, body, .. } => {
                if let Some(fv) = fuel_var {
                    out.insert(*fv);
                }
                collect_modified_vars(body, out);
            }
            Ring0Stmt::Call {
                mut_arg,
                out_var,
                fuel_var,
                ..
            } => {
                if let Some(m) = mut_arg {
                    out.insert(*m);
                }
                if let Some(o) = out_var {
                    out.insert(*o);
                }
                if let Some(f) = fuel_var {
                    out.insert(*f);
                }
            }
            Ring0Stmt::Break { .. } | Ring0Stmt::Abort { .. } => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::verify::{verify_obligation, BitAxiomKind, BvBoundKind};

    #[test]
    fn test_safe_mid_vcgen_to_bundle_to_verify_roundtrip() {
        let mut vb = VcBuilder::new(true, false);
        let a = vb.fresh_sym();
        let b = vb.fresh_sym();
        let mut env = VcEnv::new();
        env.insert(VarId(0), a);
        env.insert(VarId(1), b);

        let req = vb.cmp(CmpOp::Le, a, b);

        let expr = Ring0Expr::Bin {
            line: 7,
            op: BinOp::Add,
            lhs: Box::new(Ring0Expr::Var(VarId(0))),
            rhs: Box::new(Ring0Expr::Bin {
                line: 7,
                op: BinOp::Shr,
                lhs: Box::new(Ring0Expr::Bin {
                    line: 7,
                    op: BinOp::Sub,
                    lhs: Box::new(Ring0Expr::Var(VarId(1))),
                    rhs: Box::new(Ring0Expr::Var(VarId(0))),
                }),
                rhs: Box::new(Ring0Expr::Const(1)),
            }),
        };
        let (_out, _pc_end) = vb.lower_expr(&expr, req, &env);

        let bundle = vb.finish_bundle("safe-mid", 256).unwrap();
        assert_eq!(bundle.obligations.len(), 2);
        assert_eq!(bundle.obligations[0].oblig_kind, ObligKind::TrapSubUnderflow);
        assert_eq!(bundle.obligations[1].oblig_kind, ObligKind::TrapAddOverflow);

        let mut tape0 = Vec::new();
        tape0.push(0x01); // OP_FARKAS
        tape0.extend_from_slice(&2u16.to_le_bytes());
        tape0.extend_from_slice(&0u32.to_le_bytes());
        tape0.extend_from_slice(&1u64.to_le_bytes());
        tape0.extend_from_slice(&1u32.to_le_bytes());
        tape0.extend_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            verify_obligation(&bundle.obligations[0].vc, 0x01, &tape0),
            Ok(())
        );

        let ob1 = &bundle.obligations[1].vc;
        assert!(matches!(
            ob1.props[ob1.goal.0 as usize],
            Prop::NoAddOverflow(_, _)
        ));
        let _ = (BitAxiomKind::SubExactLe, BvBoundKind::UpperU64);
    }
}

#[cfg(test)]
mod par_kernel_tests {
    use super::*;
    use crate::proof_codec::{decode_kvc, encode_kvc, CodecLimits, KvcFile};
    use crate::verify::verify_obligation;
    use kres_bitblast::{blast_refutation, BlastLimits, CnfFormula};

    const A: VarId = VarId(0);
    const B: VarId = VarId(1);
    const OUT: VarId = VarId(2);

    #[derive(Debug, PartialEq, Eq)]
    enum SatOutcome {
        Unsat,
        Sat(Vec<bool>),
        BudgetExhausted,
    }

    fn unit_propagate(
        clauses: &[Vec<i32>],
        assign: &mut [i8],
        trail: &mut Vec<usize>,
    ) -> bool {
        loop {
            let mut progressed = false;
            for cl in clauses {
                let mut sat = false;
                let mut unassigned: u8 = 0;
                let mut unit_lit = 0i32;

                for &lit in cl {
                    let v = assign[lit.unsigned_abs() as usize];
                    let val = if lit > 0 { v } else { -v };
                    if val == 1 {
                        sat = true;
                        break;
                    } else if val == 0 {
                        if unassigned == 0 {
                            unit_lit = lit;
                            unassigned = 1;
                        } else if lit != unit_lit {
                            unassigned = 2;
                            break;
                        }
                    }
                }
                if sat {
                    continue;
                }
                if unassigned == 0 {
                    return false;
                }
                if unassigned == 1 {
                    let var = unit_lit.unsigned_abs() as usize;
                    assign[var] = if unit_lit > 0 { 1 } else { -1 };
                    trail.push(var);
                    progressed = true;
                }
            }
            if !progressed {
                return true;
            }
        }
    }

    fn undo_to(assign: &mut [i8], trail: &mut Vec<usize>, mark: usize) {
        while trail.len() > mark {
            let var = trail.pop().unwrap();
            assign[var] = 0;
        }
    }

    fn pick_branch_var(clauses: &[Vec<i32>], assign: &[i8]) -> Option<usize> {
        // Weighted occurrence heuristic (prefers branching on shared control/condition
        // Tseitin literals like ITE guards before low-level ripple bits).
        let mut score = vec![0u32; assign.len()];
        let mut any_open = false;

        for cl in clauses {
            let mut sat = false;
            let mut open = 0u32;
            for &lit in cl {
                let v = assign[lit.unsigned_abs() as usize];
                let val = if lit > 0 { v } else { -v };
                if val == 1 {
                    sat = true;
                    break;
                } else if val == 0 {
                    open += 1;
                }
            }
            if sat || open == 0 {
                continue;
            }
            any_open = true;
            let weight = if open <= 2 {
                8
            } else if open == 3 {
                2
            } else {
                1
            };
            for &lit in cl {
                let var = lit.unsigned_abs() as usize;
                if assign[var] == 0 {
                    score[var] += weight;
                }
            }
        }
        if !any_open {
            return None;
        }
        score
            .iter()
            .enumerate()
            .skip(1)
            .filter(|&(var, &s)| s > 0 && assign[var] == 0)
            .max_by_key(|&(var, &s)| (s, var))
            .map(|(var, _)| var)
    }

    /// Collapses binary-clause literal equivalences (`(¬u ∨ v) ∧ (u ∨ ¬v)` => `u ≡ v`)
    /// so `mk_xor(a, b, z)` with `a ≡ b` exposes `(-a, -z) ∧ (a, -z)` for unit/probe closure.
    fn collapse_binary_equivs(
        clauses: &[Vec<i32>],
        assign: &[i8],
        num_vars: usize,
    ) -> Option<Vec<Vec<i32>>> {
        let mut parent: Vec<usize> = (0..=(num_vars * 2 + 1)).collect();
        fn find(parent: &mut [usize], mut x: usize) -> usize {
            while parent[x] != x {
                parent[x] = parent[parent[x]];
                x = parent[x];
            }
            x
        }
        let lit_idx = |l: i32| -> usize {
            let v = l.unsigned_abs() as usize;
            if l > 0 { v * 2 } else { v * 2 + 1 }
        };
        let neg_idx = |i: usize| -> usize { i ^ 1 };

        // Collect all active binary clauses under `assign`.
        let mut binaries = std::collections::BTreeSet::new();
        for cl in clauses {
            let mut sat = false;
            let mut open = [0i32; 2];
            let mut n = 0usize;
            for &l in cl {
                let s = assign[l.unsigned_abs() as usize];
                let val = if l > 0 { s } else { -s };
                if val == 1 {
                    sat = true;
                    break;
                } else if val == 0 {
                    if n == 2 {
                        n = 3;
                        break;
                    }
                    open[n] = l;
                    n += 1;
                }
            }
            if !sat && n == 2 {
                let (a, b) = (open[0], open[1]);
                let pair = if a < b { (a, b) } else { (b, a) };
                binaries.insert(pair);
            }
        }

        let mut merged_any = false;
        for &(a, b) in &binaries {
            let neg_pair = if -a < -b { (-a, -b) } else { (-b, -a) };
            if binaries.contains(&neg_pair) {
                // `(a ∨ b) ∧ (¬a ∨ ¬b)` => `a ≡ ¬b`.
                let ia = find(&mut parent, lit_idx(a));
                let inb = find(&mut parent, lit_idx(-b));
                if ia == neg_idx(inb) {
                    return None; // Immediate contradiction `a ≡ ¬a`
                }
                if ia != inb {
                    let (lo, hi) = if ia < inb { (ia, inb) } else { (inb, ia) };
                    parent[hi] = lo;
                    let nlo = find(&mut parent, neg_idx(lo));
                    let nhi = find(&mut parent, neg_idx(hi));
                    if nlo != nhi {
                        parent[nhi] = nlo;
                    }
                    merged_any = true;
                }
            }
        }

        if !merged_any {
            return Some(clauses.to_vec());
        }

        let mut out = Vec::with_capacity(clauses.len());
        for cl in clauses {
            let mut sat = false;
            let mut new_cl = Vec::with_capacity(cl.len());
            for &l in cl {
                let s = assign[l.unsigned_abs() as usize];
                let val = if l > 0 { s } else { -s };
                if val == 1 {
                    sat = true;
                    break;
                } else if val == 0 {
                    let r = find(&mut parent, lit_idx(l));
                    let v = (r / 2) as i32;
                    let rl = if r % 2 == 0 { v } else { -v };
                    if new_cl.contains(&-rl) {
                        sat = true;
                        break;
                    }
                    if !new_cl.contains(&rl) {
                        new_cl.push(rl);
                    }
                }
            }
            if !sat {
                out.push(new_cl);
            }
        }
        Some(out)
    }

    fn probe_implied_units(
        clauses: &[Vec<i32>],
        assign: &mut [i8],
        trail: &mut Vec<usize>,
    ) -> bool {
        let mut learned = false;
        for var in (1..assign.len()).rev() {
            if assign[var] != 0 {
                continue;
            }
            for &sign in &[1i8, -1i8] {
                let mark = trail.len();
                assign[var] = sign;
                trail.push(var);
                let ok = unit_propagate(clauses, assign, trail);
                undo_to(assign, trail, mark);
                if !ok {
                    assign[var] = -sign;
                    trail.push(var);
                    if !unit_propagate(clauses, assign, trail) {
                        return false;
                    }
                    learned = true;
                    break;
                }
            }
        }
        let _ = learned;
        true
    }

    fn dpll(
        clauses: &[Vec<i32>],
        assign: &mut [i8],
        trail: &mut Vec<usize>,
        decisions_left: &mut usize,
        allow_probe: bool,
    ) -> SatOutcome {
        if !unit_propagate(clauses, assign, trail) {
            return SatOutcome::Unsat;
        }
        if allow_probe {
            if !probe_implied_units(clauses, assign, trail) {
                return SatOutcome::Unsat;
            }
            let num_vars = assign.len() - 1;
            if let Some(simplified) = collapse_binary_equivs(clauses, assign, num_vars) {
                if !unit_propagate(&simplified, assign, trail) {
                    return SatOutcome::Unsat;
                }
                if !probe_implied_units(&simplified, assign, trail) {
                    return SatOutcome::Unsat;
                }
                let Some(var) = pick_branch_var(&simplified, assign) else {
                    return SatOutcome::Sat(assign.iter().map(|&v| v == 1).collect());
                };
                if *decisions_left == 0 {
                    return SatOutcome::BudgetExhausted;
                }
                *decisions_left -= 1;
                for &val in &[1i8, -1i8] {
                    let mark = trail.len();
                    assign[var] = val;
                    trail.push(var);
                    match dpll(&simplified, assign, trail, decisions_left, true) {
                        SatOutcome::Unsat => undo_to(assign, trail, mark),
                        other => return other,
                    }
                }
                return SatOutcome::Unsat;
            } else {
                return SatOutcome::Unsat;
            }
        }
        let Some(var) = pick_branch_var(clauses, assign) else {
            return SatOutcome::Sat(assign.iter().map(|&v| v == 1).collect());
        };
        if *decisions_left == 0 {
            return SatOutcome::BudgetExhausted;
        }
        *decisions_left -= 1;

        for &val in &[1i8, -1i8] {
            let mark = trail.len();
            assign[var] = val;
            trail.push(var);
            match dpll(clauses, assign, trail, decisions_left, false) {
                SatOutcome::Unsat => undo_to(assign, trail, mark),
                other => return other,
            }
        }
        SatOutcome::Unsat
    }

    fn check_cnf(cnf: &CnfFormula, pinned_inputs: &[u64], max_decisions: usize) -> SatOutcome {
        let mut clauses = cnf.clauses.clone();
        for (sym_idx, &val) in pinned_inputs.iter().enumerate() {
            for bit in 0..64 {
                let var = cnf.sym_bits[sym_idx][bit];
                let lit = if ((val >> bit) & 1) != 0 { var } else { -var };
                clauses.push(vec![lit]);
            }
        }
        let mut assign = vec![0i8; (cnf.num_vars as usize) + 1];
        let mut trail = Vec::with_capacity(cnf.num_vars as usize);
        let mut budget = max_decisions;
        dpll(&clauses, &mut assign, &mut trail, &mut budget, max_decisions > 0)
    }

    fn assert_universal_unsat(vc: &ObligationVc, max_decisions: usize) {
        let cnf = blast_refutation(vc, BlastLimits::default()).unwrap();
        let res = check_cnf(&cnf, &[], max_decisions);
        assert_eq!(res, SatOutcome::Unsat, "expected universal UNSAT proof");
    }

    fn assert_inputs_unsat(vc: &ObligationVc, triples: &[[u64; 3]]) {
        let cnf = blast_refutation(vc, BlastLimits::default()).unwrap();
        for t in triples {
            assert_eq!(
                check_cnf(&cnf, t, 0),
                SatOutcome::Unsat,
                "failed on inputs {t:?}"
            );
        }
    }

    fn expect_counterexample(vc: &ObligationVc, probe_inputs: &[u64]) -> Vec<u64> {
        let cnf = blast_refutation(vc, BlastLimits::default()).unwrap();
        match check_cnf(&cnf, probe_inputs, 0) {
            SatOutcome::Sat(model) => cnf.decode_u64_model(&model),
            other => panic!("expected SAT counterexample on {probe_inputs:?}, got {other:?}"),
        }
    }

    fn u32_edge_triples() -> Vec<[u64; 3]> {
        let vals = [
            0u64,
            1,
            2,
            0x7FFF_FFFF,
            0x8000_0000,
            (u32::MAX - 1) as u64,
            u32::MAX as u64,
        ];
        let mut out = Vec::new();
        for (i, &x) in vals.iter().enumerate() {
            let y = vals[(i * 3 + 1) % vals.len()];
            let z = vals[(i * 5 + 2) % vals.len()];
            out.push([x, y, z]);
        }
        let mut rng = 0x9E37_79B9_7F4A_7C15u64;
        for _ in 0..32 {
            let mut next = || {
                rng ^= rng << 13;
                rng ^= rng >> 7;
                rng ^= rng << 17;
                rng & (u32::MAX as u64)
            };
            out.push([next(), next(), next()]);
        }
        out
    }

    fn mk_bin_kernel(
        name: &str,
        width: LaneWidth,
        op: BinOp,
        init: Option<u64>,
    ) -> ParKernelSpec {
        ParKernelSpec {
            name: name.into(),
            decl_line: 10,
            width,
            is_ring_0: true,
            has_mut_param: false,
            has_requires: false,
            no_trap: true,
            associative: true,
            identity: init,
            param_a: A,
            param_b: B,
            out_var: OUT,
            body: vec![
                KernelStmt::SetVal {
                    dst: OUT,
                    expr: Ring0Expr::Var(A),
                },
                KernelStmt::MutOp {
                    line: 11,
                    op,
                    target: OUT,
                    rhs: Ring0Expr::Var(B),
                },
            ],
        }
    }

    fn mk_cmp_select_kernel(name: &str, cmp: CmpOp, init: u64) -> ParKernelSpec {
        ParKernelSpec {
            name: name.into(),
            decl_line: 20,
            width: LaneWidth::U32,
            is_ring_0: true,
            has_mut_param: false,
            has_requires: false,
            no_trap: true,
            associative: true,
            identity: Some(init),
            param_a: A,
            param_b: B,
            out_var: OUT,
            body: vec![
                KernelStmt::SetVal {
                    dst: OUT,
                    expr: Ring0Expr::Const(0),
                },
                KernelStmt::If {
                    cond: Ring0Expr::Bin {
                        line: 21,
                        op: BinOp::Cmp(cmp),
                        lhs: Box::new(Ring0Expr::Var(A)),
                        rhs: Box::new(Ring0Expr::Var(B)),
                    },
                    then_body: vec![KernelStmt::SetVal {
                        dst: OUT,
                        expr: Ring0Expr::Var(A),
                    }],
                    else_body: vec![KernelStmt::SetVal {
                        dst: OUT,
                        expr: Ring0Expr::Var(B),
                    }],
                },
            ],
        }
    }

    #[test]
    fn test_add_wrap_u32_emits_assoc_and_universal_identity() {
        let spec = mk_bin_kernel("add-wrap-u32", LaneWidth::U32, BinOp::AddU32, Some(0));
        let mut vb = VcBuilder::new(true, false);
        vb.emit_par_kernel_obligations(&spec).unwrap();
        let bundle = vb.finish_bundle(&spec.name, 256).unwrap();

        assert_eq!(bundle.obligations.len(), 2);
        assert_eq!(bundle.obligations[0].oblig_kind, ObligKind::Associative);
        assert_eq!(bundle.obligations[1].oblig_kind, ObligKind::Identity);

        assert_universal_unsat(&bundle.obligations[1].vc, 0);
        assert_inputs_unsat(&bundle.obligations[0].vc, &u32_edge_triples());

        let encoded = encode_kvc(&KvcFile {
            functions: vec![bundle.clone()],
        })
        .unwrap();
        let decoded = decode_kvc(&encoded, CodecLimits::default()).unwrap();
        assert_eq!(decoded.functions[0].vc_hash, bundle.vc_hash);
        assert_eq!(
            decoded.functions[0].obligations[0].oblig_kind,
            ObligKind::Associative
        );
        assert_eq!(
            decoded.functions[0].obligations[1].oblig_kind,
            ObligKind::Identity
        );
    }

    #[test]
    fn test_xor_u64_identity_verifies_end_to_end_via_binary_lrat() {
        let spec = mk_bin_kernel("xor-u64", LaneWidth::U64, BinOp::BitXor, Some(0));
        let mut vb = VcBuilder::new(true, false);
        vb.emit_par_kernel_obligations(&spec).unwrap();
        let bundle = vb.finish_bundle(&spec.name, 256).unwrap();

        assert_eq!(bundle.obligations.len(), 2);
        assert_eq!(bundle.obligations[0].oblig_kind, ObligKind::Associative);
        assert_eq!(bundle.obligations[1].oblig_kind, ObligKind::Identity);

        let lrat_proof = [b'a', 0x06, 0x00, 0x02, 0x04, 0x00];
        assert_eq!(
            verify_obligation(&bundle.obligations[1].vc, 0x02, &lrat_proof),
            Ok(())
        );

        let u64_triples = [
            [0, 0, 0],
            [u64::MAX, 0xAAAA_5555_AAAA_5555, 0x1234_5678_9ABC_DEF0],
            [1 << 63, (1 << 63) - 1, u64::MAX],
        ];
        assert_inputs_unsat(&bundle.obligations[0].vc, &u64_triples);
    }

    #[test]
    fn test_min_u32_and_max_u32_branching_kernels_universal_identity() {
        let min_spec = mk_cmp_select_kernel("min-u32", CmpOp::Le, u32::MAX as u64);
        let max_spec = mk_cmp_select_kernel("max-u32", CmpOp::Ge, 0);

        for (spec, edge_triples) in [
            (min_spec, u32_edge_triples()),
            (max_spec, u32_edge_triples()),
        ] {
            let mut vb = VcBuilder::new(true, false);
            vb.emit_par_kernel_obligations(&spec).unwrap();
            let bundle = vb.finish_bundle(&spec.name, 256).unwrap();

            assert_eq!(bundle.obligations.len(), 2);
            assert_eq!(bundle.obligations[0].oblig_kind, ObligKind::Associative);
            assert_eq!(bundle.obligations[1].oblig_kind, ObligKind::Identity);

            assert_universal_unsat(&bundle.obligations[1].vc, 256);
            assert_inputs_unsat(&bundle.obligations[0].vc, &edge_triples);
        }
    }

    #[test]
    fn test_rejects_wrong_identity_and_non_commutative_left_identity() {
        let bad_id = mk_bin_kernel("bad-add-id", LaneWidth::U32, BinOp::AddU32, Some(1));
        let mut vb = VcBuilder::new(true, false);
        vb.emit_par_kernel_obligations(&bad_id).unwrap();
        let bundle = vb.finish_bundle(&bad_id.name, 256).unwrap();
        let cex = expect_counterexample(&bundle.obligations[1].vc, &[0]);
        assert_eq!(cex[0], 0);
        assert_ne!((1u32).wrapping_add(cex[0] as u32), cex[0] as u32);

        let sub_id = ParKernelSpec {
            name: "sub-wrap-u32".into(),
            decl_line: 30,
            width: LaneWidth::U32,
            is_ring_0: true,
            has_mut_param: false,
            has_requires: false,
            no_trap: true,
            associative: false,
            identity: Some(0),
            param_a: A,
            param_b: B,
            out_var: OUT,
            body: vec![
                KernelStmt::SetVal {
                    dst: OUT,
                    expr: Ring0Expr::Var(A),
                },
                KernelStmt::MutOp {
                    line: 31,
                    op: BinOp::Sub,
                    target: OUT,
                    rhs: Ring0Expr::Var(B),
                },
            ],
        };
        let mut vb2 = VcBuilder::new(true, false);
        vb2.emit_par_kernel_obligations(&sub_id).unwrap();
        let b2 = vb2.finish_bundle(&sub_id.name, 256).unwrap();
        assert_eq!(b2.obligations[0].oblig_kind, ObligKind::TrapSubUnderflow);
        let trap_cex = expect_counterexample(&b2.obligations[0].vc, &[0, 1]);
        assert!(trap_cex[0] < trap_cex[1]);
    }

    #[test]
    fn test_rejects_non_associative_rol_mix_u32_with_counterexample() {
        let spec = ParKernelSpec {
            name: "rol-mix-u32".into(),
            decl_line: 40,
            width: LaneWidth::U32,
            is_ring_0: true,
            has_mut_param: false,
            has_requires: false,
            no_trap: true,
            associative: true,
            identity: None,
            param_a: A,
            param_b: B,
            out_var: OUT,
            body: vec![
                KernelStmt::SetVal {
                    dst: OUT,
                    expr: Ring0Expr::Var(A),
                },
                KernelStmt::MutOp {
                    line: 41,
                    op: BinOp::AddU32,
                    target: OUT,
                    rhs: Ring0Expr::Var(B),
                },
                KernelStmt::MutOp {
                    line: 42,
                    op: BinOp::RolU32,
                    target: OUT,
                    rhs: Ring0Expr::Const(1),
                },
            ],
        };
        let mut vb = VcBuilder::new(true, false);
        vb.emit_par_kernel_obligations(&spec).unwrap();
        let bundle = vb.finish_bundle(&spec.name, 256).unwrap();

        assert_eq!(bundle.obligations.len(), 1);
        assert_eq!(bundle.obligations[0].oblig_kind, ObligKind::Associative);

        let cex = expect_counterexample(&bundle.obligations[0].vc, &[1, 0, 0]);
        let op = |x: u32, y: u32| x.wrapping_add(y).rotate_left(1);
        let lhs = op(op(cex[0] as u32, cex[1] as u32), cex[2] as u32);
        let rhs = op(cex[0] as u32, op(cex[1] as u32, cex[2] as u32));
        assert_ne!(lhs, rhs);
    }

    #[test]
    fn test_checked_add_on_u32_fails_trap_add_overflow() {
        // Checked `a + b` on LaneWidth::U32 now fails immediately at the intermediate 32-bit
        // overflow obligation (`ObligKind::TrapAddOverflow`).
        let spec = mk_bin_kernel("checked-add-u32", LaneWidth::U32, BinOp::Add, Some(0));
        let mut vb = VcBuilder::new(true, false);
        vb.emit_par_kernel_obligations(&spec).unwrap();
        let bundle = vb.finish_bundle(&spec.name, 256).unwrap();

        let ovf_ob = bundle
            .obligations
            .iter()
            .find(|ob| ob.oblig_kind == ObligKind::TrapAddOverflow)
            .expect("expected TrapAddOverflow obligation for checked Add on LaneWidth::U32");

        let cex = expect_counterexample(&ovf_ob.vc, &[u32::MAX as u64, 1]);
        assert!(cex[0] + cex[1] > u32::MAX as u64);
    }

    #[test]
    fn test_u32_intermediate_add_overflow_and_shift32_are_caught() {
        let mid_u32 = ParKernelSpec {
            name: "bad-mid-u32".into(),
            decl_line: 50,
            width: LaneWidth::U32,
            is_ring_0: true,
            has_mut_param: false,
            has_requires: false,
            no_trap: true,
            associative: false,
            identity: None,
            param_a: A,
            param_b: B,
            out_var: OUT,
            body: vec![KernelStmt::SetVal {
                dst: OUT,
                expr: Ring0Expr::Bin {
                    line: 51,
                    op: BinOp::Shr,
                    lhs: Box::new(Ring0Expr::Bin {
                        line: 51,
                        op: BinOp::Add,
                        lhs: Box::new(Ring0Expr::Var(A)),
                        rhs: Box::new(Ring0Expr::Var(B)),
                    }),
                    rhs: Box::new(Ring0Expr::Const(1)),
                },
            }],
        };
        let mut vb = VcBuilder::new(true, false);
        vb.emit_par_kernel_obligations(&mid_u32).unwrap();
        let bundle = vb.finish_bundle(&mid_u32.name, 256).unwrap();

        assert_eq!(bundle.obligations.len(), 1);
        assert_eq!(bundle.obligations[0].oblig_kind, ObligKind::TrapAddOverflow);
        let cex = expect_counterexample(&bundle.obligations[0].vc, &[u32::MAX as u64, 1]);
        assert!(cex[0] + cex[1] > u32::MAX as u64);

        let bad_shr = ParKernelSpec {
            name: "bad-shr32".into(),
            decl_line: 60,
            width: LaneWidth::U32,
            is_ring_0: true,
            has_mut_param: false,
            has_requires: false,
            no_trap: true,
            associative: false,
            identity: None,
            param_a: A,
            param_b: B,
            out_var: OUT,
            body: vec![KernelStmt::SetVal {
                dst: OUT,
                expr: Ring0Expr::Bin {
                    line: 61,
                    op: BinOp::Shr,
                    lhs: Box::new(Ring0Expr::Var(A)),
                    rhs: Box::new(Ring0Expr::Const(32)),
                },
            }],
        };
        let mut vb2 = VcBuilder::new(true, false);
        vb2.emit_par_kernel_obligations(&bad_shr).unwrap();
        let b2 = vb2.finish_bundle(&bad_shr.name, 256).unwrap();
        assert_eq!(b2.obligations[0].oblig_kind, ObligKind::TrapShiftRange);
        let _ = expect_counterexample(&b2.obligations[0].vc, &[1, 0]);
    }

    #[test]
    fn test_rejects_ineligible_kernel_specs() {
        let base = mk_bin_kernel("k", LaneWidth::U32, BinOp::AddU32, Some(0));

        let mut vb = VcBuilder::new(true, false);
        assert_eq!(
            vb.emit_par_kernel_obligations(&ParKernelSpec {
                is_ring_0: false,
                ..base.clone()
            }),
            Err(KernelContractError::NotRing0)
        );
        assert_eq!(
            vb.emit_par_kernel_obligations(&ParKernelSpec {
                has_mut_param: true,
                ..base.clone()
            }),
            Err(KernelContractError::HasMutParam)
        );
        assert_eq!(
            vb.emit_par_kernel_obligations(&ParKernelSpec {
                has_requires: true,
                ..base.clone()
            }),
            Err(KernelContractError::DisallowedRequires)
        );
        assert_eq!(
            vb.emit_par_kernel_obligations(&ParKernelSpec {
                no_trap: false,
                ..base.clone()
            }),
            Err(KernelContractError::RequiresNoTrap)
        );
        assert_eq!(
            vb.emit_par_kernel_obligations(&ParKernelSpec {
                identity: Some((u32::MAX as u64) + 1),
                ..base
            }),
            Err(KernelContractError::IdentityOutOfLaneRange {
                width: LaneWidth::U32,
                init: (u32::MAX as u64) + 1,
            })
        );
    }
}

#[cfg(test)]
mod full_stmt_vcgen_tests {
    use super::*;
    use crate::verify::verify_obligation;
    use kres_bitblast::{blast_refutation, BlastLimits, CnfFormula};

    const V_A: VarId = VarId(0);
    const V_B: VarId = VarId(1);
    const V_OUT: VarId = VarId(2);
    const V_FUEL: VarId = VarId(3);
    const V_ACC: VarId = VarId(4);

    fn var(v: VarId) -> Ring0Expr {
        Ring0Expr::Var(v)
    }
    fn c(v: u64) -> Ring0Expr {
        Ring0Expr::Const(v)
    }
    fn bin(line: u32, op: BinOp, l: Ring0Expr, r: Ring0Expr) -> Ring0Expr {
        Ring0Expr::Bin {
            line,
            op,
            lhs: Box::new(l),
            rhs: Box::new(r),
        }
    }

    fn farkas_tape(pairs: &[(u32, u64)]) -> Vec<u8> {
        let mut t = Vec::new();
        t.push(0x01); // OP_FARKAS
        t.extend_from_slice(&(pairs.len() as u16).to_le_bytes());
        for &(fid, w) in pairs {
            t.extend_from_slice(&fid.to_le_bytes());
            t.extend_from_slice(&w.to_le_bytes());
        }
        t
    }

    fn check_concrete_inputs(vc: &ObligationVc, inputs: &[u64]) -> bool {
        let cnf: CnfFormula = blast_refutation(vc, BlastLimits::default()).unwrap();
        let mut clauses = cnf.clauses.clone();
        for (i, &val) in inputs.iter().enumerate() {
            for bit in 0..64 {
                let v = cnf.sym_bits[i][bit];
                clauses.push(vec![if ((val >> bit) & 1) != 0 { v } else { -v }]);
            }
        }
        let mut assign = vec![0i8; (cnf.num_vars as usize) + 1];
        loop {
            let mut progressed = false;
            for cl in &clauses {
                let mut sat = false;
                let mut open = 0u8;
                let mut unit = 0i32;
                for &lit in cl {
                    let s = assign[lit.unsigned_abs() as usize];
                    let val = if lit > 0 { s } else { -s };
                    if val == 1 {
                        sat = true;
                        break;
                    } else if val == 0 {
                        if open == 0 {
                            unit = lit;
                            open = 1;
                        } else if lit != unit {
                            open = 2;
                            break;
                        }
                    }
                }
                if sat {
                    continue;
                }
                if open == 0 {
                    return true;
                }
                if open == 1 {
                    assign[unit.unsigned_abs() as usize] = if unit > 0 { 1 } else { -1 };
                    progressed = true;
                }
            }
            if !progressed {
                return false;
            }
        }
    }

    #[test]
    fn test_looping_unroll_with_fuel_and_early_break() {
        let fn_def = Ring0FnDef {
            name: "unroll-break".into(),
            decl_line: 1,
            is_ring_0: true,
            no_trap: true,
            in_param: None,
            in2_param: None,
            mut_param: None,
            out_param: Some(V_OUT),
            fuel_param: Some(V_FUEL),
            requires: vec![bin(2, BinOp::Cmp(CmpOp::Ge), var(V_FUEL), c(4))],
            ensures: vec![bin(3, BinOp::Cmp(CmpOp::Eq), var(V_OUT), c(2))],
            body: vec![
                Ring0Stmt::SetVal {
                    dst: V_OUT,
                    expr: c(0),
                },
                Ring0Stmt::Looping {
                    line: 5,
                    trip_count: Some(4),
                    fuel_var: Some(V_FUEL),
                    invariant: None,
                    body: vec![
                        Ring0Stmt::If {
                            cond: bin(6, BinOp::Cmp(CmpOp::Eq), var(V_OUT), c(2)),
                            then_body: vec![Ring0Stmt::Break { line: 7 }],
                            else_body: vec![],
                        },
                        Ring0Stmt::MutOp {
                            line: 8,
                            op: BinOp::Add,
                            target: V_OUT,
                            rhs: c(1),
                        },
                    ],
                },
            ],
        };

        let mut vb = VcBuilder::new(true, true);
        vb.emit_fn_obligations(&fn_def, &BTreeMap::new()).unwrap();
        let bundle = vb.finish_bundle(&fn_def.name, 256).unwrap();

        assert!(bundle
            .obligations
            .iter()
            .any(|o| o.oblig_kind == ObligKind::TrapFuelExhausted));
        assert!(bundle
            .obligations
            .iter()
            .any(|o| o.oblig_kind == ObligKind::Ensures));

        for ob in &bundle.obligations {
            for fuel in [4u64, 10, 1000] {
                assert!(
                    check_concrete_inputs(&ob.vc, &[fuel]),
                    "obligation {:?} failed at fuel={fuel}",
                    ob.oblig_kind
                );
            }
        }
    }

    #[test]
    fn test_looping_invariant_induction_and_missing_invariant_error() {
        let inv = bin(
            10,
            BinOp::And,
            bin(
                10,
                BinOp::Cmp(CmpOp::Eq),
                bin(10, BinOp::Add, var(V_ACC), var(V_B)),
                var(V_A),
            ),
            bin(10, BinOp::Cmp(CmpOp::Le), var(V_B), var(V_FUEL)),
        );

        let fn_def = Ring0FnDef {
            name: "countdown-sum".into(),
            decl_line: 1,
            is_ring_0: true,
            no_trap: true,
            in_param: Some(V_A),
            in2_param: None,
            mut_param: None,
            out_param: Some(V_OUT),
            fuel_param: Some(V_FUEL),
            requires: vec![
                bin(2, BinOp::Cmp(CmpOp::Le), var(V_A), var(V_FUEL)),
                bin(2, BinOp::Cmp(CmpOp::Le), var(V_A), c(1000)),
            ],
            ensures: vec![bin(3, BinOp::Cmp(CmpOp::Eq), var(V_OUT), var(V_A))],
            body: vec![
                Ring0Stmt::SetVal {
                    dst: V_ACC,
                    expr: c(0),
                },
                Ring0Stmt::SetVal {
                    dst: V_B,
                    expr: var(V_A),
                },
                Ring0Stmt::Looping {
                    line: 10,
                    trip_count: None,
                    fuel_var: Some(V_FUEL),
                    invariant: Some(inv),
                    body: vec![
                        Ring0Stmt::If {
                            cond: bin(11, BinOp::Cmp(CmpOp::Eq), var(V_B), c(0)),
                            then_body: vec![Ring0Stmt::Break { line: 12 }],
                            else_body: vec![],
                        },
                        Ring0Stmt::MutOp {
                            line: 13,
                            op: BinOp::Sub,
                            target: V_B,
                            rhs: c(1),
                        },
                        Ring0Stmt::MutOp {
                            line: 14,
                            op: BinOp::Add,
                            target: V_ACC,
                            rhs: c(1),
                        },
                    ],
                },
                Ring0Stmt::SetVal {
                    dst: V_OUT,
                    expr: var(V_ACC),
                },
            ],
        };

        let mut vb = VcBuilder::new(true, true);
        vb.emit_fn_obligations(&fn_def, &BTreeMap::new()).unwrap();
        let bundle = vb.finish_bundle(&fn_def.name, 256).unwrap();

        let kinds: Vec<ObligKind> = bundle.obligations.iter().map(|o| o.oblig_kind).collect();
        assert!(kinds.contains(&ObligKind::LoopInvInit), "{kinds:?}");
        assert!(kinds.contains(&ObligKind::LoopInvPreserve), "{kinds:?}");
        assert!(kinds.contains(&ObligKind::Ensures), "{kinds:?}");

        let ens_ob = bundle
            .obligations
            .iter()
            .find(|o| o.oblig_kind == ObligKind::Ensures)
            .unwrap();
        assert!(check_concrete_inputs(&ens_ob.vc, &[50, 100, 0, 50, 50]));

        let mut bad = fn_def.clone();
        if let Ring0Stmt::Looping { invariant, .. } = &mut bad.body[2] {
            *invariant = None;
        }
        let mut vb_bad = VcBuilder::new(true, true);
        assert_eq!(
            vb_bad.emit_fn_obligations(&bad, &BTreeMap::new()),
            Err(VcGenError::MissingLoopInvariant { line: 10 })
        );
    }

    #[test]
    fn test_match_enum_tag_range_farkas_and_default_arm() {
        let mk_match_fn = |with_req: bool, with_default: bool| Ring0FnDef {
            name: "decode-tag".into(),
            decl_line: 20,
            is_ring_0: true,
            no_trap: true,
            in_param: Some(V_A),
            in2_param: None,
            mut_param: None,
            out_param: Some(V_OUT),
            fuel_param: None,
            requires: if with_req {
                vec![bin(21, BinOp::Cmp(CmpOp::Lt), var(V_A), c(3))]
            } else {
                vec![]
            },
            ensures: vec![bin(22, BinOp::Cmp(CmpOp::Ge), var(V_OUT), c(10))],
            body: vec![Ring0Stmt::Match {
                line: 23,
                scrutinee: var(V_A),
                enum_variant_count: 3,
                arms: vec![
                    MatchArm {
                        tag: 0,
                        body: vec![Ring0Stmt::SetVal {
                            dst: V_OUT,
                            expr: c(10),
                        }],
                    },
                    MatchArm {
                        tag: 1,
                        body: vec![Ring0Stmt::SetVal {
                            dst: V_OUT,
                            expr: c(20),
                        }],
                    },
                    MatchArm {
                        tag: 2,
                        body: vec![Ring0Stmt::SetVal {
                            dst: V_OUT,
                            expr: c(30),
                        }],
                    },
                ],
                default_arm: if with_default {
                    Some(vec![Ring0Stmt::SetVal {
                        dst: V_OUT,
                        expr: c(99),
                    }])
                } else {
                    None
                },
            }],
        };

        let mut vb = VcBuilder::new(true, false);
        vb.emit_fn_obligations(&mk_match_fn(true, false), &BTreeMap::new())
            .unwrap();
        let b = vb.finish_bundle("decode-tag", 256).unwrap();
        assert_eq!(b.obligations[0].oblig_kind, ObligKind::TrapEnumTagRange);
        assert_eq!(
            verify_obligation(&b.obligations[0].vc, 0x01, &farkas_tape(&[(0, 1), (1, 1)])),
            Ok(())
        );
        assert_eq!(b.obligations[1].oblig_kind, ObligKind::Ensures);
        for tag in [0u64, 1, 2] {
            assert!(check_concrete_inputs(&b.obligations[1].vc, &[tag]));
        }

        let mut vb_bad = VcBuilder::new(true, false);
        vb_bad
            .emit_fn_obligations(&mk_match_fn(false, false), &BTreeMap::new())
            .unwrap();
        let b_bad = vb_bad.finish_bundle("decode-tag-bad", 256).unwrap();
        assert_eq!(b_bad.obligations[0].oblig_kind, ObligKind::TrapEnumTagRange);
        assert!(!check_concrete_inputs(&b_bad.obligations[0].vc, &[3]));

        let mut vb_def = VcBuilder::new(true, false);
        vb_def
            .emit_fn_obligations(&mk_match_fn(false, true), &BTreeMap::new())
            .unwrap();
        let b_def = vb_def.finish_bundle("decode-tag-def", 256).unwrap();
        assert!(b_def
            .obligations
            .iter()
            .all(|o| o.oblig_kind != ObligKind::TrapEnumTagRange));
        assert!(check_concrete_inputs(&b_def.obligations[0].vc, &[999]));
    }

    #[test]
    fn test_def_fn_callee_contracts_and_no_trap_gating() {
        let mut callees = BTreeMap::new();
        callees.insert(
            "safe-mid".into(),
            CalleeContract {
                name: "safe-mid".into(),
                is_ring_0: true,
                no_trap: true,
                in_param: Some(V_A),
                in2_param: Some(V_B),
                mut_param: None,
                out_param: Some(V_OUT),
                fuel_param: None,
                max_fuel_cost: None,
                requires: vec![bin(1, BinOp::Cmp(CmpOp::Le), var(V_A), var(V_B))],
                ensures: vec![
                    bin(2, BinOp::Cmp(CmpOp::Ge), var(V_OUT), var(V_A)),
                    bin(2, BinOp::Cmp(CmpOp::Le), var(V_OUT), var(V_B)),
                ],
                inline_body: None,
            },
        );
        callees.insert(
            "trappy-fn".into(),
            CalleeContract {
                name: "trappy-fn".into(),
                is_ring_0: true,
                no_trap: false,
                in_param: Some(V_A),
                in2_param: None,
                mut_param: None,
                out_param: Some(V_OUT),
                fuel_param: None,
                max_fuel_cost: None,
                requires: vec![],
                ensures: vec![bin(1, BinOp::Cmp(CmpOp::Ge), var(V_OUT), var(V_A))],
                inline_body: None,
            },
        );

        let caller = Ring0FnDef {
            name: "mid-wrapper".into(),
            decl_line: 30,
            is_ring_0: true,
            no_trap: true,
            in_param: Some(V_A),
            in2_param: Some(V_B),
            mut_param: None,
            out_param: Some(V_OUT),
            fuel_param: None,
            requires: vec![bin(31, BinOp::Cmp(CmpOp::Le), var(V_A), var(V_B))],
            ensures: vec![bin(32, BinOp::Cmp(CmpOp::Le), var(V_OUT), var(V_B))],
            body: vec![Ring0Stmt::Call {
                line: 33,
                callee: "safe-mid".into(),
                in_arg: Some(var(V_A)),
                in2_arg: Some(var(V_B)),
                mut_arg: None,
                out_var: Some(V_OUT),
                fuel_var: None,
            }],
        };

        let mut vb = VcBuilder::new(true, false);
        vb.emit_fn_obligations(&caller, &callees).unwrap();
        let bundle = vb.finish_bundle(&caller.name, 256).unwrap();

        assert_eq!(bundle.obligations.len(), 2);
        assert_eq!(bundle.obligations[0].oblig_kind, ObligKind::CalleeRequires);
        assert_eq!(bundle.obligations[1].oblig_kind, ObligKind::Ensures);

        assert_eq!(
            verify_obligation(&bundle.obligations[0].vc, 0x01, &farkas_tape(&[(0, 1), (1, 1)])),
            Ok(())
        );
        assert!(check_concrete_inputs(&bundle.obligations[1].vc, &[10, 20, 15]));

        let bad_caller = Ring0FnDef {
            name: "bad-wrapper".into(),
            decl_line: 40,
            is_ring_0: true,
            no_trap: true,
            in_param: Some(V_A),
            in2_param: None,
            mut_param: None,
            out_param: Some(V_OUT),
            fuel_param: None,
            requires: vec![],
            ensures: vec![],
            body: vec![Ring0Stmt::Call {
                line: 41,
                callee: "trappy-fn".into(),
                in_arg: Some(var(V_A)),
                in2_arg: None,
                mut_arg: None,
                out_var: Some(V_OUT),
                fuel_var: None,
            }],
        };
        let mut vb_bad = VcBuilder::new(true, false);
        assert_eq!(
            vb_bad.emit_fn_obligations(&bad_caller, &callees),
            Err(VcGenError::CalleeNotNoTrap {
                line: 41,
                callee: "trappy-fn".into(),
            })
        );
    }
}

// ===========================================================================
// AST -> VC-Gen & WGSL Kernel Bridge
// ===========================================================================

use crate::ast::{
    BinOp as AstBinOp, CompileError, EnumDef, Expr as AstExpr, FnDef, Program, Stmt as AstStmt,
};
use crate::parser::lookup_par_verb;
use crate::proof_gate::ContractedFn;

struct VarInterner {
    map: BTreeMap<String, VarId>,
    next: u32,
}

impl VarInterner {
    fn new() -> Self {
        Self {
            map: BTreeMap::new(),
            next: 0,
        }
    }

    fn intern(&mut self, name: &str) -> VarId {
        if let Some(&id) = self.map.get(name) {
            return id;
        }
        let id = VarId(self.next);
        self.next += 1;
        self.map.insert(name.to_owned(), id);
        id
    }

    fn lookup(&self, name: &str) -> Option<VarId> {
        self.map.get(name).copied()
    }
}

fn map_ast_binop(op: AstBinOp) -> BinOp {
    match op {
        AstBinOp::Add => BinOp::Add,
        AstBinOp::Sub => BinOp::Sub,
        AstBinOp::Mul => BinOp::Mul,
        AstBinOp::Div => BinOp::Div,
        AstBinOp::Rem => BinOp::Rem,
        AstBinOp::BitAnd => BinOp::BitAnd,
        AstBinOp::BitOr => BinOp::BitOr,
        AstBinOp::BitXor => BinOp::BitXor,
        AstBinOp::Shl => BinOp::Shl,
        AstBinOp::Shr => BinOp::Shr,
        AstBinOp::Eq => BinOp::Cmp(CmpOp::Eq),
        AstBinOp::Ne => BinOp::Cmp(CmpOp::Ne),
        AstBinOp::Lt => BinOp::Cmp(CmpOp::Lt),
        AstBinOp::Le => BinOp::Cmp(CmpOp::Le),
        AstBinOp::Gt => BinOp::Cmp(CmpOp::Gt),
        AstBinOp::Ge => BinOp::Cmp(CmpOp::Ge),
        AstBinOp::And => BinOp::And,
        AstBinOp::Or => BinOp::Or,
    }
}

fn lower_ast_expr(
    expr: &AstExpr,
    line: usize,
    vars: &mut VarInterner,
    enums: &BTreeMap<String, EnumDef>,
) -> Result<Ring0Expr, CompileError> {
    match expr {
        AstExpr::Int(v) => Ok(Ring0Expr::Const(*v)),
        AstExpr::Ident(name) => Ok(Ring0Expr::Var(vars.intern(name))),
        AstExpr::Field { base, field } => {
            let en = enums.get(base).ok_or_else(|| CompileError::UnknownEnum {
                line,
                name: base.clone(),
            })?;
            let var = en.find_variant(field).ok_or_else(|| CompileError::UnknownVariant {
                line,
                enum_name: base.clone(),
                variant: field.clone(),
            })?;
            Ok(Ring0Expr::Const(var.tag))
        }
        AstExpr::BinOp { op, lhs, rhs } => Ok(Ring0Expr::Bin {
            line: line as u32,
            op: map_ast_binop(*op),
            lhs: Box::new(lower_ast_expr(lhs, line, vars, enums)?),
            rhs: Box::new(lower_ast_expr(rhs, line, vars, enums)?),
        }),
        other => Err(CompileError::Parse {
            line,
            msg: format!("unsupported expression in ring 0 VC-Gen: {other:?}"),
        }),
    }
}

fn lower_ast_stmts(
    stmts: &[AstStmt],
    vars: &mut VarInterner,
    enums: &BTreeMap<String, EnumDef>,
    fn_names: &BTreeSet<String>,
) -> Result<Vec<Ring0Stmt>, CompileError> {
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        match stmt {
            AstStmt::Abort { line } => out.push(Ring0Stmt::Abort { line: *line as u32 }),
            AstStmt::Break { line } => out.push(Ring0Stmt::Break { line: *line as u32 }),
            AstStmt::If {
                line,
                cond,
                then_body,
                else_body,
            } => {
                out.push(Ring0Stmt::If {
                    cond: lower_ast_expr(cond, *line, vars, enums)?,
                    then_body: lower_ast_stmts(then_body, vars, enums, fn_names)?,
                    else_body: lower_ast_stmts(else_body, vars, enums, fn_names)?,
                });
            }
            AstStmt::Match {
                line,
                subject,
                arms,
            } => {
                let mut enum_variant_count = 0u64;
                let mut lowered_arms = Vec::with_capacity(arms.len());
                for arm in arms {
                    let mut tag = None;
                    if let Some(en_name) = &arm.enum_name {
                        if let Some(en) = enums.get(en_name) {
                            enum_variant_count = en.variants.len() as u64;
                            if let Some(v) = en.find_variant(&arm.variant) {
                                tag = Some(v.tag);
                            }
                        }
                    } else {
                        for en in enums.values() {
                            if let Some(v) = en.find_variant(&arm.variant) {
                                enum_variant_count = en.variants.len() as u64;
                                tag = Some(v.tag);
                                break;
                            }
                        }
                    }
                    let tag = tag.ok_or_else(|| CompileError::Parse {
                        line: arm.line,
                        msg: format!("cannot resolve enum variant `{}` for VC-Gen", arm.variant),
                    })?;
                    lowered_arms.push(MatchArm {
                        tag,
                        body: lower_ast_stmts(&arm.body, vars, enums, fn_names)?,
                    });
                }
                out.push(Ring0Stmt::Match {
                    line: *line as u32,
                    scrutinee: lower_ast_expr(subject, *line, vars, enums)?,
                    enum_variant_count,
                    arms: lowered_arms,
                    default_arm: None,
                });
            }
            AstStmt::VerbCall {
                line,
                verb,
                cases,
                body,
            } => {
                let l = *line as u32;
                match verb.as_str() {
                    "set-val" => {
                        let rhs = cases.genitive.as_ref().ok_or_else(|| CompileError::MissingCase {
                            line: *line,
                            verb: verb.clone(),
                            case: crate::ast::Case::Genitive,
                        })?;
                        let dst_name = cases.dative.as_deref().ok_or_else(|| {
                            CompileError::MissingCase {
                                line: *line,
                                verb: verb.clone(),
                                case: crate::ast::Case::Dative,
                            }
                        })?;
                        let expr = lower_ast_expr(rhs, *line, vars, enums)?;
                        let dst = vars.intern(dst_name);
                        out.push(Ring0Stmt::SetVal { dst, expr });
                    }
                    "add-val" | "sub-val" | "mul-val" | "div-val" | "add-u32" | "rol-u32"
                    | "xor-state" => {
                        let target_name = cases.accusative.as_deref().ok_or_else(|| {
                            CompileError::MissingCase {
                                line: *line,
                                verb: verb.clone(),
                                case: crate::ast::Case::Accusative,
                            }
                        })?;
                        let rhs = cases.genitive.as_ref().ok_or_else(|| CompileError::MissingCase {
                            line: *line,
                            verb: verb.clone(),
                            case: crate::ast::Case::Genitive,
                        })?;
                        let op = match verb.as_str() {
                            "add-val" => BinOp::Add,
                            "sub-val" => BinOp::Sub,
                            "mul-val" => BinOp::Mul,
                            "div-val" => BinOp::Div,
                            "add-u32" => BinOp::AddU32,
                            "rol-u32" => BinOp::RolU32,
                            "xor-state" => BinOp::BitXor,
                            _ => unreachable!(),
                        };
                        let target = vars.intern(target_name);
                        let rhs = lower_ast_expr(rhs, *line, vars, enums)?;
                        out.push(Ring0Stmt::MutOp {
                            line: l,
                            op,
                            target,
                            rhs,
                        });
                    }
                    "diff" => {
                        let a = cases.from.as_ref().or(cases.genitive.as_ref()).ok_or_else(|| {
                            CompileError::MissingCase {
                                line: *line,
                                verb: verb.clone(),
                                case: crate::ast::Case::AblativeFrom,
                            }
                        })?;
                        let b = cases.against.as_ref().ok_or_else(|| CompileError::MissingCase {
                            line: *line,
                            verb: verb.clone(),
                            case: crate::ast::Case::AblativeAgainst,
                        })?;
                        let dst_name = cases.dative.as_deref().ok_or_else(|| {
                            CompileError::MissingCase {
                                line: *line,
                                verb: verb.clone(),
                                case: crate::ast::Case::Dative,
                            }
                        })?;
                        let ea = lower_ast_expr(a, *line, vars, enums)?;
                        let eb = lower_ast_expr(b, *line, vars, enums)?;
                        let dst = vars.intern(dst_name);
                        out.push(Ring0Stmt::If {
                            cond: Ring0Expr::Bin {
                                line: l,
                                op: BinOp::Cmp(CmpOp::Ge),
                                lhs: Box::new(ea.clone()),
                                rhs: Box::new(eb.clone()),
                            },
                            then_body: vec![Ring0Stmt::SetVal {
                                dst,
                                expr: Ring0Expr::Bin {
                                    line: l,
                                    op: BinOp::Sub,
                                    lhs: Box::new(ea.clone()),
                                    rhs: Box::new(eb.clone()),
                                },
                            }],
                            else_body: vec![Ring0Stmt::SetVal {
                                dst,
                                expr: Ring0Expr::Bin {
                                    line: l,
                                    op: BinOp::Sub,
                                    lhs: Box::new(eb),
                                    rhs: Box::new(ea),
                                },
                            }],
                        });
                    }
                    "looping" => {
                        let count_expr = cases.genitive.as_ref().ok_or_else(|| {
                            CompileError::MissingCase {
                                line: *line,
                                verb: verb.clone(),
                                case: crate::ast::Case::Genitive,
                            }
                        })?;
                        let trip_count = match count_expr {
                            AstExpr::Int(k) => Some(*k),
                            _ => None,
                        };
                        let fuel_var = cases.nominative.as_deref().map(|n| vars.intern(n));
                        let invariant = match &cases.invariant {
                            Some(e) => Some(lower_ast_expr(e, *line, vars, enums)?),
                            None => None,
                        };
                        let loop_body = body.as_deref().unwrap_or(&[]);
                        out.push(Ring0Stmt::Looping {
                            line: l,
                            trip_count,
                            fuel_var,
                            invariant,
                            body: lower_ast_stmts(loop_body, vars, enums, fn_names)?,
                        });
                    }
                    other if fn_names.contains(other) => {
                        let in_arg = match cases.from.as_ref().or(cases.genitive.as_ref()) {
                            Some(e) => Some(lower_ast_expr(e, *line, vars, enums)?),
                            None => None,
                        };
                        let in2_arg = match cases.against.as_ref() {
                            Some(e) => Some(lower_ast_expr(e, *line, vars, enums)?),
                            None => None,
                        };
                        let mut_arg = cases.accusative.as_deref().map(|n| vars.intern(n));
                        let out_var = cases.dative.as_deref().map(|n| vars.intern(n));
                        let fuel_var = cases.nominative.as_deref().map(|n| vars.intern(n));
                        out.push(Ring0Stmt::Call {
                            line: l,
                            callee: other.to_owned(),
                            in_arg,
                            in2_arg,
                            mut_arg,
                            out_var,
                            fuel_var,
                        });
                    }
                    other => {
                        return Err(CompileError::Parse {
                            line: *line,
                            msg: format!("verb `{other}` is not supported in ring 0 VC-Gen"),
                        });
                    }
                }
            }
            other => {
                return Err(CompileError::Parse {
                    line: 0,
                    msg: format!("statement not supported in ring 0 VC-Gen: {other:?}"),
                });
            }
        }
    }
    Ok(out)
}

fn lower_kernel_stmts(
    stmts: &[AstStmt],
    vars: &mut VarInterner,
    enums: &BTreeMap<String, EnumDef>,
) -> Result<Vec<KernelStmt>, CompileError> {
    let mut out = Vec::with_capacity(stmts.len());
    for stmt in stmts {
        match stmt {
            AstStmt::If {
                line,
                cond,
                then_body,
                else_body,
            } => {
                out.push(KernelStmt::If {
                    cond: lower_ast_expr(cond, *line, vars, enums)?,
                    then_body: lower_kernel_stmts(then_body, vars, enums)?,
                    else_body: lower_kernel_stmts(else_body, vars, enums)?,
                });
            }
            AstStmt::VerbCall {
                line, verb, cases, ..
            } => match verb.as_str() {
                "set-val" => {
                    let rhs = cases.genitive.as_ref().ok_or_else(|| CompileError::MissingCase {
                        line: *line,
                        verb: verb.clone(),
                        case: crate::ast::Case::Genitive,
                    })?;
                    let dst_name = cases.dative.as_deref().ok_or_else(|| {
                        CompileError::MissingCase {
                            line: *line,
                            verb: verb.clone(),
                            case: crate::ast::Case::Dative,
                        }
                    })?;
                    let expr = lower_ast_expr(rhs, *line, vars, enums)?;
                    let dst = vars.intern(dst_name);
                    out.push(KernelStmt::SetVal { dst, expr });
                }
                "add-val" | "sub-val" | "mul-val" | "div-val" | "add-u32" | "rol-u32"
                | "xor-state" => {
                    let target_name = cases.accusative.as_deref().ok_or_else(|| {
                        CompileError::MissingCase {
                            line: *line,
                            verb: verb.clone(),
                            case: crate::ast::Case::Accusative,
                        }
                    })?;
                    let rhs = cases.genitive.as_ref().ok_or_else(|| CompileError::MissingCase {
                        line: *line,
                        verb: verb.clone(),
                        case: crate::ast::Case::Genitive,
                    })?;
                    let op = match verb.as_str() {
                        "add-val" => BinOp::Add,
                        "sub-val" => BinOp::Sub,
                        "mul-val" => BinOp::Mul,
                        "div-val" => BinOp::Div,
                        "add-u32" => BinOp::AddU32,
                        "rol-u32" => BinOp::RolU32,
                        "xor-state" => BinOp::BitXor,
                        _ => unreachable!(),
                    };
                    let target = vars.intern(target_name);
                    let rhs = lower_ast_expr(rhs, *line, vars, enums)?;
                    out.push(KernelStmt::MutOp {
                        line: *line as u32,
                        op,
                        target,
                        rhs,
                    });
                }
                other => {
                    return Err(CompileError::Parse {
                        line: *line,
                        msg: format!("verb `{other}` is not supported in parallel kernel VC-Gen"),
                    });
                }
            },
            other => {
                return Err(CompileError::Parse {
                    line: 0,
                    msg: format!("statement not supported in parallel kernel VC-Gen: {other:?}"),
                });
            }
        }
    }
    Ok(out)
}

fn collect_u32_kernel_names_in_stmts(stmts: &[AstStmt], out: &mut BTreeSet<String>) {
    for stmt in stmts {
        match stmt {
            AstStmt::VerbCall {
                verb, cases, body, ..
            } => {
                if let Some(spec) = lookup_par_verb(verb) {
                    if spec.width == crate::par_ir::LaneWidth::U32 {
                        if let Some(AstExpr::Ident(kname)) = &cases.genitive {
                            out.insert(kname.clone());
                        }
                    }
                }
                if let Some(b) = body {
                    collect_u32_kernel_names_in_stmts(b, out);
                }
            }
            AstStmt::If {
                then_body,
                else_body,
                ..
            }
            | AstStmt::IfNo {
                then_body,
                else_body,
                ..
            } => {
                collect_u32_kernel_names_in_stmts(then_body, out);
                collect_u32_kernel_names_in_stmts(else_body, out);
            }
            AstStmt::Match { arms, .. } => {
                for arm in arms {
                    collect_u32_kernel_names_in_stmts(&arm.body, out);
                }
            }
            AstStmt::Assert { .. } | AstStmt::Abort { .. } | AstStmt::Break { .. } => {}
        }
    }
}

fn build_ring0_fn_def(
    f: &FnDef,
    eff_ring: u8,
    enums: &BTreeMap<String, EnumDef>,
    fn_names: &BTreeSet<String>,
) -> Result<(Ring0FnDef, VarInterner), CompileError> {
    let mut vars = VarInterner::new();
    let in_param = f.params.in_param.as_ref().map(|(n, _)| vars.intern(n));
    let in2_param = f.params.in2_param.as_ref().map(|(n, _)| vars.intern(n));
    let mut_param = f.params.mut_param.as_ref().map(|(n, _)| vars.intern(n));
    let out_param = f.params.out_param.as_ref().map(|(n, _)| vars.intern(n));
    let fuel_param = f.params.fuel_cap.as_ref().map(|(n, _)| vars.intern(n));
    let requires = f
        .contracts
        .requires
        .iter()
        .map(|e| lower_ast_expr(e, f.line, &mut vars, enums))
        .collect::<Result<Vec<_>, _>>()?;
    let ensures = f
        .contracts
        .ensures
        .iter()
        .map(|e| lower_ast_expr(e, f.line, &mut vars, enums))
        .collect::<Result<Vec<_>, _>>()?;
    let body = lower_ast_stmts(&f.body, &mut vars, enums, fn_names)?;
    let def = Ring0FnDef {
        name: f.name.clone(),
        decl_line: f.line as u32,
        is_ring_0: eff_ring == 0,
        no_trap: f.contracts.no_trap,
        in_param,
        in2_param,
        mut_param,
        out_param,
        fuel_param,
        requires,
        ensures,
        body,
    };
    Ok((def, vars))
}

/// Counts contracted `def-fn`s in a program without running VC-Gen.
pub fn count_contracted_fns(prog: &Program) -> usize {
    prog.fns.iter().filter(|f| f.contracts.has_any()).count()
}

/// Lowers every contracted `ring 0` `def-fn` in `prog` into a `ContractedFn` bundle
/// ready for `.kvc` emission or `proof_gate::run_proof_gate`.
pub fn collect_contracted_fns(
    prog: &Program,
    fn_rings: &[u8],
) -> Result<Vec<ContractedFn>, CompileError> {
    let contracted_any = prog.fns.iter().any(|f| f.contracts.has_any());
    if !contracted_any {
        return Ok(Vec::new());
    }

    let enums: BTreeMap<String, EnumDef> = prog
        .enums
        .iter()
        .map(|e| (e.name.clone(), e.clone()))
        .collect();
    let fn_names: BTreeSet<String> = prog.fns.iter().map(|f| f.name.clone()).collect();
    let mut u32_kernels = BTreeSet::new();
    collect_u32_kernel_names_in_stmts(&prog.stmts, &mut u32_kernels);
    for f in &prog.fns {
        collect_u32_kernel_names_in_stmts(&f.body, &mut u32_kernels);
    }

    // Build modular callee summaries for all ring 0 functions.
    let mut callees: BTreeMap<String, CalleeContract> = BTreeMap::new();
    for (i, f) in prog.fns.iter().enumerate() {
        let eff_ring = fn_rings.get(i).copied().unwrap_or(0);
        if eff_ring != 0 {
            continue;
        }
        if let Ok((def, _)) = build_ring0_fn_def(f, eff_ring, &enums, &fn_names) {
            let inline_body = if def.ensures.is_empty() && def.requires.is_empty() {
                Some(def.body.clone())
            } else {
                None
            };
            callees.insert(
                f.name.clone(),
                CalleeContract {
                    name: f.name.clone(),
                    is_ring_0: true,
                    no_trap: def.no_trap,
                    in_param: def.in_param,
                    in2_param: def.in2_param,
                    mut_param: def.mut_param,
                    out_param: def.out_param,
                    fuel_param: def.fuel_param,
                    max_fuel_cost: None,
                    requires: def.requires,
                    ensures: def.ensures,
                    inline_body,
                },
            );
        }
    }

    let mut out = Vec::new();
    for (i, f) in prog.fns.iter().enumerate() {
        if !f.contracts.has_any() {
            continue;
        }
        let eff_ring = fn_rings.get(i).copied().unwrap_or(0);
        if eff_ring != 0 {
            return Err(CompileError::RingViolation {
                line: f.line,
                fn_name: f.name.clone(),
                allowed_ring: 0,
                required_ring: eff_ring,
            });
        }

        let mut vb = VcBuilder::new(f.contracts.no_trap, f.params.fuel_cap.is_some());
        if f.contracts.associative || f.contracts.identity.is_some() {
            let mut vars = VarInterner::new();
            let param_a = f
                .params
                .in_param
                .as_ref()
                .map(|(n, _)| vars.intern(n))
                .ok_or_else(|| CompileError::Parse {
                    line: f.line,
                    msg: format!(
                        "associative kernel `{}` requires `from <a>` parameter",
                        f.name
                    ),
                })?;
            let param_b = f
                .params
                .in2_param
                .as_ref()
                .map(|(n, _)| vars.intern(n))
                .ok_or_else(|| CompileError::Parse {
                    line: f.line,
                    msg: format!(
                        "associative kernel `{}` requires `against <b>` parameter",
                        f.name
                    ),
                })?;
            let out_var = f
                .params
                .out_param
                .as_ref()
                .map(|(n, _)| vars.intern(n))
                .ok_or_else(|| CompileError::Parse {
                    line: f.line,
                    msg: format!(
                        "associative kernel `{}` requires `to <out>` parameter",
                        f.name
                    ),
                })?;
            let width = if u32_kernels.contains(&f.name) {
                LaneWidth::U32
            } else {
                LaneWidth::U64
            };
            let body = lower_kernel_stmts(&f.body, &mut vars, &enums)?;
            let spec = ParKernelSpec {
                name: f.name.clone(),
                decl_line: f.line as u32,
                width,
                is_ring_0: true,
                has_mut_param: f.params.mut_param.is_some(),
                has_requires: !f.contracts.requires.is_empty(),
                no_trap: f.contracts.no_trap,
                associative: f.contracts.associative,
                identity: f.contracts.identity,
                param_a,
                param_b,
                out_var,
                body,
            };
            vb.emit_par_kernel_obligations(&spec)
                .map_err(|e| CompileError::Parse {
                    line: f.line,
                    msg: format!("contract error on `{}`: {e}", f.name),
                })?;
            let _ = vars.lookup("");
        } else {
            let (fn_def, _) = build_ring0_fn_def(f, eff_ring, &enums, &fn_names)?;
            vb.emit_fn_obligations(&fn_def, &callees)
                .map_err(|e| CompileError::Parse {
                    line: f.line,
                    msg: format!("VC-Gen error on `{}`: {e}", f.name),
                })?;
        }

        let bundle = vb
            .finish_bundle(&f.name, 512)
            .map_err(|e| CompileError::Parse {
                line: f.line,
                msg: format!("bundle error on `{}`: {e}", f.name),
            })?;
        out.push(ContractedFn {
            name: f.name.clone(),
            no_trap: f.contracts.no_trap,
            associative: f.contracts.associative,
            identity: f.contracts.identity,
            bundle,
        });
    }

    Ok(out)
}

fn to_par_ir_cmp(op: CmpOp) -> crate::par_ir::CmpOp {
    match op {
        CmpOp::Eq => crate::par_ir::CmpOp::Eq,
        CmpOp::Ne => crate::par_ir::CmpOp::Ne,
        CmpOp::Lt => crate::par_ir::CmpOp::Lt,
        CmpOp::Le => crate::par_ir::CmpOp::Le,
        CmpOp::Gt => crate::par_ir::CmpOp::Gt,
        CmpOp::Ge => crate::par_ir::CmpOp::Ge,
    }
}

fn to_par_ir_binop(op: BinOp) -> crate::par_ir::BinOp {
    match op {
        BinOp::Add => crate::par_ir::BinOp::Add,
        BinOp::Sub => crate::par_ir::BinOp::Sub,
        BinOp::Mul => crate::par_ir::BinOp::Mul,
        BinOp::Div => crate::par_ir::BinOp::Div,
        BinOp::Rem => crate::par_ir::BinOp::Rem,
        BinOp::BitAnd => crate::par_ir::BinOp::BitAnd,
        BinOp::BitOr => crate::par_ir::BinOp::BitOr,
        BinOp::BitXor => crate::par_ir::BinOp::BitXor,
        BinOp::Shl => crate::par_ir::BinOp::Shl,
        BinOp::Shr => crate::par_ir::BinOp::Shr,
        BinOp::AddU32 => crate::par_ir::BinOp::AddU32,
        BinOp::RolU32 => crate::par_ir::BinOp::RolU32,
        BinOp::Cmp(c) => crate::par_ir::BinOp::Cmp(to_par_ir_cmp(c)),
        BinOp::And => crate::par_ir::BinOp::And,
        BinOp::Or => crate::par_ir::BinOp::Or,
    }
}

fn to_par_ir_expr(e: &Ring0Expr) -> crate::par_ir::Ring0Expr {
    match e {
        Ring0Expr::Const(v) => crate::par_ir::Ring0Expr::Const(*v),
        Ring0Expr::Var(VarId(id)) => crate::par_ir::Ring0Expr::Var(crate::par_ir::VarId(*id)),
        Ring0Expr::Bin { line, op, lhs, rhs } => crate::par_ir::Ring0Expr::Bin {
            line: *line,
            op: to_par_ir_binop(*op),
            lhs: Box::new(to_par_ir_expr(lhs)),
            rhs: Box::new(to_par_ir_expr(rhs)),
        },
    }
}

fn to_par_ir_stmt(s: &KernelStmt) -> crate::par_ir::KernelStmt {
    match s {
        KernelStmt::SetVal { dst: VarId(d), expr } => crate::par_ir::KernelStmt::SetVal {
            dst: crate::par_ir::VarId(*d),
            expr: to_par_ir_expr(expr),
        },
        KernelStmt::MutOp {
            line,
            op,
            target: VarId(t),
            rhs,
        } => crate::par_ir::KernelStmt::MutOp {
            line: *line,
            op: to_par_ir_binop(*op),
            target: crate::par_ir::VarId(*t),
            rhs: to_par_ir_expr(rhs),
        },
        KernelStmt::If {
            cond,
            then_body,
            else_body,
        } => crate::par_ir::KernelStmt::If {
            cond: to_par_ir_expr(cond),
            then_body: then_body.iter().map(to_par_ir_stmt).collect(),
            else_body: else_body.iter().map(to_par_ir_stmt).collect(),
        },
    }
}

/// Finds the first `par-*` dispatch in `prog` (or eligible `ring 0` kernel) and
/// lowers it into a `par_ir::ParKernelSpec` for `--target wgsl`.
pub fn extract_first_wgsl_dispatch(
    prog: &Program,
    fn_rings: &[u8],
) -> Result<(crate::par_ir::ParOp, crate::par_ir::ParKernelSpec), CompileError> {
    let mut found: Option<(crate::par_ir::ParOp, crate::par_ir::LaneWidth, String, usize)> = None;
    let mut worklist: Vec<&[AstStmt]> = vec![&prog.stmts];
    for f in &prog.fns {
        worklist.push(&f.body);
    }
    'scan: while let Some(slice) = worklist.pop() {
        for stmt in slice {
            match stmt {
                AstStmt::VerbCall {
                    line,
                    verb,
                    cases,
                    body,
                } => {
                    if let Some(spec) = lookup_par_verb(verb) {
                        if let Some(AstExpr::Ident(kname)) = &cases.genitive {
                            found = Some((spec.op, spec.width, kname.clone(), *line));
                            break 'scan;
                        }
                    }
                    if let Some(b) = body {
                        worklist.push(b);
                    }
                }
                AstStmt::If {
                    then_body,
                    else_body,
                    ..
                }
                | AstStmt::IfNo {
                    then_body,
                    else_body,
                    ..
                } => {
                    worklist.push(then_body);
                    worklist.push(else_body);
                }
                AstStmt::Match { arms, .. } => {
                    for arm in arms {
                        worklist.push(&arm.body);
                    }
                }
                _ => {}
            }
        }
    }

    let (op, width, kname, call_line) = found.ok_or_else(|| CompileError::Parse {
        line: 0,
        msg: "no `par-{map,zip,fold,scan}-{u32,u64}` dispatch found for `--target wgsl`".into(),
    })?;

    let (idx, f) = prog
        .fns
        .iter()
        .enumerate()
        .find(|(_, f)| f.name == kname)
        .ok_or_else(|| CompileError::UnknownVerb {
            line: call_line,
            verb: kname.clone(),
        })?;
    let eff_ring = fn_rings.get(idx).copied().unwrap_or(0);
    let enums: BTreeMap<String, EnumDef> = prog
        .enums
        .iter()
        .map(|e| (e.name.clone(), e.clone()))
        .collect();
    let mut vars = VarInterner::new();
    let param_a = f
        .params
        .in_param
        .as_ref()
        .map(|(n, _)| vars.intern(n))
        .ok_or_else(|| CompileError::Parse {
            line: f.line,
            msg: format!("kernel `{kname}` requires `of`/`from` input parameter"),
        })?;
    let param_b = match f.params.in2_param.as_ref() {
        Some((n, _)) => vars.intern(n),
        None => param_a,
    };
    let out_var = f
        .params
        .out_param
        .as_ref()
        .map(|(n, _)| vars.intern(n))
        .ok_or_else(|| CompileError::Parse {
            line: f.line,
            msg: format!("kernel `{kname}` requires `to <out>` parameter"),
        })?;
    let body = lower_kernel_stmts(&f.body, &mut vars, &enums)?;
    Ok((
        op,
        crate::par_ir::ParKernelSpec {
            name: f.name.clone(),
            decl_line: f.line as u32,
            width,
            is_ring_0: eff_ring == 0,
            has_mut_param: f.params.mut_param.is_some(),
            has_requires: !f.contracts.requires.is_empty(),
            no_trap: f.contracts.no_trap,
            associative: f.contracts.associative,
            identity: f.contracts.identity,
            param_a: crate::par_ir::VarId(param_a.0),
            param_b: crate::par_ir::VarId(param_b.0),
            out_var: crate::par_ir::VarId(out_var.0),
            body: body.iter().map(to_par_ir_stmt).collect(),
        },
    ))
}
