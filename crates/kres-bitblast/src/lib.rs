//! Deterministic, zero-dependency Tseitin bit-blaster for Kres ring 0 VCs.
//!
//! Shared by both `kres` (TCB verifier) and `kres-prove` (untrusted CaDiCaL LRAT
//! generator) so DIMACS variable numbers and 1-indexed clause IDs match 1-for-1.

use std::collections::BTreeMap;
use std::fmt;

/// Reserved DIMACS literal permanently asserted true (Clause ID 1 = `[1]`).
pub const LIT_TRUE: i32 = 1;
/// Permanently false literal (`-LIT_TRUE`).
pub const LIT_FALSE: i32 = -1;

/// 64 LSB-first DIMACS literals representing an unsigned 64-bit word.
pub type Word64 = [i32; 64];

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct SsaId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct TermId(pub u32);

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct PropId(pub u32);

impl PropId {
    pub const TRUE: PropId = PropId(0);
    pub const FALSE: PropId = PropId(1);
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Term {
    Const(u64),
    Sym(SsaId),
    Add(TermId, TermId),    // 64-bit sum mod 2^64
    Sub(TermId, TermId),    // 64-bit diff mod 2^64
    Mul(TermId, TermId),    // low 64 bits of unsigned product
    Div(TermId, TermId),    // unsigned quotient (0 if divisor == 0)
    Rem(TermId, TermId),    // unsigned remainder (0 if divisor == 0)
    BitAnd(TermId, TermId),
    BitOr(TermId, TermId),
    BitXor(TermId, TermId),
    Shl(TermId, TermId),    // logical left shift (0 if shift >= 64)
    Shr(TermId, TermId),    // logical right shift (0 if shift >= 64)
    AddU32(TermId, TermId), // wrapping 32-bit add, zero-extended to 64 bits
    RolU32(TermId, TermId), // 32-bit rotate left by (s & 31), zero-extended to 64 bits
    Ite(PropId, TermId, TermId),
}

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Prop {
    True,
    False,
    Cmp(CmpOp, TermId, TermId),
    /// Exact unsigned 64-bit addition does not overflow (carry-out == 0).
    NoAddOverflow(TermId, TermId),
    /// Exact unsigned 64-bit subtraction does not underflow (a >= b).
    NoSubUnderflow(TermId, TermId),
    /// Exact 64x64->128 unsigned multiplication fits in 64 bits (hi64 == 0).
    NoMulOverflow(TermId, TermId),
    /// Shift amount is strictly less than 64 (bits 6..64 are all 0).
    InShiftRange(TermId),
    Not(PropId),
    And(PropId, PropId),
    Or(PropId, PropId),
    Implies(PropId, PropId),
}

/// Self-contained normalized verification condition for a single obligation.
#[derive(Clone, Debug)]
pub struct ObligationVc {
    pub sym_count: u32,
    pub terms: Vec<Term>,
    pub props: Vec<Prop>,
    pub premise: PropId,
    pub goal: PropId,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BlastLimits {
    pub max_vars: u32,
    pub max_clauses: usize,
    pub max_depth: u16,
}

impl Default for BlastLimits {
    fn default() -> Self {
        Self {
            max_vars: 200_000,
            max_clauses: 500_000,
            max_depth: 512,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum BlastError {
    BadSymId(u32),
    BadTermId(u32),
    BadPropId(u32),
    VarLimitExceeded,
    ClauseLimitExceeded,
    DepthLimitExceeded,
}

impl fmt::Display for BlastError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::BadSymId(id) => write!(f, "out-of-range SsaId({id})"),
            Self::BadTermId(id) => write!(f, "out-of-range TermId({id})"),
            Self::BadPropId(id) => write!(f, "out-of-range PropId({id})"),
            Self::VarLimitExceeded => write!(f, "bit-blaster variable limit exceeded"),
            Self::ClauseLimitExceeded => write!(f, "bit-blaster clause limit exceeded"),
            Self::DepthLimitExceeded => write!(f, "bit-blaster AST depth limit exceeded"),
        }
    }
}

#[derive(Clone, Debug)]
pub struct CnfFormula {
    pub num_vars: u32,
    /// 1-indexed for DIMACS/LRAT: `clauses[0]` is Clause ID 1.
    pub clauses: Vec<Vec<i32>>,
    /// LSB-first DIMACS variable numbers for each `SsaId(0..sym_count)`.
    pub sym_bits: Vec<[i32; 64]>,
}

impl CnfFormula {
    /// Emits standard DIMACS CNF suitable for piping straight to CaDiCaL.
    pub fn write_dimacs<W: fmt::Write>(&self, out: &mut W) -> fmt::Result {
        writeln!(out, "p cnf {} {}", self.num_vars, self.clauses.len())?;
        for clause in &self.clauses {
            for &lit in clause {
                write!(out, "{lit} ")?;
            }
            writeln!(out, "0")?;
        }
        Ok(())
    }

    /// Reconstructs concrete `u64` counterexample values from a 1-indexed SAT assignment.
    pub fn decode_u64_model(&self, sat_assign: &[bool]) -> Vec<u64> {
        self.sym_bits
            .iter()
            .map(|bits| {
                let mut val = 0u64;
                for (bit_idx, &var) in bits.iter().enumerate() {
                    if sat_assign.get(var as usize).copied().unwrap_or(false) {
                        val |= 1u64 << bit_idx;
                    }
                }
                val
            })
            .collect()
    }
}

/// Bit-blasts `premise && !goal` into a deterministic refutation CNF.
/// The obligation is valid iff the returned `CnfFormula` is UNSAT.
pub fn blast_refutation(
    oblig: &ObligationVc,
    limits: BlastLimits,
) -> Result<CnfFormula, BlastError> {
    let mut b = Blaster::new(oblig, limits)?;
    let prem = b.blast_prop(oblig.premise, 0)?;
    let goal = b.blast_prop(oblig.goal, 0)?;
    b.assert_lit(prem)?;
    b.assert_lit(-goal)?;
    Ok(CnfFormula {
        num_vars: b.num_vars,
        clauses: b.clauses,
        sym_bits: b.sym_bits,
    })
}

// ---------------------------------------------------------------------------
// Internal Tseitin Builder
// ---------------------------------------------------------------------------

struct Blaster<'a> {
    oblig: &'a ObligationVc,
    limits: BlastLimits,
    num_vars: u32,
    clauses: Vec<Vec<i32>>,
    sym_bits: Vec<[i32; 64]>,
    term_cache: Vec<Option<Word64>>,
    prop_cache: Vec<Option<i32>>,
    /// Memoizes `(prod_lo, prod_hi)` so `Mul` and `NoMulOverflow` share one multiplier.
    mul_cache: BTreeMap<(TermId, TermId), (Word64, Word64)>,
    /// Memoizes `(quot, rem)` so `Div` and `Rem` on the same pair share one divider.
    divrem_cache: BTreeMap<(TermId, TermId), (Word64, Word64)>,
}

impl<'a> Blaster<'a> {
    fn new(oblig: &'a ObligationVc, limits: BlastLimits) -> Result<Self, BlastError> {
        let mut b = Self {
            oblig,
            limits,
            num_vars: 1, // var 1 = LIT_TRUE
            clauses: Vec::with_capacity(256),
            sym_bits: Vec::with_capacity(oblig.sym_count as usize),
            term_cache: vec![None; oblig.terms.len()],
            prop_cache: vec![None; oblig.props.len()],
            mul_cache: BTreeMap::new(),
            divrem_cache: BTreeMap::new(),
        };
        // Clause ID 1 permanently pins LIT_TRUE = true.
        b.push_clause(vec![LIT_TRUE])?;

        // Pre-allocate 64 LSB-first vars per SsaId in deterministic order.
        for _ in 0..oblig.sym_count {
            let mut bits = [0i32; 64];
            for slot in &mut bits {
                *slot = b.fresh_var()?;
            }
            b.sym_bits.push(bits);
        }
        Ok(b)
    }

    #[inline]
    fn fresh_var(&mut self) -> Result<i32, BlastError> {
        if self.num_vars >= self.limits.max_vars {
            return Err(BlastError::VarLimitExceeded);
        }
        self.num_vars += 1;
        Ok(self.num_vars as i32)
    }

    #[inline]
    fn push_clause(&mut self, clause: Vec<i32>) -> Result<(), BlastError> {
        if self.clauses.len() >= self.limits.max_clauses {
            return Err(BlastError::ClauseLimitExceeded);
        }
        self.clauses.push(clause);
        Ok(())
    }

    #[inline]
    fn assert_lit(&mut self, lit: i32) -> Result<(), BlastError> {
        if lit != LIT_TRUE {
            self.push_clause(vec![lit])?;
        }
        Ok(())
    }

    #[inline]
    fn assert_implies(&mut self, cond: i32, req: i32) -> Result<(), BlastError> {
        if cond == LIT_FALSE || req == LIT_TRUE || cond == req {
            return Ok(());
        }
        if cond == LIT_TRUE {
            return self.assert_lit(req);
        }
        if req == LIT_FALSE {
            return self.assert_lit(-cond);
        }
        self.push_clause(vec![-cond, req])
    }

    // --- Constant-propagating Tseitin gates ---

    fn mk_and(&mut self, a: i32, b: i32) -> Result<i32, BlastError> {
        if a == LIT_FALSE || b == LIT_FALSE || a == -b {
            return Ok(LIT_FALSE);
        }
        if a == LIT_TRUE || a == b {
            return Ok(b);
        }
        if b == LIT_TRUE {
            return Ok(a);
        }
        let z = self.fresh_var()?;
        self.push_clause(vec![-z, a])?;
        self.push_clause(vec![-z, b])?;
        self.push_clause(vec![-a, -b, z])?;
        Ok(z)
    }

    fn mk_or(&mut self, a: i32, b: i32) -> Result<i32, BlastError> {
        if a == LIT_TRUE || b == LIT_TRUE || a == -b {
            return Ok(LIT_TRUE);
        }
        if a == LIT_FALSE || a == b {
            return Ok(b);
        }
        if b == LIT_FALSE {
            return Ok(a);
        }
        let z = self.fresh_var()?;
        self.push_clause(vec![-a, z])?;
        self.push_clause(vec![-b, z])?;
        self.push_clause(vec![-z, a, b])?;
        Ok(z)
    }

    fn mk_xor(&mut self, a: i32, b: i32) -> Result<i32, BlastError> {
        if a == LIT_FALSE {
            return Ok(b);
        }
        if b == LIT_FALSE {
            return Ok(a);
        }
        if a == LIT_TRUE {
            return Ok(-b);
        }
        if b == LIT_TRUE {
            return Ok(-a);
        }
        if a == b {
            return Ok(LIT_FALSE);
        }
        if a == -b {
            return Ok(LIT_TRUE);
        }
        let z = self.fresh_var()?;
        self.push_clause(vec![-a, -b, -z])?;
        self.push_clause(vec![a, b, -z])?;
        self.push_clause(vec![a, -b, z])?;
        self.push_clause(vec![-a, b, z])?;
        Ok(z)
    }

    fn mk_ite(&mut self, c: i32, t: i32, e: i32) -> Result<i32, BlastError> {
        if c == LIT_TRUE || t == e {
            return Ok(t);
        }
        if c == LIT_FALSE {
            return Ok(e);
        }
        if t == LIT_TRUE && e == LIT_FALSE {
            return Ok(c);
        }
        if t == LIT_FALSE && e == LIT_TRUE {
            return Ok(-c);
        }
        if t == LIT_TRUE {
            return self.mk_or(c, e);
        }
        if t == LIT_FALSE {
            return self.mk_and(-c, e);
        }
        if e == LIT_TRUE {
            return self.mk_or(-c, t);
        }
        if e == LIT_FALSE {
            return self.mk_and(c, t);
        }
        let z = self.fresh_var()?;
        self.push_clause(vec![-c, -t, z])?;
        self.push_clause(vec![-c, t, -z])?;
        self.push_clause(vec![c, -e, z])?;
        self.push_clause(vec![c, e, -z])?;
        Ok(z)
    }

    fn mk_and_all(&mut self, lits: &[i32]) -> Result<i32, BlastError> {
        let mut acc = LIT_TRUE;
        for &l in lits {
            acc = self.mk_and(acc, l)?;
            if acc == LIT_FALSE {
                return Ok(LIT_FALSE);
            }
        }
        Ok(acc)
    }

    fn mk_or_all(&mut self, lits: &[i32]) -> Result<i32, BlastError> {
        let mut acc = LIT_FALSE;
        for &l in lits {
            acc = self.mk_or(acc, l)?;
            if acc == LIT_TRUE {
                return Ok(LIT_TRUE);
            }
        }
        Ok(acc)
    }

    fn mk_full_adder(&mut self, a: i32, b: i32, cin: i32) -> Result<(i32, i32), BlastError> {
        let p = self.mk_xor(a, b)?;
        let sum = self.mk_xor(p, cin)?;
        let g = self.mk_and(a, b)?;
        let pc = self.mk_and(p, cin)?;
        let cout = self.mk_or(g, pc)?;
        Ok((sum, cout))
    }

    // --- Word64 helpers ---

    #[inline]
    fn const_word(v: u64) -> Word64 {
        let mut w = [LIT_FALSE; 64];
        for (i, slot) in w.iter_mut().enumerate() {
            *slot = if ((v >> i) & 1) != 0 {
                LIT_TRUE
            } else {
                LIT_FALSE
            };
        }
        w
    }

    #[inline]
    fn try_const_u64(w: &Word64) -> Option<u64> {
        let mut out = 0u64;
        for (i, &lit) in w.iter().enumerate() {
            if lit == LIT_TRUE {
                out |= 1u64 << i;
            } else if lit != LIT_FALSE {
                return None;
            }
        }
        Some(out)
    }

    fn fresh_word(&mut self) -> Result<Word64, BlastError> {
        let mut w = [0i32; 64];
        for slot in &mut w {
            *slot = self.fresh_var()?;
        }
        Ok(w)
    }

    fn add_n(
        &mut self,
        a: &Word64,
        b: &Word64,
        width: usize,
        mut carry: i32,
    ) -> Result<(Word64, i32), BlastError> {
        let mut out = [LIT_FALSE; 64];
        for i in 0..width {
            let (s, c) = self.mk_full_adder(a[i], b[i], carry)?;
            out[i] = s;
            carry = c;
        }
        Ok((out, carry))
    }

    /// Computes `a - b` via `a + (~b) + 1`.
    /// Returned `cout` is `1` iff `a >= b` (i.e., no unsigned underflow).
    fn sub_64(&mut self, a: &Word64, b: &Word64) -> Result<(Word64, i32), BlastError> {
        let mut inv_b = [LIT_FALSE; 64];
        for i in 0..64 {
            inv_b[i] = -b[i];
        }
        self.add_n(a, &inv_b, 64, LIT_TRUE)
    }

    /// Carry-only unsigned `a >= b` check (avoids allocating sum bits).
    fn mk_uge(&mut self, a: &Word64, b: &Word64) -> Result<i32, BlastError> {
        let mut carry = LIT_TRUE;
        for i in 0..64 {
            let nb = -b[i];
            let g = self.mk_and(a[i], nb)?;
            let p = self.mk_xor(a[i], nb)?; // a[i] == b[i]
            let pc = self.mk_and(p, carry)?;
            carry = self.mk_or(g, pc)?;
        }
        Ok(carry)
    }

    fn mk_eq_word(&mut self, a: &Word64, b: &Word64) -> Result<i32, BlastError> {
        let mut eqs = [LIT_TRUE; 64];
        for i in 0..64 {
            eqs[i] = -self.mk_xor(a[i], b[i])?;
        }
        self.mk_and_all(&eqs)
    }

    fn mk_is_zero(&mut self, w: &Word64) -> Result<i32, BlastError> {
        Ok(-self.mk_or_all(w)?)
    }

    fn mk_in_shift_range(&mut self, s: &Word64) -> Result<i32, BlastError> {
        // s < 64 iff bits 6..64 are all 0.
        Ok(-self.mk_or_all(&s[6..64])?)
    }

    /// Full 64x64 -> 128-bit unsigned multiplier (lo64, hi64).
    /// Automatically skips 0-bits so multiplication by small constants stays tiny.
    fn mul_64x64_full(&mut self, a: &Word64, b: &Word64) -> Result<(Word64, Word64), BlastError> {
        // Put the operand with fewer non-zero bits on the outer loop for smaller circuits.
        let a_active = a.iter().filter(|&&l| l != LIT_FALSE).count();
        let b_active = b.iter().filter(|&&l| l != LIT_FALSE).count();
        let (x, y) = if b_active <= a_active { (a, b) } else { (b, a) };

        let mut acc = [LIT_FALSE; 128];
        for i in 0..64 {
            let yi = y[i];
            if yi == LIT_FALSE {
                continue;
            }
            let mut carry = LIT_FALSE;
            for j in 0..64 {
                let prod_bit = self.mk_and(x[j], yi)?;
                let (s, c) = self.mk_full_adder(acc[i + j], prod_bit, carry)?;
                acc[i + j] = s;
                carry = c;
            }
            // Propagate final carry through remaining high bits.
            let mut k = i + 64;
            while carry != LIT_FALSE && k < 128 {
                let (s, c) = self.mk_full_adder(acc[k], LIT_FALSE, carry)?;
                acc[k] = s;
                carry = c;
                k += 1;
            }
        }
        let mut lo = [LIT_FALSE; 64];
        let mut hi = [LIT_FALSE; 64];
        lo.copy_from_slice(&acc[..64]);
        hi.copy_from_slice(&acc[64..128]);
        Ok((lo, hi))
    }

    fn blast_mul_pair(
        &mut self,
        a_id: TermId,
        b_id: TermId,
        depth: u16,
    ) -> Result<(Word64, Word64), BlastError> {
        let key = if a_id <= b_id {
            (a_id, b_id)
        } else {
            (b_id, a_id)
        };
        if let Some(&cached) = self.mul_cache.get(&key) {
            return Ok(cached);
        }
        let a = self.blast_term(a_id, depth)?;
        let b = self.blast_term(b_id, depth)?;
        let pair = self.mul_64x64_full(&a, &b)?;
        self.mul_cache.insert(key, pair);
        Ok(pair)
    }

    /// Exact unsigned Euclidean division/remainder.
    /// Fast-paths power-of-2 constants with 0 clauses; otherwise encodes the unique
    /// `(q, r)` satisfying `(b == 0 => q == 0 && r == 0)` and
    /// `(b != 0 => q * b + r == a && no_overflow && r < b)`.
    fn blast_divrem_pair(
        &mut self,
        a_id: TermId,
        b_id: TermId,
        depth: u16,
    ) -> Result<(Word64, Word64), BlastError> {
        let key = (a_id, b_id);
        if let Some(&cached) = self.divrem_cache.get(&key) {
            return Ok(cached);
        }
        let a = self.blast_term(a_id, depth)?;
        let b = self.blast_term(b_id, depth)?;

        if let Some(c) = Self::try_const_u64(&b) {
            if c == 0 {
                let z = Self::const_word(0);
                self.divrem_cache.insert(key, (z, z));
                return Ok((z, z));
            }
            if c.is_power_of_two() {
                let shift = c.trailing_zeros() as usize;
                let mut q = [LIT_FALSE; 64];
                let mut r = [LIT_FALSE; 64];
                for i in 0..(64 - shift) {
                    q[i] = a[i + shift];
                }
                r[..shift].copy_from_slice(&a[..shift]);
                self.divrem_cache.insert(key, (q, r));
                return Ok((q, r));
            }
        }

        // General symbolic / non-power-of-2 divisor: functionally unique (q, r).
        let q = self.fresh_word()?;
        let r = self.fresh_word()?;

        let b_zero = self.mk_is_zero(&b)?;
        let b_nz = -b_zero;

        // If b == 0: q == 0 and r == 0.
        if b_zero != LIT_FALSE {
            for i in 0..64 {
                self.assert_implies(b_zero, -q[i])?;
                self.assert_implies(b_zero, -r[i])?;
            }
        }

        // If b != 0: q * b fits in 64 bits, q * b + r == a without carry, and r < b.
        if b_nz != LIT_FALSE {
            let (prod_lo, prod_hi) = self.mul_64x64_full(&q, &b)?;
            let (sum, sum_cout) = self.add_n(&prod_lo, &r, 64, LIT_FALSE)?;
            let hi_zero = self.mk_is_zero(&prod_hi)?;
            let sum_eq_a = self.mk_eq_word(&sum, &a)?;
            let r_lt_b = -self.mk_uge(&r, &b)?;

            self.assert_implies(b_nz, hi_zero)?;
            self.assert_implies(b_nz, -sum_cout)?;
            self.assert_implies(b_nz, sum_eq_a)?;
            self.assert_implies(b_nz, r_lt_b)?;
        }

        self.divrem_cache.insert(key, (q, r));
        Ok((q, r))
    }

    /// 6-stage logical barrel shift left (`left = true`) or right (`left = false`).
    /// Yields `0` if `s >= 64`; emits 0 clauses when `s` is a constant.
    fn shift_64(&mut self, a: &Word64, s: &Word64, left: bool) -> Result<Word64, BlastError> {
        if let Some(k) = Self::try_const_u64(s) {
            if k >= 64 {
                return Ok(Self::const_word(0));
            }
            let shift = k as usize;
            let mut out = [LIT_FALSE; 64];
            if left {
                for i in shift..64 {
                    out[i] = a[i - shift];
                }
            } else {
                for i in 0..(64 - shift) {
                    out[i] = a[i + shift];
                }
            }
            return Ok(out);
        }

        let mut cur = *a;
        for stage in 0..6 {
            let step = 1usize << stage;
            let sel = s[stage];
            if sel == LIT_FALSE {
                continue;
            }
            let mut next = [LIT_FALSE; 64];
            for i in 0..64 {
                let shifted = if left {
                    if i >= step {
                        cur[i - step]
                    } else {
                        LIT_FALSE
                    }
                } else if i + step < 64 {
                    cur[i + step]
                } else {
                    LIT_FALSE
                };
                next[i] = self.mk_ite(sel, shifted, cur[i])?;
            }
            cur = next;
        }

        // Gate by s < 64 so out-of-range shifts evaluate deterministically to 0.
        let in_range = self.mk_in_shift_range(s)?;
        if in_range != LIT_TRUE {
            for bit in &mut cur {
                *bit = self.mk_and(in_range, *bit)?;
            }
        }
        Ok(cur)
    }

    /// 5-stage 32-bit left rotation by `(s & 31)`, zero-extended to 64 bits.
    /// Emits 0 clauses when `s` is a constant.
    fn rol_u32(&mut self, a: &Word64, s: &Word64) -> Result<Word64, BlastError> {
        if let Some(k) = Self::try_const_u64(s) {
            let rot = (k & 31) as usize;
            let mut out = [LIT_FALSE; 64];
            for i in 0..32 {
                out[i] = a[(i + 32 - rot) & 31];
            }
            return Ok(out);
        }

        let mut cur = [LIT_FALSE; 32];
        cur.copy_from_slice(&a[..32]);
        for stage in 0..5 {
            let step = 1usize << stage;
            let sel = s[stage];
            if sel == LIT_FALSE {
                continue;
            }
            let mut next = [LIT_FALSE; 32];
            for i in 0..32 {
                let src = cur[(i + 32 - step) & 31];
                next[i] = self.mk_ite(sel, src, cur[i])?;
            }
            cur = next;
        }
        let mut out = [LIT_FALSE; 64];
        out[..32].copy_from_slice(&cur);
        Ok(out)
    }

    // --- Recursive Term & Prop lowering ---

    fn blast_term(&mut self, id: TermId, depth: u16) -> Result<Word64, BlastError> {
        if depth > self.limits.max_depth {
            return Err(BlastError::DepthLimitExceeded);
        }
        let idx = id.0 as usize;
        if idx >= self.oblig.terms.len() {
            return Err(BlastError::BadTermId(id.0));
        }
        if let Some(cached) = self.term_cache[idx] {
            return Ok(cached);
        }

        let d = depth + 1;
        let word = match self.oblig.terms[idx] {
            Term::Const(v) => Self::const_word(v),
            Term::Sym(SsaId(sid)) => *self
                .sym_bits
                .get(sid as usize)
                .ok_or(BlastError::BadSymId(sid))?,
            Term::Add(a_id, b_id) => {
                let a = self.blast_term(a_id, d)?;
                let b = self.blast_term(b_id, d)?;
                self.add_n(&a, &b, 64, LIT_FALSE)?.0
            }
            Term::Sub(a_id, b_id) => {
                let a = self.blast_term(a_id, d)?;
                let b = self.blast_term(b_id, d)?;
                self.sub_64(&a, &b)?.0
            }
            Term::Mul(a_id, b_id) => self.blast_mul_pair(a_id, b_id, d)?.0,
            Term::Div(a_id, b_id) => self.blast_divrem_pair(a_id, b_id, d)?.0,
            Term::Rem(a_id, b_id) => self.blast_divrem_pair(a_id, b_id, d)?.1,
            Term::BitAnd(a_id, b_id) => {
                let a = self.blast_term(a_id, d)?;
                let b = self.blast_term(b_id, d)?;
                let mut out = [LIT_FALSE; 64];
                for i in 0..64 {
                    out[i] = self.mk_and(a[i], b[i])?;
                }
                out
            }
            Term::BitOr(a_id, b_id) => {
                let a = self.blast_term(a_id, d)?;
                let b = self.blast_term(b_id, d)?;
                let mut out = [LIT_FALSE; 64];
                for i in 0..64 {
                    out[i] = self.mk_or(a[i], b[i])?;
                }
                out
            }
            Term::BitXor(a_id, b_id) => {
                let a = self.blast_term(a_id, d)?;
                let b = self.blast_term(b_id, d)?;
                let mut out = [LIT_FALSE; 64];
                for i in 0..64 {
                    out[i] = self.mk_xor(a[i], b[i])?;
                }
                out
            }
            Term::Shl(a_id, s_id) => {
                let a = self.blast_term(a_id, d)?;
                let s = self.blast_term(s_id, d)?;
                self.shift_64(&a, &s, true)?
            }
            Term::Shr(a_id, s_id) => {
                let a = self.blast_term(a_id, d)?;
                let s = self.blast_term(s_id, d)?;
                self.shift_64(&a, &s, false)?
            }
            Term::AddU32(a_id, b_id) => {
                let a = self.blast_term(a_id, d)?;
                let b = self.blast_term(b_id, d)?;
                // 32-bit ripple add; upper 32 bits remain LIT_FALSE (zero-extended).
                self.add_n(&a, &b, 32, LIT_FALSE)?.0
            }
            Term::RolU32(a_id, s_id) => {
                let a = self.blast_term(a_id, d)?;
                let s = self.blast_term(s_id, d)?;
                self.rol_u32(&a, &s)?
            }
            Term::Ite(c_id, t_id, e_id) => {
                let c = self.blast_prop(c_id, d)?;
                let t = self.blast_term(t_id, d)?;
                let e = self.blast_term(e_id, d)?;
                let mut out = [LIT_FALSE; 64];
                for i in 0..64 {
                    out[i] = self.mk_ite(c, t[i], e[i])?;
                }
                out
            }
        };

        self.term_cache[idx] = Some(word);
        Ok(word)
    }

    fn blast_prop(&mut self, id: PropId, depth: u16) -> Result<i32, BlastError> {
        if depth > self.limits.max_depth {
            return Err(BlastError::DepthLimitExceeded);
        }
        let idx = id.0 as usize;
        if idx >= self.oblig.props.len() {
            return Err(BlastError::BadPropId(id.0));
        }
        if let Some(cached) = self.prop_cache[idx] {
            return Ok(cached);
        }

        let d = depth + 1;
        let lit = match self.oblig.props[idx] {
            Prop::True => LIT_TRUE,
            Prop::False => LIT_FALSE,
            Prop::Cmp(op, a_id, b_id) => {
                let a = self.blast_term(a_id, d)?;
                let b = self.blast_term(b_id, d)?;
                match op {
                    CmpOp::Eq => self.mk_eq_word(&a, &b)?,
                    CmpOp::Ne => -self.mk_eq_word(&a, &b)?,
                    CmpOp::Ge => self.mk_uge(&a, &b)?,
                    CmpOp::Lt => -self.mk_uge(&a, &b)?,
                    CmpOp::Le => self.mk_uge(&b, &a)?,
                    CmpOp::Gt => -self.mk_uge(&b, &a)?,
                }
            }
            Prop::NoAddOverflow(a_id, b_id) => {
                let a = self.blast_term(a_id, d)?;
                let b = self.blast_term(b_id, d)?;
                let (_, cout) = self.add_n(&a, &b, 64, LIT_FALSE)?;
                -cout
            }
            Prop::NoSubUnderflow(a_id, b_id) => {
                let a = self.blast_term(a_id, d)?;
                let b = self.blast_term(b_id, d)?;
                self.mk_uge(&a, &b)?
            }
            Prop::NoMulOverflow(a_id, b_id) => {
                let (_, hi) = self.blast_mul_pair(a_id, b_id, d)?;
                self.mk_is_zero(&hi)?
            }
            Prop::InShiftRange(s_id) => {
                let s = self.blast_term(s_id, d)?;
                self.mk_in_shift_range(&s)?
            }
            Prop::Not(p_id) => -self.blast_prop(p_id, d)?,
            Prop::And(a_id, b_id) => {
                let a = self.blast_prop(a_id, d)?;
                let b = self.blast_prop(b_id, d)?;
                self.mk_and(a, b)?
            }
            Prop::Or(a_id, b_id) => {
                let a = self.blast_prop(a_id, d)?;
                let b = self.blast_prop(b_id, d)?;
                self.mk_or(a, b)?
            }
            Prop::Implies(a_id, b_id) => {
                let a = self.blast_prop(a_id, d)?;
                let b = self.blast_prop(b_id, d)?;
                self.mk_or(-a, b)?
            }
        };

        self.prop_cache[idx] = Some(lit);
        Ok(lit)
    }
}

// ---------------------------------------------------------------------------
// Zero-Dependency Self-Tests (Unit Propagation Oracle)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    /// Runs exact unit propagation on `cnf` with concrete `u64` inputs pinned.
    /// Returns `true` if no conflict occurs (refutation SAT -> obligation violated),
    /// `false` if conflict occurs (refutation UNSAT -> obligation holds on these inputs).
    fn refutation_sat_on_inputs(cnf: &CnfFormula, inputs: &[u64]) -> bool {
        let mut assign = vec![0i8; (cnf.num_vars + 1) as usize];
        let mut clauses = cnf.clauses.clone();
        for (sym_idx, &val) in inputs.iter().enumerate() {
            for bit in 0..64 {
                let var = cnf.sym_bits[sym_idx][bit];
                let lit = if ((val >> bit) & 1) != 0 { var } else { -var };
                clauses.push(vec![lit]);
            }
        }
        // Iterated unit propagation (sufficient for deterministic gate circuits).
        loop {
            let mut progressed = false;
            for cl in &clauses {
                let mut sat = false;
                let mut unassigned = 0;
                let mut last_unassigned = 0i32;
                for &lit in cl {
                    let v = assign[lit.unsigned_abs() as usize];
                    let val = if lit > 0 { v } else { -v };
                    if val == 1 {
                        sat = true;
                        break;
                    } else if val == 0 {
                        unassigned += 1;
                        last_unassigned = lit;
                    }
                }
                if sat {
                    continue;
                }
                if unassigned == 0 {
                    return false; // Conflict -> UNSAT on these inputs
                }
                if unassigned == 1 {
                    let var = last_unassigned.unsigned_abs() as usize;
                    assign[var] = if last_unassigned > 0 { 1 } else { -1 };
                    progressed = true;
                }
            }
            if !progressed {
                return true;
            }
        }
    }

    fn base_props() -> Vec<Prop> {
        vec![Prop::True, Prop::False]
    }

    #[test]
    fn test_add_u32_and_rol_u32_semantics() {
        // Verify: rol_u32(add_u32(0xFFFF_FFFF, 0x8000_0002), 1) == 0x0000_0003
        // Note: 0xFFFF_FFFF + 0x8000_0002 = 0x8000_0001 mod 2^32; rol32 by 1 = 0x0000_0003.
        let terms = vec![
            Term::Sym(SsaId(0)),                // t0 = a
            Term::Sym(SsaId(1)),                // t1 = b
            Term::AddU32(TermId(0), TermId(1)), // t2 = add_u32(a, b)
            Term::Const(1),                     // t3 = 1
            Term::RolU32(TermId(2), TermId(3)), // t4 = rol_u32(t2, 1)
            Term::Const(0x0000_0003),           // t5 = 3
        ];
        let mut props = base_props();
        props.push(Prop::Cmp(CmpOp::Eq, TermId(4), TermId(5))); // p2

        let oblig = ObligationVc {
            sym_count: 2,
            terms,
            props,
            premise: PropId::TRUE,
            goal: PropId(2),
        };
        let cnf = blast_refutation(&oblig, BlastLimits::default()).unwrap();

        // Holds even with garbage in upper 32 bits (must zero-extend cleanly).
        assert!(!refutation_sat_on_inputs(
            &cnf,
            &[0xDEAD_FFFF_FFFF_FFFF, 0xBEEF_0000_8000_0002]
        ));
        // Fails when result differs.
        assert!(refutation_sat_on_inputs(&cnf, &[0, 0]));
    }

    #[test]
    fn test_safe_mid_no_overflow_and_bounds() {
        // premise: a <= b
        // goal: NoAddOverflow(a, (b - a) >> 1) && a <= out && out <= b
        let terms = vec![
            Term::Sym(SsaId(0)),             // t0 = a
            Term::Sym(SsaId(1)),             // t1 = b
            Term::Sub(TermId(1), TermId(0)), // t2 = b - a
            Term::Const(1),                  // t3 = 1
            Term::Shr(TermId(2), TermId(3)), // t4 = (b - a) >> 1
            Term::Add(TermId(0), TermId(4)), // t5 = out
        ];
        let mut props = base_props();
        props.push(Prop::Cmp(CmpOp::Le, TermId(0), TermId(1))); // p2: a <= b
        props.push(Prop::NoAddOverflow(TermId(0), TermId(4)));  // p3
        props.push(Prop::Cmp(CmpOp::Le, TermId(0), TermId(5))); // p4: a <= out
        props.push(Prop::Cmp(CmpOp::Le, TermId(5), TermId(1))); // p5: out <= b
        props.push(Prop::And(PropId(3), PropId(4)));            // p6
        props.push(Prop::And(PropId(6), PropId(5)));            // p7

        let oblig = ObligationVc {
            sym_count: 2,
            terms,
            props,
            premise: PropId(2),
            goal: PropId(7),
        };
        let cnf = blast_refutation(&oblig, BlastLimits::default()).unwrap();

        // Holds at extreme u64::MAX boundary (where (a + b) / 2 would trap 101).
        assert!(!refutation_sat_on_inputs(&cnf, &[u64::MAX, u64::MAX]));
        assert!(!refutation_sat_on_inputs(&cnf, &[u64::MAX - 1, u64::MAX]));
        assert!(!refutation_sat_on_inputs(&cnf, &[0, u64::MAX]));
    }

    #[test]
    fn test_checked_overflow_and_shift_range_predicates() {
        let terms = vec![
            Term::Sym(SsaId(0)), // t0 = a
            Term::Sym(SsaId(1)), // t1 = b
        ];
        let mut props = base_props();
        props.push(Prop::NoAddOverflow(TermId(0), TermId(1)));  // p2
        props.push(Prop::NoSubUnderflow(TermId(0), TermId(1))); // p3
        props.push(Prop::NoMulOverflow(TermId(0), TermId(1)));  // p4
        props.push(Prop::InShiftRange(TermId(1)));              // p5

        let mk = |g: u32| ObligationVc {
            sym_count: 2,
            terms: terms.clone(),
            props: props.clone(),
            premise: PropId::TRUE,
            goal: PropId(g),
        };

        let c_add = blast_refutation(&mk(2), BlastLimits::default()).unwrap();
        assert!(!refutation_sat_on_inputs(&c_add, &[u64::MAX, 0]));
        assert!(refutation_sat_on_inputs(&c_add, &[u64::MAX, 1]));

        let c_sub = blast_refutation(&mk(3), BlastLimits::default()).unwrap();
        assert!(!refutation_sat_on_inputs(&c_sub, &[5, 5]));
        assert!(refutation_sat_on_inputs(&c_sub, &[4, 5]));

        let c_mul = blast_refutation(&mk(4), BlastLimits::default()).unwrap();
        assert!(!refutation_sat_on_inputs(
            &c_mul,
            &[1u64 << 32, (1u64 << 32) - 1]
        ));
        assert!(refutation_sat_on_inputs(&c_mul, &[1u64 << 32, 1u64 << 32]));

        let c_sh = blast_refutation(&mk(5), BlastLimits::default()).unwrap();
        assert!(!refutation_sat_on_inputs(&c_sh, &[0, 63]));
        assert!(refutation_sat_on_inputs(&c_sh, &[0, 64]));
    }

    #[test]
    fn test_pow2_div_rem_zero_clause_fast_path() {
        let terms = vec![
            Term::Sym(SsaId(0)),               // t0 = x
            Term::Const(8),                    // t1 = 8
            Term::Div(TermId(0), TermId(1)),   // t2 = x / 8
            Term::Rem(TermId(0), TermId(1)),   // t3 = x % 8
            Term::Const(3),                    // t4 = 3
            Term::Shl(TermId(2), TermId(4)),   // t5 = (x / 8) << 3
            Term::BitOr(TermId(5), TermId(3)), // t6 = ((x / 8) << 3) | (x % 8)
        ];
        let mut props = base_props();
        props.push(Prop::Cmp(CmpOp::Eq, TermId(6), TermId(0))); // p2

        let oblig = ObligationVc {
            sym_count: 1,
            terms,
            props,
            premise: PropId::TRUE,
            goal: PropId(2),
        };
        let cnf = blast_refutation(&oblig, BlastLimits::default()).unwrap();
        // Constant shift + pow2 div/rem + identity equality collapses completely!
        assert!(cnf.clauses.len() <= 2);
        assert!(!refutation_sat_on_inputs(&cnf, &[0x1234_5678_9ABC_DEF7]));
    }

    #[test]
    fn test_deterministic_output() {
        let terms = vec![
            Term::Sym(SsaId(0)),
            Term::Sym(SsaId(1)),
            Term::Shl(TermId(0), TermId(1)),
            Term::RolU32(TermId(2), TermId(1)),
        ];
        let mut props = base_props();
        props.push(Prop::Cmp(CmpOp::Ge, TermId(3), TermId(0)));

        let oblig = ObligationVc {
            sym_count: 2,
            terms,
            props,
            premise: PropId::TRUE,
            goal: PropId(2),
        };
        let c1 = blast_refutation(&oblig, BlastLimits::default()).unwrap();
        let c2 = blast_refutation(&oblig, BlastLimits::default()).unwrap();
        assert_eq!(c1.num_vars, c2.num_vars);
        assert_eq!(c1.clauses, c2.clauses);
        assert_eq!(c1.sym_bits, c2.sym_bits);
    }
}
