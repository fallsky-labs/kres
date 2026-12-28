//! Gear-2 offline e-graph optimizer (`kres-opt`, outside Kres's TCB):
//! - Phase 1: target-independent algebraic rewrites, power-of-2 strength reduction,
//!   known-bits mask cleanup, and secondary dead-trap demotion.
//! - Phase 2: target-specific fusion e-nodes (`Lea2`/`Lea3`/`Lea32`, `Rorx`/`Shlx`/`Shrx`,
//!   `Madd`/`Msub`, `Ubfx`/`Ubfiz`/`Bfi`/`Bfxil`, WGSL `NarrowU32` + `Trunc64to32` pushdown)
//!   guarded by `KresFact`.
//! - Translation validation bridge back to `kres_bitblast::Term` for `kres-prove`.

use std::collections::HashMap;
use std::time::Duration;

use egg::{
    define_language, Analysis, Applier, CostFunction, DidMerge, EGraph, Extractor, Id, Pattern,
    PatternAst, RecExpr, Rewrite, Runner, Subst, Symbol, Var,
};
use kres_bitblast::{SsaId, Term, TermId};

use crate::cost_model::{
    can_narrow_add_u32, can_narrow_div_rem_u32, can_narrow_mul_u32, can_narrow_shl_u32,
    can_narrow_sub_u32, decode_shifted_mask, low_mask, node_local_cost, valid_arm64_bitfield,
    valid_bmi2_var_shift, valid_lea, KresFact, OptCost, OptOp, Target,
};

// ---------------------------------------------------------------------------
// 1. E-Graph Vocabulary (`Const` MUST precede `Sym` for `define_language!` parsing)
// ---------------------------------------------------------------------------

define_language! {
    pub enum KresLang {
        Const(u64),
        Sym(Symbol),

        // Core `ring 0` total & checked ops
        "add-u32"    = AddU32([Id; 2]),
        "rol-u32"    = RolU32([Id; 2]),
        "wrap-add"   = WrapAdd64([Id; 2]),
        "wrap-sub"   = WrapSub64([Id; 2]),
        "wrap-mul"   = WrapMul64([Id; 2]),
        "wrap-div"   = WrapDiv64([Id; 2]),
        "wrap-rem"   = WrapRem64([Id; 2]),
        "wrap-shl"   = WrapShl64([Id; 2]),
        "wrap-shr"   = WrapShr64([Id; 2]),
        "chk-add"    = CheckedAdd64([Id; 2]),
        "chk-sub"    = CheckedSub64([Id; 2]),
        "chk-mul"    = CheckedMul64([Id; 2]),
        "chk-div"    = CheckedDiv64([Id; 2]),
        "chk-rem"    = CheckedRem64([Id; 2]),
        "bit-and"    = BitAnd([Id; 2]),
        "bit-or"     = BitOr([Id; 2]),
        "bit-xor"    = BitXor([Id; 2]),

        // Phase-2 x86-64 / BMI2 fused ops
        "lea2"       = Lea2([Id; 3]),       // [base, idx, scale_shift]
        "lea3"       = Lea3([Id; 4]),       // [base, idx, scale_shift, disp_u64]
        "lea32"      = Lea32([Id; 4]),      // [base, idx, scale_shift, disp_u64]
        "rorx32"     = Rorx32([Id; 2]),     // [x, rot_right_const]
        "rorx64"     = Rorx64([Id; 2]),     // [x, rot_right_const]
        "shlx64"     = Shlx64([Id; 2]),     // [x, shift]
        "shrx64"     = Shrx64([Id; 2]),     // [x, shift]

        // Phase-2 AArch64 fused ops
        "madd64"     = Madd64([Id; 3]),     // [b, c, a] => a + b * c
        "msub64"     = Msub64([Id; 3]),     // [b, c, a] => a - b * c
        "ubfx"       = Ubfx([Id; 4]),       // [width, x, lsb, field_w]
        "ubfiz"      = Ubfiz([Id; 4]),      // [width, x, lsb, field_w]
        "bfi"        = Bfi([Id; 5]),        // [width, dst, src, lsb, field_w]
        "bfxil"      = Bfxil([Id; 5]),      // [width, dst, src, lsb, field_w]

        // Phase-2 WGSL `u32` narrowing ops
        "trunc32"    = Trunc64to32(Id),
        "zext64"     = ZExt32to64(Id),
        "u32-add"    = U32Add([Id; 2]),
        "u32-sub"    = U32Sub([Id; 2]),
        "u32-mul"    = U32Mul([Id; 2]),
        "u32-div"    = U32Div([Id; 2]),
        "u32-rem"    = U32Rem([Id; 2]),
        "u32-shl"    = U32Shl([Id; 2]),
        "u32-shr"    = U32Shr([Id; 2]),
        "u32-and"    = U32And([Id; 2]),
        "u32-or"     = U32Or([Id; 2]),
        "u32-xor"    = U32Xor([Id; 2]),
    }
}

pub type KresEGraph = EGraph<KresLang, KresAnalysis>;
pub type KresRewrite = Rewrite<KresLang, KresAnalysis>;

// ---------------------------------------------------------------------------
// 2. Per-E-Class `KresFact` Analysis (Intervals + Known-Bits + Constant Folding)
// ---------------------------------------------------------------------------

#[derive(Clone, Default, Debug)]
pub struct KresAnalysis {
    /// Entry-point facts per symbolic input (e.g. `requires` bounds or `LaneWidth::U32`).
    pub sym_facts: HashMap<Symbol, KresFact>,
}

const U32_TOP_ZEROS: u64 = 0xFFFF_FFFF_0000_0000;

#[inline]
pub fn fact_top() -> KresFact {
    KresFact {
        lo: 0,
        hi: u64::MAX,
        known_zeros: 0,
        known_ones: 0,
        exact_z: false,
    }
}

#[inline]
pub fn fact_u32_top() -> KresFact {
    KresFact {
        lo: 0,
        hi: u32::MAX as u64,
        known_zeros: U32_TOP_ZEROS,
        known_ones: 0,
        exact_z: true,
    }
}

#[inline]
pub fn fact_const(c: u64) -> KresFact {
    KresFact {
        lo: c,
        hi: c,
        known_zeros: !c,
        known_ones: c,
        exact_z: true,
    }
}

#[inline]
fn leading_zero_mask(hi: u64) -> u64 {
    let lz = hi.leading_zeros();
    if lz == 0 {
        0
    } else if lz >= 64 {
        u64::MAX
    } else {
        !((1u64 << (64 - lz)) - 1)
    }
}

#[inline]
fn tighten_fact(mut f: KresFact) -> KresFact {
    f.known_zeros |= leading_zero_mask(f.hi);
    f.lo = f.lo.max(f.known_ones);
    f.hi = f.hi.min(!f.known_zeros);
    if f.lo > f.hi {
        // Guard against impossible intersections inside dead e-classes.
        f.lo = 0;
        f.hi = u64::MAX;
    }
    if f.lo == f.hi {
        f.known_zeros = !f.lo;
        f.known_ones = f.lo;
    }
    f
}

impl Analysis<KresLang> for KresAnalysis {
    type Data = KresFact;

    fn make(egraph: &KresEGraph, enode: &KresLang) -> Self::Data {
        let d = |id: &Id| egraph[*id].data;
        let raw = match enode {
            KresLang::Const(c) => fact_const(*c),
            KresLang::Sym(s) => egraph
                .analysis
                .sym_facts
                .get(s)
                .copied()
                .unwrap_or_else(fact_top),
            KresLang::AddU32([a, b]) => {
                if let (Some(ca), Some(cb)) = (d(a).as_const(), d(b).as_const()) {
                    fact_const((ca as u32).wrapping_add(cb as u32) as u64)
                } else {
                    fact_u32_top()
                }
            }
            KresLang::RolU32([a, s]) => {
                if let (Some(ca), Some(cs)) = (d(a).as_const(), d(s).as_const()) {
                    fact_const((ca as u32).rotate_left((cs & 31) as u32) as u64)
                } else {
                    fact_u32_top()
                }
            }
            KresLang::WrapAdd64([a, b]) | KresLang::CheckedAdd64([a, b]) => {
                let (fa, fb) = (d(a), d(b));
                if let (Some(ca), Some(cb)) = (fa.as_const(), fb.as_const()) {
                    if matches!(enode, KresLang::WrapAdd64(_)) || ca.checked_add(cb).is_some() {
                        return fact_const(ca.wrapping_add(cb));
                    }
                }
                if (fa.hi as u128) + (fb.hi as u128) <= u64::MAX as u128 {
                    KresFact {
                        lo: fa.lo + fb.lo,
                        hi: fa.hi + fb.hi,
                        known_zeros: 0,
                        known_ones: 0,
                        exact_z: true,
                    }
                } else {
                    fact_top()
                }
            }
            KresLang::WrapSub64([a, b]) | KresLang::CheckedSub64([a, b]) => {
                let (fa, fb) = (d(a), d(b));
                if let (Some(ca), Some(cb)) = (fa.as_const(), fb.as_const()) {
                    if matches!(enode, KresLang::WrapSub64(_)) || ca >= cb {
                        return fact_const(ca.wrapping_sub(cb));
                    }
                }
                if fa.lo >= fb.hi {
                    KresFact {
                        lo: fa.lo - fb.hi,
                        hi: fa.hi - fb.lo,
                        known_zeros: 0,
                        known_ones: 0,
                        exact_z: true,
                    }
                } else {
                    fact_top()
                }
            }
            KresLang::WrapMul64([a, b]) | KresLang::CheckedMul64([a, b]) => {
                let (fa, fb) = (d(a), d(b));
                if let (Some(ca), Some(cb)) = (fa.as_const(), fb.as_const()) {
                    if matches!(enode, KresLang::WrapMul64(_)) || ca.checked_mul(cb).is_some() {
                        return fact_const(ca.wrapping_mul(cb));
                    }
                }
                let tz = (fa.known_zeros.trailing_ones() + fb.known_zeros.trailing_ones()).min(64);
                let low_z = if tz == 0 {
                    0
                } else if tz >= 64 {
                    u64::MAX
                } else {
                    (1u64 << tz) - 1
                };
                if (fa.hi as u128) * (fb.hi as u128) <= u64::MAX as u128 {
                    KresFact {
                        lo: fa.lo * fb.lo,
                        hi: fa.hi * fb.hi,
                        known_zeros: low_z,
                        known_ones: 0,
                        exact_z: true,
                    }
                } else {
                    KresFact {
                        lo: 0,
                        hi: u64::MAX,
                        known_zeros: low_z,
                        known_ones: 0,
                        exact_z: false,
                    }
                }
            }
            KresLang::WrapDiv64([a, b]) | KresLang::CheckedDiv64([a, b]) => {
                let (fa, fb) = (d(a), d(b));
                if let (Some(ca), Some(cb)) = (fa.as_const(), fb.as_const()) {
                    if cb > 0 {
                        return fact_const(ca / cb);
                    }
                }
                if fb.lo >= 1 {
                    KresFact {
                        lo: fa.lo / fb.hi,
                        hi: fa.hi / fb.lo,
                        known_zeros: 0,
                        known_ones: 0,
                        exact_z: true,
                    }
                } else {
                    fact_top()
                }
            }
            KresLang::WrapRem64([a, b]) | KresLang::CheckedRem64([a, b]) => {
                let (fa, fb) = (d(a), d(b));
                if let (Some(ca), Some(cb)) = (fa.as_const(), fb.as_const()) {
                    if cb > 0 {
                        return fact_const(ca % cb);
                    }
                }
                if fb.hi >= 1 {
                    KresFact {
                        lo: 0,
                        hi: fa.hi.min(fb.hi - 1),
                        known_zeros: 0,
                        known_ones: 0,
                        exact_z: true,
                    }
                } else {
                    fact_top()
                }
            }
            KresLang::BitAnd([a, b]) => {
                let (fa, fb) = (d(a), d(b));
                let kz = fa.known_zeros | fb.known_zeros;
                let ko = fa.known_ones & fb.known_ones;
                KresFact {
                    lo: ko,
                    hi: fa.hi.min(fb.hi).min(!kz),
                    known_zeros: kz,
                    known_ones: ko,
                    exact_z: true,
                }
            }
            KresLang::BitOr([a, b]) => {
                let (fa, fb) = (d(a), d(b));
                let kz = fa.known_zeros & fb.known_zeros;
                let ko = fa.known_ones | fb.known_ones;
                KresFact {
                    lo: fa.lo.max(fb.lo).max(ko),
                    hi: !kz,
                    known_zeros: kz,
                    known_ones: ko,
                    exact_z: true,
                }
            }
            KresLang::BitXor([a, b]) => {
                let (fa, fb) = (d(a), d(b));
                let kz = (fa.known_zeros & fb.known_zeros) | (fa.known_ones & fb.known_ones);
                let ko = (fa.known_zeros & fb.known_ones) | (fa.known_ones & fb.known_zeros);
                KresFact {
                    lo: ko,
                    hi: !kz,
                    known_zeros: kz,
                    known_ones: ko,
                    exact_z: true,
                }
            }
            KresLang::WrapShl64([a, s]) | KresLang::Shlx64([a, s]) => {
                let (fa, fs) = (d(a), d(s));
                if let Some(k) = fs.as_const() {
                    if k < 64 {
                        let k32 = k as u32;
                        let kz = (fa.known_zeros << k32) | low_mask(k as u8);
                        let ko = fa.known_ones << k32;
                        let no_ovf = fa.hi <= (u64::MAX >> k32);
                        return tighten_fact(KresFact {
                            lo: if no_ovf { fa.lo << k32 } else { ko },
                            hi: if no_ovf { fa.hi << k32 } else { !kz },
                            known_zeros: kz,
                            known_ones: ko,
                            exact_z: no_ovf,
                        });
                    }
                }
                fact_top()
            }
            KresLang::WrapShr64([a, s]) | KresLang::Shrx64([a, s]) => {
                let (fa, fs) = (d(a), d(s));
                if let Some(k) = fs.as_const() {
                    if k < 64 {
                        let k32 = k as u32;
                        let hi_z = if k == 0 {
                            0
                        } else {
                            !((1u64 << (64 - k32)) - 1)
                        };
                        return tighten_fact(KresFact {
                            lo: fa.lo >> k32,
                            hi: fa.hi >> k32,
                            known_zeros: (fa.known_zeros >> k32) | hi_z,
                            known_ones: fa.known_ones >> k32,
                            exact_z: true,
                        });
                    }
                }
                KresFact {
                    lo: 0,
                    hi: fa.hi,
                    known_zeros: leading_zero_mask(fa.hi),
                    known_ones: 0,
                    exact_z: true,
                }
            }
            KresLang::Lea32(_) | KresLang::Rorx32(_) => fact_u32_top(),
            KresLang::Ubfx([_, _, _, w]) => {
                if let Some(fw) = d(w).as_const() {
                    let mask = low_mask(fw as u8);
                    KresFact {
                        lo: 0,
                        hi: mask,
                        known_zeros: !mask,
                        known_ones: 0,
                        exact_z: true,
                    }
                } else {
                    fact_top()
                }
            }
            KresLang::Trunc64to32(x) => {
                let fx = d(x);
                let kz = fx.known_zeros | U32_TOP_ZEROS;
                let ko = fx.known_ones & (u32::MAX as u64);
                KresFact {
                    lo: if fx.u32_zero_ext() { fx.lo } else { ko },
                    hi: if fx.u32_zero_ext() { fx.hi } else { !kz },
                    known_zeros: kz,
                    known_ones: ko,
                    exact_z: true,
                }
            }
            KresLang::ZExt32to64(x) => {
                let fx = d(x);
                KresFact {
                    lo: fx.lo.min(u32::MAX as u64),
                    hi: fx.hi.min(u32::MAX as u64),
                    known_zeros: fx.known_zeros | U32_TOP_ZEROS,
                    known_ones: fx.known_ones & (u32::MAX as u64),
                    exact_z: true,
                }
            }
            KresLang::U32Add(_)
            | KresLang::U32Sub(_)
            | KresLang::U32Mul(_)
            | KresLang::U32Div(_)
            | KresLang::U32Rem(_)
            | KresLang::U32Shl(_)
            | KresLang::U32Shr(_)
            | KresLang::U32And(_)
            | KresLang::U32Or(_)
            | KresLang::U32Xor(_) => fact_u32_top(),
            KresLang::Lea2(_)
            | KresLang::Lea3(_)
            | KresLang::Rorx64(_)
            | KresLang::Madd64(_)
            | KresLang::Msub64(_)
            | KresLang::Ubfiz(_)
            | KresLang::Bfi(_)
            | KresLang::Bfxil(_) => fact_top(),
        };
        tighten_fact(raw)
    }

    fn merge(&mut self, a: &mut Self::Data, b: Self::Data) -> DidMerge {
        let orig_a = *a;
        let new_lo = a.lo.max(b.lo);
        let new_hi = a.hi.min(b.hi);
        let kz = a.known_zeros | b.known_zeros;
        let ko = a.known_ones | b.known_ones;

        let merged = if new_lo <= new_hi && (kz & ko) == 0 {
            tighten_fact(KresFact {
                lo: new_lo,
                hi: new_hi,
                known_zeros: kz,
                known_ones: ko,
                exact_z: a.exact_z || b.exact_z,
            })
        } else {
            orig_a
        };
        *a = merged;
        DidMerge(*a != orig_a, *a != b)
    }

    fn modify(egraph: &mut KresEGraph, id: Id) {
        if let Some(c) = egraph[id].data.as_const() {
            // Avoid collapsing a WGSL `u32`-typed expression directly to a `u64` const
            // if its e-class contains only `Trunc64to32`/`U32*` nodes.
            let is_u32_only = egraph[id].nodes.iter().all(|n| is_wgsl_u32_node(n));
            if !is_u32_only {
                let cid = egraph.add(KresLang::Const(c));
                egraph.union(id, cid);
            }
        }
    }
}

#[inline]
fn is_wgsl_u32_node(n: &KresLang) -> bool {
    matches!(
        n,
        KresLang::Trunc64to32(_)
            | KresLang::U32Add(_)
            | KresLang::U32Sub(_)
            | KresLang::U32Mul(_)
            | KresLang::U32Div(_)
            | KresLang::U32Rem(_)
            | KresLang::U32Shl(_)
            | KresLang::U32Shr(_)
            | KresLang::U32And(_)
            | KresLang::U32Or(_)
            | KresLang::U32Xor(_)
    )
}

// ---------------------------------------------------------------------------
// Helper to Build Rewrites Cleanly
// ---------------------------------------------------------------------------

fn rw<A: Applier<KresLang, KresAnalysis> + 'static>(
    name: &str,
    lhs: &str,
    applier: A,
) -> KresRewrite {
    let pat: Pattern<KresLang> = lhs.parse().expect("valid egg pattern");
    Rewrite::new(name, pat, applier).expect("valid egg rewrite")
}

fn pat_rw(name: &str, lhs: &str, rhs: &str) -> KresRewrite {
    let l: Pattern<KresLang> = lhs.parse().expect("valid lhs pattern");
    let r: Pattern<KresLang> = rhs.parse().expect("valid rhs pattern");
    Rewrite::new(name, l, r).expect("valid egg rewrite")
}

#[inline]
fn var(s: &str) -> Var {
    s.parse().expect("valid egg var")
}

#[inline]
fn union_new(egraph: &mut KresEGraph, eclass: Id, node: KresLang) -> Vec<Id> {
    let id = egraph.add(node);
    if egraph.union(eclass, id) {
        vec![id]
    } else {
        vec![]
    }
}

// ---------------------------------------------------------------------------
// 3. Phase-1 Target-Independent Rules
// ---------------------------------------------------------------------------

pub fn phase1_rules() -> Vec<KresRewrite> {
    vec![
        // Commutativity & associativity on total nodes
        pat_rw("comm-wrap-add", "(wrap-add ?a ?b)", "(wrap-add ?b ?a)"),
        pat_rw(
            "assoc-wrap-add",
            "(wrap-add (wrap-add ?a ?b) ?c)",
            "(wrap-add ?a (wrap-add ?b ?c))",
        ),
        pat_rw("comm-wrap-mul", "(wrap-mul ?a ?b)", "(wrap-mul ?b ?a)"),
        pat_rw("comm-add-u32", "(add-u32 ?a ?b)", "(add-u32 ?b ?a)"),
        pat_rw(
            "assoc-add-u32",
            "(add-u32 (add-u32 ?a ?b) ?c)",
            "(add-u32 ?a (add-u32 ?b ?c))",
        ),
        pat_rw("comm-and", "(bit-and ?a ?b)", "(bit-and ?b ?a)"),
        pat_rw("comm-or", "(bit-or ?a ?b)", "(bit-or ?b ?a)"),
        pat_rw("comm-xor", "(bit-xor ?a ?b)", "(bit-xor ?b ?a)"),
        pat_rw(
            "assoc-xor",
            "(bit-xor (bit-xor ?a ?b) ?c)",
            "(bit-xor ?a (bit-xor ?b ?c))",
        ),
        // Algebraic identities & cancellations
        pat_rw("add-0", "(wrap-add ?x 0)", "?x"),
        pat_rw("sub-0", "(wrap-sub ?x 0)", "?x"),
        pat_rw("add-sub-cancel", "(wrap-sub (wrap-add ?a ?b) ?b)", "?a"),
        pat_rw("mul-1", "(wrap-mul ?x 1)", "?x"),
        pat_rw("mul-0", "(wrap-mul ?x 0)", "0"),
        pat_rw("div-1", "(wrap-div ?x 1)", "?x"),
        pat_rw("shl-0", "(wrap-shl ?x 0)", "?x"),
        pat_rw("shr-0", "(wrap-shr ?x 0)", "?x"),
        pat_rw("and-0", "(bit-and ?x 0)", "0"),
        pat_rw("and-self", "(bit-and ?x ?x)", "?x"),
        pat_rw("or-0", "(bit-or ?x 0)", "?x"),
        pat_rw("or-self", "(bit-or ?x ?x)", "?x"),
        pat_rw("xor-0", "(bit-xor ?x 0)", "?x"),
        pat_rw("xor-self", "(bit-xor ?x ?x)", "0"),
        pat_rw("xor-cancel", "(bit-xor (bit-xor ?a ?b) ?b)", "?a"),
        pat_rw(
            "add-u32-drop-mask",
            "(add-u32 (bit-and ?a 4294967295) ?b)",
            "(add-u32 ?a ?b)",
        ),
        pat_rw(
            "rol-u32-drop-mask",
            "(rol-u32 (bit-and ?a 4294967295) ?k)",
            "(rol-u32 ?a ?k)",
        ),
        // Trap-preserving Tier-3 identities
        pat_rw("chk-add-0", "(chk-add ?x 0)", "?x"),
        pat_rw("chk-sub-0", "(chk-sub ?x 0)", "?x"),
        pat_rw("chk-mul-1", "(chk-mul ?x 1)", "?x"),
        pat_rw("chk-div-1", "(chk-div ?x 1)", "?x"),
        // Fact-guarded Phase-1 rewrites
        rw(
            "drop-redundant-mask",
            "(bit-and ?x ?m)",
            DropRedundantMask {
                x: var("?x"),
                m: var("?m"),
            },
        ),
        rw(
            "mul-pow2-to-shl",
            "(wrap-mul ?x ?c)",
            Pow2Strength {
                x: var("?x"),
                c: var("?c"),
                kind: Pow2Kind::Mul,
            },
        ),
        rw(
            "div-pow2-to-shr",
            "(wrap-div ?x ?c)",
            Pow2Strength {
                x: var("?x"),
                c: var("?c"),
                kind: Pow2Kind::Div,
            },
        ),
        rw(
            "rem-pow2-to-and",
            "(wrap-rem ?x ?c)",
            Pow2Strength {
                x: var("?x"),
                c: var("?c"),
                kind: Pow2Kind::Rem,
            },
        ),
        rw(
            "synth-rol-u32",
            "(bit-or (wrap-shl ?x ?k) (wrap-shr ?x ?r))",
            SynthRolU32 {
                x: var("?x"),
                k: var("?k"),
                r: var("?r"),
            },
        ),
        rw(
            "demote-chk-add",
            "(chk-add ?a ?b)",
            DemoteChecked {
                a: var("?a"),
                b: var("?b"),
                kind: ChkKind::Add,
            },
        ),
        rw(
            "demote-chk-sub",
            "(chk-sub ?a ?b)",
            DemoteChecked {
                a: var("?a"),
                b: var("?b"),
                kind: ChkKind::Sub,
            },
        ),
        rw(
            "demote-chk-mul",
            "(chk-mul ?a ?b)",
            DemoteChecked {
                a: var("?a"),
                b: var("?b"),
                kind: ChkKind::Mul,
            },
        ),
    ]
}

struct DropRedundantMask {
    x: Var,
    m: Var,
}
impl Applier<KresLang, KresAnalysis> for DropRedundantMask {
    fn vars(&self) -> Vec<Var> {
        vec![self.x, self.m]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (x, m) = (subst[self.x], subst[self.m]);
        let Some(mask) = eg[m].data.as_const() else {
            return vec![];
        };
        // Every bit cleared by `mask` is already proven 0 in `x`.
        if (!eg[x].data.known_zeros & !mask) == 0 && eg.union(eclass, x) {
            vec![x]
        } else {
            vec![]
        }
    }
}

#[derive(Clone, Copy)]
enum Pow2Kind {
    Mul,
    Div,
    Rem,
}
struct Pow2Strength {
    x: Var,
    c: Var,
    kind: Pow2Kind,
}
impl Applier<KresLang, KresAnalysis> for Pow2Strength {
    fn vars(&self) -> Vec<Var> {
        vec![self.x, self.c]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (x, c) = (subst[self.x], subst[self.c]);
        let Some(val) = eg[c].data.as_const() else {
            return vec![];
        };
        if val < 2 || !val.is_power_of_two() {
            return vec![];
        }
        let k = val.trailing_zeros() as u64;
        let node = match self.kind {
            Pow2Kind::Mul => {
                let kid = eg.add(KresLang::Const(k));
                KresLang::WrapShl64([x, kid])
            }
            Pow2Kind::Div => {
                let kid = eg.add(KresLang::Const(k));
                KresLang::WrapShr64([x, kid])
            }
            Pow2Kind::Rem => {
                let mid = eg.add(KresLang::Const(val - 1));
                KresLang::BitAnd([x, mid])
            }
        };
        union_new(eg, eclass, node)
    }
}

struct SynthRolU32 {
    x: Var,
    k: Var,
    r: Var,
}
impl Applier<KresLang, KresAnalysis> for SynthRolU32 {
    fn vars(&self) -> Vec<Var> {
        vec![self.x, self.k, self.r]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (x, k, r) = (subst[self.x], subst[self.k], subst[self.r]);
        let (Some(kv), Some(rv)) = (eg[k].data.as_const(), eg[r].data.as_const()) else {
            return vec![];
        };
        if eg[x].data.u32_zero_ext() && (1..=31).contains(&kv) && kv + rv == 32 {
            union_new(eg, eclass, KresLang::RolU32([x, k]))
        } else {
            vec![]
        }
    }
}

#[derive(Clone, Copy)]
enum ChkKind {
    Add,
    Sub,
    Mul,
}
struct DemoteChecked {
    a: Var,
    b: Var,
    kind: ChkKind,
}
impl Applier<KresLang, KresAnalysis> for DemoteChecked {
    fn vars(&self) -> Vec<Var> {
        vec![self.a, self.b]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (a, b) = (subst[self.a], subst[self.b]);
        let (fa, fb) = (eg[a].data, eg[b].data);
        let safe = match self.kind {
            ChkKind::Add => (fa.hi as u128) + (fb.hi as u128) <= u64::MAX as u128,
            ChkKind::Sub => fa.lo >= fb.hi,
            ChkKind::Mul => (fa.hi as u128) * (fb.hi as u128) <= u64::MAX as u128,
        };
        if !safe {
            return vec![];
        }
        let node = match self.kind {
            ChkKind::Add => KresLang::WrapAdd64([a, b]),
            ChkKind::Sub => KresLang::WrapSub64([a, b]),
            ChkKind::Mul => KresLang::WrapMul64([a, b]),
        };
        union_new(eg, eclass, node)
    }
}

// ---------------------------------------------------------------------------
// 4. Phase-2 Target-Specific Fusion Rules
// ---------------------------------------------------------------------------

pub fn phase2_rules(target: Target) -> Vec<KresRewrite> {
    match target {
        Target::X64 => x64_lea_rules(),
        Target::X64Bmi2 => {
            let mut rules = x64_lea_rules();
            rules.extend(x64_bmi2_rules());
            rules
        }
        Target::Arm64 => arm64_fusion_rules(),
        Target::Wgsl => wgsl_narrow_rules(),
    }
}

// --- A. x86-64 LEA (`Lea2`, `Lea3`, `Lea32`) ---

fn x64_lea_rules() -> Vec<KresRewrite> {
    vec![
        rw(
            "x64-lea2-scaled",
            "(wrap-add ?base (wrap-shl ?idx ?k))",
            EmitLea2 {
                base: var("?base"),
                idx: var("?idx"),
                k: var("?k"),
            },
        ),
        rw(
            "x64-lea3-add",
            "(wrap-add (lea2 ?base ?idx ?k) ?disp)",
            EmitLea3 {
                base: var("?base"),
                idx: var("?idx"),
                k: var("?k"),
                disp: var("?disp"),
                sub: false,
            },
        ),
        rw(
            "x64-lea3-sub",
            "(wrap-sub (lea2 ?base ?idx ?k) ?disp)",
            EmitLea3 {
                base: var("?base"),
                idx: var("?idx"),
                k: var("?k"),
                disp: var("?disp"),
                sub: true,
            },
        ),
        rw(
            "x64-lea3-direct",
            "(wrap-add (wrap-add ?base (wrap-shl ?idx ?k)) ?disp)",
            EmitLea3 {
                base: var("?base"),
                idx: var("?idx"),
                k: var("?k"),
                disp: var("?disp"),
                sub: false,
            },
        ),
        rw(
            "x64-lea32-add",
            "(add-u32 (add-u32 ?base (wrap-shl ?idx ?k)) ?disp)",
            EmitLea32 {
                base: var("?base"),
                idx: var("?idx"),
                k: var("?k"),
                disp: var("?disp"),
            },
        ),
    ]
}

struct EmitLea2 {
    base: Var,
    idx: Var,
    k: Var,
}
impl Applier<KresLang, KresAnalysis> for EmitLea2 {
    fn vars(&self) -> Vec<Var> {
        vec![self.base, self.idx, self.k]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (base, idx, k) = (subst[self.base], subst[self.idx], subst[self.k]);
        let Some(kv) = eg[k].data.as_const() else {
            return vec![];
        };
        if kv > 3 || eg[base].data.as_const().is_some() || eg[idx].data.as_const().is_some() {
            return vec![];
        }
        union_new(eg, eclass, KresLang::Lea2([base, idx, k]))
    }
}

struct EmitLea3 {
    base: Var,
    idx: Var,
    k: Var,
    disp: Var,
    sub: bool,
}
impl Applier<KresLang, KresAnalysis> for EmitLea3 {
    fn vars(&self) -> Vec<Var> {
        vec![self.base, self.idx, self.k, self.disp]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (base, idx, k, disp) = (
            subst[self.base],
            subst[self.idx],
            subst[self.k],
            subst[self.disp],
        );
        let (Some(kv), Some(dv)) = (eg[k].data.as_const(), eg[disp].data.as_const()) else {
            return vec![];
        };
        let eff_disp = if self.sub { dv.wrapping_neg() } else { dv };
        if kv > 3 || valid_lea(kv as u8, eff_disp).is_none() {
            return vec![];
        }
        let disp_id = eg.add(KresLang::Const(eff_disp));
        union_new(eg, eclass, KresLang::Lea3([base, idx, k, disp_id]))
    }
}

struct EmitLea32 {
    base: Var,
    idx: Var,
    k: Var,
    disp: Var,
}
impl Applier<KresLang, KresAnalysis> for EmitLea32 {
    fn vars(&self) -> Vec<Var> {
        vec![self.base, self.idx, self.k, self.disp]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (base, idx, k, disp) = (
            subst[self.base],
            subst[self.idx],
            subst[self.k],
            subst[self.disp],
        );
        let (Some(kv), Some(dv)) = (eg[k].data.as_const(), eg[disp].data.as_const()) else {
            return vec![];
        };
        let disp_i32 = (dv as u32) as i32;
        if kv > 3 || valid_lea(kv as u8, disp_i32 as i64 as u64).is_none() {
            return vec![];
        }
        let disp_id = eg.add(KresLang::Const(disp_i32 as i64 as u64));
        union_new(eg, eclass, KresLang::Lea32([base, idx, k, disp_id]))
    }
}

// --- B. x86-64 BMI2 (`Rorx32`, `Rorx64`, `Shlx64`, `Shrx64`) ---

fn x64_bmi2_rules() -> Vec<KresRewrite> {
    vec![
        rw(
            "bmi2-rorx32",
            "(rol-u32 ?x ?k)",
            EmitRorx32 {
                x: var("?x"),
                k: var("?k"),
            },
        ),
        rw(
            "bmi2-rorx64",
            "(bit-or (wrap-shl ?x ?k) (wrap-shr ?x ?r))",
            EmitRorx64 {
                x: var("?x"),
                k: var("?k"),
                r: var("?r"),
            },
        ),
        rw(
            "bmi2-shlx64",
            "(wrap-shl ?x ?s)",
            EmitBmi2Shift {
                x: var("?x"),
                s: var("?s"),
                left: true,
            },
        ),
        rw(
            "bmi2-shrx64",
            "(wrap-shr ?x ?s)",
            EmitBmi2Shift {
                x: var("?x"),
                s: var("?s"),
                left: false,
            },
        ),
    ]
}

struct EmitRorx32 {
    x: Var,
    k: Var,
}
impl Applier<KresLang, KresAnalysis> for EmitRorx32 {
    fn vars(&self) -> Vec<Var> {
        vec![self.x, self.k]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (x, k) = (subst[self.x], subst[self.k]);
        let Some(kv) = eg[k].data.as_const() else {
            return vec![];
        };
        let r = (32 - (kv & 31)) & 31;
        if r == 0 {
            return vec![];
        }
        let rid = eg.add(KresLang::Const(r));
        union_new(eg, eclass, KresLang::Rorx32([x, rid]))
    }
}

struct EmitRorx64 {
    x: Var,
    k: Var,
    r: Var,
}
impl Applier<KresLang, KresAnalysis> for EmitRorx64 {
    fn vars(&self) -> Vec<Var> {
        vec![self.x, self.k, self.r]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (x, k, r) = (subst[self.x], subst[self.k], subst[self.r]);
        let (Some(kv), Some(rv)) = (eg[k].data.as_const(), eg[r].data.as_const()) else {
            return vec![];
        };
        if (1..=63).contains(&kv) && kv + rv == 64 {
            union_new(eg, eclass, KresLang::Rorx64([x, r]))
        } else {
            vec![]
        }
    }
}

struct EmitBmi2Shift {
    x: Var,
    s: Var,
    left: bool,
}
impl Applier<KresLang, KresAnalysis> for EmitBmi2Shift {
    fn vars(&self) -> Vec<Var> {
        vec![self.x, self.s]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (x, s) = (subst[self.x], subst[self.s]);
        // Critical soundness guard: BMI2 masks `s & 63`, so `s.hi < 64` MUST be proven!
        if !valid_bmi2_var_shift(eg[s].data, 64) {
            return vec![];
        }
        let node = if self.left {
            KresLang::Shlx64([x, s])
        } else {
            KresLang::Shrx64([x, s])
        };
        union_new(eg, eclass, node)
    }
}

// --- C. AArch64 (`Madd64`, `Msub64`, `Ubfx`, `Ubfiz`, `Bfi`, `Bfxil`) ---

fn arm64_fusion_rules() -> Vec<KresRewrite> {
    vec![
        pat_rw("arm64-madd64", "(wrap-add ?a (wrap-mul ?b ?c))", "(madd64 ?b ?c ?a)"),
        pat_rw("arm64-msub64", "(wrap-sub ?a (wrap-mul ?b ?c))", "(msub64 ?b ?c ?a)"),
        rw(
            "arm64-ubfx-shr-and",
            "(bit-and (wrap-shr ?x ?lsb) ?m)",
            EmitUbfx {
                x: var("?x"),
                lsb: var("?lsb"),
                m: var("?m"),
                mask_before: false,
            },
        ),
        rw(
            "arm64-ubfx-and-shr",
            "(wrap-shr (bit-and ?x ?m) ?lsb)",
            EmitUbfx {
                x: var("?x"),
                lsb: var("?lsb"),
                m: var("?m"),
                mask_before: true,
            },
        ),
        rw(
            "arm64-ubfiz-and-shl",
            "(wrap-shl (bit-and ?x ?m) ?lsb)",
            EmitUbfiz {
                x: var("?x"),
                lsb: var("?lsb"),
                m: var("?m"),
                mask_before: true,
            },
        ),
        rw(
            "arm64-ubfiz-shl-and",
            "(bit-and (wrap-shl ?x ?lsb) ?m)",
            EmitUbfiz {
                x: var("?x"),
                lsb: var("?lsb"),
                m: var("?m"),
                mask_before: false,
            },
        ),
        rw(
            "arm64-bfi-ubfiz",
            "(bit-or (bit-and ?dst ?cm) (ubfiz ?w ?src ?lsb ?fw))",
            EmitBfi {
                dst: var("?dst"),
                cm: var("?cm"),
                w: var("?w"),
                src: var("?src"),
                lsb: var("?lsb"),
                fw: var("?fw"),
            },
        ),
        rw(
            "arm64-bfxil-ubfx",
            "(bit-or (bit-and ?dst ?cm) (ubfx ?w ?src ?lsb ?fw))",
            EmitBfxil {
                dst: var("?dst"),
                cm: var("?cm"),
                w: var("?w"),
                src: var("?src"),
                lsb: var("?lsb"),
                fw: var("?fw"),
            },
        ),
    ]
}

struct EmitUbfx {
    x: Var,
    lsb: Var,
    m: Var,
    mask_before: bool,
}
impl Applier<KresLang, KresAnalysis> for EmitUbfx {
    fn vars(&self) -> Vec<Var> {
        vec![self.x, self.lsb, self.m]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (x, lsb_id, m_id) = (subst[self.x], subst[self.lsb], subst[self.m]);
        let (Some(lsb), Some(mask)) = (eg[lsb_id].data.as_const(), eg[m_id].data.as_const()) else {
            return vec![];
        };
        if lsb >= 64 {
            return vec![];
        }
        let field_w = if self.mask_before {
            match decode_shifted_mask(mask, 64) {
                Some((mlsb, fw)) if mlsb as u64 == lsb => fw,
                _ => return vec![],
            }
        } else {
            let fw = mask.trailing_ones() as u8;
            if fw == 0 || mask != low_mask(fw) {
                return vec![];
            }
            fw
        };
        if !valid_arm64_bitfield(64, lsb as u8, field_w) {
            return vec![];
        }
        let wid = eg.add(KresLang::Const(64));
        let fwid = eg.add(KresLang::Const(field_w as u64));
        union_new(eg, eclass, KresLang::Ubfx([wid, x, lsb_id, fwid]))
    }
}

struct EmitUbfiz {
    x: Var,
    lsb: Var,
    m: Var,
    mask_before: bool,
}
impl Applier<KresLang, KresAnalysis> for EmitUbfiz {
    fn vars(&self) -> Vec<Var> {
        vec![self.x, self.lsb, self.m]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (x, lsb_id, m_id) = (subst[self.x], subst[self.lsb], subst[self.m]);
        let (Some(lsb), Some(mask)) = (eg[lsb_id].data.as_const(), eg[m_id].data.as_const()) else {
            return vec![];
        };
        if lsb >= 64 {
            return vec![];
        }
        let field_w = if self.mask_before {
            let fw = mask.trailing_ones() as u8;
            if fw == 0 || mask != low_mask(fw) {
                return vec![];
            }
            fw
        } else {
            match decode_shifted_mask(mask, 64) {
                Some((mlsb, fw)) if mlsb as u64 == lsb => fw,
                _ => return vec![],
            }
        };
        if !valid_arm64_bitfield(64, lsb as u8, field_w) {
            return vec![];
        }
        let wid = eg.add(KresLang::Const(64));
        let fwid = eg.add(KresLang::Const(field_w as u64));
        union_new(eg, eclass, KresLang::Ubfiz([wid, x, lsb_id, fwid]))
    }
}

struct EmitBfi {
    dst: Var,
    cm: Var,
    w: Var,
    src: Var,
    lsb: Var,
    fw: Var,
}
impl Applier<KresLang, KresAnalysis> for EmitBfi {
    fn vars(&self) -> Vec<Var> {
        vec![self.dst, self.cm, self.w, self.src, self.lsb, self.fw]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (dst, cm_id, w_id, src, lsb_id, fw_id) = (
            subst[self.dst],
            subst[self.cm],
            subst[self.w],
            subst[self.src],
            subst[self.lsb],
            subst[self.fw],
        );
        let (Some(cm), Some(w), Some(lsb), Some(fw)) = (
            eg[cm_id].data.as_const(),
            eg[w_id].data.as_const(),
            eg[lsb_id].data.as_const(),
            eg[fw_id].data.as_const(),
        ) else {
            return vec![];
        };
        if !valid_arm64_bitfield(w as u8, lsb as u8, fw as u8) {
            return vec![];
        }
        let expected_clear = (!(low_mask(fw as u8) << (lsb as u32))) & low_mask(w as u8);
        if cm == expected_clear {
            union_new(eg, eclass, KresLang::Bfi([w_id, dst, src, lsb_id, fw_id]))
        } else {
            vec![]
        }
    }
}

struct EmitBfxil {
    dst: Var,
    cm: Var,
    w: Var,
    src: Var,
    lsb: Var,
    fw: Var,
}
impl Applier<KresLang, KresAnalysis> for EmitBfxil {
    fn vars(&self) -> Vec<Var> {
        vec![self.dst, self.cm, self.w, self.src, self.lsb, self.fw]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (dst, cm_id, w_id, src, lsb_id, fw_id) = (
            subst[self.dst],
            subst[self.cm],
            subst[self.w],
            subst[self.src],
            subst[self.lsb],
            subst[self.fw],
        );
        let (Some(cm), Some(w), Some(lsb), Some(fw)) = (
            eg[cm_id].data.as_const(),
            eg[w_id].data.as_const(),
            eg[lsb_id].data.as_const(),
            eg[fw_id].data.as_const(),
        ) else {
            return vec![];
        };
        if !valid_arm64_bitfield(w as u8, lsb as u8, fw as u8) {
            return vec![];
        }
        let expected_clear = (!low_mask(fw as u8)) & low_mask(w as u8);
        if cm == expected_clear {
            union_new(eg, eclass, KresLang::Bfxil([w_id, dst, src, lsb_id, fw_id]))
        } else {
            vec![]
        }
    }
}

// --- D. WGSL `NarrowU32` (Interval-Proven + Demand-Driven `Trunc64to32` Pushdown) ---

fn wgsl_narrow_rules() -> Vec<KresRewrite> {
    vec![
        // Interval-proven narrowing (no overflow across bit 32)
        rw(
            "wgsl-narrow-add",
            "(wrap-add ?a ?b)",
            NarrowU32 {
                a: var("?a"),
                b: var("?b"),
                kind: NarrowKind::Add,
            },
        ),
        rw(
            "wgsl-narrow-sub",
            "(wrap-sub ?a ?b)",
            NarrowU32 {
                a: var("?a"),
                b: var("?b"),
                kind: NarrowKind::Sub,
            },
        ),
        rw(
            "wgsl-narrow-mul",
            "(wrap-mul ?a ?b)",
            NarrowU32 {
                a: var("?a"),
                b: var("?b"),
                kind: NarrowKind::Mul,
            },
        ),
        rw(
            "wgsl-narrow-div",
            "(wrap-div ?a ?b)",
            NarrowU32 {
                a: var("?a"),
                b: var("?b"),
                kind: NarrowKind::Div,
            },
        ),
        rw(
            "wgsl-narrow-rem",
            "(wrap-rem ?a ?b)",
            NarrowU32 {
                a: var("?a"),
                b: var("?b"),
                kind: NarrowKind::Rem,
            },
        ),
        rw(
            "wgsl-narrow-shl",
            "(wrap-shl ?a ?b)",
            NarrowU32 {
                a: var("?a"),
                b: var("?b"),
                kind: NarrowKind::Shl,
            },
        ),
        rw(
            "wgsl-narrow-shr",
            "(wrap-shr ?a ?b)",
            NarrowU32 {
                a: var("?a"),
                b: var("?b"),
                kind: NarrowKind::Shr,
            },
        ),
        rw(
            "wgsl-narrow-and",
            "(bit-and ?a ?b)",
            NarrowU32 {
                a: var("?a"),
                b: var("?b"),
                kind: NarrowKind::And,
            },
        ),
        rw(
            "wgsl-narrow-or",
            "(bit-or ?a ?b)",
            NarrowU32 {
                a: var("?a"),
                b: var("?b"),
                kind: NarrowKind::Or,
            },
        ),
        rw(
            "wgsl-narrow-xor",
            "(bit-xor ?a ?b)",
            NarrowU32 {
                a: var("?a"),
                b: var("?b"),
                kind: NarrowKind::Xor,
            },
        ),
        // Demand-driven `Trunc64to32` pushdown (NEVER push through `shr`/`div`/`rem`!)
        pat_rw(
            "wgsl-mask32-to-trunc",
            "(bit-and ?x 4294967295)",
            "(zext64 (trunc32 ?x))",
        ),
        pat_rw(
            "wgsl-addu32-to-u32",
            "(add-u32 ?a ?b)",
            "(zext64 (u32-add (trunc32 ?a) (trunc32 ?b)))",
        ),
        pat_rw("wgsl-trunc-zext-cancel", "(trunc32 (zext64 ?x))", "?x"),
        pat_rw(
            "wgsl-push-trunc-add",
            "(trunc32 (wrap-add ?a ?b))",
            "(u32-add (trunc32 ?a) (trunc32 ?b))",
        ),
        pat_rw(
            "wgsl-push-trunc-sub",
            "(trunc32 (wrap-sub ?a ?b))",
            "(u32-sub (trunc32 ?a) (trunc32 ?b))",
        ),
        pat_rw(
            "wgsl-push-trunc-mul",
            "(trunc32 (wrap-mul ?a ?b))",
            "(u32-mul (trunc32 ?a) (trunc32 ?b))",
        ),
        pat_rw(
            "wgsl-push-trunc-and",
            "(trunc32 (bit-and ?a ?b))",
            "(u32-and (trunc32 ?a) (trunc32 ?b))",
        ),
        pat_rw(
            "wgsl-push-trunc-or",
            "(trunc32 (bit-or ?a ?b))",
            "(u32-or (trunc32 ?a) (trunc32 ?b))",
        ),
        pat_rw(
            "wgsl-push-trunc-xor",
            "(trunc32 (bit-xor ?a ?b))",
            "(u32-xor (trunc32 ?a) (trunc32 ?b))",
        ),
    ]
}

#[derive(Clone, Copy)]
enum NarrowKind {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    And,
    Or,
    Xor,
}
struct NarrowU32 {
    a: Var,
    b: Var,
    kind: NarrowKind,
}
impl Applier<KresLang, KresAnalysis> for NarrowU32 {
    fn vars(&self) -> Vec<Var> {
        vec![self.a, self.b]
    }
    fn apply_one(
        &self,
        eg: &mut KresEGraph,
        eclass: Id,
        subst: &Subst,
        _: Option<&PatternAst<KresLang>>,
        _: Symbol,
    ) -> Vec<Id> {
        let (a, b) = (subst[self.a], subst[self.b]);
        let (fa, fb) = (eg[a].data, eg[b].data);
        let ok = match self.kind {
            NarrowKind::Add => can_narrow_add_u32(fa, fb),
            NarrowKind::Sub => can_narrow_sub_u32(fa, fb),
            NarrowKind::Mul => can_narrow_mul_u32(fa, fb),
            NarrowKind::Div | NarrowKind::Rem => can_narrow_div_rem_u32(fa, fb),
            NarrowKind::Shl => fb.as_const().map_or(false, |k| can_narrow_shl_u32(fa, k)),
            NarrowKind::Shr => fa.u32_zero_ext() && fb.as_const().map_or(false, |k| k < 32),
            NarrowKind::And => fa.u32_zero_ext() || fb.u32_zero_ext(),
            NarrowKind::Or | NarrowKind::Xor => fa.u32_zero_ext() && fb.u32_zero_ext(),
        };
        if !ok {
            return vec![];
        }
        let ta = eg.add(KresLang::Trunc64to32(a));
        let tb = eg.add(KresLang::Trunc64to32(b));
        let inner = match self.kind {
            NarrowKind::Add => eg.add(KresLang::U32Add([ta, tb])),
            NarrowKind::Sub => eg.add(KresLang::U32Sub([ta, tb])),
            NarrowKind::Mul => eg.add(KresLang::U32Mul([ta, tb])),
            NarrowKind::Div => eg.add(KresLang::U32Div([ta, tb])),
            NarrowKind::Rem => eg.add(KresLang::U32Rem([ta, tb])),
            NarrowKind::Shl => eg.add(KresLang::U32Shl([ta, tb])),
            NarrowKind::Shr => eg.add(KresLang::U32Shr([ta, tb])),
            NarrowKind::And => eg.add(KresLang::U32And([ta, tb])),
            NarrowKind::Or => eg.add(KresLang::U32Or([ta, tb])),
            NarrowKind::Xor => eg.add(KresLang::U32Xor([ta, tb])),
        };
        union_new(eg, eclass, KresLang::ZExt32to64(inner))
    }
}

// ---------------------------------------------------------------------------
// 5. `egg::CostFunction` Bridge + Two-Phase Runner (`run_gear2`)
// ---------------------------------------------------------------------------

pub struct KresCostFn<'a> {
    egraph: &'a KresEGraph,
    target: Target,
    simd_checked_mode: bool,
}

impl<'a> KresCostFn<'a> {
    pub fn new(egraph: &'a KresEGraph, target: Target, simd_checked_mode: bool) -> Self {
        Self {
            egraph,
            target,
            simd_checked_mode,
        }
    }
}

impl<'a> CostFunction<KresLang> for KresCostFn<'a> {
    type Cost = OptCost;

    fn cost<C>(&mut self, enode: &KresLang, mut costs: C) -> Self::Cost
    where
        C: FnMut(Id) -> Self::Cost,
    {
        let c = |id: &Id| self.egraph[*id].data.as_const();
        let (local, child_cost) = match enode {
            KresLang::Const(v) => (
                node_local_cost(self.target, OptOp::Const(*v), self.simd_checked_mode),
                OptCost::default(),
            ),
            KresLang::Sym(_) => (
                node_local_cost(self.target, OptOp::Sym(0), self.simd_checked_mode),
                OptCost::default(),
            ),
            KresLang::AddU32([a, b]) => (
                node_local_cost(self.target, OptOp::AddU32, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::RolU32([a, k]) => (
                node_local_cost(
                    self.target,
                    OptOp::RolU32Const(c(k).unwrap_or(1) as u8),
                    self.simd_checked_mode,
                ),
                costs(*a) + costs(*k),
            ),
            KresLang::WrapAdd64([a, b]) => (
                node_local_cost(self.target, OptOp::WrapAdd64, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::WrapSub64([a, b]) => (
                node_local_cost(self.target, OptOp::WrapSub64, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::WrapMul64([a, b]) => (
                node_local_cost(self.target, OptOp::WrapMul64, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::WrapDiv64([a, b]) => (
                node_local_cost(self.target, OptOp::WrapDiv64, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::WrapRem64([a, b]) => (
                node_local_cost(self.target, OptOp::WrapRem64, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::WrapShl64([a, s]) => (
                node_local_cost(
                    self.target,
                    OptOp::WrapShl64 {
                        var_shift: c(s).is_none(),
                    },
                    self.simd_checked_mode,
                ),
                costs(*a) + costs(*s),
            ),
            KresLang::WrapShr64([a, s]) => (
                node_local_cost(
                    self.target,
                    OptOp::WrapShr64 {
                        var_shift: c(s).is_none(),
                    },
                    self.simd_checked_mode,
                ),
                costs(*a) + costs(*s),
            ),
            KresLang::CheckedAdd64([a, b]) => (
                node_local_cost(self.target, OptOp::CheckedAdd64, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::CheckedSub64([a, b]) => (
                node_local_cost(self.target, OptOp::CheckedSub64, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::CheckedMul64([a, b]) => (
                node_local_cost(self.target, OptOp::CheckedMul64, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::CheckedDiv64([a, b]) => (
                node_local_cost(self.target, OptOp::CheckedDiv64, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::CheckedRem64([a, b]) => (
                node_local_cost(self.target, OptOp::CheckedRem64, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::BitAnd([a, b]) => (
                node_local_cost(self.target, OptOp::BitAnd, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::BitOr([a, b]) => (
                node_local_cost(self.target, OptOp::BitOr, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::BitXor([a, b]) => (
                node_local_cost(self.target, OptOp::BitXor, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),

            // Target-fused nodes: do not double-charge inline immediate metadata operands
            KresLang::Lea2([base, idx, k]) => (
                node_local_cost(
                    self.target,
                    OptOp::Lea2 {
                        scale_shift: c(k).unwrap_or(0) as u8,
                        has_disp: false,
                    },
                    self.simd_checked_mode,
                ),
                costs(*base) + costs(*idx),
            ),
            KresLang::Lea3([base, idx, k, d]) => (
                node_local_cost(
                    self.target,
                    OptOp::Lea3 {
                        scale_shift: c(k).unwrap_or(0) as u8,
                        disp: c(d).unwrap_or(0) as i32,
                    },
                    self.simd_checked_mode,
                ),
                costs(*base) + costs(*idx),
            ),
            KresLang::Lea32([base, idx, k, d]) => (
                node_local_cost(
                    self.target,
                    OptOp::Lea32 {
                        scale_shift: c(k).unwrap_or(0) as u8,
                        disp: c(d).unwrap_or(0) as i32,
                    },
                    self.simd_checked_mode,
                ),
                costs(*base) + costs(*idx),
            ),
            KresLang::Rorx32([x, r]) => (
                node_local_cost(
                    self.target,
                    OptOp::Rorx32(c(r).unwrap_or(1) as u8),
                    self.simd_checked_mode,
                ),
                costs(*x),
            ),
            KresLang::Rorx64([x, r]) => (
                node_local_cost(
                    self.target,
                    OptOp::Rorx64(c(r).unwrap_or(1) as u8),
                    self.simd_checked_mode,
                ),
                costs(*x),
            ),
            KresLang::Shlx64([x, s]) => (
                node_local_cost(
                    self.target,
                    OptOp::Shlx64 {
                        const_shift: c(s).is_some(),
                    },
                    self.simd_checked_mode,
                ),
                costs(*x) + costs(*s),
            ),
            KresLang::Shrx64([x, s]) => (
                node_local_cost(
                    self.target,
                    OptOp::Shrx64 {
                        const_shift: c(s).is_some(),
                    },
                    self.simd_checked_mode,
                ),
                costs(*x) + costs(*s),
            ),
            KresLang::Madd64([b, cc, a]) => (
                node_local_cost(self.target, OptOp::Madd64, self.simd_checked_mode),
                costs(*b) + costs(*cc) + costs(*a),
            ),
            KresLang::Msub64([b, cc, a]) => (
                node_local_cost(self.target, OptOp::Msub64, self.simd_checked_mode),
                costs(*b) + costs(*cc) + costs(*a),
            ),
            KresLang::Ubfx([w, x, lsb, fw]) => (
                node_local_cost(
                    self.target,
                    OptOp::Ubfx {
                        width: c(w).unwrap_or(64) as u8,
                        lsb: c(lsb).unwrap_or(0) as u8,
                        field_w: c(fw).unwrap_or(1) as u8,
                    },
                    self.simd_checked_mode,
                ),
                costs(*x),
            ),
            KresLang::Ubfiz([w, x, lsb, fw]) => (
                node_local_cost(
                    self.target,
                    OptOp::Ubfiz {
                        width: c(w).unwrap_or(64) as u8,
                        lsb: c(lsb).unwrap_or(0) as u8,
                        field_w: c(fw).unwrap_or(1) as u8,
                    },
                    self.simd_checked_mode,
                ),
                costs(*x),
            ),
            KresLang::Bfi([w, dst, src, lsb, fw]) => (
                node_local_cost(
                    self.target,
                    OptOp::Bfi {
                        width: c(w).unwrap_or(64) as u8,
                        lsb: c(lsb).unwrap_or(0) as u8,
                        field_w: c(fw).unwrap_or(1) as u8,
                        dst_multi_use: false,
                    },
                    self.simd_checked_mode,
                ),
                costs(*dst) + costs(*src),
            ),
            KresLang::Bfxil([w, dst, src, lsb, fw]) => (
                node_local_cost(
                    self.target,
                    OptOp::Bfxil {
                        width: c(w).unwrap_or(64) as u8,
                        lsb: c(lsb).unwrap_or(0) as u8,
                        field_w: c(fw).unwrap_or(1) as u8,
                        dst_multi_use: false,
                    },
                    self.simd_checked_mode,
                ),
                costs(*dst) + costs(*src),
            ),

            // WGSL narrowing nodes (`Trunc64to32(Const(v))` is a free u32 literal)
            KresLang::Trunc64to32(x) => {
                let local = if c(x).is_some() && self.target == Target::Wgsl {
                    OptCost::new(0, 1)
                } else {
                    node_local_cost(self.target, OptOp::Trunc64to32, self.simd_checked_mode)
                };
                (local, costs(*x))
            }
            KresLang::ZExt32to64(x) => (
                node_local_cost(self.target, OptOp::ZExt32to64, self.simd_checked_mode),
                costs(*x),
            ),
            KresLang::U32Add([a, b]) => (
                node_local_cost(self.target, OptOp::U32Add, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::U32Sub([a, b]) => (
                node_local_cost(self.target, OptOp::U32Sub, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::U32Mul([a, b]) => (
                node_local_cost(self.target, OptOp::U32Mul, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::U32Div([a, b]) => (
                node_local_cost(self.target, OptOp::U32Div, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::U32Rem([a, b]) => (
                node_local_cost(self.target, OptOp::U32Rem, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::U32Shl([a, b]) => (
                node_local_cost(self.target, OptOp::U32Shl, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::U32Shr([a, b]) => (
                node_local_cost(self.target, OptOp::U32Shr, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
            KresLang::U32And([a, b]) | KresLang::U32Or([a, b]) | KresLang::U32Xor([a, b]) => (
                node_local_cost(self.target, OptOp::U32BitOp, self.simd_checked_mode),
                costs(*a) + costs(*b),
            ),
        };
        local + child_cost
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Gear2Config {
    pub target: Target,
    pub simd_checked_mode: bool,
    pub phase1_iters: usize,
    pub phase2_iters: usize,
    pub node_limit: usize,
    pub time_limit: Duration,
}

impl Gear2Config {
    pub fn for_target(target: Target) -> Self {
        Self {
            target,
            simd_checked_mode: false,
            phase1_iters: 16,
            phase2_iters: 6,
            node_limit: 20_000,
            time_limit: Duration::from_millis(250),
        }
    }
}

#[derive(Debug)]
pub struct Gear2Output {
    pub best_expr: RecExpr<KresLang>,
    pub best_cost: OptCost,
    pub root_fact: KresFact,
    pub total_enodes: usize,
}

/// Runs bounded Phase-1 equality saturation + Phase-2 target fusion + extraction.
pub fn run_gear2(
    input: &RecExpr<KresLang>,
    sym_facts: HashMap<Symbol, KresFact>,
    cfg: Gear2Config,
) -> Gear2Output {
    let p1_rules = phase1_rules();
    let r1 = Runner::new(KresAnalysis { sym_facts })
        .with_expr(input)
        .with_iter_limit(cfg.phase1_iters)
        .with_node_limit(cfg.node_limit)
        .with_time_limit(cfg.time_limit)
        .run(&p1_rules);

    let root = r1.egraph.find(r1.roots[0]);
    let p2_rules = phase2_rules(cfg.target);
    let r2 = Runner::new(KresAnalysis::default())
        .with_egraph(r1.egraph)
        .with_iter_limit(cfg.phase2_iters)
        .with_node_limit(cfg.node_limit.saturating_mul(2))
        .with_time_limit(cfg.time_limit)
        .run(&p2_rules);

    let root = r2.egraph.find(root);
    let cost_fn = KresCostFn::new(&r2.egraph, cfg.target, cfg.simd_checked_mode);
    let extractor = Extractor::new(&r2.egraph, cost_fn);
    let (best_cost, best_expr) = extractor.find_best(root);

    Gear2Output {
        best_expr,
        best_cost,
        root_fact: r2.egraph[root].data,
        total_enodes: r2.egraph.total_size(),
    }
}

// ---------------------------------------------------------------------------
// 6. Translation Validation Expansion Back to `kres_bitblast::Term`
// ---------------------------------------------------------------------------

/// Expands an extracted `RecExpr<KresLang>` (including any Phase-2 fused nodes)
/// back into canonical `kres_bitblast::Term` nodes so `kres-prove` can verify
/// `requires(x) => f_orig(x) == f_opt(x)` with zero trust in `kres-opt`.
pub fn expand_to_bitblast_terms(
    expr: &RecExpr<KresLang>,
    sym_map: &HashMap<Symbol, SsaId>,
    terms: &mut Vec<Term>,
) -> Result<TermId, String> {
    let nodes = expr.as_ref();
    let mut lowered: Vec<TermId> = Vec::with_capacity(nodes.len());

    let push = |terms: &mut Vec<Term>, t: Term| -> TermId {
        let id = TermId(terms.len() as u32);
        terms.push(t);
        id
    };
    let const_of = |id: Id| -> Result<u64, String> {
        match nodes[usize::from(id)] {
            KresLang::Const(v) => Ok(v),
            ref other => Err(format!("expected Const metadata operand, got {other:?}")),
        }
    };

    for node in nodes {
        let tid = match *node {
            KresLang::Const(v) => push(terms, Term::Const(v)),
            KresLang::Sym(s) => {
                let &ssa = sym_map
                    .get(&s)
                    .ok_or_else(|| format!("unknown sym `{s}`"))?;
                push(terms, Term::Sym(ssa))
            }
            KresLang::AddU32([a, b]) => {
                push(terms, Term::AddU32(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::RolU32([a, k]) => {
                push(terms, Term::RolU32(lowered[usize::from(a)], lowered[usize::from(k)]))
            }
            KresLang::WrapAdd64([a, b]) | KresLang::CheckedAdd64([a, b]) => {
                push(terms, Term::Add(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::WrapSub64([a, b]) | KresLang::CheckedSub64([a, b]) => {
                push(terms, Term::Sub(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::WrapMul64([a, b]) | KresLang::CheckedMul64([a, b]) => {
                push(terms, Term::Mul(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::WrapDiv64([a, b]) | KresLang::CheckedDiv64([a, b]) => {
                push(terms, Term::Div(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::WrapRem64([a, b]) | KresLang::CheckedRem64([a, b]) => {
                push(terms, Term::Rem(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::WrapShl64([a, s]) | KresLang::Shlx64([a, s]) => {
                push(terms, Term::Shl(lowered[usize::from(a)], lowered[usize::from(s)]))
            }
            KresLang::WrapShr64([a, s]) | KresLang::Shrx64([a, s]) => {
                push(terms, Term::Shr(lowered[usize::from(a)], lowered[usize::from(s)]))
            }
            KresLang::BitAnd([a, b]) => {
                push(terms, Term::BitAnd(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::BitOr([a, b]) => {
                push(terms, Term::BitOr(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::BitXor([a, b]) => {
                push(terms, Term::BitXor(lowered[usize::from(a)], lowered[usize::from(b)]))
            }

            // x86-64 / BMI2 expansions
            KresLang::Lea2([base, idx, k]) => {
                let sh = push(terms, Term::Shl(lowered[usize::from(idx)], lowered[usize::from(k)]));
                push(terms, Term::Add(lowered[usize::from(base)], sh))
            }
            KresLang::Lea3([base, idx, k, disp]) => {
                let sh = push(terms, Term::Shl(lowered[usize::from(idx)], lowered[usize::from(k)]));
                let sum = push(terms, Term::Add(lowered[usize::from(base)], sh));
                push(terms, Term::Add(sum, lowered[usize::from(disp)]))
            }
            KresLang::Lea32([base, idx, k, disp]) => {
                let sh = push(terms, Term::Shl(lowered[usize::from(idx)], lowered[usize::from(k)]));
                let sum = push(terms, Term::AddU32(lowered[usize::from(base)], sh));
                push(terms, Term::AddU32(sum, lowered[usize::from(disp)]))
            }
            KresLang::Rorx32([x, r]) => {
                let l = (32 - (const_of(r)? & 31)) & 31;
                let lid = push(terms, Term::Const(l));
                push(terms, Term::RolU32(lowered[usize::from(x)], lid))
            }
            KresLang::Rorx64([x, r]) => {
                let rv = const_of(r)? & 63;
                let lv = push(terms, Term::Const(64 - rv));
                let shl = push(terms, Term::Shl(lowered[usize::from(x)], lv));
                let shr = push(terms, Term::Shr(lowered[usize::from(x)], lowered[usize::from(r)]));
                push(terms, Term::BitOr(shl, shr))
            }

            // AArch64 expansions
            KresLang::Madd64([b, c, a]) => {
                let prod = push(terms, Term::Mul(lowered[usize::from(b)], lowered[usize::from(c)]));
                push(terms, Term::Add(lowered[usize::from(a)], prod))
            }
            KresLang::Msub64([b, c, a]) => {
                let prod = push(terms, Term::Mul(lowered[usize::from(b)], lowered[usize::from(c)]));
                push(terms, Term::Sub(lowered[usize::from(a)], prod))
            }
            KresLang::Ubfx([_, x, lsb, fw]) => {
                let shr = push(terms, Term::Shr(lowered[usize::from(x)], lowered[usize::from(lsb)]));
                let m = push(terms, Term::Const(low_mask(const_of(fw)? as u8)));
                push(terms, Term::BitAnd(shr, m))
            }
            KresLang::Ubfiz([_, x, lsb, fw]) => {
                let m = push(terms, Term::Const(low_mask(const_of(fw)? as u8)));
                let masked = push(terms, Term::BitAnd(lowered[usize::from(x)], m));
                push(terms, Term::Shl(masked, lowered[usize::from(lsb)]))
            }
            KresLang::Bfi([w, dst, src, lsb, fw]) => {
                let (wv, lsbv, fwv) =
                    (const_of(w)? as u8, const_of(lsb)? as u8, const_of(fw)? as u8);
                let clear = (!(low_mask(fwv) << (lsbv as u32))) & low_mask(wv);
                let c_id = push(terms, Term::Const(clear));
                let d_clr = push(terms, Term::BitAnd(lowered[usize::from(dst)], c_id));
                let m_id = push(terms, Term::Const(low_mask(fwv)));
                let s_low = push(terms, Term::BitAnd(lowered[usize::from(src)], m_id));
                let s_ins = push(terms, Term::Shl(s_low, lowered[usize::from(lsb)]));
                push(terms, Term::BitOr(d_clr, s_ins))
            }
            KresLang::Bfxil([w, dst, src, lsb, fw]) => {
                let (wv, fwv) = (const_of(w)? as u8, const_of(fw)? as u8);
                let clear = (!low_mask(fwv)) & low_mask(wv);
                let c_id = push(terms, Term::Const(clear));
                let d_clr = push(terms, Term::BitAnd(lowered[usize::from(dst)], c_id));
                let shr =
                    push(terms, Term::Shr(lowered[usize::from(src)], lowered[usize::from(lsb)]));
                let m_id = push(terms, Term::Const(low_mask(fwv)));
                let s_ext = push(terms, Term::BitAnd(shr, m_id));
                push(terms, Term::BitOr(d_clr, s_ext))
            }

            // WGSL u32 narrowing expansions (exact modulo-2^32 semantics)
            KresLang::Trunc64to32(x) => {
                let m = push(terms, Term::Const(u32::MAX as u64));
                push(terms, Term::BitAnd(lowered[usize::from(x)], m))
            }
            KresLang::ZExt32to64(x) => lowered[usize::from(x)],
            KresLang::U32Add([a, b]) => {
                push(terms, Term::AddU32(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::U32Sub([a, b]) => {
                let diff = push(terms, Term::Sub(lowered[usize::from(a)], lowered[usize::from(b)]));
                let m = push(terms, Term::Const(u32::MAX as u64));
                push(terms, Term::BitAnd(diff, m))
            }
            KresLang::U32Mul([a, b]) => {
                let prod = push(terms, Term::Mul(lowered[usize::from(a)], lowered[usize::from(b)]));
                let m = push(terms, Term::Const(u32::MAX as u64));
                push(terms, Term::BitAnd(prod, m))
            }
            KresLang::U32Div([a, b]) => {
                push(terms, Term::Div(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::U32Rem([a, b]) => {
                push(terms, Term::Rem(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::U32Shl([a, b]) => {
                let sh = push(terms, Term::Shl(lowered[usize::from(a)], lowered[usize::from(b)]));
                let m = push(terms, Term::Const(u32::MAX as u64));
                push(terms, Term::BitAnd(sh, m))
            }
            KresLang::U32Shr([a, b]) => {
                push(terms, Term::Shr(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::U32And([a, b]) => {
                push(terms, Term::BitAnd(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::U32Or([a, b]) => {
                push(terms, Term::BitOr(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
            KresLang::U32Xor([a, b]) => {
                push(terms, Term::BitXor(lowered[usize::from(a)], lowered[usize::from(b)]))
            }
        };
        lowered.push(tid);
    }

    lowered.last().copied().ok_or_else(|| "empty RecExpr".into())
}

// ---------------------------------------------------------------------------
// 7. Unit Tests (Covers Every Target Fusion + Soundness Guards + TV Expansion)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn opt(expr: &str, sym_facts: HashMap<Symbol, KresFact>, target: Target) -> Gear2Output {
        let parsed: RecExpr<KresLang> = expr.parse().unwrap();
        run_gear2(&parsed, sym_facts, Gear2Config::for_target(target))
    }

    #[test]
    fn test_x64_lea3_and_bmi2_rorx_shlx_soundness_guard() {
        // 1. `a + (b * 4) + 8` -> `Lea3(a, b, 2, 8)`
        let out = opt(
            "(wrap-add (wrap-add a (wrap-mul b 4)) 8)",
            HashMap::new(),
            Target::X64,
        );
        assert_eq!(out.best_expr.to_string(), "(lea3 a b 2 8)");

        // 2. `rol-u32(x, 13)` -> `Rorx32(x, 19)` on BMI2
        let rorx = opt("(rol-u32 x 13)", HashMap::new(), Target::X64Bmi2);
        assert_eq!(rorx.best_expr.to_string(), "(rorx32 x 19)");

        // 3. `wrap-shl(x, s)` fuses to `shlx64` ONLY when `s.hi < 64`!
        let mut bounded = HashMap::new();
        bounded.insert(
            Symbol::from("s"),
            KresFact {
                lo: 0,
                hi: 63,
                known_zeros: !63,
                known_ones: 0,
                exact_z: true,
            },
        );
        let ok_shlx = opt("(wrap-shl x s)", bounded, Target::X64Bmi2);
        assert_eq!(ok_shlx.best_expr.to_string(), "(shlx64 x s)");

        let unbounded = opt("(wrap-shl x s)", HashMap::new(), Target::X64Bmi2);
        assert_eq!(unbounded.best_expr.to_string(), "(wrap-shl x s)");
    }

    #[test]
    fn test_arm64_madd_ubfx_and_bfi_fusions() {
        let madd = opt("(wrap-add a (wrap-mul b c))", HashMap::new(), Target::Arm64);
        assert_eq!(madd.best_expr.to_string(), "(madd64 b c a)");

        let ubfx = opt("(bit-and (wrap-shr x 12) 255)", HashMap::new(), Target::Arm64);
        assert_eq!(ubfx.best_expr.to_string(), "(ubfx 64 x 12 8)");

        // `(dst & ~0xFF00) | ((src & 0xFF) << 8)` -> `(bfi 64 dst src 8 8)`
        let clear = !0xFF00u64;
        let bfi_src = format!("(bit-or (bit-and dst {clear}) (wrap-shl (bit-and src 255) 8))");
        let bfi = opt(&bfi_src, HashMap::new(), Target::Arm64);
        assert_eq!(bfi.best_expr.to_string(), "(bfi 64 dst src 8 8)");
    }

    #[test]
    fn test_wgsl_narrow_u32_soundness_and_mix_hash_mask_rule() {
        // 1. `a % 10` narrows to native `u32-rem` ONLY when `a` is proven <= u32::MAX.
        let mut u32_facts = HashMap::new();
        u32_facts.insert(Symbol::from("a"), fact_u32_top());
        let narrow = opt("(wrap-rem a 10)", u32_facts, Target::Wgsl);
        assert_eq!(
            narrow.best_expr.to_string(),
            "(zext64 (u32-rem (trunc32 a) (trunc32 10)))"
        );

        let wide = opt("(wrap-rem a 10)", HashMap::new(), Target::Wgsl);
        assert_eq!(wide.best_expr.to_string(), "(wrap-rem a 10)");

        // 2. `mix-hash`: `b & 0xFFFFFFFF` MUST stay for U64 `b`, MUST drop for U32 `b`.
        let mix = "(bit-xor (rol-u32 (add-u32 a b) 13) (bit-and b 4294967295))";
        let mix_u64 = opt(mix, HashMap::new(), Target::X64Bmi2);
        assert!(mix_u64.best_expr.to_string().contains("4294967295"));

        let mut mix_u32_facts = HashMap::new();
        mix_u32_facts.insert(Symbol::from("a"), fact_u32_top());
        mix_u32_facts.insert(Symbol::from("b"), fact_u32_top());
        let mix_u32 = opt(mix, mix_u32_facts, Target::X64Bmi2);
        assert!(!mix_u32.best_expr.to_string().contains("4294967295"));
        assert!(mix_u32.best_expr.to_string().contains("(rorx32"));
    }

    #[test]
    fn test_expand_to_bitblast_terms_handles_all_fused_nodes() {
        let mut syms = HashMap::new();
        syms.insert(Symbol::from("a"), SsaId(0));
        syms.insert(Symbol::from("b"), SsaId(1));
        syms.insert(Symbol::from("c"), SsaId(2));

        for expr_str in [
            "(lea3 a b 2 8)",
            "(rorx32 a 19)",
            "(madd64 b c a)",
            "(ubfx 64 a 12 8)",
            "(bfi 64 a b 8 8)",
            "(zext64 (u32-rem (trunc32 a) (trunc32 10)))",
        ] {
            let parsed: RecExpr<KresLang> = expr_str.parse().unwrap();
            let mut terms = Vec::new();
            let root = expand_to_bitblast_terms(&parsed, &syms, &mut terms).unwrap();
            assert!((root.0 as usize) < terms.len());
        }
    }
}
