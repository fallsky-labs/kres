//! Target-specific cost model, fusion guard predicates, and `ring 0` expansion
//! for Kres Gear-2 e-graph extraction (`kres-opt`, outside the TCB).

use std::ops::Add;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Target {
    X64,
    X64Bmi2,
    Arm64,
    Wgsl,
}

/// Sound per-e-class fact lattice attached to the Phase-1 / Phase-2 e-graph.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct KresFact {
    pub lo: u64,
    pub hi: u64,
    pub known_zeros: u64,
    pub known_ones: u64,
    pub exact_z: bool,
}

impl KresFact {
    #[inline]
    pub fn u32_zero_ext(self) -> bool {
        self.hi <= u32::MAX as u64
            || (self.known_zeros & 0xFFFF_FFFF_0000_0000) == 0xFFFF_FFFF_0000_0000
    }

    #[inline]
    pub fn as_const(self) -> Option<u64> {
        if self.lo == self.hi {
            Some(self.lo)
        } else {
            None
        }
    }
}

/// Lexicographic extraction cost: `(latency_units, size_tie_break)`.
/// Uses saturating addition so repeated DAG e-classes never overflow.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Debug, Default)]
pub struct OptCost {
    pub primary: u32,
    pub tie_break: u32,
}

impl OptCost {
    pub const fn new(primary: u32, tie_break: u32) -> Self {
        Self { primary, tie_break }
    }

    pub const INF: Self = Self {
        primary: u32::MAX / 2,
        tie_break: u32::MAX / 2,
    };

    #[inline]
    pub fn saturating_add(self, rhs: Self) -> Self {
        Self {
            primary: self.primary.saturating_add(rhs.primary),
            tie_break: self.tie_break.saturating_add(rhs.tie_break),
        }
    }

    #[inline]
    pub fn as_lp_f64(self) -> f64 {
        // Packs `(primary, tie_break)` into a single scalar objective for `egg::LpExtractor`.
        (self.primary as f64) + (self.tie_break as f64) * 1e-4
    }
}

impl Add for OptCost {
    type Output = Self;
    fn add(self, rhs: Self) -> Self {
        self.saturating_add(rhs)
    }
}

/// Phase-2 target-aware e-node vocabulary (coexists in the same e-classes as `ring 0` ops).
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum OptOp {
    Const(u64),
    Sym(u32),
    // Core total & checked ops
    AddU32,
    RolU32Const(u8),
    WrapAdd64,
    WrapSub64,
    WrapMul64,
    WrapDiv64,
    WrapRem64,
    WrapShl64 { var_shift: bool },
    WrapShr64 { var_shift: bool },
    CheckedAdd64,
    CheckedSub64,
    CheckedMul64,
    CheckedDiv64,
    CheckedRem64,
    BitAnd,
    BitOr,
    BitXor,
    // x86-64 / BMI2 fused nodes
    Lea2 { scale_shift: u8, has_disp: bool },
    Lea3 { scale_shift: u8, disp: i32 },
    Lea32 { scale_shift: u8, disp: i32 },
    Rorx32(u8),
    Rorx64(u8),
    Shlx64 { const_shift: bool },
    Shrx64 { const_shift: bool },
    // AArch64 fused nodes
    Madd64,
    Msub64,
    Ubfx { width: u8, lsb: u8, field_w: u8 },
    Ubfiz { width: u8, lsb: u8, field_w: u8 },
    Bfi { width: u8, lsb: u8, field_w: u8, dst_multi_use: bool },
    Bfxil { width: u8, lsb: u8, field_w: u8, dst_multi_use: bool },
    // WGSL narrowing nodes
    Trunc64to32,
    ZExt32to64,
    U32Add,
    U32Sub,
    U32Mul,
    U32Div,
    U32Rem,
    U32Shl,
    U32Shr,
    U32BitOp,
}

/// Computes the local node cost (added to child costs in `egg::CostFunction::cost`,
/// or returned directly by `egg::LpCostFunction::node_cost`).
pub fn node_local_cost(target: Target, op: OptOp, simd_checked_mode: bool) -> OptCost {
    use OptCost as C;
    use Target as T;

    let chk_penalty = |t: T| match (t, simd_checked_mode) {
        (T::X64 | T::X64Bmi2, true) => C::new(60, 40),
        (T::Arm64, true) => C::new(40, 25),
        (T::X64 | T::X64Bmi2, false) => C::new(40, 25),
        (T::Arm64, false) => C::new(30, 20),
        (T::Wgsl, _) => C::new(50, 40),
    };

    match (target, op) {
        (_, OptOp::Sym(_)) => C::new(0, 0),
        (T::X64 | T::X64Bmi2, OptOp::Const(v)) => {
            if v <= u32::MAX as u64 {
                C::new(0, 1)
            } else {
                C::new(0, 4)
            }
        }
        (T::Arm64, OptOp::Const(v)) => {
            if v <= 0xFFFF {
                C::new(0, 1)
            } else {
                C::new(0, 3)
            }
        }
        (T::Wgsl, OptOp::Const(_)) => C::new(0, 1),

        // Core ops
        (T::X64 | T::X64Bmi2 | T::Arm64, OptOp::BitAnd | OptOp::BitOr | OptOp::BitXor) => {
            C::new(10, 10)
        }
        (T::Wgsl, OptOp::BitAnd | OptOp::BitOr | OptOp::BitXor) => C::new(20, 20),

        (T::X64 | T::X64Bmi2 | T::Arm64, OptOp::WrapAdd64 | OptOp::WrapSub64) => C::new(10, 10),
        (T::Wgsl, OptOp::WrapAdd64 | OptOp::WrapSub64) => C::new(45, 50),

        (_, OptOp::AddU32) => C::new(10, 9),

        (T::X64 | T::X64Bmi2 | T::Arm64, OptOp::WrapMul64) => C::new(30, 15),
        (T::Wgsl, OptOp::WrapMul64) => C::new(120, 100),

        (T::X64 | T::X64Bmi2, OptOp::WrapDiv64 | OptOp::WrapRem64) => C::new(250, 40),
        (T::Arm64, OptOp::WrapDiv64 | OptOp::WrapRem64) => C::new(120, 30),
        (T::Wgsl, OptOp::WrapDiv64 | OptOp::WrapRem64) => C::new(2000, 300),

        (T::X64, OptOp::WrapShl64 { var_shift: true } | OptOp::WrapShr64 { var_shift: true }) => {
            C::new(18, 16)
        }
        (T::X64 | T::X64Bmi2 | T::Arm64, OptOp::WrapShl64 { .. } | OptOp::WrapShr64 { .. }) => {
            C::new(10, 10)
        }
        (T::Wgsl, OptOp::WrapShl64 { var_shift: false } | OptOp::WrapShr64 { var_shift: false }) => {
            C::new(35, 35)
        }
        (T::Wgsl, OptOp::WrapShl64 { var_shift: true } | OptOp::WrapShr64 { var_shift: true }) => {
            C::new(60, 60)
        }

        (T::X64, OptOp::RolU32Const(_)) => C::new(10, 11),
        (T::X64Bmi2, OptOp::RolU32Const(_)) => C::new(10, 8),
        (T::Arm64, OptOp::RolU32Const(_)) => C::new(10, 9),
        (T::Wgsl, OptOp::RolU32Const(_)) => C::new(30, 25),

        // Unproven checked ops stay strictly pricier than proven Wrap* equivalents.
        (t, OptOp::CheckedAdd64 | OptOp::CheckedSub64) => {
            node_local_cost(t, OptOp::WrapAdd64, simd_checked_mode) + chk_penalty(t)
        }
        (t, OptOp::CheckedMul64) => {
            node_local_cost(t, OptOp::WrapMul64, simd_checked_mode) + chk_penalty(t)
        }
        (t, OptOp::CheckedDiv64 | OptOp::CheckedRem64) => {
            node_local_cost(t, OptOp::WrapDiv64, simd_checked_mode) + chk_penalty(t)
        }

        // x86-64 / BMI2 fusions
        (T::X64 | T::X64Bmi2, OptOp::Lea2 { .. } | OptOp::Lea32 { .. }) => C::new(10, 8),
        (T::X64 | T::X64Bmi2, OptOp::Lea3 { .. }) => C::new(22, 9),
        (T::X64Bmi2, OptOp::Rorx32(_) | OptOp::Rorx64(_)) => C::new(10, 8),
        (
            T::X64Bmi2,
            OptOp::Shlx64 { const_shift: false } | OptOp::Shrx64 { const_shift: false },
        ) => C::new(10, 10),
        (
            T::X64Bmi2,
            OptOp::Shlx64 { const_shift: true } | OptOp::Shrx64 { const_shift: true },
        ) => C::new(18, 16),

        // AArch64 fusions
        (T::Arm64, OptOp::Madd64 | OptOp::Msub64) => C::new(30, 12),
        (T::Arm64, OptOp::Ubfx { .. } | OptOp::Ubfiz { .. }) => C::new(10, 10),
        (T::Arm64, OptOp::Bfi { dst_multi_use, .. } | OptOp::Bfxil { dst_multi_use, .. }) => {
            if dst_multi_use {
                C::new(22, 22)
            } else {
                C::new(12, 12)
            }
        }

        // WGSL u32 narrowing
        (T::Wgsl, OptOp::Trunc64to32 | OptOp::ZExt32to64) => C::new(5, 5),
        (
            T::Wgsl,
            OptOp::U32Add | OptOp::U32Sub | OptOp::U32Shl | OptOp::U32Shr | OptOp::U32BitOp,
        ) => C::new(10, 10),
        (T::Wgsl, OptOp::U32Mul) => C::new(20, 15),
        (T::Wgsl, OptOp::U32Div | OptOp::U32Rem) => C::new(90, 40),

        // Disallow foreign target nodes during extraction.
        _ => C::INF,
    }
}

// ---------------------------------------------------------------------------
// Exact Soundness Guard Predicates for Phase-2 Fusion Rules
// ---------------------------------------------------------------------------

#[inline]
pub fn low_mask(w: u8) -> u64 {
    if w >= 64 {
        u64::MAX
    } else {
        (1u64 << w) - 1
    }
}

/// Checks `LEA` displacement (`i32`, sign-extended to 64 bits) and scale (`2^k`, `k in 0..=3`).
#[inline]
pub fn valid_lea(scale_shift: u8, disp_u64: u64) -> Option<i32> {
    if scale_shift > 3 {
        return None;
    }
    i32::try_from(disp_u64 as i64).ok()
}

/// Checks BMI2 `SHLX` / `SHRX`: shift count must never exceed `width - 1`
/// (otherwise hardware masking diverges from Kres's zero/trap-101 semantics).
#[inline]
pub fn valid_bmi2_var_shift(shift_fact: KresFact, width: u8) -> bool {
    shift_fact.hi < (width as u64)
}

/// Checks AArch64 `UBFX` / `UBFIZ` / `BFI` / `BFXIL` bounds (`width` = 32 or 64).
#[inline]
pub fn valid_arm64_bitfield(width: u8, lsb: u8, field_w: u8) -> bool {
    (width == 32 || width == 64) && field_w >= 1 && lsb < width && field_w <= (width - lsb)
}

/// Checks whether a `u64` mask matches `low_mask(w) << lsb` (for `UBFX` / `UBFIZ` / `BFI`).
pub fn decode_shifted_mask(mask: u64, width: u8) -> Option<(u8, u8)> {
    let w_mask = low_mask(width);
    let m = mask & w_mask;
    if m == 0 {
        return None;
    }
    let lsb = m.trailing_zeros() as u8;
    let shifted = m >> lsb;
    let field_w = shifted.trailing_ones() as u8;
    if shifted == low_mask(field_w) && valid_arm64_bitfield(width, lsb, field_w) {
        Some((lsb, field_w))
    } else {
        None
    }
}

/// Soundness predicates for WGSL `u32` narrowing without demand-driven `Trunc64to32`.
pub fn can_narrow_add_u32(a: KresFact, b: KresFact) -> bool {
    (a.hi as u128) + (b.hi as u128) <= u32::MAX as u128
}

pub fn can_narrow_sub_u32(a: KresFact, b: KresFact) -> bool {
    a.u32_zero_ext() && b.u32_zero_ext() && a.lo >= b.hi
}

pub fn can_narrow_mul_u32(a: KresFact, b: KresFact) -> bool {
    (a.hi as u128) * (b.hi as u128) <= u32::MAX as u128
}

pub fn can_narrow_shl_u32(a: KresFact, k: u64) -> bool {
    a.u32_zero_ext() && k < 32 && a.hi <= ((u32::MAX as u64) >> k)
}

pub fn can_narrow_div_rem_u32(a: KresFact, b: KresFact) -> bool {
    a.u32_zero_ext() && b.u32_zero_ext()
}
