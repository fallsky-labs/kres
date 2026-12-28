//! Shared target-independent IR for `ring 0` parallel kernels
//! consumed by `par_check`, `codegen_wgsl`, `codegen_x64`, and `codegen_arm64`.

/// Straight-line unary `u32` kernel ops lowered from an eligible `ring 0` `def-fn`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum MapU32Op {
    /// Checked `x + c` (traps `101` unless `verified_no_trap`).
    AddConst(u32),
    /// Wrapping `add-u32` mod 2^32 (never traps).
    AddWrapConst(u32),
    /// Checked `x - c` (traps `101` unless `verified_no_trap`).
    SubConst(u32),
    /// Wrapping `x * c` mod 2^32 (never traps).
    MulWrapConst(u32),
    BitAndConst(u32),
    BitOrConst(u32),
    BitXorConst(u32),
    /// Wrapping `rol-u32` by `c & 31` (never traps).
    RolConst(u8),
    /// Checked `x << c` (traps `101` if `c >= 32`).
    ShlConst(u8),
    /// Checked `x >> c` (traps `101` if `c >= 32`).
    ShrConst(u8),
}

impl MapU32Op {
    #[inline]
    pub const fn imm_u32(self) -> Option<u32> {
        match self {
            Self::AddConst(c)
            | Self::AddWrapConst(c)
            | Self::SubConst(c)
            | Self::MulWrapConst(c)
            | Self::BitAndConst(c)
            | Self::BitOrConst(c)
            | Self::BitXorConst(c) => Some(c),
            Self::RolConst(_) | Self::ShlConst(_) | Self::ShrConst(_) => None,
        }
    }
}

/// Verified `no-trap` + `associative` + `identity` `u32` monoid ops.
/// Callers must gate emission on `verified_no_trap && verified_assoc`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AssocU32Op {
    /// Wrapping `add-u32` (identity: `0`).
    AddWrap,
    /// Wrapping `mul-u32` mod 2^32 (identity: `1`).
    MulWrap,
    /// Bitwise `&` (identity: `u32::MAX`).
    BitAnd,
    /// Bitwise `|` (identity: `0`).
    BitOr,
    /// Bitwise `^` (identity: `0`).
    BitXor,
    /// Unsigned minimum (identity: `u32::MAX`).
    MinU32,
    /// Unsigned maximum (identity: `0`).
    MaxU32,
}

impl AssocU32Op {
    #[inline]
    pub const fn identity(self) -> u32 {
        match self {
            Self::AddWrap | Self::BitOr | Self::BitXor | Self::MaxU32 => 0,
            Self::MulWrap => 1,
            Self::BitAnd | Self::MinU32 => u32::MAX,
        }
    }

    #[inline]
    pub const fn is_commutative(self) -> bool {
        true
    }
}

/// Parallel data-plane collective / map operation kind.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParOp {
    Map,
    Zip,
    Fold,
    Scan,
}

impl ParOp {
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Map => "map",
            Self::Zip => "zip",
            Self::Fold => "fold",
            Self::Scan => "scan",
        }
    }

    #[inline]
    pub const fn is_binary(self) -> bool {
        !matches!(self, Self::Map)
    }

    #[inline]
    pub const fn needs_assoc_proof(self) -> bool {
        matches!(self, Self::Fold | Self::Scan)
    }

    #[inline]
    pub const fn fuel_multiplier(self) -> u32 {
        match self {
            Self::Scan => 2, // Blelloch up-sweep + down-sweep bound
            Self::Map | Self::Zip | Self::Fold => 1,
        }
    }
}

/// Lane element width for parallel data-plane kernels.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LaneWidth {
    U32,
    U64,
}

impl LaneWidth {
    #[inline]
    pub const fn max_val(self) -> u64 {
        match self {
            Self::U32 => u32::MAX as u64,
            Self::U64 => u64::MAX,
        }
    }

    #[inline]
    pub const fn byte_width(self) -> u32 {
        match self {
            Self::U32 => 4,
            Self::U64 => 8,
        }
    }

    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::U32 => "u32",
            Self::U64 => "u64",
        }
    }
}

/// Unsigned comparison operator used inside `ring 0` kernel IR.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum CmpOp {
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
}

/// Symbolic SSA/local variable identifier inside a `ring 0` kernel body.
#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Debug)]
pub struct VarId(pub u32);

/// Binary operator inside `ring 0` parallel kernel IR.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    Shl,
    Shr,
    AddU32,
    RolU32,
    BitAnd,
    BitOr,
    BitXor,
    Cmp(CmpOp),
    And,
    Or,
}

/// Pure scalar expression inside a `ring 0` parallel kernel.
#[derive(Clone, PartialEq, Eq, Debug)]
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

/// Straight-line and structured-branch statements inside a `ring 0` parallel kernel.
#[derive(Clone, PartialEq, Eq, Debug)]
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

/// Fully lowered `ring 0` parallel kernel specification shared across backends.
#[derive(Clone, PartialEq, Eq, Debug)]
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn map_and_assoc_helpers_match_contracts() {
        assert_eq!(MapU32Op::AddConst(7).imm_u32(), Some(7));
        assert_eq!(MapU32Op::RolConst(13).imm_u32(), None);
        assert_eq!(AssocU32Op::AddWrap.identity(), 0);
        assert_eq!(AssocU32Op::MulWrap.identity(), 1);
        assert_eq!(AssocU32Op::BitAnd.identity(), u32::MAX);
        assert_eq!(AssocU32Op::MinU32.identity(), u32::MAX);
        assert!(AssocU32Op::BitXor.is_commutative());
        assert_eq!(ParOp::Scan.fuel_multiplier(), 2);
        assert!(ParOp::Fold.needs_assoc_proof());
        assert!(!ParOp::Zip.needs_assoc_proof());
        assert!(ParOp::Zip.is_binary());
        assert!(!ParOp::Map.is_binary());
        assert_eq!(LaneWidth::U32.max_val(), u32::MAX as u64);
        assert_eq!(LaneWidth::U64.byte_width(), 8);
    }
}
