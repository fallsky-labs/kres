//! Zero-dependency linear-liveness register allocator and machine-code emitter
//! bridge for extracted Gear-2 `RecExpr<KresLang>` DAGs (`x86-64` & `AArch64`).

use crate::codegen_arm64::{
    Arm64Buf, X0, X1, X10, X11, X12, X13, X14, X15, X2, X3, X4, X5, X6, X7, X8, X9,
};
use crate::codegen_x64::{X64Buf, R10, R11, R8, R9, RAX, RCX, RDI, RDX, RSI};

/// Zero-dependency mirror of `kres_opt::phase2::KresLang` (post-order `RecExpr` slice).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Gear2Node {
    Const(u64),
    /// Symbolic input index (mapped to an initial hardware register via `sym_regs`).
    Sym(u32),

    // Core total `ring 0` ops
    AddU32(usize, usize),
    RolU32Const(usize, u8),
    WrapAdd64(usize, usize),
    WrapSub64(usize, usize),
    WrapMul64(usize, usize),
    BitAnd(usize, usize),
    BitOr(usize, usize),
    BitXor(usize, usize),
    WrapShl64Const(usize, u8),
    WrapShr64Const(usize, u8),

    // x86-64 / BMI2 fused nodes
    Lea2 {
        base: usize,
        idx: usize,
        scale_shift: u8,
    },
    Lea3 {
        base: usize,
        idx: usize,
        scale_shift: u8,
        disp: i32,
    },
    Lea32 {
        base: usize,
        idx: usize,
        scale_shift: u8,
        disp: i32,
    },
    Rorx32 {
        x: usize,
        rot_right: u8,
    },
    Rorx64 {
        x: usize,
        rot_right: u8,
    },
    Shlx64 {
        x: usize,
        shift: usize,
    },
    Shrx64 {
        x: usize,
        shift: usize,
    },

    // AArch64 fused nodes
    Madd64 {
        b: usize,
        c: usize,
        a: usize,
    },
    Msub64 {
        b: usize,
        c: usize,
        a: usize,
    },
    Ubfx {
        width: u8,
        x: usize,
        lsb: u8,
        field_w: u8,
    },
    Ubfiz {
        width: u8,
        x: usize,
        lsb: u8,
        field_w: u8,
    },
    Bfi {
        width: u8,
        dst: usize,
        src: usize,
        lsb: u8,
        field_w: u8,
    },
    Bfxil {
        width: u8,
        dst: usize,
        src: usize,
        lsb: u8,
        field_w: u8,
    },
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum EmitError {
    EmptyDag,
    UnknownSym(u32),
    OutOfRegisters,
    UnsupportedForTarget(&'static str),
    Encode(&'static str),
}

// ---------------------------------------------------------------------------
// Shared Linear Liveness & Caller-Saved Scratch Pool
// ---------------------------------------------------------------------------

fn compute_last_use(nodes: &[Gear2Node]) -> Vec<usize> {
    let mut last = vec![0usize; nodes.len()];
    for (i, &node) in nodes.iter().enumerate() {
        let mut mark = |child: usize| {
            if i > last[child] {
                last[child] = i;
            }
        };
        match node {
            Gear2Node::Const(_) | Gear2Node::Sym(_) => {}
            Gear2Node::RolU32Const(x, _)
            | Gear2Node::WrapShl64Const(x, _)
            | Gear2Node::WrapShr64Const(x, _)
            | Gear2Node::Rorx32 { x, .. }
            | Gear2Node::Rorx64 { x, .. }
            | Gear2Node::Ubfx { x, .. }
            | Gear2Node::Ubfiz { x, .. } => mark(x),

            Gear2Node::AddU32(a, b)
            | Gear2Node::WrapAdd64(a, b)
            | Gear2Node::WrapSub64(a, b)
            | Gear2Node::WrapMul64(a, b)
            | Gear2Node::BitAnd(a, b)
            | Gear2Node::BitOr(a, b)
            | Gear2Node::BitXor(a, b)
            | Gear2Node::Lea2 {
                base: a, idx: b, ..
            }
            | Gear2Node::Lea3 {
                base: a, idx: b, ..
            }
            | Gear2Node::Lea32 {
                base: a, idx: b, ..
            }
            | Gear2Node::Shlx64 { x: a, shift: b }
            | Gear2Node::Shrx64 { x: a, shift: b }
            | Gear2Node::Bfi { dst: a, src: b, .. }
            | Gear2Node::Bfxil { dst: a, src: b, .. } => {
                mark(a);
                mark(b);
            }

            Gear2Node::Madd64 { b, c, a } | Gear2Node::Msub64 { b, c, a } => {
                mark(b);
                mark(c);
                mark(a);
            }
        }
    }
    last
}

struct RegPool {
    pool: &'static [u8],
    /// Bitmask of currently live hardware registers (`bit r == 1` => in use).
    live: u32,
    /// Bitmask of input `Sym` registers that must not be clobbered while still live.
    pinned: u32,
}

impl RegPool {
    fn new(pool: &'static [u8], sym_regs: &[u8]) -> Self {
        let mut live = 0u32;
        for &r in sym_regs {
            live |= 1u32 << r;
        }
        Self {
            pool,
            live,
            pinned: live,
        }
    }

    fn alloc(&mut self) -> Result<u8, EmitError> {
        for &r in self.pool {
            if (self.live & (1u32 << r)) == 0 {
                self.live |= 1u32 << r;
                return Ok(r);
            }
        }
        Err(EmitError::OutOfRegisters)
    }

    /// Reuses `candidate` in-place if it is dying at `step` and not pinned by another live sym.
    fn alloc_or_reuse(
        &mut self,
        candidate_node: usize,
        candidate_reg: u8,
        step: usize,
        last_use: &[usize],
    ) -> Result<(u8, bool), EmitError> {
        if last_use[candidate_node] == step && (self.pinned & (1u32 << candidate_reg)) == 0 {
            Ok((candidate_reg, true))
        } else {
            Ok((self.alloc()?, false))
        }
    }

    fn free_if_dead(
        &mut self,
        node: usize,
        reg: u8,
        step: usize,
        last_use: &[usize],
        keep_reg: u8,
    ) {
        if last_use[node] == step && reg != keep_reg && (self.pinned & (1u32 << reg)) == 0 {
            self.live &= !(1u32 << reg);
        }
    }
}

// ---------------------------------------------------------------------------
// x86-64 / BMI2 Emitter Bridge (`emit_gear2_x64`)
// ---------------------------------------------------------------------------

const X64_SCRATCH_POOL: &[u8] = &[RAX, RCX, RDX, RSI, RDI, R8, R9, R10, R11];

/// Emits x86-64 / BMI2 machine code for `nodes` into `buf`, leaving the root value
/// in `out_reg` (e.g. `RAX`). `sym_regs[sym_id]` holds the register for `Sym(sym_id)`.
pub fn emit_gear2_x64(
    buf: &mut X64Buf,
    nodes: &[Gear2Node],
    sym_regs: &[u8],
    out_reg: u8,
) -> Result<(), EmitError> {
    if nodes.is_empty() {
        return Err(EmitError::EmptyDag);
    }

    let last_use = compute_last_use(nodes);
    let mut pool = RegPool::new(X64_SCRATCH_POOL, sym_regs);
    let mut loc = vec![0u8; nodes.len()];

    for (i, &node) in nodes.iter().enumerate() {
        let dst = match node {
            Gear2Node::Sym(s) => *sym_regs.get(s as usize).ok_or(EmitError::UnknownSym(s))?,
            Gear2Node::Const(c) => {
                let r = pool.alloc()?;
                if let Ok(c32) = u32::try_from(c) {
                    buf.mov_r32_imm32(r, c32);
                } else {
                    buf.mov_r64_imm64(r, c);
                }
                r
            }
            Gear2Node::AddU32(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, reused) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                if !reused {
                    buf.mov_r32_r32(r, ra);
                }
                buf.add_r32_r32(r, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::RolU32Const(x, k) => {
                let rx = loc[x];
                let (r, reused) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                if !reused {
                    buf.mov_r32_r32(r, rx);
                }
                let rot = k & 31;
                if rot != 0 {
                    buf.shift_r32_imm8(0, r, rot);
                }
                pool.free_if_dead(x, rx, i, &last_use, r);
                r
            }
            Gear2Node::WrapAdd64(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, reused) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                if !reused {
                    buf.mov_r64_r64(r, ra);
                }
                buf.add_r64_r64(r, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::WrapSub64(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, reused) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                if !reused {
                    buf.mov_r64_r64(r, ra);
                }
                buf.sub_r64_r64(r, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::WrapMul64(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, reused) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                if !reused {
                    buf.mov_r64_r64(r, ra);
                }
                buf.imul_r64_r64(r, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::BitAnd(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, reused) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                if !reused {
                    buf.mov_r64_r64(r, ra);
                }
                buf.and_r64_r64(r, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::BitOr(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, reused) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                if !reused {
                    buf.mov_r64_r64(r, ra);
                }
                buf.or_r64_r64(r, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::BitXor(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, reused) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                if !reused {
                    buf.mov_r64_r64(r, ra);
                }
                buf.xor_r64_r64(r, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::WrapShl64Const(x, k) => {
                let rx = loc[x];
                let (r, reused) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                if !reused {
                    buf.mov_r64_r64(r, rx);
                }
                let sh = k & 63;
                if sh != 0 {
                    buf.shl_r64_imm8(r, sh);
                }
                pool.free_if_dead(x, rx, i, &last_use, r);
                r
            }
            Gear2Node::WrapShr64Const(x, k) => {
                let rx = loc[x];
                let (r, reused) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                if !reused {
                    buf.mov_r64_r64(r, rx);
                }
                let sh = k & 63;
                if sh != 0 {
                    buf.shr_r64_imm8(r, sh);
                }
                pool.free_if_dead(x, rx, i, &last_use, r);
                r
            }

            // --- Gear-2 x86-64 / BMI2 Fused Nodes (Non-Destructive 3-Address) ---
            Gear2Node::Lea2 {
                base,
                idx,
                scale_shift,
            } => {
                let (rb, ri) = (loc[base], loc[idx]);
                let (r, _) = pool.alloc_or_reuse(base, rb, i, &last_use)?;
                buf.lea2_r64(r, rb, ri, scale_shift)
                    .map_err(EmitError::Encode)?;
                pool.free_if_dead(base, rb, i, &last_use, r);
                pool.free_if_dead(idx, ri, i, &last_use, r);
                r
            }
            Gear2Node::Lea3 {
                base,
                idx,
                scale_shift,
                disp,
            } => {
                let (rb, ri) = (loc[base], loc[idx]);
                let (r, _) = pool.alloc_or_reuse(base, rb, i, &last_use)?;
                buf.lea3_r64(r, rb, ri, scale_shift, disp)
                    .map_err(EmitError::Encode)?;
                pool.free_if_dead(base, rb, i, &last_use, r);
                pool.free_if_dead(idx, ri, i, &last_use, r);
                r
            }
            Gear2Node::Lea32 {
                base,
                idx,
                scale_shift,
                disp,
            } => {
                let (rb, ri) = (loc[base], loc[idx]);
                let (r, _) = pool.alloc_or_reuse(base, rb, i, &last_use)?;
                buf.lea32_r32(r, rb, ri, scale_shift, disp)
                    .map_err(EmitError::Encode)?;
                pool.free_if_dead(base, rb, i, &last_use, r);
                pool.free_if_dead(idx, ri, i, &last_use, r);
                r
            }
            Gear2Node::Rorx32 { x, rot_right } => {
                let rx = loc[x];
                let (r, _) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                buf.rorx_r32(r, rx, rot_right).map_err(EmitError::Encode)?;
                pool.free_if_dead(x, rx, i, &last_use, r);
                r
            }
            Gear2Node::Rorx64 { x, rot_right } => {
                let rx = loc[x];
                let (r, _) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                buf.rorx_r64(r, rx, rot_right).map_err(EmitError::Encode)?;
                pool.free_if_dead(x, rx, i, &last_use, r);
                r
            }
            Gear2Node::Shlx64 { x, shift } => {
                let (rx, rs) = (loc[x], loc[shift]);
                let (r, _) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                buf.shlx_r64(r, rx, rs);
                pool.free_if_dead(x, rx, i, &last_use, r);
                pool.free_if_dead(shift, rs, i, &last_use, r);
                r
            }
            Gear2Node::Shrx64 { x, shift } => {
                let (rx, rs) = (loc[x], loc[shift]);
                let (r, _) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                buf.shrx_r64(r, rx, rs);
                pool.free_if_dead(x, rx, i, &last_use, r);
                pool.free_if_dead(shift, rs, i, &last_use, r);
                r
            }

            _ => return Err(EmitError::UnsupportedForTarget("non-x64 fused node")),
        };
        loc[i] = dst;
    }

    let root_reg = *loc.last().expect("non-empty checked above");
    if root_reg != out_reg {
        buf.mov_r64_r64(out_reg, root_reg);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// AArch64 Emitter Bridge (`emit_gear2_arm64`)
// ---------------------------------------------------------------------------

const ARM64_SCRATCH_POOL: &[u8] = &[
    X0, X1, X2, X3, X4, X5, X6, X7, X8, X9, X10, X11, X12, X13, X14, X15,
];

/// Emits AArch64 machine code for `nodes` into `buf`, leaving the root value in `out_reg` (e.g. `X0`).
pub fn emit_gear2_arm64(
    buf: &mut Arm64Buf,
    nodes: &[Gear2Node],
    sym_regs: &[u8],
    out_reg: u8,
) -> Result<(), EmitError> {
    if nodes.is_empty() {
        return Err(EmitError::EmptyDag);
    }

    let last_use = compute_last_use(nodes);
    let mut pool = RegPool::new(ARM64_SCRATCH_POOL, sym_regs);
    let mut loc = vec![0u8; nodes.len()];

    for (i, &node) in nodes.iter().enumerate() {
        let dst = match node {
            Gear2Node::Sym(s) => *sym_regs.get(s as usize).ok_or(EmitError::UnknownSym(s))?,
            Gear2Node::Const(c) => {
                let r = pool.alloc()?;
                if let Ok(c32) = u32::try_from(c) {
                    buf.mov_w_imm32(r, c32);
                } else {
                    buf.mov_x_imm64(r, c);
                }
                r
            }
            Gear2Node::AddU32(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, _) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                buf.add_w(r, ra, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::RolU32Const(x, k) => {
                let rx = loc[x];
                let (r, _) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                let rot = k & 31;
                if rot != 0 {
                    buf.ror_w_imm(r, rx, 32 - rot);
                } else if r != rx {
                    buf.mov_w_w(r, rx);
                }
                pool.free_if_dead(x, rx, i, &last_use, r);
                r
            }
            Gear2Node::WrapAdd64(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, _) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                buf.add_x(r, ra, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::WrapSub64(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, _) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                buf.sub_x(r, ra, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::WrapMul64(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, _) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                buf.mul_x(r, ra, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::BitAnd(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, _) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                buf.and_x(r, ra, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::BitOr(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, _) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                buf.orr_x(r, ra, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::BitXor(a, b) => {
                let (ra, rb) = (loc[a], loc[b]);
                let (r, _) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                buf.eor_x(r, ra, rb);
                pool.free_if_dead(a, ra, i, &last_use, r);
                pool.free_if_dead(b, rb, i, &last_use, r);
                r
            }
            Gear2Node::WrapShl64Const(x, k) => {
                let rx = loc[x];
                let (r, _) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                let sh = k & 63;
                if sh != 0 {
                    buf.lsl_x_imm(r, rx, sh);
                } else if r != rx {
                    buf.mov_x_x(r, rx);
                }
                pool.free_if_dead(x, rx, i, &last_use, r);
                r
            }
            Gear2Node::WrapShr64Const(x, k) => {
                let rx = loc[x];
                let (r, _) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                let sh = k & 63;
                if sh != 0 {
                    buf.lsr_x_imm(r, rx, sh);
                } else if r != rx {
                    buf.mov_x_x(r, rx);
                }
                pool.free_if_dead(x, rx, i, &last_use, r);
                r
            }

            // --- Gear-2 AArch64 Fused Nodes ---
            Gear2Node::Madd64 { b, c, a } => {
                let (rb, rc, ra) = (loc[b], loc[c], loc[a]);
                let (r, _) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                buf.madd_x(r, rb, rc, ra);
                pool.free_if_dead(b, rb, i, &last_use, r);
                pool.free_if_dead(c, rc, i, &last_use, r);
                pool.free_if_dead(a, ra, i, &last_use, r);
                r
            }
            Gear2Node::Msub64 { b, c, a } => {
                let (rb, rc, ra) = (loc[b], loc[c], loc[a]);
                let (r, _) = pool.alloc_or_reuse(a, ra, i, &last_use)?;
                buf.msub_x(r, rb, rc, ra);
                pool.free_if_dead(b, rb, i, &last_use, r);
                pool.free_if_dead(c, rc, i, &last_use, r);
                pool.free_if_dead(a, ra, i, &last_use, r);
                r
            }
            Gear2Node::Ubfx {
                width,
                x,
                lsb,
                field_w,
            } => {
                let rx = loc[x];
                let (r, _) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                if width == 32 {
                    buf.ubfx_w(r, rx, lsb, field_w).map_err(EmitError::Encode)?;
                } else {
                    buf.ubfx_x(r, rx, lsb, field_w).map_err(EmitError::Encode)?;
                }
                pool.free_if_dead(x, rx, i, &last_use, r);
                r
            }
            Gear2Node::Ubfiz {
                width,
                x,
                lsb,
                field_w,
            } => {
                let rx = loc[x];
                let (r, _) = pool.alloc_or_reuse(x, rx, i, &last_use)?;
                if width == 32 {
                    buf.ubfiz_w(r, rx, lsb, field_w)
                        .map_err(EmitError::Encode)?;
                } else {
                    buf.ubfiz_x(r, rx, lsb, field_w)
                        .map_err(EmitError::Encode)?;
                }
                pool.free_if_dead(x, rx, i, &last_use, r);
                r
            }
            Gear2Node::Bfi {
                width,
                dst: d_node,
                src,
                lsb,
                field_w,
            } => {
                let (rd, rs) = (loc[d_node], loc[src]);
                let (r, reused) = pool.alloc_or_reuse(d_node, rd, i, &last_use)?;
                if !reused {
                    buf.mov_x_x(r, rd);
                }
                if width == 32 {
                    buf.bfi_w(r, rs, lsb, field_w).map_err(EmitError::Encode)?;
                } else {
                    buf.bfi_x(r, rs, lsb, field_w).map_err(EmitError::Encode)?;
                }
                pool.free_if_dead(d_node, rd, i, &last_use, r);
                pool.free_if_dead(src, rs, i, &last_use, r);
                r
            }
            Gear2Node::Bfxil {
                width,
                dst: d_node,
                src,
                lsb,
                field_w,
            } => {
                let (rd, rs) = (loc[d_node], loc[src]);
                let (r, reused) = pool.alloc_or_reuse(d_node, rd, i, &last_use)?;
                if !reused {
                    buf.mov_x_x(r, rd);
                }
                if width == 32 {
                    buf.bfxil_w(r, rs, lsb, field_w)
                        .map_err(EmitError::Encode)?;
                } else {
                    buf.bfxil_x(r, rs, lsb, field_w)
                        .map_err(EmitError::Encode)?;
                }
                pool.free_if_dead(d_node, rd, i, &last_use, r);
                pool.free_if_dead(src, rs, i, &last_use, r);
                r
            }

            _ => return Err(EmitError::UnsupportedForTarget("non-arm64 fused node")),
        };
        loc[i] = dst;
    }

    let root_reg = *loc.last().expect("non-empty checked above");
    if root_reg != out_reg {
        buf.mov_x_x(out_reg, root_reg);
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_x64_lea3_bmi2_rorx_and_bitwise64_bridge() {
        let nodes = [
            Gear2Node::Sym(0),
            Gear2Node::Sym(1),
            Gear2Node::Lea3 {
                base: 0,
                idx: 1,
                scale_shift: 2,
                disp: 8,
            },
        ];
        let mut buf = X64Buf::new();
        emit_gear2_x64(&mut buf, &nodes, &[RDI, R8], RAX).unwrap();
        assert_eq!(&buf.bytes, &[0x4A, 0x8D, 0x44, 0x87, 0x08]);

        let mix = [
            Gear2Node::Sym(0),
            Gear2Node::Sym(1),
            Gear2Node::AddU32(0, 1),
            Gear2Node::Rorx32 {
                x: 2,
                rot_right: 19,
            },
        ];
        let mut b2 = X64Buf::new();
        emit_gear2_x64(&mut b2, &mix, &[RDI, RSI], RAX).unwrap();
        assert!(b2.bytes.ends_with(&[0xC4, 0xE3, 0x7B, 0xF0, 0xC0, 0x13]));

        let bw = [
            Gear2Node::Sym(0),
            Gear2Node::Sym(1),
            Gear2Node::BitAnd(0, 1),
            Gear2Node::BitOr(2, 1),
            Gear2Node::BitXor(3, 0),
        ];
        let mut b3 = X64Buf::new();
        emit_gear2_x64(&mut b3, &bw, &[RDI, RSI], RAX).unwrap();
        // REX.W and/or/xor emitted (0x48 prefix before 0x21 / 0x09 / 0x31)
        assert!(b3.bytes.windows(2).any(|w| w == [0x48, 0x21]));
        assert!(b3.bytes.windows(2).any(|w| w == [0x48, 0x09]));
        assert!(b3.bytes.windows(2).any(|w| w == [0x48, 0x31]));
    }

    #[test]
    fn test_arm64_madd_ubfx_bfi_and_const64_bridge() {
        let madd = [
            Gear2Node::Sym(0),
            Gear2Node::Sym(1),
            Gear2Node::Sym(2),
            Gear2Node::Madd64 { b: 1, c: 2, a: 0 },
        ];
        let mut b = Arm64Buf::new();
        emit_gear2_arm64(&mut b, &madd, &[X0, X1, X2], X0).unwrap();
        let w: Vec<u32> = b
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(w[0], 0x9B02_0023);

        let bfi = [
            Gear2Node::Sym(0),
            Gear2Node::Sym(1),
            Gear2Node::Bfi {
                width: 64,
                dst: 0,
                src: 1,
                lsb: 8,
                field_w: 8,
            },
        ];
        let mut b2 = Arm64Buf::new();
        emit_gear2_arm64(&mut b2, &bfi, &[X0, X1], X0).unwrap();
        let w2: Vec<u32> = b2
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(w2[1], 0xB378_1C22);

        let c64 = [Gear2Node::Const(0x1122_3344_5566_7788)];
        let mut b3 = Arm64Buf::new();
        emit_gear2_arm64(&mut b3, &c64, &[], X0).unwrap();
        let w3: Vec<u32> = b3
            .bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect();
        assert_eq!(w3.len(), 4); // movz + 3 movk
        assert_eq!(w3[0], 0xD28E_F100); // movz x0, #0x7788
    }
}
