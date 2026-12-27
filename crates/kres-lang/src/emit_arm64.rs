#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ast::{BinOp, CompileError, ResourceClass, ValueType};
use crate::emit_x64::CompileArtifact;
use crate::ir::{IrExpr, IrFn, IrProgram, IrStmt, MemWidth};

// ============================================================================
// 1. Static W^X ELF64 Virtual Memory Layout (Linux AArch64 / EM_AARCH64 = 183)
//    - PT_LOAD #0: .text   (PF_R | PF_X)
//    - PT_LOAD #1: .rodata (PF_R, page-aligned, separate segment)
//    - PT_LOAD #2: .bss    (PF_R | PF_W, filesz = 0, 4 MiB + 36 KiB static RAM)
//    - PT_GNU_STACK:       (PF_R | PF_W, non-executable stack)
// ============================================================================

const EM_AARCH64: u16 = 183;
const BASE_RX: u64 = 0x0040_0000;
const EHDR_SIZE: u64 = 64;
const PHDR_SIZE: u64 = 56;
const PHDR_COUNT: u64 = 4;
const ENTRY_OFFSET: u64 = EHDR_SIZE + PHDR_COUNT * PHDR_SIZE; // 0x120
const ENTRY_VADDR: u64 = BASE_RX + ENTRY_OFFSET;

const BASE_RW: u64 = 0x0060_0000;
const MAX_SLOTS: usize = 4096;
const VAR_BASE: u64 = BASE_RW;
const INIT_RSP_SLOT: usize = MAX_SLOTS; // BASE_RW + 0x8000 (initial Linux sp -> argc/argv/envp)
const ARENA_HEADER_SIZE: u64 = 0x0000_9000;
const ARENA_BASE: u64 = BASE_RW + ARENA_HEADER_SIZE;
pub const RW_TOTAL_SIZE: u64 = ARENA_HEADER_SIZE + crate::emit_x64::DEFAULT_ARENA_SIZE; // 0x0040_9000

const PAGE_ALIGN: u64 = 0x1000;

const PT_LOAD: u32 = 1;
const PT_GNU_STACK: u32 = 0x6474_E551;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

// Linux AArch64 syscall numbers
const SYS_FCHMOD: u64 = 52;
const SYS_OPENAT: u64 = 56;
const SYS_CLOSE: u64 = 57;
const SYS_READ: u64 = 63;
const SYS_WRITE: u64 = 64;
const SYS_EXIT_GROUP: u64 = 94;
const SYS_CLOCK_GETTIME: u64 = 113;
const SYS_GETRANDOM: u64 = 278;

const CLOCK_MONOTONIC: u64 = 1;
const AT_FDCWD: u64 = (-100i64) as u64;
const O_RDONLY: u64 = 0;
const O_WRONLY_CREAT_TRUNC: u64 = 0x241; // O_WRONLY | O_CREAT | O_TRUNC
const DEFAULT_FILE_MODE: u64 = 0o644;

// AArch64 Registers
const X0: u8 = 0;
const X1: u8 = 1;
const X2: u8 = 2;
const X3: u8 = 3;
const X4: u8 = 4;
const X5: u8 = 5;
const X8: u8 = 8; // Syscall number
const X9: u8 = 9;
const X10: u8 = 10;
const X11: u8 = 11;
const X12: u8 = 12;
const X13: u8 = 13;
const X14: u8 = 14;
const X15: u8 = 15;
const X16: u8 = 16; // Scratch for slot address / rodata fixup
const X19: u8 = 19; // VAR_BASE (0x600000)
const X20: u8 = 20; // Fuel (I-8)
const X21: u8 = 21; // ARENA_PTR (I-6)
const X22: u8 = 22; // ARENA_END
const XZR: u8 = 31;

// Floating-point registers
const D0: u8 = 0;
const D1: u8 = 1;

// AArch64 Condition codes
const COND_EQ: u8 = 0x0;
const COND_NE: u8 = 0x1;
const COND_CS: u8 = 0x2; // HS (unsigned >=, carry set / add overflow)
const COND_CC: u8 = 0x3; // LO (unsigned <, carry clear / sub borrow)
const COND_MI: u8 = 0x4; // Negative (float <)
const COND_HI: u8 = 0x8; // Unsigned >
const COND_LS: u8 = 0x9; // Unsigned <= (float <=)
const COND_GE: u8 = 0xA; // Signed >= (float >=)
const COND_GT: u8 = 0xC; // Signed > (float >)

#[inline]
const fn align_up(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

#[derive(Clone, Copy)]
enum FixupKind {
    B,
    Bl,
    BCond(u8),
    Cbz(u8),
    Cbnz(u8),
}

// ============================================================================
// 2. Raw AArch64 Machine-Code Assembler & 4-Header ELF64 Emitter
// ============================================================================

struct Arm64Emitter {
    code: Vec<u8>,
    rodata: Vec<u8>,
    labels: BTreeMap<String, usize>,
    branch_fixups: Vec<(usize, FixupKind, String)>,
    rodata_fixups: Vec<(usize, u8, usize)>,
}

impl Arm64Emitter {
    fn new() -> Self {
        Self {
            code: Vec::new(),
            rodata: Vec::new(),
            labels: BTreeMap::new(),
            branch_fixups: Vec::new(),
            rodata_fixups: Vec::new(),
        }
    }

    fn pc(&self) -> usize {
        self.code.len()
    }

    fn emit_u32(&mut self, insn: u32) {
        self.code.extend_from_slice(&insn.to_le_bytes());
    }

    fn label(&mut self, name: impl Into<String>) {
        self.labels.insert(name.into(), self.code.len());
    }

    fn add_rodata(&mut self, bytes: &[u8]) -> (usize, usize) {
        let off = self.rodata.len();
        self.rodata.extend_from_slice(bytes);
        (off, bytes.len())
    }

    // ---- Moves & Immediates ----

    fn movz(&mut self, rd: u8, imm16: u16, hw: u32) {
        self.emit_u32(0xD280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd as u32));
    }

    fn movk(&mut self, rd: u8, imm16: u16, hw: u32) {
        self.emit_u32(0xF280_0000 | (hw << 21) | ((imm16 as u32) << 5) | (rd as u32));
    }

    fn mov_imm64(&mut self, rd: u8, imm: u64) {
        let lo = (imm & 0xFFFF) as u16;
        self.movz(rd, lo, 0);
        for hw in 1..4u32 {
            let part = ((imm >> (hw * 16)) & 0xFFFF) as u16;
            if part != 0 {
                self.movk(rd, part, hw);
            }
        }
    }

    fn mov_rodata(&mut self, rd: u8, ro_off: usize) {
        self.rodata_fixups.push((self.code.len(), rd, ro_off));
        // Reserve fixed 4-instruction movz/movk sequence (16 bytes).
        self.movz(rd, 0, 0);
        self.movk(rd, 0, 1);
        self.movk(rd, 0, 2);
        self.movk(rd, 0, 3);
    }

    fn mov_r(&mut self, rd: u8, rn: u8) {
        // orr xd, xzr, xn
        self.emit_u32(0xAA00_03E0 | ((rn as u32) << 16) | (rd as u32));
    }

    fn mov_from_sp(&mut self, rd: u8) {
        // add xd, sp, #0
        self.emit_u32(0x9100_03E0 | (rd as u32));
    }

    fn sub_sp_imm(&mut self, imm12: u32) {
        debug_assert!(imm12 < 4096 && imm12.is_multiple_of(16));
        self.emit_u32(0xD100_03FF | (imm12 << 10));
    }

    fn add_sp_imm(&mut self, imm12: u32) {
        debug_assert!(imm12 < 4096 && imm12.is_multiple_of(16));
        self.emit_u32(0x9100_03FF | (imm12 << 10));
    }

    fn push_x(&mut self, rt: u8) {
        // str xt, [sp, #-16]!
        self.emit_u32(0xF81F_0FE0 | (rt as u32));
    }

    fn pop_x(&mut self, rt: u8) {
        // ldr xt, [sp], #16
        self.emit_u32(0xF841_07E0 | (rt as u32));
    }

    // ---- Memory ----

    fn load_slot(&mut self, rt: u8, slot: usize) {
        if slot < 4096 {
            self.emit_u32(0xF940_0000 | ((slot as u32) << 10) | ((X19 as u32) << 5) | (rt as u32));
        } else {
            self.mov_imm64(X16, (slot * 8) as u64);
            self.add_r(X16, X19, X16);
            self.emit_u32(0xF940_0000 | ((X16 as u32) << 5) | (rt as u32));
        }
    }

    fn store_slot(&mut self, slot: usize, rt: u8) {
        if slot < 4096 {
            self.emit_u32(0xF900_0000 | ((slot as u32) << 10) | ((X19 as u32) << 5) | (rt as u32));
        } else {
            self.mov_imm64(X16, (slot * 8) as u64);
            self.add_r(X16, X19, X16);
            self.emit_u32(0xF900_0000 | ((X16 as u32) << 5) | (rt as u32));
        }
    }

    fn ldr_u64_0(&mut self, rt: u8, rn: u8) {
        self.emit_u32(0xF940_0000 | ((rn as u32) << 5) | (rt as u32));
    }

    fn str_u64_0(&mut self, rt: u8, rn: u8) {
        self.emit_u32(0xF900_0000 | ((rn as u32) << 5) | (rt as u32));
    }

    fn ldr_u32_0(&mut self, rt: u8, rn: u8) {
        self.emit_u32(0xB940_0000 | ((rn as u32) << 5) | (rt as u32));
    }

    fn str_u32_0(&mut self, rt: u8, rn: u8) {
        self.emit_u32(0xB900_0000 | ((rn as u32) << 5) | (rt as u32));
    }

    fn ldr_u8_0(&mut self, rt: u8, rn: u8) {
        self.emit_u32(0x3940_0000 | ((rn as u32) << 5) | (rt as u32));
    }

    fn str_u8_0(&mut self, rt: u8, rn: u8) {
        self.emit_u32(0x3900_0000 | ((rn as u32) << 5) | (rt as u32));
    }

    fn ldr_u8_idx(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit_u32(0x3860_6800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    fn str_u8_idx(&mut self, rt: u8, rn: u8, rm: u8) {
        self.emit_u32(0x3820_6800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    fn ldr_u64_idx_scaled(&mut self, rt: u8, rn: u8, rm: u8) {
        // ldr xt, [xn, xm, lsl #3]
        self.emit_u32(0xF860_7800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rt as u32));
    }

    // ---- Integer ALU ----

    fn add_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x8B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn adds_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0xAB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn sub_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0xCB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn subs_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0xEB00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn add_imm(&mut self, rd: u8, rn: u8, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit_u32(0x9100_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    fn sub_imm(&mut self, rd: u8, rn: u8, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit_u32(0xD100_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    fn subs_imm(&mut self, rd: u8, rn: u8, imm12: u32) {
        debug_assert!(imm12 < 4096);
        self.emit_u32(0xF100_0000 | (imm12 << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    fn cmp_r(&mut self, rn: u8, rm: u8) {
        self.subs_r(XZR, rn, rm);
    }

    fn mul_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x9B00_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn umulh_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x9BC0_7C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn udiv_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x9AC0_0800 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn msub_r(&mut self, rd: u8, rn: u8, rm: u8, ra: u8) {
        self.emit_u32(
            0x9B00_8000
                | ((rm as u32) << 16)
                | ((ra as u32) << 10)
                | ((rn as u32) << 5)
                | (rd as u32),
        );
    }

    fn and_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x8A00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn orr_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0xAA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn eor_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0xCA00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn lsr_imm(&mut self, rd: u8, rn: u8, shift: u32) {
        // ubfm xd, xn, #shift, #63
        self.emit_u32(0xD340_FC00 | (shift << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn lsl_imm(&mut self, rd: u8, rn: u8, shift: u32) {
        // ubfm xd, xn, #(-shift mod 64), #(63 - shift)
        let immr = (64 - shift) & 63;
        let imms = 63 - shift;
        self.emit_u32(0xD340_0000 | (immr << 16) | (imms << 10) | ((rn as u32) << 5) | (rd as u32));
    }

    fn lslv_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x9AC0_2000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn lsrv_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x9AC0_2400 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn add_w_r(&mut self, rd: u8, rn: u8, rm: u8) {
        // 32-bit wrapping add; hardware zero-extends result to 64-bit xd.
        self.emit_u32(0x0B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn ror_w_imm(&mut self, rd: u8, rn: u8, shift: u32) {
        let s = shift & 31;
        if s == 0 {
            // orr wd, wzr, wn — zero-extends to 64-bit xd
            self.emit_u32(0x2A00_03E0 | ((rn as u32) << 16) | (rd as u32));
        } else {
            // extr wd, wn, wn, #s (alias: ror wd, wn, #s)
            self.emit_u32(0x1380_0000 | ((rn as u32) << 16) | (s << 10) | ((rn as u32) << 5) | (rd as u32));
        }
    }

    fn rorv_w_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x1AC0_2C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn sub_w_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x4B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn cmp_imm12(&mut self, rn: u8, imm: u32) {
        // subs xzr, xn, #imm
        self.emit_u32(0xF100_001F | ((imm & 0xFFF) << 10) | ((rn as u32) << 5));
    }

    fn cset(&mut self, rd: u8, cond: u8) {
        // csinc xd, xzr, xzr, invert(cond)
        self.emit_u32(0x9A9F_07E0 | (((cond ^ 1) as u32) << 12) | (rd as u32));
    }

    // ---- Floating-Point (IEEE-754 f64) ----

    fn fmov_d_x(&mut self, dd: u8, xn: u8) {
        self.emit_u32(0x9E67_0000 | ((xn as u32) << 5) | (dd as u32));
    }

    fn fmov_x_d(&mut self, xd: u8, dn: u8) {
        self.emit_u32(0x9E66_0000 | ((dn as u32) << 5) | (xd as u32));
    }

    fn fadd_d(&mut self, dd: u8, dn: u8, dm: u8) {
        self.emit_u32(0x1E60_2800 | ((dm as u32) << 16) | ((dn as u32) << 5) | (dd as u32));
    }

    fn fsub_d(&mut self, dd: u8, dn: u8, dm: u8) {
        self.emit_u32(0x1E60_3800 | ((dm as u32) << 16) | ((dn as u32) << 5) | (dd as u32));
    }

    fn fmul_d(&mut self, dd: u8, dn: u8, dm: u8) {
        self.emit_u32(0x1E60_0800 | ((dm as u32) << 16) | ((dn as u32) << 5) | (dd as u32));
    }

    fn fdiv_d(&mut self, dd: u8, dn: u8, dm: u8) {
        self.emit_u32(0x1E60_1800 | ((dm as u32) << 16) | ((dn as u32) << 5) | (dd as u32));
    }

    fn fsqrt_d(&mut self, dd: u8, dn: u8) {
        self.emit_u32(0x1E61_C000 | ((dn as u32) << 5) | (dd as u32));
    }

    fn fcmp_d(&mut self, dn: u8, dm: u8) {
        self.emit_u32(0x1E60_2000 | ((dm as u32) << 16) | ((dn as u32) << 5));
    }

    fn ucvtf_d_x(&mut self, dd: u8, xn: u8) {
        self.emit_u32(0x9E63_0000 | ((xn as u32) << 5) | (dd as u32));
    }

    fn fcvtzu_x_d(&mut self, xd: u8, dn: u8) {
        self.emit_u32(0x9E79_0000 | ((dn as u32) << 5) | (xd as u32));
    }

    // ---- Branches & Control ----

    fn b(&mut self, label: impl Into<String>) {
        self.branch_fixups.push((self.code.len(), FixupKind::B, label.into()));
        self.emit_u32(0x1400_0000);
    }

    fn bl(&mut self, label: impl Into<String>) {
        self.branch_fixups.push((self.code.len(), FixupKind::Bl, label.into()));
        self.emit_u32(0x9400_0000);
    }

    fn bcond(&mut self, cond: u8, label: impl Into<String>) {
        self.branch_fixups.push((self.code.len(), FixupKind::BCond(cond), label.into()));
        self.emit_u32(0x5400_0000 | (cond as u32));
    }

    fn cbz(&mut self, rt: u8, label: impl Into<String>) {
        self.branch_fixups.push((self.code.len(), FixupKind::Cbz(rt), label.into()));
        self.emit_u32(0xB400_0000 | (rt as u32));
    }

    fn cbnz(&mut self, rt: u8, label: impl Into<String>) {
        self.branch_fixups.push((self.code.len(), FixupKind::Cbnz(rt), label.into()));
        self.emit_u32(0xB500_0000 | (rt as u32));
    }

    fn ret(&mut self) {
        self.emit_u32(0xD65F_03C0);
    }

    fn svc0(&mut self) {
        self.emit_u32(0xD400_0001);
    }

    fn prologue_fn(&mut self) {
        // stp x29, x30, [sp, #-16]!
        self.emit_u32(0xA9BF_7BFD);
    }

    fn epilogue_fn(&mut self) {
        // ldp x29, x30, [sp], #16
        self.emit_u32(0xA8C1_7BFD);
    }

    // ---- Fail-Closed Guards ----

    fn emit_f64_finite_check_x0(&mut self) {
        // Preserves x0. Clobbers x9, x10. Traps 101 if exp == 0x7FF (NaN or ±Inf).
        self.lsr_imm(X9, X0, 52);
        self.movz(X10, 0x7FF, 0);
        self.and_r(X9, X9, X10);
        self.cmp_r(X9, X10);
        self.bcond(COND_EQ, "__trap_math");
    }

    fn emit_f64_binop_arith(&mut self, op: BinOp) {
        // Inputs: lhs f64 bits in x0, rhs f64 bits in x1. Output bits in x0.
        self.fmov_d_x(D0, X0);
        self.fmov_d_x(D1, X1);
        match op {
            BinOp::Add => self.fadd_d(D0, D0, D1),
            BinOp::Sub => self.fsub_d(D0, D0, D1),
            BinOp::Mul => self.fmul_d(D0, D0, D1),
            BinOp::Div => self.fdiv_d(D0, D0, D1),
            _ => unreachable!(),
        }
        self.fmov_x_d(X0, D0);
        self.emit_f64_finite_check_x0();
    }

    fn emit_f64_cmp(&mut self, op: BinOp) {
        // Inputs: lhs f64 bits in x0, rhs f64 bits in x1. Output 0/1 in x0.
        self.fmov_d_x(D0, X0);
        self.fmov_d_x(D1, X1);
        self.fcmp_d(D0, D1);
        let cond = match op {
            BinOp::Eq => COND_EQ,
            BinOp::Ne => COND_NE,
            BinOp::Lt => COND_MI,
            BinOp::Le => COND_LS,
            BinOp::Gt => COND_GT,
            BinOp::Ge => COND_GE,
            _ => unreachable!(),
        };
        self.cset(X0, cond);
    }

    fn emit_arena_bounds_check(&mut self, width: u64) {
        // Expects ptr in x0. Preserves x0. Clobbers x9, x10. Traps 104 on OOB.
        self.mov_imm64(X9, ARENA_BASE);
        self.cmp_r(X0, X9);
        self.bcond(COND_CC, "__trap_oob");
        self.mov_imm64(X10, width);
        self.adds_r(X9, X0, X10);
        self.bcond(COND_CS, "__trap_oob");
        self.cmp_r(X9, X21);
        self.bcond(COND_HI, "__trap_oob");
    }

    fn emit_arena_range_check(&mut self) {
        // Expects ptr in x0, len in x2. Preserves x0, x2. Clobbers x9. Traps 104 on OOB.
        self.mov_imm64(X9, ARENA_BASE);
        self.cmp_r(X0, X9);
        self.bcond(COND_CC, "__trap_oob");
        self.adds_r(X9, X0, X2);
        self.bcond(COND_CS, "__trap_oob");
        self.cmp_r(X9, X21);
        self.bcond(COND_HI, "__trap_oob");
    }

    fn emit_runtime(&mut self) {
        // 1. __rt_print_u64(x0 = val) — 48-byte aligned stack frame
        self.label("__rt_print_u64");
        self.prologue_fn();
        self.sub_sp_imm(48);
        self.mov_from_sp(X9);
        self.add_imm(X9, X9, 48); // end ptr
        self.mov_r(X10, X9);      // cursor
        self.movz(X11, b'\n' as u16, 0);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X11, X10);
        self.movz(X12, 10, 0);
        let dloop = self.pc();
        self.udiv_r(X13, X0, X12);
        self.msub_r(X14, X13, X12, X0); // rem = x0 - x13 * 10
        self.add_imm(X14, X14, b'0' as u32);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X14, X10);
        self.mov_r(X0, X13);
        let back = ((dloop as isize - self.pc() as isize) / 4) as i32;
        self.emit_u32(0xB500_0000 | (((back & 0x7_FFFF) as u32) << 5) | (X0 as u32)); // cbnz x0, dloop
        self.sub_r(X2, X9, X10); // len
        self.mov_r(X1, X10);     // buf
        self.movz(X0, 1, 0);     // stdout
        self.movz(X8, SYS_WRITE as u16, 0);
        self.svc0();
        self.add_sp_imm(48);
        self.epilogue_fn();
        self.ret();

        // 2. __rt_print_f64(x0 = f64_bits) — 64-byte aligned stack frame
        // Prints fixed-point decimal with 6 fractional digits (`1.414213\n`, `-3.500000\n`).
        self.label("__rt_print_f64");
        self.prologue_fn();
        self.sub_sp_imm(64);
        self.emit_f64_finite_check_x0();
        // Extract sign bit -> x15, |x| -> x0
        self.lsr_imm(X15, X0, 63);
        self.mov_imm64(X9, 0x7FFF_FFFF_FFFF_FFFF);
        self.and_r(X0, X0, X9);
        // Normalize -0.0 -> 0.0
        let nz_patch = self.pc();
        self.emit_u32(0xB500_0000 | (X0 as u32)); // cbnz x0, +skip
        self.movz(X15, 0, 0);
        let after_nz = self.pc();
        let nz_off = ((after_nz as isize - nz_patch as isize) / 4) as u32;
        let patched_nz = 0xB500_0000 | ((nz_off & 0x7_FFFF) << 5) | (X0 as u32);
        self.code[nz_patch..nz_patch + 4].copy_from_slice(&patched_nz.to_le_bytes());
        // Require |x| < 2^64 so fcvtzu succeeds cleanly
        self.mov_imm64(X9, 0x43F0_0000_0000_0000_u64);
        self.cmp_r(X0, X9);
        self.bcond(COND_CS, "__trap_math");
        // int_part = trunc(|x|) -> x13
        self.fmov_d_x(D0, X0);
        self.fcvtzu_x_d(X13, D0);
        // frac = (|x| - ucvtf(x13)) * 1_000_000.0 -> x14
        self.ucvtf_d_x(D1, X13);
        self.fsub_d(D0, D0, D1);
        self.mov_imm64(X9, 1_000_000.0_f64.to_bits());
        self.fmov_d_x(D1, X9);
        self.fmul_d(D0, D0, D1);
        self.fcvtzu_x_d(X14, D0);
        // Clamp x14 <= 999_999
        self.mov_imm64(X9, 999_999);
        self.cmp_r(X14, X9);
        let clamp_patch = self.pc();
        self.emit_u32(0x5400_0000 | (COND_LS as u32)); // b.ls +skip
        self.mov_r(X14, X9);
        let after_clamp = self.pc();
        let clamp_off = ((after_clamp as isize - clamp_patch as isize) / 4) as u32;
        let patched_clamp = 0x5400_0000 | ((clamp_off & 0x7_FFFF) << 5) | (COND_LS as u32);
        self.code[clamp_patch..clamp_patch + 4].copy_from_slice(&patched_clamp.to_le_bytes());

        // Format backwards at sp + 64
        self.mov_from_sp(X9);
        self.add_imm(X9, X9, 64);
        self.mov_r(X10, X9);
        self.movz(X11, b'\n' as u16, 0);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X11, X10);
        self.movz(X12, 10, 0);
        // 6 fractional digits from x14
        self.movz(X3, 6, 0);
        let floop = self.pc();
        self.udiv_r(X4, X14, X12);
        self.msub_r(X5, X4, X12, X14);
        self.add_imm(X5, X5, b'0' as u32);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X5, X10);
        self.mov_r(X14, X4);
        self.subs_imm(X3, X3, 1);
        let fback = ((floop as isize - self.pc() as isize) / 4) as i32;
        self.emit_u32(0x5400_0000 | (((fback & 0x7_FFFF) as u32) << 5) | (COND_NE as u32));
        // '.'
        self.movz(X11, b'.' as u16, 0);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X11, X10);
        // Integer digits from x13 (at least one digit)
        let iloop = self.pc();
        self.udiv_r(X4, X13, X12);
        self.msub_r(X5, X4, X12, X13);
        self.add_imm(X5, X5, b'0' as u32);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X5, X10);
        self.mov_r(X13, X4);
        let iback = ((iloop as isize - self.pc() as isize) / 4) as i32;
        self.emit_u32(0xB500_0000 | (((iback & 0x7_FFFF) as u32) << 5) | (X13 as u32));
        // Optional '-'
        let sign_patch = self.pc();
        self.emit_u32(0xB400_0000 | (X15 as u32)); // cbz x15, +skip
        self.movz(X11, b'-' as u16, 0);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X11, X10);
        let after_sign = self.pc();
        let sign_off = ((after_sign as isize - sign_patch as isize) / 4) as u32;
        let patched_sign = 0xB400_0000 | ((sign_off & 0x7_FFFF) << 5) | (X15 as u32);
        self.code[sign_patch..sign_patch + 4].copy_from_slice(&patched_sign.to_le_bytes());

        self.sub_r(X2, X9, X10);
        self.mov_r(X1, X10);
        self.movz(X0, 1, 0);
        self.movz(X8, SYS_WRITE as u16, 0);
        self.svc0();
        self.add_sp_imm(64);
        self.epilogue_fn();
        self.ret();

        // 3. __rt_zong(x0) -> x0 = reverse_low_6_bits(x0)
        self.label("__rt_zong");
        self.movz(X9, 0x3F, 0);
        self.and_r(X0, X0, X9);
        self.movz(X10, 0, 0); // acc
        self.movz(X11, 6, 0); // cnt
        self.movz(X12, 1, 0);
        let zloop = self.pc();
        self.lsl_imm(X10, X10, 1);
        self.and_r(X13, X0, X12);
        self.orr_r(X10, X10, X13);
        self.lsr_imm(X0, X0, 1);
        self.subs_imm(X11, X11, 1);
        let zback = ((zloop as isize - self.pc() as isize) / 4) as i32;
        self.emit_u32(0x5400_0000 | (((zback & 0x7_FFFF) as u32) << 5) | (COND_NE as u32));
        self.mov_r(X0, X10);
        self.ret();

        // 4. Hardware Fail-Stop Traps (101..=105)
        let traps: [(&str, &[u8], u16); 5] = [
            ("__trap_math", b"[FAIL-STOP I-5] Arithmetic overflow/underflow/div0\n", 101),
            ("__trap_fuel", b"[FAIL-STOP I-8] Step fuel exhausted\n", 102),
            ("__trap_arena", b"[FAIL-STOP I-6] Fixed arena full\n", 103),
            ("__trap_oob", b"[FAIL-STOP I-2] Arena bounds violation\n", 104),
            ("__trap_io", b"[FAIL-STOP I-4] File I/O error\n", 105),
        ];
        for (name, msg, code) in traps {
            let (off, len) = self.add_rodata(msg);
            self.label(name);
            self.movz(X0, 2, 0);
            self.mov_rodata(X1, off);
            self.mov_imm64(X2, len as u64);
            self.movz(X8, SYS_WRITE as u16, 0);
            self.svc0();
            self.movz(X0, code, 0);
            self.movz(X8, SYS_EXIT_GROUP as u16, 0);
            self.svc0();
        }
    }

    fn build_elf64(mut self, arena_size: u64) -> Vec<u8> {
        let rw_total_size = ARENA_HEADER_SIZE + arena_size;
        let text_filesz = ENTRY_OFFSET + (self.code.len() as u64);
        let ro_offset = align_up(text_filesz, PAGE_ALIGN);
        let ro_vaddr = BASE_RX + ro_offset;
        let ro_filesz = self.rodata.len() as u64;

        for (pos, kind, label) in &self.branch_fixups {
            let target = *self
                .labels
                .get(label)
                .unwrap_or_else(|| panic!("missing internal arm64 label `{label}`"));
            let diff_words = (target as isize - *pos as isize) / 4;
            let insn = match *kind {
                FixupKind::B => 0x1400_0000 | ((diff_words as u32) & 0x03FF_FFFF),
                FixupKind::Bl => 0x9400_0000 | ((diff_words as u32) & 0x03FF_FFFF),
                FixupKind::BCond(cond) => {
                    0x5400_0000 | (((diff_words as u32) & 0x7_FFFF) << 5) | (cond as u32)
                }
                FixupKind::Cbz(rt) => {
                    0xB400_0000 | (((diff_words as u32) & 0x7_FFFF) << 5) | (rt as u32)
                }
                FixupKind::Cbnz(rt) => {
                    0xB500_0000 | (((diff_words as u32) & 0x7_FFFF) << 5) | (rt as u32)
                }
            };
            self.code[*pos..*pos + 4].copy_from_slice(&insn.to_le_bytes());
        }

        for (pos, rd, ro_off) in &self.rodata_fixups {
            let addr = ro_vaddr + (*ro_off as u64);
            for hw in 0..4u32 {
                let imm16 = ((addr >> (hw * 16)) & 0xFFFF) as u32;
                let op = if hw == 0 { 0xD280_0000 } else { 0xF280_0000 };
                let insn = op | (hw << 21) | (imm16 << 5) | (*rd as u32);
                let p = *pos + (hw as usize) * 4;
                self.code[p..p + 4].copy_from_slice(&insn.to_le_bytes());
            }
        }

        let total_size = (ro_offset + ro_filesz) as usize;
        let mut elf = Vec::with_capacity(total_size);

        // ELF64 Header (64 bytes)
        elf.extend_from_slice(b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00");
        elf.extend_from_slice(&2u16.to_le_bytes()); // ET_EXEC
        elf.extend_from_slice(&EM_AARCH64.to_le_bytes()); // EM_AARCH64 = 183
        elf.extend_from_slice(&1u32.to_le_bytes()); // EV_CURRENT
        elf.extend_from_slice(&ENTRY_VADDR.to_le_bytes());
        elf.extend_from_slice(&EHDR_SIZE.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u32.to_le_bytes());
        elf.extend_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
        elf.extend_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
        elf.extend_from_slice(&(PHDR_COUNT as u16).to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());

        // PHDR 0: PT_LOAD .text (PF_R | PF_X)
        elf.extend_from_slice(&PT_LOAD.to_le_bytes());
        elf.extend_from_slice(&(PF_R | PF_X).to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&BASE_RX.to_le_bytes());
        elf.extend_from_slice(&BASE_RX.to_le_bytes());
        elf.extend_from_slice(&text_filesz.to_le_bytes());
        elf.extend_from_slice(&text_filesz.to_le_bytes());
        elf.extend_from_slice(&PAGE_ALIGN.to_le_bytes());

        // PHDR 1: PT_LOAD .rodata (PF_R)
        elf.extend_from_slice(&PT_LOAD.to_le_bytes());
        elf.extend_from_slice(&PF_R.to_le_bytes());
        elf.extend_from_slice(&ro_offset.to_le_bytes());
        elf.extend_from_slice(&ro_vaddr.to_le_bytes());
        elf.extend_from_slice(&ro_vaddr.to_le_bytes());
        elf.extend_from_slice(&ro_filesz.to_le_bytes());
        elf.extend_from_slice(&ro_filesz.to_le_bytes());
        elf.extend_from_slice(&PAGE_ALIGN.to_le_bytes());

        // PHDR 2: PT_LOAD .bss (PF_R | PF_W, filesz = 0)
        elf.extend_from_slice(&PT_LOAD.to_le_bytes());
        elf.extend_from_slice(&(PF_R | PF_W).to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&BASE_RW.to_le_bytes());
        elf.extend_from_slice(&BASE_RW.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&rw_total_size.to_le_bytes());
        elf.extend_from_slice(&PAGE_ALIGN.to_le_bytes());

        // PHDR 3: PT_GNU_STACK (PF_R | PF_W)
        elf.extend_from_slice(&PT_GNU_STACK.to_le_bytes());
        elf.extend_from_slice(&(PF_R | PF_W).to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&16u64.to_le_bytes());

        elf.extend_from_slice(&self.code);
        elf.resize(ro_offset as usize, 0);
        elf.extend_from_slice(&self.rodata);
        elf
    }
}

// ============================================================================
// 3. IR -> AArch64 Code Generator
// ============================================================================

#[derive(Clone, Copy)]
struct VarSlot {
    val_slot: usize,
    present_slot: Option<usize>,
    len_slot: Option<usize>,
}

#[derive(Default)]
struct Scope {
    vars: BTreeMap<String, VarSlot>,
}

struct Arm64Codegen {
    asm: Arm64Emitter,
    next_slot: usize,
    label_seq: usize,
    loop_ends: Vec<String>,
}

impl Arm64Codegen {
    fn new() -> Self {
        Self {
            asm: Arm64Emitter::new(),
            next_slot: 0,
            label_seq: 0,
            loop_ends: Vec::new(),
        }
    }

    fn alloc_slot(&mut self) -> Result<usize, CompileError> {
        if self.next_slot >= MAX_SLOTS {
            return Err(CompileError::SlotTableFull { line: 0 });
        }
        let s = self.next_slot;
        self.next_slot += 1;
        Ok(s)
    }

    fn fresh_label(&mut self, prefix: &str) -> String {
        let id = self.label_seq;
        self.label_seq += 1;
        format!("__{prefix}_{id}")
    }

    fn get_or_alloc_var(
        &mut self,
        scope: &mut Scope,
        name: &str,
        ty: ValueType,
    ) -> Result<VarSlot, CompileError> {
        if let Some(&vs) = scope.vars.get(name) {
            Ok(vs)
        } else {
            let val_slot = self.alloc_slot()?;
            let present_slot = if ty == ValueType::OptRaw {
                Some(self.alloc_slot()?)
            } else {
                None
            };
            let len_slot = if ty == ValueType::Slice {
                Some(self.alloc_slot()?)
            } else {
                None
            };
            let vs = VarSlot {
                val_slot,
                present_slot,
                len_slot,
            };
            scope.vars.insert(name.to_string(), vs);
            Ok(vs)
        }
    }

    fn emit_cstr_check_in_arena(&mut self) {
        // Expects ptr in x0. Preserves x0. Clobbers x9, x10.
        let scan_lbl = self.fresh_label("cstr_scan");
        let ok_lbl = self.fresh_label("cstr_ok");
        self.mov_imm64(X9, ARENA_BASE);
        self.cmp_r(X0, X9);
        self.bcond(COND_CC, "__trap_oob");
        self.cmp_r(X0, X21);
        self.bcond(COND_CS, "__trap_oob");
        self.mov_r(X9, X0);
        self.asm.label(&scan_lbl);
        self.cmp_r(X9, X21);
        self.bcond(COND_CS, "__trap_oob");
        self.asm.ldr_u8_0(X10, X9);
        self.asm.cbz(X10, &ok_lbl);
        self.asm.add_imm(X9, X9, 1);
        self.asm.b(&scan_lbl);
        self.asm.label(ok_lbl);
    }

    // Convenience forwarders
    fn mov_imm64(&mut self, rd: u8, imm: u64) {
        self.asm.mov_imm64(rd, imm);
    }
    fn mov_r(&mut self, rd: u8, rn: u8) {
        self.asm.mov_r(rd, rn);
    }
    fn cmp_r(&mut self, rn: u8, rm: u8) {
        self.asm.cmp_r(rn, rm);
    }
    fn bcond(&mut self, cond: u8, lbl: &str) {
        self.asm.bcond(cond, lbl);
    }

    fn emit_expr(&mut self, scope: &Scope, expr: &IrExpr) -> Result<(), CompileError> {
        match expr {
            IrExpr::Int(n) => {
                self.asm.mov_imm64(X0, *n);
                Ok(())
            }
            IrExpr::Float(bits) => {
                self.asm.mov_imm64(X0, *bits);
                Ok(())
            }
            IrExpr::Str(_) => Err(CompileError::UnsupportedInBackend {
                line: 0,
                backend: "emit-arm64",
                feature: "string literal in numeric expression".into(),
            }),
            IrExpr::Var { name, .. } => {
                let vs = scope.vars.get(name).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: name.clone(),
                })?;
                self.asm.load_slot(X0, vs.val_slot);
                Ok(())
            }
            IrExpr::BinOp { op, lhs, rhs, .. } => {
                let lhs_is_f64 = matches!(lhs.as_ref(), IrExpr::Float(_))
                    || matches!(lhs.as_ref(), IrExpr::Var { ty: ValueType::F64, .. })
                    || matches!(lhs.as_ref(), IrExpr::BinOp { ty: ValueType::F64, .. });
                self.emit_expr(scope, lhs)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, rhs)?;
                self.asm.mov_r(X1, X0);
                self.asm.pop_x(X0);
                if lhs_is_f64 {
                    match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                            self.asm.emit_f64_binop_arith(*op);
                        }
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            self.asm.emit_f64_cmp(*op);
                        }
                        _ => unreachable!(),
                    }
                } else {
                    self.emit_binop(*op);
                }
                Ok(())
            }
            IrExpr::BuiltinDiff { lhs, rhs } => {
                self.emit_expr(scope, lhs)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, rhs)?;
                self.asm.mov_r(X1, X0);
                self.asm.pop_x(X0);
                self.emit_binop(BinOp::Sub);
                Ok(())
            }
            IrExpr::UserCallExpr {
                verb,
                in_arg,
                in2_arg,
                mut_arg,
                ..
            } => {
                if let Some(a) = in_arg {
                    self.emit_expr(scope, a)?;
                    self.asm.push_x(X0);
                }
                if let Some(b) = in2_arg {
                    self.emit_expr(scope, b)?;
                    self.asm.mov_r(X4, X0);
                }
                if in_arg.is_some() {
                    self.asm.pop_x(X0);
                }
                let mut_slot = if let Some(m) = mut_arg {
                    let vs = scope.vars.get(m).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: m.clone(),
                    })?;
                    self.asm.load_slot(X1, vs.val_slot);
                    Some(vs.val_slot)
                } else {
                    None
                };
                self.asm.bl(format!("__fn_{verb}"));
                if let Some(s) = mut_slot {
                    self.asm.store_slot(s, X2);
                }
                Ok(())
            }
        }
    }

    fn emit_binop(&mut self, op: BinOp) {
        // Inputs: lhs in x0, rhs in x1. Output in x0.
        match op {
            BinOp::Add => {
                self.asm.adds_r(X0, X0, X1);
                self.asm.bcond(COND_CS, "__trap_math");
            }
            BinOp::Sub => {
                self.asm.subs_r(X0, X0, X1);
                self.asm.bcond(COND_CC, "__trap_math");
            }
            BinOp::Mul => {
                self.asm.umulh_r(X9, X0, X1);
                self.asm.cbnz(X9, "__trap_math");
                self.asm.mul_r(X0, X0, X1);
            }
            BinOp::Div => {
                self.asm.cbz(X1, "__trap_math");
                self.asm.udiv_r(X0, X0, X1);
            }
            BinOp::Rem => {
                self.asm.cbz(X1, "__trap_math");
                self.asm.udiv_r(X9, X0, X1);
                self.asm.msub_r(X0, X9, X1, X0);
            }
            BinOp::BitAnd => self.asm.and_r(X0, X0, X1),
            BinOp::BitOr => self.asm.orr_r(X0, X0, X1),
            BinOp::BitXor => self.asm.eor_r(X0, X0, X1),
            BinOp::Shl => {
                self.asm.cmp_imm12(X1, 64);
                self.asm.bcond(COND_CS, "__trap_math");
                self.asm.lslv_r(X0, X0, X1);
            }
            BinOp::Shr => {
                self.asm.cmp_imm12(X1, 64);
                self.asm.bcond(COND_CS, "__trap_math");
                self.asm.lsrv_r(X0, X0, X1);
            }
            BinOp::Eq => {
                self.asm.cmp_r(X0, X1);
                self.asm.cset(X0, COND_EQ);
            }
            BinOp::Ne => {
                self.asm.cmp_r(X0, X1);
                self.asm.cset(X0, COND_NE);
            }
            BinOp::Lt => {
                self.asm.cmp_r(X0, X1);
                self.asm.cset(X0, COND_CC);
            }
            BinOp::Le => {
                self.asm.cmp_r(X0, X1);
                self.asm.cset(X0, COND_LS);
            }
            BinOp::Gt => {
                self.asm.cmp_r(X0, X1);
                self.asm.cset(X0, COND_HI);
            }
            BinOp::Ge => {
                self.asm.cmp_r(X0, X1);
                self.asm.cset(X0, COND_CS);
            }
            BinOp::And => {
                let done_false = self.fresh_label("and_false");
                let done_end = self.fresh_label("and_end");
                self.asm.cbz(X0, &done_false);
                self.asm.cbz(X1, &done_false);
                self.asm.movz(X0, 1, 0);
                self.asm.b(&done_end);
                self.asm.label(done_false);
                self.asm.movz(X0, 0, 0);
                self.asm.label(done_end);
            }
            BinOp::Or => {
                let done_true = self.fresh_label("or_true");
                let done_end = self.fresh_label("or_end");
                self.asm.cbnz(X0, &done_true);
                self.asm.cbnz(X1, &done_true);
                self.asm.movz(X0, 0, 0);
                self.asm.b(&done_end);
                self.asm.label(done_true);
                self.asm.movz(X0, 1, 0);
                self.asm.label(done_end);
            }
        }
    }

    fn emit_openat_path(&mut self, flags: u64, mode: u64) {
        // Expects path cstr ptr in x0. Checks cstr in arena. Leaves fd (or negative errno) in x0.
        self.emit_cstr_check_in_arena();
        self.asm.mov_r(X1, X0);
        self.asm.mov_imm64(X0, AT_FDCWD);
        self.asm.mov_imm64(X2, flags);
        self.asm.mov_imm64(X3, mode);
        self.asm.movz(X8, SYS_OPENAT as u16, 0);
        self.asm.svc0();
    }

    fn emit_stmts(&mut self, scope: &mut Scope, stmts: &[IrStmt]) -> Result<(), CompileError> {
        for s in stmts {
            self.emit_stmt(scope, s)?;
        }
        Ok(())
    }

    fn emit_stmt(&mut self, scope: &mut Scope, s: &IrStmt) -> Result<(), CompileError> {
        match s {
            IrStmt::SetFuel { amount, .. } => {
                self.emit_expr(scope, amount)?;
                self.asm.mov_r(X20, X0);
            }
            IrStmt::FuelLeft { out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.store_slot(vs.val_slot, X20);
            }
            IrStmt::SetVal { val, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.emit_expr(scope, val)?;
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::SetSome { val, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                self.emit_expr(scope, val)?;
                self.asm.store_slot(vs.val_slot, X0);
                self.asm.movz(X0, 1, 0);
                self.asm.store_slot(vs.present_slot.expect("present slot"), X0);
            }
            IrStmt::SetNone { out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                self.asm.movz(X0, 0, 0);
                self.asm.store_slot(vs.val_slot, X0);
                self.asm.store_slot(vs.present_slot.expect("present slot"), X0);
            }
            IrStmt::AssignBinOp { op, target, rhs } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.emit_expr(scope, rhs)?;
                self.asm.mov_r(X1, X0);
                self.asm.load_slot(X0, vs.val_slot);
                self.emit_binop(*op);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::RolU32 { target, shift } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                match shift {
                    IrExpr::Int(k) => {
                        self.asm.load_slot(X0, vs.val_slot);
                        let ror_k = (32 - (*k & 31)) & 31;
                        self.asm.ror_w_imm(X0, X0, ror_k as u32);
                        self.asm.store_slot(vs.val_slot, X0);
                    }
                    _ => {
                        self.emit_expr(scope, shift)?;
                        self.asm.sub_w_r(X1, 31, X0); // w1 = -shift (mod 32)
                        self.asm.load_slot(X0, vs.val_slot);
                        self.asm.rorv_w_r(X0, X0, X1);
                        self.asm.store_slot(vs.val_slot, X0);
                    }
                }
            }
            IrStmt::AddU32 { target, rhs } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.emit_expr(scope, rhs)?;
                self.asm.mov_r(X1, X0);
                self.asm.load_slot(X0, vs.val_slot);
                self.asm.add_w_r(X0, X0, X1);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::Diff { lhs, rhs, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.emit_expr(scope, lhs)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, rhs)?;
                self.asm.mov_r(X1, X0);
                self.asm.pop_x(X0);
                self.emit_binop(BinOp::Sub);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::XorState { target, mask } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.emit_expr(scope, mask)?;
                self.asm.load_slot(X1, vs.val_slot);
                self.asm.eor_r(X0, X1, X0);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::CuoFlip { target } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.asm.load_slot(X0, vs.val_slot);
                self.asm.movz(X1, 0x3F, 0);
                self.asm.eor_r(X0, X0, X1);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::ZongSwap { target } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.asm.load_slot(X0, vs.val_slot);
                self.asm.bl("__rt_zong");
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::KingWenStep { target } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                let even_lbl = self.fresh_label("kw_even");
                let done_lbl = self.fresh_label("kw_done");
                self.asm.load_slot(X0, vs.val_slot);
                self.asm.movz(X9, 1, 0);
                self.asm.and_r(X9, X0, X9);
                self.asm.cbz(X9, &even_lbl);
                self.asm.movz(X9, 0x3F, 0);
                self.asm.eor_r(X0, X0, X9);
                self.asm.b(&done_lbl);
                self.asm.label(even_lbl);
                self.asm.bl("__rt_zong");
                self.asm.label(done_lbl);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::AllocSlab { size, out, .. } => {
                self.emit_expr(scope, size)?;
                self.asm.adds_r(X9, X21, X0);
                self.asm.bcond(COND_CS, "__trap_arena");
                self.asm.cmp_r(X9, X22);
                self.asm.bcond(COND_HI, "__trap_arena");
                self.asm.mov_r(X0, X21);
                self.asm.mov_r(X21, X9);
                if let Some(dst) = out {
                    let vs = self.get_or_alloc_var(scope, dst, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, X0);
                }
            }
            IrStmt::TryAllocSlab { size, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                let fail_lbl = self.fresh_label("try_alloc_fail");
                let done_lbl = self.fresh_label("try_alloc_done");
                self.emit_expr(scope, size)?;
                self.asm.adds_r(X9, X21, X0);
                self.asm.bcond(COND_CS, &fail_lbl);
                self.asm.cmp_r(X9, X22);
                self.asm.bcond(COND_HI, &fail_lbl);
                self.asm.store_slot(vs.val_slot, X21);
                self.asm.mov_r(X21, X9);
                self.asm.movz(X0, 1, 0);
                self.asm.store_slot(vs.present_slot.expect("present slot"), X0);
                self.asm.b(&done_lbl);
                self.asm.label(fail_lbl);
                self.asm.movz(X0, 0, 0);
                self.asm.store_slot(vs.val_slot, X0);
                self.asm.store_slot(vs.present_slot.expect("present slot"), X0);
                self.asm.label(done_lbl);
            }
            IrStmt::AllocStruct { size, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::Ptr)?;
                self.asm.mov_imm64(X0, *size as u64);
                self.asm.adds_r(X9, X21, X0);
                self.asm.bcond(COND_CS, "__trap_arena");
                self.asm.cmp_r(X9, X22);
                self.asm.bcond(COND_HI, "__trap_arena");
                self.asm.store_slot(vs.val_slot, X21);
                // Zero-initialize struct bytes
                let z_done = self.fresh_label("zstruct_done");
                let z_loop = self.fresh_label("zstruct_loop");
                self.asm.mov_r(X10, X21);
                self.asm.mov_r(X21, X9);
                self.asm.cmp_r(X10, X9);
                self.asm.bcond(COND_CS, &z_done);
                self.asm.movz(X11, 0, 0);
                self.asm.label(&z_loop);
                self.asm.str_u8_0(X11, X10);
                self.asm.add_imm(X10, X10, 1);
                self.asm.cmp_r(X10, X9);
                self.asm.bcond(COND_CC, &z_loop);
                self.asm.label(z_done);
            }
            IrStmt::GetField {
                ptr,
                offset,
                width,
                out,
                ..
            } => {
                let pvs = *scope.vars.get(ptr).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: ptr.clone(),
                })?;
                let ovs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.load_slot(X0, pvs.val_slot);
                if *offset > 0 {
                    self.asm.mov_imm64(X9, *offset as u64);
                    self.asm.adds_r(X0, X0, X9);
                    self.asm.bcond(COND_CS, "__trap_oob");
                }
                match width {
                    MemWidth::U8 => {
                        self.asm.emit_arena_bounds_check(1);
                        self.asm.ldr_u8_0(X0, X0);
                    }
                    MemWidth::U32 => {
                        self.asm.emit_arena_bounds_check(4);
                        self.asm.ldr_u32_0(X0, X0);
                    }
                    MemWidth::U64 => {
                        self.asm.emit_arena_bounds_check(8);
                        self.asm.ldr_u64_0(X0, X0);
                    }
                }
                self.asm.store_slot(ovs.val_slot, X0);
            }
            IrStmt::SetField {
                ptr,
                offset,
                width,
                val,
                ..
            } => {
                let pvs = *scope.vars.get(ptr).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: ptr.clone(),
                })?;
                self.emit_expr(scope, val)?;
                self.asm.mov_r(X1, X0);
                self.asm.load_slot(X0, pvs.val_slot);
                if *offset > 0 {
                    self.asm.mov_imm64(X9, *offset as u64);
                    self.asm.adds_r(X0, X0, X9);
                    self.asm.bcond(COND_CS, "__trap_oob");
                }
                match width {
                    MemWidth::U8 => {
                        self.asm.emit_arena_bounds_check(1);
                        self.asm.str_u8_0(X1, X0);
                    }
                    MemWidth::U32 => {
                        self.asm.emit_arena_bounds_check(4);
                        self.asm.str_u32_0(X1, X0);
                    }
                    MemWidth::U64 => {
                        self.asm.emit_arena_bounds_check(8);
                        self.asm.str_u64_0(X1, X0);
                    }
                }
            }
            IrStmt::ArenaUsed { out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.mov_imm64(X9, ARENA_BASE);
                self.asm.sub_r(X0, X21, X9);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::WipeArena { .. } => {
                self.asm.mov_imm64(X21, ARENA_BASE);
            }
            IrStmt::LoadMem {
                width, addr, out, ..
            } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.emit_expr(scope, addr)?;
                match width {
                    MemWidth::U8 => {
                        self.asm.emit_arena_bounds_check(1);
                        self.asm.ldr_u8_0(X0, X0);
                    }
                    MemWidth::U32 => {
                        self.asm.emit_arena_bounds_check(4);
                        self.asm.ldr_u32_0(X0, X0);
                    }
                    MemWidth::U64 => {
                        self.asm.emit_arena_bounds_check(8);
                        self.asm.ldr_u64_0(X0, X0);
                    }
                }
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::StoreMem {
                width, addr, val, ..
            } => {
                self.emit_expr(scope, addr)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, val)?;
                self.asm.mov_r(X1, X0);
                self.asm.pop_x(X0);
                match width {
                    MemWidth::U8 => {
                        self.asm.emit_arena_bounds_check(1);
                        self.asm.str_u8_0(X1, X0);
                    }
                    MemWidth::U32 => {
                        self.asm.emit_arena_bounds_check(4);
                        self.asm.str_u32_0(X1, X0);
                    }
                    MemWidth::U64 => {
                        self.asm.emit_arena_bounds_check(8);
                        self.asm.str_u64_0(X1, X0);
                    }
                }
            }
            IrStmt::MemCopy { dst, src, len, .. } => {
                let vs_dst = *scope.vars.get(dst).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: dst.clone(),
                })?;
                self.asm.load_slot(X0, vs_dst.val_slot);
                self.asm.push_x(X0);
                self.emit_expr(scope, src)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, len)?;
                self.asm.mov_r(X2, X0); // len
                self.asm.pop_x(X1);     // src
                self.asm.pop_x(X0);     // dst
                // Bounds check [src, src+len) and [dst, dst+len)
                self.asm.mov_r(X15, X0);
                self.asm.mov_r(X0, X1);
                self.asm.emit_arena_range_check();
                self.asm.mov_r(X0, X15);
                self.asm.emit_arena_range_check();
                // Overlap-safe memmove
                let done_lbl = self.fresh_label("mc_done");
                let fwd_lbl = self.fresh_label("mc_fwd");
                let bwd_lbl = self.fresh_label("mc_bwd");
                self.asm.cbz(X2, &done_lbl);
                self.asm.cmp_r(X0, X1);
                self.asm.bcond(COND_HI, &bwd_lbl);
                self.asm.movz(X3, 0, 0);
                self.asm.label(&fwd_lbl);
                self.asm.ldr_u8_idx(X4, X1, X3);
                self.asm.str_u8_idx(X4, X0, X3);
                self.asm.add_imm(X3, X3, 1);
                self.asm.cmp_r(X3, X2);
                self.asm.bcond(COND_CC, &fwd_lbl);
                self.asm.b(&done_lbl);
                self.asm.label(&bwd_lbl);
                self.asm.mov_r(X3, X2);
                let bwd_loop = self.fresh_label("mc_bwd_loop");
                self.asm.label(&bwd_loop);
                self.asm.subs_imm(X3, X3, 1);
                self.asm.ldr_u8_idx(X4, X1, X3);
                self.asm.str_u8_idx(X4, X0, X3);
                self.asm.cbnz(X3, &bwd_loop);
                self.asm.label(done_lbl);
            }
            IrStmt::StrCopy { bytes, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                let mut zbytes = bytes.clone();
                zbytes.push(0);
                let (ro_off, ro_len) = self.asm.add_rodata(&zbytes);
                self.asm.mov_imm64(X2, ro_len as u64);
                self.asm.adds_r(X9, X21, X2);
                self.asm.bcond(COND_CS, "__trap_arena");
                self.asm.cmp_r(X9, X22);
                self.asm.bcond(COND_HI, "__trap_arena");
                self.asm.store_slot(vs.val_slot, X21);
                self.asm.mov_r(X0, X21);
                self.asm.mov_r(X21, X9);
                self.asm.mov_rodata(X1, ro_off);
                let cloop = self.fresh_label("strc_loop");
                self.asm.movz(X3, 0, 0);
                self.asm.label(&cloop);
                self.asm.ldr_u8_idx(X4, X1, X3);
                self.asm.str_u8_idx(X4, X0, X3);
                self.asm.add_imm(X3, X3, 1);
                self.asm.cmp_r(X3, X2);
                self.asm.bcond(COND_CC, &cloop);
            }
            IrStmt::ArgCount { out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.load_slot(X9, INIT_RSP_SLOT);
                self.asm.ldr_u64_0(X0, X9);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::ArgLen { idx, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                let scan = self.fresh_label("arglen_scan");
                let done = self.fresh_label("arglen_done");
                self.emit_expr(scope, idx)?;
                self.asm.load_slot(X9, INIT_RSP_SLOT);
                self.asm.ldr_u64_0(X10, X9); // argc
                self.asm.cmp_r(X0, X10);
                self.asm.bcond(COND_CS, "__trap_oob");
                self.asm.add_imm(X9, X9, 8); // argv[0]
                self.asm.ldr_u64_idx_scaled(X1, X9, X0);
                self.asm.movz(X2, 0, 0);
                self.asm.label(&scan);
                self.asm.ldr_u8_idx(X3, X1, X2);
                self.asm.cbz(X3, &done);
                self.asm.add_imm(X2, X2, 1);
                self.asm.b(&scan);
                self.asm.label(done);
                self.asm.store_slot(vs.val_slot, X2);
            }
            IrStmt::ArgCopy { idx, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                let scan = self.fresh_label("argc_scan");
                let scan_done = self.fresh_label("argc_scan_done");
                let cloop = self.fresh_label("argc_copy");
                self.emit_expr(scope, idx)?;
                self.asm.load_slot(X9, INIT_RSP_SLOT);
                self.asm.ldr_u64_0(X10, X9); // argc
                self.asm.cmp_r(X0, X10);
                self.asm.bcond(COND_CS, "__trap_oob");
                self.asm.add_imm(X9, X9, 8);
                self.asm.ldr_u64_idx_scaled(X1, X9, X0);
                self.asm.movz(X2, 0, 0);
                self.asm.label(&scan);
                self.asm.ldr_u8_idx(X3, X1, X2);
                self.asm.cbz(X3, &scan_done);
                self.asm.add_imm(X2, X2, 1);
                self.asm.b(&scan);
                self.asm.label(scan_done);
                self.asm.add_imm(X2, X2, 1); // include NUL
                self.asm.adds_r(X9, X21, X2);
                self.asm.bcond(COND_CS, "__trap_arena");
                self.asm.cmp_r(X9, X22);
                self.asm.bcond(COND_HI, "__trap_arena");
                self.asm.store_slot(vs.val_slot, X21);
                self.asm.mov_r(X0, X21);
                self.asm.mov_r(X21, X9);
                self.asm.movz(X3, 0, 0);
                self.asm.label(&cloop);
                self.asm.ldr_u8_idx(X4, X1, X3);
                self.asm.str_u8_idx(X4, X0, X3);
                self.asm.add_imm(X3, X3, 1);
                self.asm.cmp_r(X3, X2);
                self.asm.bcond(COND_CC, &cloop);
            }
            IrStmt::OpenRead { path, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::Fd)?;
                if let IrExpr::Str(bytes) = path {
                    let mut zb = bytes.clone();
                    zb.push(0);
                    let (off, _) = self.asm.add_rodata(&zb);
                    self.asm.mov_imm64(X0, AT_FDCWD);
                    self.asm.mov_rodata(X1, off);
                    self.asm.mov_imm64(X2, O_RDONLY);
                    self.asm.mov_imm64(X3, 0);
                    self.asm.movz(X8, SYS_OPENAT as u16, 0);
                    self.asm.svc0();
                } else {
                    self.emit_expr(scope, path)?;
                    self.emit_openat_path(O_RDONLY, 0);
                }
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, "__trap_io");
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::TryOpenRead { path, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                let fail_lbl = self.fresh_label("try_or_fail");
                let done_lbl = self.fresh_label("try_or_done");
                if let IrExpr::Str(bytes) = path {
                    let mut zb = bytes.clone();
                    zb.push(0);
                    let (off, _) = self.asm.add_rodata(&zb);
                    self.asm.mov_imm64(X0, AT_FDCWD);
                    self.asm.mov_rodata(X1, off);
                    self.asm.mov_imm64(X2, O_RDONLY);
                    self.asm.mov_imm64(X3, 0);
                    self.asm.movz(X8, SYS_OPENAT as u16, 0);
                    self.asm.svc0();
                } else {
                    self.emit_expr(scope, path)?;
                    self.emit_openat_path(O_RDONLY, 0);
                }
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, &fail_lbl);
                self.asm.store_slot(vs.val_slot, X0);
                self.asm.movz(X0, 1, 0);
                self.asm.store_slot(vs.present_slot.expect("present slot"), X0);
                self.asm.b(&done_lbl);
                self.asm.label(fail_lbl);
                self.asm.movz(X0, 0, 0);
                self.asm.store_slot(vs.val_slot, X0);
                self.asm.store_slot(vs.present_slot.expect("present slot"), X0);
                self.asm.label(done_lbl);
            }
            IrStmt::OpenCreate { path, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::Fd)?;
                if let IrExpr::Str(bytes) = path {
                    let mut zb = bytes.clone();
                    zb.push(0);
                    let (off, _) = self.asm.add_rodata(&zb);
                    self.asm.mov_imm64(X0, AT_FDCWD);
                    self.asm.mov_rodata(X1, off);
                    self.asm.mov_imm64(X2, O_WRONLY_CREAT_TRUNC);
                    self.asm.mov_imm64(X3, DEFAULT_FILE_MODE);
                    self.asm.movz(X8, SYS_OPENAT as u16, 0);
                    self.asm.svc0();
                } else {
                    self.emit_expr(scope, path)?;
                    self.emit_openat_path(O_WRONLY_CREAT_TRUNC, DEFAULT_FILE_MODE);
                }
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, "__trap_io");
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::TryOpenCreate { path, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                let fail_lbl = self.fresh_label("try_oc_fail");
                let done_lbl = self.fresh_label("try_oc_done");
                if let IrExpr::Str(bytes) = path {
                    let mut zb = bytes.clone();
                    zb.push(0);
                    let (off, _) = self.asm.add_rodata(&zb);
                    self.asm.mov_imm64(X0, AT_FDCWD);
                    self.asm.mov_rodata(X1, off);
                    self.asm.mov_imm64(X2, O_WRONLY_CREAT_TRUNC);
                    self.asm.mov_imm64(X3, DEFAULT_FILE_MODE);
                    self.asm.movz(X8, SYS_OPENAT as u16, 0);
                    self.asm.svc0();
                } else {
                    self.emit_expr(scope, path)?;
                    self.emit_openat_path(O_WRONLY_CREAT_TRUNC, DEFAULT_FILE_MODE);
                }
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, &fail_lbl);
                self.asm.store_slot(vs.val_slot, X0);
                self.asm.movz(X0, 1, 0);
                self.asm.store_slot(vs.present_slot.expect("present slot"), X0);
                self.asm.b(&done_lbl);
                self.asm.label(fail_lbl);
                self.asm.movz(X0, 0, 0);
                self.asm.store_slot(vs.val_slot, X0);
                self.asm.store_slot(vs.present_slot.expect("present slot"), X0);
                self.asm.label(done_lbl);
            }
            IrStmt::UnwrapFd { opt_fd, out } => {
                let ovs = *scope.vars.get(opt_fd).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: opt_fd.clone(),
                })?;
                let dvs = self.get_or_alloc_var(scope, out, ValueType::Fd)?;
                self.asm.load_slot(X0, ovs.present_slot.expect("OptRaw present slot"));
                self.asm.cbz(X0, "__trap_io");
                self.asm.load_slot(X0, ovs.val_slot);
                self.asm.store_slot(dvs.val_slot, X0);
            }
            IrStmt::ReadFd {
                fd,
                ptr,
                max_len,
                out,
                ..
            } => {
                let fvs = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: fd.clone(),
                })?;
                let ovs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.emit_expr(scope, ptr)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, max_len)?;
                self.asm.mov_r(X2, X0);
                self.asm.pop_x(X0);
                self.asm.emit_arena_range_check();
                self.asm.mov_r(X1, X0);
                self.asm.load_slot(X0, fvs.val_slot);
                self.asm.movz(X8, SYS_READ as u16, 0);
                self.asm.svc0();
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, "__trap_io");
                self.asm.store_slot(ovs.val_slot, X0);
            }
            IrStmt::WriteFd {
                fd, ptr, len, out, ..
            } => {
                let fvs = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: fd.clone(),
                })?;
                self.emit_expr(scope, ptr)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, len)?;
                self.asm.mov_r(X2, X0);
                self.asm.pop_x(X0);
                self.asm.emit_arena_range_check();
                self.asm.mov_r(X1, X0);
                self.asm.load_slot(X0, fvs.val_slot);
                self.asm.movz(X8, SYS_WRITE as u16, 0);
                self.asm.svc0();
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, "__trap_io");
                if let Some(d) = out {
                    let ovs = self.get_or_alloc_var(scope, d, ValueType::U64)?;
                    self.asm.store_slot(ovs.val_slot, X0);
                }
            }
            IrStmt::ChmodFd { fd, mode, .. } => {
                let fvs = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: fd.clone(),
                })?;
                self.emit_expr(scope, mode)?;
                self.asm.mov_r(X1, X0);
                self.asm.load_slot(X0, fvs.val_slot);
                self.asm.movz(X8, SYS_FCHMOD as u16, 0);
                self.asm.svc0();
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, "__trap_io");
            }
            IrStmt::CloseFd { fd, .. } => {
                let fvs = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: fd.clone(),
                })?;
                self.asm.load_slot(X0, fvs.val_slot);
                self.asm.movz(X8, SYS_CLOSE as u16, 0);
                self.asm.svc0();
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, "__trap_io");
            }
            IrStmt::RandBytes { ptr, len, .. } => {
                self.emit_expr(scope, ptr)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, len)?;
                self.asm.mov_r(X2, X0);
                self.asm.pop_x(X0);
                self.asm.emit_arena_range_check();
                self.asm.mov_r(X1, X2); // len
                self.asm.movz(X2, 0, 0); // flags = 0
                self.asm.movz(X8, SYS_GETRANDOM as u16, 0);
                self.asm.svc0();
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, "__trap_io");
            }
            IrStmt::ClockNs { out, .. } => {
                let ovs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.sub_sp_imm(16);
                self.asm.mov_imm64(X0, CLOCK_MONOTONIC);
                self.asm.mov_from_sp(X1);
                self.asm.movz(X8, SYS_CLOCK_GETTIME as u16, 0);
                self.asm.svc0();
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, "__trap_io");
                self.asm.mov_from_sp(X9);
                self.asm.ldr_u64_0(X0, X9); // tv_sec
                self.asm.add_imm(X9, X9, 8);
                self.asm.ldr_u64_0(X1, X9); // tv_nsec
                self.asm.mov_imm64(X2, 1_000_000_000);
                self.asm.mul_r(X0, X0, X2);
                self.asm.add_r(X0, X0, X1);
                self.asm.add_sp_imm(16);
                self.asm.store_slot(ovs.val_slot, X0);
            }
            IrStmt::SliceNew { ptr, len, out, .. } => {
                let svs = self.get_or_alloc_var(scope, out, ValueType::Slice)?;
                self.emit_expr(scope, ptr)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, len)?;
                self.asm.mov_r(X2, X0);
                self.asm.pop_x(X0);
                self.asm.emit_arena_range_check();
                self.asm.store_slot(svs.val_slot, X0);
                self.asm.store_slot(svs.len_slot.expect("slice len"), X2);
            }
            IrStmt::SliceLen { slice, out } => {
                let svs = *scope.vars.get(slice).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: slice.clone(),
                })?;
                let ovs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.load_slot(X0, svs.len_slot.expect("slice len"));
                self.asm.store_slot(ovs.val_slot, X0);
            }
            IrStmt::SliceGet {
                width,
                slice,
                idx,
                out,
                ..
            } => {
                let svs = *scope.vars.get(slice).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: slice.clone(),
                })?;
                let ovs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                let w: u64 = match width {
                    MemWidth::U8 => 1,
                    MemWidth::U32 => 4,
                    MemWidth::U64 => 8,
                };
                self.emit_expr(scope, idx)?;
                self.asm.mov_imm64(X9, w);
                self.asm.umulh_r(X10, X0, X9);
                self.asm.cbnz(X10, "__trap_oob");
                self.asm.mul_r(X1, X0, X9); // byte off
                self.asm.adds_r(X2, X1, X9); // byte end
                self.asm.bcond(COND_CS, "__trap_oob");
                self.asm.load_slot(X3, svs.len_slot.expect("slice len"));
                self.asm.cmp_r(X2, X3);
                self.asm.bcond(COND_HI, "__trap_oob");
                self.asm.load_slot(X0, svs.val_slot);
                self.asm.add_r(X0, X0, X1);
                match width {
                    MemWidth::U8 => {
                        self.asm.emit_arena_bounds_check(1);
                        self.asm.ldr_u8_0(X0, X0);
                    }
                    MemWidth::U32 => {
                        self.asm.emit_arena_bounds_check(4);
                        self.asm.ldr_u32_0(X0, X0);
                    }
                    MemWidth::U64 => {
                        self.asm.emit_arena_bounds_check(8);
                        self.asm.ldr_u64_0(X0, X0);
                    }
                }
                self.asm.store_slot(ovs.val_slot, X0);
            }
            IrStmt::SliceSet {
                width,
                slice,
                idx,
                val,
                ..
            } => {
                let svs = *scope.vars.get(slice).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: slice.clone(),
                })?;
                let w: u64 = match width {
                    MemWidth::U8 => 1,
                    MemWidth::U32 => 4,
                    MemWidth::U64 => 8,
                };
                self.emit_expr(scope, idx)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, val)?;
                self.asm.mov_r(X5, X0);
                self.asm.pop_x(X0);
                self.asm.mov_imm64(X9, w);
                self.asm.umulh_r(X10, X0, X9);
                self.asm.cbnz(X10, "__trap_oob");
                self.asm.mul_r(X1, X0, X9);
                self.asm.adds_r(X2, X1, X9);
                self.asm.bcond(COND_CS, "__trap_oob");
                self.asm.load_slot(X3, svs.len_slot.expect("slice len"));
                self.asm.cmp_r(X2, X3);
                self.asm.bcond(COND_HI, "__trap_oob");
                self.asm.load_slot(X0, svs.val_slot);
                self.asm.add_r(X0, X0, X1);
                match width {
                    MemWidth::U8 => {
                        self.asm.emit_arena_bounds_check(1);
                        self.asm.str_u8_0(X5, X0);
                    }
                    MemWidth::U32 => {
                        self.asm.emit_arena_bounds_check(4);
                        self.asm.str_u32_0(X5, X0);
                    }
                    MemWidth::U64 => {
                        self.asm.emit_arena_bounds_check(8);
                        self.asm.str_u64_0(X5, X0);
                    }
                }
            }
            IrStmt::Looping { count, body, .. } => {
                let head = self.fresh_label("loop_head");
                let end = self.fresh_label("loop_end");
                self.emit_expr(scope, count)?;
                self.asm.cbz(X0, &end);
                self.asm.push_x(X0); // loop counter on stack
                self.loop_ends.push(end.clone());
                self.asm.label(&head);
                self.asm.subs_imm(X20, X20, 1);
                self.asm.bcond(COND_CC, "__trap_fuel");
                self.emit_stmts(scope, body)?;
                self.asm.pop_x(X0);
                self.asm.subs_imm(X0, X0, 1);
                self.asm.cbz(X0, &end);
                self.asm.push_x(X0);
                self.asm.b(&head);
                self.asm.label(&end);
                self.loop_ends.pop();
            }
            IrStmt::Break => {
                let end = self.loop_ends.last().cloned().ok_or(CompileError::BreakOutsideLoop { line: 0 })?;
                self.asm.add_sp_imm(16); // discard pushed loop counter
                self.asm.b(end);
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let else_lbl = self.fresh_label("if_else");
                let end_lbl = if else_body.is_empty() {
                    else_lbl.clone()
                } else {
                    self.fresh_label("if_end")
                };
                self.emit_expr(scope, cond)?;
                self.asm.cbz(X0, &else_lbl);
                self.emit_stmts(scope, then_body)?;
                if !else_body.is_empty() {
                    self.asm.b(&end_lbl);
                    self.asm.label(else_lbl);
                    self.emit_stmts(scope, else_body)?;
                }
                self.asm.label(end_lbl);
            }
            IrStmt::IfNo {
                target,
                then_body,
                else_body,
            } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                let else_lbl = self.fresh_label("ifno_else");
                let end_lbl = self.fresh_label("ifno_end");
                self.asm.load_slot(X0, vs.present_slot.expect("OptRaw present slot"));
                self.asm.cbnz(X0, &else_lbl);
                self.emit_stmts(scope, then_body)?;
                self.asm.b(&end_lbl);
                self.asm.label(else_lbl);
                self.emit_stmts(scope, else_body)?;
                self.asm.label(end_lbl);
            }
            IrStmt::Match { subject, arms } => {
                let end_lbl = self.fresh_label("match_end");
                self.emit_expr(scope, subject)?;
                self.asm.push_x(X0);
                for (tag, body) in arms {
                    let next_lbl = self.fresh_label("match_next");
                    self.asm.emit_u32(0xF940_03E0 | (X0 as u32)); // ldr x0, [sp, #0]
                    self.asm.mov_imm64(X1, *tag);
                    self.asm.cmp_r(X0, X1);
                    self.asm.bcond(COND_NE, &next_lbl);
                    self.emit_stmts(scope, body)?;
                    self.asm.b(&end_lbl);
                    self.asm.label(next_lbl);
                }
                self.asm.b("__trap_math");
                self.asm.label(end_lbl);
                self.asm.add_sp_imm(16);
            }
            IrStmt::Assert { line, label, expr } => {
                self.emit_expr(scope, expr)?;
                let ok_lbl = self.fresh_label("assert_ok");
                self.asm.cbnz(X0, &ok_lbl);
                let msg = format!("[TEST FAIL] {label} (line {line})\n");
                let (off, len) = self.asm.add_rodata(msg.as_bytes());
                self.asm.movz(X0, 2, 0);
                self.asm.mov_rodata(X1, off);
                self.asm.mov_imm64(X2, len as u64);
                self.asm.movz(X8, SYS_WRITE as u16, 0);
                self.asm.svc0();
                self.asm.movz(X0, 106, 0);
                self.asm.movz(X8, SYS_EXIT_GROUP as u16, 0);
                self.asm.svc0();
                self.asm.label(ok_lbl);
            }
            IrStmt::WipeLive { target } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.asm.movz(X0, 0, 0);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::OutWrite { bytes, .. } => {
                let (off, len) = self.asm.add_rodata(bytes);
                self.asm.movz(X0, 1, 0);
                self.asm.mov_rodata(X1, off);
                self.asm.mov_imm64(X2, len as u64);
                self.asm.movz(X8, SYS_WRITE as u16, 0);
                self.asm.svc0();
            }
            IrStmt::OutNum { val, .. } => {
                self.emit_expr(scope, val)?;
                self.asm.bl("__rt_print_u64");
            }
            IrStmt::SetF64 { val, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                self.emit_expr(scope, val)?;
                self.asm.emit_f64_finite_check_x0();
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::AssignF64BinOp { op, target, rhs } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.emit_expr(scope, rhs)?;
                self.asm.mov_r(X1, X0);
                self.asm.load_slot(X0, vs.val_slot);
                self.asm.emit_f64_binop_arith(*op);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::SqrtF64 { src, out } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                self.emit_expr(scope, src)?;
                self.asm.fmov_d_x(D0, X0);
                self.asm.fsqrt_d(D0, D0);
                self.asm.fmov_x_d(X0, D0);
                self.asm.emit_f64_finite_check_x0();
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::NegF64 { target } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.asm.load_slot(X0, vs.val_slot);
                self.asm.mov_imm64(X1, 1u64 << 63);
                self.asm.eor_r(X0, X0, X1);
                self.asm.emit_f64_finite_check_x0();
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::U64ToF64 { src, out } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                self.emit_expr(scope, src)?;
                self.asm.ucvtf_d_x(D0, X0);
                self.asm.fmov_x_d(X0, D0);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::F64ToU64 { src, out } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.emit_expr(scope, src)?;
                self.asm.emit_f64_finite_check_x0();
                let nonneg_lbl = self.fresh_label("f2u_nn");
                let done_lbl = self.fresh_label("f2u_done");
                self.asm.lsr_imm(X9, X0, 63);
                self.asm.cbz(X9, &nonneg_lbl);
                // Negative: allow -0.0 -> 0, trap anything < 0.0
                self.asm.lsl_imm(X9, X0, 1);
                self.asm.cbnz(X9, "__trap_math");
                self.asm.movz(X0, 0, 0);
                self.asm.b(&done_lbl);
                self.asm.label(nonneg_lbl);
                // Require x < 2^64 (0x43F0_0000_0000_0000)
                self.asm.mov_imm64(X9, 0x43F0_0000_0000_0000_u64);
                self.asm.cmp_r(X0, X9);
                self.asm.bcond(COND_CS, "__trap_math");
                self.asm.fmov_d_x(D0, X0);
                self.asm.fcvtzu_x_d(X0, D0);
                self.asm.label(done_lbl);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::LoadF64 { addr, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                self.emit_expr(scope, addr)?;
                self.asm.emit_arena_bounds_check(8);
                self.asm.ldr_u64_0(X0, X0);
                self.asm.emit_f64_finite_check_x0();
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::StoreF64 { addr, val, .. } => {
                self.emit_expr(scope, addr)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, val)?;
                self.asm.emit_f64_finite_check_x0();
                self.asm.mov_r(X1, X0);
                self.asm.pop_x(X0);
                self.asm.emit_arena_bounds_check(8);
                self.asm.str_u64_0(X1, X0);
            }
            IrStmt::OutF64 { val, .. } => {
                self.emit_expr(scope, val)?;
                self.asm.bl("__rt_print_f64");
            }
            IrStmt::SealExit { code, .. } => {
                self.emit_expr(scope, code)?;
                self.asm.movz(X8, SYS_EXIT_GROUP as u16, 0);
                self.asm.svc0();
            }
            IrStmt::Abort => {
                self.asm.movz(X0, 1, 0);
                self.asm.movz(X8, SYS_EXIT_GROUP as u16, 0);
                self.asm.svc0();
            }
            IrStmt::UserCall {
                verb,
                in_arg,
                in2_arg,
                mut_arg,
                out_arg,
                ..
            } => {
                if let Some(a) = in_arg {
                    self.emit_expr(scope, a)?;
                    self.asm.push_x(X0);
                }
                if let Some(b) = in2_arg {
                    self.emit_expr(scope, b)?;
                    self.asm.mov_r(X4, X0);
                }
                if in_arg.is_some() {
                    self.asm.pop_x(X0);
                }
                let mut_slot = if let Some(m) = mut_arg {
                    let vs = *scope.vars.get(m).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: m.clone(),
                    })?;
                    self.asm.load_slot(X1, vs.val_slot);
                    Some(vs.val_slot)
                } else {
                    None
                };
                self.asm.bl(format!("__fn_{verb}"));
                if let Some(ms) = mut_slot {
                    self.asm.store_slot(ms, X2);
                }
                if let Some(d) = out_arg {
                    let vs = self.get_or_alloc_var(scope, d, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, X0);
                }
            }
            other => {
                return Err(CompileError::UnsupportedInBackend {
                    line: 0,
                    backend: "emit-arm64",
                    feature: format!("{other:?}"),
                });
            }
        }
        Ok(())
    }

    fn emit_fn(&mut self, f: &IrFn) -> Result<(), CompileError> {
        let mut scope = Scope::default();
        self.asm.label(format!("__fn_{}", f.name));
        self.asm.prologue_fn();

        if let Some((name, _)) = &f.params.in_param {
            let vs = self.get_or_alloc_var(&mut scope, name, ValueType::U64)?;
            self.asm.store_slot(vs.val_slot, X0);
        }
        if let Some((name, _)) = &f.params.in2_param {
            let vs = self.get_or_alloc_var(&mut scope, name, ValueType::U64)?;
            self.asm.store_slot(vs.val_slot, X4);
        }
        let mut_slot = if let Some((name, _)) = &f.params.mut_param {
            let vs = self.get_or_alloc_var(&mut scope, name, ValueType::U64)?;
            self.asm.store_slot(vs.val_slot, X1);
            Some(vs.val_slot)
        } else {
            None
        };
        let out_slot = if let Some((name, _)) = &f.params.out_param {
            let vs = self.get_or_alloc_var(&mut scope, name, ValueType::U64)?;
            self.asm.movz(X9, 0, 0);
            self.asm.store_slot(vs.val_slot, X9);
            Some(vs.val_slot)
        } else {
            None
        };

        for d in &f.local_decls {
            let vs = self.get_or_alloc_var(&mut scope, &d.name, d.ty)?;
            self.asm.movz(X9, 0, 0);
            self.asm.store_slot(vs.val_slot, X9);
            if let Some(ps) = vs.present_slot {
                self.asm.store_slot(ps, X9);
            }
        }

        self.emit_stmts(&mut scope, &f.body)?;

        if let Some(s) = out_slot {
            self.asm.load_slot(X0, s);
        }
        if let Some(s) = mut_slot {
            self.asm.load_slot(X2, s);
        }
        self.asm.epilogue_fn();
        self.asm.ret();
        Ok(())
    }
}

pub fn emit_arm64_elf64(prog: &IrProgram) -> Result<CompileArtifact, CompileError> {
    let arena_size = if prog.arena_size == 0 {
        crate::emit_x64::DEFAULT_ARENA_SIZE
    } else {
        prog.arena_size
    };
    crate::emit_x64::validate_arena_size(arena_size)
        .map_err(|msg| CompileError::Parse { line: 0, msg })?;
    let arena_end = ARENA_BASE + arena_size;

    let mut cg = Arm64Codegen::new();
    let mut entry_scope = Scope::default();

    for d in &prog.decls {
        if d.class != ResourceClass::Cap {
            let _ = cg.get_or_alloc_var(&mut entry_scope, &d.name, d.ty)?;
        }
    }

    // Boot prologue: dedicated invariant registers + save initial Linux sp for argc/argv
    cg.asm.mov_imm64(X19, VAR_BASE);
    cg.asm.mov_from_sp(X9);
    cg.asm.store_slot(INIT_RSP_SLOT, X9);
    cg.asm.mov_imm64(X20, 1_000);
    cg.asm.mov_imm64(X21, ARENA_BASE);
    cg.asm.mov_imm64(X22, arena_end);

    cg.emit_stmts(&mut entry_scope, &prog.stmts)?;

    // Clean exit(0)
    cg.asm.movz(X0, 0, 0);
    cg.asm.movz(X8, SYS_EXIT_GROUP as u16, 0);
    cg.asm.svc0();

    for f in &prog.fns {
        cg.emit_fn(f)?;
    }

    cg.asm.emit_runtime();

    Ok(CompileArtifact {
        elf: cg.asm.build_elf64(arena_size),
        stats: prog.stats,
    })
}
