//! Zero-dependency AArch64 / NEON machine-code emitter for Kres
//! `par-map-u32`, `par-fold-u32`, `par-scan-u32`, and Gear-2
//! `MADD` / `MSUB` / `UBFX` / `UBFIZ` / `BFI` / `BFXIL` encoders.

use std::collections::BTreeMap;

use crate::par_ir::{AssocU32Op, MapU32Op};

// --- GPR indices ---
pub const X0: u8 = 0;
pub const X1: u8 = 1;
pub const X2: u8 = 2;
pub const X3: u8 = 3;
pub const X4: u8 = 4;
pub const X5: u8 = 5;
pub const X6: u8 = 6;
pub const X7: u8 = 7;
pub const X8: u8 = 8;
pub const X9: u8 = 9;
pub const X10: u8 = 10;
pub const X11: u8 = 11;
pub const X12: u8 = 12;
pub const X13: u8 = 13;
pub const X14: u8 = 14;
pub const X15: u8 = 15;
/// Global fuel register (I-8).
pub const X20: u8 = 20;
pub const SP: u8 = 31;
pub const XZR: u8 = 31;

// --- NEON register assignments (strictly AAPCS64 caller-saved) ---
const V_A: u8 = 0;
const V_B: u8 = 1;
const V_TMP2: u8 = 2;
const V_TMP3: u8 = 3;
const V_CONST_SCRATCH: u8 = 4;
const V_CONST_BASE: u8 = 16; // v16..=v30 (15 hoisted constants)
const MAX_HOISTED_CONSTS: usize = 15;
const V_TRAP: u8 = 31;

// --- AArch64 condition codes (`b.cond`) ---
pub const COND_EQ: u8 = 0x0;
pub const COND_NE: u8 = 0x1;
/// HS / unsigned >= (add overflow).
pub const COND_CS: u8 = 0x2;
/// LO / unsigned < (sub borrow / cmp lt).
pub const COND_CC: u8 = 0x3;
/// Unsigned >.
pub const COND_HI: u8 = 0x8;

const SCAN_TILE_VECS_NEON: usize = 64; // 64 * 4 = 256 u32 elems / tile
const SCAN_FRAME_NEON: u16 = 256; // sums[64] * 4 bytes

// ---------------------------------------------------------------------------
// Minimal Fixed-Width Code Buffer & Branch Patcher
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Label(pub usize);

#[derive(Clone, Copy, Debug)]
enum BranchKind {
    B26,
    Imm19,
}

#[derive(Clone, Copy, Debug)]
struct BranchFixup {
    instr_offset: usize,
    target: Label,
    kind: BranchKind,
}

#[derive(Default)]
pub struct Arm64Buf {
    pub bytes: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<BranchFixup>,
}

/// Shared fail-stop stub labels emitted by the target backend.
#[derive(Clone, Copy, Debug)]
pub struct TrapLabels {
    /// Exit `101` (`__trap_math`).
    pub trap_math: Label,
    /// Exit `102` (`__trap_fuel`).
    pub trap_fuel: Label,
    /// Exit `104` (`__trap_oob`).
    pub trap_oob: Label,
}

impl Arm64Buf {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn new_label(&mut self) -> Label {
        let id = self.labels.len();
        self.labels.push(None);
        Label(id)
    }

    pub fn bind(&mut self, label: Label) {
        self.labels[label.0] = Some(self.bytes.len());
    }

    #[inline]
    fn emit_u32(&mut self, insn: u32) {
        self.bytes.extend_from_slice(&insn.to_le_bytes());
    }

    pub fn finish_fixups(&mut self) -> Result<(), &'static str> {
        for f in self.fixups.drain(..) {
            let target_off = self.labels[f.target.0].ok_or("unbound arm64 label")?;
            let disp = (target_off as i64) - (f.instr_offset as i64);
            if (disp & 3) != 0 {
                return Err("unaligned arm64 branch target");
            }
            let imm_words = disp >> 2;
            let raw = u32::from_le_bytes(
                self.bytes[f.instr_offset..f.instr_offset + 4]
                    .try_into()
                    .unwrap(),
            );
            let patched = match f.kind {
                BranchKind::B26 => {
                    if !(-(1 << 25)..(1 << 25)).contains(&imm_words) {
                        return Err("b imm26 out of range");
                    }
                    (raw & 0xFC00_0000) | ((imm_words as u32) & 0x03FF_FFFF)
                }
                BranchKind::Imm19 => {
                    if !(-(1 << 18)..(1 << 18)).contains(&imm_words) {
                        return Err("b.cond/cbz imm19 out of range");
                    }
                    (raw & 0xFF00_001F) | (((imm_words as u32) & 0x0007_FFFF) << 5)
                }
            };
            self.bytes[f.instr_offset..f.instr_offset + 4].copy_from_slice(&patched.to_le_bytes());
        }
        Ok(())
    }

    // --- NEON 128-bit load / store / broadcast / zero ---

    /// `ldr q_t, [x_n], #16`
    pub fn ldr_q_post16(&mut self, qt: u8, xn: u8) {
        self.emit_u32(0x3CC1_0400 | ((xn as u32 & 31) << 5) | (qt as u32 & 31));
    }

    /// `str q_t, [x_n], #16`
    pub fn str_q_post16(&mut self, qt: u8, xn: u8) {
        self.emit_u32(0x3C81_0400 | ((xn as u32 & 31) << 5) | (qt as u32 & 31));
    }

    /// `movi v_d.4s, #0`
    pub fn movi_4s_zero(&mut self, vd: u8) {
        self.emit_u32(0x4F00_0400 | (vd as u32 & 31));
    }

    /// `dup v_d.4s, w_n`
    pub fn dup_4s_w(&mut self, vd: u8, wn: u8) {
        self.emit_u32(0x4E04_0C00 | ((wn as u32 & 31) << 5) | (vd as u32 & 31));
    }

    /// Materializes a 32-bit constant in `w9` and broadcasts across all four lanes of `vd`.
    pub fn broadcast_u32(&mut self, vd: u8, val: u32) {
        self.mov_w_imm32(X9, val);
        self.dup_4s_w(vd, X9);
    }

    // --- NEON `.4S` / `.16B` arithmetic, bitwise, compare & reduction ---

    #[inline]
    fn v3(base: u32, vd: u8, vn: u8, vm: u8) -> u32 {
        base | ((vm as u32 & 31) << 16) | ((vn as u32 & 31) << 5) | (vd as u32 & 31)
    }

    pub fn add_4s(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit_u32(Self::v3(0x4EA0_8400, vd, vn, vm));
    }
    pub fn sub_4s(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit_u32(Self::v3(0x6EA0_8400, vd, vn, vm));
    }
    pub fn mul_4s(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit_u32(Self::v3(0x4EA0_9C00, vd, vn, vm));
    }
    pub fn and_16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit_u32(Self::v3(0x4E20_1C00, vd, vn, vm));
    }
    pub fn orr_16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit_u32(Self::v3(0x4EA0_1C00, vd, vn, vm));
    }
    pub fn eor_16b(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit_u32(Self::v3(0x6E20_1C00, vd, vn, vm));
    }
    pub fn umin_4s(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit_u32(Self::v3(0x6EA0_6C00, vd, vn, vm));
    }
    pub fn umax_4s(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit_u32(Self::v3(0x6EA0_6400, vd, vn, vm));
    }
    /// `cmhi v_d.4s, v_n.4s, v_m.4s` (lane = all-1s iff unsigned `vn > vm`).
    pub fn cmhi_4s(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit_u32(Self::v3(0x6EA0_3400, vd, vn, vm));
    }
    /// `ushl v_d.4s, v_n.4s, v_m.4s` (signed low byte: `+` left, `-` right).
    pub fn ushl_4s(&mut self, vd: u8, vn: u8, vm: u8) {
        self.emit_u32(Self::v3(0x6EA0_4400, vd, vn, vm));
    }
    pub fn neg_4s(&mut self, vd: u8, vn: u8) {
        self.emit_u32(0x6EA0_B800 | ((vn as u32 & 31) << 5) | (vd as u32 & 31));
    }
    pub fn shl_4s_imm(&mut self, vd: u8, vn: u8, shift: u8) {
        debug_assert!(shift < 32);
        let immh_immb = 32u32 + (shift as u32);
        self.emit_u32(0x4F00_5400 | (immh_immb << 16) | ((vn as u32 & 31) << 5) | (vd as u32 & 31));
    }
    pub fn ushr_4s_imm(&mut self, vd: u8, vn: u8, shift: u8) {
        debug_assert!((1..=32).contains(&shift));
        let immh_immb = 64u32 - (shift as u32);
        self.emit_u32(0x6F00_0400 | (immh_immb << 16) | ((vn as u32 & 31) << 5) | (vd as u32 & 31));
    }
    pub fn ext_16b(&mut self, vd: u8, vn: u8, vm: u8, imm4: u8) {
        debug_assert!(imm4 < 16);
        self.emit_u32(
            0x6E00_0000
                | ((vm as u32 & 31) << 16)
                | ((imm4 as u32 & 15) << 11)
                | ((vn as u32 & 31) << 5)
                | (vd as u32 & 31),
        );
    }
    pub fn addv_4s(&mut self, sd: u8, vn: u8) {
        self.emit_u32(0x4EB1_B800 | ((vn as u32 & 31) << 5) | (sd as u32 & 31));
    }
    pub fn uminv_4s(&mut self, sd: u8, vn: u8) {
        self.emit_u32(0x6EB1_A800 | ((vn as u32 & 31) << 5) | (sd as u32 & 31));
    }
    pub fn umaxv_4s(&mut self, sd: u8, vn: u8) {
        self.emit_u32(0x6EB0_A800 | ((vn as u32 & 31) << 5) | (sd as u32 & 31));
    }
    pub fn umov_w_s3(&mut self, wd: u8, vn: u8) {
        self.emit_u32(0x0E1C_3C00 | ((vn as u32 & 31) << 5) | (wd as u32 & 31));
    }
    pub fn fmov_w_s(&mut self, wd: u8, sn: u8) {
        self.emit_u32(0x1E26_0000 | ((sn as u32 & 31) << 5) | (wd as u32 & 31));
    }

    // --- Scalar GPR instructions ---

    pub fn movz_w(&mut self, wd: u8, imm16: u16, hw: u8) {
        self.emit_u32(
            0x5280_0000 | ((hw as u32 & 1) << 21) | ((imm16 as u32) << 5) | (wd as u32 & 31),
        );
    }
    pub fn movk_w(&mut self, wd: u8, imm16: u16, hw: u8) {
        self.emit_u32(
            0x7280_0000 | ((hw as u32 & 1) << 21) | ((imm16 as u32) << 5) | (wd as u32 & 31),
        );
    }
    pub fn movz_x(&mut self, xd: u8, imm16: u16, hw: u8) {
        self.emit_u32(
            0xD280_0000 | ((hw as u32 & 3) << 21) | ((imm16 as u32) << 5) | (xd as u32 & 31),
        );
    }
    pub fn movk_x(&mut self, xd: u8, imm16: u16, hw: u8) {
        self.emit_u32(
            0xF280_0000 | ((hw as u32 & 3) << 21) | ((imm16 as u32) << 5) | (xd as u32 & 31),
        );
    }

    pub fn mov_w_imm32(&mut self, wd: u8, val: u32) {
        self.movz_w(wd, val as u16, 0);
        let hi = (val >> 16) as u16;
        if hi != 0 {
            self.movk_w(wd, hi, 1);
        }
    }

    pub fn mov_x_imm64(&mut self, xd: u8, val: u64) {
        self.movz_x(xd, val as u16, 0);
        for hw in 1u8..4 {
            let chunk = (val >> (hw * 16)) as u16;
            if chunk != 0 {
                self.movk_x(xd, chunk, hw);
            }
        }
    }

    pub fn ldr_w_post4(&mut self, wt: u8, xn: u8) {
        self.emit_u32(0xB840_4400 | ((xn as u32 & 31) << 5) | (wt as u32 & 31));
    }
    pub fn str_w_post4(&mut self, wt: u8, xn: u8) {
        self.emit_u32(0xB800_4400 | ((xn as u32 & 31) << 5) | (wt as u32 & 31));
    }
    pub fn ldr_w_sp_idx4(&mut self, wt: u8, xm: u8) {
        self.emit_u32(0xB860_7800 | ((xm as u32 & 31) << 16) | ((SP as u32) << 5) | (wt as u32 & 31));
    }
    pub fn str_w_sp_idx4(&mut self, wt: u8, xm: u8) {
        self.emit_u32(0xB820_7800 | ((xm as u32 & 31) << 16) | ((SP as u32) << 5) | (wt as u32 & 31));
    }
    pub fn ldr_w_sp_uimm(&mut self, wt: u8, byte_off: u32) {
        debug_assert!((byte_off & 3) == 0);
        let imm12 = byte_off >> 2;
        self.emit_u32(0xB940_0000 | ((imm12 & 0xFFF) << 10) | ((SP as u32) << 5) | (wt as u32 & 31));
    }
    pub fn str_w_sp_uimm(&mut self, wt: u8, byte_off: u32) {
        debug_assert!((byte_off & 3) == 0);
        let imm12 = byte_off >> 2;
        self.emit_u32(0xB900_0000 | ((imm12 & 0xFFF) << 10) | ((SP as u32) << 5) | (wt as u32 & 31));
    }

    pub fn mov_x_x(&mut self, xd: u8, xm: u8) {
        self.emit_u32(0xAA00_03E0 | ((xm as u32 & 31) << 16) | (xd as u32 & 31));
    }
    pub fn mov_w_w(&mut self, wd: u8, wm: u8) {
        self.emit_u32(0x2A00_03E0 | ((wm as u32 & 31) << 16) | (wd as u32 & 31));
    }
    pub fn add_x(&mut self, xd: u8, xn: u8, xm: u8) {
        self.emit_u32(Self::v3(0x8B00_0000, xd, xn, xm));
    }
    pub fn add_x_imm12(&mut self, xd: u8, xn: u8, imm12: u16) {
        self.emit_u32(
            0x9100_0000 | ((imm12 as u32 & 0xFFF) << 10) | ((xn as u32 & 31) << 5) | (xd as u32 & 31),
        );
    }
    pub fn add_w(&mut self, wd: u8, wn: u8, wm: u8) {
        self.emit_u32(Self::v3(0x0B00_0000, wd, wn, wm));
    }
    pub fn adds_w(&mut self, wd: u8, wn: u8, wm: u8) {
        self.emit_u32(Self::v3(0x2B00_0000, wd, wn, wm));
    }
    pub fn sub_x(&mut self, xd: u8, xn: u8, xm: u8) {
        self.emit_u32(Self::v3(0xCB00_0000, xd, xn, xm));
    }
    pub fn sub_w(&mut self, wd: u8, wn: u8, wm: u8) {
        self.emit_u32(Self::v3(0x4B00_0000, wd, wn, wm));
    }
    pub fn subs_w(&mut self, wd: u8, wn: u8, wm: u8) {
        self.emit_u32(Self::v3(0x6B00_0000, wd, wn, wm));
    }
    pub fn subs_x(&mut self, xd: u8, xn: u8, xm: u8) {
        self.emit_u32(Self::v3(0xEB00_0000, xd, xn, xm));
    }
    pub fn cmp_x(&mut self, xn: u8, xm: u8) {
        self.subs_x(XZR, xn, xm);
    }
    pub fn cmp_w(&mut self, wn: u8, wm: u8) {
        self.subs_w(XZR, wn, wm);
    }
    pub fn neg_x(&mut self, xd: u8, xm: u8) {
        self.sub_x(xd, XZR, xm);
    }
    pub fn sub_x_imm12(&mut self, xd: u8, xn: u8, imm12: u16) {
        self.emit_u32(
            0xD100_0000 | ((imm12 as u32 & 0xFFF) << 10) | ((xn as u32 & 31) << 5) | (xd as u32 & 31),
        );
    }
    pub fn cmp_x_imm12(&mut self, xn: u8, imm12: u16) {
        self.emit_u32(0xF100_001F | ((imm12 as u32 & 0xFFF) << 10) | ((xn as u32 & 31) << 5));
    }
    pub fn tst_x_reg(&mut self, xn: u8, xm: u8) {
        self.emit_u32(Self::v3(0xEA00_0000, XZR, xn, xm));
    }
    pub fn mul_x(&mut self, xd: u8, xn: u8, xm: u8) {
        self.emit_u32(Self::v3(0x9B00_7C00, xd, xn, xm));
    }
    pub fn umulh_x(&mut self, xd: u8, xn: u8, xm: u8) {
        self.emit_u32(Self::v3(0x9BC0_7C00, xd, xn, xm));
    }
    pub fn mul_w(&mut self, wd: u8, wn: u8, wm: u8) {
        self.emit_u32(Self::v3(0x1B00_7C00, wd, wn, wm));
    }
    pub fn and_w(&mut self, wd: u8, wn: u8, wm: u8) {
        self.emit_u32(Self::v3(0x0A00_0000, wd, wn, wm));
    }
    pub fn orr_w(&mut self, wd: u8, wn: u8, wm: u8) {
        self.emit_u32(Self::v3(0x2A00_0000, wd, wn, wm));
    }
    pub fn eor_w(&mut self, wd: u8, wn: u8, wm: u8) {
        self.emit_u32(Self::v3(0x4A00_0000, wd, wn, wm));
    }
    pub fn and_x(&mut self, xd: u8, xn: u8, xm: u8) {
        self.emit_u32(Self::v3(0x8A00_0000, xd, xn, xm));
    }
    pub fn orr_x(&mut self, xd: u8, xn: u8, xm: u8) {
        self.emit_u32(Self::v3(0xAA00_0000, xd, xn, xm));
    }
    pub fn eor_x(&mut self, xd: u8, xn: u8, xm: u8) {
        self.emit_u32(Self::v3(0xCA00_0000, xd, xn, xm));
    }
    pub fn csel_w(&mut self, wd: u8, wn: u8, wm: u8, cond: u8) {
        self.emit_u32(
            0x1A80_0000
                | ((wm as u32 & 31) << 16)
                | ((cond as u32 & 0xF) << 12)
                | ((wn as u32 & 31) << 5)
                | (wd as u32 & 31),
        );
    }
    pub fn csel_x(&mut self, xd: u8, xn: u8, xm: u8, cond: u8) {
        self.emit_u32(
            0x9A80_0000
                | ((xm as u32 & 31) << 16)
                | ((cond as u32 & 0xF) << 12)
                | ((xn as u32 & 31) << 5)
                | (xd as u32 & 31),
        );
    }
    /// `lsr x_d, x_n, #shift` (`ubfm x_d, x_n, #shift, #63`).
    pub fn lsr_x_imm(&mut self, xd: u8, xn: u8, shift: u8) {
        self.emit_u32(
            0xD340_FC00 | ((shift as u32 & 63) << 16) | ((xn as u32 & 31) << 5) | (xd as u32 & 31),
        );
    }
    /// `lsl x_d, x_n, #shift` (`shift` in `1..=63`).
    pub fn lsl_x_imm(&mut self, xd: u8, xn: u8, shift: u8) {
        debug_assert!((1..64).contains(&shift));
        let immr = (64 - shift) as u32;
        let imms = (63 - shift) as u32;
        self.emit_u32(
            0xD340_0000 | (immr << 16) | (imms << 10) | ((xn as u32 & 31) << 5) | (xd as u32 & 31),
        );
    }
    /// `lsl w_d, w_n, #shift` (`shift` in `1..=31`).
    pub fn lsl_w_imm(&mut self, wd: u8, wn: u8, shift: u8) {
        debug_assert!((1..32).contains(&shift));
        let immr = (32 - shift) as u32;
        let imms = (31 - shift) as u32;
        self.emit_u32(
            0x5300_0000 | (immr << 16) | (imms << 10) | ((wn as u32 & 31) << 5) | (wd as u32 & 31),
        );
    }
    /// `lsr w_d, w_n, #shift` (`shift` in `1..=31`).
    pub fn lsr_w_imm(&mut self, wd: u8, wn: u8, shift: u8) {
        debug_assert!((1..32).contains(&shift));
        self.emit_u32(
            0x5300_7C00 | ((shift as u32) << 16) | ((wn as u32 & 31) << 5) | (wd as u32 & 31),
        );
    }
    /// `ror w_d, w_n, #rot` (`extr w_d, w_n, w_n, #rot`).
    pub fn ror_w_imm(&mut self, wd: u8, wn: u8, rot: u8) {
        debug_assert!((1..32).contains(&rot));
        self.emit_u32(
            0x1380_0000
                | ((wn as u32 & 31) << 16)
                | ((rot as u32 & 31) << 10)
                | ((wn as u32 & 31) << 5)
                | (wd as u32 & 31),
        );
    }

    // --- Gear-2 Fused Multiply-Add / Multiply-Sub (`MADD`, `MSUB`) ---

    #[inline]
    fn emit_dp3(&mut self, base: u32, rd: u8, rn: u8, rm: u8, ra: u8) {
        self.emit_u32(
            base | ((rm as u32 & 31) << 16)
                | ((ra as u32 & 31) << 10)
                | ((rn as u32 & 31) << 5)
                | (rd as u32 & 31),
        );
    }

    /// `madd w_d, w_n, w_m, w_a` (`w_d = w_a + w_n * w_m`).
    pub fn madd_w(&mut self, wd: u8, wn: u8, wm: u8, wa: u8) {
        self.emit_dp3(0x1B00_0000, wd, wn, wm, wa);
    }
    /// `madd x_d, x_n, x_m, x_a` (`x_d = x_a + x_n * x_m`).
    pub fn madd_x(&mut self, xd: u8, xn: u8, xm: u8, xa: u8) {
        self.emit_dp3(0x9B00_0000, xd, xn, xm, xa);
    }
    /// `msub w_d, w_n, w_m, w_a` (`w_d = w_a - w_n * w_m`).
    pub fn msub_w(&mut self, wd: u8, wn: u8, wm: u8, wa: u8) {
        self.emit_dp3(0x1B00_8000, wd, wn, wm, wa);
    }
    /// `msub x_d, x_n, x_m, x_a` (`x_d = x_a - x_n * x_m`).
    pub fn msub_x(&mut self, xd: u8, xn: u8, xm: u8, xa: u8) {
        self.emit_dp3(0x9B00_8000, xd, xn, xm, xa);
    }

    // --- Gear-2 Bitfield Encoders (`UBFX`, `UBFIZ`, `BFI`, `BFXIL`) ---

    #[inline]
    const fn check_bf(regsize: u8, lsb: u8, field_w: u8) -> Result<(), &'static str> {
        if field_w == 0 || lsb >= regsize || field_w > regsize - lsb {
            return Err("invalid AArch64 bitfield (lsb, field_w) bounds");
        }
        Ok(())
    }

    #[inline]
    fn emit_bitfield(&mut self, base: u32, rd: u8, rn: u8, immr: u8, imms: u8) {
        self.emit_u32(
            base | ((immr as u32 & 63) << 16)
                | ((imms as u32 & 63) << 10)
                | ((rn as u32 & 31) << 5)
                | (rd as u32 & 31),
        );
    }

    /// `ubfx w_d, w_n, #lsb, #field_w`.
    pub fn ubfx_w(&mut self, wd: u8, wn: u8, lsb: u8, field_w: u8) -> Result<(), &'static str> {
        Self::check_bf(32, lsb, field_w)?;
        self.emit_bitfield(0x5300_0000, wd, wn, lsb, lsb + field_w - 1);
        Ok(())
    }
    /// `ubfx x_d, x_n, #lsb, #field_w`.
    pub fn ubfx_x(&mut self, xd: u8, xn: u8, lsb: u8, field_w: u8) -> Result<(), &'static str> {
        Self::check_bf(64, lsb, field_w)?;
        self.emit_bitfield(0xD340_0000, xd, xn, lsb, lsb + field_w - 1);
        Ok(())
    }
    /// `ubfiz w_d, w_n, #lsb, #field_w`.
    pub fn ubfiz_w(&mut self, wd: u8, wn: u8, lsb: u8, field_w: u8) -> Result<(), &'static str> {
        Self::check_bf(32, lsb, field_w)?;
        let immr = (32 - lsb) & 31;
        self.emit_bitfield(0x5300_0000, wd, wn, immr, field_w - 1);
        Ok(())
    }
    /// `ubfiz x_d, x_n, #lsb, #field_w`.
    pub fn ubfiz_x(&mut self, xd: u8, xn: u8, lsb: u8, field_w: u8) -> Result<(), &'static str> {
        Self::check_bf(64, lsb, field_w)?;
        let immr = (64 - lsb) & 63;
        self.emit_bitfield(0xD340_0000, xd, xn, immr, field_w - 1);
        Ok(())
    }
    /// `bfi w_d, w_n, #lsb, #field_w`.
    pub fn bfi_w(&mut self, wd: u8, wn: u8, lsb: u8, field_w: u8) -> Result<(), &'static str> {
        Self::check_bf(32, lsb, field_w)?;
        let immr = (32 - lsb) & 31;
        self.emit_bitfield(0x3300_0000, wd, wn, immr, field_w - 1);
        Ok(())
    }
    /// `bfi x_d, x_n, #lsb, #field_w`.
    pub fn bfi_x(&mut self, xd: u8, xn: u8, lsb: u8, field_w: u8) -> Result<(), &'static str> {
        Self::check_bf(64, lsb, field_w)?;
        let immr = (64 - lsb) & 63;
        self.emit_bitfield(0xB340_0000, xd, xn, immr, field_w - 1);
        Ok(())
    }
    /// `bfxil w_d, w_n, #lsb, #field_w`.
    pub fn bfxil_w(&mut self, wd: u8, wn: u8, lsb: u8, field_w: u8) -> Result<(), &'static str> {
        Self::check_bf(32, lsb, field_w)?;
        self.emit_bitfield(0x3300_0000, wd, wn, lsb, lsb + field_w - 1);
        Ok(())
    }
    /// `bfxil x_d, x_n, #lsb, #field_w`.
    pub fn bfxil_x(&mut self, xd: u8, xn: u8, lsb: u8, field_w: u8) -> Result<(), &'static str> {
        Self::check_bf(64, lsb, field_w)?;
        self.emit_bitfield(0xB340_0000, xd, xn, lsb, lsb + field_w - 1);
        Ok(())
    }

    // --- Branches ---

    pub fn b(&mut self, target: Label) {
        self.fixups.push(BranchFixup {
            instr_offset: self.bytes.len(),
            target,
            kind: BranchKind::B26,
        });
        self.emit_u32(0x1400_0000);
    }
    pub fn b_cond(&mut self, cond: u8, target: Label) {
        self.fixups.push(BranchFixup {
            instr_offset: self.bytes.len(),
            target,
            kind: BranchKind::Imm19,
        });
        self.emit_u32(0x5400_0000 | (cond as u32 & 0xF));
    }
    pub fn cbz_x(&mut self, xt: u8, target: Label) {
        self.fixups.push(BranchFixup {
            instr_offset: self.bytes.len(),
            target,
            kind: BranchKind::Imm19,
        });
        self.emit_u32(0xB400_0000 | (xt as u32 & 31));
    }
    pub fn cbnz_w(&mut self, wt: u8, target: Label) {
        self.fixups.push(BranchFixup {
            instr_offset: self.bytes.len(),
            target,
            kind: BranchKind::Imm19,
        });
        self.emit_u32(0x3500_0000 | (wt as u32 & 31));
    }
    pub fn cbnz_x(&mut self, xt: u8, target: Label) {
        self.fixups.push(BranchFixup {
            instr_offset: self.bytes.len(),
            target,
            kind: BranchKind::Imm19,
        });
        self.emit_u32(0xB500_0000 | (xt as u32 & 31));
    }
}

// ---------------------------------------------------------------------------
// Variable-Shift Helper & Parallel Kernel Emitters
// ---------------------------------------------------------------------------

#[inline]
fn fetch_const(buf: &mut Arm64Buf, const_regs: &BTreeMap<u32, u8>, val: u32) -> u8 {
    if let Some(&reg) = const_regs.get(&val) {
        reg
    } else {
        buf.broadcast_u32(V_CONST_SCRATCH, val);
        V_CONST_SCRATCH
    }
}

fn emit_vec_assoc_neon(buf: &mut Arm64Buf, op: AssocU32Op, vd: u8, lhs: u8, rhs: u8) {
    match op {
        AssocU32Op::AddWrap => buf.add_4s(vd, lhs, rhs),
        AssocU32Op::MulWrap => buf.mul_4s(vd, lhs, rhs),
        AssocU32Op::BitAnd => buf.and_16b(vd, lhs, rhs),
        AssocU32Op::BitOr => buf.orr_16b(vd, lhs, rhs),
        AssocU32Op::BitXor => buf.eor_16b(vd, lhs, rhs),
        AssocU32Op::MinU32 => buf.umin_4s(vd, lhs, rhs),
        AssocU32Op::MaxU32 => buf.umax_4s(vd, lhs, rhs),
    }
}

fn emit_scalar_assoc_arm64(buf: &mut Arm64Buf, op: AssocU32Op, wd: u8, wrhs: u8) {
    match op {
        AssocU32Op::AddWrap => buf.add_w(wd, wd, wrhs),
        AssocU32Op::MulWrap => buf.mul_w(wd, wd, wrhs),
        AssocU32Op::BitAnd => buf.and_w(wd, wd, wrhs),
        AssocU32Op::BitOr => buf.orr_w(wd, wd, wrhs),
        AssocU32Op::BitXor => buf.eor_w(wd, wd, wrhs),
        AssocU32Op::MinU32 => {
            buf.cmp_w(wd, wrhs);
            buf.csel_w(wd, wd, wrhs, COND_CC);
        }
        AssocU32Op::MaxU32 => {
            buf.cmp_w(wd, wrhs);
            buf.csel_w(wd, wd, wrhs, COND_HI);
        }
    }
}

/// Upfront checked fuel deduction `cost = N * multiplier * W_k` (I-5 + I-8).
/// Clobbers `x8`, `x9`, `x10`.
fn emit_deduct_fuel_arm64(buf: &mut Arm64Buf, multiplier: u32, wk: u32, traps: TrapLabels) {
    let per_elem = u32::try_from((multiplier as u64) * (wk as u64))
        .expect("multiplier * W_k fits in u32");
    if per_elem == 1 {
        buf.cmp_x(X20, X2);
        buf.b_cond(COND_CC, traps.trap_fuel);
        buf.sub_x(X20, X20, X2);
    } else {
        buf.mov_w_imm32(X9, per_elem);
        buf.mul_x(X8, X2, X9);
        buf.umulh_x(X10, X2, X9);
        buf.cbnz_x(X10, traps.trap_math);
        buf.cmp_x(X20, X8);
        buf.b_cond(COND_CC, traps.trap_fuel);
        buf.sub_x(X20, X20, X8);
    }
}

/// Shifts 4x `u32` lanes in `src` by `shift_vec`:
/// - `cmhi(shift_vec, v_31)` latches any lane with `s >= 32` into sticky `v31` when `checked`.
/// - Right shifts negate `shift_vec` into `v3` first because NEON `ushl` uses a signed shift byte.
pub fn emit_neon_checked_var_shift_u32(
    buf: &mut Arm64Buf,
    left: bool,
    dst: u8,
    src: u8,
    shift_vec: u8,
    v_31: u8,
    checked: bool,
) {
    if checked {
        buf.cmhi_4s(V_TMP2, shift_vec, v_31);
        buf.orr_16b(V_TRAP, V_TRAP, V_TMP2);
    }
    if left {
        buf.ushl_4s(dst, src, shift_vec);
    } else {
        buf.neg_4s(V_TMP3, shift_vec);
        buf.ushl_4s(dst, src, V_TMP3);
    }
}

/// Emits standalone AArch64 NEON machine code for `par-map-u32`:
/// - Entry: `x0 = src_ptr`, `x1 = dst_ptr`, `x2 = byte_len`, `x20 = fuel`.
pub fn emit_par_map_u32_neon(
    buf: &mut Arm64Buf,
    ops: &[MapU32Op],
    kernel_fuel_bound: u32,
    verified_no_trap: bool,
    traps: TrapLabels,
) {
    assert!(kernel_fuel_bound >= 1, "kernel_fuel_bound must be >= 1");
    let checked = !verified_no_trap;

    let l_overlap_ok = buf.new_label();
    let l_check_dist = buf.new_label();
    let l_vec_loop = buf.new_label();
    let l_tail_entry = buf.new_label();
    let l_tail_loop = buf.new_label();
    let l_done = buf.new_label();

    // 1. Alignment check (Trap 104): `byte_len % 4 == 0`.
    buf.movz_x(X8, 3, 0);
    buf.tst_x_reg(X2, X8);
    buf.b_cond(COND_NE, traps.trap_oob);

    // 2. Overflow-proof overlap check (Trap 104).
    buf.subs_x(X8, X1, X0);
    buf.b_cond(COND_EQ, l_overlap_ok);
    buf.cmp_x(X0, X1);
    buf.b_cond(COND_CC, l_check_dist);
    buf.neg_x(X8, X8);
    buf.bind(l_check_dist);
    buf.cmp_x(X8, X2);
    buf.b_cond(COND_CC, traps.trap_oob);
    buf.bind(l_overlap_ok);

    // 3. Element count `N = byte_len / 4` & upfront conserved fuel deduction (I-8).
    buf.lsr_x_imm(X2, X2, 2);
    emit_deduct_fuel_arm64(buf, 1, kernel_fuel_bound, traps);

    // 4. Short-slice bypass (`N < 4`).
    buf.cmp_x_imm12(X2, 4);
    buf.b_cond(COND_CC, l_tail_entry);

    // 5. NEON setup: zero sticky trap vector `v31` + hoist up to 15 unique constants.
    if checked {
        buf.movi_4s_zero(V_TRAP);
    }
    let mut const_regs: BTreeMap<u32, u8> = BTreeMap::new();
    for &op in ops {
        if let Some(c) = op.imm_u32() {
            if !const_regs.contains_key(&c) && const_regs.len() < MAX_HOISTED_CONSTS {
                let reg = V_CONST_BASE + (const_regs.len() as u8);
                buf.broadcast_u32(reg, c);
                const_regs.insert(c, reg);
            }
        }
    }

    // 6. Hot NEON loop (4x `u32` lanes per iteration).
    buf.bind(l_vec_loop);
    buf.ldr_q_post16(V_A, X0);
    let mut cur = V_A;

    for &op in ops {
        let next = if cur == V_A { V_B } else { V_A };
        match op {
            MapU32Op::AddConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.add_4s(next, cur, c_reg);
                if checked {
                    buf.cmhi_4s(V_TMP2, cur, next);
                    buf.orr_16b(V_TRAP, V_TRAP, V_TMP2);
                }
                cur = next;
            }
            MapU32Op::AddWrapConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.add_4s(cur, cur, c_reg);
            }
            MapU32Op::SubConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                if checked {
                    buf.cmhi_4s(V_TMP2, c_reg, cur);
                    buf.orr_16b(V_TRAP, V_TRAP, V_TMP2);
                }
                buf.sub_4s(cur, cur, c_reg);
            }
            MapU32Op::MulWrapConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.mul_4s(cur, cur, c_reg);
            }
            MapU32Op::BitAndConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.and_16b(cur, cur, c_reg);
            }
            MapU32Op::BitOrConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.orr_16b(cur, cur, c_reg);
            }
            MapU32Op::BitXorConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.eor_16b(cur, cur, c_reg);
            }
            MapU32Op::RolConst(k) => {
                let rot = k & 31;
                if rot != 0 {
                    buf.shl_4s_imm(V_TMP2, cur, rot);
                    buf.ushr_4s_imm(V_TMP3, cur, 32 - rot);
                    buf.orr_16b(cur, V_TMP2, V_TMP3);
                }
            }
            MapU32Op::ShlConst(k) => {
                if k >= 32 {
                    if checked {
                        buf.broadcast_u32(V_TMP2, u32::MAX);
                        buf.orr_16b(V_TRAP, V_TRAP, V_TMP2);
                    }
                    buf.movi_4s_zero(cur);
                } else if k != 0 {
                    buf.shl_4s_imm(cur, cur, k);
                }
            }
            MapU32Op::ShrConst(k) => {
                if k >= 32 {
                    if checked {
                        buf.broadcast_u32(V_TMP2, u32::MAX);
                        buf.orr_16b(V_TRAP, V_TRAP, V_TMP2);
                    }
                    buf.movi_4s_zero(cur);
                } else if k != 0 {
                    buf.ushr_4s_imm(cur, cur, k);
                }
            }
        }
    }

    buf.str_q_post16(cur, X1);
    buf.sub_x_imm12(X2, X2, 4);
    buf.cmp_x_imm12(X2, 4);
    buf.b_cond(COND_CS, l_vec_loop);

    // 7. Sticky trap reduction across all four 32-bit lanes.
    if checked {
        buf.umaxv_4s(V_TMP2, V_TRAP);
        buf.fmov_w_s(X8, V_TMP2);
        buf.cbnz_w(X8, traps.trap_math);
    }

    // 8. Scalar tail loop (`0..3` remaining `u32` elements).
    buf.bind(l_tail_entry);
    buf.cbz_x(X2, l_done);

    buf.bind(l_tail_loop);
    buf.ldr_w_post4(X8, X0);
    for &op in ops {
        match op {
            MapU32Op::AddConst(c) => {
                buf.mov_w_imm32(X9, c);
                if checked {
                    buf.adds_w(X8, X8, X9);
                    buf.b_cond(COND_CS, traps.trap_math);
                } else {
                    buf.add_w(X8, X8, X9);
                }
            }
            MapU32Op::AddWrapConst(c) => {
                buf.mov_w_imm32(X9, c);
                buf.add_w(X8, X8, X9);
            }
            MapU32Op::SubConst(c) => {
                buf.mov_w_imm32(X9, c);
                if checked {
                    buf.subs_w(X8, X8, X9);
                    buf.b_cond(COND_CC, traps.trap_math);
                } else {
                    buf.sub_w(X8, X8, X9);
                }
            }
            MapU32Op::MulWrapConst(c) => {
                buf.mov_w_imm32(X9, c);
                buf.mul_w(X8, X8, X9);
            }
            MapU32Op::BitAndConst(c) => {
                buf.mov_w_imm32(X9, c);
                buf.and_w(X8, X8, X9);
            }
            MapU32Op::BitOrConst(c) => {
                buf.mov_w_imm32(X9, c);
                buf.orr_w(X8, X8, X9);
            }
            MapU32Op::BitXorConst(c) => {
                buf.mov_w_imm32(X9, c);
                buf.eor_w(X8, X8, X9);
            }
            MapU32Op::RolConst(k) => {
                let rot = k & 31;
                if rot != 0 {
                    buf.ror_w_imm(X8, X8, 32 - rot);
                }
            }
            MapU32Op::ShlConst(k) => {
                if k >= 32 {
                    if checked {
                        buf.b(traps.trap_math);
                    }
                    buf.movz_w(X8, 0, 0);
                } else if k != 0 {
                    buf.lsl_w_imm(X8, X8, k);
                }
            }
            MapU32Op::ShrConst(k) => {
                if k >= 32 {
                    if checked {
                        buf.b(traps.trap_math);
                    }
                    buf.movz_w(X8, 0, 0);
                } else if k != 0 {
                    buf.lsr_w_imm(X8, X8, k);
                }
            }
        }
    }
    buf.str_w_post4(X8, X1);
    buf.sub_x_imm12(X2, X2, 1);
    buf.cbz_x(X2, l_done);
    buf.b(l_tail_loop);

    buf.bind(l_done);
}

/// Emits AArch64 NEON `par-fold-u32` for a verified `no-trap` + `associative` kernel.
/// - Entry: `x0 = src_ptr`, `x2 = byte_len`, `w3 = runtime_init`, `x20 = fuel`.
/// - Return: `w0 = reduced_u32`.
pub fn emit_par_fold_u32_neon(
    buf: &mut Arm64Buf,
    op: AssocU32Op,
    kernel_fuel_bound: u32,
    traps: TrapLabels,
) {
    assert!(kernel_fuel_bound >= 1, "kernel_fuel_bound must be >= 1");
    debug_assert!(op.is_commutative());

    let l_vec4_loop = buf.new_label();
    let l_vec1_check = buf.new_label();
    let l_vec1_loop = buf.new_label();
    let l_hreduce = buf.new_label();
    let l_tail_entry = buf.new_label();
    let l_tail_loop = buf.new_label();
    let l_done = buf.new_label();

    // 1. Alignment check (Trap 104) & stash `runtime_init` in `w15`.
    buf.movz_x(X8, 3, 0);
    buf.tst_x_reg(X2, X8);
    buf.b_cond(COND_NE, traps.trap_oob);
    buf.mov_w_w(X15, X3);

    // 2. Element count `N = byte_len / 4` & upfront fuel deduction (`N * W_k`).
    buf.lsr_x_imm(X2, X2, 2);
    emit_deduct_fuel_arm64(buf, 1, kernel_fuel_bound, traps);

    buf.cmp_x_imm12(X2, 4);
    buf.b_cond(COND_CC, l_tail_entry);

    // 3. Initialize 4 caller-saved accumulators (v16..v19) to verified identity.
    buf.broadcast_u32(16, op.identity());
    buf.orr_16b(17, 16, 16);
    buf.orr_16b(18, 16, 16);
    buf.orr_16b(19, 16, 16);

    // 4. Unrolled 16x u32 loop.
    buf.cmp_x_imm12(X2, 16);
    buf.b_cond(COND_CC, l_vec1_check);
    buf.bind(l_vec4_loop);
    buf.ldr_q_post16(0, X0);
    buf.ldr_q_post16(1, X0);
    buf.ldr_q_post16(2, X0);
    buf.ldr_q_post16(3, X0);
    emit_vec_assoc_neon(buf, op, 16, 16, 0);
    emit_vec_assoc_neon(buf, op, 17, 17, 1);
    emit_vec_assoc_neon(buf, op, 18, 18, 2);
    emit_vec_assoc_neon(buf, op, 19, 19, 3);
    buf.sub_x_imm12(X2, X2, 16);
    buf.cmp_x_imm12(X2, 16);
    buf.b_cond(COND_CS, l_vec4_loop);

    // 5. Remaining full vectors (0..3 vectors of 4x u32).
    buf.bind(l_vec1_check);
    buf.cmp_x_imm12(X2, 4);
    buf.b_cond(COND_CC, l_hreduce);
    buf.bind(l_vec1_loop);
    buf.ldr_q_post16(0, X0);
    emit_vec_assoc_neon(buf, op, 16, 16, 0);
    buf.sub_x_imm12(X2, X2, 4);
    buf.cmp_x_imm12(X2, 4);
    buf.b_cond(COND_CS, l_vec1_loop);

    // 6. Collapse accumulators & horizontally reduce v16 into w8.
    buf.bind(l_hreduce);
    emit_vec_assoc_neon(buf, op, 16, 16, 17);
    emit_vec_assoc_neon(buf, op, 18, 18, 19);
    emit_vec_assoc_neon(buf, op, 16, 16, 18);

    match op {
        AssocU32Op::AddWrap => {
            buf.addv_4s(2, 16);
            buf.fmov_w_s(X8, 2);
        }
        AssocU32Op::MinU32 => {
            buf.uminv_4s(2, 16);
            buf.fmov_w_s(X8, 2);
        }
        AssocU32Op::MaxU32 => {
            buf.umaxv_4s(2, 16);
            buf.fmov_w_s(X8, 2);
        }
        _ => {
            buf.ext_16b(1, 16, 16, 8);
            emit_vec_assoc_neon(buf, op, 16, 16, 1);
            buf.ext_16b(1, 16, 16, 4);
            emit_vec_assoc_neon(buf, op, 16, 16, 1);
            buf.fmov_w_s(X8, 16);
        }
    }
    emit_scalar_assoc_arm64(buf, op, X15, X8);

    // 7. Scalar tail (0..3 remaining elements).
    buf.bind(l_tail_entry);
    buf.cbz_x(X2, l_done);
    buf.bind(l_tail_loop);
    buf.ldr_w_post4(X8, X0);
    emit_scalar_assoc_arm64(buf, op, X15, X8);
    buf.sub_x_imm12(X2, X2, 1);
    buf.cbnz_x(X2, l_tail_loop);

    buf.bind(l_done);
    buf.mov_w_w(X0, X15);
}

/// Emits tiled hybrid NEON + Blelloch exclusive `par-scan-u32`.
/// - Entry: `x0 = src_ptr`, `x1 = dst_ptr`, `x2 = byte_len`, `w3 = runtime_init`, `x20 = fuel`.
/// - Return: `w0 = full_reduction_total`.
pub fn emit_par_scan_u32_neon(
    buf: &mut Arm64Buf,
    op: AssocU32Op,
    kernel_fuel_bound: u32,
    traps: TrapLabels,
) {
    assert!(kernel_fuel_bound >= 1, "kernel_fuel_bound must be >= 1");
    let id = op.identity();

    let l_overlap_ok = buf.new_label();
    let l_check_dist = buf.new_label();
    let l_tile_loop = buf.new_label();
    let l_s1_loop = buf.new_label();
    let l_s1_pad = buf.new_label();
    let l_s1_pad_done = buf.new_label();
    let l_up_outer = buf.new_label();
    let l_up_inner = buf.new_label();
    let l_up_next_d = buf.new_label();
    let l_up_done = buf.new_label();
    let l_down_outer = buf.new_label();
    let l_down_inner = buf.new_label();
    let l_down_next_d = buf.new_label();
    let l_down_done = buf.new_label();
    let l_s3_loop = buf.new_label();
    let l_tail_entry = buf.new_label();
    let l_tail_loop = buf.new_label();
    let l_done = buf.new_label();

    // 1. Alignment & overflow-proof overlap check (Trap 104).
    buf.movz_x(X8, 3, 0);
    buf.tst_x_reg(X2, X8);
    buf.b_cond(COND_NE, traps.trap_oob);
    buf.subs_x(X8, X1, X0);
    buf.b_cond(COND_EQ, l_overlap_ok);
    buf.cmp_x(X0, X1);
    buf.b_cond(COND_CC, l_check_dist);
    buf.neg_x(X8, X8);
    buf.bind(l_check_dist);
    buf.cmp_x(X8, X2);
    buf.b_cond(COND_CC, traps.trap_oob);
    buf.bind(l_overlap_ok);

    // 2. Stash `runtime_init` (`carry`) in `w15`, deduct `2 * N * W_k` fuel (I-5 + I-8).
    buf.mov_w_w(X15, X3);
    buf.lsr_x_imm(X2, X2, 2);
    emit_deduct_fuel_arm64(buf, 2, kernel_fuel_bound, traps);

    buf.cmp_x_imm12(X2, 4);
    buf.b_cond(COND_CC, l_tail_entry);

    // 3. Allocate 256-byte `sums[64]` stack frame & broadcast `identity` into v16.
    buf.sub_x_imm12(SP, SP, SCAN_FRAME_NEON);
    buf.broadcast_u32(16, id);

    buf.bind(l_tile_loop);
    buf.lsr_x_imm(X4, X2, 2);
    buf.movz_x(X8, SCAN_TILE_VECS_NEON as u16, 0);
    buf.cmp_x(X4, X8);
    buf.csel_x(X4, X4, X8, COND_CC);

    // Step 1: Intra-vector left-to-right exclusive scan into `dst`; sums -> [sp + v*4].
    buf.mov_x_x(X14, X1);
    buf.movz_x(X5, 0, 0);
    buf.bind(l_s1_loop);
    buf.ldr_q_post16(0, X0);
    buf.ext_16b(1, 16, 0, 12);
    emit_vec_assoc_neon(buf, op, 0, 1, 0);
    buf.ext_16b(1, 16, 0, 8);
    emit_vec_assoc_neon(buf, op, 0, 1, 0);
    buf.umov_w_s3(X8, 0);
    buf.str_w_sp_idx4(X8, X5);
    buf.ext_16b(1, 16, 0, 12);
    buf.str_q_post16(1, X14);
    buf.add_x_imm12(X5, X5, 1);
    buf.cmp_x(X5, X4);
    buf.b_cond(COND_CC, l_s1_loop);

    // Pad unused `sums[x4..64]` slots with verified identity.
    buf.mov_w_imm32(X8, id);
    buf.bind(l_s1_pad);
    buf.cmp_x_imm12(X5, SCAN_TILE_VECS_NEON as u16);
    buf.b_cond(COND_EQ, l_s1_pad_done);
    buf.str_w_sp_idx4(X8, X5);
    buf.add_x_imm12(X5, X5, 1);
    buf.b(l_s1_pad);
    buf.bind(l_s1_pad_done);

    // Step 2a: Blelloch up-sweep on `sums[0..64]`.
    buf.movz_x(X6, 1, 0);
    buf.movz_x(X5, (SCAN_TILE_VECS_NEON / 2) as u16, 0);
    buf.bind(l_up_outer);
    buf.cbz_x(X5, l_up_done);
    buf.movz_x(X7, 0, 0);
    buf.bind(l_up_inner);
    buf.cmp_x(X7, X5);
    buf.b_cond(COND_EQ, l_up_next_d);
    buf.lsl_x_imm(X8, X7, 1);
    buf.add_x_imm12(X8, X8, 1);
    buf.mul_x(X8, X8, X6);
    buf.sub_x_imm12(X8, X8, 1);
    buf.add_x(X9, X8, X6);
    buf.ldr_w_sp_idx4(X10, X8);
    buf.ldr_w_sp_idx4(X11, X9);
    emit_scalar_assoc_arm64(buf, op, X10, X11);
    buf.str_w_sp_idx4(X10, X9);
    buf.add_x_imm12(X7, X7, 1);
    buf.b(l_up_inner);
    buf.bind(l_up_next_d);
    buf.lsl_x_imm(X6, X6, 1);
    buf.lsr_x_imm(X5, X5, 1);
    buf.b(l_up_outer);
    buf.bind(l_up_done);

    buf.ldr_w_sp_uimm(X13, ((SCAN_TILE_VECS_NEON - 1) * 4) as u32);
    buf.mov_w_imm32(X8, id);
    buf.str_w_sp_uimm(X8, ((SCAN_TILE_VECS_NEON - 1) * 4) as u32);

    // Step 2b: Blelloch down-sweep (`sums[bi] = op(old_bi, tmp)`).
    buf.movz_x(X6, SCAN_TILE_VECS_NEON as u16, 0);
    buf.movz_x(X5, 1, 0);
    buf.bind(l_down_outer);
    buf.cmp_x_imm12(X5, SCAN_TILE_VECS_NEON as u16);
    buf.b_cond(COND_EQ, l_down_done);
    buf.lsr_x_imm(X6, X6, 1);
    buf.movz_x(X7, 0, 0);
    buf.bind(l_down_inner);
    buf.cmp_x(X7, X5);
    buf.b_cond(COND_EQ, l_down_next_d);
    buf.lsl_x_imm(X8, X7, 1);
    buf.add_x_imm12(X8, X8, 1);
    buf.mul_x(X8, X8, X6);
    buf.sub_x_imm12(X8, X8, 1);
    buf.add_x(X9, X8, X6);
    buf.ldr_w_sp_idx4(X10, X8);
    buf.ldr_w_sp_idx4(X11, X9);
    buf.str_w_sp_idx4(X11, X8);
    emit_scalar_assoc_arm64(buf, op, X11, X10);
    buf.str_w_sp_idx4(X11, X9);
    buf.add_x_imm12(X7, X7, 1);
    buf.b(l_down_inner);
    buf.bind(l_down_next_d);
    buf.lsl_x_imm(X5, X5, 1);
    buf.b(l_down_outer);
    buf.bind(l_down_done);

    // Step 3: Apply `op(carry, sums[v_idx])` left-to-right across tile's `dst` vectors.
    buf.mov_x_x(X14, X1);
    buf.movz_x(X5, 0, 0);
    buf.bind(l_s3_loop);
    buf.mov_w_w(X8, X15);
    buf.ldr_w_sp_idx4(X9, X5);
    emit_scalar_assoc_arm64(buf, op, X8, X9);
    buf.dup_4s_w(1, X8);
    buf.ldr_q_post16(0, X14);
    emit_vec_assoc_neon(buf, op, 0, 1, 0);
    buf.str_q_post16(0, X1);
    buf.add_x_imm12(X5, X5, 1);
    buf.cmp_x(X5, X4);
    buf.b_cond(COND_CC, l_s3_loop);

    emit_scalar_assoc_arm64(buf, op, X15, X13);
    buf.lsl_x_imm(X4, X4, 2);
    buf.sub_x(X2, X2, X4);
    buf.cmp_x_imm12(X2, 4);
    buf.b_cond(COND_CS, l_tile_loop);

    buf.add_x_imm12(SP, SP, SCAN_FRAME_NEON);

    // Step 4: Scalar tail (0..3 remaining elements).
    buf.bind(l_tail_entry);
    buf.cbz_x(X2, l_done);
    buf.bind(l_tail_loop);
    buf.ldr_w_post4(X8, X0);
    buf.str_w_post4(X15, X1);
    emit_scalar_assoc_arm64(buf, op, X15, X8);
    buf.sub_x_imm12(X2, X2, 1);
    buf.cbnz_x(X2, l_tail_loop);

    buf.bind(l_done);
    buf.mov_w_w(X0, X15);
}

// ---------------------------------------------------------------------------
// Zero-Dependency Unit Tests (Word-Level Encodings & Patch Verification)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn words(buf: &Arm64Buf) -> Vec<u32> {
        buf.bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|&c| u32::from_le_bytes(c))
            .collect()
    }

    #[test]
    fn test_exact_aarch64_neon_instruction_words() {
        let mut b = Arm64Buf::new();
        b.ldr_q_post16(0, X0);
        b.str_q_post16(0, X0);
        b.add_4s(0, 0, 1);
        b.sub_4s(0, 0, 1);
        b.mul_4s(0, 0, 1);
        b.and_16b(0, 1, 2);
        b.orr_16b(0, 1, 2);
        b.eor_16b(0, 1, 2);
        b.cmhi_4s(2, 0, 1);
        b.shl_4s_imm(2, 0, 13);
        b.ushr_4s_imm(3, 0, 19);
        b.ushl_4s(0, 0, 1);
        b.neg_4s(3, 1);
        b.umaxv_4s(2, 31);
        b.fmov_w_s(X8, 2);
        b.dup_4s_w(16, X8);
        b.movi_4s_zero(31);
        b.umulh_x(X10, X2, X9);
        b.ror_w_imm(X8, X8, 19);

        assert_eq!(
            words(&b),
            vec![
                0x3CC1_0400, // ldr q0, [x0], #16
                0x3C81_0400, // str q0, [x0], #16
                0x4EA1_8400, // add v0.4s, v0.4s, v1.4s
                0x6EA1_8400, // sub v0.4s, v0.4s, v1.4s
                0x4EA1_9C00, // mul v0.4s, v0.4s, v1.4s
                0x4E22_1C20, // and v0.16b, v1.16b, v2.16b
                0x4EA2_1C20, // orr v0.16b, v1.16b, v2.16b
                0x6E22_1C20, // eor v0.16b, v1.16b, v2.16b
                0x6EA1_3402, // cmhi v2.4s, v0.4s, v1.4s
                0x4F2D_5402, // shl v2.4s, v0.4s, #13
                0x6F2D_0403, // ushr v3.4s, v0.4s, #19
                0x6EA1_4400, // ushl v0.4s, v0.4s, v1.4s
                0x6EA0_B823, // neg v3.4s, v1.4s
                0x6EB0_ABE2, // umaxv s2, v31.4s
                0x1E26_0048, // fmov w8, s2
                0x4E04_0D10, // dup v16.4s, w8
                0x4F00_041F, // movi v31.4s, #0
                0x9BC9_7C4A, // umulh x10, x2, x9
                0x1388_4D08, // extr w8, w8, w8, #19
            ]
        );
    }

    #[test]
    fn test_checked_vs_verified_no_trap_elision_and_wk_umulh() {
        let emit = |wk: u32, verified: bool| {
            let mut buf = Arm64Buf::new();
            let traps = TrapLabels {
                trap_math: buf.new_label(),
                trap_fuel: buf.new_label(),
                trap_oob: buf.new_label(),
            };
            let ops = [
                MapU32Op::AddConst(1),
                MapU32Op::SubConst(1),
                MapU32Op::RolConst(13),
                MapU32Op::BitXorConst(0x9E37_79B9),
            ];
            emit_par_map_u32_neon(&mut buf, &ops, wk, verified, traps);
            buf.bind(traps.trap_math);
            buf.bind(traps.trap_fuel);
            buf.bind(traps.trap_oob);
            buf.finish_fixups().unwrap();
            words(&buf)
        };

        let checked = emit(1, false);
        let fast = emit(1, true);
        let mul_wk = emit(5, true);

        assert!(checked.contains(&0x4F00_041F));
        assert!(checked.iter().any(|&w| (w & 0xFFE0_FC00) == 0x6EA0_3400));
        assert!(checked.contains(&0x6EB0_ABE2));
        assert!(checked.contains(&0x1E26_0048));

        assert!(!fast.contains(&0x4F00_041F));
        assert!(!fast.iter().any(|&w| (w & 0xFFE0_FC00) == 0x6EA0_3400));
        assert!(!fast.contains(&0x6EB0_ABE2));
        assert!(fast.len() < checked.len());

        assert!(!fast.contains(&0x9BC9_7C4A));
        assert!(mul_wk.contains(&0x9BC9_7C4A));
    }

    #[test]
    fn test_var_shift_right_negates_shift_and_latches_cmhi() {
        let mut buf = Arm64Buf::new();
        emit_neon_checked_var_shift_u32(&mut buf, false, V_A, V_A, V_B, 17, true);
        assert_eq!(
            words(&buf),
            vec![
                0x6EB1_3422, // cmhi v2.4s, v1.4s, v17.4s
                0x4EA2_1FFF, // orr v31.16b, v31.16b, v2.16b
                0x6EA0_B823, // neg v3.4s, v1.4s
                0x6EA3_4400, // ushl v0.4s, v0.4s, v3.4s
            ]
        );
    }

    #[test]
    fn test_neon_fold_scan_words_and_fixups() {
        let mut b = Arm64Buf::new();
        b.umin_4s(0, 1, 2);
        b.umax_4s(0, 1, 2);
        b.ext_16b(1, 16, 0, 12);
        b.addv_4s(2, 16);
        b.uminv_4s(2, 16);
        b.umov_w_s3(X8, 0);
        b.csel_w(X8, X8, X9, COND_CC);
        b.ldr_w_sp_idx4(X12, X11);
        b.str_w_sp_idx4(X12, X11);
        assert_eq!(
            words(&b),
            vec![
                0x6EA2_6C20, // umin v0.4s, v1.4s, v2.4s
                0x6EA2_6420, // umax v0.4s, v1.4s, v2.4s
                0x6E00_6201, // ext v1.16b, v16.16b, v0.16b, #12
                0x4EB1_BA02, // addv s2, v16.4s
                0x6EB1_AA02, // uminv s2, v16.4s
                0x0E1C_3C08, // umov w8, v0.s[3]
                0x1A89_3108, // csel w8, w8, w9, lo
                0xB86B_7BEC, // ldr w12, [sp, x11, lsl #2]
                0xB82B_7BEC, // str w12, [sp, x11, lsl #2]
            ]
        );

        for op in [
            AssocU32Op::AddWrap,
            AssocU32Op::MulWrap,
            AssocU32Op::BitAnd,
            AssocU32Op::BitOr,
            AssocU32Op::BitXor,
            AssocU32Op::MinU32,
            AssocU32Op::MaxU32,
        ] {
            let mut fold_buf = Arm64Buf::new();
            let traps = TrapLabels {
                trap_math: fold_buf.new_label(),
                trap_fuel: fold_buf.new_label(),
                trap_oob: fold_buf.new_label(),
            };
            emit_par_fold_u32_neon(&mut fold_buf, op, 2, traps);
            fold_buf.bind(traps.trap_math);
            fold_buf.bind(traps.trap_fuel);
            fold_buf.bind(traps.trap_oob);
            fold_buf.finish_fixups().unwrap();

            let mut scan_buf = Arm64Buf::new();
            let traps = TrapLabels {
                trap_math: scan_buf.new_label(),
                trap_fuel: scan_buf.new_label(),
                trap_oob: scan_buf.new_label(),
            };
            emit_par_scan_u32_neon(&mut scan_buf, op, 1, traps);
            scan_buf.bind(traps.trap_math);
            scan_buf.bind(traps.trap_fuel);
            scan_buf.bind(traps.trap_oob);
            scan_buf.finish_fixups().unwrap();
        }
    }

    #[test]
    fn test_gear2_madd_msub_bitfield_and_bitwise64_exact_words() {
        let mut b = Arm64Buf::new();

        b.madd_x(X0, X1, X2, X3);
        b.msub_x(X4, X5, X6, X7);
        b.madd_w(X8, X9, X10, X11);
        b.msub_w(X8, X9, X10, X11);
        b.ubfx_x(X0, X1, 12, 8).unwrap();
        b.ubfiz_x(X0, X1, 8, 8).unwrap();
        b.bfi_x(X0, X1, 8, 8).unwrap();
        b.bfi_w(X2, X3, 4, 12).unwrap();
        b.bfxil_x(X0, X1, 12, 8).unwrap();
        b.bfxil_w(X4, X5, 8, 8).unwrap();
        b.bfi_x(X0, X1, 0, 8).unwrap();
        b.and_x(X0, X1, X2);
        b.orr_x(X3, X4, X5);
        b.eor_x(X6, X7, X8);

        assert_eq!(
            words(&b),
            vec![
                0x9B02_0C20, // madd  x0, x1, x2, x3
                0x9B06_9CA4, // msub  x4, x5, x6, x7
                0x1B0A_2D28, // madd  w8, w9, w10, w11
                0x1B0A_AD28, // msub  w8, w9, w10, w11
                0xD34C_4C20, // ubfx  x0, x1, #12, #8
                0xD378_1C20, // ubfiz x0, x1, #8, #8
                0xB378_1C20, // bfi   x0, x1, #8, #8
                0x331C_2C62, // bfi   w2, w3, #4, #12
                0xB34C_4C20, // bfxil x0, x1, #12, #8
                0x3308_3CA4, // bfxil w4, w5, #8, #8
                0xB340_1C20, // bfi   x0, x1, #0, #8
                0x8A02_0020, // and   x0, x1, x2
                0xAA05_0083, // orr   x3, x4, x5
                0xCA08_00E6, // eor   x6, x7, x8
            ]
        );

        assert!(b.ubfx_w(X0, X1, 28, 5).is_err());
        assert!(b.bfi_x(X0, X1, 60, 5).is_err());
        assert!(b.ubfiz_x(X0, X1, 0, 0).is_err());
    }
}
