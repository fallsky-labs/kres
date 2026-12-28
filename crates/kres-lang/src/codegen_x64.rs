//! Zero-dependency x86-64 / AVX2 / BMI2 machine-code emitter for Kres
//! `par-map-u32`, `par-fold-u32`, `par-scan-u32`, `.bss` boot layout,
//! Win64 ABI wrappers, and Gear-2 `LEA` / `RORX` / `SHLX` / `SHRX` fusion.

use std::collections::BTreeMap;

pub use crate::par_ir::{AssocU32Op, MapU32Op};

// --- GPR encoding indices ---
pub const RAX: u8 = 0;
pub const RCX: u8 = 1;
pub const RDX: u8 = 2;
pub const RBX: u8 = 3;
pub const RSP: u8 = 4;
pub const RBP: u8 = 5;
pub const RSI: u8 = 6;
pub const RDI: u8 = 7;
pub const R8: u8 = 8;
pub const R9: u8 = 9;
pub const R10: u8 = 10;
pub const R11: u8 = 11;
/// Global fuel register (I-8).
pub const R12: u8 = 12;
/// Arena bump pointer (I-6).
pub const R13: u8 = 13;
/// Arena ceiling (I-6).
pub const R14: u8 = 14;
pub const R15: u8 = 15;

// --- VEX3 prefix fields ---
const MAP_0F: u8 = 1;
const MAP_0F38: u8 = 2;
const MAP_0F3A: u8 = 3;
const PP_66: u8 = 1;
const PP_F3: u8 = 2;
const PP_F2: u8 = 3;

// --- YMM register assignments ---
const YMM_A: u8 = 0;
const YMM_B: u8 = 1;
const YMM_TMP2: u8 = 2;
const YMM_TMP3: u8 = 3;
const YMM_CONST_SCRATCH: u8 = 4;
const YMM_CONST_BASE: u8 = 5; // ymm5..=ymm12 (8 hoisted constants)
const MAX_HOISTED_CONSTS: usize = 8;
const YMM_ONES: u8 = 14;
const YMM_TRAP: u8 = 15;

// --- Scan tile scratch layout (16-byte aligned) ---
const SCAN_TILE_VECS_AVX2: usize = 32; // 32 * 8 = 256 u32 elems / tile
// [rsp +   0..128]: sums[32] (u32 each)
// [rsp + 128..136]: saved rdi (u64) during Step 2
// [rsp + 136..144]: saved rsi (u64) during Step 2
// [rsp + 144..152]: saved rcx (u64) during Step 2
// [rsp + 152..156]: tile_total (u32)
const SCAN_FRAME_AVX2: u32 = 160;

// --- CPUID / XCR0 feature bits ---
const CPUID_LEAF1_OSXSAVE_AVX: u32 = (1 << 27) | (1 << 28); // 0x1800_0000
const XCR0_XMM_YMM: u32 = (1 << 1) | (1 << 2); // 0x06
const CPUID_LEAF7_AVX2: u32 = 1 << 5; // 0x0020
const CPUID_LEAF7_BMI2: u32 = 1 << 8; // 0x0100

// --- Page-aligned `.bss` layout constants ---
pub const PAGE_SIZE: u64 = 0x1000;
/// Offset 0x0000: `avx2_flag` (1 B) + `bmi2_flag` (1 B) + 4094 B pad.
pub const BOOT_META_BYTES: u64 = PAGE_SIZE;
/// Offset 0x1000..0x9000 (32 KiB).
pub const VAR_TABLE_BYTES: u64 = 4096 * 8;
pub const MIN_ARENA_BYTES: u64 = 64 * 1024;
pub const MAX_ELF64_ARENA_BYTES: u64 = 4096 * 1024 * 1024;
/// Microsoft PE Format spec caps PE32+ `SizeOfImage` below 2 GiB.
pub const WIN64_MAX_IMAGE_SIZE: u64 = 0x8000_0000;

// --- Win64 nonvolatile XMM masks ---
/// Selects all Microsoft x64 nonvolatile XMM registers (`XMM6..=XMM15`).
pub const XMM_MASK_WIN64_ALL: u16 = 0xFFC0;
/// `par-fold-u32` AVX2 clobbers `ymm6..=ymm9`.
pub const XMM_MASK_PAR_FOLD_U32: u16 = 0x03C0;
/// `par-scan-u32` AVX2 clobbers `ymm13` only (among nonvolatile XMMs).
pub const XMM_MASK_PAR_SCAN_U32: u16 = 0x2000;

// ---------------------------------------------------------------------------
// Minimal Code Buffer, Label Patcher & Two-Pass RIP-Relative `.bss` Fixups
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Label(pub usize);

#[derive(Clone, Copy, Debug)]
struct Rel32Fixup {
    disp_offset: usize,
    target: Label,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BssTarget {
    Avx2Flag,
    VarTable,
    ArenaBase,
}

#[derive(Clone, Copy, Debug)]
pub struct RipRelBssFixup {
    /// Byte offset of the 4-byte `disp32` inside `X64Buf::bytes`.
    pub disp_offset: usize,
    pub target: BssTarget,
}

#[derive(Default)]
pub struct X64Buf {
    pub bytes: Vec<u8>,
    labels: Vec<Option<usize>>,
    fixups: Vec<Rel32Fixup>,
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

impl X64Buf {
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

    pub fn finish_fixups(&mut self) -> Result<(), &'static str> {
        for f in self.fixups.drain(..) {
            let target_off = self.labels[f.target.0].ok_or("unbound x64 label")?;
            let next_ip = f.disp_offset + 4;
            let rel = (target_off as i64) - (next_ip as i64);
            let rel32 = i32::try_from(rel).map_err(|_| "rel32 jump out of range")?;
            self.bytes[f.disp_offset..f.disp_offset + 4].copy_from_slice(&rel32.to_le_bytes());
        }
        Ok(())
    }

    /// Resolves all queued RIP-relative `.bss` fixups once `text_va`/`bss_va`
    /// (or `text_rva`/`bss_rva` on Win64) are finalized.
    pub fn apply_bss_fixups(
        &mut self,
        fixups: &[RipRelBssFixup],
        text_va: u64,
        bss_va: u64,
        layout: &BssLayout,
    ) -> Result<(), &'static str> {
        for f in fixups {
            let off = match f.target {
                BssTarget::Avx2Flag => layout.avx2_flag_off,
                BssTarget::VarTable => layout.var_table_off,
                BssTarget::ArenaBase => layout.arena_off,
            };
            let target_va = bss_va.checked_add(off).ok_or("bss target VA overflow")?;
            let next_ip = text_va
                .checked_add(f.disp_offset as u64)
                .and_then(|v| v.checked_add(4))
                .ok_or("next_ip overflow")?;
            let disp = (target_va as i128) - (next_ip as i128);
            let disp32 = i32::try_from(disp).map_err(|_| "bss RIP-relative disp32 out of range")?;
            self.bytes[f.disp_offset..f.disp_offset + 4].copy_from_slice(&disp32.to_le_bytes());
        }
        Ok(())
    }

    #[inline]
    fn push(&mut self, b: u8) {
        self.bytes.push(b);
    }

    #[inline]
    fn push_u32(&mut self, v: u32) {
        self.bytes.extend_from_slice(&v.to_le_bytes());
    }

    #[inline]
    fn modrm_rr(reg: u8, rm: u8) -> u8 {
        0xC0 | ((reg & 7) << 3) | (rm & 7)
    }

    /// Encodes `[base_gpr]` including SIB for `rsp`/`r12` and `disp8=0` for `rbp`/`r13`.
    fn emit_modrm_mem0(&mut self, reg: u8, base_gpr: u8) {
        let r = (reg & 7) << 3;
        match base_gpr & 7 {
            4 => {
                self.push(r | 4);
                self.push(0x24);
            }
            5 => {
                self.push(0x40 | r | 5);
                self.push(0x00);
            }
            low => self.push(r | low),
        }
    }

    fn emit_modrm_disp8(&mut self, reg: u8, base_gpr: u8, disp8: i8) {
        let r = (reg & 7) << 3;
        if (base_gpr & 7) == 4 {
            self.push(0x44 | r);
            self.push(0x24);
        } else {
            self.push(0x40 | r | (base_gpr & 7));
        }
        self.push(disp8 as u8);
    }

    /// Emits ModRM + SIB (+ optional disp8/disp32) for `[rsp + disp]`.
    fn emit_modrm_rsp_disp(&mut self, reg: u8, disp: u32) {
        let r = (reg & 7) << 3;
        if disp == 0 {
            self.push(r | 4);
            self.push(0x24);
        } else if disp <= 127 {
            self.push(0x44 | r);
            self.push(0x24);
            self.push(disp as u8);
        } else {
            self.push(0x84 | r);
            self.push(0x24);
            self.push_u32(disp);
        }
    }

    /// Emits ModRM (+ optional disp8/disp32) for `[rbx + disp]`.
    fn emit_modrm_rbx_disp(&mut self, reg: u8, disp: u32) {
        let r = (reg & 7) << 3;
        if disp == 0 {
            self.push(r | RBX);
        } else if disp <= 127 {
            self.push(0x40 | r | RBX);
            self.push(disp as u8);
        } else {
            self.push(0x80 | r | RBX);
            self.push_u32(disp);
        }
    }

    fn emit_rex(&mut self, w: u8, reg: u8, rm: u8) {
        let rex = 0x40 | ((w & 1) << 3) | (((reg >> 3) & 1) << 2) | ((rm >> 3) & 1);
        if rex != 0x40 {
            self.push(rex);
        }
    }

    fn emit_rex_sib(&mut self, w: u8, reg: u8, index: u8, base: u8) {
        let rex = 0x40
            | ((w & 1) << 3)
            | (((reg >> 3) & 1) << 2)
            | (((index >> 3) & 1) << 1)
            | ((base >> 3) & 1);
        if rex != 0x40 {
            self.push(rex);
        }
    }

    // --- 3-byte VEX prefix & AVX2 instructions ---

    /// Emits 3-byte VEX (`0xC4`). Pass logical `vvvv` (`0..=15`) when used, or `0`
    /// when `VEX.vvvv` is reserved (`~0 & 0xF == 0b1111`).
    #[allow(clippy::too_many_arguments)]
    fn emit_vex3(&mut self, map: u8, w: u8, vvvv: u8, l: u8, pp: u8, reg: u8, rm: u8, index: u8) {
        let r_inv = ((reg >> 3) & 1) ^ 1;
        let x_inv = ((index >> 3) & 1) ^ 1;
        let b_inv = ((rm >> 3) & 1) ^ 1;
        let byte1 = (r_inv << 7) | (x_inv << 6) | (b_inv << 5) | (map & 0x1F);
        let vvvv_inv = (!vvvv) & 0x0F;
        let byte2 = ((w & 1) << 7) | (vvvv_inv << 3) | ((l & 1) << 2) | (pp & 0x03);
        self.push(0xC4);
        self.push(byte1);
        self.push(byte2);
    }

    /// `vmovdqu ymm_dst, [base_gpr]` (`VEX.256.F3.0F.WIG 6F /r`).
    pub fn vmovdqu_load(&mut self, dst_ymm: u8, base_gpr: u8) {
        self.emit_vex3(MAP_0F, 0, 0, 1, PP_F3, dst_ymm, base_gpr, 0);
        self.push(0x6F);
        self.emit_modrm_mem0(dst_ymm, base_gpr);
    }

    /// `vmovdqu ymm_dst, [base + disp8]` (`disp8` in `-128..=127`).
    pub fn vmovdqu_load_disp8(&mut self, dst_ymm: u8, base_gpr: u8, disp8: i8) {
        self.emit_vex3(MAP_0F, 0, 0, 1, PP_F3, dst_ymm, base_gpr, 0);
        self.push(0x6F);
        self.emit_modrm_disp8(dst_ymm, base_gpr, disp8);
    }

    /// `vmovdqu [base_gpr], ymm_src` (`VEX.256.F3.0F.WIG 7F /r`).
    pub fn vmovdqu_store(&mut self, base_gpr: u8, src_ymm: u8) {
        self.emit_vex3(MAP_0F, 0, 0, 1, PP_F3, src_ymm, base_gpr, 0);
        self.push(0x7F);
        self.emit_modrm_mem0(src_ymm, base_gpr);
    }

    /// `vmovd xmm_dst, r32_src` (`VEX.128.66.0F.W0 6E /r`).
    pub fn vmovd_xmm_r32(&mut self, dst_xmm: u8, src_gpr: u8) {
        self.emit_vex3(MAP_0F, 0, 0, 0, PP_66, dst_xmm, src_gpr, 0);
        self.push(0x6E);
        self.push(Self::modrm_rr(dst_xmm, src_gpr));
    }

    /// `vpbroadcastd ymm_dst, xmm_src` (`VEX.256.66.0F38.W0 58 /r`).
    pub fn vpbroadcastd_ymm_xmm(&mut self, dst_ymm: u8, src_xmm: u8) {
        self.emit_vex3(MAP_0F38, 0, 0, 1, PP_66, dst_ymm, src_xmm, 0);
        self.push(0x58);
        self.push(Self::modrm_rr(dst_ymm, src_xmm));
    }

    pub fn broadcast_u32(&mut self, dst_ymm: u8, val: u32) {
        self.mov_r32_imm32(RAX, val);
        self.vmovd_xmm_r32(dst_ymm, RAX);
        self.vpbroadcastd_ymm_xmm(dst_ymm, dst_ymm);
    }

    fn vex_rr_0f(&mut self, op: u8, dst: u8, a: u8, b: u8) {
        self.emit_vex3(MAP_0F, 0, a, 1, PP_66, dst, b, 0);
        self.push(op);
        self.push(Self::modrm_rr(dst, b));
    }

    fn vex_rr_0f38(&mut self, op: u8, dst: u8, a: u8, b: u8) {
        self.emit_vex3(MAP_0F38, 0, a, 1, PP_66, dst, b, 0);
        self.push(op);
        self.push(Self::modrm_rr(dst, b));
    }

    pub fn vpaddd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f(0xFE, dst, a, b);
    }
    pub fn vpsubd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f(0xFA, dst, a, b);
    }
    pub fn vpand(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f(0xDB, dst, a, b);
    }
    pub fn vpor(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f(0xEB, dst, a, b);
    }
    pub fn vpxor(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f(0xEF, dst, a, b);
    }
    /// `dst = (~a) & b`.
    pub fn vpandn(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f(0xDF, dst, a, b);
    }
    pub fn vpcmpeqd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f(0x76, dst, a, b);
    }
    pub fn vpminud(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f38(0x3B, dst, a, b);
    }
    pub fn vpmaxud(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f38(0x3F, dst, a, b);
    }
    pub fn vpmulld(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f38(0x40, dst, a, b);
    }
    /// `dst[lane] = (b[lane] < 32) ? (a[lane] << b[lane]) : 0`.
    pub fn vpsllvd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f38(0x47, dst, a, b);
    }
    /// `dst[lane] = (b[lane] < 32) ? (a[lane] >> b[lane]) : 0`.
    pub fn vpsrlvd(&mut self, dst: u8, a: u8, b: u8) {
        self.vex_rr_0f38(0x45, dst, a, b);
    }

    /// Op/En D: `VEX.vvvv` encodes `dst`, `ModRM.r/m` encodes `src`.
    pub fn vpslld_imm(&mut self, dst: u8, src: u8, imm8: u8) {
        self.emit_vex3(MAP_0F, 0, dst, 1, PP_66, 0, src, 0);
        self.push(0x72);
        self.push(Self::modrm_rr(6, src));
        self.push(imm8);
    }

    /// Op/En D: `VEX.vvvv` encodes `dst`, `ModRM.r/m` encodes `src`.
    pub fn vpsrld_imm(&mut self, dst: u8, src: u8, imm8: u8) {
        self.emit_vex3(MAP_0F, 0, dst, 1, PP_66, 0, src, 0);
        self.push(0x72);
        self.push(Self::modrm_rr(2, src));
        self.push(imm8);
    }

    /// `vperm2i128 ymm_dst, ymm_a, ymm_b, imm8` (`VEX.256.66.0F3A.W0 46 /r ib`).
    pub fn vperm2i128(&mut self, dst: u8, a: u8, b: u8, imm8: u8) {
        self.emit_vex3(MAP_0F3A, 0, a, 1, PP_66, dst, b, 0);
        self.push(0x46);
        self.push(Self::modrm_rr(dst, b));
        self.push(imm8);
    }

    /// `vpalignr ymm_dst, ymm_hi, ymm_lo, imm8` (`VEX.256.66.0F3A.WIG 0F /r ib`).
    pub fn vpalignr(&mut self, dst: u8, hi: u8, lo: u8, imm8: u8) {
        self.emit_vex3(MAP_0F3A, 0, hi, 1, PP_66, dst, lo, 0);
        self.push(0x0F);
        self.push(Self::modrm_rr(dst, lo));
        self.push(imm8);
    }

    /// `vpshufd ymm_dst, ymm_src, imm8` (`VEX.256.66.0F.WIG 70 /r ib`).
    pub fn vpshufd(&mut self, dst: u8, src: u8, imm8: u8) {
        self.emit_vex3(MAP_0F, 0, 0, 1, PP_66, dst, src, 0);
        self.push(0x70);
        self.push(Self::modrm_rr(dst, src));
        self.push(imm8);
    }

    /// `vextracti128 xmm_dst, ymm_src, imm8` (`VEX.256.66.0F3A.W0 39 /r ib`, Op/En MR).
    pub fn vextracti128(&mut self, dst_xmm: u8, src_ymm: u8, imm8: u8) {
        self.emit_vex3(MAP_0F3A, 0, 0, 1, PP_66, src_ymm, dst_xmm, 0);
        self.push(0x39);
        self.push(Self::modrm_rr(src_ymm, dst_xmm));
        self.push(imm8);
    }

    /// `vpextrd r32_dst, xmm_src, imm8` (`VEX.128.66.0F3A.W0 16 /r ib`, Op/En MR).
    pub fn vpextrd(&mut self, dst_gpr: u8, src_xmm: u8, imm8: u8) {
        self.emit_vex3(MAP_0F3A, 0, 0, 0, PP_66, src_xmm, dst_gpr, 0);
        self.push(0x16);
        self.push(Self::modrm_rr(src_xmm, dst_gpr));
        self.push(imm8);
    }

    /// `vptest ymm_a, ymm_b` (`ZF = 1` iff `(a & b) == 0`).
    pub fn vptest(&mut self, a: u8, b: u8) {
        self.emit_vex3(MAP_0F38, 0, 0, 1, PP_66, a, b, 0);
        self.push(0x17);
        self.push(Self::modrm_rr(a, b));
    }

    /// `vzeroupper` (`C5 F8 77`).
    pub fn vzeroupper(&mut self) {
        self.bytes.extend_from_slice(&[0xC5, 0xF8, 0x77]);
    }

    // --- Gear-2 Fused `LEA` Encoders (`Lea2`, `Lea3`, `Lea32`) ---

    /// Emits `lea dst, [base + disp]` (`is_64 = true` for `r64`, `false` for zero-extending `r32`).
    pub fn lea_base_disp(&mut self, dst: u8, base: u8, disp: i32, is_64: bool) {
        self.emit_rex(u8::from(is_64), dst, base);
        self.push(0x8D);

        let r = (dst & 7) << 3;
        let base_lo = base & 7;
        let need_sib = base_lo == 4; // rsp / r12

        if disp == 0 && base_lo != 5 {
            self.push(r | base_lo);
            if need_sib {
                self.push(0x24);
            }
        } else if let Ok(d8) = i8::try_from(disp) {
            self.push(0x40 | r | base_lo);
            if need_sib {
                self.push(0x24);
            }
            self.push(d8 as u8);
        } else {
            self.push(0x80 | r | base_lo);
            if need_sib {
                self.push(0x24);
            }
            self.push_u32(disp as u32);
        }
    }

    /// Emits `lea dst, [base + index*(1 << scale_shift) + disp]`.
    /// - `is_64 = true`: 64-bit `Lea2`/`Lea3`; `is_64 = false`: 32-bit zero-extending `Lea32`.
    /// - `scale_shift` must be in `0..=3` (scales 1, 2, 4, 8).
    /// - `rsp` cannot be a scaled SIB index (`r12` is valid via `REX.X = 1`).
    pub fn lea_sib(
        &mut self,
        dst: u8,
        mut base: u8,
        mut index: u8,
        scale_shift: u8,
        disp: i32,
        is_64: bool,
    ) -> Result<(), &'static str> {
        if scale_shift > 3 {
            return Err("LEA scale_shift must be in 0..=3");
        }
        if index == RSP {
            if scale_shift == 0 && base != RSP {
                std::mem::swap(&mut base, &mut index);
            } else {
                return Err("RSP cannot be encoded as a SIB index register");
            }
        }

        self.emit_rex_sib(u8::from(is_64), dst, index, base);
        self.push(0x8D);

        let r = (dst & 7) << 3;
        let sib = ((scale_shift & 3) << 6) | ((index & 7) << 3) | (base & 7);

        if disp == 0 && (base & 7) != 5 {
            self.push(r | 4);
            self.push(sib);
        } else if let Ok(d8) = i8::try_from(disp) {
            self.push(0x40 | r | 4);
            self.push(sib);
            self.push(d8 as u8);
        } else {
            self.push(0x80 | r | 4);
            self.push(sib);
            self.push_u32(disp as u32);
        }
        Ok(())
    }

    #[inline]
    pub fn lea2_r64(
        &mut self,
        dst: u8,
        base: u8,
        index: u8,
        scale_shift: u8,
    ) -> Result<(), &'static str> {
        self.lea_sib(dst, base, index, scale_shift, 0, true)
    }

    #[inline]
    pub fn lea3_r64(
        &mut self,
        dst: u8,
        base: u8,
        index: u8,
        scale_shift: u8,
        disp: i32,
    ) -> Result<(), &'static str> {
        self.lea_sib(dst, base, index, scale_shift, disp, true)
    }

    #[inline]
    pub fn lea32_r32(
        &mut self,
        dst: u8,
        base: u8,
        index: u8,
        scale_shift: u8,
        disp: i32,
    ) -> Result<(), &'static str> {
        self.lea_sib(dst, base, index, scale_shift, disp, false)
    }

    // --- Gear-2 BMI2 Flagless Rotate & Shift Encoders (`RORX`, `SHLX`, `SHRX`) ---

    /// `rorx r32_dst, r32_src, imm8` (`VEX.LZ.F2.0F3A.W0 F0 /r ib`).
    pub fn rorx_r32(&mut self, dst: u8, src: u8, rot_right: u8) -> Result<(), &'static str> {
        if rot_right >= 32 {
            return Err("rorx_r32 rotate count must be in 0..=31");
        }
        self.emit_vex3(MAP_0F3A, 0, 0, 0, PP_F2, dst, src, 0);
        self.push(0xF0);
        self.push(Self::modrm_rr(dst, src));
        self.push(rot_right);
        Ok(())
    }

    /// `rorx r64_dst, r64_src, imm8` (`VEX.LZ.F2.0F3A.W1 F0 /r ib`).
    pub fn rorx_r64(&mut self, dst: u8, src: u8, rot_right: u8) -> Result<(), &'static str> {
        if rot_right >= 64 {
            return Err("rorx_r64 rotate count must be in 0..=63");
        }
        self.emit_vex3(MAP_0F3A, 1, 0, 0, PP_F2, dst, src, 0);
        self.push(0xF0);
        self.push(Self::modrm_rr(dst, src));
        self.push(rot_right);
        Ok(())
    }

    /// `shlx r32_dst, r32_src, r32_shift` (`VEX.LZ.66.0F38.W0 F7 /r`, Op/En RMV).
    pub fn shlx_r32(&mut self, dst: u8, src: u8, shift_reg: u8) {
        self.emit_vex3(MAP_0F38, 0, shift_reg, 0, PP_66, dst, src, 0);
        self.push(0xF7);
        self.push(Self::modrm_rr(dst, src));
    }

    /// `shlx r64_dst, r64_src, r64_shift` (`VEX.LZ.66.0F38.W1 F7 /r`, Op/En RMV).
    pub fn shlx_r64(&mut self, dst: u8, src: u8, shift_reg: u8) {
        self.emit_vex3(MAP_0F38, 1, shift_reg, 0, PP_66, dst, src, 0);
        self.push(0xF7);
        self.push(Self::modrm_rr(dst, src));
    }

    /// `shrx r32_dst, r32_src, r32_shift` (`VEX.LZ.F2.0F38.W0 F7 /r`, Op/En RMV).
    pub fn shrx_r32(&mut self, dst: u8, src: u8, shift_reg: u8) {
        self.emit_vex3(MAP_0F38, 0, shift_reg, 0, PP_F2, dst, src, 0);
        self.push(0xF7);
        self.push(Self::modrm_rr(dst, src));
    }

    /// `shrx r64_dst, r64_src, r64_shift` (`VEX.LZ.F2.0F38.W1 F7 /r`, Op/En RMV).
    pub fn shrx_r64(&mut self, dst: u8, src: u8, shift_reg: u8) {
        self.emit_vex3(MAP_0F38, 1, shift_reg, 0, PP_F2, dst, src, 0);
        self.push(0xF7);
        self.push(Self::modrm_rr(dst, src));
    }

    // --- Legacy scalar GPR / stack / SSE instructions ---

    pub fn push_r64(&mut self, reg: u8) {
        if reg >= 8 {
            self.push(0x41);
        }
        self.push(0x50 + (reg & 7));
    }

    pub fn pop_r64(&mut self, reg: u8) {
        if reg >= 8 {
            self.push(0x41);
        }
        self.push(0x58 + (reg & 7));
    }

    /// `cpuid` (`0F A2`): clobbers `eax`, `ebx`, `ecx`, `edx` (zeroing upper 32 bits).
    pub fn cpuid(&mut self) {
        self.bytes.extend_from_slice(&[0x0F, 0xA2]);
    }

    /// `xgetbv` (`0F 01 D0`): reads `XCR[ecx]` into `edx:eax`.
    pub fn xgetbv(&mut self) {
        self.bytes.extend_from_slice(&[0x0F, 0x01, 0xD0]);
    }

    pub fn ret(&mut self) {
        self.push(0xC3);
    }

    pub fn mov_r64_r64(&mut self, dst: u8, src: u8) {
        self.emit_rex(1, src, dst);
        self.push(0x89);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn mov_r64_imm64(&mut self, dst: u8, imm: u64) {
        self.emit_rex(1, 0, dst);
        self.push(0xB8 + (dst & 7));
        self.bytes.extend_from_slice(&imm.to_le_bytes());
    }

    pub fn mov_r32_r32(&mut self, dst: u8, src: u8) {
        self.emit_rex(0, src, dst);
        self.push(0x89);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn mov_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.emit_rex(0, 0, dst);
        self.push(0xB8 + (dst & 7));
        self.push_u32(imm);
    }

    pub fn mov_r32_mem0(&mut self, dst: u8, base: u8) {
        self.emit_rex(0, dst, base);
        self.push(0x8B);
        self.emit_modrm_mem0(dst, base);
    }

    pub fn mov_mem0_r32(&mut self, base: u8, src: u8) {
        self.emit_rex(0, src, base);
        self.push(0x89);
        self.emit_modrm_mem0(src, base);
    }

    pub fn mov_r64_rsp_disp32(&mut self, dst: u8, disp: u32) {
        self.emit_rex(1, dst, RSP);
        self.push(0x8B);
        self.push(0x84 | ((dst & 7) << 3));
        self.push(0x24);
        self.push_u32(disp);
    }

    pub fn mov_rsp_disp32_r64(&mut self, disp: u32, src: u8) {
        self.emit_rex(1, src, RSP);
        self.push(0x89);
        self.push(0x84 | ((src & 7) << 3));
        self.push(0x24);
        self.push_u32(disp);
    }

    pub fn mov_r32_rsp_disp32(&mut self, dst: u8, disp: u32) {
        self.emit_rex(0, dst, RSP);
        self.push(0x8B);
        self.push(0x84 | ((dst & 7) << 3));
        self.push(0x24);
        self.push_u32(disp);
    }

    pub fn mov_rsp_disp32_r32(&mut self, disp: u32, src: u8) {
        self.emit_rex(0, src, RSP);
        self.push(0x89);
        self.push(0x84 | ((src & 7) << 3));
        self.push(0x24);
        self.push_u32(disp);
    }

    /// `mov r32_dst, [rsp + index*4]` (`index` must not be `rsp`/`r12`).
    pub fn mov_r32_rsp_idx4(&mut self, dst: u8, index: u8) {
        debug_assert!((index & 7) != 4);
        self.emit_rex_sib(0, dst, index, RSP);
        self.push(0x8B);
        self.push(0x04 | ((dst & 7) << 3));
        self.push((2 << 6) | ((index & 7) << 3) | 4);
    }

    /// `mov [rsp + index*4], r32_src` (`index` must not be `rsp`/`r12`).
    pub fn mov_rsp_idx4_r32(&mut self, index: u8, src: u8) {
        debug_assert!((index & 7) != 4);
        self.emit_rex_sib(0, src, index, RSP);
        self.push(0x89);
        self.push(0x04 | ((src & 7) << 3));
        self.push((2 << 6) | ((index & 7) << 3) | 4);
    }

    /// Emits `mov byte ptr [rip + disp32], al` (`88 05 00 00 00 00`) and queues fixup.
    pub fn mov_bss_flag_al_fixup(&mut self, fixups: &mut Vec<RipRelBssFixup>) {
        self.bytes.extend_from_slice(&[0x88, 0x05]);
        let disp_offset = self.bytes.len();
        self.push_u32(0);
        fixups.push(RipRelBssFixup {
            disp_offset,
            target: BssTarget::Avx2Flag,
        });
    }

    /// Emits `mov al, byte ptr [rip + disp32]` (`8A 05 00 00 00 00`) and queues fixup.
    pub fn mov_al_bss_flag_fixup(&mut self, fixups: &mut Vec<RipRelBssFixup>) {
        self.bytes.extend_from_slice(&[0x8A, 0x05]);
        let disp_offset = self.bytes.len();
        self.push_u32(0);
        fixups.push(RipRelBssFixup {
            disp_offset,
            target: BssTarget::Avx2Flag,
        });
    }

    /// Emits `lea reg, [rip + disp32]` (`REX.W 8D /r` with `mod=00, rm=5`) and queues fixup.
    pub fn lea_bss_fixup(
        &mut self,
        dst_gpr: u8,
        target: BssTarget,
        fixups: &mut Vec<RipRelBssFixup>,
    ) {
        self.emit_rex(1, dst_gpr, 0);
        self.push(0x8D);
        self.push(((dst_gpr & 7) << 3) | 5);
        let disp_offset = self.bytes.len();
        self.push_u32(0);
        fixups.push(RipRelBssFixup {
            disp_offset,
            target,
        });
    }

    pub fn add_r64_r64(&mut self, dst: u8, src: u8) {
        self.emit_rex(1, src, dst);
        self.push(0x01);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn sub_r64_r64(&mut self, dst: u8, src: u8) {
        self.emit_rex(1, src, dst);
        self.push(0x29);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn or_r64_r64(&mut self, dst: u8, src: u8) {
        self.emit_rex(1, src, dst);
        self.push(0x09);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn and_r64_r64(&mut self, dst: u8, src: u8) {
        self.emit_rex(1, src, dst);
        self.push(0x21);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn xor_r64_r64(&mut self, dst: u8, src: u8) {
        self.emit_rex(1, src, dst);
        self.push(0x31);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn cmp_r64_r64(&mut self, a: u8, b: u8) {
        self.emit_rex(1, b, a);
        self.push(0x39);
        self.push(Self::modrm_rr(b, a));
    }

    pub fn test_r64_r64(&mut self, a: u8, b: u8) {
        self.emit_rex(1, b, a);
        self.push(0x85);
        self.push(Self::modrm_rr(b, a));
    }

    pub fn test_r64_imm32(&mut self, a: u8, imm: u32) {
        self.emit_rex(1, 0, a);
        self.push(0xF7);
        self.push(Self::modrm_rr(0, a));
        self.push_u32(imm);
    }

    pub fn test_r32_imm32(&mut self, reg: u8, imm: u32) {
        self.emit_rex(0, 0, reg);
        self.push(0xF7);
        self.push(Self::modrm_rr(0, reg));
        self.push_u32(imm);
    }

    pub fn test_al_al(&mut self) {
        self.bytes.extend_from_slice(&[0x84, 0xC0]);
    }

    pub fn neg_r64(&mut self, dst: u8) {
        self.emit_rex(1, 0, dst);
        self.push(0xF7);
        self.push(Self::modrm_rr(3, dst));
    }

    /// Unsigned `rdx:rax = rax * src`; sets `OF = CF = (rdx != 0)`.
    pub fn mul_r64(&mut self, src: u8) {
        self.emit_rex(1, 0, src);
        self.push(0xF7);
        self.push(Self::modrm_rr(4, src));
    }

    pub fn imul_r64_r64(&mut self, dst: u8, src: u8) {
        self.emit_rex(1, dst, src);
        self.push(0x0F);
        self.push(0xAF);
        self.push(Self::modrm_rr(dst, src));
    }

    pub fn add_r64_imm8(&mut self, dst: u8, imm: i8) {
        self.emit_rex(1, 0, dst);
        self.push(0x83);
        self.push(Self::modrm_rr(0, dst));
        self.push(imm as u8);
    }

    pub fn sub_r64_imm8(&mut self, dst: u8, imm: i8) {
        self.emit_rex(1, 0, dst);
        self.push(0x83);
        self.push(Self::modrm_rr(5, dst));
        self.push(imm as u8);
    }

    pub fn add_r64_imm32(&mut self, dst: u8, imm: u32) {
        self.emit_rex(1, 0, dst);
        self.push(0x81);
        self.push(Self::modrm_rr(0, dst));
        self.push_u32(imm);
    }

    pub fn sub_r64_imm32(&mut self, dst: u8, imm: u32) {
        self.emit_rex(1, 0, dst);
        self.push(0x81);
        self.push(Self::modrm_rr(5, dst));
        self.push_u32(imm);
    }

    pub fn cmp_r64_imm8(&mut self, a: u8, imm: i8) {
        self.emit_rex(1, 0, a);
        self.push(0x83);
        self.push(Self::modrm_rr(7, a));
        self.push(imm as u8);
    }

    pub fn cmp_r32_imm8(&mut self, reg: u8, imm: i8) {
        self.emit_rex(0, 0, reg);
        self.push(0x83);
        self.push(Self::modrm_rr(7, reg));
        self.push(imm as u8);
    }

    pub fn and_r32_imm32(&mut self, reg: u8, imm: u32) {
        self.emit_rex(0, 0, reg);
        self.push(0x81);
        self.push(Self::modrm_rr(4, reg));
        self.push_u32(imm);
    }

    pub fn cmp_r32_imm32(&mut self, reg: u8, imm: u32) {
        self.emit_rex(0, 0, reg);
        self.push(0x81);
        self.push(Self::modrm_rr(7, reg));
        self.push_u32(imm);
    }

    pub fn inc_r64(&mut self, dst: u8) {
        self.emit_rex(1, 0, dst);
        self.push(0xFF);
        self.push(Self::modrm_rr(0, dst));
    }

    pub fn dec_r64(&mut self, dst: u8) {
        self.emit_rex(1, 0, dst);
        self.push(0xFF);
        self.push(Self::modrm_rr(1, dst));
    }

    pub fn shl_r64_imm8(&mut self, dst: u8, imm: u8) {
        self.emit_rex(1, 0, dst);
        self.push(0xC1);
        self.push(Self::modrm_rr(4, dst));
        self.push(imm);
    }

    pub fn shr_r64_imm8(&mut self, dst: u8, imm: u8) {
        self.emit_rex(1, 0, dst);
        self.push(0xC1);
        self.push(Self::modrm_rr(5, dst));
        self.push(imm);
    }

    pub fn cmova_r64(&mut self, dst: u8, src: u8) {
        self.emit_rex(1, dst, src);
        self.push(0x0F);
        self.push(0x47);
        self.push(Self::modrm_rr(dst, src));
    }

    pub fn add_r32_r32(&mut self, dst: u8, src: u8) {
        self.emit_rex(0, src, dst);
        self.push(0x01);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn or_r32_r32(&mut self, dst: u8, src: u8) {
        self.emit_rex(0, src, dst);
        self.push(0x09);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn and_r32_r32(&mut self, dst: u8, src: u8) {
        self.emit_rex(0, src, dst);
        self.push(0x21);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn xor_r32_r32(&mut self, dst: u8, src: u8) {
        self.emit_rex(0, src, dst);
        self.push(0x31);
        self.push(Self::modrm_rr(src, dst));
    }

    pub fn xor_r32_self(&mut self, reg: u8) {
        self.xor_r32_r32(reg, reg);
    }

    pub fn cmp_r32_r32(&mut self, a: u8, b: u8) {
        self.emit_rex(0, b, a);
        self.push(0x39);
        self.push(Self::modrm_rr(b, a));
    }

    pub fn imul_r32_r32(&mut self, dst: u8, src: u8) {
        self.emit_rex(0, dst, src);
        self.push(0x0F);
        self.push(0xAF);
        self.push(Self::modrm_rr(dst, src));
    }

    pub fn cmovb_r32(&mut self, dst: u8, src: u8) {
        self.emit_rex(0, dst, src);
        self.push(0x0F);
        self.push(0x42);
        self.push(Self::modrm_rr(dst, src));
    }

    pub fn cmova_r32(&mut self, dst: u8, src: u8) {
        self.emit_rex(0, dst, src);
        self.push(0x0F);
        self.push(0x47);
        self.push(Self::modrm_rr(dst, src));
    }

    pub fn alu_r32_imm32(&mut self, ext: u8, dst: u8, imm: u32) {
        self.emit_rex(0, 0, dst);
        self.push(0x81);
        self.push(Self::modrm_rr(ext, dst));
        self.push_u32(imm);
    }

    pub fn imul_r32_imm32(&mut self, dst: u8, imm: u32) {
        self.emit_rex(0, dst, dst);
        self.push(0x69);
        self.push(Self::modrm_rr(dst, dst));
        self.push_u32(imm);
    }

    pub fn shift_r32_imm8(&mut self, ext: u8, dst: u8, imm: u8) {
        self.emit_rex(0, 0, dst);
        self.push(0xC1);
        self.push(Self::modrm_rr(ext, dst));
        self.push(imm);
    }

    // --- Win64 stack & SSE prologue/FFI helpers ---

    /// `and rsp, -16` (`48 83 E4 F0`).
    pub fn and_rsp_neg16(&mut self) {
        self.bytes.extend_from_slice(&[0x48, 0x83, 0xE4, 0xF0]);
    }

    /// `sub rsp, imm` using compact `imm8` when `imm <= 127`.
    pub fn sub_rsp(&mut self, imm: u32) {
        if imm == 0 {
            return;
        }
        if imm <= 127 {
            self.sub_r64_imm8(RSP, imm as i8);
        } else {
            self.sub_r64_imm32(RSP, imm);
        }
    }

    /// `add rsp, imm` using compact `imm8` when `imm <= 127`.
    pub fn add_rsp(&mut self, imm: u32) {
        if imm == 0 {
            return;
        }
        if imm <= 127 {
            self.add_r64_imm8(RSP, imm as i8);
        } else {
            self.add_r64_imm32(RSP, imm);
        }
    }

    /// `movaps [rsp + disp], xmm_src` (`NP 0F 29 /r`; requires 16-byte aligned `[rsp + disp]`).
    pub fn movaps_rsp_xmm(&mut self, disp: u32, src_xmm: u8) {
        debug_assert_eq!(disp & 15, 0, "movaps displacement must be 16-byte aligned");
        self.emit_rex(0, src_xmm, 0);
        self.bytes.extend_from_slice(&[0x0F, 0x29]);
        self.emit_modrm_rsp_disp(src_xmm, disp);
    }

    /// `movaps xmm_dst, [rsp + disp]` (`NP 0F 28 /r`; requires 16-byte aligned `[rsp + disp]`).
    pub fn movaps_xmm_rsp(&mut self, dst_xmm: u8, disp: u32) {
        debug_assert_eq!(disp & 15, 0, "movaps displacement must be 16-byte aligned");
        self.emit_rex(0, dst_xmm, 0);
        self.bytes.extend_from_slice(&[0x0F, 0x28]);
        self.emit_modrm_rsp_disp(dst_xmm, disp);
    }

    /// `mov [rsp + disp], r64_src`.
    pub fn mov_rsp_r64(&mut self, disp: u32, src_gpr: u8) {
        self.emit_rex(1, src_gpr, 0);
        self.push(0x89);
        self.emit_modrm_rsp_disp(src_gpr, disp);
    }

    /// `mov r64_dst, [rsp + disp]`.
    pub fn mov_r64_rsp(&mut self, dst_gpr: u8, disp: u32) {
        self.emit_rex(1, dst_gpr, 0);
        self.push(0x8B);
        self.emit_modrm_rsp_disp(dst_gpr, disp);
    }

    /// `mov r64_dst, [rbx + disp]`.
    pub fn mov_r64_rbx(&mut self, dst_gpr: u8, disp: u32) {
        self.emit_rex(1, dst_gpr, 0);
        self.push(0x8B);
        self.emit_modrm_rbx_disp(dst_gpr, disp);
    }

    /// `lea r64_dst, [rbx + disp]`.
    pub fn lea_r64_rbx(&mut self, dst_gpr: u8, disp: u32) {
        self.emit_rex(1, dst_gpr, 0);
        self.push(0x8D);
        self.emit_modrm_rbx_disp(dst_gpr, disp);
    }

    /// `movq [rsp + disp], xmm_src` (`66 REX.W 0F 7E /r`).
    pub fn movq_rsp_xmm(&mut self, disp: u32, src_xmm: u8) {
        self.push(0x66);
        self.emit_rex(1, src_xmm, 0);
        self.bytes.extend_from_slice(&[0x0F, 0x7E]);
        self.emit_modrm_rsp_disp(src_xmm, disp);
    }

    /// `movq xmm_dst, [rsp + disp]` (`66 REX.W 0F 6E /r`).
    pub fn movq_xmm_rsp(&mut self, dst_xmm: u8, disp: u32) {
        self.push(0x66);
        self.emit_rex(1, dst_xmm, 0);
        self.bytes.extend_from_slice(&[0x0F, 0x6E]);
        self.emit_modrm_rsp_disp(dst_xmm, disp);
    }

    /// `movq r64_dst, xmm_src` (`66 REX.W 0F 7E /r`).
    pub fn movq_r64_xmm(&mut self, dst_gpr: u8, src_xmm: u8) {
        self.push(0x66);
        self.emit_rex(1, src_xmm, dst_gpr);
        self.bytes.extend_from_slice(&[0x0F, 0x7E]);
        self.push(Self::modrm_rr(src_xmm, dst_gpr));
    }

    /// `call r64` (`FF /2`).
    pub fn call_r64(&mut self, target_gpr: u8) {
        self.emit_rex(0, 0, target_gpr);
        self.push(0xFF);
        self.push(Self::modrm_rr(2, target_gpr));
    }

    // --- Branches ---

    fn emit_rel32_fixup(&mut self, target: Label) {
        let disp_offset = self.bytes.len();
        self.push_u32(0);
        self.fixups.push(Rel32Fixup {
            disp_offset,
            target,
        });
    }

    pub fn jmp(&mut self, target: Label) {
        self.push(0xE9);
        self.emit_rel32_fixup(target);
    }
    pub fn jo(&mut self, target: Label) {
        self.push(0x0F);
        self.push(0x80);
        self.emit_rel32_fixup(target);
    }
    /// Unsigned `<` / carry set (`jb` / `jc`).
    pub fn jb(&mut self, target: Label) {
        self.push(0x0F);
        self.push(0x82);
        self.emit_rel32_fixup(target);
    }
    pub fn je(&mut self, target: Label) {
        self.push(0x0F);
        self.push(0x84);
        self.emit_rel32_fixup(target);
    }
    pub fn jnz(&mut self, target: Label) {
        self.push(0x0F);
        self.push(0x85);
        self.emit_rel32_fixup(target);
    }
}

// ---------------------------------------------------------------------------
// Page-Aligned `.bss` Layout & ELF64 / PE32+ Header Builders
// ---------------------------------------------------------------------------

#[inline]
pub const fn align_up_u64(val: u64, align: u64) -> Option<u64> {
    let mask = align - 1;
    match val.checked_add(mask) {
        Some(v) => Some(v & !mask),
        None => None,
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum BssLayoutError {
    ArenaOutOfRange,
    ArenaNotPageAligned,
    BssSizeOverflow,
    Win64ImageTooLarge { size_of_image: u64 },
}

/// All offsets are relative to `bss_va` (ELF64) or `bss_rva` (PE32+).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BssLayout {
    pub avx2_flag_off: u64, // always 0x0000
    pub var_table_off: u64, // always 0x1000
    pub arena_off: u64,     // always 0x9000 (4096-byte aligned)
    pub arena_bytes: u64,
    pub total_size: u64,
}

impl BssLayout {
    pub fn compute(arena_bytes: u64) -> Result<Self, BssLayoutError> {
        if !(MIN_ARENA_BYTES..=MAX_ELF64_ARENA_BYTES).contains(&arena_bytes) {
            return Err(BssLayoutError::ArenaOutOfRange);
        }
        if (arena_bytes & (PAGE_SIZE - 1)) != 0 {
            return Err(BssLayoutError::ArenaNotPageAligned);
        }
        let avx2_flag_off = 0;
        let var_table_off = BOOT_META_BYTES;
        let arena_off = var_table_off
            .checked_add(VAR_TABLE_BYTES)
            .ok_or(BssLayoutError::BssSizeOverflow)?;
        let total_size = arena_off
            .checked_add(arena_bytes)
            .ok_or(BssLayoutError::BssSizeOverflow)?;
        Ok(Self {
            avx2_flag_off,
            var_table_off,
            arena_off,
            arena_bytes,
            total_size,
        })
    }

    /// Validates PE32+ `SizeOfImage = bss_rva + total_size < 2 GiB`.
    pub fn validate_win64(&self, bss_rva: u32) -> Result<u32, BssLayoutError> {
        let size_of_image = (bss_rva as u64)
            .checked_add(self.total_size)
            .ok_or(BssLayoutError::BssSizeOverflow)?;
        if size_of_image >= WIN64_MAX_IMAGE_SIZE {
            return Err(BssLayoutError::Win64ImageTooLarge { size_of_image });
        }
        Ok(size_of_image as u32)
    }

    #[inline]
    pub const fn avx2_flag_va(&self, bss_va: u64) -> u64 {
        bss_va + self.avx2_flag_off
    }

    #[inline]
    pub const fn arena_base_va(&self, bss_va: u64) -> u64 {
        bss_va + self.arena_off
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum X64TargetOs {
    LinuxElf64,
    Win64Pe32Plus,
}

/// Emits the top of `_start` / `AddressOfEntryPoint`:
/// 1. (Win64 optional) Saves incoming PEB pointer from `rcx` into `r15`.
/// 2. Probes `CPUID` + `XGETBV` once and stores `0`/`1` into `bss.avx2_flag`.
/// 3. Initializes `r12 = 0` (fuel), `r13 = ARENA_BASE`, `r14 = ARENA_BASE + arena_bytes`.
pub fn emit_boot_init(
    buf: &mut X64Buf,
    target: X64TargetOs,
    arena_bytes: u64,
    save_win64_peb_to_r15: bool,
    bss_fixups: &mut Vec<RipRelBssFixup>,
) {
    if target == X64TargetOs::Win64Pe32Plus && save_win64_peb_to_r15 {
        buf.mov_r64_r64(R15, RCX);
    }

    emit_avx2_probe_eax(buf);
    buf.mov_bss_flag_al_fixup(bss_fixups);

    buf.xor_r32_self(R12);
    buf.lea_bss_fixup(R13, BssTarget::ArenaBase, bss_fixups);

    if let Ok(sz32) = u32::try_from(arena_bytes) {
        buf.mov_r32_imm32(R14, sz32);
    } else {
        buf.mov_r64_imm64(R14, arena_bytes);
    }
    buf.add_r64_r64(R14, R13);
}

/// Linux ELF64 `PT_LOAD` segment for `.bss` (`PF_R | PF_W = 6`, `p_filesz = 0`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Elf64BssPhdr {
    pub p_type: u32,
    pub p_flags: u32,
    pub p_offset: u64,
    pub p_vaddr: u64,
    pub p_paddr: u64,
    pub p_filesz: u64,
    pub p_memsz: u64,
    pub p_align: u64,
}

pub fn build_elf64_bss_phdr(bss_file_off: u64, bss_va: u64, layout: &BssLayout) -> Elf64BssPhdr {
    debug_assert_eq!(bss_file_off & (PAGE_SIZE - 1), 0);
    debug_assert_eq!(bss_va & (PAGE_SIZE - 1), 0);
    Elf64BssPhdr {
        p_type: 1,
        p_flags: 6,
        p_offset: bss_file_off,
        p_vaddr: bss_va,
        p_paddr: bss_va,
        p_filesz: 0,
        p_memsz: layout.total_size,
        p_align: PAGE_SIZE,
    }
}

/// Windows PE32+ `.bss` `IMAGE_SECTION_HEADER` (`SizeOfRawData = 0`, `PointerToRawData = 0`).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct PeBssSectionHeader {
    pub name: [u8; 8],
    pub virtual_size: u32,
    pub virtual_address: u32,
    pub size_of_raw_data: u32,
    pub ptr_to_raw_data: u32,
    pub characteristics: u32,
}

pub fn build_pe32plus_bss_section(
    bss_rva: u32,
    layout: &BssLayout,
) -> Result<(PeBssSectionHeader, u32), BssLayoutError> {
    debug_assert_eq!((bss_rva as u64) & (PAGE_SIZE - 1), 0);
    let size_of_image = layout.validate_win64(bss_rva)?;
    let hdr = PeBssSectionHeader {
        name: *b".bss\0\0\0\0",
        virtual_size: layout.total_size as u32,
        virtual_address: bss_rva,
        size_of_raw_data: 0,
        ptr_to_raw_data: 0,
        characteristics: 0xC000_0080,
    };
    Ok((hdr, size_of_image))
}

// ---------------------------------------------------------------------------
// Runtime CPUID + XGETBV AVX2 & BMI2 Probes + Dispatch Selector
// ---------------------------------------------------------------------------

/// Selects how `par-{map,fold,scan}-u32` gates AVX2 execution at runtime.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Avx2Dispatch {
    /// Preferred: reads 1-byte `.bss` flag at `bss_va + 0x0000`, patched via `apply_bss_fixups`.
    CachedBssFlag,
    /// Self-contained inline `CPUID` + `XGETBV` check (no `.bss` slot needed).
    InlineProbe,
    /// Emits only pure scalar GPR code (zero VEX instructions).
    ForceScalar,
}

/// Core runtime AVX2 probe: preserves `rbx` and `r8..r15`, clobbers `rax`, `rcx`, `rdx`.
/// Leaves `rax = 1` iff hardware AVX2 and OS XMM/YMM saving are both enabled, else `0`.
pub fn emit_avx2_probe_eax(buf: &mut X64Buf) {
    let l_no_avx2 = buf.new_label();
    let l_done = buf.new_label();

    buf.push_r64(RBX);

    // 1. Leaf 0: verify leaf 7 is supported (`eax >= 7`).
    buf.xor_r32_r32(RAX, RAX);
    buf.xor_r32_r32(RCX, RCX);
    buf.cpuid();
    buf.cmp_r32_imm8(RAX, 7);
    buf.jb(l_no_avx2);

    // 2. Leaf 1: verify OSXSAVE (bit 27) and AVX (bit 28) before invoking XGETBV.
    buf.mov_r32_imm32(RAX, 1);
    buf.xor_r32_r32(RCX, RCX);
    buf.cpuid();
    buf.and_r32_imm32(RCX, CPUID_LEAF1_OSXSAVE_AVX);
    buf.cmp_r32_imm32(RCX, CPUID_LEAF1_OSXSAVE_AVX);
    buf.jnz(l_no_avx2);

    // 3. XGETBV(XCR0): verify OS saves both XMM (bit 1) and YMM (bit 2).
    buf.xor_r32_r32(RCX, RCX);
    buf.xgetbv();
    buf.and_r32_imm32(RAX, XCR0_XMM_YMM);
    buf.cmp_r32_imm32(RAX, XCR0_XMM_YMM);
    buf.jnz(l_no_avx2);

    // 4. Leaf 7, sub-leaf 0: verify AVX2 (EBX bit 5).
    buf.mov_r32_imm32(RAX, 7);
    buf.xor_r32_r32(RCX, RCX);
    buf.cpuid();
    buf.test_r32_imm32(RBX, CPUID_LEAF7_AVX2);
    buf.je(l_no_avx2);

    buf.mov_r32_imm32(RAX, 1);
    buf.jmp(l_done);

    buf.bind(l_no_avx2);
    buf.xor_r32_r32(RAX, RAX);

    buf.bind(l_done);
    buf.pop_r64(RBX);
}

/// Optional boot-time BMI2 probe (returns `rax = 1` iff `CPUID.(EAX=7, ECX=0):EBX[8] == 1`).
/// Preserves callee-saved `rbx`; clobbers `rax`, `rcx`, `rdx`.
pub fn emit_bmi2_probe_eax(buf: &mut X64Buf) {
    let l_no_bmi2 = buf.new_label();
    let l_done = buf.new_label();

    buf.push_r64(RBX);
    buf.xor_r32_r32(RAX, RAX);
    buf.xor_r32_r32(RCX, RCX);
    buf.cpuid();
    buf.cmp_r32_imm8(RAX, 7);
    buf.jb(l_no_bmi2);

    buf.mov_r32_imm32(RAX, 7);
    buf.xor_r32_r32(RCX, RCX);
    buf.cpuid();
    buf.test_r32_imm32(RBX, CPUID_LEAF7_BMI2);
    buf.je(l_no_bmi2);

    buf.mov_r32_imm32(RAX, 1);
    buf.jmp(l_done);

    buf.bind(l_no_bmi2);
    buf.xor_r32_r32(RAX, RAX);

    buf.bind(l_done);
    buf.pop_r64(RBX);
}

/// Inline probe preserving `rcx` and `rdx` (via `r9`, `r10`) as well as `rbx`, `rdi`, `rsi`, `r11`, `r12`.
pub fn emit_avx2_probe_preserve_args(buf: &mut X64Buf) {
    buf.mov_r64_r64(R9, RCX);
    buf.mov_r64_r64(R10, RDX);
    emit_avx2_probe_eax(buf);
    buf.mov_r64_r64(RCX, R9);
    buf.mov_r64_r64(RDX, R10);
}

/// Branches to `fallback_label` when AVX2 is unavailable, queuing a `RipRelBssFixup`
/// for `CachedBssFlag`. Clobbers `rax` (and `r9`, `r10` under `InlineProbe`).
fn emit_avx2_branch(
    buf: &mut X64Buf,
    dispatch: Avx2Dispatch,
    bss_fixups: &mut Vec<RipRelBssFixup>,
    fallback_label: Label,
) {
    match dispatch {
        Avx2Dispatch::CachedBssFlag => {
            buf.mov_al_bss_flag_fixup(bss_fixups);
            buf.test_al_al();
            buf.je(fallback_label);
        }
        Avx2Dispatch::InlineProbe => {
            emit_avx2_probe_preserve_args(buf);
            buf.test_al_al();
            buf.je(fallback_label);
        }
        Avx2Dispatch::ForceScalar => {
            buf.jmp(fallback_label);
        }
    }
}

// ---------------------------------------------------------------------------
// Shared Guard, Variable-Shift Helper & Pure-GPR Sequential Fallback Loops
// ---------------------------------------------------------------------------

/// Shared upfront alignment check (`byte_len % 4 == 0`) + overflow-proof overlap check.
/// Allows exact in-place `src == dst` or disjoint ranges; traps `104` on partial overlap.
fn emit_align_and_overlap_u32_x64(buf: &mut X64Buf, traps: TrapLabels) {
    let l_overlap_ok = buf.new_label();
    let l_check_dist = buf.new_label();

    buf.test_r64_imm32(RCX, 3);
    buf.jnz(traps.trap_oob);

    buf.mov_r64_r64(RAX, RSI);
    buf.sub_r64_r64(RAX, RDI);
    buf.je(l_overlap_ok);
    buf.cmp_r64_r64(RDI, RSI);
    buf.jb(l_check_dist);
    buf.neg_r64(RAX);
    buf.bind(l_check_dist);
    buf.cmp_r64_r64(RAX, RCX);
    buf.jb(traps.trap_oob);
    buf.bind(l_overlap_ok);
}

/// Upfront checked fuel deduction `cost = N * multiplier * W_k` (I-5 + I-8).
/// Preserves `rdi`, `rsi`, `rcx`, `r11`; clobbers `rax`, `rdx`, `r8`.
fn emit_deduct_fuel_x64(buf: &mut X64Buf, multiplier: u32, wk: u32, traps: TrapLabels) {
    let per_elem = u32::try_from((multiplier as u64) * (wk as u64))
        .expect("multiplier * W_k fits in u32");
    if per_elem == 1 {
        buf.cmp_r64_r64(R12, RCX);
        buf.jb(traps.trap_fuel);
        buf.sub_r64_r64(R12, RCX);
    } else {
        buf.mov_r64_r64(RAX, RCX);
        buf.mov_r32_imm32(R8, per_elem);
        buf.mul_r64(R8);
        buf.jo(traps.trap_math);
        buf.cmp_r64_r64(R12, RAX);
        buf.jb(traps.trap_fuel);
        buf.sub_r64_r64(R12, RAX);
    }
}

fn emit_vec_assoc_avx2(buf: &mut X64Buf, op: AssocU32Op, dst: u8, lhs: u8, rhs: u8) {
    match op {
        AssocU32Op::AddWrap => buf.vpaddd(dst, lhs, rhs),
        AssocU32Op::MulWrap => buf.vpmulld(dst, lhs, rhs),
        AssocU32Op::BitAnd => buf.vpand(dst, lhs, rhs),
        AssocU32Op::BitOr => buf.vpor(dst, lhs, rhs),
        AssocU32Op::BitXor => buf.vpxor(dst, lhs, rhs),
        AssocU32Op::MinU32 => buf.vpminud(dst, lhs, rhs),
        AssocU32Op::MaxU32 => buf.vpmaxud(dst, lhs, rhs),
    }
}

fn emit_scalar_assoc_x64(buf: &mut X64Buf, op: AssocU32Op, dst: u8, rhs: u8) {
    match op {
        AssocU32Op::AddWrap => buf.add_r32_r32(dst, rhs),
        AssocU32Op::MulWrap => buf.imul_r32_r32(dst, rhs),
        AssocU32Op::BitAnd => buf.and_r32_r32(dst, rhs),
        AssocU32Op::BitOr => buf.or_r32_r32(dst, rhs),
        AssocU32Op::BitXor => buf.xor_r32_r32(dst, rhs),
        AssocU32Op::MinU32 => {
            buf.cmp_r32_r32(rhs, dst);
            buf.cmovb_r32(dst, rhs);
        }
        AssocU32Op::MaxU32 => {
            buf.cmp_r32_r32(rhs, dst);
            buf.cmova_r32(dst, rhs);
        }
    }
}

/// Variable-shift helper for binary / `par-zip-u32` kernels (`shift_vec` in YMM):
/// zeroes lanes with `s >= 32` (`vpsllvd`/`vpsrlvd`) and accumulates trap bits into `ymm15`
/// when `checked == true`. Caller must hold `31` broadcast in `ymm_31`.
pub fn emit_avx2_checked_var_shift_u32(
    buf: &mut X64Buf,
    left: bool,
    dst: u8,
    src: u8,
    shift_vec: u8,
    ymm_31: u8,
    checked: bool,
) {
    if checked {
        // s < 32 iff min_u32(s, 31) == s
        buf.vpminud(YMM_TMP2, shift_vec, ymm_31);
        buf.vpcmpeqd(YMM_TMP2, YMM_TMP2, shift_vec);
        buf.vpandn(YMM_TMP2, YMM_TMP2, YMM_ONES);
        buf.vpor(YMM_TRAP, YMM_TRAP, YMM_TMP2);
    }
    if left {
        buf.vpsllvd(dst, src, shift_vec);
    } else {
        buf.vpsrlvd(dst, src, shift_vec);
    }
}

/// Pure scalar `par-map-u32` loop over `rcx` elements (`rdi` -> `rsi`).
pub fn emit_scalar_map_u32_loop(
    buf: &mut X64Buf,
    ops: &[MapU32Op],
    checked: bool,
    traps: TrapLabels,
) {
    let l_loop = buf.new_label();
    let l_done = buf.new_label();

    buf.test_r64_r64(RCX, RCX);
    buf.je(l_done);

    buf.bind(l_loop);
    buf.mov_r32_mem0(R8, RDI);
    for &op in ops {
        match op {
            MapU32Op::AddConst(c) => {
                buf.alu_r32_imm32(0, R8, c);
                if checked {
                    buf.jb(traps.trap_math);
                }
            }
            MapU32Op::AddWrapConst(c) => buf.alu_r32_imm32(0, R8, c),
            MapU32Op::SubConst(c) => {
                buf.alu_r32_imm32(5, R8, c);
                if checked {
                    buf.jb(traps.trap_math);
                }
            }
            MapU32Op::MulWrapConst(c) => buf.imul_r32_imm32(R8, c),
            MapU32Op::BitAndConst(c) => buf.alu_r32_imm32(4, R8, c),
            MapU32Op::BitOrConst(c) => buf.alu_r32_imm32(1, R8, c),
            MapU32Op::BitXorConst(c) => buf.alu_r32_imm32(6, R8, c),
            MapU32Op::RolConst(k) => {
                let rot = k & 31;
                if rot != 0 {
                    buf.shift_r32_imm8(0, R8, rot);
                }
            }
            MapU32Op::ShlConst(k) => {
                if k >= 32 {
                    if checked {
                        buf.jmp(traps.trap_math);
                    }
                    buf.mov_r32_imm32(R8, 0);
                } else if k != 0 {
                    buf.shift_r32_imm8(4, R8, k);
                }
            }
            MapU32Op::ShrConst(k) => {
                if k >= 32 {
                    if checked {
                        buf.jmp(traps.trap_math);
                    }
                    buf.mov_r32_imm32(R8, 0);
                } else if k != 0 {
                    buf.shift_r32_imm8(5, R8, k);
                }
            }
        }
    }
    buf.mov_mem0_r32(RSI, R8);
    buf.add_r64_imm8(RDI, 4);
    buf.add_r64_imm8(RSI, 4);
    buf.dec_r64(RCX);
    buf.jnz(l_loop);

    buf.bind(l_done);
}

/// Pure scalar `par-fold-u32` loop over `rcx` elements starting from `r11d = acc`.
pub fn emit_scalar_fold_u32_loop(buf: &mut X64Buf, op: AssocU32Op) {
    let l_loop = buf.new_label();
    let l_done = buf.new_label();

    buf.test_r64_r64(RCX, RCX);
    buf.je(l_done);

    buf.bind(l_loop);
    buf.mov_r32_mem0(R8, RDI);
    emit_scalar_assoc_x64(buf, op, R11, R8);
    buf.add_r64_imm8(RDI, 4);
    buf.dec_r64(RCX);
    buf.jnz(l_loop);

    buf.bind(l_done);
    buf.mov_r32_r32(RAX, R11);
}

/// Pure scalar exclusive `par-scan-u32` loop over `rcx` elements starting from `r11d = carry`.
pub fn emit_scalar_scan_u32_loop(buf: &mut X64Buf, op: AssocU32Op) {
    let l_loop = buf.new_label();
    let l_done = buf.new_label();

    buf.test_r64_r64(RCX, RCX);
    buf.je(l_done);

    buf.bind(l_loop);
    buf.mov_r32_mem0(R8, RDI);
    buf.mov_mem0_r32(RSI, R11);
    emit_scalar_assoc_x64(buf, op, R11, R8);
    buf.add_r64_imm8(RDI, 4);
    buf.add_r64_imm8(RSI, 4);
    buf.dec_r64(RCX);
    buf.jnz(l_loop);

    buf.bind(l_done);
    buf.mov_r32_r32(RAX, R11);
}

// --- Standalone zero-VEX entry points (`ForceScalar`) ---

pub fn emit_par_map_u32_scalar(
    buf: &mut X64Buf,
    ops: &[MapU32Op],
    kernel_fuel_bound: u32,
    verified_no_trap: bool,
    traps: TrapLabels,
) {
    assert!(kernel_fuel_bound >= 1, "kernel_fuel_bound must be >= 1");
    emit_align_and_overlap_u32_x64(buf, traps);
    buf.shr_r64_imm8(RCX, 2);
    emit_deduct_fuel_x64(buf, 1, kernel_fuel_bound, traps);
    emit_scalar_map_u32_loop(buf, ops, !verified_no_trap, traps);
}

pub fn emit_par_fold_u32_scalar(
    buf: &mut X64Buf,
    op: AssocU32Op,
    kernel_fuel_bound: u32,
    traps: TrapLabels,
) {
    assert!(kernel_fuel_bound >= 1, "kernel_fuel_bound must be >= 1");
    buf.test_r64_imm32(RCX, 3);
    buf.jnz(traps.trap_oob);
    buf.mov_r32_r32(R11, RDX);
    buf.shr_r64_imm8(RCX, 2);
    emit_deduct_fuel_x64(buf, 1, kernel_fuel_bound, traps);
    emit_scalar_fold_u32_loop(buf, op);
}

pub fn emit_par_scan_u32_scalar(
    buf: &mut X64Buf,
    op: AssocU32Op,
    kernel_fuel_bound: u32,
    traps: TrapLabels,
) {
    assert!(kernel_fuel_bound >= 1, "kernel_fuel_bound must be >= 1");
    emit_align_and_overlap_u32_x64(buf, traps);
    buf.mov_r32_r32(R11, RDX);
    buf.shr_r64_imm8(RCX, 2);
    emit_deduct_fuel_x64(buf, 2, kernel_fuel_bound, traps);
    emit_scalar_scan_u32_loop(buf, op);
}

// ---------------------------------------------------------------------------
// AVX2 Parallel Kernel Emitters (`par-map-u32`, `par-fold-u32`, `par-scan-u32`)
// ---------------------------------------------------------------------------

#[inline]
fn fetch_const(buf: &mut X64Buf, const_regs: &BTreeMap<u32, u8>, val: u32) -> u8 {
    if let Some(&reg) = const_regs.get(&val) {
        reg
    } else {
        buf.broadcast_u32(YMM_CONST_SCRATCH, val);
        YMM_CONST_SCRATCH
    }
}

/// Emits x86-64 machine code for `par-map-u32`:
/// - Entry: `rdi = src_ptr`, `rsi = dst_ptr`, `rcx = byte_len`, `r12 = fuel`.
/// - `kernel_fuel_bound`: `W_k >= 1` from `par_check::ParAnalyzer`.
/// - `verified_no_trap`: elides `ymm15` sticky-trap tracking and checked-math branches.
pub fn emit_par_map_u32_avx2(
    buf: &mut X64Buf,
    ops: &[MapU32Op],
    kernel_fuel_bound: u32,
    verified_no_trap: bool,
    dispatch: Avx2Dispatch,
    bss_fixups: &mut Vec<RipRelBssFixup>,
    traps: TrapLabels,
) {
    if dispatch == Avx2Dispatch::ForceScalar {
        emit_par_map_u32_scalar(buf, ops, kernel_fuel_bound, verified_no_trap, traps);
        return;
    }
    assert!(kernel_fuel_bound >= 1, "kernel_fuel_bound must be >= 1");
    let checked = !verified_no_trap;

    let l_vec_loop = buf.new_label();
    let l_vec_done = buf.new_label();
    let l_tail_entry = buf.new_label();

    // 1-2. Alignment & overflow-proof overlap check (Trap 104).
    emit_align_and_overlap_u32_x64(buf, traps);

    // 3. Element count `N = byte_len / 4` & upfront conserved fuel deduction (I-8).
    buf.shr_r64_imm8(RCX, 2);
    emit_deduct_fuel_x64(buf, 1, kernel_fuel_bound, traps);

    // 4. Short-slice fast path (`N < 8`) + runtime AVX2 gate.
    buf.cmp_r64_imm8(RCX, 8);
    buf.jb(l_tail_entry);
    emit_avx2_branch(buf, dispatch, bss_fixups, l_tail_entry);

    // 5. AVX2 setup: sticky trap mask + hoist up to 8 unique constants into ymm5..=ymm12.
    if checked {
        buf.vpxor(YMM_TRAP, YMM_TRAP, YMM_TRAP);
        buf.vpcmpeqd(YMM_ONES, YMM_ONES, YMM_ONES);
    }
    let mut const_regs: BTreeMap<u32, u8> = BTreeMap::new();
    for op in ops {
        if let Some(c) = op.imm_u32() {
            if !const_regs.contains_key(&c) && const_regs.len() < MAX_HOISTED_CONSTS {
                let reg = YMM_CONST_BASE + (const_regs.len() as u8);
                buf.broadcast_u32(reg, c);
                const_regs.insert(c, reg);
            }
        }
    }

    // 6. Hot AVX2 loop (8x `u32` lanes per iteration).
    buf.bind(l_vec_loop);
    buf.vmovdqu_load(YMM_A, RDI);
    let mut cur = YMM_A;

    for &op in ops {
        let next = if cur == YMM_A { YMM_B } else { YMM_A };
        match op {
            MapU32Op::AddConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.vpaddd(next, cur, c_reg);
                if checked {
                    buf.vpminud(YMM_TMP2, cur, next);
                    buf.vpcmpeqd(YMM_TMP2, YMM_TMP2, cur);
                    buf.vpandn(YMM_TMP2, YMM_TMP2, YMM_ONES);
                    buf.vpor(YMM_TRAP, YMM_TRAP, YMM_TMP2);
                }
                cur = next;
            }
            MapU32Op::AddWrapConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.vpaddd(cur, cur, c_reg);
            }
            MapU32Op::SubConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                if checked {
                    buf.vpminud(YMM_TMP2, cur, c_reg);
                    buf.vpcmpeqd(YMM_TMP2, YMM_TMP2, c_reg);
                    buf.vpandn(YMM_TMP2, YMM_TMP2, YMM_ONES);
                    buf.vpor(YMM_TRAP, YMM_TRAP, YMM_TMP2);
                }
                buf.vpsubd(cur, cur, c_reg);
            }
            MapU32Op::MulWrapConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.vpmulld(cur, cur, c_reg);
            }
            MapU32Op::BitAndConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.vpand(cur, cur, c_reg);
            }
            MapU32Op::BitOrConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.vpor(cur, cur, c_reg);
            }
            MapU32Op::BitXorConst(c) => {
                let c_reg = fetch_const(buf, &const_regs, c);
                buf.vpxor(cur, cur, c_reg);
            }
            MapU32Op::RolConst(k) => {
                let rot = k & 31;
                if rot != 0 {
                    buf.vpslld_imm(YMM_TMP2, cur, rot);
                    buf.vpsrld_imm(YMM_TMP3, cur, 32 - rot);
                    buf.vpor(cur, YMM_TMP2, YMM_TMP3);
                }
            }
            MapU32Op::ShlConst(k) => {
                if k >= 32 {
                    if checked {
                        buf.vpor(YMM_TRAP, YMM_TRAP, YMM_ONES);
                    }
                    buf.vpxor(cur, cur, cur);
                } else if k != 0 {
                    buf.vpslld_imm(cur, cur, k);
                }
            }
            MapU32Op::ShrConst(k) => {
                if k >= 32 {
                    if checked {
                        buf.vpor(YMM_TRAP, YMM_TRAP, YMM_ONES);
                    }
                    buf.vpxor(cur, cur, cur);
                } else if k != 0 {
                    buf.vpsrld_imm(cur, cur, k);
                }
            }
        }
    }

    buf.vmovdqu_store(RSI, cur);
    buf.add_r64_imm8(RDI, 32);
    buf.add_r64_imm8(RSI, 32);
    buf.sub_r64_imm8(RCX, 8);
    buf.cmp_r64_imm8(RCX, 8);
    buf.jb(l_vec_done);
    buf.jmp(l_vec_loop);

    // 7. Exit AVX2: check sticky trap vector BEFORE `vzeroupper`.
    buf.bind(l_vec_done);
    if checked {
        buf.vptest(YMM_TRAP, YMM_TRAP);
        buf.jnz(traps.trap_math);
    }
    buf.vzeroupper();

    // 8. Scalar tail / non-AVX2 fallback loop.
    buf.bind(l_tail_entry);
    emit_scalar_map_u32_loop(buf, ops, checked, traps);
}

/// Emits AVX2 `par-fold-u32` for a verified `no-trap` + `associative` kernel.
/// - Entry: `rdi = src_ptr`, `rcx = byte_len`, `edx = runtime_init`, `r12 = fuel`.
/// - Return: `eax = reduced_u32` (zero-extended to `rax`).
pub fn emit_par_fold_u32_avx2(
    buf: &mut X64Buf,
    op: AssocU32Op,
    kernel_fuel_bound: u32,
    dispatch: Avx2Dispatch,
    bss_fixups: &mut Vec<RipRelBssFixup>,
    traps: TrapLabels,
) {
    if dispatch == Avx2Dispatch::ForceScalar {
        emit_par_fold_u32_scalar(buf, op, kernel_fuel_bound, traps);
        return;
    }
    assert!(kernel_fuel_bound >= 1, "kernel_fuel_bound must be >= 1");
    debug_assert!(op.is_commutative());

    let l_vec4_loop = buf.new_label();
    let l_vec1_check = buf.new_label();
    let l_vec1_loop = buf.new_label();
    let l_hreduce = buf.new_label();
    let l_tail_entry = buf.new_label();

    // 1. Alignment check (Trap 104); stash `runtime_init` away from `rdx`.
    buf.test_r64_imm32(RCX, 3);
    buf.jnz(traps.trap_oob);
    buf.mov_r32_r32(R11, RDX);

    // 2. Element count `N = byte_len / 4` & upfront fuel deduction (`N * W_k`).
    buf.shr_r64_imm8(RCX, 2);
    emit_deduct_fuel_x64(buf, 1, kernel_fuel_bound, traps);

    buf.cmp_r64_imm8(RCX, 8);
    buf.jb(l_tail_entry);
    emit_avx2_branch(buf, dispatch, bss_fixups, l_tail_entry);

    // 3. Initialize 4 independent accumulators (ymm6..ymm9) to verified identity.
    buf.broadcast_u32(6, op.identity());
    buf.vpor(7, 6, 6);
    buf.vpor(8, 6, 6);
    buf.vpor(9, 6, 6);

    // 4. Unrolled 32x u32 loop (4 ymm loads per step).
    buf.cmp_r64_imm8(RCX, 32);
    buf.jb(l_vec1_check);
    buf.bind(l_vec4_loop);
    buf.vmovdqu_load(0, RDI);
    buf.vmovdqu_load_disp8(1, RDI, 32);
    buf.vmovdqu_load_disp8(2, RDI, 64);
    buf.vmovdqu_load_disp8(3, RDI, 96);
    emit_vec_assoc_avx2(buf, op, 6, 6, 0);
    emit_vec_assoc_avx2(buf, op, 7, 7, 1);
    emit_vec_assoc_avx2(buf, op, 8, 8, 2);
    emit_vec_assoc_avx2(buf, op, 9, 9, 3);
    buf.add_r64_imm32(RDI, 128);
    buf.sub_r64_imm8(RCX, 32);
    buf.cmp_r64_imm8(RCX, 32);
    buf.jb(l_vec1_check);
    buf.jmp(l_vec4_loop);

    // 5. Remaining full vectors (0..3 vectors of 8x u32).
    buf.bind(l_vec1_check);
    buf.cmp_r64_imm8(RCX, 8);
    buf.jb(l_hreduce);
    buf.bind(l_vec1_loop);
    buf.vmovdqu_load(0, RDI);
    emit_vec_assoc_avx2(buf, op, 6, 6, 0);
    buf.add_r64_imm8(RDI, 32);
    buf.sub_r64_imm8(RCX, 8);
    buf.cmp_r64_imm8(RCX, 8);
    buf.jb(l_hreduce);
    buf.jmp(l_vec1_loop);

    // 6. Collapse accumulators & horizontally reduce ymm6 (8 -> 4 -> 2 -> 1).
    buf.bind(l_hreduce);
    emit_vec_assoc_avx2(buf, op, 6, 6, 7);
    emit_vec_assoc_avx2(buf, op, 8, 8, 9);
    emit_vec_assoc_avx2(buf, op, 6, 6, 8);

    buf.vextracti128(1, 6, 1);
    emit_vec_assoc_avx2(buf, op, 6, 6, 1);
    buf.vpshufd(1, 6, 0x4E);
    emit_vec_assoc_avx2(buf, op, 6, 6, 1);
    buf.vpshufd(1, 6, 0xB1);
    emit_vec_assoc_avx2(buf, op, 6, 6, 1);
    buf.vpextrd(R8, 6, 0);
    buf.vzeroupper();
    emit_scalar_assoc_x64(buf, op, R11, R8);

    // 7. Scalar tail / non-AVX2 fallback loop.
    buf.bind(l_tail_entry);
    emit_scalar_fold_u32_loop(buf, op);
}

/// Emits tiled hybrid AVX2 + Blelloch exclusive `par-scan-u32`.
/// - Entry: `rdi = src_ptr`, `rsi = dst_ptr`, `rcx = byte_len`, `edx = runtime_init`, `r12 = fuel`.
/// - Return: `eax = full_reduction_total` (zero-extended to `rax`).
/// - Allows exact in-place `src == dst` or disjoint slices (partial overlap traps 104).
pub fn emit_par_scan_u32_avx2(
    buf: &mut X64Buf,
    op: AssocU32Op,
    kernel_fuel_bound: u32,
    dispatch: Avx2Dispatch,
    bss_fixups: &mut Vec<RipRelBssFixup>,
    traps: TrapLabels,
) {
    if dispatch == Avx2Dispatch::ForceScalar {
        emit_par_scan_u32_scalar(buf, op, kernel_fuel_bound, traps);
        return;
    }
    assert!(kernel_fuel_bound >= 1, "kernel_fuel_bound must be >= 1");
    let id = op.identity();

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
    let l_scan_vec_done = buf.new_label();
    let l_tail_entry = buf.new_label();

    // 1. Alignment & overflow-proof overlap check (Trap 104).
    emit_align_and_overlap_u32_x64(buf, traps);

    // 2. Stash `runtime_init` (`carry`) in `r11d`, deduct `2 * N * W_k` fuel (I-5 + I-8).
    buf.mov_r32_r32(R11, RDX);
    buf.shr_r64_imm8(RCX, 2);
    emit_deduct_fuel_x64(buf, 2, kernel_fuel_bound, traps);

    buf.cmp_r64_imm8(RCX, 8);
    buf.jb(l_tail_entry);
    emit_avx2_branch(buf, dispatch, bss_fixups, l_tail_entry);

    // 3. Reserve 160-byte tile scratch frame & broadcast `identity` into ymm13.
    buf.sub_r64_imm32(RSP, SCAN_FRAME_AVX2);
    buf.broadcast_u32(13, id);

    buf.bind(l_tile_loop);
    buf.mov_r64_r64(R9, RCX);
    buf.shr_r64_imm8(R9, 3);
    buf.mov_r32_imm32(RAX, SCAN_TILE_VECS_AVX2 as u32);
    buf.cmp_r64_r64(R9, RAX);
    buf.cmova_r64(R9, RAX);

    // Step 1: Intra-vector left-to-right exclusive scan into `dst`; sums -> [rsp + v*4].
    buf.mov_r64_r64(R10, RSI);
    buf.xor_r32_r32(RAX, RAX);
    buf.bind(l_s1_loop);
    buf.vmovdqu_load(0, RDI);

    buf.vperm2i128(1, 13, 0, 0x20);
    buf.vpalignr(2, 0, 1, 12);
    emit_vec_assoc_avx2(buf, op, 0, 2, 0);
    buf.vperm2i128(1, 13, 0, 0x20);
    buf.vpalignr(2, 0, 1, 8);
    emit_vec_assoc_avx2(buf, op, 0, 2, 0);
    buf.vperm2i128(2, 13, 0, 0x20);
    emit_vec_assoc_avx2(buf, op, 0, 2, 0);

    buf.vextracti128(2, 0, 1);
    buf.vpextrd(R8, 2, 3);
    buf.mov_rsp_idx4_r32(RAX, R8);

    buf.vperm2i128(1, 13, 0, 0x20);
    buf.vpalignr(2, 0, 1, 12);
    buf.vmovdqu_store(R10, 2);

    buf.add_r64_imm8(RDI, 32);
    buf.add_r64_imm8(R10, 32);
    buf.inc_r64(RAX);
    buf.cmp_r64_r64(RAX, R9);
    buf.jb(l_s1_loop);

    // Pad unused `sums[r9..32]` slots with verified identity.
    buf.mov_r32_imm32(R8, id);
    buf.bind(l_s1_pad);
    buf.cmp_r64_imm8(RAX, SCAN_TILE_VECS_AVX2 as i8);
    buf.je(l_s1_pad_done);
    buf.mov_rsp_idx4_r32(RAX, R8);
    buf.inc_r64(RAX);
    buf.jmp(l_s1_pad);
    buf.bind(l_s1_pad_done);

    // Step 2: Blelloch exclusive scan over `sums[0..32]`.
    buf.mov_rsp_disp32_r64(128, RDI);
    buf.mov_rsp_disp32_r64(136, RSI);
    buf.mov_rsp_disp32_r64(144, RCX);

    buf.mov_r32_imm32(R8, 1);
    buf.mov_r32_imm32(RAX, (SCAN_TILE_VECS_AVX2 / 2) as u32);
    buf.bind(l_up_outer);
    buf.test_r64_r64(RAX, RAX);
    buf.je(l_up_done);
    buf.xor_r32_r32(RDX, RDX);
    buf.bind(l_up_inner);
    buf.cmp_r64_r64(RDX, RAX);
    buf.je(l_up_next_d);
    buf.mov_r64_r64(R10, RDX);
    buf.shl_r64_imm8(R10, 1);
    buf.inc_r64(R10);
    buf.imul_r64_r64(R10, R8);
    buf.dec_r64(R10);
    buf.mov_r64_r64(RDI, R10);
    buf.add_r64_r64(RDI, R8);
    buf.mov_r32_rsp_idx4(RSI, R10);
    buf.mov_r32_rsp_idx4(RCX, RDI);
    emit_scalar_assoc_x64(buf, op, RSI, RCX);
    buf.mov_rsp_idx4_r32(RDI, RSI);
    buf.inc_r64(RDX);
    buf.jmp(l_up_inner);
    buf.bind(l_up_next_d);
    buf.shl_r64_imm8(R8, 1);
    buf.shr_r64_imm8(RAX, 1);
    buf.jmp(l_up_outer);
    buf.bind(l_up_done);

    buf.mov_r32_rsp_disp32(R8, ((SCAN_TILE_VECS_AVX2 - 1) * 4) as u32);
    buf.mov_rsp_disp32_r32(152, R8);
    buf.mov_r32_imm32(R8, id);
    buf.mov_rsp_disp32_r32(((SCAN_TILE_VECS_AVX2 - 1) * 4) as u32, R8);

    buf.mov_r32_imm32(R8, SCAN_TILE_VECS_AVX2 as u32);
    buf.mov_r32_imm32(RAX, 1);
    buf.bind(l_down_outer);
    buf.cmp_r64_imm8(RAX, SCAN_TILE_VECS_AVX2 as i8);
    buf.je(l_down_done);
    buf.shr_r64_imm8(R8, 1);
    buf.xor_r32_r32(RDX, RDX);
    buf.bind(l_down_inner);
    buf.cmp_r64_r64(RDX, RAX);
    buf.je(l_down_next_d);
    buf.mov_r64_r64(R10, RDX);
    buf.shl_r64_imm8(R10, 1);
    buf.inc_r64(R10);
    buf.imul_r64_r64(R10, R8);
    buf.dec_r64(R10);
    buf.mov_r64_r64(RDI, R10);
    buf.add_r64_r64(RDI, R8);
    buf.mov_r32_rsp_idx4(RSI, R10);
    buf.mov_r32_rsp_idx4(RCX, RDI);
    buf.mov_rsp_idx4_r32(R10, RCX);
    emit_scalar_assoc_x64(buf, op, RCX, RSI);
    buf.mov_rsp_idx4_r32(RDI, RCX);
    buf.inc_r64(RDX);
    buf.jmp(l_down_inner);
    buf.bind(l_down_next_d);
    buf.shl_r64_imm8(RAX, 1);
    buf.jmp(l_down_outer);
    buf.bind(l_down_done);

    buf.mov_r64_rsp_disp32(RDI, 128);
    buf.mov_r64_rsp_disp32(RSI, 136);
    buf.mov_r64_rsp_disp32(RCX, 144);

    // Step 3: Apply `op(carry, sums[v_idx])` left-to-right across tile's `dst` vectors.
    buf.mov_r64_r64(R10, RSI);
    buf.xor_r32_r32(RAX, RAX);
    buf.bind(l_s3_loop);
    buf.mov_r32_r32(R8, R11);
    buf.mov_r32_rsp_idx4(RDX, RAX);
    emit_scalar_assoc_x64(buf, op, R8, RDX);
    buf.vmovd_xmm_r32(1, R8);
    buf.vpbroadcastd_ymm_xmm(1, 1);
    buf.vmovdqu_load(0, R10);
    emit_vec_assoc_avx2(buf, op, 0, 1, 0);
    buf.vmovdqu_store(R10, 0);
    buf.add_r64_imm8(R10, 32);
    buf.inc_r64(RAX);
    buf.cmp_r64_r64(RAX, R9);
    buf.jb(l_s3_loop);

    buf.mov_r32_rsp_disp32(R8, 152);
    emit_scalar_assoc_x64(buf, op, R11, R8);
    buf.mov_r64_r64(RSI, R10);
    buf.shl_r64_imm8(R9, 3);
    buf.sub_r64_r64(RCX, R9);
    buf.cmp_r64_imm8(RCX, 8);
    buf.jb(l_scan_vec_done);
    buf.jmp(l_tile_loop);

    buf.bind(l_scan_vec_done);
    buf.vzeroupper();
    buf.add_r64_imm32(RSP, SCAN_FRAME_AVX2);

    // Step 4: Scalar tail / non-AVX2 fallback loop.
    buf.bind(l_tail_entry);
    emit_scalar_scan_u32_loop(buf, op);
}

// ---------------------------------------------------------------------------
// Win64 Nonvolatile XMM6–XMM15 Save/Restore & Shadow-Space `ffi-call` Wrapper
// ---------------------------------------------------------------------------

/// Exact nonvolatile XMM mask for `emit_par_map_u32_avx2`.
/// `ymm5` is volatile on Win64, so `num_consts == 1` needs 0 constant saves.
pub fn par_map_u32_xmm_mask(num_unique_consts: usize, checked: bool) -> u16 {
    let mut mask = 0u16;
    let hoisted = num_unique_consts.min(MAX_HOISTED_CONSTS);
    for i in 1..hoisted {
        mask |= 1u16 << (5 + i);
    }
    if checked {
        mask |= (1u16 << YMM_ONES) | (1u16 << YMM_TRAP);
    }
    mask
}

/// Frame descriptor returned by `emit_win64_xmm_save` and consumed by `emit_win64_xmm_restore`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Win64XmmFrame {
    pub mask: u16,
    pub frame_bytes: u32,
}

impl Win64XmmFrame {
    /// Computes minimal stack reservation so `[rsp + 0..count*16]` is 16-byte aligned.
    pub fn new(xmm_mask: u16, entry_rsp_mod16: u8) -> Self {
        let mask = xmm_mask & XMM_MASK_WIN64_ALL;
        let count = mask.count_ones();
        if count == 0 {
            return Self {
                mask: 0,
                frame_bytes: 0,
            };
        }
        let pad = if (entry_rsp_mod16 & 15) != 0 { 8 } else { 0 };
        Self {
            mask,
            frame_bytes: count * 16 + pad,
        }
    }
}

/// Emits the minimal Win64 `XMM6..=XMM15` save prologue.
pub fn emit_win64_xmm_save(
    buf: &mut X64Buf,
    xmm_mask: u16,
    entry_rsp_mod16: u8,
) -> Win64XmmFrame {
    let frame = Win64XmmFrame::new(xmm_mask, entry_rsp_mod16);
    if frame.frame_bytes == 0 {
        return frame;
    }

    buf.sub_rsp(frame.frame_bytes);
    let mut off = 0u32;
    for reg in 6u8..=15 {
        if (frame.mask & (1u16 << reg)) != 0 {
            buf.movaps_rsp_xmm(off, reg);
            off += 16;
        }
    }
    frame
}

/// Emits the matching Win64 `XMM6..=XMM15` restore epilogue.
pub fn emit_win64_xmm_restore(buf: &mut X64Buf, frame: Win64XmmFrame) {
    if frame.frame_bytes == 0 {
        return;
    }

    let mut off = 0u32;
    for reg in 6u8..=15 {
        if (frame.mask & (1u16 << reg)) != 0 {
            buf.movaps_xmm_rsp(reg, off);
            off += 16;
        }
    }
    buf.add_rsp(frame.frame_bytes);
}

/// Wraps an AVX2 parallel kernel entry point so it obeys Win64 `XMM6..=XMM15` nonvolatility.
pub fn wrap_win64_avx2_kernel<F>(
    buf: &mut X64Buf,
    xmm_mask: u16,
    entry_rsp_mod16: u8,
    emit_body: F,
) where
    F: FnOnce(&mut X64Buf),
{
    let frame = emit_win64_xmm_save(buf, xmm_mask, entry_rsp_mod16);
    emit_body(buf);
    emit_win64_xmm_restore(buf, frame);
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Win64Arg {
    Gpr { reg: u8 },
    /// IEEE-754 `F64` bit pattern in the low 64 bits of `xmm` (`0..=15`).
    Xmm { reg: u8 },
    Imm64 { val: u64, is_float: bool },
    /// Reads `[entry_rsp + disp]` relative to `rsp` BEFORE the wrapper's `push rbx`.
    OrigRsp { disp: u32, is_float: bool },
}

impl Win64Arg {
    #[inline]
    const fn is_float(self) -> bool {
        match self {
            Self::Xmm { .. } => true,
            Self::Imm64 { is_float, .. } | Self::OrigRsp { is_float, .. } => is_float,
            Self::Gpr { .. } => false,
        }
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Win64FfiOpts {
    pub duplicate_fp_in_gpr: bool,
    pub emit_vzeroupper: bool,
    pub copy_f64_ret_to_rax: bool,
}

const WIN64_ARG_GPRS: [u8; 4] = [RCX, RDX, R8, R9];

/// Emits a self-contained Win64 shadow-space call wrapper for `0..=6` arguments.
pub fn emit_win64_ffi_call(
    buf: &mut X64Buf,
    fn_ptr: Win64Arg,
    args: &[Win64Arg],
    opts: Win64FfiOpts,
) -> Result<(), &'static str> {
    if args.len() > 6 {
        return Err("ffi-call supports at most 6 arguments");
    }
    if fn_ptr.is_float() {
        return Err("ffi-call target fn_ptr cannot be a floating-point value");
    }

    let frame_bytes: u32 = if args.len() > 4 { 0x30 } else { 0x20 };

    buf.push_r64(RBX);
    buf.mov_r64_r64(RBX, RSP);
    buf.and_rsp_neg16();
    buf.sub_rsp(frame_bytes);

    for (i, &arg) in args.iter().enumerate() {
        let slot = (i as u32) * 8;
        match arg {
            Win64Arg::Gpr { reg } if reg != RBX && reg != RSP => {
                buf.mov_rsp_r64(slot, reg);
            }
            Win64Arg::Xmm { reg } => {
                buf.movq_rsp_xmm(slot, reg);
            }
            _ => {}
        }
    }

    match fn_ptr {
        Win64Arg::Gpr { reg } if reg == R11 => {}
        Win64Arg::Gpr { reg } if reg == RBX => buf.mov_r64_rbx(R11, 0),
        Win64Arg::Gpr { reg } if reg == RSP => buf.lea_r64_rbx(R11, 8),
        Win64Arg::Gpr { reg } => buf.mov_r64_r64(R11, reg),
        Win64Arg::Imm64 { val, .. } => buf.mov_r64_imm64(R11, val),
        Win64Arg::OrigRsp { disp, .. } => buf.mov_r64_rbx(R11, disp + 8),
        Win64Arg::Xmm { .. } => unreachable!(),
    }

    for (i, &arg) in args.iter().enumerate() {
        let slot = (i as u32) * 8;
        match arg {
            Win64Arg::Gpr { reg } if reg == RBX => {
                buf.mov_r64_rbx(R10, 0);
                buf.mov_rsp_r64(slot, R10);
            }
            Win64Arg::Gpr { reg } if reg == RSP => {
                buf.lea_r64_rbx(R10, 8);
                buf.mov_rsp_r64(slot, R10);
            }
            Win64Arg::Imm64 { val, .. } => {
                buf.mov_r64_imm64(R10, val);
                buf.mov_rsp_r64(slot, R10);
            }
            Win64Arg::OrigRsp { disp, .. } => {
                buf.mov_r64_rbx(R10, disp + 8);
                buf.mov_rsp_r64(slot, R10);
            }
            _ => {}
        }
    }

    for (i, &arg) in args.iter().take(4).enumerate() {
        let slot = (i as u32) * 8;
        if arg.is_float() {
            buf.movq_xmm_rsp(i as u8, slot);
            if opts.duplicate_fp_in_gpr {
                buf.mov_r64_rsp(WIN64_ARG_GPRS[i], slot);
            }
        } else {
            buf.mov_r64_rsp(WIN64_ARG_GPRS[i], slot);
        }
    }

    if opts.emit_vzeroupper {
        buf.vzeroupper();
    }
    buf.call_r64(R11);
    if opts.copy_f64_ret_to_rax {
        buf.movq_r64_xmm(RAX, 0);
    }

    buf.mov_r64_r64(RSP, RBX);
    buf.pop_r64(RBX);
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-Dependency Unit Tests (Byte-Level Encodings & Fixup Verification)
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
        haystack.windows(needle.len()).any(|w| w == needle)
    }

    #[test]
    fn test_exact_vex3_avx2_encodings() {
        let mut b = X64Buf::new();

        b.vpxor(15, 15, 15);
        assert_eq!(&b.bytes, &[0xC4, 0x41, 0x05, 0xEF, 0xFF]);
        b.bytes.clear();

        b.vpcmpeqd(14, 14, 14);
        assert_eq!(&b.bytes, &[0xC4, 0x41, 0x0D, 0x76, 0xF6]);
        b.bytes.clear();

        b.vmovdqu_load(0, RDI);
        assert_eq!(&b.bytes, &[0xC4, 0xE1, 0x7E, 0x6F, 0x07]);
        b.bytes.clear();

        b.vmovdqu_store(RSI, 0);
        assert_eq!(&b.bytes, &[0xC4, 0xE1, 0x7E, 0x7F, 0x06]);
        b.bytes.clear();

        b.vmovdqu_load(0, R12);
        assert_eq!(&b.bytes, &[0xC4, 0xC1, 0x7E, 0x6F, 0x04, 0x24]);
        b.bytes.clear();

        b.vmovdqu_load(0, 13);
        assert_eq!(&b.bytes, &[0xC4, 0xC1, 0x7E, 0x6F, 0x45, 0x00]);
        b.bytes.clear();

        b.vmovd_xmm_r32(5, RAX);
        assert_eq!(&b.bytes, &[0xC4, 0xE1, 0x79, 0x6E, 0xE8]);
        b.bytes.clear();

        b.vpbroadcastd_ymm_xmm(5, 5);
        assert_eq!(&b.bytes, &[0xC4, 0xE2, 0x7D, 0x58, 0xED]);
        b.bytes.clear();

        b.vpminud(2, 0, 1);
        assert_eq!(&b.bytes, &[0xC4, 0xE2, 0x7D, 0x3B, 0xD1]);
        b.bytes.clear();

        b.vpslld_imm(2, 0, 13);
        assert_eq!(&b.bytes, &[0xC4, 0xE1, 0x6D, 0x72, 0xF0, 0x0D]);
        b.bytes.clear();

        b.vpsrld_imm(3, 0, 19);
        assert_eq!(&b.bytes, &[0xC4, 0xE1, 0x65, 0x72, 0xD0, 0x13]);
        b.bytes.clear();

        b.vptest(15, 15);
        assert_eq!(&b.bytes, &[0xC4, 0x42, 0x7D, 0x17, 0xFF]);
        b.bytes.clear();

        b.vzeroupper();
        assert_eq!(&b.bytes, &[0xC5, 0xF8, 0x77]);
    }

    #[test]
    fn test_checked_vs_verified_no_trap_elision_and_wk_fuel_mul() {
        let emit = |wk: u32, verified: bool, ops: &[MapU32Op]| {
            let mut buf = X64Buf::new();
            let traps = TrapLabels {
                trap_math: buf.new_label(),
                trap_fuel: buf.new_label(),
                trap_oob: buf.new_label(),
            };
            emit_par_map_u32_avx2(
                &mut buf,
                ops,
                wk,
                verified,
                Avx2Dispatch::InlineProbe,
                &mut Vec::new(),
                traps,
            );
            buf.bind(traps.trap_math);
            buf.bind(traps.trap_fuel);
            buf.bind(traps.trap_oob);
            buf.finish_fixups().unwrap();
            buf.bytes
        };

        let ops = [
            MapU32Op::AddConst(1),
            MapU32Op::RolConst(13),
            MapU32Op::BitXorConst(0x9E37_79B9),
        ];
        let checked_bytes = emit(1, false, &ops);
        let fast_bytes = emit(1, true, &ops);
        let mul_wk_bytes = emit(5, true, &ops);

        assert!(contains_subslice(
            &checked_bytes,
            &[0xC4, 0x41, 0x05, 0xEF, 0xFF]
        ));
        assert!(contains_subslice(
            &checked_bytes,
            &[0xC4, 0x41, 0x0D, 0x76, 0xF6]
        ));
        assert!(contains_subslice(
            &checked_bytes,
            &[0xC4, 0x42, 0x7D, 0x17, 0xFF]
        ));
        assert!(contains_subslice(&checked_bytes, &[0xC4, 0xE2, 0x7D, 0x3B]));

        assert!(!contains_subslice(
            &fast_bytes,
            &[0xC4, 0x41, 0x05, 0xEF, 0xFF]
        ));
        assert!(!contains_subslice(
            &fast_bytes,
            &[0xC4, 0x42, 0x7D, 0x17, 0xFF]
        ));
        assert!(!contains_subslice(&fast_bytes, &[0xC4, 0xE2, 0x7D, 0x3B]));
        assert!(contains_subslice(&fast_bytes, &[0xC5, 0xF8, 0x77]));
        assert!(fast_bytes.len() < checked_bytes.len());

        assert!(!contains_subslice(&fast_bytes, &[0x49, 0xF7, 0xE0]));
        assert!(contains_subslice(
            &mul_wk_bytes,
            &[0x49, 0xF7, 0xE0, 0x0F, 0x80]
        ));
    }

    #[test]
    fn test_var_shift_checked_uses_vpsllvd_and_vpminud() {
        let mut buf = X64Buf::new();
        emit_avx2_checked_var_shift_u32(&mut buf, true, 0, 0, 1, 13, true);
        assert_eq!(
            &buf.bytes,
            &[
                0xC4, 0xC2, 0x75, 0x3B, 0xD5, // vpminud  ymm2, ymm1, ymm13 (rm=13 -> VEX.B=0)
                0xC4, 0xE1, 0x6D, 0x76, 0xD1, // vpcmpeqd ymm2, ymm2, ymm1
                0xC4, 0xC1, 0x6D, 0xDF, 0xD6, // vpandn   ymm2, ymm2, ymm14 (rm=14 -> VEX.B=0)
                0xC4, 0x61, 0x05, 0xEB, 0xFA, // vpor     ymm15, ymm15, ymm2 (reg=15 -> VEX.R=0)
                0xC4, 0xE2, 0x7D, 0x47, 0xC1, // vpsllvd  ymm0, ymm0, ymm1
            ]
        );
    }

    #[test]
    fn test_avx2_fold_scan_encodings_and_fixups() {
        let mut b = X64Buf::new();
        b.vpmaxud(0, 1, 2);
        assert_eq!(&b.bytes, &[0xC4, 0xE2, 0x75, 0x3F, 0xC2]);
        b.bytes.clear();

        b.vperm2i128(2, 13, 0, 0x20);
        assert_eq!(&b.bytes, &[0xC4, 0xE3, 0x15, 0x46, 0xD0, 0x20]);
        b.bytes.clear();

        b.vpalignr(2, 0, 1, 12);
        assert_eq!(&b.bytes, &[0xC4, 0xE3, 0x7D, 0x0F, 0xD1, 0x0C]);
        b.bytes.clear();

        b.vextracti128(2, 0, 1);
        assert_eq!(&b.bytes, &[0xC4, 0xE3, 0x7D, 0x39, 0xC2, 0x01]);
        b.bytes.clear();

        b.vpextrd(R8, 2, 3);
        assert_eq!(&b.bytes, &[0xC4, 0xC3, 0x79, 0x16, 0xD0, 0x03]);
        b.bytes.clear();

        b.vpshufd(2, 0, 0xB1);
        assert_eq!(&b.bytes, &[0xC4, 0xE1, 0x7D, 0x70, 0xD0, 0xB1]);

        for op in [
            AssocU32Op::AddWrap,
            AssocU32Op::MulWrap,
            AssocU32Op::BitAnd,
            AssocU32Op::BitOr,
            AssocU32Op::BitXor,
            AssocU32Op::MinU32,
            AssocU32Op::MaxU32,
        ] {
            let mut fold_buf = X64Buf::new();
            let traps = TrapLabels {
                trap_math: fold_buf.new_label(),
                trap_fuel: fold_buf.new_label(),
                trap_oob: fold_buf.new_label(),
            };
            emit_par_fold_u32_avx2(
                &mut fold_buf,
                op,
                2,
                Avx2Dispatch::InlineProbe,
                &mut Vec::new(),
                traps,
            );
            fold_buf.bind(traps.trap_math);
            fold_buf.bind(traps.trap_fuel);
            fold_buf.bind(traps.trap_oob);
            fold_buf.finish_fixups().unwrap();
            assert!(contains_subslice(&fold_buf.bytes, &[0xC5, 0xF8, 0x77]));

            let mut scan_buf = X64Buf::new();
            let traps = TrapLabels {
                trap_math: scan_buf.new_label(),
                trap_fuel: scan_buf.new_label(),
                trap_oob: scan_buf.new_label(),
            };
            emit_par_scan_u32_avx2(
                &mut scan_buf,
                op,
                1,
                Avx2Dispatch::InlineProbe,
                &mut Vec::new(),
                traps,
            );
            scan_buf.bind(traps.trap_math);
            scan_buf.bind(traps.trap_fuel);
            scan_buf.bind(traps.trap_oob);
            scan_buf.finish_fixups().unwrap();
            assert!(contains_subslice(&scan_buf.bytes, &[0xC5, 0xF8, 0x77]));
        }
    }

    #[test]
    fn test_unified_two_pass_bss_fixups_on_cached_avx2_dispatch() {
        let layout = BssLayout::compute(4 * 1024 * 1024).unwrap();
        let mut buf = X64Buf::new();
        let mut bss_fixups = Vec::new();
        let traps = TrapLabels {
            trap_math: buf.new_label(),
            trap_fuel: buf.new_label(),
            trap_oob: buf.new_label(),
        };

        emit_boot_init(
            &mut buf,
            X64TargetOs::LinuxElf64,
            layout.arena_bytes,
            false,
            &mut bss_fixups,
        );
        emit_par_map_u32_avx2(
            &mut buf,
            &[MapU32Op::AddWrapConst(1)],
            1,
            true,
            Avx2Dispatch::CachedBssFlag,
            &mut bss_fixups,
            traps,
        );
        emit_par_fold_u32_avx2(
            &mut buf,
            AssocU32Op::AddWrap,
            1,
            Avx2Dispatch::CachedBssFlag,
            &mut bss_fixups,
            traps,
        );
        emit_par_scan_u32_avx2(
            &mut buf,
            AssocU32Op::BitXor,
            1,
            Avx2Dispatch::CachedBssFlag,
            &mut bss_fixups,
            traps,
        );
        buf.bind(traps.trap_math);
        buf.bind(traps.trap_fuel);
        buf.bind(traps.trap_oob);

        buf.finish_fixups().unwrap();
        buf.apply_bss_fixups(&bss_fixups, 0x40_1000, 0x40_5000, &layout)
            .unwrap();

        let flag_refs: Vec<_> = bss_fixups
            .iter()
            .filter(|f| f.target == BssTarget::Avx2Flag)
            .collect();
        assert_eq!(flag_refs.len(), 4);
        for f in flag_refs {
            let disp = i32::from_le_bytes(
                buf.bytes[f.disp_offset..f.disp_offset + 4]
                    .try_into()
                    .unwrap(),
            );
            let next_ip = 0x40_1000i64 + (f.disp_offset as i64) + 4;
            assert_eq!(next_ip + (disp as i64), 0x40_5000);
        }
    }

    #[test]
    fn test_default_4mib_layout_and_win64_2gib_limit() {
        let layout = BssLayout::compute(4 * 1024 * 1024).unwrap();
        assert_eq!(layout.avx2_flag_off, 0x0000);
        assert_eq!(layout.var_table_off, 0x1000);
        assert_eq!(layout.arena_off, 0x9000);
        assert_eq!(layout.total_size, 4_231_168);

        let max_arena = 4096 * 1024 * 1024;
        let max_layout = BssLayout::compute(max_arena).unwrap();
        assert_eq!(max_layout.total_size, 0x1_0000_9000);

        let mut buf = X64Buf::new();
        let mut bss_fixups = Vec::new();
        emit_boot_init(
            &mut buf,
            X64TargetOs::LinuxElf64,
            max_arena,
            false,
            &mut bss_fixups,
        );
        buf.finish_fixups().unwrap();
        buf.apply_bss_fixups(&bss_fixups, 0x40_1000, 0x40_4000, &max_layout)
            .unwrap();
        assert!(contains_subslice(&buf.bytes, &[0x4C, 0x8D, 0x2D]));
        assert!(contains_subslice(
            &buf.bytes,
            &[0x49, 0xBE, 0x00, 0x00, 0x00, 0x00, 0x01, 0x00, 0x00, 0x00]
        ));
        assert!(contains_subslice(&buf.bytes, &[0x4D, 0x01, 0xEE]));

        assert!(matches!(
            build_pe32plus_bss_section(0x4000, &max_layout),
            Err(BssLayoutError::Win64ImageTooLarge { .. })
        ));

        let win_ok = BssLayout::compute(1024 * 1024 * 1024).unwrap();
        let (sec, img_sz) = build_pe32plus_bss_section(0x4000, &win_ok).unwrap();
        assert_eq!(sec.size_of_raw_data, 0);
        assert_eq!(sec.ptr_to_raw_data, 0);
        assert_eq!(sec.characteristics, 0xC000_0080);
        assert_eq!(img_sz, 0x4000_D000);
    }

    #[test]
    fn test_exact_rip_rel_patch_for_flag_and_win64_peb_save() {
        let layout = BssLayout::compute(64 * 1024).unwrap();
        let mut buf = X64Buf::new();
        let mut bss_fixups = Vec::new();
        emit_boot_init(
            &mut buf,
            X64TargetOs::Win64Pe32Plus,
            64 * 1024,
            true,
            &mut bss_fixups,
        );
        buf.finish_fixups().unwrap();
        buf.apply_bss_fixups(&bss_fixups, 0x1000, 0x4000, &layout)
            .unwrap();

        assert_eq!(&buf.bytes[..3], &[0x49, 0x89, 0xCF]);

        let f_flag = bss_fixups
            .iter()
            .find(|f| f.target == BssTarget::Avx2Flag)
            .unwrap();
        let flag_disp = i32::from_le_bytes(
            buf.bytes[f_flag.disp_offset..f_flag.disp_offset + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(0x1000 + f_flag.disp_offset as i64 + 4 + flag_disp as i64, 0x4000);

        let f_arena = bss_fixups
            .iter()
            .find(|f| f.target == BssTarget::ArenaBase)
            .unwrap();
        let arena_disp = i32::from_le_bytes(
            buf.bytes[f_arena.disp_offset..f_arena.disp_offset + 4]
                .try_into()
                .unwrap(),
        );
        assert_eq!(0x1000 + f_arena.disp_offset as i64 + 4 + arena_disp as i64, 0xD000);
    }

    #[test]
    fn test_win64_minimal_xmm_mask_and_frame_alignment() {
        assert_eq!(par_map_u32_xmm_mask(0, false), 0);
        assert_eq!(par_map_u32_xmm_mask(1, false), 0);
        assert_eq!(Win64XmmFrame::new(0, 8).frame_bytes, 0);

        assert_eq!(par_map_u32_xmm_mask(2, false), 1 << 6);
        assert_eq!(Win64XmmFrame::new(1 << 6, 8).frame_bytes, 24);
        assert_eq!(Win64XmmFrame::new(1 << 6, 0).frame_bytes, 16);

        assert_eq!(par_map_u32_xmm_mask(8, true), 0xDFC0);
        assert_eq!(Win64XmmFrame::new(0xDFC0, 8).frame_bytes, 152);

        let mut b = X64Buf::new();
        let frame = emit_win64_xmm_save(&mut b, XMM_MASK_WIN64_ALL, 8);
        assert_eq!(frame.frame_bytes, 168);
        assert_eq!(&b.bytes[..7], &[0x48, 0x81, 0xEC, 0xA8, 0x00, 0x00, 0x00]);
        assert!(contains_subslice(&b.bytes, &[0x0F, 0x29, 0x34, 0x24]));
        assert!(contains_subslice(&b.bytes, &[0x0F, 0x29, 0x7C, 0x24, 0x10]));
        assert!(contains_subslice(
            &b.bytes,
            &[0x44, 0x0F, 0x29, 0x44, 0x24, 0x20]
        ));
        assert!(contains_subslice(
            &b.bytes,
            &[0x44, 0x0F, 0x29, 0xB4, 0x24, 0x80, 0x00, 0x00, 0x00]
        ));
        assert!(contains_subslice(
            &b.bytes,
            &[0x44, 0x0F, 0x29, 0xBC, 0x24, 0x90, 0x00, 0x00, 0x00]
        ));

        let restore_start = b.bytes.len();
        emit_win64_xmm_restore(&mut b, frame);
        let restore = &b.bytes[restore_start..];
        assert!(contains_subslice(restore, &[0x0F, 0x28, 0x34, 0x24]));
        assert!(contains_subslice(
            restore,
            &[0x44, 0x0F, 0x28, 0xBC, 0x24, 0x90, 0x00, 0x00, 0x00]
        ));
        assert_eq!(
            &restore[restore.len() - 7..],
            &[0x48, 0x81, 0xC4, 0xA8, 0x00, 0x00, 0x00]
        );
    }

    #[test]
    fn test_win64_ffi_call_6_args_vararg_fp_and_stack_slots() {
        let mut b = X64Buf::new();
        let args = [
            Win64Arg::Gpr { reg: RDX },
            Win64Arg::Xmm { reg: 7 },
            Win64Arg::Gpr { reg: RCX },
            Win64Arg::OrigRsp {
                disp: 0x20,
                is_float: false,
            },
            Win64Arg::Imm64 {
                val: 0x1122_3344,
                is_float: false,
            },
            Win64Arg::Gpr { reg: R10 },
        ];
        emit_win64_ffi_call(
            &mut b,
            Win64Arg::Gpr { reg: R10 },
            &args,
            Win64FfiOpts {
                duplicate_fp_in_gpr: true,
                emit_vzeroupper: true,
                copy_f64_ret_to_rax: true,
            },
        )
        .unwrap();

        assert_eq!(
            &b.bytes[..12],
            &[0x53, 0x48, 0x89, 0xE3, 0x48, 0x83, 0xE4, 0xF0, 0x48, 0x83, 0xEC, 0x30]
        );
        assert!(contains_subslice(&b.bytes, &[0x4D, 0x89, 0xD3]));
        assert!(contains_subslice(&b.bytes, &[0x4C, 0x8B, 0x53, 0x28]));
        assert!(contains_subslice(&b.bytes, &[0x48, 0x8B, 0x0C, 0x24]));
        assert!(contains_subslice(
            &b.bytes,
            &[0x66, 0x48, 0x0F, 0x6E, 0x4C, 0x24, 0x08]
        ));
        assert!(contains_subslice(&b.bytes, &[0x48, 0x8B, 0x54, 0x24, 0x08]));
        assert!(contains_subslice(&b.bytes, &[0x4C, 0x8B, 0x44, 0x24, 0x10]));
        assert!(contains_subslice(&b.bytes, &[0x4C, 0x8B, 0x4C, 0x24, 0x18]));
        assert!(b.bytes.ends_with(&[
            0xC5, 0xF8, 0x77, // vzeroupper
            0x41, 0xFF, 0xD3, // call r11
            0x66, 0x48, 0x0F, 0x7E, 0xC0, // movq rax, xmm0
            0x48, 0x89, 0xDC, // mov rsp, rbx
            0x5B, // pop rbx
        ]));

        let opts = Win64FfiOpts {
            duplicate_fp_in_gpr: false,
            emit_vzeroupper: false,
            copy_f64_ret_to_rax: false,
        };
        let seven = [Win64Arg::Imm64 {
            val: 0,
            is_float: false,
        }; 7];
        assert!(emit_win64_ffi_call(&mut b, Win64Arg::Gpr { reg: RAX }, &seven, opts).is_err());
        assert!(emit_win64_ffi_call(&mut b, Win64Arg::Xmm { reg: 0 }, &[], opts).is_err());
    }

    #[test]
    fn test_gear2_lea_bmi2_and_bitwise64_exact_encodings() {
        let mut b = X64Buf::new();

        b.lea3_r64(RAX, RDI, R8, 2, 8).unwrap();
        assert_eq!(&b.bytes, &[0x4A, 0x8D, 0x44, 0x87, 0x08]);
        b.bytes.clear();

        b.lea32_r32(RAX, RDI, RSI, 3, 0x1234).unwrap();
        assert_eq!(&b.bytes, &[0x8D, 0x84, 0xF7, 0x34, 0x12, 0x00, 0x00]);
        b.bytes.clear();

        b.lea2_r64(R9, 13, R12, 1).unwrap();
        assert_eq!(&b.bytes, &[0x4F, 0x8D, 0x4C, 0x65, 0x00]);
        b.bytes.clear();

        b.lea2_r64(RAX, RDI, RSP, 0).unwrap();
        assert_eq!(&b.bytes, &[0x48, 0x8D, 0x04, 0x3C]);
        assert!(b.lea2_r64(RAX, RDI, RSP, 1).is_err());
        assert!(b.lea2_r64(RAX, RDI, RSI, 4).is_err());
        b.bytes.clear();

        b.rorx_r32(RAX, RDI, 19).unwrap();
        assert_eq!(&b.bytes, &[0xC4, 0xE3, 0x7B, 0xF0, 0xC7, 0x13]);
        b.bytes.clear();

        b.rorx_r64(R9, R10, 7).unwrap();
        assert_eq!(&b.bytes, &[0xC4, 0x43, 0xFB, 0xF0, 0xCA, 0x07]);
        assert!(b.rorx_r32(RAX, RDI, 32).is_err());
        assert!(b.rorx_r64(RAX, RDI, 64).is_err());
        b.bytes.clear();

        b.shlx_r64(RAX, RDI, RSI);
        assert_eq!(&b.bytes, &[0xC4, 0xE2, 0xC9, 0xF7, 0xC7]);
        b.bytes.clear();

        b.shrx_r64(R8, R9, R10);
        assert_eq!(&b.bytes, &[0xC4, 0x42, 0xAB, 0xF7, 0xC1]);
        b.bytes.clear();

        b.and_r64_r64(RAX, RDI);
        b.or_r64_r64(RAX, RSI);
        b.xor_r64_r64(R8, R9);
        assert_eq!(
            &b.bytes,
            &[0x48, 0x21, 0xF8, 0x48, 0x09, 0xF0, 0x4D, 0x31, 0xC8]
        );
        b.bytes.clear();

        emit_bmi2_probe_eax(&mut b);
        b.finish_fixups().unwrap();
        assert!(contains_subslice(
            &b.bytes,
            &[0xF7, 0xC3, 0x00, 0x01, 0x00, 0x00]
        ));
    }
}
