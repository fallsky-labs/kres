#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ast::{BinOp, CompileError, ResourceClass, ValueType};
use crate::ir::{IrExpr, IrFn, IrProgram, IrStmt, MemWidth};

// ============================================================================
// 1. Mach-O 64-bit Constants (Apple Silicon / macOS 14+ ARM64, 16 KiB Pages)
//    - __PAGEZERO: [0, 0x1_0000_0000)                     (---, fileoff=0)
//    - __TEXT:     __text, __stubs, __const               (R-X, 16 KiB aligned)
//    - __DATA:     __got (non-lazy ptrs), __bss (zerofill)(RW-, 16 KiB aligned)
//    - __LINKEDIT: bind info, symtab, indirect syms,      (R--, 16 KiB aligned)
//                  strtab, ad-hoc SHA-256 CS_SuperBlob
// ============================================================================

const MH_MAGIC_64: u32 = 0xFEED_FACF;
const CPU_TYPE_ARM64: u32 = 0x0100_000C;
const CPU_SUBTYPE_ARM64_ALL: u32 = 0;
const MH_EXECUTE: u32 = 2;
const MH_NOUNDEFS: u32 = 0x0000_0001;
const MH_DYLDLINK: u32 = 0x0000_0004;
const MH_TWOLEVEL: u32 = 0x0000_0080;
const MH_PIE: u32 = 0x0020_0000;
const MH_FLAGS: u32 = MH_NOUNDEFS | MH_DYLDLINK | MH_TWOLEVEL | MH_PIE;

const PAGE_ALIGN_16K: u64 = 0x4000; // Mandatory on Apple Silicon
const CS_PAGE_SIZE: usize = 4096;
const CS_PAGE_SHIFT: u8 = 12;

const VM_BASE: u64 = 0x0001_0000_0000;

const LC_SYMTAB: u32 = 0x0000_0002;
const LC_DYSYMTAB: u32 = 0x0000_000B;
const LC_LOAD_DYLIB: u32 = 0x0000_000C;
const LC_LOAD_DYLINKER: u32 = 0x0000_000E;
const LC_SEGMENT_64: u32 = 0x0000_0019;
const LC_CODE_SIGNATURE: u32 = 0x0000_001D;
const LC_BUILD_VERSION: u32 = 0x0000_0032;
const LC_DYLD_INFO_ONLY: u32 = 0x8000_0022;
const LC_MAIN: u32 = 0x8000_0028;

const VM_PROT_NONE: u32 = 0;
const VM_PROT_READ: u32 = 1;
const VM_PROT_WRITE: u32 = 2;
const VM_PROT_EXECUTE: u32 = 4;

const S_REGULAR: u32 = 0x0000_0000;
const S_ZEROFILL: u32 = 0x0000_0001;
const S_NON_LAZY_SYMBOL_POINTERS: u32 = 0x0000_0006;
const S_SYMBOL_STUBS: u32 = 0x0000_0008;
const S_ATTR_SOME_INSTRUCTIONS: u32 = 0x0000_0400;
const S_ATTR_PURE_INSTRUCTIONS: u32 = 0x8000_0000;

const PLATFORM_MACOS: u32 = 1;
const MACOS_14_0_0: u32 = 0x000E_0000;
const N_UNDF_EXT: u8 = 0x01;
const LIB_ORDINAL_1_DESC: u16 = 0x0100;

// Dyld bind opcodes
const BIND_OPCODE_DONE: u8 = 0x00;
const BIND_OPCODE_SET_DYLIB_ORDINAL_IMM: u8 = 0x10;
const BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM: u8 = 0x40;
const BIND_OPCODE_SET_TYPE_IMM: u8 = 0x50;
const BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB: u8 = 0x70;
const BIND_OPCODE_DO_BIND: u8 = 0x90;
const BIND_TYPE_POINTER: u8 = 1;

// Code signature (big-endian) constants
const CSMAGIC_EMBEDDED_SIGNATURE: u32 = 0xFADE_0CC0;
const CSMAGIC_CODEDIRECTORY: u32 = 0xFADE_0C02;
const CSSLOT_CODEDIRECTORY: u32 = 0;
const CS_CD_VERSION: u32 = 0x0002_0400;
const CS_ADHOC: u32 = 0x0000_0002;
const CS_LINKER_SIGNED: u32 = 0x0002_0000;
const CS_CD_FLAGS: u32 = CS_ADHOC | CS_LINKER_SIGNED;
const CS_HASHTYPE_SHA256: u8 = 2;
const CS_SHA256_LEN: usize = 32;
const CS_EXECSEG_MAIN_BINARY: u64 = 1;
const CS_CD_HEADER_SIZE: usize = 88;
const CS_IDENT: &[u8] = b"kres\0";

const DYLINKER_PATH: &[u8] = b"/usr/lib/dyld\0";
const LIBSYSTEM_PATH: &[u8] = b"/usr/lib/libSystem.B.dylib\0";

// Imported libSystem.B.dylib symbols (order defines __stubs and __got slots)
const IMPORTS: [&[u8]; 8] = [
    b"_write\0",
    b"_read\0",
    b"_open\0",
    b"_close\0",
    b"_exit\0",
    b"_fchmod\0",
    b"_clock_gettime_nsec_np\0",
    b"_getentropy\0",
];
const STUB_WRITE: usize = 0;
const STUB_READ: usize = 1;
const STUB_OPEN: usize = 2;
const STUB_CLOSE: usize = 3;
const STUB_EXIT: usize = 4;
const STUB_FCHMOD: usize = 5;
const STUB_CLOCK_GETTIME_NSEC_NP: usize = 6;
const STUB_GETENTROPY: usize = 7;
const STUB_SIZE: usize = 12; // adrp x16, got@PAGE; ldr x16, [x16, got@PAGEOFF]; br x16

// Darwin flags
const O_RDONLY: u64 = 0x0000;
const O_WRONLY_CREAT_TRUNC: u64 = 0x0601; // O_WRONLY (1) | O_CREAT (0x200) | O_TRUNC (0x400)
const DEFAULT_FILE_MODE: u64 = 0o644;
const CLOCK_UPTIME_RAW_ARG: u64 = 6;

// Static variable & metadata layout inside __bss
const MAX_SLOTS: usize = 4096;
const INIT_ARGC_SLOT: usize = MAX_SLOTS; // __bss + 0x8000
const INIT_ARGV_SLOT: usize = MAX_SLOTS + 1; // __bss + 0x8008
const ARENA_HEADER_SIZE: u64 = 0x0000_9000;

// Apple AAPCS64 registers (x18 is platform-reserved — never touched!)
const X0: u8 = 0;
const X1: u8 = 1;
const X2: u8 = 2;
const X3: u8 = 3;
const X4: u8 = 4;
const X5: u8 = 5;
const X9: u8 = 9;
const X10: u8 = 10;
const X11: u8 = 11;
const X12: u8 = 12;
const X13: u8 = 13;
const X14: u8 = 14;
const X15: u8 = 15;
const X16: u8 = 16; // Scratch for slot address / GOT stub
const X19: u8 = 19; // VAR_BASE (__bss, computed PC-relatively for PIE)
const X20: u8 = 20; // Fuel (I-8)
const X21: u8 = 21; // ARENA_PTR (I-6)
const X22: u8 = 22; // ARENA_END
const X23: u8 = 23; // ARENA_BASE (__bss + 0x9000)
const XZR: u8 = 31;

const D0: u8 = 0;
const D1: u8 = 1;

// AArch64 condition codes
const COND_EQ: u8 = 0x0;
const COND_NE: u8 = 0x1;
const COND_CS: u8 = 0x2; // HS / unsigned >=
const COND_CC: u8 = 0x3; // LO / unsigned <
const COND_MI: u8 = 0x4; // Negative (signed < 0 / float <)
const COND_HI: u8 = 0x8; // Unsigned >
const COND_LS: u8 = 0x9; // Unsigned <= / float <=
const COND_GE: u8 = 0xA; // Signed >= / float >=
const COND_GT: u8 = 0xC; // Signed > / float >

#[inline]
const fn align_up(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

#[inline]
const fn align_up_usize(val: usize, align: usize) -> usize {
    (val + align - 1) & !(align - 1)
}

fn push_fixed_name16(buf: &mut Vec<u8>, name: &str) {
    let mut fixed = [0u8; 16];
    let bytes = name.as_bytes();
    let n = bytes.len().min(16);
    fixed[..n].copy_from_slice(&bytes[..n]);
    buf.extend_from_slice(&fixed);
}

#[derive(Clone, Copy)]
enum FixupKind {
    B,
    Bl,
    BCond(u8),
    Cbz(u8),
    Cbnz(u8),
}

#[derive(Clone, Copy)]
enum AdrpTarget {
    Rodata(usize),
    Bss(u64),
}

// ============================================================================
// 2. Raw AArch64 PIE Assembler & Mach-O 64-bit Builder
// ============================================================================

struct MachOArm64Emitter {
    code: Vec<u8>,
    rodata: Vec<u8>,
    labels: BTreeMap<String, usize>,
    branch_fixups: Vec<(usize, FixupKind, String)>,
    adrp_add_fixups: Vec<(usize, u8, AdrpTarget)>,
}

impl MachOArm64Emitter {
    fn new() -> Self {
        Self {
            code: Vec::new(),
            rodata: Vec::new(),
            labels: BTreeMap::new(),
            branch_fixups: Vec::new(),
            adrp_add_fixups: Vec::new(),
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

    // ---- PC-relative addressing (PIE/ASLR-safe) ----

    fn adrp_add_rodata(&mut self, rd: u8, ro_off: usize) {
        self.adrp_add_fixups
            .push((self.code.len(), rd, AdrpTarget::Rodata(ro_off)));
        self.emit_u32(0x9000_0000 | (rd as u32)); // adrp rd, #0
        self.emit_u32(0x9100_0000 | ((rd as u32) << 5) | (rd as u32)); // add rd, rd, #0
    }

    fn adrp_add_bss(&mut self, rd: u8, bss_off: u64) {
        self.adrp_add_fixups
            .push((self.code.len(), rd, AdrpTarget::Bss(bss_off)));
        self.emit_u32(0x9000_0000 | (rd as u32)); // adrp rd, #0
        self.emit_u32(0x9100_0000 | ((rd as u32) << 5) | (rd as u32)); // add rd, rd, #0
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

    fn mov_r(&mut self, rd: u8, rn: u8) {
        self.emit_u32(0xAA00_03E0 | ((rn as u32) << 16) | (rd as u32));
    }

    fn mov_from_sp(&mut self, rd: u8) {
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

    fn cmp_imm12(&mut self, rn: u8, imm: u32) {
        self.emit_u32(0xF100_001F | ((imm & 0xFFF) << 10) | ((rn as u32) << 5));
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
        self.emit_u32(0xD340_FC00 | (shift << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn lsl_imm(&mut self, rd: u8, rn: u8, shift: u32) {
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
        self.emit_u32(0x0B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn sub_w_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x4B00_0000 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn ror_w_imm(&mut self, rd: u8, rn: u8, shift: u32) {
        let s = shift & 31;
        if s == 0 {
            self.emit_u32(0x2A00_03E0 | ((rn as u32) << 16) | (rd as u32));
        } else {
            self.emit_u32(
                0x1380_0000 | ((rn as u32) << 16) | (s << 10) | ((rn as u32) << 5) | (rd as u32),
            );
        }
    }

    fn rorv_w_r(&mut self, rd: u8, rn: u8, rm: u8) {
        self.emit_u32(0x1AC0_2C00 | ((rm as u32) << 16) | ((rn as u32) << 5) | (rd as u32));
    }

    fn cset(&mut self, rd: u8, cond: u8) {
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

    // ---- Branches & Calls ----

    fn b(&mut self, label: impl Into<String>) {
        self.branch_fixups
            .push((self.code.len(), FixupKind::B, label.into()));
        self.emit_u32(0x1400_0000);
    }

    fn bl(&mut self, label: impl Into<String>) {
        self.branch_fixups
            .push((self.code.len(), FixupKind::Bl, label.into()));
        self.emit_u32(0x9400_0000);
    }

    fn bl_stub(&mut self, stub_idx: usize) {
        self.bl(format!("__stub_{stub_idx}"));
    }

    fn bcond(&mut self, cond: u8, label: impl Into<String>) {
        self.branch_fixups
            .push((self.code.len(), FixupKind::BCond(cond), label.into()));
        self.emit_u32(0x5400_0000 | (cond as u32));
    }

    fn cbz(&mut self, rt: u8, label: impl Into<String>) {
        self.branch_fixups
            .push((self.code.len(), FixupKind::Cbz(rt), label.into()));
        self.emit_u32(0xB400_0000 | (rt as u32));
    }

    fn cbnz(&mut self, rt: u8, label: impl Into<String>) {
        self.branch_fixups
            .push((self.code.len(), FixupKind::Cbnz(rt), label.into()));
        self.emit_u32(0xB500_0000 | (rt as u32));
    }

    fn ret(&mut self) {
        self.emit_u32(0xD65F_03C0);
    }

    fn prologue_fn(&mut self) {
        self.emit_u32(0xA9BF_7BFD); // stp x29, x30, [sp, #-16]!
    }

    fn epilogue_fn(&mut self) {
        self.emit_u32(0xA8C1_7BFD); // ldp x29, x30, [sp], #16
    }

    // ---- Fail-Closed Guards ----

    fn emit_f64_finite_check_x0(&mut self) {
        self.lsr_imm(X9, X0, 52);
        self.movz(X10, 0x7FF, 0);
        self.and_r(X9, X9, X10);
        self.cmp_r(X9, X10);
        self.bcond(COND_EQ, "__trap_math");
    }

    fn emit_f64_binop_arith(&mut self, op: BinOp) {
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
        // Expects ptr in x0. Uses invariant x23 (ARENA_BASE) and x21 (ARENA_PTR).
        self.cmp_r(X0, X23);
        self.bcond(COND_CC, "__trap_oob");
        self.mov_imm64(X10, width);
        self.adds_r(X9, X0, X10);
        self.bcond(COND_CS, "__trap_oob");
        self.cmp_r(X9, X21);
        self.bcond(COND_HI, "__trap_oob");
    }

    fn emit_arena_range_check(&mut self) {
        // Expects ptr in x0, len in x2. Preserves x0, x2. Traps 104 on OOB.
        self.cmp_r(X0, X23);
        self.bcond(COND_CC, "__trap_oob");
        self.adds_r(X9, X0, X2);
        self.bcond(COND_CS, "__trap_oob");
        self.cmp_r(X9, X21);
        self.bcond(COND_HI, "__trap_oob");
    }

    fn emit_runtime(&mut self) {
        // 1. __rt_print_u64(x0 = val)
        self.label("__rt_print_u64");
        self.prologue_fn();
        self.sub_sp_imm(48);
        self.mov_from_sp(X9);
        self.add_imm(X9, X9, 48);
        self.mov_r(X10, X9);
        self.movz(X11, b'\n' as u16, 0);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X11, X10);
        self.movz(X12, 10, 0);
        let dloop = self.pc();
        self.udiv_r(X13, X0, X12);
        self.msub_r(X14, X13, X12, X0);
        self.add_imm(X14, X14, b'0' as u32);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X14, X10);
        self.mov_r(X0, X13);
        let back = ((dloop as isize - self.pc() as isize) / 4) as i32;
        self.emit_u32(0xB500_0000 | (((back & 0x7_FFFF) as u32) << 5) | (X0 as u32));
        self.sub_r(X2, X9, X10);
        self.mov_r(X1, X10);
        self.movz(X0, 1, 0);
        self.bl_stub(STUB_WRITE);
        self.add_sp_imm(48);
        self.epilogue_fn();
        self.ret();

        // 2. __rt_print_f64(x0 = f64_bits)
        self.label("__rt_print_f64");
        self.prologue_fn();
        self.sub_sp_imm(64);
        self.emit_f64_finite_check_x0();
        self.lsr_imm(X15, X0, 63);
        self.mov_imm64(X9, 0x7FFF_FFFF_FFFF_FFFF);
        self.and_r(X0, X0, X9);
        let nz_patch = self.pc();
        self.emit_u32(0xB500_0000 | (X0 as u32));
        self.movz(X15, 0, 0);
        let after_nz = self.pc();
        let nz_off = ((after_nz as isize - nz_patch as isize) / 4) as u32;
        let patched_nz = 0xB500_0000 | ((nz_off & 0x7_FFFF) << 5) | (X0 as u32);
        self.code[nz_patch..nz_patch + 4].copy_from_slice(&patched_nz.to_le_bytes());

        self.mov_imm64(X9, 0x43F0_0000_0000_0000_u64);
        self.cmp_r(X0, X9);
        self.bcond(COND_CS, "__trap_math");
        self.fmov_d_x(D0, X0);
        self.fcvtzu_x_d(X13, D0);
        self.ucvtf_d_x(D1, X13);
        self.fsub_d(D0, D0, D1);
        self.mov_imm64(X9, 1_000_000.0_f64.to_bits());
        self.fmov_d_x(D1, X9);
        self.fmul_d(D0, D0, D1);
        self.fcvtzu_x_d(X14, D0);
        self.mov_imm64(X9, 999_999);
        self.cmp_r(X14, X9);
        let clamp_patch = self.pc();
        self.emit_u32(0x5400_0000 | (COND_LS as u32));
        self.mov_r(X14, X9);
        let after_clamp = self.pc();
        let clamp_off = ((after_clamp as isize - clamp_patch as isize) / 4) as u32;
        let patched_clamp = 0x5400_0000 | ((clamp_off & 0x7_FFFF) << 5) | (COND_LS as u32);
        self.code[clamp_patch..clamp_patch + 4].copy_from_slice(&patched_clamp.to_le_bytes());

        self.mov_from_sp(X9);
        self.add_imm(X9, X9, 64);
        self.mov_r(X10, X9);
        self.movz(X11, b'\n' as u16, 0);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X11, X10);
        self.movz(X12, 10, 0);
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
        self.movz(X11, b'.' as u16, 0);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X11, X10);
        let iloop = self.pc();
        self.udiv_r(X4, X13, X12);
        self.msub_r(X5, X4, X12, X13);
        self.add_imm(X5, X5, b'0' as u32);
        self.sub_imm(X10, X10, 1);
        self.str_u8_0(X5, X10);
        self.mov_r(X13, X4);
        let iback = ((iloop as isize - self.pc() as isize) / 4) as i32;
        self.emit_u32(0xB500_0000 | (((iback & 0x7_FFFF) as u32) << 5) | (X13 as u32));
        let sign_patch = self.pc();
        self.emit_u32(0xB400_0000 | (X15 as u32));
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
        self.bl_stub(STUB_WRITE);
        self.add_sp_imm(64);
        self.epilogue_fn();
        self.ret();

        // 3. __rt_zong(x0) -> x0 = reverse_low_6_bits(x0)
        self.label("__rt_zong");
        self.movz(X9, 0x3F, 0);
        self.and_r(X0, X0, X9);
        self.movz(X10, 0, 0);
        self.movz(X11, 6, 0);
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

        // 4. Hardware Fail-Stop Traps (101..=105) calling libSystem _write(2, ...) + _exit(code)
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
            self.adrp_add_rodata(X1, off);
            self.mov_imm64(X2, len as u64);
            self.bl_stub(STUB_WRITE);
            self.movz(X0, code, 0);
            self.bl_stub(STUB_EXIT);
        }
    }

    fn build_macho(mut self, arena_size: u64) -> Vec<u8> {
        let num_imports = IMPORTS.len();
        let stubs_len = (num_imports * STUB_SIZE) as u64;
        let got_len = (num_imports * 8) as u64;
        let bss_size = ARENA_HEADER_SIZE + arena_size;

        // ---- Compute Load Command sizes ----
        // 0: LC_SEGMENT_64 __PAGEZERO (72)
        // 1: LC_SEGMENT_64 __TEXT     (72 + 3*80 = 312)
        // 2: LC_SEGMENT_64 __DATA     (72 + 2*80 = 232)
        // 3: LC_SEGMENT_64 __LINKEDIT (72)
        // 4: LC_DYLD_INFO_ONLY        (48)
        // 5: LC_SYMTAB                (24)
        // 6: LC_DYSYMTAB              (80)
        // 7: LC_LOAD_DYLINKER         (12 + align8(len("/usr/lib/dyld\0")))
        // 8: LC_LOAD_DYLIB            (24 + align8(len("/usr/lib/libSystem.B.dylib\0")))
        // 9: LC_BUILD_VERSION         (24)
        // 10: LC_MAIN                 (24)
        // 11: LC_CODE_SIGNATURE       (16)
        let dylinker_cmdsize = 12 + align_up_usize(DYLINKER_PATH.len(), 8);
        let dylib_cmdsize = 24 + align_up_usize(LIBSYSTEM_PATH.len(), 8);
        let ncmds: u32 = 12;
        let sizeofcmds: u32 = (72 + 312 + 232 + 72 + 48 + 24 + 80 + dylinker_cmdsize + dylib_cmdsize + 24 + 24 + 16) as u32;
        let header_end = 32u64 + sizeofcmds as u64;

        // ---- __TEXT layout ----
        let text_fileoff = align_up(header_end, 16);
        let text_vmaddr = VM_BASE + text_fileoff;
        let code_len = self.code.len() as u64;
        let stubs_fileoff = align_up(text_fileoff + code_len, 4);
        let stubs_vmaddr = VM_BASE + stubs_fileoff;
        let const_fileoff = align_up(stubs_fileoff + stubs_len, 16);
        let const_vmaddr = VM_BASE + const_fileoff;
        let rodata_len = self.rodata.len() as u64;
        let text_seg_size = align_up(const_fileoff + rodata_len, PAGE_ALIGN_16K);

        // ---- __DATA layout ----
        let data_fileoff = text_seg_size;
        let data_vmaddr = VM_BASE + text_seg_size;
        let data_filesize = PAGE_ALIGN_16K; // holds __got at offset 0
        let bss_vmaddr = data_vmaddr + data_filesize;
        let data_vmsize = data_filesize + align_up(bss_size, PAGE_ALIGN_16K);

        // ---- Register stub labels relative to code start ----
        for i in 0..num_imports {
            let stub_rel = (stubs_fileoff - text_fileoff) as usize + i * STUB_SIZE;
            self.labels.insert(format!("__stub_{i}"), stub_rel);
        }

        // ---- Resolve internal branch fixups ----
        for (pos, kind, label) in &self.branch_fixups {
            let target = *self
                .labels
                .get(label)
                .unwrap_or_else(|| panic!("missing internal macos-arm64 label `{label}`"));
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

        // ---- Resolve PC-relative adrp + add fixups ----
        for (pos, rd, target) in &self.adrp_add_fixups {
            let pc_addr = text_vmaddr + (*pos as u64);
            let target_addr = match *target {
                AdrpTarget::Rodata(off) => const_vmaddr + (off as u64),
                AdrpTarget::Bss(off) => bss_vmaddr + off,
            };
            let adrp = encode_adrp(*rd, pc_addr, target_addr);
            let page_off = (target_addr & 0xFFF) as u32;
            let add = 0x9100_0000 | (page_off << 10) | ((*rd as u32) << 5) | (*rd as u32);
            self.code[*pos..*pos + 4].copy_from_slice(&adrp.to_le_bytes());
            self.code[*pos + 4..*pos + 8].copy_from_slice(&add.to_le_bytes());
        }

        // ---- Build __stubs (12 bytes each: adrp x16; ldr x16, [x16, #off]; br x16) ----
        let mut stubs = Vec::with_capacity(stubs_len as usize);
        for i in 0..num_imports {
            let stub_pc = stubs_vmaddr + (i * STUB_SIZE) as u64;
            let got_addr = data_vmaddr + (i * 8) as u64;
            let adrp = encode_adrp(X16, stub_pc, got_addr);
            let page_off = (got_addr & 0xFFF) as u32;
            debug_assert!(page_off.is_multiple_of(8));
            let ldr = 0xF940_0000 | ((page_off / 8) << 10) | ((X16 as u32) << 5) | (X16 as u32);
            let br = 0xD61F_0000 | ((X16 as u32) << 5);
            stubs.extend_from_slice(&adrp.to_le_bytes());
            stubs.extend_from_slice(&ldr.to_le_bytes());
            stubs.extend_from_slice(&br.to_le_bytes());
        }

        // ---- Build __LINKEDIT payloads ----
        // Segment 2 = __DATA, offset 0 (__got)
        let mut bind_bytes = vec![
            BIND_OPCODE_SET_DYLIB_ORDINAL_IMM | 1,
            BIND_OPCODE_SET_TYPE_IMM | BIND_TYPE_POINTER,
            BIND_OPCODE_SET_SEGMENT_AND_OFFSET_ULEB | 2,
            0x00,
        ];
        for sym in IMPORTS {
            bind_bytes.push(BIND_OPCODE_SET_SYMBOL_TRAILING_FLAGS_IMM);
            bind_bytes.extend_from_slice(sym);
            bind_bytes.push(BIND_OPCODE_DO_BIND);
        }
        bind_bytes.push(BIND_OPCODE_DONE);
        while !bind_bytes.len().is_multiple_of(8) {
            bind_bytes.push(BIND_OPCODE_DONE);
        }

        let mut strtab = vec![0u8]; // index 0 is empty string
        let mut sym_strx = Vec::with_capacity(num_imports);
        for sym in IMPORTS {
            sym_strx.push(strtab.len() as u32);
            strtab.extend_from_slice(sym);
        }
        while !strtab.len().is_multiple_of(8) {
            strtab.push(0u8);
        }

        let mut symtab = Vec::with_capacity(num_imports * 16);
        for strx in sym_strx {
            // nlist_64
            symtab.extend_from_slice(&strx.to_le_bytes());
            symtab.push(N_UNDF_EXT);
            symtab.push(0); // n_sect = NO_SECT
            symtab.extend_from_slice(&LIB_ORDINAL_1_DESC.to_le_bytes());
            symtab.extend_from_slice(&0u64.to_le_bytes());
        }

        // Indirect symbol table: first NUM_IMPORTS for __stubs, next NUM_IMPORTS for __got
        let mut indirect_syms = Vec::with_capacity(num_imports * 2 * 4);
        for _ in 0..2 {
            for i in 0..num_imports {
                indirect_syms.extend_from_slice(&(i as u32).to_le_bytes());
            }
        }

        let linkedit_fileoff = data_fileoff + data_filesize;
        let linkedit_vmaddr = data_vmaddr + data_vmsize;

        let bind_off = linkedit_fileoff;
        let bind_size = bind_bytes.len() as u64;
        let sym_off = align_up(bind_off + bind_size, 8);
        let indirect_off = sym_off + symtab.len() as u64;
        let str_off = indirect_off + indirect_syms.len() as u64;
        let codesig_off = align_up(str_off + strtab.len() as u64, 16);

        // Compute deterministic CodeSignature size BEFORE hashing
        let code_limit = codesig_off as usize;
        let n_code_slots = code_limit.div_ceil(CS_PAGE_SIZE);
        let cd_hash_offset = CS_CD_HEADER_SIZE + CS_IDENT.len();
        let cd_len = cd_hash_offset + n_code_slots * CS_SHA256_LEN;
        let codesig_len = 12 + 8 + cd_len;

        let linkedit_filesize = (codesig_off + codesig_len as u64) - linkedit_fileoff;
        let linkedit_vmsize = align_up(linkedit_filesize, PAGE_ALIGN_16K);

        // ---- Assemble Mach-O image up to codesig_off ----
        let mut img = Vec::with_capacity(codesig_off as usize + codesig_len);

        // mach_header_64 (32 bytes)
        img.extend_from_slice(&MH_MAGIC_64.to_le_bytes());
        img.extend_from_slice(&CPU_TYPE_ARM64.to_le_bytes());
        img.extend_from_slice(&CPU_SUBTYPE_ARM64_ALL.to_le_bytes());
        img.extend_from_slice(&MH_EXECUTE.to_le_bytes());
        img.extend_from_slice(&ncmds.to_le_bytes());
        img.extend_from_slice(&sizeofcmds.to_le_bytes());
        img.extend_from_slice(&MH_FLAGS.to_le_bytes());
        img.extend_from_slice(&0u32.to_le_bytes()); // reserved

        // LC_SEGMENT_64 __PAGEZERO
        emit_segment_64(
            &mut img,
            "__PAGEZERO",
            0,
            VM_BASE,
            0,
            0,
            VM_PROT_NONE,
            VM_PROT_NONE,
            0,
        );

        // LC_SEGMENT_64 __TEXT + 3 sections
        emit_segment_64(
            &mut img,
            "__TEXT",
            VM_BASE,
            text_seg_size,
            0,
            text_seg_size,
            VM_PROT_READ | VM_PROT_EXECUTE,
            VM_PROT_READ | VM_PROT_EXECUTE,
            3,
        );
        emit_section_64(
            &mut img,
            "__text",
            "__TEXT",
            text_vmaddr,
            code_len,
            text_fileoff as u32,
            2, // 4-byte align
            S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
            0,
            0,
        );
        emit_section_64(
            &mut img,
            "__stubs",
            "__TEXT",
            stubs_vmaddr,
            stubs_len,
            stubs_fileoff as u32,
            2, // 4-byte align
            S_SYMBOL_STUBS | S_ATTR_PURE_INSTRUCTIONS | S_ATTR_SOME_INSTRUCTIONS,
            0, // indirect sym index 0..num_imports
            STUB_SIZE as u32,
        );
        emit_section_64(
            &mut img,
            "__const",
            "__TEXT",
            const_vmaddr,
            rodata_len,
            const_fileoff as u32,
            4, // 16-byte align
            S_REGULAR,
            0,
            0,
        );

        // LC_SEGMENT_64 __DATA + 2 sections (__got, __bss)
        emit_segment_64(
            &mut img,
            "__DATA",
            data_vmaddr,
            data_vmsize,
            data_fileoff,
            data_filesize,
            VM_PROT_READ | VM_PROT_WRITE,
            VM_PROT_READ | VM_PROT_WRITE,
            2,
        );
        emit_section_64(
            &mut img,
            "__got",
            "__DATA",
            data_vmaddr,
            got_len,
            data_fileoff as u32,
            3, // 8-byte align
            S_NON_LAZY_SYMBOL_POINTERS,
            num_imports as u32, // indirect sym index num_imports..2*num_imports
            0,
        );
        emit_section_64(
            &mut img,
            "__bss",
            "__DATA",
            bss_vmaddr,
            bss_size,
            0,
            14, // 16 KiB align
            S_ZEROFILL,
            0,
            0,
        );

        // LC_SEGMENT_64 __LINKEDIT (updated with final linkedit_filesize/vmsize BEFORE hashing!)
        emit_segment_64(
            &mut img,
            "__LINKEDIT",
            linkedit_vmaddr,
            linkedit_vmsize,
            linkedit_fileoff,
            linkedit_filesize,
            VM_PROT_READ,
            VM_PROT_READ,
            0,
        );

        // LC_DYLD_INFO_ONLY (48 bytes)
        img.extend_from_slice(&LC_DYLD_INFO_ONLY.to_le_bytes());
        img.extend_from_slice(&48u32.to_le_bytes());
        img.extend_from_slice(&0u32.to_le_bytes()); // rebase_off
        img.extend_from_slice(&0u32.to_le_bytes()); // rebase_size
        img.extend_from_slice(&(bind_off as u32).to_le_bytes());
        img.extend_from_slice(&(bind_size as u32).to_le_bytes());
        img.extend_from_slice(&0u32.to_le_bytes()); // weak_bind_off
        img.extend_from_slice(&0u32.to_le_bytes()); // weak_bind_size
        img.extend_from_slice(&0u32.to_le_bytes()); // lazy_bind_off
        img.extend_from_slice(&0u32.to_le_bytes()); // lazy_bind_size
        img.extend_from_slice(&0u32.to_le_bytes()); // export_off
        img.extend_from_slice(&0u32.to_le_bytes()); // export_size

        // LC_SYMTAB (24 bytes)
        img.extend_from_slice(&LC_SYMTAB.to_le_bytes());
        img.extend_from_slice(&24u32.to_le_bytes());
        img.extend_from_slice(&(sym_off as u32).to_le_bytes());
        img.extend_from_slice(&(num_imports as u32).to_le_bytes());
        img.extend_from_slice(&(str_off as u32).to_le_bytes());
        img.extend_from_slice(&(strtab.len() as u32).to_le_bytes());

        // LC_DYSYMTAB (80 bytes)
        img.extend_from_slice(&LC_DYSYMTAB.to_le_bytes());
        img.extend_from_slice(&80u32.to_le_bytes());
        img.extend_from_slice(&0u32.to_le_bytes()); // ilocalsym
        img.extend_from_slice(&0u32.to_le_bytes()); // nlocalsym
        img.extend_from_slice(&0u32.to_le_bytes()); // iextdefsym
        img.extend_from_slice(&0u32.to_le_bytes()); // nextdefsym
        img.extend_from_slice(&0u32.to_le_bytes()); // iundefsym
        img.extend_from_slice(&(num_imports as u32).to_le_bytes()); // nundefsym
        img.extend_from_slice(&0u32.to_le_bytes()); // tocoff
        img.extend_from_slice(&0u32.to_le_bytes()); // ntoc
        img.extend_from_slice(&0u32.to_le_bytes()); // modtaboff
        img.extend_from_slice(&0u32.to_le_bytes()); // nmodtab
        img.extend_from_slice(&0u32.to_le_bytes()); // extrefsymoff
        img.extend_from_slice(&0u32.to_le_bytes()); // nextrefsyms
        img.extend_from_slice(&(indirect_off as u32).to_le_bytes());
        img.extend_from_slice(&((num_imports * 2) as u32).to_le_bytes());
        img.extend_from_slice(&0u32.to_le_bytes()); // extreloff
        img.extend_from_slice(&0u32.to_le_bytes()); // nextrel
        img.extend_from_slice(&0u32.to_le_bytes()); // locreloff
        img.extend_from_slice(&0u32.to_le_bytes()); // nlocrel

        // LC_LOAD_DYLINKER
        img.extend_from_slice(&LC_LOAD_DYLINKER.to_le_bytes());
        img.extend_from_slice(&(dylinker_cmdsize as u32).to_le_bytes());
        img.extend_from_slice(&12u32.to_le_bytes()); // name.offset
        img.extend_from_slice(DYLINKER_PATH);
        img.resize(img.len() + (dylinker_cmdsize - 12 - DYLINKER_PATH.len()), 0);

        // LC_LOAD_DYLIB (/usr/lib/libSystem.B.dylib)
        img.extend_from_slice(&LC_LOAD_DYLIB.to_le_bytes());
        img.extend_from_slice(&(dylib_cmdsize as u32).to_le_bytes());
        img.extend_from_slice(&24u32.to_le_bytes()); // name.offset
        img.extend_from_slice(&2u32.to_le_bytes()); // timestamp
        img.extend_from_slice(&0x0001_0000u32.to_le_bytes()); // current_version 1.0.0
        img.extend_from_slice(&0x0001_0000u32.to_le_bytes()); // compatibility_version 1.0.0
        img.extend_from_slice(LIBSYSTEM_PATH);
        img.resize(img.len() + (dylib_cmdsize - 24 - LIBSYSTEM_PATH.len()), 0);

        // LC_BUILD_VERSION (macOS 14.0.0)
        img.extend_from_slice(&LC_BUILD_VERSION.to_le_bytes());
        img.extend_from_slice(&24u32.to_le_bytes());
        img.extend_from_slice(&PLATFORM_MACOS.to_le_bytes());
        img.extend_from_slice(&MACOS_14_0_0.to_le_bytes());
        img.extend_from_slice(&MACOS_14_0_0.to_le_bytes());
        img.extend_from_slice(&0u32.to_le_bytes()); // ntools

        // LC_MAIN
        img.extend_from_slice(&LC_MAIN.to_le_bytes());
        img.extend_from_slice(&24u32.to_le_bytes());
        img.extend_from_slice(&text_fileoff.to_le_bytes()); // entryoff
        img.extend_from_slice(&0u64.to_le_bytes()); // stacksize

        // LC_CODE_SIGNATURE
        img.extend_from_slice(&LC_CODE_SIGNATURE.to_le_bytes());
        img.extend_from_slice(&16u32.to_le_bytes());
        img.extend_from_slice(&(codesig_off as u32).to_le_bytes());
        img.extend_from_slice(&(codesig_len as u32).to_le_bytes());

        debug_assert_eq!(img.len() as u64, header_end);

        // Emit __TEXT sections
        img.resize(text_fileoff as usize, 0);
        img.extend_from_slice(&self.code);
        img.resize(stubs_fileoff as usize, 0);
        img.extend_from_slice(&stubs);
        img.resize(const_fileoff as usize, 0);
        img.extend_from_slice(&self.rodata);

        // Emit __DATA (__got zero-initialized, dyld binds at load time)
        img.resize(linkedit_fileoff as usize, 0);

        // Emit __LINKEDIT metadata
        img.resize(bind_off as usize, 0);
        img.extend_from_slice(&bind_bytes);
        img.resize(sym_off as usize, 0);
        img.extend_from_slice(&symtab);
        img.resize(indirect_off as usize, 0);
        img.extend_from_slice(&indirect_syms);
        img.resize(str_off as usize, 0);
        img.extend_from_slice(&strtab);
        img.resize(code_limit, 0);

        // ---- Compute Ad-Hoc SHA-256 CS_SuperBlob over img[0..code_limit] ----
        let mut sig = Vec::with_capacity(codesig_len);
        // CS_SuperBlob header (big-endian)
        sig.extend_from_slice(&CSMAGIC_EMBEDDED_SIGNATURE.to_be_bytes());
        sig.extend_from_slice(&(codesig_len as u32).to_be_bytes());
        sig.extend_from_slice(&1u32.to_be_bytes()); // count = 1
        // CS_BlobIndex[0]
        sig.extend_from_slice(&CSSLOT_CODEDIRECTORY.to_be_bytes());
        sig.extend_from_slice(&20u32.to_be_bytes()); // offset = 12 + 8

        // CS_CodeDirectory v0x20400 (88-byte header, big-endian)
        sig.extend_from_slice(&CSMAGIC_CODEDIRECTORY.to_be_bytes());
        sig.extend_from_slice(&(cd_len as u32).to_be_bytes());
        sig.extend_from_slice(&CS_CD_VERSION.to_be_bytes());
        sig.extend_from_slice(&CS_CD_FLAGS.to_be_bytes());
        sig.extend_from_slice(&(cd_hash_offset as u32).to_be_bytes());
        sig.extend_from_slice(&(CS_CD_HEADER_SIZE as u32).to_be_bytes()); // identOffset
        sig.extend_from_slice(&0u32.to_be_bytes()); // nSpecialSlots
        sig.extend_from_slice(&(n_code_slots as u32).to_be_bytes());
        sig.extend_from_slice(&(code_limit as u32).to_be_bytes());
        sig.push(CS_SHA256_LEN as u8);
        sig.push(CS_HASHTYPE_SHA256);
        sig.push(0); // platform
        sig.push(CS_PAGE_SHIFT);
        sig.extend_from_slice(&0u32.to_be_bytes()); // spare2
        sig.extend_from_slice(&0u32.to_be_bytes()); // scatterOffset
        sig.extend_from_slice(&0u32.to_be_bytes()); // teamOffset
        sig.extend_from_slice(&0u32.to_be_bytes()); // spare3
        sig.extend_from_slice(&0u64.to_be_bytes()); // codeLimit64
        sig.extend_from_slice(&0u64.to_be_bytes()); // execSegBase
        sig.extend_from_slice(&text_seg_size.to_be_bytes()); // execSegLimit
        sig.extend_from_slice(&CS_EXECSEG_MAIN_BINARY.to_be_bytes()); // execSegFlags
        sig.extend_from_slice(CS_IDENT);

        // Per-4KiB page SHA-256 digests via kres_wal::sha256_slices
        for page_idx in 0..n_code_slots {
            let start = page_idx * CS_PAGE_SIZE;
            let end = (start + CS_PAGE_SIZE).min(code_limit);
            let digest = kres_wal::sha256_slices(&[&img[start..end]]);
            sig.extend_from_slice(&digest);
        }

        debug_assert_eq!(sig.len(), codesig_len);
        img.extend_from_slice(&sig);
        img
    }
}

fn encode_adrp(rd: u8, pc_addr: u64, target_addr: u64) -> u32 {
    let pc_page = (pc_addr & !0xFFF) as i64;
    let target_page = (target_addr & !0xFFF) as i64;
    let page_delta = (target_page - pc_page) >> 12;
    let immlo = (page_delta & 0x3) as u32;
    let immhi = ((page_delta >> 2) & 0x7_FFFF) as u32;
    0x9000_0000 | (immlo << 29) | (immhi << 5) | (rd as u32)
}

#[allow(clippy::too_many_arguments)]
fn emit_segment_64(
    out: &mut Vec<u8>,
    name: &str,
    vmaddr: u64,
    vmsize: u64,
    fileoff: u64,
    filesize: u64,
    maxprot: u32,
    initprot: u32,
    nsects: u32,
) {
    let cmdsize = 72 + nsects * 80;
    out.extend_from_slice(&LC_SEGMENT_64.to_le_bytes());
    out.extend_from_slice(&cmdsize.to_le_bytes());
    push_fixed_name16(out, name);
    out.extend_from_slice(&vmaddr.to_le_bytes());
    out.extend_from_slice(&vmsize.to_le_bytes());
    out.extend_from_slice(&fileoff.to_le_bytes());
    out.extend_from_slice(&filesize.to_le_bytes());
    out.extend_from_slice(&maxprot.to_le_bytes());
    out.extend_from_slice(&initprot.to_le_bytes());
    out.extend_from_slice(&nsects.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // flags
}

#[allow(clippy::too_many_arguments)]
fn emit_section_64(
    out: &mut Vec<u8>,
    sectname: &str,
    segname: &str,
    addr: u64,
    size: u64,
    offset: u32,
    align: u32,
    flags: u32,
    reserved1: u32,
    reserved2: u32,
) {
    push_fixed_name16(out, sectname);
    push_fixed_name16(out, segname);
    out.extend_from_slice(&addr.to_le_bytes());
    out.extend_from_slice(&size.to_le_bytes());
    out.extend_from_slice(&offset.to_le_bytes());
    out.extend_from_slice(&align.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reloff
    out.extend_from_slice(&0u32.to_le_bytes()); // nreloc
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&reserved1.to_le_bytes());
    out.extend_from_slice(&reserved2.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved3
}

// ============================================================================
// 3. IR -> macOS Apple Silicon AArch64 Code Generator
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

struct MacosArm64Codegen {
    asm: MachOArm64Emitter,
    next_slot: usize,
    label_seq: usize,
    loop_ends: Vec<String>,
}

impl MacosArm64Codegen {
    fn new() -> Self {
        Self {
            asm: MachOArm64Emitter::new(),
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
        let scan_lbl = self.fresh_label("cstr_scan");
        let ok_lbl = self.fresh_label("cstr_ok");
        self.asm.cmp_r(X0, X23);
        self.asm.bcond(COND_CC, "__trap_oob");
        self.asm.cmp_r(X0, X21);
        self.asm.bcond(COND_CS, "__trap_oob");
        self.asm.mov_r(X9, X0);
        self.asm.label(&scan_lbl);
        self.asm.cmp_r(X9, X21);
        self.asm.bcond(COND_CS, "__trap_oob");
        self.asm.ldr_u8_0(X10, X9);
        self.asm.cbz(X10, &ok_lbl);
        self.asm.add_imm(X9, X9, 1);
        self.asm.b(&scan_lbl);
        self.asm.label(ok_lbl);
    }

    fn emit_open_call(&mut self, flags: u64, with_mode: bool) {
        // Expects cstr path in x0. Returns fd (or -1 on error) in x0.
        self.asm.mov_imm64(X1, flags);
        if with_mode {
            // Darwin ARM64 ABI: variadic `mode_t` argument goes on the stack!
            self.asm.sub_sp_imm(16);
            self.asm.mov_imm64(X9, DEFAULT_FILE_MODE);
            self.asm.emit_u32(0xF900_03E0 | (X9 as u32)); // str x9, [sp, #0]
            self.asm.bl_stub(STUB_OPEN);
            self.asm.add_sp_imm(16);
        } else {
            self.asm.bl_stub(STUB_OPEN);
        }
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
                backend: "macos-arm64",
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
                        self.asm.sub_w_r(X1, XZR, X0);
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
                self.asm.sub_r(X0, X21, X23);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::WipeArena { .. } => {
                self.asm.mov_r(X21, X23);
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
                self.asm.mov_r(X2, X0);
                self.asm.pop_x(X1);
                self.asm.pop_x(X0);
                self.asm.mov_r(X15, X0);
                self.asm.mov_r(X0, X1);
                self.asm.emit_arena_range_check();
                self.asm.mov_r(X0, X15);
                self.asm.emit_arena_range_check();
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
                self.asm.adrp_add_rodata(X1, ro_off);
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
                self.asm.load_slot(X0, INIT_ARGC_SLOT);
                self.asm.store_slot(vs.val_slot, X0);
            }
            IrStmt::ArgLen { idx, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                let scan = self.fresh_label("arglen_scan");
                let done = self.fresh_label("arglen_done");
                self.emit_expr(scope, idx)?;
                self.asm.load_slot(X10, INIT_ARGC_SLOT);
                self.asm.cmp_r(X0, X10);
                self.asm.bcond(COND_CS, "__trap_oob");
                self.asm.load_slot(X9, INIT_ARGV_SLOT);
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
                self.asm.load_slot(X10, INIT_ARGC_SLOT);
                self.asm.cmp_r(X0, X10);
                self.asm.bcond(COND_CS, "__trap_oob");
                self.asm.load_slot(X9, INIT_ARGV_SLOT);
                self.asm.ldr_u64_idx_scaled(X1, X9, X0);
                self.asm.movz(X2, 0, 0);
                self.asm.label(&scan);
                self.asm.ldr_u8_idx(X3, X1, X2);
                self.asm.cbz(X3, &scan_done);
                self.asm.add_imm(X2, X2, 1);
                self.asm.b(&scan);
                self.asm.label(scan_done);
                self.asm.add_imm(X2, X2, 1);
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
                    self.asm.adrp_add_rodata(X0, off);
                } else {
                    self.emit_expr(scope, path)?;
                    self.emit_cstr_check_in_arena();
                }
                self.emit_open_call(O_RDONLY, false);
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
                    self.asm.adrp_add_rodata(X0, off);
                } else {
                    self.emit_expr(scope, path)?;
                    self.emit_cstr_check_in_arena();
                }
                self.emit_open_call(O_RDONLY, false);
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
                    self.asm.adrp_add_rodata(X0, off);
                } else {
                    self.emit_expr(scope, path)?;
                    self.emit_cstr_check_in_arena();
                }
                self.emit_open_call(O_WRONLY_CREAT_TRUNC, true);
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
                    self.asm.adrp_add_rodata(X0, off);
                } else {
                    self.emit_expr(scope, path)?;
                    self.emit_cstr_check_in_arena();
                }
                self.emit_open_call(O_WRONLY_CREAT_TRUNC, true);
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
                self.asm.bl_stub(STUB_READ);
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
                self.asm.bl_stub(STUB_WRITE);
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
                self.asm.bl_stub(STUB_FCHMOD);
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, "__trap_io");
            }
            IrStmt::CloseFd { fd, .. } => {
                let fvs = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: fd.clone(),
                })?;
                self.asm.load_slot(X0, fvs.val_slot);
                self.asm.bl_stub(STUB_CLOSE);
                self.asm.cmp_r(X0, XZR);
                self.asm.bcond(COND_MI, "__trap_io");
            }
            IrStmt::RandBytes { ptr, len, .. } => {
                // getentropy(buf, chunk) accepts at most 256 bytes per call on macOS
                let rloop = self.fresh_label("rand_loop");
                let rdone = self.fresh_label("rand_done");
                self.emit_expr(scope, ptr)?;
                self.asm.push_x(X0);
                self.emit_expr(scope, len)?;
                self.asm.mov_r(X2, X0);
                self.asm.pop_x(X0);
                self.asm.emit_arena_range_check();
                self.asm.cbz(X2, &rdone);
                self.asm.label(&rloop);
                self.asm.mov_imm64(X1, 256);
                self.asm.cmp_r(X2, X1);
                let use_rem = self.fresh_label("rand_rem");
                self.asm.bcond(COND_CC, &use_rem);
                self.asm.b(format!("{use_rem}_ok"));
                self.asm.label(&use_rem);
                self.asm.mov_r(X1, X2);
                self.asm.label(format!("{use_rem}_ok"));
                // Save ptr, remaining, chunk across stub call
                self.asm.push_x(X0);
                self.asm.push_x(X2);
                self.asm.push_x(X1);
                self.asm.bl_stub(STUB_GETENTROPY);
                self.asm.cbnz(X0, "__trap_io");
                self.asm.pop_x(X1);
                self.asm.pop_x(X2);
                self.asm.pop_x(X0);
                self.asm.add_r(X0, X0, X1);
                self.asm.sub_r(X2, X2, X1);
                self.asm.cbnz(X2, &rloop);
                self.asm.label(rdone);
            }
            IrStmt::ClockNs { out, .. } => {
                let ovs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.mov_imm64(X0, CLOCK_UPTIME_RAW_ARG);
                self.asm.bl_stub(STUB_CLOCK_GETTIME_NSEC_NP);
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
                self.asm.push_x(X0);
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
                let end = self
                    .loop_ends
                    .last()
                    .cloned()
                    .ok_or(CompileError::BreakOutsideLoop { line: 0 })?;
                self.asm.add_sp_imm(16);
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
                self.asm.adrp_add_rodata(X1, off);
                self.asm.mov_imm64(X2, len as u64);
                self.asm.bl_stub(STUB_WRITE);
                self.asm.movz(X0, 106, 0);
                self.asm.bl_stub(STUB_EXIT);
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
                self.asm.adrp_add_rodata(X1, off);
                self.asm.mov_imm64(X2, len as u64);
                self.asm.bl_stub(STUB_WRITE);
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
                self.asm.lsl_imm(X9, X0, 1);
                self.asm.cbnz(X9, "__trap_math");
                self.asm.movz(X0, 0, 0);
                self.asm.b(&done_lbl);
                self.asm.label(nonneg_lbl);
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
                self.asm.bl_stub(STUB_EXIT);
            }
            IrStmt::Abort => {
                self.asm.movz(X0, 1, 0);
                self.asm.bl_stub(STUB_EXIT);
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
                    backend: "macos-arm64",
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

/// Emits a signed, PIE, W^X Apple Silicon (`arm64`) Mach-O 64-bit executable.
pub fn emit_macos_arm64(prog: &IrProgram) -> Result<Vec<u8>, CompileError> {
    let arena_size = if prog.arena_size == 0 {
        crate::emit_x64::DEFAULT_ARENA_SIZE
    } else {
        prog.arena_size
    };
    crate::emit_x64::validate_arena_size(arena_size)
        .map_err(|msg| CompileError::Parse { line: 0, msg })?;

    let mut cg = MacosArm64Codegen::new();
    let mut entry_scope = Scope::default();

    for d in &prog.decls {
        if d.class != ResourceClass::Cap {
            let _ = cg.get_or_alloc_var(&mut entry_scope, &d.name, d.ty)?;
        }
    }

    // macOS dyld invokes LC_MAIN as _start(argc: x0, argv: x1, envp: x2)
    cg.asm.prologue_fn();
    cg.asm.adrp_add_bss(X19, 0);
    cg.asm.store_slot(INIT_ARGC_SLOT, X0);
    cg.asm.store_slot(INIT_ARGV_SLOT, X1);
    cg.asm.mov_imm64(X20, 1_000);
    cg.asm.adrp_add_bss(X23, ARENA_HEADER_SIZE);
    cg.asm.mov_r(X21, X23);
    cg.asm.mov_imm64(X9, arena_size);
    cg.asm.add_r(X22, X23, X9);

    cg.emit_stmts(&mut entry_scope, &prog.stmts)?;

    // Clean _exit(0)
    cg.asm.movz(X0, 0, 0);
    cg.asm.bl_stub(STUB_EXIT);

    for f in &prog.fns {
        cg.emit_fn(f)?;
    }

    cg.asm.emit_runtime();

    Ok(cg.asm.build_macho(arena_size))
}

// ============================================================================
// 4. Mach-O 64-bit Structural & Code-Signature Verification Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn read_u32_le(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn read_u64_le(buf: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    }

    fn read_u32_be(buf: &[u8], off: usize) -> u32 {
        u32::from_be_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn cstr_name(buf: &[u8]) -> &str {
        let end = buf.iter().position(|&b| b == 0).unwrap_or(buf.len());
        std::str::from_utf8(&buf[..end]).unwrap()
    }

    fn verify_macho_and_codesig(bin: &[u8]) {
        // 1. mach_header_64
        assert_eq!(read_u32_le(bin, 0), MH_MAGIC_64);
        assert_eq!(read_u32_le(bin, 4), CPU_TYPE_ARM64);
        assert_eq!(read_u32_le(bin, 8), CPU_SUBTYPE_ARM64_ALL);
        assert_eq!(read_u32_le(bin, 12), MH_EXECUTE);
        let ncmds = read_u32_le(bin, 16) as usize;
        let sizeofcmds = read_u32_le(bin, 20) as usize;
        let flags = read_u32_le(bin, 24);
        assert_eq!(flags, MH_FLAGS);
        assert!(32 + sizeofcmds <= bin.len());

        let mut off = 32usize;
        let mut saw_pagezero = false;
        let mut saw_text = false;
        let mut saw_data = false;
        let mut saw_linkedit = false;
        let mut saw_libsystem = false;
        let mut saw_main = false;
        let mut saw_build_version = false;
        let mut text_range = (0u64, 0u64);
        let mut codesig = (0usize, 0usize);
        let mut linkedit_end = 0usize;

        for _ in 0..ncmds {
            let cmd = read_u32_le(bin, off);
            let cmdsize = read_u32_le(bin, off + 4) as usize;
            assert!(cmdsize >= 8 && off + cmdsize <= 32 + sizeofcmds);

            match cmd {
                LC_SEGMENT_64 => {
                    let segname = cstr_name(&bin[off + 8..off + 24]);
                    let vmaddr = read_u64_le(bin, off + 24);
                    let vmsize = read_u64_le(bin, off + 32);
                    let fileoff = read_u64_le(bin, off + 40);
                    let filesize = read_u64_le(bin, off + 48);
                    let maxprot = read_u32_le(bin, off + 56);
                    let initprot = read_u32_le(bin, off + 60);

                    assert_eq!(vmaddr % PAGE_ALIGN_16K, 0, "{segname} vmaddr unaligned");
                    assert_eq!(vmsize % PAGE_ALIGN_16K, 0, "{segname} vmsize unaligned");
                    assert_eq!(fileoff % PAGE_ALIGN_16K, 0, "{segname} fileoff unaligned");

                    match segname {
                        "__PAGEZERO" => {
                            saw_pagezero = true;
                            assert_eq!((vmaddr, vmsize, fileoff, filesize), (0, VM_BASE, 0, 0));
                            assert_eq!((maxprot, initprot), (0, 0));
                        }
                        "__TEXT" => {
                            saw_text = true;
                            assert_eq!((maxprot, initprot), (5, 5));
                            assert_eq!(vmaddr, VM_BASE);
                            assert_eq!(fileoff, 0);
                            assert_eq!(vmsize, filesize);
                            text_range = (fileoff, fileoff + filesize);
                        }
                        "__DATA" => {
                            saw_data = true;
                            assert_eq!((maxprot, initprot), (3, 3));
                            assert!(vmsize > filesize);
                        }
                        "__LINKEDIT" => {
                            saw_linkedit = true;
                            assert_eq!((maxprot, initprot), (1, 1));
                            linkedit_end = (fileoff + filesize) as usize;
                        }
                        other => panic!("unexpected segment {other}"),
                    }
                }
                LC_LOAD_DYLIB => {
                    let name_off = read_u32_le(bin, off + 8) as usize;
                    let path = cstr_name(&bin[off + name_off..off + cmdsize]);
                    if path == "/usr/lib/libSystem.B.dylib" {
                        saw_libsystem = true;
                    }
                }
                LC_MAIN => {
                    saw_main = true;
                    let entryoff = read_u64_le(bin, off + 8);
                    assert!(
                        entryoff >= text_range.0 && entryoff < text_range.1,
                        "LC_MAIN entryoff {entryoff:#x} outside __TEXT {text_range:?}"
                    );
                    assert_eq!(entryoff % 4, 0);
                }
                LC_BUILD_VERSION => {
                    saw_build_version = true;
                    assert_eq!(read_u32_le(bin, off + 8), PLATFORM_MACOS);
                    assert_eq!(read_u32_le(bin, off + 12), MACOS_14_0_0);
                }
                LC_CODE_SIGNATURE => {
                    codesig = (
                        read_u32_le(bin, off + 8) as usize,
                        read_u32_le(bin, off + 12) as usize,
                    );
                }
                _ => {}
            }

            off += cmdsize;
        }

        assert!(saw_pagezero && saw_text && saw_data && saw_linkedit);
        assert!(saw_libsystem && saw_main && saw_build_version);
        assert_eq!(linkedit_end, bin.len());
        assert_eq!(codesig.0 + codesig.1, bin.len());

        // 2. Verify CS_SuperBlob + CS_CodeDirectory + every single 4 KiB SHA-256 digest!
        let sb = &bin[codesig.0..codesig.0 + codesig.1];
        assert_eq!(read_u32_be(sb, 0), CSMAGIC_EMBEDDED_SIGNATURE);
        assert_eq!(read_u32_be(sb, 4) as usize, codesig.1);
        assert_eq!(read_u32_be(sb, 8), 1);
        assert_eq!(read_u32_be(sb, 12), CSSLOT_CODEDIRECTORY);
        let cd_off = read_u32_be(sb, 16) as usize;
        let cd = &sb[cd_off..];
        assert_eq!(read_u32_be(cd, 0), CSMAGIC_CODEDIRECTORY);
        assert_eq!(read_u32_be(cd, 8), CS_CD_VERSION);
        assert_eq!(read_u32_be(cd, 12), CS_CD_FLAGS);
        let hash_off = read_u32_be(cd, 16) as usize;
        let ident_off = read_u32_be(cd, 20) as usize;
        let n_slots = read_u32_be(cd, 28) as usize;
        let code_limit = read_u32_be(cd, 32) as usize;
        assert_eq!(cd[36], 32); // hashSize
        assert_eq!(cd[37], CS_HASHTYPE_SHA256);
        assert_eq!(cd[39], CS_PAGE_SHIFT);
        assert_eq!(code_limit, codesig.0);
        assert_eq!(cstr_name(&cd[ident_off..hash_off]), "kres");
        assert_eq!(n_slots, code_limit.div_ceil(CS_PAGE_SIZE));

        for page_idx in 0..n_slots {
            let start = page_idx * CS_PAGE_SIZE;
            let end = (start + CS_PAGE_SIZE).min(code_limit);
            let expected = kres_wal::sha256_slices(&[&bin[start..end]]);
            let hpos = hash_off + page_idx * CS_SHA256_LEN;
            assert_eq!(
                &cd[hpos..hpos + CS_SHA256_LEN],
                &expected,
                "SHA-256 mismatch on code-signing page {page_idx}"
            );
        }
    }

    #[test]
    fn emits_valid_signed_macho_arm64_for_core_features() {
        let src = r#"
            cap stdout : Stdout
            cap arena  : Arena
            cap clock  : Clock
            cap rng    : Rng
            cap proc   : Process

            alloc-slab in arena of 64 to buf
            rand-bytes in arena of buf against 16 via rng
            clock-ns via clock to t0
            set-f64 of (3.14 * 2.0) to tau
            sqrt-f64 of tau to rtau
            out-f64 of rtau via stdout
            out-num of t0 via stdout
            seal-exit of 0 via proc
        "#;
        let ir = crate::compile_to_ir(src).expect("compile core features");
        let bin = emit_macos_arm64(&ir).expect("emit macos-arm64");
        verify_macho_and_codesig(&bin);
    }

    #[test]
    fn emits_valid_signed_macho_arm64_for_bench_scan_and_arena_64m() {
        let scan_src = include_str!("../../../bench/scan.kres");
        let scan_ir = crate::compile_to_ir(scan_src).expect("compile bench/scan.kres");
        let scan_bin = emit_macos_arm64(&scan_ir).expect("emit bench/scan.kres");
        verify_macho_and_codesig(&scan_bin);

        let a64_src = r#"
            arena 64M
            cap arena : Arena
            alloc-slab in arena of 1048576 to slab
            store-u64 in arena from slab of 42
        "#;
        let a64_ir = crate::compile_to_ir(a64_src).expect("compile arena 64M");
        assert_eq!(a64_ir.arena_size, 64 * 1024 * 1024);
        let a64_bin = emit_macos_arm64(&a64_ir).expect("emit arena 64M");
        verify_macho_and_codesig(&a64_bin);
    }

    #[test]
    fn rejects_linux_only_ops_cleanly() {
        let src = r#"
            cap net : Net
            sock-tcp via net to s
            close-sock !s via net
        "#;
        let ir = crate::compile_to_ir(src).expect("parse sock-tcp");
        let err = emit_macos_arm64(&ir).unwrap_err();
        assert!(matches!(
            err,
            CompileError::UnsupportedInBackend {
                backend: "macos-arm64",
                ..
            }
        ));
    }
}
