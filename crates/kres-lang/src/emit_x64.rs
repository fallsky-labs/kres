#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{BinOp, CompileError, ResourceClass, ValueType};
use crate::ir::{CallGraphStats, IrExpr, IrFn, IrProgram, IrStmt, MemWidth};

// ============================================================================
// 1. Static W^X ELF64 Virtual Memory Layout (Linux x86_64)
//    - PT_LOAD #0: .text   (PF_R | PF_X)
//    - PT_LOAD #1: .rodata (PF_R, page-aligned, separate segment)
//    - PT_LOAD #2: .bss    (PF_R | PF_W, filesz = 0, 4 MiB + 36 KiB static RAM)
//    - PT_GNU_STACK:       (PF_R | PF_W, non-executable stack)
// ============================================================================

const BASE_RX: u64 = 0x0040_0000;
const EHDR_SIZE: u64 = 64;
const PHDR_SIZE: u64 = 56;
const PHDR_COUNT: u64 = 4;
const ENTRY_OFFSET: u64 = EHDR_SIZE + PHDR_COUNT * PHDR_SIZE; // 0x120 (288 bytes)
const ENTRY_VADDR: u64 = BASE_RX + ENTRY_OFFSET;

const BASE_RW: u64 = 0x0060_0000;
const MAX_SLOTS: usize = 4096;
const VAR_BASE: u64 = BASE_RW; // 4,096 x u64 static variable slots (32 KiB)
const INIT_RSP_SLOT: usize = MAX_SLOTS; // reserved at BASE_RW + 0x8000 (initial Linux rsp -> argc/argv/envp)
const FB_BASE_SLOT: usize = MAX_SLOTS + 1; // reserved at BASE_RW + 0x8008 (mmap'd framebuffer base)
const FB_END_SLOT: usize = MAX_SLOTS + 2; // reserved at BASE_RW + 0x8010 (mmap'd framebuffer end)
pub const DEFAULT_ARENA_SIZE: u64 = 0x0040_0000; // 4 MiB default bump arena
pub const MIN_ARENA_SIZE: u64 = 64 * 1024; // 64 KiB minimum
pub const MAX_ARENA_SIZE: u64 = 4096 * 1024 * 1024; // 4 GiB maximum
pub const ARENA_HEADER_SIZE: u64 = 0x0000_9000;
const ARENA_BASE: u64 = BASE_RW + ARENA_HEADER_SIZE; // page-aligned after var table + metadata page
pub const RW_TOTAL_SIZE: u64 = ARENA_HEADER_SIZE + DEFAULT_ARENA_SIZE; // 0x0040_9000 (4,231,168 bytes)

/// Computes total `.bss` segment size (`VAR_BASE` .. `ARENA_END`) for an arena size.
#[must_use]
pub const fn rw_total_size_for(arena_size: u64) -> u64 {
    ARENA_HEADER_SIZE + arena_size
}

/// Validates arena bounds and page alignment.
pub fn validate_arena_size(size: u64) -> Result<(), String> {
    if size < MIN_ARENA_SIZE {
        return Err(format!(
            "arena size {size} bytes is below minimum {MIN_ARENA_SIZE} bytes (64 KiB)"
        ));
    }
    if size > MAX_ARENA_SIZE {
        return Err(format!(
            "arena size {size} bytes exceeds maximum {MAX_ARENA_SIZE} bytes (4096 MiB)"
        ));
    }
    if !size.is_multiple_of(PAGE_ALIGN) {
        return Err(format!(
            "arena size {size} bytes must be a multiple of page size {PAGE_ALIGN}"
        ));
    }
    Ok(())
}

// Dynamic ELF64 constants (only used when `cap ffi : Ffi` is declared)
const DYN_INTERP: &[u8] = b"/lib64/ld-linux-x86-64.so.2\0";
const DYN_PHDR_COUNT: u64 = 8;
const DYN_INTERP_OFFSET: u64 = EHDR_SIZE + DYN_PHDR_COUNT * PHDR_SIZE; // 0x200
const DYN_INTERP_VADDR: u64 = BASE_RX + DYN_INTERP_OFFSET;
const DYN_ENTRY_OFFSET: u64 = (DYN_INTERP_OFFSET + DYN_INTERP.len() as u64 + 15) & !15; // 0x220
const DYN_ENTRY_VADDR: u64 = BASE_RX + DYN_ENTRY_OFFSET;
const PT_DYNAMIC: u32 = 2;
const PT_INTERP: u32 = 3;
const PT_PHDR: u32 = 6;
const DT_NULL: i64 = 0;
const DT_NEEDED: i64 = 1;
const DT_HASH: i64 = 4;
const DT_STRTAB: i64 = 5;
const DT_SYMTAB: i64 = 6;
const DT_RELA: i64 = 7;
const DT_RELASZ: i64 = 8;
const DT_RELAENT: i64 = 9;
const DT_STRSZ: i64 = 10;
const DT_SYMENT: i64 = 11;
const R_X86_64_GLOB_DAT: u64 = 6;
const GOT_DLOPEN: usize = 0;
const GOT_DLSYM: usize = 1;
const GOT_DLCLOSE: usize = 2;
const RTLD_LAZY_LOCAL: u64 = 1;

// Linux x86-64 syscall numbers and openat/mmap/socket flags
const SYS_READ: u64 = 0;
const SYS_WRITE: u64 = 1;
const SYS_CLOSE: u64 = 3;
const SYS_MMAP: u64 = 9;
const SYS_MUNMAP: u64 = 11;
const SYS_SOCKET: u64 = 41;
const SYS_CONNECT: u64 = 42;
const SYS_ACCEPT: u64 = 43;
const SYS_SENDMSG: u64 = 46;
const SYS_BIND: u64 = 49;
const SYS_LISTEN: u64 = 50;
const SYS_SOCKETPAIR: u64 = 53;
const SYS_SETSOCKOPT: u64 = 54;
const SOL_SOCKET: u64 = 1;
const SO_REUSEADDR: u64 = 2;
const SYS_FTRUNCATE: u64 = 77;
const SYS_FCHMOD: u64 = 91;
const SYS_CLOCK_GETTIME: u64 = 228;
const SYS_EXIT_GROUP: u64 = 231;
const SYS_EPOLL_WAIT: u64 = 232;
const SYS_EPOLL_CTL: u64 = 233;
const SYS_OPENAT: u64 = 257;
const SYS_EPOLL_CREATE1: u64 = 291;
const SYS_GETRANDOM: u64 = 318;
const SYS_MEMFD_CREATE: u64 = 319;
const EPOLL_CTL_ADD: u64 = 1;
const CLOCK_MONOTONIC: u64 = 1;
const PROT_READ_WRITE: u64 = 3;
const MAP_SHARED: u64 = 1;
const AF_UNIX: u64 = 1;
const AF_INET: u64 = 2;
const SOCK_STREAM: u64 = 1;
const AT_FDCWD: u64 = (-100i64) as u64;
const O_RDONLY: u64 = 0;
const O_WRONLY_CREAT_TRUNC: u64 = 0x241; // O_WRONLY | O_CREAT | O_TRUNC
const DEFAULT_FILE_MODE: u64 = 0o644;

const PAGE_ALIGN: u64 = 0x1000;

const PT_LOAD: u32 = 1;
const PT_GNU_STACK: u32 = 0x6474_E551;
const PF_X: u32 = 1;
const PF_W: u32 = 2;
const PF_R: u32 = 4;

// Physical x86-64 register indices
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3;
const RSP: u8 = 4;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;
const R11: u8 = 11;
const R12: u8 = 12; // Step Fuel
const R13: u8 = 13; // Arena Bump Pointer
const R14: u8 = 14; // Arena Ceiling
const R15: u8 = 15;

// Dedicated register pool for hot leaf loops (untouched by ALU/div/bounds scratch).
const LOOP_CTR_REG: u8 = R15;
const LOOP_CACHE_REGS: [u8; 5] = [R10, R11, RBP, RSI, RDI];
// Dedicated XMM register pool for F64 locals in hot leaf loops (`xmm0..xmm3` are scratch).
const LOOP_XMM_REGS: [u8; 8] = [4, 5, 6, 7, 8, 9, 10, 11];
// Dedicated XMM pool for loop-invariant F64 constants in hot leaf loops.
const LOOP_XMM_CONST_REGS: [u8; 4] = [12, 13, 14, 15];

// Two-byte conditional jump opcodes (`0F <cc> rel32`)
const CC_JC: u8 = 0x82;  // Carry / unsigned below
const CC_JAE: u8 = 0x83; // Unsigned above or equal / no carry
const CC_JE: u8 = 0x84;  // Equal / zero
const CC_JNE: u8 = 0x85; // Not equal / non-zero
const CC_JBE: u8 = 0x86; // Unsigned below or equal
const CC_JA: u8 = 0x87;  // Unsigned above
const CC_JS: u8 = 0x88;  // Sign / negative (errno < 0)
const CC_JNS: u8 = 0x89; // Not sign / non-negative (errno >= 0)
const CC_JP: u8 = 0x8A;  // Parity / unordered (NaN)

#[inline]
const fn align_up(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MagicU64 {
    pub magic: u64,
    pub shift: u8,
    pub add: bool,
}

/// Computes exact unsigned 64-bit Granlund-Montgomery / Hacker's Delight magic multiplier
/// for non-power-of-two divisor `d` with `1 < d < (1u64 << 63)`.
/// Uses pure 64-bit arithmetic matching `selfhost/kresc.kres`.
pub fn magic_u64(d: u64) -> MagicU64 {
    debug_assert!(d > 1 && d < (1u64 << 63) && !d.is_power_of_two());
    let two63: u64 = 1u64 << 63;
    let t: u64 = (u64::MAX - d) + 1; // 2^64 - d
    let nc: u64 = u64::MAX - (t % d); // 2^64 - 1 - (2^64 % d)
    let mut p: u32 = 63;
    let mut q1: u64 = two63 / nc;
    let mut r1: u64 = two63 - q1 * nc;
    let mut q2: u64 = (two63 - 1) / d;
    let mut r2: u64 = (two63 - 1) - q2 * d;
    let mut add = false;

    loop {
        p += 1;
        if r1 >= nc - r1 {
            q1 = q1.wrapping_mul(2).wrapping_add(1);
            r1 -= nc - r1;
        } else {
            q1 = q1.wrapping_mul(2);
            r1 = r1.wrapping_mul(2);
        }
        if r2 >= d - 1 - r2 {
            if q2 >= two63 - 1 {
                add = true;
            }
            q2 = q2.wrapping_mul(2).wrapping_add(1);
            r2 -= d - 1 - r2;
        } else {
            if q2 >= two63 {
                add = true;
            }
            q2 = q2.wrapping_mul(2);
            r2 = r2.wrapping_mul(2).wrapping_add(1);
        }
        let delta = d - 1 - r2;
        if p >= 128 || q1 > delta || (q1 == delta && r1 != 0) {
            break;
        }
    }

    MagicU64 {
        magic: q2.wrapping_add(1),
        shift: (p - 64) as u8,
        add,
    }
}

#[derive(Debug, Clone)]
pub struct CompileArtifact {
    pub elf: Vec<u8>,
    pub stats: CallGraphStats,
}

// ============================================================================
// 2. Raw x86-64 Machine-Code Assembler & 4-Header ELF64 Emitter
// ============================================================================

struct X64Emitter {
    code: Vec<u8>,
    rodata: Vec<u8>,
    labels: BTreeMap<String, usize>,
    rel_fixups: Vec<(usize, String)>,
    rodata_fixups: Vec<(usize, usize)>,
    got_fixups: Vec<(usize, usize)>,
}

impl X64Emitter {
    fn new() -> Self {
        Self {
            code: Vec::new(),
            rodata: Vec::new(),
            labels: BTreeMap::new(),
            rel_fixups: Vec::new(),
            rodata_fixups: Vec::new(),
            got_fixups: Vec::new(),
        }
    }

    fn pc(&self) -> usize {
        self.code.len()
    }

    fn label(&mut self, name: impl Into<String>) {
        self.labels.insert(name.into(), self.code.len());
    }

    fn emit(&mut self, bytes: &[u8]) {
        self.code.extend_from_slice(bytes);
    }

    fn add_rodata(&mut self, bytes: &[u8]) -> (usize, usize) {
        let off = self.rodata.len();
        self.rodata.extend_from_slice(bytes);
        (off, bytes.len())
    }

    fn mov_r64_imm64(&mut self, reg: u8, imm: u64) {
        if imm <= 0xFFFF_FFFF {
            // 32-bit MOV zero-extends bits 32..63 and preserves all flags (5-6 bytes vs 10).
            if reg >= 8 {
                self.emit(&[0x41, 0xB8 + (reg & 7)]);
            } else {
                self.emit(&[0xB8 + reg]);
            }
            self.emit(&(imm as u32).to_le_bytes());
        } else {
            let rex = 0x48 | if reg >= 8 { 1 } else { 0 };
            self.emit(&[rex, 0xB8 + (reg & 7)]);
            self.emit(&imm.to_le_bytes());
        }
    }

    fn mov_r64_rodata(&mut self, reg: u8, ro_off: usize) {
        let rex = 0x48 | if reg >= 8 { 1 } else { 0 };
        self.emit(&[rex, 0xB8 + (reg & 7)]);
        self.rodata_fixups.push((self.code.len(), ro_off));
        self.emit(&[0u8; 8]);
    }

    fn call_got_slot_aligned(&mut self, slot: usize) {
        // SysV AMD64: align RSP to 16 bytes before `call`, preserving callee-saved registers.
        self.push_r64(RBP);
        self.mov_r64_r64(RBP, RSP);
        self.emit(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
        self.emit(&[0x48, 0xB8]); // mov rax, imm64 (patched to got_vaddr + slot * 8)
        self.got_fixups.push((self.code.len(), slot));
        self.emit(&[0u8; 8]);
        self.emit(&[0xFF, 0x10]); // call qword ptr [rax]
        self.mov_r64_r64(RSP, RBP);
        self.pop_r64(RBP);
    }

    fn mov_r64_r64(&mut self, dst: u8, src: u8) {
        let rex = 0x48 | if src >= 8 { 4 } else { 0 } | if dst >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | ((src & 7) << 3) | (dst & 7);
        self.emit(&[rex, 0x89, modrm]);
    }

    fn load_slot(&mut self, dst: u8, slot: usize) {
        let rex = 0x48 | if dst >= 8 { 4 } else { 0 };
        let modrm = 0x80 | ((dst & 7) << 3) | RBX;
        self.emit(&[rex, 0x8B, modrm]);
        self.emit(&((slot * 8) as i32).to_le_bytes());
    }

    fn store_slot(&mut self, slot: usize, src: u8) {
        let rex = 0x48 | if src >= 8 { 4 } else { 0 };
        let modrm = 0x80 | ((src & 7) << 3) | RBX;
        self.emit(&[rex, 0x89, modrm]);
        self.emit(&((slot * 8) as i32).to_le_bytes());
    }

    fn load_indexed(&mut self, dst: u8, width: MemWidth, base: u8, idx: u8) {
        debug_assert!(idx != RSP, "RSP cannot be used as SIB index register");
        let rex_w = if width == MemWidth::U64 { 8 } else { 0 };
        let rex_r = if dst >= 8 { 4 } else { 0 };
        let rex_x = if idx >= 8 { 2 } else { 0 };
        let rex_b = if base >= 8 { 1 } else { 0 };
        let rex = 0x40 | rex_w | rex_r | rex_x | rex_b;
        if rex != 0x40 {
            self.emit(&[rex]);
        }
        match width {
            MemWidth::U8 => self.emit(&[0x0F, 0xB6]),
            MemWidth::U32 | MemWidth::U64 => self.emit(&[0x8B]),
        }
        let need_disp0 = (base & 7) == 5;
        let mod_bits = if need_disp0 { 0x40 } else { 0x00 };
        let modrm = mod_bits | ((dst & 7) << 3) | 4;
        let sib = ((idx & 7) << 3) | (base & 7);
        self.emit(&[modrm, sib]);
        if need_disp0 {
            self.emit(&[0x00]);
        }
    }

    fn push_r64(&mut self, reg: u8) {
        if reg >= 8 {
            self.emit(&[0x41, 0x50 + (reg & 7)]);
        } else {
            self.emit(&[0x50 + reg]);
        }
    }

    fn pop_r64(&mut self, reg: u8) {
        if reg >= 8 {
            self.emit(&[0x41, 0x58 + (reg & 7)]);
        } else {
            self.emit(&[0x58 + reg]);
        }
    }

    fn add_r64_r64(&mut self, dst: u8, src: u8) {
        let rex = 0x48 | if src >= 8 { 4 } else { 0 } | if dst >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | ((src & 7) << 3) | (dst & 7);
        self.emit(&[rex, 0x01, modrm]);
    }

    fn add_r64_imm8(&mut self, dst: u8, imm8: u8) {
        let rex = 0x48 | if dst >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | (dst & 7);
        self.emit(&[rex, 0x83, modrm, imm8]);
    }

    fn sub_r64_r64(&mut self, dst: u8, src: u8) {
        let rex = 0x48 | if src >= 8 { 4 } else { 0 } | if dst >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | ((src & 7) << 3) | (dst & 7);
        self.emit(&[rex, 0x29, modrm]);
    }

    fn sub_r64_imm8(&mut self, dst: u8, imm8: u8) {
        let rex = 0x48 | if dst >= 8 { 1 } else { 0 };
        let modrm = 0xE8 | (dst & 7);
        self.emit(&[rex, 0x83, modrm, imm8]);
    }

    fn and_r64_r64(&mut self, dst: u8, src: u8) {
        let rex = 0x48 | if src >= 8 { 4 } else { 0 } | if dst >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | ((src & 7) << 3) | (dst & 7);
        self.emit(&[rex, 0x21, modrm]);
    }

    fn or_r64_r64(&mut self, dst: u8, src: u8) {
        let rex = 0x48 | if src >= 8 { 4 } else { 0 } | if dst >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | ((src & 7) << 3) | (dst & 7);
        self.emit(&[rex, 0x09, modrm]);
    }

    fn xor_r64_r64(&mut self, dst: u8, src: u8) {
        let rex = 0x48 | if src >= 8 { 4 } else { 0 } | if dst >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | ((src & 7) << 3) | (dst & 7);
        self.emit(&[rex, 0x31, modrm]);
    }

    fn xor_r64_imm8(&mut self, dst: u8, imm8: u8) {
        let rex = 0x48 | if dst >= 8 { 1 } else { 0 };
        let modrm = 0xF0 | (dst & 7);
        self.emit(&[rex, 0x83, modrm, imm8]);
    }

    fn and_r64_imm8(&mut self, dst: u8, imm8: u8) {
        let rex = 0x48 | if dst >= 8 { 1 } else { 0 };
        let modrm = 0xE0 | (dst & 7);
        self.emit(&[rex, 0x83, modrm, imm8]);
    }

    fn shr_r64_imm8(&mut self, dst: u8, imm8: u8) {
        if imm8 == 0 {
            return;
        }
        let rex = 0x48 | if dst >= 8 { 1 } else { 0 };
        if imm8 == 1 {
            self.emit(&[rex, 0xD1, 0xE8 | (dst & 7)]);
        } else {
            self.emit(&[rex, 0xC1, 0xE8 | (dst & 7), imm8]);
        }
    }

    fn shl_r64_imm8(&mut self, dst: u8, imm8: u8) {
        if imm8 == 0 {
            return;
        }
        let rex = 0x48 | if dst >= 8 { 1 } else { 0 };
        if imm8 == 1 {
            self.emit(&[rex, 0xD1, 0xE0 | (dst & 7)]);
        } else {
            self.emit(&[rex, 0xC1, 0xE0 | (dst & 7), imm8]);
        }
    }

    fn rol_r32_imm8(&mut self, dst: u8, imm8: u8) {
        let s = imm8 & 31;
        if s == 0 {
            // `rol r32, 0` does not zero-extend; use `mov r32, r32`.
            let rex = if dst >= 8 { 0x45 } else { 0 };
            if rex != 0 {
                self.emit(&[rex]);
            }
            self.emit(&[0x89, 0xC0 | ((dst & 7) << 3) | (dst & 7)]);
            return;
        }
        if dst >= 8 {
            self.emit(&[0x41]);
        }
        self.emit(&[0xC1, 0xC0 | (dst & 7), s]);
    }

    fn rol_r32_cl(&mut self, dst: u8) {
        // Zero-extend upper 32 bits first in case `cl & 31 == 0`.
        let rex_mov = if dst >= 8 { 0x45 } else { 0 };
        if rex_mov != 0 {
            self.emit(&[rex_mov]);
        }
        self.emit(&[0x89, 0xC0 | ((dst & 7) << 3) | (dst & 7)]);
        if dst >= 8 {
            self.emit(&[0x41]);
        }
        self.emit(&[0xD3, 0xC0 | (dst & 7)]);
    }

    fn add_r32_r32(&mut self, dst: u8, src: u8) {
        // Wrapping 32-bit add; hardware zero-extends result into 64-bit `dst`.
        let rex = 0x40 | if src >= 8 { 4 } else { 0 } | if dst >= 8 { 1 } else { 0 };
        if rex != 0x40 {
            self.emit(&[rex]);
        }
        self.emit(&[0x01, 0xC0 | ((src & 7) << 3) | (dst & 7)]);
    }

    fn add_r32_imm(&mut self, dst: u8, imm: u32) {
        if imm == 0 {
            let rex = if dst >= 8 { 0x45 } else { 0 };
            if rex != 0 {
                self.emit(&[rex]);
            }
            self.emit(&[0x89, 0xC0 | ((dst & 7) << 3) | (dst & 7)]);
            return;
        }
        if dst >= 8 {
            self.emit(&[0x41]);
        }
        if imm <= 127 {
            self.emit(&[0x83, 0xC0 | (dst & 7), imm as u8]);
        } else {
            self.emit(&[0x81, 0xC0 | (dst & 7)]);
            self.emit(&imm.to_le_bytes());
        }
    }

    fn sse2_rr(&mut self, prefix: u8, op2: u8, dst: u8, src: u8) {
        self.emit(&[prefix]);
        let rex = 0x40 | if dst >= 8 { 4 } else { 0 } | if src >= 8 { 1 } else { 0 };
        if rex != 0x40 {
            self.emit(&[rex]);
        }
        self.emit(&[0x0F, op2, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
    }

    fn movsd_xmm_xmm(&mut self, dst: u8, src: u8) {
        if dst != src {
            // Use `movaps` (full 128-bit reg copy, zero false dependency on old `dst[127:64]`,
            // 0-cycle rename on modern x86-64) instead of `movsd` (partial-register merge stall).
            let rex = 0x40 | if dst >= 8 { 4 } else { 0 } | if src >= 8 { 1 } else { 0 };
            if rex != 0x40 {
                self.emit(&[rex]);
            }
            self.emit(&[0x0F, 0x28, 0xC0 | ((dst & 7) << 3) | (src & 7)]);
        }
    }

    fn movsd_xmm_slot(&mut self, dst: u8, slot: usize) {
        self.emit(&[0xF2]);
        if dst >= 8 {
            self.emit(&[0x44]);
        }
        let modrm = 0x80 | ((dst & 7) << 3) | RBX;
        self.emit(&[0x0F, 0x10, modrm]);
        self.emit(&((slot * 8) as i32).to_le_bytes());
    }

    fn movsd_slot_xmm(&mut self, slot: usize, src: u8) {
        self.emit(&[0xF2]);
        if src >= 8 {
            self.emit(&[0x44]);
        }
        let modrm = 0x80 | ((src & 7) << 3) | RBX;
        self.emit(&[0x0F, 0x11, modrm]);
        self.emit(&((slot * 8) as i32).to_le_bytes());
    }

    fn movq_xmm_r64(&mut self, dst_xmm: u8, src_gpr: u8) {
        let rex = 0x48 | if dst_xmm >= 8 { 4 } else { 0 } | if src_gpr >= 8 { 1 } else { 0 };
        self.emit(&[0x66, rex, 0x0F, 0x6E, 0xC0 | ((dst_xmm & 7) << 3) | (src_gpr & 7)]);
    }

    fn movq_r64_xmm(&mut self, dst_gpr: u8, src_xmm: u8) {
        let rex = 0x48 | if src_xmm >= 8 { 4 } else { 0 } | if dst_gpr >= 8 { 1 } else { 0 };
        self.emit(&[0x66, rex, 0x0F, 0x7E, 0xC0 | ((src_xmm & 7) << 3) | (dst_gpr & 7)]);
    }

    fn addsd_xmm_xmm(&mut self, dst: u8, src: u8) {
        self.sse2_rr(0xF2, 0x58, dst, src);
    }

    fn subsd_xmm_xmm(&mut self, dst: u8, src: u8) {
        self.sse2_rr(0xF2, 0x5C, dst, src);
    }

    fn mulsd_xmm_xmm(&mut self, dst: u8, src: u8) {
        self.sse2_rr(0xF2, 0x59, dst, src);
    }

    fn divsd_xmm_xmm(&mut self, dst: u8, src: u8) {
        self.sse2_rr(0xF2, 0x5E, dst, src);
    }

    fn sqrtsd_xmm_xmm(&mut self, dst: u8, src: u8) {
        self.sse2_rr(0xF2, 0x51, dst, src);
    }

    fn ucomisd_xmm_xmm(&mut self, lhs: u8, rhs: u8) {
        self.sse2_rr(0x66, 0x2E, lhs, rhs);
    }

    fn emit_f64_finite_check_xmm(&mut self, xmm: u8) {
        // Checks IEEE-754 exponent != 0x7FF in integer domain (off FP critical path).
        // Preserves all XMM regs; clobbers RAX.
        self.movq_r64_xmm(RAX, xmm);
        self.emit(&[0x48, 0xC1, 0xE8, 0x34]);             // shr rax, 52
        self.emit(&[0x25, 0xFF, 0x07, 0x00, 0x00]);       // and eax, 0x7FF
        self.emit(&[0x3D, 0xFF, 0x07, 0x00, 0x00]);       // cmp eax, 0x7FF
        self.jcc(CC_JE, "__trap_math");
    }

    fn movsd_xmm_mem_rsp(&mut self, dst: u8) {
        self.emit(&[0xF2]);
        if dst >= 8 {
            self.emit(&[0x44]);
        }
        self.emit(&[0x0F, 0x10, 0x04 | ((dst & 7) << 3), 0x24]);
    }

    fn movsd_mem_rsp_xmm(&mut self, src: u8) {
        self.emit(&[0xF2]);
        if src >= 8 {
            self.emit(&[0x44]);
        }
        self.emit(&[0x0F, 0x11, 0x04 | ((src & 7) << 3), 0x24]);
    }

    fn and_rax_imm(&mut self, mask: u64) {
        if mask <= 127 {
            self.and_r64_imm8(RAX, mask as u8);
        } else if mask <= i32::MAX as u64 {
            self.emit(&[0x48, 0x25]);
            self.emit(&(mask as u32).to_le_bytes());
        } else {
            self.mov_r64_imm64(RCX, mask);
            self.and_r64_r64(RAX, RCX);
        }
    }

    fn add_r64_imm_checked(&mut self, reg: u8, imm: u64) {
        if imm == 0 {
            return;
        }
        if imm <= 127 {
            self.add_r64_imm8(reg, imm as u8);
        } else if imm <= i32::MAX as u64 {
            if reg == RAX {
                self.emit(&[0x48, 0x05]);
            } else {
                let rex = 0x48 | if reg >= 8 { 1 } else { 0 };
                self.emit(&[rex, 0x81, 0xC0 | (reg & 7)]);
            }
            self.emit(&(imm as u32).to_le_bytes());
        } else {
            self.mov_r64_imm64(RCX, imm);
            self.add_r64_r64(reg, RCX);
        }
        self.jcc(CC_JC, "__trap_math");
    }

    fn sub_r64_imm_checked(&mut self, reg: u8, imm: u64) {
        if imm == 0 {
            return;
        }
        if imm <= 127 {
            self.sub_r64_imm8(reg, imm as u8);
        } else if imm <= i32::MAX as u64 {
            if reg == RAX {
                self.emit(&[0x48, 0x2D]);
            } else {
                let rex = 0x48 | if reg >= 8 { 1 } else { 0 };
                self.emit(&[rex, 0x81, 0xE8 | (reg & 7)]);
            }
            self.emit(&(imm as u32).to_le_bytes());
        } else {
            self.mov_r64_imm64(RCX, imm);
            self.sub_r64_r64(reg, RCX);
        }
        self.jcc(CC_JC, "__trap_math");
    }

    fn add_rax_imm_checked(&mut self, imm: u64) {
        self.add_r64_imm_checked(RAX, imm);
    }

    fn sub_rax_imm_checked(&mut self, imm: u64) {
        self.sub_r64_imm_checked(RAX, imm);
    }

    fn or_rax_imm(&mut self, imm: u64) {
        if imm == 0 {
            return;
        }
        if imm <= 127 {
            self.emit(&[0x48, 0x83, 0xC8, imm as u8]);
        } else if imm <= i32::MAX as u64 {
            self.emit(&[0x48, 0x0D]);
            self.emit(&(imm as u32).to_le_bytes());
        } else {
            self.mov_r64_imm64(RCX, imm);
            self.or_r64_r64(RAX, RCX);
        }
    }

    fn xor_rax_imm(&mut self, imm: u64) {
        if imm == 0 {
            return;
        }
        if imm <= 127 {
            self.xor_r64_imm8(RAX, imm as u8);
        } else if imm <= i32::MAX as u64 {
            self.emit(&[0x48, 0x35]);
            self.emit(&(imm as u32).to_le_bytes());
        } else {
            self.mov_r64_imm64(RCX, imm);
            self.xor_r64_r64(RAX, RCX);
        }
    }

    fn cmp_r64_imm(&mut self, reg: u8, imm: u64) {
        if imm <= 127 {
            let rex = 0x48 | if reg >= 8 { 1 } else { 0 };
            self.emit(&[rex, 0x83, 0xF8 | (reg & 7), imm as u8]);
        } else if imm <= i32::MAX as u64 {
            if reg == RAX {
                self.emit(&[0x48, 0x3D]);
            } else {
                let rex = 0x48 | if reg >= 8 { 1 } else { 0 };
                self.emit(&[rex, 0x81, 0xF8 | (reg & 7)]);
            }
            self.emit(&(imm as u32).to_le_bytes());
        } else {
            debug_assert!(reg != RCX, "cmp_r64_imm uses RCX as scratch for imm > i32::MAX");
            self.mov_r64_imm64(RCX, imm);
            self.cmp_r64_r64(reg, RCX);
        }
    }

    fn cmp_rax_imm(&mut self, imm: u64) {
        self.cmp_r64_imm(RAX, imm);
    }

    fn imul_rdx_imm(&mut self, imm: u64) {
        if imm <= 127 {
            self.emit(&[0x48, 0x6B, 0xD2, imm as u8]); // imul rdx, rdx, imm8
        } else if imm <= i32::MAX as u64 {
            self.emit(&[0x48, 0x69, 0xD2]); // imul rdx, rdx, imm32
            self.emit(&(imm as u32).to_le_bytes());
        } else {
            self.mov_r64_imm64(RCX, imm);
            self.imul_rdx_rcx();
        }
    }

    fn imul_rdx_rcx(&mut self) {
        self.emit(&[0x48, 0x0F, 0xAF, 0xD1]); // imul rdx, rcx
    }

    fn emit_div_rem_const(&mut self, is_rem: bool, d: u64) {
        // Dividend in RAX. Result in RAX. Clobbers RCX, RDX, R8.
        if d == 0 {
            self.jmp("__trap_math");
            return;
        }
        if d == 1 {
            if is_rem {
                self.xor_r64_r64(RAX, RAX);
            }
            return;
        }
        if d.is_power_of_two() {
            if is_rem {
                self.and_rax_imm(d - 1);
            } else {
                self.shr_r64_imm8(RAX, d.trailing_zeros() as u8);
            }
            return;
        }
        if d >= (1u64 << 63) {
            // For d >= 2^63: q = (n >= d) as u64, r = if n >= d { n - d } else { n }
            self.mov_r64_imm64(RCX, d);
            self.cmp_r64_r64(RAX, RCX);
            if is_rem {
                self.mov_r64_r64(RDX, RAX);
                self.sub_r64_r64(RDX, RCX);
                self.emit(&[0x48, 0x0F, 0x43, 0xC2]); // cmovae rax, rdx
            } else {
                self.setcc_rax(0x93); // setae al; movzx rax, al
            }
            return;
        }

        let m = magic_u64(d);
        if is_rem || m.add {
            self.mov_r64_r64(R8, RAX);
        }
        self.mov_r64_imm64(RCX, m.magic);
        self.emit(&[0x48, 0xF7, 0xE1]); // mul rcx -> rdx = high64(n * magic)
        if m.add {
            self.mov_r64_r64(RAX, R8);
            self.sub_r64_r64(RAX, RDX);
            self.shr_r64_imm8(RAX, 1);
            self.add_r64_r64(RAX, RDX);
            if m.shift > 1 {
                self.shr_r64_imm8(RAX, m.shift - 1);
            }
            if is_rem {
                self.imul_rdx_imm(d);
                self.mov_r64_r64(RAX, R8);
                self.sub_r64_r64(RAX, RDX);
            }
        } else {
            self.shr_r64_imm8(RDX, m.shift);
            if is_rem {
                self.imul_rdx_imm(d);
                self.mov_r64_r64(RAX, R8);
                self.sub_r64_r64(RAX, RDX);
            } else {
                self.mov_r64_r64(RAX, RDX);
            }
        }
    }

    fn mul_rcx_checked(&mut self) {
        // Unsigned multiply: rdx:rax = rax * rcx; CF=1 if overflow past 64 bits.
        self.emit(&[0x48, 0xF7, 0xE1]);
        self.jcc(CC_JC, "__trap_math");
    }

    fn emit_mul_const_checked(&mut self, d: u64) {
        // Exact checked unsigned multiply `rax * d` (traps 101 on overflow past 64 bits).
        // For `2^k` and `2^k - 1`, replaces 4-cycle `mul rcx` with 1-2 cycle shift/sub + parallel bound check.
        if d == 0 {
            self.xor_r64_r64(RAX, RAX);
            return;
        }
        if d == 1 {
            return;
        }
        if d.is_power_of_two() {
            let k = d.trailing_zeros() as u8;
            self.mov_r64_imm64(RCX, u64::MAX / d);
            self.cmp_r64_r64(RAX, RCX);
            self.jcc(CC_JA, "__trap_math");
            self.emit(&[0x48, 0xC1, 0xE0, k]); // shl rax, k
            return;
        }
        if let Some(dp1) = d.checked_add(1) {
            if dp1.is_power_of_two() {
                let k = dp1.trailing_zeros() as u8;
                self.mov_r64_r64(R8, RAX);
                self.mov_r64_imm64(RCX, u64::MAX / d);
                self.cmp_r64_r64(RAX, RCX);
                self.jcc(CC_JA, "__trap_math");
                self.emit(&[0x48, 0xC1, 0xE0, k]); // shl rax, k
                self.sub_r64_r64(RAX, R8);         // (x << k) - x == x * (2^k - 1) mod 2^64
                return;
            }
        }
        self.mov_r64_imm64(RCX, d);
        self.mul_rcx_checked();
    }

    fn div_rcx_checked(&mut self) {
        self.test_r64_r64(RCX, RCX);
        self.jcc(CC_JE, "__trap_math");
        self.xor_r64_r64(RDX, RDX);
        self.emit(&[0x48, 0xF7, 0xF1]); // div rcx -> quotient in rax, remainder in rdx
    }

    fn cmp_r64_r64(&mut self, a: u8, b: u8) {
        let rex = 0x48 | if b >= 8 { 4 } else { 0 } | if a >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | ((b & 7) << 3) | (a & 7);
        self.emit(&[rex, 0x39, modrm]);
    }

    fn test_r64_r64(&mut self, a: u8, b: u8) {
        let rex = 0x48 | if b >= 8 { 4 } else { 0 } | if a >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | ((b & 7) << 3) | (a & 7);
        self.emit(&[rex, 0x85, modrm]);
    }

    fn setcc_rax(&mut self, setcc_op2: u8) {
        // set<cc> al; movzx rax, al
        self.emit(&[0x0F, setcc_op2, 0xC0]);
        self.emit(&[0x48, 0x0F, 0xB6, 0xC0]);
    }

    fn emit_arena_bounds_check(&mut self, width: u8) {
        // Expects address in RAX. Preserves RAX. Clobbers RCX, RDX.
        // Invariant I-2: ARENA_BASE <= addr && addr + width <= r13 (allocated slab).
        self.mov_r64_imm64(RCX, ARENA_BASE);
        self.cmp_r64_r64(RAX, RCX);
        self.jcc(CC_JC, "__trap_oob");
        self.mov_r64_r64(RDX, RAX);
        self.add_r64_imm8(RDX, width);
        self.jcc(CC_JC, "__trap_oob");
        self.cmp_r64_r64(RDX, R13);
        self.jcc(CC_JA, "__trap_oob");
    }

    fn emit_arena_range_check(&mut self) {
        // Expects ptr in RAX, len in RCX. Preserves RAX, RCX, RSI, RDI. Clobbers RDX, R9.
        // Invariant I-2: ARENA_BASE <= ptr && ptr + len <= r13 (no u64 wrap).
        self.mov_r64_imm64(R9, ARENA_BASE);
        self.cmp_r64_r64(RAX, R9);
        self.jcc(CC_JC, "__trap_oob");
        self.mov_r64_r64(RDX, RAX);
        self.add_r64_r64(RDX, RCX);
        self.jcc(CC_JC, "__trap_oob");
        self.cmp_r64_r64(RDX, R13);
        self.jcc(CC_JA, "__trap_oob");
    }

    fn jmp(&mut self, label: impl Into<String>) {
        self.emit(&[0xE9]);
        self.rel_fixups.push((self.code.len(), label.into()));
        self.emit(&[0u8; 4]);
    }

    fn jcc(&mut self, cc2: u8, label: impl Into<String>) {
        self.emit(&[0x0F, cc2]);
        self.rel_fixups.push((self.code.len(), label.into()));
        self.emit(&[0u8; 4]);
    }

    fn call(&mut self, label: impl Into<String>) {
        self.emit(&[0xE8]);
        self.rel_fixups.push((self.code.len(), label.into()));
        self.emit(&[0u8; 4]);
    }

    fn ret(&mut self) {
        self.emit(&[0xC3]);
    }

    fn syscall(&mut self) {
        self.emit(&[0x0F, 0x05]);
    }

    fn emit_f64_finite_check_rax(&mut self) {
        // Expects IEEE-754 f64 bits in RAX. Preserves RAX. Clobbers RCX.
        // Traps with exit 101 (__trap_math) if exponent == 0x7FF (NaN or ±Inf).
        self.mov_r64_r64(RCX, RAX);
        self.emit(&[0x48, 0xC1, 0xE9, 0x34]); // shr rcx, 52
        self.emit(&[0x81, 0xE1, 0xFF, 0x07, 0x00, 0x00]); // and ecx, 0x7FF
        self.emit(&[0x81, 0xF9, 0xFF, 0x07, 0x00, 0x00]); // cmp ecx, 0x7FF
        self.jcc(CC_JE, "__trap_math");
    }

    fn emit_f64_binop_arith(&mut self, op: BinOp) {
        // Inputs: lhs f64 bits in RAX, rhs f64 bits in RCX. Result bits in RAX.
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC9]); // movq xmm1, rcx
        match op {
            BinOp::Add => self.emit(&[0xF2, 0x0F, 0x58, 0xC1]), // addsd xmm0, xmm1
            BinOp::Sub => self.emit(&[0xF2, 0x0F, 0x5C, 0xC1]), // subsd xmm0, xmm1
            BinOp::Mul => self.emit(&[0xF2, 0x0F, 0x59, 0xC1]), // mulsd xmm0, xmm1
            BinOp::Div => self.emit(&[0xF2, 0x0F, 0x5E, 0xC1]), // divsd xmm0, xmm1
            _ => unreachable!(),
        }
        self.emit(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
        self.emit_f64_finite_check_rax();
    }

    fn emit_f64_cmp(&mut self, op: BinOp) {
        // Inputs: lhs f64 bits in RAX, rhs f64 bits in RCX. Boolean 0/1 in RAX.
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC9]); // movq xmm1, rcx
        match op {
            BinOp::Gt => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                self.setcc_rax(0x97); // seta
            }
            BinOp::Ge => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                self.setcc_rax(0x93); // setae
            }
            BinOp::Lt => {
                // Swap operands so unordered (NaN) yields 0.
                self.emit(&[0x66, 0x0F, 0x2E, 0xC8]); // ucomisd xmm1, xmm0
                self.setcc_rax(0x97); // seta
            }
            BinOp::Le => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC8]); // ucomisd xmm1, xmm0
                self.setcc_rax(0x93); // setae
            }
            BinOp::Eq => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                self.emit(&[0x0F, 0x94, 0xC0]); // sete al
                self.emit(&[0x0F, 0x9B, 0xC1]); // setnp cl
                self.emit(&[0x20, 0xC8]);       // and al, cl
                self.emit(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
            }
            BinOp::Ne => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                self.emit(&[0x0F, 0x95, 0xC0]); // setne al
                self.emit(&[0x0F, 0x9A, 0xC1]); // setp cl
                self.emit(&[0x08, 0xC8]);       // or al, cl
                self.emit(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
            }
            _ => unreachable!(),
        }
    }

    fn emit_runtime(&mut self) {
        // 1. __rt_print_u64(rdi = val) — 48 bytes total stack (8 ret + 40 scratchpad)
        self.label("__rt_print_u64");
        self.emit(&[0x48, 0x83, 0xEC, 0x28]);       // sub rsp, 40
        self.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x20]); // lea rcx, [rsp + 32]
        self.emit(&[0x48, 0xFF, 0xC9]);             // dec rcx
        self.emit(&[0xC6, 0x01, 0x0A]);             // mov byte ptr [rcx], '\n'
        self.mov_r64_r64(RAX, RDI);
        self.mov_r64_imm64(R8, 10);
        let digit_loop = self.pc();
        self.xor_r64_r64(RDX, RDX);
        self.emit(&[0x49, 0xF7, 0xF0]);             // div r8
        self.emit(&[0x80, 0xC2, 0x30]);             // add dl, '0'
        self.emit(&[0x48, 0xFF, 0xC9]);             // dec rcx
        self.emit(&[0x88, 0x11]);                   // mov byte ptr [rcx], dl
        self.test_r64_r64(RAX, RAX);
        let rel = (digit_loop as isize - (self.pc() as isize + 2)) as i8;
        self.emit(&[0x75, rel as u8]);              // jnz digit_loop
        self.emit(&[0x48, 0x8D, 0x54, 0x24, 0x20]); // lea rdx, [rsp + 32]
        self.sub_r64_r64(RDX, RCX);
        self.mov_r64_r64(RSI, RCX);
        self.mov_r64_imm64(RDI, 1);
        self.mov_r64_imm64(RAX, 1);
        self.syscall();
        self.emit(&[0x48, 0x83, 0xC4, 0x28]);       // add rsp, 40
        self.ret();

        // 2. __rt_zong_rax(rax) -> rax = reverse_low_6_bits(rax)
        self.label("__rt_zong_rax");
        self.and_r64_imm8(RAX, 0x3F);
        self.xor_r64_r64(RDX, RDX);
        self.mov_r64_imm64(RCX, 6);
        let zloop = self.pc();
        self.emit(&[0x48, 0xD1, 0xE2]); // shl rdx, 1
        self.mov_r64_r64(R8, RAX);
        self.and_r64_imm8(R8, 1);
        self.emit(&[0x4C, 0x09, 0xC2]); // or rdx, r8
        self.emit(&[0x48, 0xD1, 0xE8]); // shr rax, 1
        self.emit(&[0x48, 0xFF, 0xC9]); // dec rcx
        let zrel = (zloop as isize - (self.pc() as isize + 2)) as i8;
        self.emit(&[0x75, zrel as u8]);
        self.mov_r64_r64(RAX, RDX);
        self.ret();

        // 2b. __rt_print_f64(rdi = f64_bits) — 64-byte stack frame, pure SSE2
        // Prints fixed-point decimal with 6 fractional digits (e.g. `1.414213\n` or `-3.500000\n`).
        self.label("__rt_print_f64");
        self.emit(&[0x48, 0x83, 0xEC, 0x40]); // sub rsp, 64
        self.mov_r64_r64(RAX, RDI);
        self.emit_f64_finite_check_rax();
        // Extract sign bit into R9 and |x| bits into RAX
        self.mov_r64_r64(R9, RAX);
        self.emit(&[0x49, 0xC1, 0xE9, 0x3F]); // shr r9, 63
        self.mov_r64_imm64(RCX, 0x7FFF_FFFF_FFFF_FFFF);
        self.and_r64_r64(RAX, RCX);
        // Normalize -0.0 -> 0.0 for clean output
        let not_zero_lbl_pos = self.pc();
        self.test_r64_r64(RAX, RAX);
        self.emit(&[0x75, 0x00]); // jnz skip_zero_sign
        let zero_sign_fix = self.pc() - 1;
        self.xor_r64_r64(R9, R9);
        let skip_zero_sign = self.pc();
        self.code[zero_sign_fix] = (skip_zero_sign - (zero_sign_fix + 1)) as u8;
        let _ = not_zero_lbl_pos;
        // Require |x| < 2^63 so cvttsd2si fits cleanly in i64
        self.mov_r64_imm64(RCX, 0x43E0_0000_0000_0000_u64); // 2^63
        self.cmp_r64_r64(RAX, RCX);
        self.jcc(CC_JAE, "__trap_math");
        // int_part = trunc(|x|) -> r8
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
        self.emit(&[0xF2, 0x4C, 0x0F, 0x2C, 0xC0]); // cvttsd2si r8, xmm0
        // frac = (|x| - cvtsi2sd(r8)) * 1_000_000.0 -> r10
        self.emit(&[0xF2, 0x49, 0x0F, 0x2A, 0xC8]); // cvtsi2sd xmm1, r8
        self.emit(&[0xF2, 0x0F, 0x5C, 0xC1]);       // subsd xmm0, xmm1
        self.mov_r64_imm64(RCX, 1_000_000.0_f64.to_bits());
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC9]); // movq xmm1, rcx
        self.emit(&[0xF2, 0x0F, 0x59, 0xC1]);       // mulsd xmm0, xmm1
        self.emit(&[0xF2, 0x4C, 0x0F, 0x2C, 0xD0]); // cvttsd2si r10, xmm0
        // Clamp r10 to [0, 999_999]
        self.mov_r64_imm64(RCX, 999_999);
        self.cmp_r64_r64(R10, RCX);
        self.emit(&[0x76, 0x03]); // jbe +3 (skip mov r10, rcx)
        self.mov_r64_r64(R10, RCX);
        // Format backwards starting at rcx = rsp + 56
        self.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x38]); // lea rcx, [rsp + 56]
        self.emit(&[0x48, 0xFF, 0xC9]);             // dec rcx
        self.emit(&[0xC6, 0x01, 0x0A]);             // mov byte ptr [rcx], '\n'
        // 6 fractional digits from r10
        self.mov_r64_r64(RAX, R10);
        self.mov_r64_imm64(R10, 10);
        self.mov_r64_imm64(R11, 6);
        let frac_loop = self.pc();
        self.xor_r64_r64(RDX, RDX);
        self.emit(&[0x49, 0xF7, 0xF2]);             // div r10
        self.emit(&[0x80, 0xC2, 0x30]);             // add dl, '0'
        self.emit(&[0x48, 0xFF, 0xC9]);             // dec rcx
        self.emit(&[0x88, 0x11]);                   // mov byte ptr [rcx], dl
        self.emit(&[0x49, 0xFF, 0xCB]);             // dec r11
        let frel = (frac_loop as isize - (self.pc() as isize + 2)) as i8;
        self.emit(&[0x75, frel as u8]);             // jnz frac_loop
        // Decimal point
        self.emit(&[0x48, 0xFF, 0xC9]);             // dec rcx
        self.emit(&[0xC6, 0x01, b'.']);             // mov byte ptr [rcx], '.'
        // Integer digits from r8 (at least one digit)
        self.mov_r64_r64(RAX, R8);
        let int_loop = self.pc();
        self.xor_r64_r64(RDX, RDX);
        self.emit(&[0x49, 0xF7, 0xF2]);             // div r10
        self.emit(&[0x80, 0xC2, 0x30]);             // add dl, '0'
        self.emit(&[0x48, 0xFF, 0xC9]);             // dec rcx
        self.emit(&[0x88, 0x11]);                   // mov byte ptr [rcx], dl
        self.test_r64_r64(RAX, RAX);
        let irel = (int_loop as isize - (self.pc() as isize + 2)) as i8;
        self.emit(&[0x75, irel as u8]);             // jnz int_loop
        // Optional '-' sign
        self.test_r64_r64(R9, R9);
        self.emit(&[0x74, 0x06]);                   // jz +6 (skip dec rcx; mov [rcx], '-')
        self.emit(&[0x48, 0xFF, 0xC9]);             // dec rcx
        self.emit(&[0xC6, 0x01, b'-']);             // mov byte ptr [rcx], '-'
        // write(1, rcx, (rsp + 56) - rcx)
        self.emit(&[0x48, 0x8D, 0x54, 0x24, 0x38]); // lea rdx, [rsp + 56]
        self.sub_r64_r64(RDX, RCX);
        self.mov_r64_r64(RSI, RCX);
        self.mov_r64_imm64(RDI, 1);
        self.mov_r64_imm64(RAX, 1);
        self.syscall();
        self.emit(&[0x48, 0x83, 0xC4, 0x40]);       // add rsp, 64
        self.ret();

        // 3. Hardware Fail-Stop Traps (101 math, 102 fuel, 103 arena full, 104 OOB, 105 I/O)
        let traps: [(&str, &[u8], u64); 5] = [
            ("__trap_math", b"[FAIL-STOP I-5] Arithmetic overflow/underflow/div0\n", 101),
            ("__trap_fuel", b"[FAIL-STOP I-8] Step fuel exhausted\n", 102),
            ("__trap_arena", b"[FAIL-STOP I-6] Fixed arena full\n", 103),
            ("__trap_oob", b"[FAIL-STOP I-2] Arena bounds violation\n", 104),
            ("__trap_io", b"[FAIL-STOP I-4] File I/O error\n", 105),
        ];
        for (name, msg, code) in traps {
            let (off, len) = self.add_rodata(msg);
            self.label(name);
            self.mov_r64_imm64(RDI, 2);
            self.mov_r64_rodata(RSI, off);
            self.mov_r64_imm64(RDX, len as u64);
            self.mov_r64_imm64(RAX, 1);
            self.syscall();
            self.mov_r64_imm64(RDI, code);
            self.mov_r64_imm64(RAX, 231);
            self.syscall();
        }
    }

    fn build_elf64(mut self, arena_size: u64) -> Vec<u8> {
        let rw_total_size = rw_total_size_for(arena_size);
        let text_filesz = ENTRY_OFFSET + (self.code.len() as u64);
        // Place `.rodata` on its own clean page boundary with strictly PF_R permissions.
        let ro_offset = align_up(text_filesz, PAGE_ALIGN);
        let ro_vaddr = BASE_RX + ro_offset;
        let ro_filesz = self.rodata.len() as u64;

        for (pos, label) in &self.rel_fixups {
            let target = *self
                .labels
                .get(label)
                .unwrap_or_else(|| panic!("missing internal label `{label}`"));
            let rel = (target as isize - (*pos as isize + 4)) as i32;
            self.code[*pos..*pos + 4].copy_from_slice(&rel.to_le_bytes());
        }

        for (pos, ro_off) in &self.rodata_fixups {
            let addr = ro_vaddr + (*ro_off as u64);
            self.code[*pos..*pos + 8].copy_from_slice(&addr.to_le_bytes());
        }

        let total_size = (ro_offset + ro_filesz) as usize;
        let mut elf = Vec::with_capacity(total_size);

        // ELF64 Header (64 bytes)
        elf.extend_from_slice(b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00");
        elf.extend_from_slice(&2u16.to_le_bytes());        // ET_EXEC
        elf.extend_from_slice(&62u16.to_le_bytes());       // EM_X86_64
        elf.extend_from_slice(&1u32.to_le_bytes());        // EV_CURRENT
        elf.extend_from_slice(&ENTRY_VADDR.to_le_bytes()); // e_entry
        elf.extend_from_slice(&EHDR_SIZE.to_le_bytes());   // e_phoff
        elf.extend_from_slice(&0u64.to_le_bytes());        // e_shoff
        elf.extend_from_slice(&0u32.to_le_bytes());        // e_flags
        elf.extend_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
        elf.extend_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
        elf.extend_from_slice(&(PHDR_COUNT as u16).to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());

        // Program Header 0: PT_LOAD .text (PF_R | PF_X)
        elf.extend_from_slice(&PT_LOAD.to_le_bytes());
        elf.extend_from_slice(&(PF_R | PF_X).to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&BASE_RX.to_le_bytes());
        elf.extend_from_slice(&BASE_RX.to_le_bytes());
        elf.extend_from_slice(&text_filesz.to_le_bytes());
        elf.extend_from_slice(&text_filesz.to_le_bytes());
        elf.extend_from_slice(&PAGE_ALIGN.to_le_bytes());

        // Program Header 1: PT_LOAD .rodata (PF_R only)
        elf.extend_from_slice(&PT_LOAD.to_le_bytes());
        elf.extend_from_slice(&PF_R.to_le_bytes());
        elf.extend_from_slice(&ro_offset.to_le_bytes());
        elf.extend_from_slice(&ro_vaddr.to_le_bytes());
        elf.extend_from_slice(&ro_vaddr.to_le_bytes());
        elf.extend_from_slice(&ro_filesz.to_le_bytes());
        elf.extend_from_slice(&ro_filesz.to_le_bytes());
        elf.extend_from_slice(&PAGE_ALIGN.to_le_bytes());

        // Program Header 2: PT_LOAD .bss (PF_R | PF_W, filesz = 0)
        elf.extend_from_slice(&PT_LOAD.to_le_bytes());
        elf.extend_from_slice(&(PF_R | PF_W).to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&BASE_RW.to_le_bytes());
        elf.extend_from_slice(&BASE_RW.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&rw_total_size.to_le_bytes());
        elf.extend_from_slice(&PAGE_ALIGN.to_le_bytes());

        // Program Header 3: PT_GNU_STACK (PF_R | PF_W — non-executable stack)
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

    fn build_dynamic_elf64(mut self, arena_size: u64) -> Vec<u8> {
        let rw_total_size = rw_total_size_for(arena_size);
        let text_filesz = DYN_ENTRY_OFFSET + (self.code.len() as u64);

        // Segment 1 (PF_R): .rodata followed by .hash, .dynsym, .dynstr, .rela.dyn
        let ro_offset = align_up(text_filesz, PAGE_ALIGN);
        let ro_vaddr = BASE_RX + ro_offset;
        let mut ro_buf = std::mem::take(&mut self.rodata);

        // .hash (SysV hash table: nbucket=1, nchain=4)
        while !ro_buf.len().is_multiple_of(8) {
            ro_buf.push(0);
        }
        let hash_off = ro_buf.len() as u64;
        let hash_vaddr = ro_vaddr + hash_off;
        for w in [1u32, 4, 1, 0, 2, 3, 0] {
            ro_buf.extend_from_slice(&w.to_le_bytes());
        }

        // .dynsym (4 x Elf64_Sym: STN_UNDEF, dlopen, dlsym, dlclose)
        while !ro_buf.len().is_multiple_of(8) {
            ro_buf.push(0);
        }
        let dynsym_off = ro_buf.len() as u64;
        let dynsym_vaddr = ro_vaddr + dynsym_off;
        ro_buf.extend_from_slice(&[0u8; 24]); // STN_UNDEF
        for name_off in [11u32, 18, 24] {
            ro_buf.extend_from_slice(&name_off.to_le_bytes()); // st_name
            ro_buf.push(0x12); // STB_GLOBAL | STT_FUNC
            ro_buf.push(0);    // st_other
            ro_buf.extend_from_slice(&0u16.to_le_bytes()); // st_shndx (SHN_UNDEF)
            ro_buf.extend_from_slice(&0u64.to_le_bytes()); // st_value
            ro_buf.extend_from_slice(&0u64.to_le_bytes()); // st_size
        }

        // .dynstr (32 bytes)
        let dynstr_off = ro_buf.len() as u64;
        let dynstr_vaddr = ro_vaddr + dynstr_off;
        let dynstr = b"\0libc.so.6\0dlopen\0dlsym\0dlclose\0";
        debug_assert_eq!(dynstr.len(), 32);
        ro_buf.extend_from_slice(dynstr);

        // .rela.dyn (3 x Elf64_Rela: R_X86_64_GLOB_DAT into .got slots 0, 1, 2)
        while !ro_buf.len().is_multiple_of(8) {
            ro_buf.push(0);
        }
        let rela_off = ro_buf.len() as u64;
        let rela_vaddr = ro_vaddr + rela_off;
        let rela_size = 3u64 * 24;
        let ro_filesz_pre_rela = ro_buf.len() as u64 + rela_size;

        // Segment 2 (PF_R | PF_W): .dynamic (10 * 16 = 160 B) + .got (3 * 8 = 24 B)
        let data_offset = align_up(ro_offset + ro_filesz_pre_rela, PAGE_ALIGN);
        let data_vaddr = BASE_RX + data_offset;
        let dynamic_size: u64 = 10 * 16;
        let got_vaddr = data_vaddr + dynamic_size;
        let data_filesz: u64 = dynamic_size + 3 * 8;
        assert!(
            data_vaddr + data_filesz <= BASE_RW,
            "dynamic metadata segment overlaps Kres RW base 0x{BASE_RW:x}"
        );

        for sym_idx in 1u64..=3 {
            let r_offset = got_vaddr + (sym_idx - 1) * 8;
            let r_info = (sym_idx << 32) | R_X86_64_GLOB_DAT;
            ro_buf.extend_from_slice(&r_offset.to_le_bytes());
            ro_buf.extend_from_slice(&r_info.to_le_bytes());
            ro_buf.extend_from_slice(&0i64.to_le_bytes());
        }
        let ro_filesz = ro_buf.len() as u64;

        let mut data_buf = Vec::with_capacity(data_filesz as usize);
        let dyn_entries: [(i64, u64); 10] = [
            (DT_NEEDED, 1), // "libc.so.6"
            (DT_HASH, hash_vaddr),
            (DT_STRTAB, dynstr_vaddr),
            (DT_SYMTAB, dynsym_vaddr),
            (DT_RELA, rela_vaddr),
            (DT_RELASZ, rela_size),
            (DT_RELAENT, 24),
            (DT_STRSZ, dynstr.len() as u64),
            (DT_SYMENT, 24),
            (DT_NULL, 0),
        ];
        for (tag, val) in dyn_entries {
            data_buf.extend_from_slice(&tag.to_le_bytes());
            data_buf.extend_from_slice(&val.to_le_bytes());
        }
        data_buf.extend_from_slice(&[0u8; 24]); // .got (3 slots)

        for (pos, label) in &self.rel_fixups {
            let target = *self
                .labels
                .get(label)
                .unwrap_or_else(|| panic!("missing internal label `{label}`"));
            let rel = (target as isize - (*pos as isize + 4)) as i32;
            self.code[*pos..*pos + 4].copy_from_slice(&rel.to_le_bytes());
        }

        for (pos, ro_off) in &self.rodata_fixups {
            let addr = ro_vaddr + (*ro_off as u64);
            self.code[*pos..*pos + 8].copy_from_slice(&addr.to_le_bytes());
        }

        for (pos, slot) in &self.got_fixups {
            let addr = got_vaddr + (*slot as u64) * 8;
            self.code[*pos..*pos + 8].copy_from_slice(&addr.to_le_bytes());
        }

        let total_size = (data_offset + data_filesz) as usize;
        let mut elf = Vec::with_capacity(total_size);

        // ELF64 Header (64 bytes)
        elf.extend_from_slice(b"\x7fELF\x02\x01\x01\x00\x00\x00\x00\x00\x00\x00\x00\x00");
        elf.extend_from_slice(&2u16.to_le_bytes());            // ET_EXEC
        elf.extend_from_slice(&62u16.to_le_bytes());           // EM_X86_64
        elf.extend_from_slice(&1u32.to_le_bytes());            // EV_CURRENT
        elf.extend_from_slice(&DYN_ENTRY_VADDR.to_le_bytes()); // e_entry
        elf.extend_from_slice(&EHDR_SIZE.to_le_bytes());       // e_phoff
        elf.extend_from_slice(&0u64.to_le_bytes());            // e_shoff
        elf.extend_from_slice(&0u32.to_le_bytes());            // e_flags
        elf.extend_from_slice(&(EHDR_SIZE as u16).to_le_bytes());
        elf.extend_from_slice(&(PHDR_SIZE as u16).to_le_bytes());
        elf.extend_from_slice(&(DYN_PHDR_COUNT as u16).to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());
        elf.extend_from_slice(&0u16.to_le_bytes());

        // PHDR 0: PT_PHDR (PF_R)
        let phdr_bytes = DYN_PHDR_COUNT * PHDR_SIZE;
        elf.extend_from_slice(&PT_PHDR.to_le_bytes());
        elf.extend_from_slice(&PF_R.to_le_bytes());
        elf.extend_from_slice(&EHDR_SIZE.to_le_bytes());
        elf.extend_from_slice(&(BASE_RX + EHDR_SIZE).to_le_bytes());
        elf.extend_from_slice(&(BASE_RX + EHDR_SIZE).to_le_bytes());
        elf.extend_from_slice(&phdr_bytes.to_le_bytes());
        elf.extend_from_slice(&phdr_bytes.to_le_bytes());
        elf.extend_from_slice(&8u64.to_le_bytes());

        // PHDR 1: PT_INTERP (PF_R)
        elf.extend_from_slice(&PT_INTERP.to_le_bytes());
        elf.extend_from_slice(&PF_R.to_le_bytes());
        elf.extend_from_slice(&DYN_INTERP_OFFSET.to_le_bytes());
        elf.extend_from_slice(&DYN_INTERP_VADDR.to_le_bytes());
        elf.extend_from_slice(&DYN_INTERP_VADDR.to_le_bytes());
        elf.extend_from_slice(&(DYN_INTERP.len() as u64).to_le_bytes());
        elf.extend_from_slice(&(DYN_INTERP.len() as u64).to_le_bytes());
        elf.extend_from_slice(&1u64.to_le_bytes());

        // PHDR 2: PT_LOAD #0 .text (PF_R | PF_X)
        elf.extend_from_slice(&PT_LOAD.to_le_bytes());
        elf.extend_from_slice(&(PF_R | PF_X).to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&BASE_RX.to_le_bytes());
        elf.extend_from_slice(&BASE_RX.to_le_bytes());
        elf.extend_from_slice(&text_filesz.to_le_bytes());
        elf.extend_from_slice(&text_filesz.to_le_bytes());
        elf.extend_from_slice(&PAGE_ALIGN.to_le_bytes());

        // PHDR 3: PT_LOAD #1 .rodata + dynamic tables (PF_R only)
        elf.extend_from_slice(&PT_LOAD.to_le_bytes());
        elf.extend_from_slice(&PF_R.to_le_bytes());
        elf.extend_from_slice(&ro_offset.to_le_bytes());
        elf.extend_from_slice(&ro_vaddr.to_le_bytes());
        elf.extend_from_slice(&ro_vaddr.to_le_bytes());
        elf.extend_from_slice(&ro_filesz.to_le_bytes());
        elf.extend_from_slice(&ro_filesz.to_le_bytes());
        elf.extend_from_slice(&PAGE_ALIGN.to_le_bytes());

        // PHDR 4: PT_LOAD #2 .dynamic + .got (PF_R | PF_W)
        elf.extend_from_slice(&PT_LOAD.to_le_bytes());
        elf.extend_from_slice(&(PF_R | PF_W).to_le_bytes());
        elf.extend_from_slice(&data_offset.to_le_bytes());
        elf.extend_from_slice(&data_vaddr.to_le_bytes());
        elf.extend_from_slice(&data_vaddr.to_le_bytes());
        elf.extend_from_slice(&data_filesz.to_le_bytes());
        elf.extend_from_slice(&data_filesz.to_le_bytes());
        elf.extend_from_slice(&PAGE_ALIGN.to_le_bytes());

        // PHDR 5: PT_LOAD #3 .bss (PF_R | PF_W, filesz = 0)
        elf.extend_from_slice(&PT_LOAD.to_le_bytes());
        elf.extend_from_slice(&(PF_R | PF_W).to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&BASE_RW.to_le_bytes());
        elf.extend_from_slice(&BASE_RW.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&rw_total_size.to_le_bytes());
        elf.extend_from_slice(&PAGE_ALIGN.to_le_bytes());

        // PHDR 6: PT_DYNAMIC (PF_R | PF_W)
        elf.extend_from_slice(&PT_DYNAMIC.to_le_bytes());
        elf.extend_from_slice(&(PF_R | PF_W).to_le_bytes());
        elf.extend_from_slice(&data_offset.to_le_bytes());
        elf.extend_from_slice(&data_vaddr.to_le_bytes());
        elf.extend_from_slice(&data_vaddr.to_le_bytes());
        elf.extend_from_slice(&dynamic_size.to_le_bytes());
        elf.extend_from_slice(&dynamic_size.to_le_bytes());
        elf.extend_from_slice(&8u64.to_le_bytes());

        // PHDR 7: PT_GNU_STACK (PF_R | PF_W — non-executable stack)
        elf.extend_from_slice(&PT_GNU_STACK.to_le_bytes());
        elf.extend_from_slice(&(PF_R | PF_W).to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&0u64.to_le_bytes());
        elf.extend_from_slice(&16u64.to_le_bytes());

        elf.extend_from_slice(DYN_INTERP);
        elf.resize(DYN_ENTRY_OFFSET as usize, 0);
        elf.extend_from_slice(&self.code);
        elf.resize(ro_offset as usize, 0);
        elf.extend_from_slice(&ro_buf);
        elf.resize(data_offset as usize, 0);
        elf.extend_from_slice(&data_buf);
        elf
    }
}

// ============================================================================
// 3. IR -> x86-64 Code Generator
// ============================================================================

#[derive(Clone, Copy)]
struct VarSlot {
    val_slot: usize,
    /// Dedicated presence flag slot (1 = Some, 0 = None) for `OptRaw`.
    present_slot: Option<usize>,
    /// Dedicated byte-length slot for 2-slot `Slice` `(ptr, len)` bindings.
    len_slot: Option<usize>,
}

#[derive(Default)]
struct Scope {
    vars: BTreeMap<String, VarSlot>,
}

#[derive(Default)]
struct LeafLoopInfo {
    has_break: bool,
    var_counts: BTreeMap<String, usize>,
    written_vars: BTreeSet<String>,
    write_counts: BTreeMap<String, usize>,
    assigned_vars: Vec<String>,
    f64_var_counts: BTreeMap<String, usize>,
    f64_written_vars: BTreeSet<String>,
    f64_assigned_vars: Vec<String>,
    f64_const_counts: BTreeMap<u64, usize>,
}

impl LeafLoopInfo {
    fn read(&mut self, name: &str) {
        *self.var_counts.entry(name.to_string()).or_insert(0) += 1;
    }

    fn write(&mut self, name: &str) {
        *self.var_counts.entry(name.to_string()).or_insert(0) += 1;
        *self.write_counts.entry(name.to_string()).or_insert(0) += 1;
        if self.written_vars.insert(name.to_string()) {
            self.assigned_vars.push(name.to_string());
        }
    }

    fn read_f64(&mut self, name: &str) {
        *self.f64_var_counts.entry(name.to_string()).or_insert(0) += 1;
    }

    fn write_f64(&mut self, name: &str) {
        *self.f64_var_counts.entry(name.to_string()).or_insert(0) += 1;
        if self.f64_written_vars.insert(name.to_string()) {
            self.f64_assigned_vars.push(name.to_string());
        }
    }
}

fn expr_is_f64(expr: &IrExpr) -> bool {
    matches!(expr, IrExpr::Float(_))
        || matches!(expr, IrExpr::Var { ty: ValueType::F64, .. })
        || matches!(expr, IrExpr::BinOp { ty: ValueType::F64, .. })
}

fn collect_expr_vars(expr: &IrExpr, info: &mut LeafLoopInfo) -> bool {
    match expr {
        IrExpr::Int(_) | IrExpr::Str(_) => true,
        IrExpr::Float(bits) => {
            if *bits != 0 {
                *info.f64_const_counts.entry(*bits).or_insert(0) += 1;
            }
            true
        }
        IrExpr::Var { name, ty } => {
            if *ty == ValueType::F64 {
                info.read_f64(name);
            } else {
                info.read(name);
            }
            true
        }
        IrExpr::BinOp { lhs, rhs, .. } => {
            collect_expr_vars(lhs, info) && collect_expr_vars(rhs, info)
        }
        IrExpr::BuiltinDiff { lhs, rhs } => {
            collect_expr_vars(lhs, info) && collect_expr_vars(rhs, info)
        }
        IrExpr::UserCallExpr { .. } => false,
    }
}

fn analyze_leaf_loop(stmts: &[IrStmt], info: &mut LeafLoopInfo) -> bool {
    for s in stmts {
        match s {
            IrStmt::SetVal { val, out, .. } => {
                if !collect_expr_vars(val, info) {
                    return false;
                }
                info.write(out);
            }
            IrStmt::AssignBinOp { target, rhs, .. }
            | IrStmt::AddU32 { target, rhs } => {
                info.read(target);
                if !collect_expr_vars(rhs, info) {
                    return false;
                }
                info.write(target);
            }
            IrStmt::RolU32 { target, shift } => {
                info.read(target);
                if !collect_expr_vars(shift, info) {
                    return false;
                }
                info.write(target);
            }
            IrStmt::SetF64 { val, out, .. } => {
                if !collect_expr_vars(val, info) {
                    return false;
                }
                info.write_f64(out);
            }
            IrStmt::AssignF64BinOp { target, rhs, .. } => {
                info.read_f64(target);
                if !collect_expr_vars(rhs, info) {
                    return false;
                }
                info.write_f64(target);
            }
            IrStmt::SqrtF64 { src, out } => {
                if !collect_expr_vars(src, info) {
                    return false;
                }
                info.write_f64(out);
            }
            IrStmt::NegF64 { target } => {
                info.read_f64(target);
                info.write_f64(target);
            }
            IrStmt::U64ToF64 { src, out } => {
                if !collect_expr_vars(src, info) {
                    return false;
                }
                info.write_f64(out);
            }
            IrStmt::F64ToU64 { src, out } => {
                if !collect_expr_vars(src, info) {
                    return false;
                }
                info.write(out);
            }
            IrStmt::LoadF64 { addr, out, .. } => {
                if !collect_expr_vars(addr, info) {
                    return false;
                }
                info.write_f64(out);
            }
            IrStmt::StoreF64 { addr, val, .. } => {
                if !collect_expr_vars(addr, info) || !collect_expr_vars(val, info) {
                    return false;
                }
            }
            IrStmt::Diff { lhs, rhs, out, .. } => {
                if !collect_expr_vars(lhs, info) || !collect_expr_vars(rhs, info) {
                    return false;
                }
                info.write(out);
            }
            IrStmt::XorState { target, mask } => {
                info.read(target);
                if !collect_expr_vars(mask, info) {
                    return false;
                }
                info.write(target);
            }
            IrStmt::CuoFlip { target } => {
                info.read(target);
                info.write(target);
            }
            IrStmt::LoadMem { addr, out, .. } => {
                if !collect_expr_vars(addr, info) {
                    return false;
                }
                info.write(out);
            }
            IrStmt::StoreMem { addr, val, .. } => {
                if !collect_expr_vars(addr, info) || !collect_expr_vars(val, info) {
                    return false;
                }
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                if !collect_expr_vars(cond, info)
                    || !analyze_leaf_loop(then_body, info)
                    || !analyze_leaf_loop(else_body, info)
                {
                    return false;
                }
            }
            IrStmt::IfNo {
                target,
                then_body,
                else_body,
            } => {
                info.read(target);
                if !analyze_leaf_loop(then_body, info) || !analyze_leaf_loop(else_body, info) {
                    return false;
                }
            }
            IrStmt::Break => {
                info.has_break = true;
            }
            _ => return false,
        }
    }
    true
}

fn stmts_contain_break(stmts: &[IrStmt]) -> bool {
    for s in stmts {
        match s {
            IrStmt::Break => return true,
            IrStmt::If {
                then_body,
                else_body,
                ..
            }
            | IrStmt::IfNo {
                then_body,
                else_body,
                ..
            } if stmts_contain_break(then_body) || stmts_contain_break(else_body) => {
                return true;
            }
            _ => {}
        }
    }
    false
}

fn match_inc_by_one(stmt: &IrStmt) -> Option<&str> {
    match stmt {
        IrStmt::AssignBinOp {
            op: BinOp::Add,
            target,
            rhs: IrExpr::Int(1),
        } => Some(target.as_str()),
        IrStmt::SetVal { out, val, .. } => {
            if let IrExpr::BinOp {
                op: BinOp::Add,
                lhs,
                rhs,
                ..
            } = val
            {
                if let (IrExpr::Var { name, .. }, IrExpr::Int(1)) = (lhs.as_ref(), rhs.as_ref()) {
                    if name == out {
                        return Some(out.as_str());
                    }
                }
            }
            None
        }
        _ => None,
    }
}

fn mem_width_bytes(w: MemWidth) -> u8 {
    match w {
        MemWidth::U8 => 1,
        MemWidth::U32 => 4,
        MemWidth::U64 => 8,
    }
}

struct X64Codegen {
    next_slot: usize,
    label_seq: usize,
    loop_ends: Vec<String>,
    /// Active scalar U64 slot -> physical GPR mapping inside a hot leaf loop.
    reg_map: BTreeMap<usize, u8>,
    /// Active scalar F64 slot -> physical XMM register (`xmm4..xmm11`) mapping inside a hot leaf loop.
    xmm_map: BTreeMap<usize, u8>,
    /// Active loop-invariant F64 constant bits -> physical XMM register (`xmm12..xmm15`).
    xmm_const_map: BTreeMap<u64, u8>,
    asm: X64Emitter,
}

impl X64Codegen {
    fn new() -> Self {
        Self {
            next_slot: 0,
            label_seq: 0,
            loop_ends: Vec::new(),
            reg_map: BTreeMap::new(),
            xmm_map: BTreeMap::new(),
            xmm_const_map: BTreeMap::new(),
            asm: X64Emitter::new(),
        }
    }

    fn load_var(&mut self, dst: u8, slot: usize) {
        if let Some(&reg) = self.reg_map.get(&slot) {
            if dst != reg {
                self.asm.mov_r64_r64(dst, reg);
            }
        } else if let Some(&xmm) = self.xmm_map.get(&slot) {
            self.asm.movq_r64_xmm(dst, xmm);
        } else {
            self.asm.load_slot(dst, slot);
        }
    }

    fn store_var(&mut self, slot: usize, src: u8) {
        if let Some(&reg) = self.reg_map.get(&slot) {
            if reg != src {
                self.asm.mov_r64_r64(reg, src);
            }
        } else if let Some(&xmm) = self.xmm_map.get(&slot) {
            self.asm.movq_xmm_r64(xmm, src);
        } else {
            self.asm.store_slot(slot, src);
        }
    }

    /// Evaluates an `F64` expression into an XMM register using `dst` (in `0..=3`) as scratch.
    /// Returns the XMM register holding the result (either a cached `xmm4..xmm11` for a cached
    /// variable, a hoisted `xmm12..xmm15` for a constant, or `dst`).
    /// Preserves I-5 fail-closed finiteness (`__trap_math` = exit 101): `NaN`/`±Inf` are 100%
    /// absorbing under IEEE-754 `+`, `-`, `*`, so intermediate checks are only needed for `/`
    /// (and `emit_f64_finite_check_xmm` runs at the expression root when `check_root` is true).
    fn emit_f64_expr_xmm(
        &mut self,
        scope: &Scope,
        expr: &IrExpr,
        dst: u8,
        check_root: bool,
    ) -> Result<u8, CompileError> {
        match expr {
            IrExpr::Float(bits) => {
                if let Some(&cxmm) = self.xmm_const_map.get(bits) {
                    return Ok(cxmm);
                }
                if *bits == 0 {
                    // xorpd dst, dst — 0-cycle zero
                    self.asm.sse2_rr(0x66, 0x57, dst, dst);
                } else {
                    self.asm.mov_r64_imm64(RAX, *bits);
                    self.asm.movq_xmm_r64(dst, RAX);
                }
                Ok(dst)
            }
            IrExpr::Var { name, .. } => {
                let vs = scope.vars.get(name).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: name.clone(),
                })?;
                if let Some(&xmm) = self.xmm_map.get(&vs.val_slot) {
                    Ok(xmm)
                } else {
                    self.asm.movsd_xmm_slot(dst, vs.val_slot);
                    Ok(dst)
                }
            }
            IrExpr::BinOp {
                op: op @ (BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div),
                lhs,
                rhs,
                ..
            } => {
                let is_div = matches!(op, BinOp::Div);
                let lr = self.emit_f64_expr_xmm(scope, lhs, dst, is_div)?;
                if lr != dst {
                    self.asm.movsd_xmm_xmm(dst, lr);
                }
                let rr = if dst < 3 {
                    self.emit_f64_expr_xmm(scope, rhs, dst + 1, is_div)?
                } else {
                    // Spill `dst` (`xmm3`) onto the stack so nested RHS can reuse `xmm0..xmm2`.
                    self.asm.emit(&[0x48, 0x83, 0xEC, 0x08]); // sub rsp, 8
                    self.asm.movsd_mem_rsp_xmm(dst);
                    let r = self.emit_f64_expr_xmm(scope, rhs, 0, is_div)?;
                    self.asm.movsd_xmm_xmm(1, r);
                    self.asm.movsd_xmm_mem_rsp(dst);
                    self.asm.emit(&[0x48, 0x83, 0xC4, 0x08]); // add rsp, 8
                    1
                };
                match op {
                    BinOp::Add => self.asm.addsd_xmm_xmm(dst, rr),
                    BinOp::Sub => self.asm.subsd_xmm_xmm(dst, rr),
                    BinOp::Mul => self.asm.mulsd_xmm_xmm(dst, rr),
                    BinOp::Div => self.asm.divsd_xmm_xmm(dst, rr),
                    _ => unreachable!(),
                }
                if check_root || is_div {
                    self.asm.emit_f64_finite_check_xmm(dst);
                }
                Ok(dst)
            }
            _ => {
                self.emit_expr(scope, expr)?;
                self.asm.emit_f64_finite_check_rax();
                self.asm.movq_xmm_r64(dst, RAX);
                Ok(dst)
            }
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

    fn get_or_alloc_var(&mut self, scope: &mut Scope, name: &str, ty: ValueType) -> Result<VarSlot, CompileError> {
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

    /// Evaluates `expr` leaving the result in `RAX`. Preserves `RBX`, `R12`, `R13`, `R14`.
    fn emit_cstr_check_in_arena(&mut self) {
        // Expects ptr in RAX. Preserves RAX. Clobbers RCX, RDX.
        // Verifies ARENA_BASE <= ptr < r13 and a NUL terminator exists before r13.
        let loop_lbl = self.fresh_label("cstr_scan");
        let ok_lbl = self.fresh_label("cstr_ok");
        self.asm.mov_r64_imm64(RDX, ARENA_BASE);
        self.asm.cmp_r64_r64(RAX, RDX);
        self.asm.jcc(CC_JC, "__trap_oob");
        self.asm.cmp_r64_r64(RAX, R13);
        self.asm.jcc(CC_JAE, "__trap_oob");
        self.asm.mov_r64_r64(RCX, RAX);
        self.asm.label(&loop_lbl);
        self.asm.cmp_r64_r64(RCX, R13);
        self.asm.jcc(CC_JAE, "__trap_oob");
        self.asm.emit(&[0x80, 0x39, 0x00]); // cmp byte ptr [rcx], 0
        self.asm.jcc(CC_JE, &ok_lbl);
        self.asm.emit(&[0x48, 0xFF, 0xC1]); // inc rcx
        self.asm.jmp(loop_lbl);
        self.asm.label(ok_lbl);
    }

    fn emit_expr(&mut self, scope: &Scope, expr: &IrExpr) -> Result<(), CompileError> {
        match expr {
            IrExpr::Int(n) => {
                self.asm.mov_r64_imm64(RAX, *n);
                Ok(())
            }
            IrExpr::Float(bits) => {
                self.asm.mov_r64_imm64(RAX, *bits);
                Ok(())
            }
            IrExpr::Str(_) => Err(CompileError::UnsupportedInBackend {
                line: 0,
                backend: "emit-x64",
                feature: "string literal in numeric expression".into(),
            }),
            IrExpr::Var { name, .. } => {
                let vs = scope.vars.get(name).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: name.clone(),
                })?;
                self.load_var(RAX, vs.val_slot);
                Ok(())
            }
            IrExpr::BinOp { op, lhs, rhs, .. } => {
                let lhs_is_f64 = matches!(lhs.as_ref(), IrExpr::Float(_))
                    || matches!(lhs.as_ref(), IrExpr::Var { ty: ValueType::F64, .. })
                    || matches!(lhs.as_ref(), IrExpr::BinOp { ty: ValueType::F64, .. });
                if lhs_is_f64 {
                    self.emit_expr(scope, lhs)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, rhs)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.pop_r64(RAX);
                    match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => {
                            self.asm.emit_f64_binop_arith(*op);
                        }
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            self.asm.emit_f64_cmp(*op);
                        }
                        _ => unreachable!(),
                    }
                    return Ok(());
                }
                self.emit_expr(scope, lhs)?;
                match (*op, rhs.as_ref()) {
                    (BinOp::Div, IrExpr::Int(d)) => {
                        self.asm.emit_div_rem_const(false, *d);
                    }
                    (BinOp::Rem, IrExpr::Int(d)) => {
                        self.asm.emit_div_rem_const(true, *d);
                    }
                    (BinOp::Mul, IrExpr::Int(imm)) => {
                        self.asm.emit_mul_const_checked(*imm);
                    }
                    (BinOp::Add, IrExpr::Int(imm)) => {
                        self.asm.add_rax_imm_checked(*imm);
                    }
                    (BinOp::Sub, IrExpr::Int(imm)) => {
                        self.asm.sub_rax_imm_checked(*imm);
                    }
                    (BinOp::BitAnd, IrExpr::Int(imm)) => {
                        self.asm.and_rax_imm(*imm);
                    }
                    (BinOp::BitOr, IrExpr::Int(imm)) => {
                        self.asm.or_rax_imm(*imm);
                    }
                    (BinOp::BitXor, IrExpr::Int(imm)) => {
                        self.asm.xor_rax_imm(*imm);
                    }
                    (BinOp::Shl, IrExpr::Int(imm)) => {
                        if *imm >= 64 {
                            self.asm.jmp("__trap_math");
                        } else {
                            self.asm.shl_r64_imm8(RAX, *imm as u8);
                        }
                    }
                    (BinOp::Shr, IrExpr::Int(imm)) => {
                        if *imm >= 64 {
                            self.asm.jmp("__trap_math");
                        } else {
                            self.asm.shr_r64_imm8(RAX, *imm as u8);
                        }
                    }
                    (
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge,
                        IrExpr::Int(imm),
                    ) => {
                        self.asm.cmp_rax_imm(*imm);
                        let cc = match op {
                            BinOp::Eq => 0x94,
                            BinOp::Ne => 0x95,
                            BinOp::Lt => 0x92,
                            BinOp::Le => 0x96,
                            BinOp::Gt => 0x97,
                            BinOp::Ge => 0x93,
                            _ => unreachable!(),
                        };
                        self.asm.setcc_rax(cc);
                    }
                    (_, IrExpr::Int(imm)) => {
                        self.asm.mov_r64_imm64(RCX, *imm);
                        self.emit_binop(*op);
                    }
                    (_, IrExpr::Var { name, .. }) => {
                        let vs = scope.vars.get(name).ok_or_else(|| CompileError::UndefinedIdent {
                            line: 0,
                            name: name.clone(),
                        })?;
                        if let Some(&r) = self.reg_map.get(&vs.val_slot) {
                            match op {
                                BinOp::Add => {
                                    self.asm.add_r64_r64(RAX, r);
                                    self.asm.jcc(CC_JC, "__trap_math");
                                }
                                BinOp::Sub => {
                                    self.asm.sub_r64_r64(RAX, r);
                                    self.asm.jcc(CC_JC, "__trap_math");
                                }
                                BinOp::BitAnd => self.asm.and_r64_r64(RAX, r),
                                BinOp::BitOr => self.asm.or_r64_r64(RAX, r),
                                BinOp::BitXor => self.asm.xor_r64_r64(RAX, r),
                                _ => {
                                    self.asm.mov_r64_r64(RCX, r);
                                    self.emit_binop(*op);
                                }
                            }
                        } else {
                            self.asm.load_slot(RCX, vs.val_slot);
                            self.emit_binop(*op);
                        }
                    }
                    _ => {
                        self.asm.push_r64(RAX);
                        self.emit_expr(scope, rhs)?;
                        self.asm.mov_r64_r64(RCX, RAX);
                        self.asm.pop_r64(RAX);
                        self.emit_binop(*op);
                    }
                }
                Ok(())
            }
            IrExpr::BuiltinDiff { lhs, rhs } => {
                self.emit_expr(scope, lhs)?;
                match rhs.as_ref() {
                    IrExpr::Int(imm) => self.asm.sub_rax_imm_checked(*imm),
                    IrExpr::Var { name, .. } => {
                        let vs = scope.vars.get(name).ok_or_else(|| CompileError::UndefinedIdent {
                            line: 0,
                            name: name.clone(),
                        })?;
                        self.load_var(RCX, vs.val_slot);
                        self.emit_binop(BinOp::Sub);
                    }
                    _ => {
                        self.asm.push_r64(RAX);
                        self.emit_expr(scope, rhs)?;
                        self.asm.mov_r64_r64(RCX, RAX);
                        self.asm.pop_r64(RAX);
                        self.emit_binop(BinOp::Sub);
                    }
                }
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
                    self.asm.push_r64(RAX);
                }
                if let Some(b) = in2_arg {
                    self.emit_expr(scope, b)?;
                    self.asm.mov_r64_r64(R8, RAX);
                }
                if in_arg.is_some() {
                    self.asm.pop_r64(RDI);
                }
                let mut_slot = if let Some(m) = mut_arg {
                    let vs = scope.vars.get(m).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: m.clone(),
                    })?;
                    self.asm.load_slot(RSI, vs.val_slot);
                    Some(vs.val_slot)
                } else {
                    None
                };
                self.asm.call(format!("__fn_{verb}"));
                if let Some(s) = mut_slot {
                    self.asm.store_slot(s, RDX);
                }
                Ok(())
            }
        }
    }

    fn emit_binop(&mut self, op: BinOp) {
        // Inputs: lhs in RAX, rhs in RCX. Result in RAX.
        match op {
            BinOp::Add => {
                self.asm.add_r64_r64(RAX, RCX);
                self.asm.jcc(CC_JC, "__trap_math");
            }
            BinOp::Sub => {
                self.asm.sub_r64_r64(RAX, RCX);
                self.asm.jcc(CC_JC, "__trap_math");
            }
            BinOp::Mul => {
                self.asm.mul_rcx_checked();
            }
            BinOp::Div => {
                self.asm.div_rcx_checked();
            }
            BinOp::Rem => {
                self.asm.div_rcx_checked();
                self.asm.mov_r64_r64(RAX, RDX);
            }
            BinOp::BitAnd => self.asm.and_r64_r64(RAX, RCX),
            BinOp::BitOr => self.asm.or_r64_r64(RAX, RCX),
            BinOp::BitXor => self.asm.xor_r64_r64(RAX, RCX),
            BinOp::Shl => {
                self.asm.cmp_r64_imm(RCX, 64);
                self.asm.jcc(CC_JAE, "__trap_math");
                self.asm.emit(&[0x48, 0xD3, 0xE0]); // shl rax, cl
            }
            BinOp::Shr => {
                self.asm.cmp_r64_imm(RCX, 64);
                self.asm.jcc(CC_JAE, "__trap_math");
                self.asm.emit(&[0x48, 0xD3, 0xE8]); // shr rax, cl
            }
            BinOp::Eq => {
                self.asm.cmp_r64_r64(RAX, RCX);
                self.asm.setcc_rax(0x94);
            }
            BinOp::Ne => {
                self.asm.cmp_r64_r64(RAX, RCX);
                self.asm.setcc_rax(0x95);
            }
            BinOp::Lt => {
                self.asm.cmp_r64_r64(RAX, RCX);
                self.asm.setcc_rax(0x92);
            }
            BinOp::Le => {
                self.asm.cmp_r64_r64(RAX, RCX);
                self.asm.setcc_rax(0x96);
            }
            BinOp::Gt => {
                self.asm.cmp_r64_r64(RAX, RCX);
                self.asm.setcc_rax(0x97);
            }
            BinOp::Ge => {
                self.asm.cmp_r64_r64(RAX, RCX);
                self.asm.setcc_rax(0x93);
            }
            BinOp::And => {
                let done_false = self.fresh_label("and_false");
                let done_end = self.fresh_label("and_end");
                self.asm.test_r64_r64(RAX, RAX);
                self.asm.jcc(CC_JE, &done_false);
                self.asm.test_r64_r64(RCX, RCX);
                self.asm.jcc(CC_JE, &done_false);
                self.asm.mov_r64_imm64(RAX, 1);
                self.asm.jmp(&done_end);
                self.asm.label(done_false);
                self.asm.xor_r64_r64(RAX, RAX);
                self.asm.label(done_end);
            }
            BinOp::Or => {
                let done_true = self.fresh_label("or_true");
                let done_end = self.fresh_label("or_end");
                self.asm.test_r64_r64(RAX, RAX);
                self.asm.jcc(CC_JNE, &done_true);
                self.asm.test_r64_r64(RCX, RCX);
                self.asm.jcc(CC_JNE, &done_true);
                self.asm.xor_r64_r64(RAX, RAX);
                self.asm.jmp(&done_end);
                self.asm.label(done_true);
                self.asm.mov_r64_imm64(RAX, 1);
                self.asm.label(done_end);
            }
        }
    }

    fn emit_stmts(&mut self, scope: &mut Scope, stmts: &[IrStmt]) -> Result<(), CompileError> {
        for s in stmts {
            self.emit_stmt(scope, s, None, false)?;
        }
        Ok(())
    }

    fn emit_leaf_loop(
        &mut self,
        scope: &mut Scope,
        count: &IrExpr,
        body: &[IrStmt],
        info: LeafLoopInfo,
    ) -> Result<(), CompileError> {
        // Pre-allocate slots for any variables first written inside the leaf loop.
        for name in &info.assigned_vars {
            if !scope.vars.contains_key(name) {
                let _ = self.get_or_alloc_var(scope, name, ValueType::U64)?;
            }
        }
        for name in &info.f64_assigned_vars {
            if !scope.vars.contains_key(name) {
                let _ = self.get_or_alloc_var(scope, name, ValueType::F64)?;
            }
        }

        // Identify unconditional monotonic index increment `add-val !idx of 1` (written exactly once).
        let mut inc_candidates: Vec<(usize, String)> = Vec::new();
        for (i, s) in body.iter().enumerate() {
            if let Some(name) = match_inc_by_one(s) {
                if info.write_counts.get(name).copied().unwrap_or(0) == 1 {
                    if let Some(vs) = scope.vars.get(name) {
                        if vs.present_slot.is_none() {
                            inc_candidates.push((i, name.to_string()));
                        }
                    }
                }
            }
        }

        // Match unconditional top-level `load-u{8,32,64} in arena of (base + idx) to out`
        // strictly before the index increment, ONLY when `!info.has_break` (so all `count`
        // iterations are guaranteed to execute — e.g. NUL-terminated `str-eq` breaks early!).
        let mut hoisted_loads: BTreeMap<usize, (String, String, MemWidth)> = BTreeMap::new();
        let mut hoisted_checks: BTreeMap<(String, String), u8> = BTreeMap::new();
        let mut hoisted_inc_indices: BTreeSet<usize> = BTreeSet::new();
        let mut safe_prefix = !info.has_break;
        for (i, s) in body.iter().enumerate() {
            if !safe_prefix {
                break;
            }
            match s {
                IrStmt::Break => {
                    safe_prefix = false;
                }
                IrStmt::If {
                    then_body,
                    else_body,
                    ..
                }
                | IrStmt::IfNo {
                    then_body,
                    else_body,
                    ..
                } => {
                    if stmts_contain_break(then_body) || stmts_contain_break(else_body) {
                        safe_prefix = false;
                    }
                }
                IrStmt::LoadMem {
                    width,
                    addr:
                        IrExpr::BinOp {
                            op: BinOp::Add,
                            lhs,
                            rhs,
                            ..
                        },
                    ..
                } => {
                    if let (IrExpr::Var { name: a, .. }, IrExpr::Var { name: b, .. }) =
                        (lhs.as_ref(), rhs.as_ref())
                    {
                        let pair = if let Some((inc_i, _)) = inc_candidates
                            .iter()
                            .find(|(inc_i, n)| *inc_i > i && n == b)
                        {
                            if !info.written_vars.contains(a)
                                && scope
                                    .vars
                                    .get(a)
                                    .is_some_and(|vs| vs.present_slot.is_none())
                            {
                                Some((a.clone(), b.clone(), *inc_i))
                            } else {
                                None
                            }
                        } else if let Some((inc_i, _)) = inc_candidates
                            .iter()
                            .find(|(inc_i, n)| *inc_i > i && n == a)
                        {
                            if !info.written_vars.contains(b)
                                && scope
                                    .vars
                                    .get(b)
                                    .is_some_and(|vs| vs.present_slot.is_none())
                            {
                                Some((b.clone(), a.clone(), *inc_i))
                            } else {
                                None
                            }
                        } else {
                            None
                        };
                        if let Some((base_name, idx_name, inc_i)) = pair {
                            let w = mem_width_bytes(*width);
                            let entry = hoisted_checks
                                .entry((base_name.clone(), idx_name.clone()))
                                .or_insert(w);
                            if w > *entry {
                                *entry = w;
                            }
                            hoisted_loads.insert(i, (base_name, idx_name, *width));
                            hoisted_inc_indices.insert(inc_i);
                        }
                    }
                }
                _ => {}
            }
        }

        // Rank scalar U64 slots referenced inside the loop body (prioritizing hoisted base/idx).
        let mut ranked: Vec<(usize, usize, String)> = Vec::new();
        for (name, &cnt) in &info.var_counts {
            if let Some(vs) = scope.vars.get(name) {
                if vs.present_slot.is_none() {
                    let boost = if hoisted_checks
                        .keys()
                        .any(|(b, ix)| b == name || ix == name)
                    {
                        1_000_000
                    } else {
                        0
                    };
                    ranked.push((cnt + boost, vs.val_slot, name.clone()));
                }
            }
        }
        ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut assigned: Vec<(usize, u8, bool)> = Vec::new();
        let mut new_reg_map: BTreeMap<usize, u8> = BTreeMap::new();
        for ((_, slot, name), &reg) in ranked.iter().zip(LOOP_CACHE_REGS.iter()) {
            let dirty = info.written_vars.contains(name);
            new_reg_map.insert(*slot, reg);
            assigned.push((*slot, reg, dirty));
        }

        // Rank scalar F64 slots referenced inside the loop body for `xmm4..xmm11`.
        let mut f64_ranked: Vec<(usize, usize, String)> = Vec::new();
        for (name, &cnt) in &info.f64_var_counts {
            if let Some(vs) = scope.vars.get(name) {
                if vs.present_slot.is_none() && !new_reg_map.contains_key(&vs.val_slot) {
                    f64_ranked.push((cnt, vs.val_slot, name.clone()));
                }
            }
        }
        f64_ranked.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));

        let mut f64_assigned: Vec<(usize, u8, bool)> = Vec::new();
        let mut new_xmm_map: BTreeMap<usize, u8> = BTreeMap::new();
        for ((_, slot, name), &xmm) in f64_ranked.iter().zip(LOOP_XMM_REGS.iter()) {
            let dirty = info.f64_written_vars.contains(name);
            new_xmm_map.insert(*slot, xmm);
            f64_assigned.push((*slot, xmm, dirty));
        }

        // Hoist up to 4 most-used non-zero F64 constants into `xmm12..xmm15`.
        let mut f64_consts: Vec<(usize, u64)> = info
            .f64_const_counts
            .iter()
            .map(|(&bits, &cnt)| (cnt, bits))
            .collect();
        f64_consts.sort_by(|a, b| b.0.cmp(&a.0).then_with(|| a.1.cmp(&b.1)));
        let mut new_xmm_const_map: BTreeMap<u64, u8> = BTreeMap::new();
        let mut const_assigned: Vec<(u64, u8)> = Vec::new();
        for ((_, bits), &xmm) in f64_consts.iter().zip(LOOP_XMM_CONST_REGS.iter()) {
            new_xmm_const_map.insert(*bits, xmm);
            const_assigned.push((*bits, xmm));
        }

        let head = self.fresh_label("loop_head");
        let end = self.fresh_label("loop_end");
        let skip = self.fresh_label("loop_skip");

        // Evaluate iteration count into dedicated counter register (r15).
        self.emit_expr(scope, count)?;
        self.asm.mov_r64_r64(LOOP_CTR_REG, RAX);
        self.asm.test_r64_r64(LOOP_CTR_REG, LOOP_CTR_REG);
        self.asm.jcc(CC_JE, &skip);

        // Hoist fuel check & deduction once before loop when there is no `break`.
        if !info.has_break {
            self.asm.cmp_r64_r64(R12, LOOP_CTR_REG);
            self.asm.jcc(CC_JC, "__trap_fuel");
            self.asm.sub_r64_r64(R12, LOOP_CTR_REG);
        }

        // Load cached scalar slots from .bss into their loop registers.
        for &(slot, reg, _) in &assigned {
            self.asm.load_slot(reg, slot);
        }
        for &(slot, xmm, _) in &f64_assigned {
            self.asm.movsd_xmm_slot(xmm, slot);
        }
        for &(bits, xmm) in &const_assigned {
            self.asm.mov_r64_imm64(RAX, bits);
            self.asm.movq_xmm_r64(xmm, RAX);
        }

        let prev_reg_map = std::mem::replace(&mut self.reg_map, new_reg_map);
        let prev_xmm_map = std::mem::replace(&mut self.xmm_map, new_xmm_map);
        let prev_xmm_const_map = std::mem::replace(&mut self.xmm_const_map, new_xmm_const_map);

        // Hoist proven arena bounds checks once before loop (trap 104 on violation).
        // Checks: base + idx_0 >= ARENA_BASE && base + idx_0 + count + (W - 1) <= r13 (no wrap).
        for ((base_name, idx_name), width) in &hoisted_checks {
            let b_slot = scope.vars[base_name].val_slot;
            let i_slot = scope.vars[idx_name].val_slot;
            self.load_var(RAX, b_slot);
            self.load_var(RCX, i_slot);
            self.asm.add_r64_r64(RAX, RCX);
            self.asm.jcc(CC_JC, "__trap_oob");
            self.asm.mov_r64_imm64(RCX, ARENA_BASE);
            self.asm.cmp_r64_r64(RAX, RCX);
            self.asm.jcc(CC_JC, "__trap_oob");
            self.asm.mov_r64_r64(RDX, RAX);
            self.asm.add_r64_r64(RDX, LOOP_CTR_REG);
            self.asm.jcc(CC_JC, "__trap_oob");
            if *width > 1 {
                self.asm.add_r64_imm8(RDX, *width - 1);
                self.asm.jcc(CC_JC, "__trap_oob");
            }
            self.asm.cmp_r64_r64(RDX, R13);
            self.asm.jcc(CC_JA, "__trap_oob");
        }

        self.asm.label(&head);
        if info.has_break {
            self.asm.test_r64_r64(LOOP_CTR_REG, LOOP_CTR_REG);
            self.asm.jcc(CC_JE, &end);
            self.asm.sub_r64_imm8(R12, 1);
            self.asm.jcc(CC_JC, "__trap_fuel");
            self.asm.sub_r64_imm8(LOOP_CTR_REG, 1);
        }

        self.loop_ends.push(end.clone());
        for (i, s) in body.iter().enumerate() {
            let hl = hoisted_loads
                .get(&i)
                .map(|(b, ix, w)| (b.as_str(), ix.as_str(), *w));
            let is_inc = hoisted_inc_indices.contains(&i);
            self.emit_stmt(scope, s, hl, is_inc)?;
        }
        self.loop_ends.pop();

        if info.has_break {
            self.asm.jmp(&head);
        } else {
            // `count > 0` was verified before entry, so `sub r15, 1; jne head` runs exact count.
            self.asm.sub_r64_imm8(LOOP_CTR_REG, 1);
            self.asm.jcc(CC_JNE, &head);
        }

        self.asm.label(&end);
        self.reg_map = prev_reg_map;
        self.xmm_map = prev_xmm_map;
        self.xmm_const_map = prev_xmm_const_map;
        // Spill all modified cached registers back to .bss (covers both normal exit and `break`).
        for &(slot, reg, dirty) in &assigned {
            if dirty {
                self.asm.store_slot(slot, reg);
            }
        }
        for &(slot, xmm, dirty) in &f64_assigned {
            if dirty {
                self.asm.movsd_slot_xmm(slot, xmm);
            }
        }
        self.asm.label(&skip);
        Ok(())
    }

    fn emit_stmt(
        &mut self,
        scope: &mut Scope,
        s: &IrStmt,
        hoisted_load: Option<(&str, &str, MemWidth)>,
        is_hoisted_inc: bool,
    ) -> Result<(), CompileError> {
        match s {
                IrStmt::SetFuel { amount, .. } => {
                    self.emit_expr(scope, amount)?;
                    self.asm.mov_r64_r64(R12, RAX);
                }
                IrStmt::FuelLeft { out, .. } => {
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, R12);
                }
                IrStmt::SetVal { val, out, .. } => {
                    if is_hoisted_inc {
                        let vs = *scope.vars.get(out).ok_or_else(|| CompileError::UndefinedIdent {
                            line: 0,
                            name: out.clone(),
                        })?;
                        if let Some(&reg) = self.reg_map.get(&vs.val_slot) {
                            self.asm.add_r64_imm8(reg, 1);
                        } else {
                            self.asm.load_slot(RAX, vs.val_slot);
                            self.asm.add_r64_imm8(RAX, 1);
                            self.asm.store_slot(vs.val_slot, RAX);
                        }
                    } else {
                        let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                        if let Some(&dst_reg) = self.reg_map.get(&vs.val_slot) {
                            match val {
                                IrExpr::Int(n) => self.asm.mov_r64_imm64(dst_reg, *n),
                                IrExpr::Var { name, .. } => {
                                    let svs = scope.vars.get(name).ok_or_else(|| {
                                        CompileError::UndefinedIdent {
                                            line: 0,
                                            name: name.clone(),
                                        }
                                    })?;
                                    self.load_var(dst_reg, svs.val_slot);
                                }
                                _ => {
                                    self.emit_expr(scope, val)?;
                                    self.store_var(vs.val_slot, RAX);
                                }
                            }
                        } else {
                            self.emit_expr(scope, val)?;
                            self.asm.store_slot(vs.val_slot, RAX);
                        }
                    }
                }
                IrStmt::SetSome { val, out, .. } => {
                    self.emit_expr(scope, val)?;
                    let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.mov_r64_imm64(RAX, 1);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                }
                IrStmt::SetNone { out, .. } => {
                    let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                }
                IrStmt::AssignBinOp { op, target, rhs } => {
                    let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: target.clone(),
                    })?;
                    if is_hoisted_inc {
                        if let Some(&reg) = self.reg_map.get(&vs.val_slot) {
                            self.asm.add_r64_imm8(reg, 1);
                        } else {
                            self.asm.load_slot(RAX, vs.val_slot);
                            self.asm.add_r64_imm8(RAX, 1);
                            self.asm.store_slot(vs.val_slot, RAX);
                        }
                    } else if let Some(&reg) = self.reg_map.get(&vs.val_slot) {
                        match (*op, rhs) {
                            (BinOp::Add, IrExpr::Int(imm)) => {
                                self.asm.add_r64_imm_checked(reg, *imm);
                            }
                            (BinOp::Sub, IrExpr::Int(imm)) => {
                                self.asm.sub_r64_imm_checked(reg, *imm);
                            }
                            (BinOp::Div, IrExpr::Int(d)) => {
                                self.asm.mov_r64_r64(RAX, reg);
                                self.asm.emit_div_rem_const(false, *d);
                                self.asm.mov_r64_r64(reg, RAX);
                            }
                            (BinOp::Rem, IrExpr::Int(d)) => {
                                self.asm.mov_r64_r64(RAX, reg);
                                self.asm.emit_div_rem_const(true, *d);
                                self.asm.mov_r64_r64(reg, RAX);
                            }
                            (BinOp::Mul, IrExpr::Int(imm)) => {
                                self.asm.mov_r64_r64(RAX, reg);
                                self.asm.emit_mul_const_checked(*imm);
                                self.asm.mov_r64_r64(reg, RAX);
                            }
                            (_, IrExpr::Int(imm)) => {
                                self.asm.mov_r64_r64(RAX, reg);
                                self.asm.mov_r64_imm64(RCX, *imm);
                                self.emit_binop(*op);
                                self.asm.mov_r64_r64(reg, RAX);
                            }
                            (_, IrExpr::Var { name, .. }) => {
                                let rvs = *scope.vars.get(name).ok_or_else(|| {
                                    CompileError::UndefinedIdent {
                                        line: 0,
                                        name: name.clone(),
                                    }
                                })?;
                                self.asm.mov_r64_r64(RAX, reg);
                                self.load_var(RCX, rvs.val_slot);
                                self.emit_binop(*op);
                                self.asm.mov_r64_r64(reg, RAX);
                            }
                            _ => {
                                self.emit_expr(scope, rhs)?;
                                self.asm.mov_r64_r64(RCX, RAX);
                                self.asm.mov_r64_r64(RAX, reg);
                                self.emit_binop(*op);
                                self.asm.mov_r64_r64(reg, RAX);
                            }
                        }
                    } else {
                        self.asm.load_slot(RAX, vs.val_slot);
                        match (*op, rhs) {
                            (BinOp::Div, IrExpr::Int(d)) => self.asm.emit_div_rem_const(false, *d),
                            (BinOp::Rem, IrExpr::Int(d)) => self.asm.emit_div_rem_const(true, *d),
                            (BinOp::Add, IrExpr::Int(imm)) => self.asm.add_rax_imm_checked(*imm),
                            (BinOp::Sub, IrExpr::Int(imm)) => self.asm.sub_rax_imm_checked(*imm),
                            (BinOp::Mul, IrExpr::Int(imm)) => self.asm.emit_mul_const_checked(*imm),
                            (_, IrExpr::Int(imm)) => {
                                self.asm.mov_r64_imm64(RCX, *imm);
                                self.emit_binop(*op);
                            }
                            (_, IrExpr::Var { name, .. }) => {
                                let rvs = *scope.vars.get(name).ok_or_else(|| {
                                    CompileError::UndefinedIdent {
                                        line: 0,
                                        name: name.clone(),
                                    }
                                })?;
                                self.load_var(RCX, rvs.val_slot);
                                self.emit_binop(*op);
                            }
                            _ => {
                                self.asm.push_r64(RAX);
                                self.emit_expr(scope, rhs)?;
                                self.asm.mov_r64_r64(RCX, RAX);
                                self.asm.pop_r64(RAX);
                                self.emit_binop(*op);
                            }
                        }
                        self.asm.store_slot(vs.val_slot, RAX);
                    }
                }
                IrStmt::RolU32 { target, shift } => {
                    let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: target.clone(),
                    })?;
                    if let Some(&reg) = self.reg_map.get(&vs.val_slot) {
                        match shift {
                            IrExpr::Int(k) => {
                                self.asm.rol_r32_imm8(reg, *k as u8);
                            }
                            _ => {
                                self.emit_expr(scope, shift)?;
                                self.asm.mov_r64_r64(RCX, RAX);
                                self.asm.rol_r32_cl(reg);
                            }
                        }
                    } else {
                        match shift {
                            IrExpr::Int(k) => {
                                self.asm.load_slot(RAX, vs.val_slot);
                                self.asm.rol_r32_imm8(RAX, *k as u8);
                                self.asm.store_slot(vs.val_slot, RAX);
                            }
                            _ => {
                                self.emit_expr(scope, shift)?;
                                self.asm.mov_r64_r64(RCX, RAX);
                                self.asm.load_slot(RAX, vs.val_slot);
                                self.asm.rol_r32_cl(RAX);
                                self.asm.store_slot(vs.val_slot, RAX);
                            }
                        }
                    }
                }
                IrStmt::AddU32 { target, rhs } => {
                    let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: target.clone(),
                    })?;
                    if let Some(&reg) = self.reg_map.get(&vs.val_slot) {
                        match rhs {
                            IrExpr::Int(imm) => {
                                self.asm.add_r32_imm(reg, *imm as u32);
                            }
                            IrExpr::Var { name, .. } => {
                                let rvs = *scope.vars.get(name).ok_or_else(|| {
                                    CompileError::UndefinedIdent {
                                        line: 0,
                                        name: name.clone(),
                                    }
                                })?;
                                if let Some(&rreg) = self.reg_map.get(&rvs.val_slot) {
                                    self.asm.add_r32_r32(reg, rreg);
                                } else {
                                    self.asm.load_slot(RCX, rvs.val_slot);
                                    self.asm.add_r32_r32(reg, RCX);
                                }
                            }
                            _ => {
                                self.emit_expr(scope, rhs)?;
                                self.asm.add_r32_r32(reg, RAX);
                            }
                        }
                    } else {
                        match rhs {
                            IrExpr::Int(imm) => {
                                self.asm.load_slot(RAX, vs.val_slot);
                                self.asm.add_r32_imm(RAX, *imm as u32);
                                self.asm.store_slot(vs.val_slot, RAX);
                            }
                            IrExpr::Var { name, .. } => {
                                let rvs = *scope.vars.get(name).ok_or_else(|| {
                                    CompileError::UndefinedIdent {
                                        line: 0,
                                        name: name.clone(),
                                    }
                                })?;
                                self.asm.load_slot(RAX, vs.val_slot);
                                self.load_var(RCX, rvs.val_slot);
                                self.asm.add_r32_r32(RAX, RCX);
                                self.asm.store_slot(vs.val_slot, RAX);
                            }
                            _ => {
                                self.emit_expr(scope, rhs)?;
                                self.asm.mov_r64_r64(RCX, RAX);
                                self.asm.load_slot(RAX, vs.val_slot);
                                self.asm.add_r32_r32(RAX, RCX);
                                self.asm.store_slot(vs.val_slot, RAX);
                            }
                        }
                    }
                }
                IrStmt::Diff { lhs, rhs, out, .. } => {
                    self.emit_expr(scope, lhs)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, rhs)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.pop_r64(RAX);
                    self.emit_binop(BinOp::Sub);
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.store_var(vs.val_slot, RAX);
                }
                IrStmt::XorState { target, mask } => {
                    let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: target.clone(),
                    })?;
                    self.emit_expr(scope, mask)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.load_var(RAX, vs.val_slot);
                    self.asm.xor_r64_r64(RAX, RCX);
                    self.asm.and_r64_imm8(RAX, 0x3F);
                    self.store_var(vs.val_slot, RAX);
                }
                IrStmt::CuoFlip { target } => {
                    let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: target.clone(),
                    })?;
                    self.load_var(RAX, vs.val_slot);
                    self.asm.xor_r64_imm8(RAX, 0x3F);
                    self.asm.and_r64_imm8(RAX, 0x3F);
                    self.store_var(vs.val_slot, RAX);
                }
                IrStmt::ZongSwap { target } => {
                    let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: target.clone(),
                    })?;
                    self.asm.load_slot(RAX, vs.val_slot);
                    self.asm.call("__rt_zong_rax");
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::KingWenStep { target } => {
                    let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: target.clone(),
                    })?;
                    let done = self.fresh_label("kw_done");
                    self.asm.load_slot(RAX, vs.val_slot);
                    self.asm.and_r64_imm8(RAX, 0x3F);
                    self.asm.mov_r64_r64(R9, RAX);
                    self.asm.call("__rt_zong_rax");
                    self.asm.cmp_r64_r64(RAX, R9);
                    self.asm.jcc(CC_JNE, &done);
                    self.asm.xor_r64_imm8(RAX, 0x3F);
                    self.asm.label(done);
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::AllocSlab { size, out, .. } => {
                    self.emit_expr(scope, size)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.mov_r64_r64(RAX, R13);
                    self.asm.add_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JC, "__trap_arena");
                    self.asm.cmp_r64_r64(RAX, R14);
                    self.asm.jcc(CC_JA, "__trap_arena");
                    if let Some(dst) = out {
                        let vs = self.get_or_alloc_var(scope, dst, ValueType::U64)?;
                        self.asm.store_slot(vs.val_slot, R13);
                    }
                    self.asm.mov_r64_r64(R13, RAX);
                }
                IrStmt::TryAllocSlab { size, out, .. } => {
                    let fail_lbl = self.fresh_label("try_alloc_fail");
                    let done_lbl = self.fresh_label("try_alloc_done");
                    self.emit_expr(scope, size)?;
                    let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.mov_r64_r64(RAX, R13);
                    self.asm.add_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JC, &fail_lbl);
                    self.asm.cmp_r64_r64(RAX, R14);
                    self.asm.jcc(CC_JA, &fail_lbl);
                    self.asm.store_slot(vs.val_slot, R13);
                    self.asm.mov_r64_r64(R13, RAX);
                    self.asm.mov_r64_imm64(RAX, 1);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.jmp(&done_lbl);
                    self.asm.label(fail_lbl);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.label(done_lbl);
                }
                IrStmt::AllocStruct { size, out, .. } => {
                    self.asm.mov_r64_imm64(RCX, *size as u64);
                    self.asm.mov_r64_r64(RAX, R13);
                    self.asm.add_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JC, "__trap_arena");
                    self.asm.cmp_r64_r64(RAX, R14);
                    self.asm.jcc(CC_JA, "__trap_arena");
                    self.asm.mov_r64_r64(RDI, R13);
                    self.asm.mov_r64_r64(R8, RDI);
                    self.asm.mov_r64_r64(R13, RAX);
                    // Zero-initialize allocated struct bytes (`rep stosb`)
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.emit(&[0xFC]);       // cld
                    self.asm.emit(&[0xF3, 0xAA]); // rep stosb
                    let vs = self.get_or_alloc_var(scope, out, ValueType::Ptr)?;
                    self.asm.store_slot(vs.val_slot, R8);
                }
                IrStmt::GetField {
                    ptr,
                    offset,
                    width,
                    out,
                    ..
                } => {
                    let vs_ptr = *scope.vars.get(ptr).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: ptr.clone(),
                    })?;
                    self.asm.load_slot(RAX, vs_ptr.val_slot);
                    if *offset > 0 {
                        self.asm.mov_r64_imm64(RCX, *offset as u64);
                        self.asm.add_r64_r64(RAX, RCX);
                        self.asm.jcc(CC_JC, "__trap_oob");
                    }
                    match width {
                        MemWidth::U8 => {
                            self.asm.emit_arena_bounds_check(1);
                            self.asm.emit(&[0x48, 0x0F, 0xB6, 0x00]); // movzx rax, byte ptr [rax]
                        }
                        MemWidth::U32 => {
                            self.asm.emit_arena_bounds_check(4);
                            self.asm.emit(&[0x8B, 0x00]); // mov eax, dword ptr [rax]
                        }
                        MemWidth::U64 => {
                            self.asm.emit_arena_bounds_check(8);
                            self.asm.emit(&[0x48, 0x8B, 0x00]); // mov rax, qword ptr [rax]
                        }
                    }
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::SetField {
                    ptr,
                    offset,
                    width,
                    val,
                    ..
                } => {
                    let vs_ptr = *scope.vars.get(ptr).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: ptr.clone(),
                    })?;
                    self.emit_expr(scope, val)?;
                    self.asm.mov_r64_r64(R8, RAX);
                    self.asm.load_slot(RAX, vs_ptr.val_slot);
                    if *offset > 0 {
                        self.asm.mov_r64_imm64(RCX, *offset as u64);
                        self.asm.add_r64_r64(RAX, RCX);
                        self.asm.jcc(CC_JC, "__trap_oob");
                    }
                    match width {
                        MemWidth::U8 => {
                            self.asm.emit_arena_bounds_check(1);
                            self.asm.emit(&[0x44, 0x88, 0x00]); // mov byte ptr [rax], r8b
                        }
                        MemWidth::U32 => {
                            self.asm.emit_arena_bounds_check(4);
                            self.asm.emit(&[0x44, 0x89, 0x00]); // mov dword ptr [rax], r8d
                        }
                        MemWidth::U64 => {
                            self.asm.emit_arena_bounds_check(8);
                            self.asm.emit(&[0x4C, 0x89, 0x00]); // mov qword ptr [rax], r8
                        }
                    }
                }
                IrStmt::ArenaUsed { out, .. } => {
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.mov_r64_r64(RAX, R13);
                    self.asm.mov_r64_imm64(RCX, ARENA_BASE);
                    self.asm.sub_r64_r64(RAX, RCX);
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::WipeArena { .. } => {
                    self.asm.mov_r64_imm64(R13, ARENA_BASE);
                }
                IrStmt::LoadMem {
                    width, addr, out, ..
                } => {
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    if let Some((base_name, idx_name, hw)) = hoisted_load {
                        let b_slot = scope.vars[base_name].val_slot;
                        let i_slot = scope.vars[idx_name].val_slot;
                        let b_reg = match self.reg_map.get(&b_slot) {
                            Some(&r) => r,
                            None => {
                                self.asm.load_slot(RCX, b_slot);
                                RCX
                            }
                        };
                        let i_reg = match self.reg_map.get(&i_slot) {
                            Some(&r) => r,
                            None => {
                                self.asm.load_slot(RDX, i_slot);
                                RDX
                            }
                        };
                        let dst_reg = self.reg_map.get(&vs.val_slot).copied().unwrap_or(RAX);
                        self.asm.load_indexed(dst_reg, hw, b_reg, i_reg);
                        if !self.reg_map.contains_key(&vs.val_slot) {
                            self.asm.store_slot(vs.val_slot, RAX);
                        }
                    } else {
                        self.emit_expr(scope, addr)?;
                        match width {
                            MemWidth::U8 => {
                                self.asm.emit_arena_bounds_check(1);
                                self.asm.emit(&[0x48, 0x0F, 0xB6, 0x00]); // movzx rax, byte ptr [rax]
                            }
                            MemWidth::U32 => {
                                self.asm.emit_arena_bounds_check(4);
                                self.asm.emit(&[0x8B, 0x00]); // mov eax, dword ptr [rax] (zero-extends to rax)
                            }
                            MemWidth::U64 => {
                                self.asm.emit_arena_bounds_check(8);
                                self.asm.emit(&[0x48, 0x8B, 0x00]); // mov rax, qword ptr [rax]
                            }
                        }
                        self.store_var(vs.val_slot, RAX);
                    }
                }
                IrStmt::StoreMem {
                    width, addr, val, ..
                } => {
                    self.emit_expr(scope, addr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, val)?;
                    self.asm.mov_r64_r64(R8, RAX);
                    self.asm.pop_r64(RAX);
                    match width {
                        MemWidth::U8 => {
                            self.asm.emit_arena_bounds_check(1);
                            self.asm.emit(&[0x44, 0x88, 0x00]); // mov byte ptr [rax], r8b
                        }
                        MemWidth::U32 => {
                            self.asm.emit_arena_bounds_check(4);
                            self.asm.emit(&[0x44, 0x89, 0x00]); // mov dword ptr [rax], r8d
                        }
                        MemWidth::U64 => {
                            self.asm.emit_arena_bounds_check(8);
                            self.asm.emit(&[0x4C, 0x89, 0x00]); // mov qword ptr [rax], r8
                        }
                    }
                }
                IrStmt::MemCopy { dst, src, len, .. } => {
                    let vs_dst = *scope.vars.get(dst).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: dst.clone(),
                    })?;
                    let forward_lbl = self.fresh_label("memcopy_fwd");
                    let done_lbl = self.fresh_label("memcopy_done");
                    self.asm.load_slot(RAX, vs_dst.val_slot);
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, src)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, len)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.pop_r64(RSI);
                    self.asm.pop_r64(RDI);

                    // Bounds check [src, src + len) and [dst, dst + len)
                    self.asm.mov_r64_r64(RAX, RSI);
                    self.asm.emit_arena_range_check();
                    self.asm.mov_r64_r64(RAX, RDI);
                    self.asm.emit_arena_range_check();

                    self.asm.test_r64_r64(RCX, RCX);
                    self.asm.jcc(CC_JE, &done_lbl);

                    // Overlap-safe copy: if dst > src && dst < src + len, copy backward
                    self.asm.cmp_r64_r64(RDI, RSI);
                    self.asm.jcc(CC_JBE, &forward_lbl);
                    self.asm.mov_r64_r64(RAX, RSI);
                    self.asm.add_r64_r64(RAX, RCX);
                    self.asm.cmp_r64_r64(RDI, RAX);
                    self.asm.jcc(CC_JAE, &forward_lbl);

                    self.asm.add_r64_r64(RSI, RCX);
                    self.asm.emit(&[0x48, 0xFF, 0xCE]); // dec rsi
                    self.asm.add_r64_r64(RDI, RCX);
                    self.asm.emit(&[0x48, 0xFF, 0xCF]); // dec rdi
                    self.asm.emit(&[0xFD]);             // std
                    self.asm.emit(&[0xF3, 0xA4]);       // rep movsb
                    self.asm.emit(&[0xFC]);             // cld
                    self.asm.jmp(&done_lbl);

                    self.asm.label(forward_lbl);
                    self.asm.emit(&[0xFC]);             // cld
                    self.asm.emit(&[0xF3, 0xA4]);       // rep movsb
                    self.asm.label(done_lbl);
                }
                IrStmt::StrCopy { bytes, out, .. } => {
                    let mut zbytes = bytes.clone();
                    zbytes.push(0);
                    let (off, len) = self.asm.add_rodata(&zbytes);
                    self.asm.mov_r64_imm64(RCX, len as u64);
                    self.asm.mov_r64_r64(RAX, R13);
                    self.asm.add_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JC, "__trap_arena");
                    self.asm.cmp_r64_r64(RAX, R14);
                    self.asm.jcc(CC_JA, "__trap_arena");
                    self.asm.mov_r64_r64(RDI, R13);
                    self.asm.mov_r64_r64(R8, RDI);
                    self.asm.mov_r64_r64(R13, RAX);
                    self.asm.mov_r64_rodata(RSI, off);
                    self.asm.emit(&[0xFC]);       // cld
                    self.asm.emit(&[0xF3, 0xA4]); // rep movsb
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, R8);
                }
                IrStmt::ArgCount { out, .. } => {
                    self.asm.load_slot(RAX, INIT_RSP_SLOT);
                    self.asm.emit(&[0x48, 0x8B, 0x00]); // mov rax, qword ptr [rax]
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::ArgLen { idx, out, .. } => {
                    let scan_lbl = self.fresh_label("arglen_scan");
                    let done_lbl = self.fresh_label("arglen_done");
                    self.emit_expr(scope, idx)?;
                    self.asm.load_slot(RSI, INIT_RSP_SLOT);
                    self.asm.emit(&[0x48, 0x8B, 0x0E]); // mov rcx, qword ptr [rsi] (argc)
                    self.asm.cmp_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JAE, "__trap_oob");
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0xC6, 0x08]); // mov rsi, [rsi + 8 + rax*8]
                    self.asm.test_r64_r64(RSI, RSI);
                    self.asm.jcc(CC_JE, "__trap_oob");
                    self.asm.xor_r64_r64(RCX, RCX);
                    self.asm.label(&scan_lbl);
                    self.asm.emit(&[0x0F, 0xB6, 0x04, 0x0E]); // movzx eax, byte ptr [rsi + rcx]
                    self.asm.emit(&[0x84, 0xC0]);             // test al, al
                    self.asm.jcc(CC_JE, &done_lbl);
                    self.asm.emit(&[0x48, 0xFF, 0xC1]);       // inc rcx
                    self.asm.jmp(scan_lbl);
                    self.asm.label(done_lbl);
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, RCX);
                }
                IrStmt::ArgCopy { idx, out, .. } => {
                    let scan_lbl = self.fresh_label("argcopy_scan");
                    let done_lbl = self.fresh_label("argcopy_done");
                    self.emit_expr(scope, idx)?;
                    self.asm.load_slot(RSI, INIT_RSP_SLOT);
                    self.asm.emit(&[0x48, 0x8B, 0x0E]); // mov rcx, qword ptr [rsi] (argc)
                    self.asm.cmp_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JAE, "__trap_oob");
                    self.asm.emit(&[0x48, 0x8B, 0x74, 0xC6, 0x08]); // mov rsi, [rsi + 8 + rax*8]
                    self.asm.test_r64_r64(RSI, RSI);
                    self.asm.jcc(CC_JE, "__trap_oob");
                    self.asm.xor_r64_r64(RCX, RCX);
                    self.asm.label(&scan_lbl);
                    self.asm.emit(&[0x0F, 0xB6, 0x04, 0x0E]); // movzx eax, byte ptr [rsi + rcx]
                    self.asm.emit(&[0x84, 0xC0]);             // test al, al
                    self.asm.jcc(CC_JE, &done_lbl);
                    self.asm.emit(&[0x48, 0xFF, 0xC1]);       // inc rcx
                    self.asm.jmp(scan_lbl);
                    self.asm.label(done_lbl);
                    // Bounds check r13 + len + 1 <= r14 (trap 104 on OOB)
                    self.asm.mov_r64_r64(RAX, R13);
                    self.asm.add_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JC, "__trap_oob");
                    self.asm.add_r64_imm8(RAX, 1);
                    self.asm.jcc(CC_JC, "__trap_oob");
                    self.asm.cmp_r64_r64(RAX, R14);
                    self.asm.jcc(CC_JA, "__trap_oob");
                    self.asm.mov_r64_r64(RDI, R13);
                    self.asm.mov_r64_r64(R8, RDI);
                    self.asm.mov_r64_r64(R13, RAX);
                    self.asm.emit(&[0x48, 0xFF, 0xC1]); // inc rcx (include trailing '\0')
                    self.asm.emit(&[0xFC]);             // cld
                    self.asm.emit(&[0xF3, 0xA4]);       // rep movsb
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, R8);
                }
                IrStmt::EnvCopy { key, out, .. } => {
                    let key_len_lbl = self.fresh_label("env_klen");
                    let key_len_done_lbl = self.fresh_label("env_klen_done");
                    let env_next_lbl = self.fresh_label("env_next");
                    let cmp_loop_lbl = self.fresh_label("env_cmp");
                    let cmp_eq_lbl = self.fresh_label("env_eq");
                    let vscan_lbl = self.fresh_label("env_vscan");
                    let vdone_lbl = self.fresh_label("env_vdone");
                    let not_found_lbl = self.fresh_label("env_missing");
                    let done_lbl = self.fresh_label("env_done");

                    if let IrExpr::Str(bytes) = key {
                        let mut zbytes = bytes.clone();
                        zbytes.push(0);
                        let (off, _) = self.asm.add_rodata(&zbytes);
                        self.asm.mov_r64_rodata(R8, off);
                        self.asm.mov_r64_imm64(R9, bytes.len() as u64);
                    } else {
                        self.emit_expr(scope, key)?;
                        self.emit_cstr_check_in_arena();
                        self.asm.mov_r64_r64(R8, RAX);
                        self.asm.xor_r64_r64(R9, R9);
                        self.asm.label(&key_len_lbl);
                        self.asm.emit(&[0x43, 0x0F, 0xB6, 0x04, 0x08]); // movzx eax, byte ptr [r8 + r9]
                        self.asm.emit(&[0x84, 0xC0]);                   // test al, al
                        self.asm.jcc(CC_JE, &key_len_done_lbl);
                        self.asm.emit(&[0x49, 0xFF, 0xC1]);             // inc r9
                        self.asm.jmp(&key_len_lbl);
                        self.asm.label(&key_len_done_lbl);
                    }

                    // r10 = envp = rsp0 + (argc + 2) * 8
                    self.asm.load_slot(R10, INIT_RSP_SLOT);
                    self.asm.emit(&[0x49, 0x8B, 0x0A]);             // mov rcx, qword ptr [r10]
                    self.asm.emit(&[0x4D, 0x8D, 0x54, 0xCA, 0x10]); // lea r10, [r10 + rcx*8 + 16]

                    self.asm.label(&env_next_lbl);
                    self.asm.emit(&[0x49, 0x8B, 0x32]);             // mov rsi, qword ptr [r10]
                    self.asm.test_r64_r64(RSI, RSI);
                    self.asm.jcc(CC_JE, &not_found_lbl);
                    self.asm.add_r64_imm8(R10, 8);
                    self.asm.xor_r64_r64(RCX, RCX);

                    self.asm.label(&cmp_loop_lbl);
                    self.asm.cmp_r64_r64(RCX, R9);
                    self.asm.jcc(CC_JE, &cmp_eq_lbl);
                    self.asm.emit(&[0x0F, 0xB6, 0x04, 0x0E]);       // movzx eax, byte ptr [rsi + rcx]
                    self.asm.emit(&[0x84, 0xC0]);                   // test al, al
                    self.asm.jcc(CC_JE, &env_next_lbl);
                    self.asm.emit(&[0x41, 0x0F, 0xB6, 0x14, 0x08]); // movzx edx, byte ptr [r8 + rcx]
                    self.asm.emit(&[0x38, 0xD0]);                   // cmp al, dl
                    self.asm.jcc(CC_JNE, &env_next_lbl);
                    self.asm.emit(&[0x48, 0xFF, 0xC1]);             // inc rcx
                    self.asm.jmp(&cmp_loop_lbl);

                    self.asm.label(&cmp_eq_lbl);
                    self.asm.emit(&[0x80, 0x3C, 0x0E, b'=']);       // cmp byte ptr [rsi + rcx], '='
                    self.asm.jcc(CC_JNE, &env_next_lbl);

                    // Match! Advance rsi past '=' to VALUE
                    self.asm.emit(&[0x48, 0x8D, 0x74, 0x0E, 0x01]); // lea rsi, [rsi + rcx + 1]
                    self.asm.xor_r64_r64(RCX, RCX);
                    self.asm.label(&vscan_lbl);
                    self.asm.emit(&[0x0F, 0xB6, 0x04, 0x0E]);       // movzx eax, byte ptr [rsi + rcx]
                    self.asm.emit(&[0x84, 0xC0]);                   // test al, al
                    self.asm.jcc(CC_JE, &vdone_lbl);
                    self.asm.emit(&[0x48, 0xFF, 0xC1]);             // inc rcx
                    self.asm.jmp(&vscan_lbl);
                    self.asm.label(&vdone_lbl);

                    // Bounds-check r13 + val_len + 1 <= r14 (trap 103 __trap_arena)
                    self.asm.mov_r64_r64(RAX, R13);
                    self.asm.add_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JC, "__trap_arena");
                    self.asm.add_r64_imm8(RAX, 1);
                    self.asm.jcc(CC_JC, "__trap_arena");
                    self.asm.cmp_r64_r64(RAX, R14);
                    self.asm.jcc(CC_JA, "__trap_arena");
                    self.asm.mov_r64_r64(RDI, R13);
                    self.asm.mov_r64_r64(R8, RDI);
                    self.asm.mov_r64_r64(R13, RAX);
                    self.asm.emit(&[0x48, 0xFF, 0xC1]);             // inc rcx (trailing NUL)
                    self.asm.emit(&[0xFC]);                         // cld
                    self.asm.emit(&[0xF3, 0xA4]);                   // rep movsb

                    let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                    self.asm.store_slot(vs.val_slot, R8);
                    self.asm.mov_r64_imm64(RAX, 1);
                    self.asm.store_slot(vs.present_slot.expect("OptRaw present slot"), RAX);
                    self.asm.jmp(&done_lbl);

                    self.asm.label(&not_found_lbl);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.store_slot(vs.present_slot.expect("OptRaw present slot"), RAX);
                    self.asm.label(&done_lbl);
                }
                IrStmt::OpenRead { path, out, .. } => {
                    if let IrExpr::Str(bytes) = path {
                        let mut zbytes = bytes.clone();
                        zbytes.push(0);
                        let (off, _) = self.asm.add_rodata(&zbytes);
                        self.asm.mov_r64_rodata(RSI, off);
                    } else {
                        self.emit_expr(scope, path)?;
                        self.emit_cstr_check_in_arena();
                        self.asm.mov_r64_r64(RSI, RAX);
                    }
                    self.asm.mov_r64_imm64(RDI, AT_FDCWD);
                    self.asm.mov_r64_imm64(RDX, O_RDONLY);
                    self.asm.xor_r64_r64(R10, R10);
                    self.asm.mov_r64_imm64(RAX, SYS_OPENAT);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    let vs = self.get_or_alloc_var(scope, out, ValueType::Fd)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::OpenCreate { path, out, .. } => {
                    if let IrExpr::Str(bytes) = path {
                        let mut zbytes = bytes.clone();
                        zbytes.push(0);
                        let (off, _) = self.asm.add_rodata(&zbytes);
                        self.asm.mov_r64_rodata(RSI, off);
                    } else {
                        self.emit_expr(scope, path)?;
                        self.emit_cstr_check_in_arena();
                        self.asm.mov_r64_r64(RSI, RAX);
                    }
                    self.asm.mov_r64_imm64(RDI, AT_FDCWD);
                    self.asm.mov_r64_imm64(RDX, O_WRONLY_CREAT_TRUNC);
                    self.asm.mov_r64_imm64(R10, DEFAULT_FILE_MODE);
                    self.asm.mov_r64_imm64(RAX, SYS_OPENAT);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    let vs = self.get_or_alloc_var(scope, out, ValueType::Fd)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::TryOpenRead { path, out, .. } => {
                    if let IrExpr::Str(bytes) = path {
                        let mut zbytes = bytes.clone();
                        zbytes.push(0);
                        let (off, _) = self.asm.add_rodata(&zbytes);
                        self.asm.mov_r64_rodata(RSI, off);
                    } else {
                        self.emit_expr(scope, path)?;
                        self.emit_cstr_check_in_arena();
                        self.asm.mov_r64_r64(RSI, RAX);
                    }
                    self.asm.mov_r64_imm64(RDI, AT_FDCWD);
                    self.asm.mov_r64_imm64(RDX, O_RDONLY);
                    self.asm.xor_r64_r64(R10, R10);
                    self.asm.mov_r64_imm64(RAX, SYS_OPENAT);
                    self.asm.syscall();
                    let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                    let ok_lbl = self.fresh_label("try_open_ok");
                    let done_lbl = self.fresh_label("try_open_done");
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JNS, &ok_lbl); // jns ok_lbl (rax >= 0)
                    // Failure: tag = 0, val = 0
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.jmp(&done_lbl);
                    self.asm.label(ok_lbl);
                    // Success: tag = 1, val = fd
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.mov_r64_imm64(RAX, 1);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.label(done_lbl);
                }
                IrStmt::TryOpenCreate { path, out, .. } => {
                    if let IrExpr::Str(bytes) = path {
                        let mut zbytes = bytes.clone();
                        zbytes.push(0);
                        let (off, _) = self.asm.add_rodata(&zbytes);
                        self.asm.mov_r64_rodata(RSI, off);
                    } else {
                        self.emit_expr(scope, path)?;
                        self.emit_cstr_check_in_arena();
                        self.asm.mov_r64_r64(RSI, RAX);
                    }
                    self.asm.mov_r64_imm64(RDI, AT_FDCWD);
                    self.asm.mov_r64_imm64(RDX, O_WRONLY_CREAT_TRUNC);
                    self.asm.mov_r64_imm64(R10, DEFAULT_FILE_MODE);
                    self.asm.mov_r64_imm64(RAX, SYS_OPENAT);
                    self.asm.syscall();
                    let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                    let ok_lbl = self.fresh_label("try_creat_ok");
                    let done_lbl = self.fresh_label("try_creat_done");
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JNS, &ok_lbl); // jns ok_lbl (rax >= 0)
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.jmp(&done_lbl);
                    self.asm.label(ok_lbl);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.mov_r64_imm64(RAX, 1);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.label(done_lbl);
                }
                IrStmt::UnwrapFd { opt_fd, out } => {
                    let vs_opt = *scope.vars.get(opt_fd).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: opt_fd.clone(),
                    })?;
                    let present_slot = vs_opt.present_slot.expect("OptRaw present slot");
                    self.asm.load_slot(RAX, present_slot);
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JE, "__trap_io");
                    self.asm.load_slot(RAX, vs_opt.val_slot);
                    // Zero out consumed OptRaw slot
                    self.asm.xor_r64_r64(RCX, RCX);
                    self.asm.store_slot(vs_opt.val_slot, RCX);
                    self.asm.store_slot(present_slot, RCX);
                    let vs_fd = self.get_or_alloc_var(scope, out, ValueType::Fd)?;
                    self.asm.store_slot(vs_fd.val_slot, RAX);
                }
                IrStmt::ReadFd {
                    fd,
                    ptr,
                    max_len,
                    out,
                    ..
                } => {
                    let vs_fd = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: fd.clone(),
                    })?;
                    self.emit_expr(scope, ptr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, max_len)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.pop_r64(RAX);
                    self.asm.emit_arena_range_check();
                    self.asm.mov_r64_r64(RSI, RAX);
                    self.asm.mov_r64_r64(RDX, RCX);
                    self.asm.load_slot(RDI, vs_fd.val_slot);
                    self.asm.mov_r64_imm64(RAX, SYS_READ);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::WriteFd {
                    fd, ptr, len, out, ..
                } => {
                    let vs_fd = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: fd.clone(),
                    })?;
                    self.emit_expr(scope, ptr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, len)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.pop_r64(RAX);
                    self.asm.emit_arena_range_check();
                    self.asm.mov_r64_r64(RSI, RAX);
                    self.asm.mov_r64_r64(RDX, RCX);
                    self.asm.load_slot(RDI, vs_fd.val_slot);
                    self.asm.mov_r64_imm64(RAX, SYS_WRITE);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    if let Some(dst) = out {
                        let vs = self.get_or_alloc_var(scope, dst, ValueType::U64)?;
                        self.asm.store_slot(vs.val_slot, RAX);
                    }
                }
                IrStmt::ChmodFd { fd, mode, .. } => {
                    let vs_fd = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: fd.clone(),
                    })?;
                    self.emit_expr(scope, mode)?;
                    self.asm.mov_r64_r64(RSI, RAX);
                    self.asm.load_slot(RDI, vs_fd.val_slot);
                    self.asm.mov_r64_imm64(RAX, SYS_FCHMOD);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                }
                IrStmt::CloseFd { fd, .. } => {
                    let vs_fd = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: fd.clone(),
                    })?;
                    self.asm.load_slot(RDI, vs_fd.val_slot);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs_fd.val_slot, RAX);
                    self.asm.mov_r64_imm64(RAX, SYS_CLOSE);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                }
                IrStmt::MemfdCreate { name, out, .. } => {
                    if let IrExpr::Str(bytes) = name {
                        let mut zbytes = bytes.clone();
                        zbytes.push(0);
                        let (off, _) = self.asm.add_rodata(&zbytes);
                        self.asm.mov_r64_rodata(RDI, off);
                    } else {
                        self.emit_expr(scope, name)?;
                        self.emit_cstr_check_in_arena();
                        self.asm.mov_r64_r64(RDI, RAX);
                    }
                    self.asm.xor_r64_r64(RSI, RSI); // flags = 0
                    self.asm.mov_r64_imm64(RAX, SYS_MEMFD_CREATE);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    let vs = self.get_or_alloc_var(scope, out, ValueType::Fd)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::FtruncateFd { fd, size, .. } => {
                    let vs_fd = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: fd.clone(),
                    })?;
                    self.emit_expr(scope, size)?;
                    self.asm.mov_r64_r64(RSI, RAX);
                    self.asm.load_slot(RDI, vs_fd.val_slot);
                    self.asm.mov_r64_imm64(RAX, SYS_FTRUNCATE);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                }
                IrStmt::MmapFd { fd, size, out, .. } => {
                    let vs_fd = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: fd.clone(),
                    })?;
                    self.emit_expr(scope, size)?;
                    self.asm.push_r64(RAX);
                    self.asm.mov_r64_r64(RSI, RAX);
                    self.asm.xor_r64_r64(RDI, RDI); // addr = NULL
                    self.asm.mov_r64_imm64(RDX, PROT_READ_WRITE);
                    self.asm.mov_r64_imm64(R10, MAP_SHARED);
                    self.asm.load_slot(R8, vs_fd.val_slot);
                    self.asm.xor_r64_r64(R9, R9);   // offset = 0
                    self.asm.mov_r64_imm64(RAX, SYS_MMAP);
                    self.asm.syscall();
                    self.asm.pop_r64(RCX);
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    self.asm.mov_r64_r64(RDX, RAX);
                    self.asm.add_r64_r64(RDX, RCX);
                    self.asm.jcc(CC_JC, "__trap_oob");
                    self.asm.store_slot(FB_BASE_SLOT, RAX);
                    self.asm.store_slot(FB_END_SLOT, RDX);
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::MunmapMem { ptr, size, .. } => {
                    self.emit_expr(scope, ptr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, size)?;
                    self.asm.mov_r64_r64(RSI, RAX);
                    self.asm.pop_r64(RDI);
                    self.asm.mov_r64_imm64(RAX, SYS_MUNMAP);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(FB_BASE_SLOT, RAX);
                    self.asm.store_slot(FB_END_SLOT, RAX);
                }
                IrStmt::FbStoreU32 { ptr, val } => {
                    self.emit_expr(scope, ptr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, val)?;
                    self.asm.mov_r64_r64(R8, RAX);
                    self.asm.pop_r64(RAX);
                    // Bounds check [ptr, ptr + 4) strictly inside [FB_BASE_SLOT, FB_END_SLOT)
                    self.asm.load_slot(RCX, FB_BASE_SLOT);
                    self.asm.cmp_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JC, "__trap_oob");
                    self.asm.mov_r64_r64(RDX, RAX);
                    self.asm.add_r64_imm8(RDX, 4);
                    self.asm.jcc(CC_JC, "__trap_oob");
                    self.asm.load_slot(RCX, FB_END_SLOT);
                    self.asm.cmp_r64_r64(RDX, RCX);
                    self.asm.jcc(CC_JA, "__trap_oob");
                    self.asm.emit(&[0x44, 0x89, 0x00]); // mov dword ptr [rax], r8d
                }
                IrStmt::ClockNs { out, .. } => {
                    self.asm.emit(&[0x48, 0x83, 0xEC, 0x10]); // sub rsp, 16
                    self.asm.mov_r64_imm64(RDI, CLOCK_MONOTONIC);
                    self.asm.mov_r64_r64(RSI, RSP);
                    self.asm.mov_r64_imm64(RAX, SYS_CLOCK_GETTIME);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    self.asm.emit(&[0x48, 0x8B, 0x14, 0x24]);       // mov rdx, qword ptr [rsp]
                    self.asm.imul_rdx_imm(1_000_000_000);           // rdx = sec * 1e9
                    self.asm.emit(&[0x48, 0x03, 0x54, 0x24, 0x08]); // add rdx, qword ptr [rsp + 8]
                    self.asm.emit(&[0x48, 0x83, 0xC4, 0x10]);       // add rsp, 16
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, RDX);
                }
                IrStmt::SockPair { out_a, out_b, .. } => {
                    // Allocate 16 bytes on stack for `int sv[2]` (8 bytes used, 16-aligned).
                    self.asm.emit(&[0x48, 0x83, 0xEC, 0x10]); // sub rsp, 16
                    self.asm.mov_r64_imm64(RDI, AF_UNIX);
                    self.asm.mov_r64_imm64(RSI, SOCK_STREAM);
                    self.asm.xor_r64_r64(RDX, RDX);
                    self.asm.emit(&[0x49, 0x89, 0xE2]);       // mov r10, rsp
                    self.asm.mov_r64_imm64(RAX, SYS_SOCKETPAIR);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    let vs_a = self.get_or_alloc_var(scope, out_a, ValueType::Sock)?;
                    let vs_b = self.get_or_alloc_var(scope, out_b, ValueType::Sock)?;
                    self.asm.emit(&[0x8B, 0x04, 0x24]);       // mov eax, dword ptr [rsp]
                    self.asm.store_slot(vs_a.val_slot, RAX);
                    self.asm.emit(&[0x8B, 0x44, 0x24, 0x04]); // mov eax, dword ptr [rsp + 4]
                    self.asm.store_slot(vs_b.val_slot, RAX);
                    self.asm.emit(&[0x48, 0x83, 0xC4, 0x10]); // add rsp, 16
                }
                IrStmt::SockTcp { out, .. } => {
                    self.asm.mov_r64_imm64(RDI, AF_INET);
                    self.asm.mov_r64_imm64(RSI, SOCK_STREAM);
                    self.asm.xor_r64_r64(RDX, RDX);
                    self.asm.mov_r64_imm64(RAX, SYS_SOCKET);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    let vs = self.get_or_alloc_var(scope, out, ValueType::Sock)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::SockListenTcp { port, out, .. } => {
                    self.emit_expr(scope, port)?;
                    // Validate port fits in u16 (0..=65535)
                    self.asm.mov_r64_imm64(RCX, 65535);
                    self.asm.cmp_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JA, "__trap_io");
                    // htons(port): swap low 2 bytes
                    self.asm.emit(&[0x86, 0xC4]); // xchg al, ah
                    self.asm.mov_r64_r64(R8, RAX);

                    // Stack layout (32 bytes, 16-aligned):
                    //   rsp+0..16:  struct sockaddr_in { sin_family=2, sin_port=htons, sin_addr=127.0.0.1, zero }
                    //   rsp+16..20: i32 one = 1 (for SO_REUSEADDR)
                    //   rsp+24..32: saved fd
                    self.asm.emit(&[0x48, 0x83, 0xEC, 0x20]);             // sub rsp, 32
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.emit(&[0x48, 0x89, 0x04, 0x24]);             // zero [rsp+0..8]
                    self.asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x08]);       // zero [rsp+8..16]
                    self.asm.emit(&[0x66, 0xC7, 0x04, 0x24, 0x02, 0x00]); // sin_family = AF_INET (2)
                    self.asm.emit(&[0x66, 0x44, 0x89, 0x44, 0x24, 0x02]); // sin_port = r8w
                    self.asm.emit(&[0xC7, 0x44, 0x24, 0x04, 0x7F, 0x00, 0x00, 0x01]); // sin_addr = 127.0.0.1
                    self.asm.emit(&[0xC7, 0x44, 0x24, 0x10, 0x01, 0x00, 0x00, 0x00]); // one = 1

                    // socket(AF_INET, SOCK_STREAM, 0)
                    self.asm.mov_r64_imm64(RDI, AF_INET);
                    self.asm.mov_r64_imm64(RSI, SOCK_STREAM);
                    self.asm.xor_r64_r64(RDX, RDX);
                    self.asm.mov_r64_imm64(RAX, SYS_SOCKET);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    self.asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x18]);       // save fd

                    // setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, 4)
                    self.asm.mov_r64_r64(RDI, RAX);
                    self.asm.mov_r64_imm64(RSI, SOL_SOCKET);
                    self.asm.mov_r64_imm64(RDX, SO_REUSEADDR);
                    self.asm.emit(&[0x4C, 0x8D, 0x54, 0x24, 0x10]);       // lea r10, [rsp + 16]
                    self.asm.mov_r64_imm64(R8, 4);
                    self.asm.mov_r64_imm64(RAX, SYS_SETSOCKOPT);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");

                    // bind(fd, &sockaddr_in, 16)
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 0x18]);       // mov rdi, [rsp + 24]
                    self.asm.mov_r64_r64(RSI, RSP);
                    self.asm.mov_r64_imm64(RDX, 16);
                    self.asm.mov_r64_imm64(RAX, SYS_BIND);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");

                    // listen(fd, 64)
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 0x18]);       // mov rdi, [rsp + 24]
                    self.asm.mov_r64_imm64(RSI, 64);
                    self.asm.mov_r64_imm64(RAX, SYS_LISTEN);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");

                    self.asm.emit(&[0x48, 0x8B, 0x44, 0x24, 0x18]);       // mov rax, [rsp + 24]
                    self.asm.emit(&[0x48, 0x83, 0xC4, 0x20]);             // add rsp, 32
                    let vs = self.get_or_alloc_var(scope, out, ValueType::Sock)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::SockListenUnix { path, out, .. } => {
                    let scan_lbl = self.fresh_label("ulisten_len");
                    let done_lbl = self.fresh_label("ulisten_len_done");
                    if let IrExpr::Str(bytes) = path {
                        if bytes.is_empty() || bytes.len() >= 108 {
                            self.asm.jmp("__trap_oob");
                        }
                        let mut zbytes = bytes.clone();
                        zbytes.push(0);
                        let (off, _) = self.asm.add_rodata(&zbytes);
                        self.asm.mov_r64_rodata(R8, off);
                        self.asm.mov_r64_imm64(R9, bytes.len() as u64);
                    } else {
                        self.emit_expr(scope, path)?;
                        self.emit_cstr_check_in_arena();
                        self.asm.mov_r64_r64(R8, RAX);
                        self.asm.xor_r64_r64(R9, R9);
                        self.asm.label(&scan_lbl);
                        self.asm.emit(&[0x43, 0x0F, 0xB6, 0x04, 0x08]); // movzx eax, byte ptr [r8 + r9]
                        self.asm.emit(&[0x84, 0xC0]);                   // test al, al
                        self.asm.jcc(CC_JE, &done_lbl);
                        self.asm.emit(&[0x49, 0xFF, 0xC1]);             // inc r9
                        self.asm.cmp_r64_imm(R9, 108);
                        self.asm.jcc(CC_JAE, "__trap_oob");
                        self.asm.jmp(&scan_lbl);
                        self.asm.label(&done_lbl);
                        self.asm.test_r64_r64(R9, R9);
                        self.asm.jcc(CC_JE, "__trap_oob");
                    }

                    // Build struct sockaddr_un on stack (128-byte aligned frame)
                    self.asm.emit(&[0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00]); // sub rsp, 128
                    self.asm.mov_r64_r64(RDI, RSP);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.mov_r64_imm64(RCX, 16);
                    self.asm.emit(&[0xFC, 0xF3, 0x48, 0xAB]);                   // cld; rep stosq
                    self.asm.emit(&[0x66, 0xC7, 0x04, 0x24, 0x01, 0x00]);       // mov word [rsp], AF_UNIX
                    self.asm.emit(&[0x48, 0x8D, 0x7C, 0x24, 0x02]);             // lea rdi, [rsp + 2]
                    self.asm.mov_r64_r64(RSI, R8);
                    self.asm.mov_r64_r64(RCX, R9);
                    self.asm.emit(&[0xFC, 0xF3, 0xA4]);                         // cld; rep movsb

                    // socket(AF_UNIX, SOCK_STREAM, 0)
                    self.asm.mov_r64_imm64(RDI, AF_UNIX);
                    self.asm.mov_r64_imm64(RSI, SOCK_STREAM);
                    self.asm.xor_r64_r64(RDX, RDX);
                    self.asm.mov_r64_imm64(RAX, SYS_SOCKET);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    self.asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x70]);             // mov [rsp + 112], rax

                    // bind(fd, &sockaddr_un, 2 + len + 1)
                    self.asm.mov_r64_r64(RDI, RAX);
                    self.asm.mov_r64_r64(RSI, RSP);
                    self.asm.emit(&[0x49, 0x8D, 0x51, 0x03]);                   // lea rdx, [r9 + 3]
                    self.asm.mov_r64_imm64(RAX, SYS_BIND);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");

                    // listen(fd, 64)
                    self.asm.emit(&[0x48, 0x8B, 0x7C, 0x24, 0x70]);             // mov rdi, [rsp + 112]
                    self.asm.mov_r64_imm64(RSI, 64);
                    self.asm.mov_r64_imm64(RAX, SYS_LISTEN);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");

                    self.asm.emit(&[0x48, 0x8B, 0x44, 0x24, 0x70]);             // mov rax, [rsp + 112]
                    self.asm.emit(&[0x48, 0x81, 0xC4, 0x80, 0x00, 0x00, 0x00]); // add rsp, 128
                    let vs = self.get_or_alloc_var(scope, out, ValueType::Sock)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::TrySockAccept { srv, out, .. } => {
                    let vs_srv = *scope.vars.get(srv).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: srv.clone(),
                    })?;
                    self.asm.load_slot(RDI, vs_srv.val_slot);
                    self.asm.xor_r64_r64(RSI, RSI);
                    self.asm.xor_r64_r64(RDX, RDX);
                    self.asm.mov_r64_imm64(RAX, SYS_ACCEPT);
                    self.asm.syscall();
                    let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                    let ok_lbl = self.fresh_label("try_accept_ok");
                    let done_lbl = self.fresh_label("try_accept_done");
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JNS, &ok_lbl);
                    // Failure: tag = 0, val = 0
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.jmp(&done_lbl);
                    self.asm.label(ok_lbl);
                    // Success: tag = 1, val = client_fd
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.mov_r64_imm64(RAX, 1);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.label(done_lbl);
                }
                IrStmt::UnwrapSock { opt_sock, out } => {
                    let vs_opt = *scope.vars.get(opt_sock).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: opt_sock.clone(),
                    })?;
                    let present_slot = vs_opt.present_slot.expect("OptRaw present slot");
                    self.asm.load_slot(RAX, present_slot);
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JE, "__trap_io");
                    self.asm.load_slot(RAX, vs_opt.val_slot);
                    // Zero out consumed OptRaw slot
                    self.asm.xor_r64_r64(RCX, RCX);
                    self.asm.store_slot(vs_opt.val_slot, RCX);
                    self.asm.store_slot(present_slot, RCX);
                    let vs_sock = self.get_or_alloc_var(scope, out, ValueType::Sock)?;
                    self.asm.store_slot(vs_sock.val_slot, RAX);
                }
                IrStmt::SockUnixConnect { path, out, .. } => {
                    let scan_lbl = self.fresh_label("unix_len");
                    let done_lbl = self.fresh_label("unix_len_done");
                    if let IrExpr::Str(bytes) = path {
                        if bytes.is_empty() || bytes.len() >= 108 {
                            self.asm.jmp("__trap_oob");
                        }
                        let mut zbytes = bytes.clone();
                        zbytes.push(0);
                        let (off, _) = self.asm.add_rodata(&zbytes);
                        self.asm.mov_r64_rodata(R8, off);
                        self.asm.mov_r64_imm64(R9, bytes.len() as u64);
                    } else {
                        self.emit_expr(scope, path)?;
                        self.emit_cstr_check_in_arena();
                        self.asm.mov_r64_r64(R8, RAX);
                        self.asm.xor_r64_r64(R9, R9);
                        self.asm.label(&scan_lbl);
                        self.asm.emit(&[0x43, 0x0F, 0xB6, 0x04, 0x08]); // movzx eax, byte ptr [r8 + r9]
                        self.asm.emit(&[0x84, 0xC0]);                   // test al, al
                        self.asm.jcc(CC_JE, &done_lbl);
                        self.asm.emit(&[0x49, 0xFF, 0xC1]);             // inc r9
                        self.asm.cmp_r64_imm(R9, 108);
                        self.asm.jcc(CC_JAE, "__trap_oob");
                        self.asm.jmp(&scan_lbl);
                        self.asm.label(&done_lbl);
                        self.asm.test_r64_r64(R9, R9);
                        self.asm.jcc(CC_JE, "__trap_oob");
                    }

                    // Build struct sockaddr_un on stack (128-byte aligned frame)
                    self.asm.emit(&[0x48, 0x81, 0xEC, 0x80, 0x00, 0x00, 0x00]); // sub rsp, 128
                    self.asm.mov_r64_r64(RDI, RSP);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.mov_r64_imm64(RCX, 16);
                    self.asm.emit(&[0xFC, 0xF3, 0x48, 0xAB]);                   // cld; rep stosq
                    self.asm.emit(&[0x66, 0xC7, 0x04, 0x24, 0x01, 0x00]);       // mov word [rsp], AF_UNIX
                    self.asm.emit(&[0x48, 0x8D, 0x7C, 0x24, 0x02]);             // lea rdi, [rsp + 2]
                    self.asm.mov_r64_r64(RSI, R8);
                    self.asm.mov_r64_r64(RCX, R9);
                    self.asm.emit(&[0xFC, 0xF3, 0xA4]);                         // cld; rep movsb

                    // socket(AF_UNIX, SOCK_STREAM, 0)
                    self.asm.mov_r64_imm64(RDI, AF_UNIX);
                    self.asm.mov_r64_imm64(RSI, SOCK_STREAM);
                    self.asm.xor_r64_r64(RDX, RDX);
                    self.asm.mov_r64_imm64(RAX, SYS_SOCKET);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    self.asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x70]);             // mov [rsp + 112], rax

                    // connect(fd, &sockaddr_un, 2 + len + 1)
                    self.asm.mov_r64_r64(RDI, RAX);
                    self.asm.mov_r64_r64(RSI, RSP);
                    self.asm.emit(&[0x49, 0x8D, 0x51, 0x03]);                   // lea rdx, [r9 + 3]
                    self.asm.mov_r64_imm64(RAX, SYS_CONNECT);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");

                    self.asm.emit(&[0x48, 0x8B, 0x44, 0x24, 0x70]);             // mov rax, [rsp + 112]
                    self.asm.emit(&[0x48, 0x81, 0xC4, 0x80, 0x00, 0x00, 0x00]); // add rsp, 128
                    let vs = self.get_or_alloc_var(scope, out, ValueType::Sock)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::SockSendFd {
                    sock,
                    fd,
                    ptr,
                    len,
                    ..
                } => {
                    let vs_sock = *scope.vars.get(sock).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: sock.clone(),
                    })?;
                    let vs_fd = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: fd.clone(),
                    })?;
                    self.emit_expr(scope, ptr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, len)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.pop_r64(RAX);
                    self.asm.emit_arena_range_check();
                    self.asm.mov_r64_r64(R8, RAX);
                    self.asm.mov_r64_r64(R9, RCX);

                    // Stack layout (112 bytes, 16-aligned):
                    //   rsp+0..16:  iovec { iov_base, iov_len }
                    //   rsp+16..40: cmsghdr { cmsg_len=20, level=1, type=1, fd: i32, pad: i32 }
                    //   rsp+40..96: msghdr { ... }
                    self.asm.emit(&[0x48, 0x83, 0xEC, 0x70]); // sub rsp, 112
                    self.asm.mov_r64_r64(RDI, RSP);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.mov_r64_imm64(RCX, 14);
                    self.asm.emit(&[0xFC, 0xF3, 0x48, 0xAB]); // cld; rep stosq

                    // iovec
                    self.asm.emit(&[0x4C, 0x89, 0x04, 0x24]);       // mov [rsp], r8
                    self.asm.emit(&[0x4C, 0x89, 0x4C, 0x24, 0x08]); // mov [rsp + 8], r9

                    // cmsghdr + SCM_RIGHTS fd
                    self.asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x10, 0x14, 0x00, 0x00, 0x00]); // cmsg_len = 20
                    self.asm.emit(&[0xC7, 0x44, 0x24, 0x18, 0x01, 0x00, 0x00, 0x00]);       // SOL_SOCKET = 1
                    self.asm.emit(&[0xC7, 0x44, 0x24, 0x1C, 0x01, 0x00, 0x00, 0x00]);       // SCM_RIGHTS = 1
                    self.asm.load_slot(RAX, vs_fd.val_slot);
                    self.asm.emit(&[0x89, 0x44, 0x24, 0x20]);                               // fd: i32

                    // msghdr
                    self.asm.mov_r64_r64(RAX, RSP);
                    self.asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x38]);                         // msg_iov
                    self.asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x40, 0x01, 0x00, 0x00, 0x00]); // msg_iovlen = 1
                    self.asm.emit(&[0x48, 0x8D, 0x44, 0x24, 0x10]);                         // lea rax, [rsp + 16]
                    self.asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x48]);                         // msg_control
                    self.asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x50, 0x18, 0x00, 0x00, 0x00]); // msg_controllen = 24

                    // sendmsg(sock, &msghdr, 0)
                    self.asm.load_slot(RDI, vs_sock.val_slot);
                    self.asm.emit(&[0x48, 0x8D, 0x74, 0x24, 0x28]);                         // lea rsi, [rsp + 40]
                    self.asm.xor_r64_r64(RDX, RDX);
                    self.asm.mov_r64_imm64(RAX, SYS_SENDMSG);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    self.asm.emit(&[0x48, 0x83, 0xC4, 0x70]);                               // add rsp, 112
                }
                IrStmt::SockSend {
                    sock,
                    ptr,
                    len,
                    out,
                    ..
                } => {
                    let vs_sock = *scope.vars.get(sock).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: sock.clone(),
                    })?;
                    self.emit_expr(scope, ptr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, len)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.pop_r64(RAX);
                    self.asm.emit_arena_range_check();
                    self.asm.mov_r64_r64(RSI, RAX);
                    self.asm.mov_r64_r64(RDX, RCX);
                    self.asm.load_slot(RDI, vs_sock.val_slot);
                    self.asm.mov_r64_imm64(RAX, SYS_WRITE);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    if let Some(dst) = out {
                        let vs = self.get_or_alloc_var(scope, dst, ValueType::U64)?;
                        self.asm.store_slot(vs.val_slot, RAX);
                    }
                }
                IrStmt::SockRecv {
                    sock,
                    ptr,
                    max_len,
                    out,
                    ..
                } => {
                    let vs_sock = *scope.vars.get(sock).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: sock.clone(),
                    })?;
                    self.emit_expr(scope, ptr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, max_len)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.pop_r64(RAX);
                    self.asm.emit_arena_range_check();
                    self.asm.mov_r64_r64(RSI, RAX);
                    self.asm.mov_r64_r64(RDX, RCX);
                    self.asm.load_slot(RDI, vs_sock.val_slot);
                    self.asm.mov_r64_imm64(RAX, SYS_READ);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::CloseSock { sock, .. } => {
                    let vs_sock = *scope.vars.get(sock).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: sock.clone(),
                    })?;
                    self.asm.load_slot(RDI, vs_sock.val_slot);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs_sock.val_slot, RAX);
                    self.asm.mov_r64_imm64(RAX, SYS_CLOSE);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                }
                IrStmt::SliceNew { ptr, len, out, .. } => {
                    self.emit_expr(scope, ptr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, len)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.pop_r64(RAX);
                    // Validate [ptr, ptr + len) inside [ARENA_BASE, r13) -> trap 104 on OOB.
                    self.asm.emit_arena_range_check();
                    let vs = self.get_or_alloc_var(scope, out, ValueType::Slice)?;
                    let len_slot = vs.len_slot.expect("Slice len slot");
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.store_slot(len_slot, RCX);
                }
                IrStmt::SliceLen { slice, out } => {
                    let vs_s = *scope.vars.get(slice).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: slice.clone(),
                    })?;
                    let len_slot = vs_s.len_slot.expect("Slice len slot");
                    self.asm.load_slot(RAX, len_slot);
                    let vs_out = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.store_var(vs_out.val_slot, RAX);
                }
                IrStmt::SliceGet {
                    width,
                    slice,
                    idx,
                    out,
                    ..
                } => {
                    let vs_s = *scope.vars.get(slice).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: slice.clone(),
                    })?;
                    let len_slot = vs_s.len_slot.expect("Slice len slot");
                    let elem = mem_width_bytes(*width);
                    self.emit_expr(scope, idx)?;
                    self.asm.mov_r64_r64(RDX, RAX);
                    match width {
                        MemWidth::U8 => {}
                        MemWidth::U32 => {
                            self.asm.cmp_r64_imm(RDX, u64::MAX / 4);
                            self.asm.jcc(CC_JA, "__trap_oob");
                            self.asm.emit(&[0x48, 0xC1, 0xE2, 0x02]); // shl rdx, 2
                        }
                        MemWidth::U64 => {
                            self.asm.cmp_r64_imm(RDX, u64::MAX / 8);
                            self.asm.jcc(CC_JA, "__trap_oob");
                            self.asm.emit(&[0x48, 0xC1, 0xE2, 0x03]); // shl rdx, 3
                        }
                    }
                    self.asm.mov_r64_r64(RCX, RDX);
                    // end = offset + elem <= slice.len
                    self.asm.add_r64_imm8(RDX, elem);
                    self.asm.jcc(CC_JC, "__trap_oob");
                    self.asm.load_slot(R9, len_slot);
                    self.asm.cmp_r64_r64(RDX, R9);
                    self.asm.jcc(CC_JA, "__trap_oob");
                    // addr = slice.ptr + offset, also verify inside live [ARENA_BASE, r13)
                    self.asm.load_slot(RAX, vs_s.val_slot);
                    self.asm.add_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JC, "__trap_oob");
                    self.asm.emit_arena_bounds_check(elem);
                    match width {
                        MemWidth::U8 => self.asm.emit(&[0x0F, 0xB6, 0x00]),  // movzx eax, byte [rax]
                        MemWidth::U32 => self.asm.emit(&[0x8B, 0x00]),       // mov eax, [rax]
                        MemWidth::U64 => self.asm.emit(&[0x48, 0x8B, 0x00]), // mov rax, [rax]
                    }
                    let vs_out = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.store_var(vs_out.val_slot, RAX);
                }
                IrStmt::SliceSet {
                    width,
                    slice,
                    idx,
                    val,
                    ..
                } => {
                    let vs_s = *scope.vars.get(slice).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: slice.clone(),
                    })?;
                    let len_slot = vs_s.len_slot.expect("Slice len slot");
                    let elem = mem_width_bytes(*width);
                    self.emit_expr(scope, idx)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, val)?;
                    self.asm.mov_r64_r64(R8, RAX); // value in R8
                    self.asm.pop_r64(RDX);         // idx in RDX
                    match width {
                        MemWidth::U8 => {}
                        MemWidth::U32 => {
                            self.asm.cmp_r64_imm(RDX, u64::MAX / 4);
                            self.asm.jcc(CC_JA, "__trap_oob");
                            self.asm.emit(&[0x48, 0xC1, 0xE2, 0x02]); // shl rdx, 2
                        }
                        MemWidth::U64 => {
                            self.asm.cmp_r64_imm(RDX, u64::MAX / 8);
                            self.asm.jcc(CC_JA, "__trap_oob");
                            self.asm.emit(&[0x48, 0xC1, 0xE2, 0x03]); // shl rdx, 3
                        }
                    }
                    self.asm.mov_r64_r64(RCX, RDX);
                    self.asm.add_r64_imm8(RDX, elem);
                    self.asm.jcc(CC_JC, "__trap_oob");
                    self.asm.load_slot(R9, len_slot);
                    self.asm.cmp_r64_r64(RDX, R9);
                    self.asm.jcc(CC_JA, "__trap_oob");
                    self.asm.load_slot(RAX, vs_s.val_slot);
                    self.asm.add_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JC, "__trap_oob");
                    self.asm.emit_arena_bounds_check(elem);
                    match width {
                        MemWidth::U8 => self.asm.emit(&[0x44, 0x88, 0x00]),  // mov byte [rax], r8b
                        MemWidth::U32 => self.asm.emit(&[0x44, 0x89, 0x00]), // mov dword [rax], r8d
                        MemWidth::U64 => self.asm.emit(&[0x4C, 0x89, 0x00]), // mov qword [rax], r8
                    }
                }
                IrStmt::RandBytes { ptr, len, .. } => {
                    self.emit_expr(scope, ptr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, len)?;
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.pop_r64(RAX);
                    self.asm.emit_arena_range_check();
                    self.asm.mov_r64_r64(RDI, RAX); // buf
                    self.asm.mov_r64_r64(RSI, RCX); // buflen
                    self.asm.xor_r64_r64(RDX, RDX); // flags = 0
                    self.asm.mov_r64_imm64(RAX, SYS_GETRANDOM);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                }
                IrStmt::EpollCreate { out, .. } => {
                    self.asm.xor_r64_r64(RDI, RDI); // flags = 0
                    self.asm.mov_r64_imm64(RAX, SYS_EPOLL_CREATE1);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    let vs = self.get_or_alloc_var(scope, out, ValueType::EpollFd)?;
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::EpollAdd { ep, fd, events, .. } => {
                    let vs_ep = *scope.vars.get(ep).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: ep.clone(),
                    })?;
                    let vs_fd = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: fd.clone(),
                    })?;
                    self.emit_expr(scope, events)?;
                    // Linux x86-64 struct epoll_event is packed (12 bytes):
                    //   [rsp + 0]: u32 events
                    //   [rsp + 4]: u64 data (= fd)
                    self.asm.emit(&[0x48, 0x83, 0xEC, 0x10]);       // sub rsp, 16
                    self.asm.emit(&[0x89, 0x04, 0x24]);             // mov [rsp], eax
                    self.asm.load_slot(RDX, vs_fd.val_slot);
                    self.asm.emit(&[0x48, 0x89, 0x54, 0x24, 0x04]); // mov [rsp + 4], rdx
                    self.asm.load_slot(RDI, vs_ep.val_slot);        // epfd
                    self.asm.mov_r64_imm64(RSI, EPOLL_CTL_ADD);     // op = EPOLL_CTL_ADD (1)
                    // rdx already holds target fd
                    self.asm.mov_r64_r64(R10, RSP);                 // &epoll_event
                    self.asm.mov_r64_imm64(RAX, SYS_EPOLL_CTL);
                    self.asm.syscall();
                    self.asm.emit(&[0x48, 0x83, 0xC4, 0x10]);       // add rsp, 16
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                }
                IrStmt::EpollWait {
                    ep,
                    timeout_ms,
                    out,
                    ..
                } => {
                    let vs_ep = *scope.vars.get(ep).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: ep.clone(),
                    })?;
                    self.emit_expr(scope, timeout_ms)?;
                    let timeout_lbl = self.fresh_label("epoll_to");
                    let done_lbl = self.fresh_label("epoll_done");
                    self.asm.mov_r64_r64(R10, RAX);                 // timeout_ms
                    self.asm.emit(&[0x48, 0x83, 0xEC, 0x10]);       // sub rsp, 16
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.emit(&[0x48, 0x89, 0x04, 0x24]);       // zero [rsp+0..8]
                    self.asm.emit(&[0x48, 0x89, 0x44, 0x24, 0x08]); // zero [rsp+8..16]
                    self.asm.load_slot(RDI, vs_ep.val_slot);        // epfd
                    self.asm.mov_r64_r64(RSI, RSP);                 // events buf
                    self.asm.mov_r64_imm64(RDX, 1);                 // maxevents = 1
                    self.asm.mov_r64_imm64(RAX, SYS_EPOLL_WAIT);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JE, &timeout_lbl);
                    self.asm.emit(&[0x48, 0x8B, 0x44, 0x24, 0x04]); // mov rax, [rsp + 4] (data = ready_fd)
                    self.asm.jmp(&done_lbl);
                    self.asm.label(timeout_lbl);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.label(done_lbl);
                    self.asm.emit(&[0x48, 0x83, 0xC4, 0x10]);       // add rsp, 16
                    let vs_out = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.asm.store_slot(vs_out.val_slot, RAX);
                }
                IrStmt::CloseEpoll { ep, .. } => {
                    let vs_ep = *scope.vars.get(ep).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: ep.clone(),
                    })?;
                    self.asm.load_slot(RDI, vs_ep.val_slot);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs_ep.val_slot, RAX);
                    self.asm.mov_r64_imm64(RAX, SYS_CLOSE);
                    self.asm.syscall();
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, "__trap_io");
                }
                IrStmt::TryFfiOpen { path, out, .. } => {
                    if let IrExpr::Str(bytes) = path {
                        let mut zbytes = bytes.clone();
                        zbytes.push(0);
                        let (off, _) = self.asm.add_rodata(&zbytes);
                        self.asm.mov_r64_rodata(RDI, off);
                    } else {
                        self.emit_expr(scope, path)?;
                        self.emit_cstr_check_in_arena();
                        self.asm.mov_r64_r64(RDI, RAX);
                    }
                    self.asm.mov_r64_imm64(RSI, RTLD_LAZY_LOCAL);
                    self.asm.call_got_slot_aligned(GOT_DLOPEN);
                    let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                    let ok_lbl = self.fresh_label("ffi_open_ok");
                    let done_lbl = self.fresh_label("ffi_open_done");
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JNE, &ok_lbl);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.jmp(&done_lbl);
                    self.asm.label(ok_lbl);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.mov_r64_imm64(RAX, 1);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.label(done_lbl);
                }
                IrStmt::UnwrapLib { opt_lib, out } => {
                    let vs_opt = *scope.vars.get(opt_lib).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: opt_lib.clone(),
                    })?;
                    let present_slot = vs_opt.present_slot.expect("OptRaw present slot");
                    self.asm.load_slot(RAX, present_slot);
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JE, "__trap_io");
                    self.asm.load_slot(RAX, vs_opt.val_slot);
                    self.asm.xor_r64_r64(RCX, RCX);
                    self.asm.store_slot(vs_opt.val_slot, RCX);
                    self.asm.store_slot(present_slot, RCX);
                    let vs_lib = self.get_or_alloc_var(scope, out, ValueType::DynLib)?;
                    self.asm.store_slot(vs_lib.val_slot, RAX);
                }
                IrStmt::FfiSym { lib, name, out, .. } => {
                    let vs_lib = *scope.vars.get(lib).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: lib.clone(),
                    })?;
                    if let IrExpr::Str(bytes) = name {
                        let mut zbytes = bytes.clone();
                        zbytes.push(0);
                        let (off, _) = self.asm.add_rodata(&zbytes);
                        self.asm.mov_r64_rodata(RSI, off);
                    } else {
                        self.emit_expr(scope, name)?;
                        self.emit_cstr_check_in_arena();
                        self.asm.mov_r64_r64(RSI, RAX);
                    }
                    self.asm.load_slot(RDI, vs_lib.val_slot);
                    self.asm.call_got_slot_aligned(GOT_DLSYM);
                    let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                    let ok_lbl = self.fresh_label("ffi_sym_ok");
                    let done_lbl = self.fresh_label("ffi_sym_done");
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JNE, &ok_lbl);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.jmp(&done_lbl);
                    self.asm.label(ok_lbl);
                    self.asm.store_slot(vs.val_slot, RAX);
                    self.asm.mov_r64_imm64(RAX, 1);
                    self.asm.store_slot(vs.present_slot.expect("present slot"), RAX);
                    self.asm.label(done_lbl);
                }
                IrStmt::FfiClose { lib, .. } => {
                    let vs_lib = *scope.vars.get(lib).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: lib.clone(),
                    })?;
                    self.asm.load_slot(RDI, vs_lib.val_slot);
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs_lib.val_slot, RAX);
                    self.asm.call_got_slot_aligned(GOT_DLCLOSE);
                }
                IrStmt::FfiCall {
                    func, args, out, ..
                } => {
                    debug_assert!(args.len() <= 6);
                    self.emit_expr(scope, func)?;
                    self.asm.push_r64(RAX);
                    for a in args {
                        self.emit_expr(scope, a)?;
                        self.asm.push_r64(RAX);
                    }
                    const ARG_REGS: [u8; 6] = [RDI, RSI, RDX, RCX, R8, R9];
                    for i in (0..args.len()).rev() {
                        self.asm.pop_r64(ARG_REGS[i]);
                    }
                    self.asm.pop_r64(R10);
                    self.asm.test_r64_r64(R10, R10);
                    self.asm.jcc(CC_JE, "__trap_io");
                    // Align RSP to 16 bytes for SysV AMD64 C/Vulkan ABI.
                    self.asm.push_r64(RBP);
                    self.asm.mov_r64_r64(RBP, RSP);
                    self.asm.emit(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
                    self.asm.emit(&[0x41, 0xFF, 0xD2]);       // call r10
                    self.asm.mov_r64_r64(RSP, RBP);
                    self.asm.pop_r64(RBP);
                    if let Some(dst) = out {
                        let vs = self.get_or_alloc_var(scope, dst, ValueType::U64)?;
                        self.asm.store_slot(vs.val_slot, RAX);
                    }
                }
                IrStmt::Match { subject, arms } => {
                    self.emit_expr(scope, subject)?;
                    let subj_slot = self.alloc_slot()?;
                    self.asm.store_slot(subj_slot, RAX);
                    let end_lbl = self.fresh_label("match_end");
                    for (tag, body) in arms {
                        let next_lbl = self.fresh_label("match_next");
                        self.asm.load_slot(RAX, subj_slot);
                        self.asm.cmp_rax_imm(*tag);
                        self.asm.jcc(CC_JNE, &next_lbl);
                        self.emit_stmts(scope, body)?;
                        self.asm.jmp(&end_lbl);
                        self.asm.label(next_lbl);
                    }
                    // Exhaustiveness is statically verified; fall-through traps.
                    self.asm.jmp("__trap_math");
                    self.asm.label(end_lbl);
                }
                IrStmt::Assert { line, label, expr } => {
                    self.emit_expr(scope, expr)?;
                    let ok_lbl = self.fresh_label("assert_ok");
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JNE, &ok_lbl);
                    let msg = format!("[TEST FAIL] {label} (line {line})\n");
                    let (off, len) = self.asm.add_rodata(msg.as_bytes());
                    self.asm.mov_r64_imm64(RDI, 2);
                    self.asm.mov_r64_rodata(RSI, off);
                    self.asm.mov_r64_imm64(RDX, len as u64);
                    self.asm.mov_r64_imm64(RAX, SYS_WRITE);
                    self.asm.syscall();
                    self.asm.mov_r64_imm64(RDI, 106);
                    self.asm.mov_r64_imm64(RAX, SYS_EXIT_GROUP);
                    self.asm.syscall();
                    self.asm.label(ok_lbl);
                }
                IrStmt::WipeLive { target } => {
                    let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: target.clone(),
                    })?;
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.store_slot(vs.val_slot, RAX);
                }
                IrStmt::OutWrite { bytes, .. } => {
                    let (off, len) = self.asm.add_rodata(bytes);
                    self.asm.mov_r64_imm64(RDI, 1);
                    self.asm.mov_r64_rodata(RSI, off);
                    self.asm.mov_r64_imm64(RDX, len as u64);
                    self.asm.mov_r64_imm64(RAX, 1);
                    self.asm.syscall();
                }
                IrStmt::OutNum { val, .. } => {
                    self.emit_expr(scope, val)?;
                    self.asm.mov_r64_r64(RDI, RAX);
                    self.asm.call("__rt_print_u64");
                }
                IrStmt::SetF64 { val, out, .. } => {
                    let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                    if let Some(&dst_xmm) = self.xmm_map.get(&vs.val_slot) {
                        let r = self.emit_f64_expr_xmm(scope, val, 0, true)?;
                        self.asm.movsd_xmm_xmm(dst_xmm, r);
                    } else if expr_is_f64(val) {
                        let r = self.emit_f64_expr_xmm(scope, val, 0, true)?;
                        self.asm.movsd_slot_xmm(vs.val_slot, r);
                    } else {
                        self.emit_expr(scope, val)?;
                        self.asm.emit_f64_finite_check_rax();
                        self.asm.store_slot(vs.val_slot, RAX);
                    }
                }
                IrStmt::AssignF64BinOp { op, target, rhs } => {
                    let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: target.clone(),
                    })?;
                    if let Some(&dst_xmm) = self.xmm_map.get(&vs.val_slot) {
                        let rr = self.emit_f64_expr_xmm(scope, rhs, 0, matches!(op, BinOp::Div))?;
                        match op {
                            BinOp::Add => self.asm.addsd_xmm_xmm(dst_xmm, rr),
                            BinOp::Sub => self.asm.subsd_xmm_xmm(dst_xmm, rr),
                            BinOp::Mul => self.asm.mulsd_xmm_xmm(dst_xmm, rr),
                            BinOp::Div => self.asm.divsd_xmm_xmm(dst_xmm, rr),
                            _ => unreachable!(),
                        }
                        self.asm.emit_f64_finite_check_xmm(dst_xmm);
                    } else {
                        self.emit_expr(scope, rhs)?;
                        self.asm.mov_r64_r64(RCX, RAX);
                        self.asm.load_slot(RAX, vs.val_slot);
                        self.asm.emit_f64_binop_arith(*op);
                        self.asm.store_slot(vs.val_slot, RAX);
                    }
                }
                IrStmt::SqrtF64 { src, out } => {
                    let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                    if let Some(&dst_xmm) = self.xmm_map.get(&vs.val_slot) {
                        let sr = self.emit_f64_expr_xmm(scope, src, 0, false)?;
                        self.asm.sqrtsd_xmm_xmm(dst_xmm, sr);
                        self.asm.emit_f64_finite_check_xmm(dst_xmm);
                    } else {
                        self.emit_expr(scope, src)?;
                        self.asm.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
                        self.asm.emit(&[0xF2, 0x0F, 0x51, 0xC0]);       // sqrtsd xmm0, xmm0
                        self.asm.emit(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
                        self.asm.emit_f64_finite_check_rax();
                        self.asm.store_slot(vs.val_slot, RAX);
                    }
                }
                IrStmt::NegF64 { target } => {
                    let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                        line: 0,
                        name: target.clone(),
                    })?;
                    self.load_var(RAX, vs.val_slot);
                    self.asm.mov_r64_imm64(RCX, 1u64 << 63);
                    self.asm.xor_r64_r64(RAX, RCX);
                    self.asm.emit_f64_finite_check_rax();
                    self.store_var(vs.val_slot, RAX);
                }
                IrStmt::U64ToF64 { src, out } => {
                    let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                    self.emit_expr(scope, src)?;
                    let high_lbl = self.fresh_label("u2f_hi");
                    let done_lbl = self.fresh_label("u2f_done");
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JS, &high_lbl);
                    self.asm.emit(&[0xF2, 0x48, 0x0F, 0x2A, 0xC0]); // cvtsi2sd xmm0, rax
                    self.asm.jmp(&done_lbl);
                    self.asm.label(high_lbl);
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.emit(&[0x48, 0xD1, 0xE9]); // shr rcx, 1
                    self.asm.and_r64_imm8(RAX, 1);
                    self.asm.or_r64_r64(RCX, RAX);
                    self.asm.emit(&[0xF2, 0x48, 0x0F, 0x2A, 0xC1]); // cvtsi2sd xmm0, rcx
                    self.asm.emit(&[0xF2, 0x0F, 0x58, 0xC0]);       // addsd xmm0, xmm0
                    self.asm.label(done_lbl);
                    if let Some(&dst_xmm) = self.xmm_map.get(&vs.val_slot) {
                        self.asm.movsd_xmm_xmm(dst_xmm, 0);
                    } else {
                        self.asm.emit(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
                        self.asm.store_slot(vs.val_slot, RAX);
                    }
                }
                IrStmt::F64ToU64 { src, out } => {
                    let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                    self.emit_expr(scope, src)?;
                    self.asm.emit_f64_finite_check_rax();
                    let nonneg_lbl = self.fresh_label("f2u_nn");
                    let high_lbl = self.fresh_label("f2u_hi");
                    let done_lbl = self.fresh_label("f2u_done");
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JNS, &nonneg_lbl);
                    // Negative: allow -0.0 -> 0, trap anything < 0.0
                    self.asm.mov_r64_r64(RCX, RAX);
                    self.asm.emit(&[0x48, 0xD1, 0xE1]); // shl rcx, 1
                    self.asm.test_r64_r64(RCX, RCX);
                    self.asm.jcc(CC_JNE, "__trap_math");
                    self.asm.xor_r64_r64(RAX, RAX);
                    self.asm.jmp(&done_lbl);
                    self.asm.label(nonneg_lbl);
                    self.asm.mov_r64_imm64(RCX, 0x43F0_0000_0000_0000_u64); // 2^64
                    self.asm.cmp_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JAE, "__trap_math");
                    self.asm.mov_r64_imm64(RCX, 0x43E0_0000_0000_0000_u64); // 2^63
                    self.asm.cmp_r64_r64(RAX, RCX);
                    self.asm.jcc(CC_JAE, &high_lbl);
                    self.asm.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
                    self.asm.emit(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]); // cvttsd2si rax, xmm0
                    self.asm.jmp(&done_lbl);
                    self.asm.label(high_lbl);
                    self.asm.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
                    self.asm.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC9]); // movq xmm1, rcx
                    self.asm.emit(&[0xF2, 0x0F, 0x5C, 0xC1]);       // subsd xmm0, xmm1
                    self.asm.emit(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]); // cvttsd2si rax, xmm0
                    self.asm.mov_r64_imm64(RCX, 1u64 << 63);
                    self.asm.or_r64_r64(RAX, RCX);
                    self.asm.label(done_lbl);
                    self.store_var(vs.val_slot, RAX);
                }
                IrStmt::LoadF64 { addr, out, .. } => {
                    let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                    self.emit_expr(scope, addr)?;
                    self.asm.emit_arena_bounds_check(8);
                    self.asm.emit(&[0x48, 0x8B, 0x00]); // mov rax, qword ptr [rax]
                    self.asm.emit_f64_finite_check_rax();
                    self.store_var(vs.val_slot, RAX);
                }
                IrStmt::StoreF64 { addr, val, .. } => {
                    self.emit_expr(scope, addr)?;
                    self.asm.push_r64(RAX);
                    self.emit_expr(scope, val)?;
                    self.asm.emit_f64_finite_check_rax();
                    self.asm.mov_r64_r64(R8, RAX);
                    self.asm.pop_r64(RAX);
                    self.asm.emit_arena_bounds_check(8);
                    self.asm.emit(&[0x4C, 0x89, 0x00]); // mov qword ptr [rax], r8
                }
                IrStmt::OutF64 { val, .. } => {
                    self.emit_expr(scope, val)?;
                    self.asm.mov_r64_r64(RDI, RAX);
                    self.asm.call("__rt_print_f64");
                }
                IrStmt::SealExit { code, .. } => {
                    self.emit_expr(scope, code)?;
                    self.asm.mov_r64_r64(RDI, RAX);
                    self.asm.mov_r64_imm64(RAX, 231);
                    self.asm.syscall();
                }
                IrStmt::Abort => {
                    self.asm.mov_r64_imm64(RDI, 1);
                    self.asm.mov_r64_imm64(RAX, 231);
                    self.asm.syscall();
                }
                IrStmt::Break => {
                    let end = self
                        .loop_ends
                        .last()
                        .expect("break validated inside looping")
                        .clone();
                    self.asm.jmp(end);
                }
                IrStmt::Looping { count, body, .. } => {
                    let mut info = LeafLoopInfo::default();
                    if self.reg_map.is_empty()
                        && self.xmm_map.is_empty()
                        && analyze_leaf_loop(body, &mut info)
                    {
                        self.emit_leaf_loop(scope, count, body, info)?;
                    } else {
                        let ctr_slot = self.alloc_slot()?;
                        let head = self.fresh_label("loop_head");
                        let end = self.fresh_label("loop_end");

                        self.emit_expr(scope, count)?;
                        self.asm.store_slot(ctr_slot, RAX);

                        self.asm.label(&head);
                        self.asm.load_slot(RAX, ctr_slot);
                        self.asm.test_r64_r64(RAX, RAX);
                        self.asm.jcc(CC_JE, &end);

                        // Hardware Step-Fuel decrement (shared across nested calls)
                        self.asm.sub_r64_imm8(R12, 1);
                        self.asm.jcc(CC_JC, "__trap_fuel");

                        self.asm.sub_r64_imm8(RAX, 1);
                        self.asm.store_slot(ctr_slot, RAX);

                        self.loop_ends.push(end.clone());
                        self.emit_stmts(scope, body)?;
                        self.loop_ends.pop();
                        self.asm.jmp(&head);
                        self.asm.label(&end);
                    }
                }
                IrStmt::If {
                    cond,
                    then_body,
                    else_body,
                } => {
                    // Branchless peephole for `if x <cmp> imm { add-val/sub-val !y of 1 }`:
                    //   xor ecx, ecx; cmp x, imm; set<cc> cl; add/sub y, rcx; jc __trap_math
                    // Exact unsigned CF semantics: when false, rcx == 0 so CF == 0 and y unchanged.
                    let branchless_done = if else_body.is_empty() && then_body.len() == 1 {
                        if let (
                            IrExpr::BinOp {
                                op:
                                    cmp_op @ (BinOp::Eq
                                    | BinOp::Ne
                                    | BinOp::Lt
                                    | BinOp::Le
                                    | BinOp::Gt
                                    | BinOp::Ge),
                                lhs,
                                rhs,
                                ..
                            },
                            IrStmt::AssignBinOp {
                                op: acc_op @ (BinOp::Add | BinOp::Sub),
                                target: y_name,
                                rhs: IrExpr::Int(1),
                            },
                        ) = (cond, &then_body[0])
                        {
                            if let (IrExpr::Var { name: x_name, .. }, IrExpr::Int(imm)) =
                                (lhs.as_ref(), rhs.as_ref())
                            {
                                let x_vs = scope.vars.get(x_name).ok_or_else(|| {
                                    CompileError::UndefinedIdent {
                                        line: 0,
                                        name: x_name.clone(),
                                    }
                                })?;
                                let y_vs = scope.vars.get(y_name).ok_or_else(|| {
                                    CompileError::UndefinedIdent {
                                        line: 0,
                                        name: y_name.clone(),
                                    }
                                })?;
                                if let (Some(&x_reg), Some(&y_reg)) = (
                                    self.reg_map.get(&x_vs.val_slot),
                                    self.reg_map.get(&y_vs.val_slot),
                                ) {
                                    let setcc_op2 = match cmp_op {
                                        BinOp::Eq => 0x94,
                                        BinOp::Ne => 0x95,
                                        BinOp::Lt => 0x92,
                                        BinOp::Le => 0x96,
                                        BinOp::Gt => 0x97,
                                        BinOp::Ge => 0x93,
                                        _ => unreachable!(),
                                    };
                                    self.asm.emit(&[0x31, 0xC9]); // xor ecx, ecx
                                    self.asm.cmp_r64_imm(x_reg, *imm);
                                    self.asm.emit(&[0x0F, setcc_op2, 0xC1]); // set<cc> cl
                                    match acc_op {
                                        BinOp::Add => self.asm.add_r64_r64(y_reg, RCX),
                                        BinOp::Sub => self.asm.sub_r64_r64(y_reg, RCX),
                                        _ => unreachable!(),
                                    }
                                    self.asm.jcc(CC_JC, "__trap_math");
                                    true
                                } else {
                                    false
                                }
                            } else {
                                false
                            }
                        } else {
                            false
                        }
                    } else {
                        false
                    };

                    if !branchless_done {
                        let else_lbl = self.fresh_label("if_else");
                        let end_lbl = if else_body.is_empty() {
                            else_lbl.clone()
                        } else {
                            self.fresh_label("if_end")
                        };
                        if let IrExpr::BinOp {
                            op:
                                op @ (BinOp::Eq
                                | BinOp::Ne
                                | BinOp::Lt
                                | BinOp::Le
                                | BinOp::Gt
                                | BinOp::Ge),
                            lhs,
                            rhs,
                            ..
                        } = cond
                        {
                            if expr_is_f64(lhs) && expr_is_f64(rhs) {
                                let lr = self.emit_f64_expr_xmm(scope, lhs, 0, true)?;
                                let rr = self.emit_f64_expr_xmm(scope, rhs, 1, true)?;
                                match op {
                                    BinOp::Gt => {
                                        self.asm.ucomisd_xmm_xmm(lr, rr);
                                        self.asm.jcc(CC_JBE, &else_lbl);
                                    }
                                    BinOp::Ge => {
                                        self.asm.ucomisd_xmm_xmm(lr, rr);
                                        self.asm.jcc(CC_JC, &else_lbl);
                                    }
                                    BinOp::Lt => {
                                        self.asm.ucomisd_xmm_xmm(rr, lr);
                                        self.asm.jcc(CC_JBE, &else_lbl);
                                    }
                                    BinOp::Le => {
                                        self.asm.ucomisd_xmm_xmm(rr, lr);
                                        self.asm.jcc(CC_JC, &else_lbl);
                                    }
                                    BinOp::Eq => {
                                        self.asm.ucomisd_xmm_xmm(lr, rr);
                                        self.asm.jcc(CC_JP, &else_lbl);
                                        self.asm.jcc(CC_JNE, &else_lbl);
                                    }
                                    BinOp::Ne => {
                                        let then_lbl = self.fresh_label("f64_ne_then");
                                        self.asm.ucomisd_xmm_xmm(lr, rr);
                                        self.asm.jcc(CC_JP, &then_lbl);
                                        self.asm.jcc(CC_JE, &else_lbl);
                                        self.asm.label(&then_lbl);
                                    }
                                    _ => unreachable!(),
                                }
                            } else if let (IrExpr::Var { name, .. }, IrExpr::Int(imm)) =
                                (lhs.as_ref(), rhs.as_ref())
                            {
                                let vs = scope.vars.get(name).ok_or_else(|| {
                                    CompileError::UndefinedIdent {
                                        line: 0,
                                        name: name.clone(),
                                    }
                                })?;
                                let cmp_reg = self.reg_map.get(&vs.val_slot).copied().unwrap_or(RAX);
                                if cmp_reg == RAX {
                                    self.asm.load_slot(RAX, vs.val_slot);
                                }
                                self.asm.cmp_r64_imm(cmp_reg, *imm);
                                let inv_cc = match op {
                                    BinOp::Eq => CC_JNE,
                                    BinOp::Ne => CC_JE,
                                    BinOp::Lt => CC_JAE,
                                    BinOp::Le => CC_JA,
                                    BinOp::Gt => CC_JBE,
                                    BinOp::Ge => CC_JC,
                                    _ => unreachable!(),
                                };
                                self.asm.jcc(inv_cc, &else_lbl);
                            } else {
                                self.emit_expr(scope, cond)?;
                                self.asm.test_r64_r64(RAX, RAX);
                                self.asm.jcc(CC_JE, &else_lbl);
                            }
                        } else {
                            self.emit_expr(scope, cond)?;
                            self.asm.test_r64_r64(RAX, RAX);
                            self.asm.jcc(CC_JE, &else_lbl);
                        }
                        self.emit_stmts(scope, then_body)?;
                        if !else_body.is_empty() {
                            self.asm.jmp(&end_lbl);
                            self.asm.label(else_lbl);
                            self.emit_stmts(scope, else_body)?;
                        }
                        self.asm.label(end_lbl);
                    }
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
                    let present_slot = vs.present_slot.expect("OptRaw present slot");
                    let else_lbl = self.fresh_label("ifno_else");
                    let end_lbl = self.fresh_label("ifno_end");
                    self.asm.load_slot(RAX, present_slot);
                    self.asm.test_r64_r64(RAX, RAX);
                    self.asm.jcc(CC_JNE, &else_lbl); // present != 0 -> skip `if no` branch
                    self.emit_stmts(scope, then_body)?;
                    self.asm.jmp(&end_lbl);
                    self.asm.label(else_lbl);
                    self.emit_stmts(scope, else_body)?;
                    self.asm.label(end_lbl);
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
                        self.asm.push_r64(RAX);
                    }
                    if let Some(b) = in2_arg {
                        self.emit_expr(scope, b)?;
                        self.asm.mov_r64_r64(R8, RAX);
                    }
                    if in_arg.is_some() {
                        self.asm.pop_r64(RDI);
                    }
                    let mut_slot = if let Some(m) = mut_arg {
                        let vs = *scope.vars.get(m).ok_or_else(|| CompileError::UndefinedIdent {
                            line: 0,
                            name: m.clone(),
                        })?;
                        self.asm.load_slot(RSI, vs.val_slot);
                        Some(vs.val_slot)
                    } else {
                        None
                    };
                    self.asm.call(format!("__fn_{verb}"));
                    if let Some(ms) = mut_slot {
                        self.asm.store_slot(ms, RDX);
                    }
                    if let Some(d) = out_arg {
                        let vs = self.get_or_alloc_var(scope, d, ValueType::U64)?;
                        self.asm.store_slot(vs.val_slot, RAX);
                    }
                }
                other => {
                    return Err(CompileError::UnsupportedInBackend {
                        line: 0,
                        backend: "emit-x64",
                        feature: format!("{other:?}"),
                    });
                }
        }
        Ok(())
    }

    fn emit_fn(&mut self, f: &IrFn) -> Result<(), CompileError> {
        let mut scope = Scope::default();
        self.asm.label(format!("__fn_{}", f.name));

        if let Some((name, _)) = &f.params.in_param {
            let vs = self.get_or_alloc_var(&mut scope, name, ValueType::U64)?;
            self.asm.store_slot(vs.val_slot, RDI);
        }
        if let Some((name, _)) = &f.params.in2_param {
            let vs = self.get_or_alloc_var(&mut scope, name, ValueType::U64)?;
            self.asm.store_slot(vs.val_slot, R8);
        }
        let mut_slot = if let Some((name, _)) = &f.params.mut_param {
            let vs = self.get_or_alloc_var(&mut scope, name, ValueType::U64)?;
            self.asm.store_slot(vs.val_slot, RSI);
            Some(vs.val_slot)
        } else {
            None
        };
        let out_slot = if let Some((name, _)) = &f.params.out_param {
            let vs = self.get_or_alloc_var(&mut scope, name, ValueType::U64)?;
            self.asm.xor_r64_r64(RAX, RAX);
            self.asm.store_slot(vs.val_slot, RAX);
            Some(vs.val_slot)
        } else {
            None
        };

        for d in &f.local_decls {
            let vs = self.get_or_alloc_var(&mut scope, &d.name, d.ty)?;
            self.asm.xor_r64_r64(RAX, RAX);
            self.asm.store_slot(vs.val_slot, RAX);
            if let Some(ps) = vs.present_slot {
                self.asm.store_slot(ps, RAX);
            }
        }

        self.emit_stmts(&mut scope, &f.body)?;

        if let Some(s) = out_slot {
            self.asm.load_slot(RAX, s);
        }
        if let Some(s) = mut_slot {
            self.asm.load_slot(RDX, s);
        }
        self.asm.ret();
        Ok(())
    }
}

pub fn emit_elf64(prog: &IrProgram) -> Result<CompileArtifact, CompileError> {
    let arena_size = if prog.arena_size == 0 {
        DEFAULT_ARENA_SIZE
    } else {
        prog.arena_size
    };
    validate_arena_size(arena_size).map_err(|msg| CompileError::Parse { line: 0, msg })?;
    let arena_end = ARENA_BASE + arena_size;
    let uses_ffi = prog
        .decls
        .iter()
        .any(|d| d.class == ResourceClass::Cap && d.ty == ValueType::Ffi);

    let mut cg = X64Codegen::new();
    let mut entry_scope = Scope::default();

    for d in &prog.decls {
        if d.class != ResourceClass::Cap {
            let _ = cg.get_or_alloc_var(&mut entry_scope, &d.name, d.ty)?;
        }
    }

    // Boot prologue: dedicated invariant registers.
    // Save Linux's initial rsp (pointing to argc/argv) BEFORE touching rsp!
    cg.asm.mov_r64_imm64(RBX, VAR_BASE);
    cg.asm.store_slot(INIT_RSP_SLOT, RSP);
    cg.asm.mov_r64_imm64(R12, 1_000);
    cg.asm.mov_r64_imm64(R13, ARENA_BASE);
    cg.asm.mov_r64_imm64(R14, arena_end);

    cg.emit_stmts(&mut entry_scope, &prog.stmts)?;

    // Clean exit(0)
    cg.asm.mov_r64_imm64(RDI, 0);
    cg.asm.mov_r64_imm64(RAX, SYS_EXIT_GROUP);
    cg.asm.syscall();

    for f in &prog.fns {
        cg.emit_fn(f)?;
    }

    cg.asm.emit_runtime();

    let elf = if uses_ffi {
        cg.asm.build_dynamic_elf64(arena_size)
    } else {
        cg.asm.build_elf64(arena_size)
    };

    Ok(CompileArtifact {
        elf,
        stats: prog.stats,
    })
}
