#![forbid(unsafe_code)]

use std::collections::BTreeMap;

use crate::ast::{BinOp, CompileError, ResourceClass, ValueType};
use crate::emit_x64::{magic_u64, validate_arena_size, ARENA_HEADER_SIZE, DEFAULT_ARENA_SIZE};
use crate::ir::{IrExpr, IrFn, IrProgram, IrStmt, MemWidth};

// ============================================================================
// 1. Static W^X PE32+ Virtual Memory Layout (Windows x86-64 / AMD64)
//    - Section 0: .text   (0x6000_0020: CNT_CODE | MEM_EXECUTE | MEM_READ)
//    - Section 1: .rdata  (0x4000_0040: CNT_INITIALIZED_DATA | MEM_READ)
//    - Section 2: .idata  (0xC000_0040: CNT_INITIALIZED_DATA | MEM_READ | MEM_WRITE — IAT)
//    - Section 3: .bss    (0xC000_0080: CNT_UNINITIALIZED_DATA | MEM_READ | MEM_WRITE, raw=0)
// ============================================================================

const PE_IMAGE_BASE: u64 = 0x0000_0001_4000_0000;
const SECTION_ALIGN: u64 = 0x1000;
const FILE_ALIGN: u64 = 0x0200;
const DOS_HEADER_SIZE: u64 = 0x40;
const COFF_HEADER_SIZE: u64 = 20;
const OPT_HEADER_SIZE: u64 = 240;
const SECTION_HEADER_SIZE: u64 = 40;
const SECTION_COUNT: u16 = 4;
const HEADERS_SIZE: u64 = FILE_ALIGN; // 0x40 + 4 + 20 + 240 + 4*40 = 0x1E8 <= 0x200

const IMAGE_FILE_MACHINE_AMD64: u16 = 0x8664;
const IMAGE_FILE_EXECUTABLE_IMAGE: u16 = 0x0002;
const IMAGE_FILE_LARGE_ADDRESS_AWARE: u16 = 0x0020;
const IMAGE_PE32_PLUS_MAGIC: u16 = 0x020B;
const IMAGE_SUBSYSTEM_WINDOWS_CUI: u16 = 3;
const IMAGE_DLLCHARACTERISTICS_NX_COMPAT: u16 = 0x0100;

const SCN_TEXT: u32 = 0x6000_0020;
const SCN_RDATA: u32 = 0x4000_0040;
const SCN_IDATA: u32 = 0xC000_0040;
const SCN_BSS: u32 = 0xC000_0080;

const MAX_SLOTS: usize = 4096;
const STDOUT_HANDLE_SLOT: usize = MAX_SLOTS; // 0x8000
const STDERR_HANDLE_SLOT: usize = MAX_SLOTS + 1; // 0x8008
const STDIN_HANDLE_SLOT: usize = MAX_SLOTS + 2; // 0x8010
const ARGC_SLOT: usize = MAX_SLOTS + 3; // 0x8018
const QPC_FREQ_SLOT: usize = MAX_SLOTS + 4; // 0x8020
const QPC_START_SLOT: usize = MAX_SLOTS + 5; // 0x8028

const MAX_WIN_ARGS: usize = 64;
const ARGV_PTRS_OFF: u64 = 0x8100; // 64 * 8 = 0x200 bytes (0x8100..0x8300)
const ARGV_LENS_OFF: u64 = 0x8300; // 64 * 8 = 0x200 bytes (0x8300..0x8500)
const ARGV_STR_BUF_OFF: u64 = 0x8500; // 0x0B00 = 2816 bytes (0x8500..0x9000)

// Windows kernel32.dll constants
const STD_INPUT_HANDLE: u64 = (-10i32) as u32 as u64;
const STD_OUTPUT_HANDLE: u64 = (-11i32) as u32 as u64;
const STD_ERROR_HANDLE: u64 = (-12i32) as u32 as u64;
const GENERIC_READ: u64 = 0x8000_0000;
const GENERIC_WRITE: u64 = 0x4000_0000;
const FILE_SHARE_READ: u64 = 0x0000_0001;
const FILE_SHARE_READ_WRITE: u64 = 0x0000_0003;
const CREATE_ALWAYS: u64 = 2;
const OPEN_EXISTING: u64 = 3;
const FILE_ATTRIBUTE_NORMAL: u64 = 0x0000_0080;

// Imported functions from kernel32.dll (IAT slot order)
const IMPORT_NAMES: [&str; 9] = [
    "GetStdHandle",
    "WriteFile",
    "ReadFile",
    "CreateFileA",
    "CloseHandle",
    "GetCommandLineA",
    "QueryPerformanceCounter",
    "QueryPerformanceFrequency",
    "ExitProcess",
];
const IMP_GET_STD_HANDLE: usize = 0;
const IMP_WRITE_FILE: usize = 1;
const IMP_READ_FILE: usize = 2;
const IMP_CREATE_FILE_A: usize = 3;
const IMP_CLOSE_HANDLE: usize = 4;
const IMP_GET_COMMAND_LINE_A: usize = 5;
const IMP_QUERY_PERFORMANCE_COUNTER: usize = 6;
const IMP_QUERY_PERFORMANCE_FREQUENCY: usize = 7;
const IMP_EXIT_PROCESS: usize = 8;

// Physical x86-64 register indices
const RAX: u8 = 0;
const RCX: u8 = 1;
const RDX: u8 = 2;
const RBX: u8 = 3; // Invariant: VAR_BASE (start of .bss)
const RSP: u8 = 4;
const RBP: u8 = 5;
const RSI: u8 = 6;
const RDI: u8 = 7;
const R8: u8 = 8;
const R9: u8 = 9;
const R10: u8 = 10;
const R11: u8 = 11;
const R12: u8 = 12; // Invariant: Step Fuel (I-8)
const R13: u8 = 13; // Invariant: ARENA_PTR (I-6)
const R14: u8 = 14; // Invariant: ARENA_END

// Two-byte conditional jump opcodes (`0F <cc> rel32`)
const CC_JC: u8 = 0x82; // Carry / unsigned below
const CC_JAE: u8 = 0x83; // Unsigned above or equal / no carry
const CC_JE: u8 = 0x84; // Equal / zero
const CC_JNE: u8 = 0x85; // Not equal / non-zero
const CC_JBE: u8 = 0x86; // Unsigned below or equal
const CC_JA: u8 = 0x87; // Unsigned above
const CC_JS: u8 = 0x88; // Sign / negative
const CC_JNS: u8 = 0x89; // Not sign / non-negative

#[inline]
const fn align_up(val: u64, align: u64) -> u64 {
    (val + align - 1) & !(align - 1)
}

const fn mem_width_bytes(w: MemWidth) -> u8 {
    match w {
        MemWidth::U8 => 1,
        MemWidth::U32 => 4,
        MemWidth::U64 => 8,
    }
}

fn expr_is_f64(expr: &IrExpr) -> bool {
    matches!(expr, IrExpr::Float(_))
        || matches!(expr, IrExpr::Var { ty: ValueType::F64, .. })
        || matches!(expr, IrExpr::BinOp { ty: ValueType::F64, .. })
}

// ============================================================================
// 2. Raw x86-64 Machine-Code Assembler & 4-Section W^X PE32+ Emitter
// ============================================================================

struct Win64Emitter {
    code: Vec<u8>,
    rodata: Vec<u8>,
    labels: BTreeMap<String, usize>,
    rel_fixups: Vec<(usize, String)>,
    rodata_rip_fixups: Vec<(usize, usize)>,
    iat_rip_fixups: Vec<(usize, usize)>,
    bss_rip_fixups: Vec<(usize, u64)>,
}

impl Win64Emitter {
    fn new() -> Self {
        Self {
            code: Vec::new(),
            rodata: Vec::new(),
            labels: BTreeMap::new(),
            rel_fixups: Vec::new(),
            rodata_rip_fixups: Vec::new(),
            iat_rip_fixups: Vec::new(),
            bss_rip_fixups: Vec::new(),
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

    /// `lea reg, [rip + disp32]` targeting `.rodata + ro_off`.
    fn lea_r64_rodata(&mut self, reg: u8, ro_off: usize) {
        let rex = 0x48 | if reg >= 8 { 4 } else { 0 };
        let modrm = ((reg & 7) << 3) | 0x05;
        self.emit(&[rex, 0x8D, modrm]);
        self.rodata_rip_fixups.push((self.code.len(), ro_off));
        self.emit(&[0u8; 4]);
    }

    /// `lea reg, [rip + disp32]` targeting `.bss + bss_off`.
    fn lea_r64_bss(&mut self, reg: u8, bss_off: u64) {
        let rex = 0x48 | if reg >= 8 { 4 } else { 0 };
        let modrm = ((reg & 7) << 3) | 0x05;
        self.emit(&[rex, 0x8D, modrm]);
        self.bss_rip_fixups.push((self.code.len(), bss_off));
        self.emit(&[0u8; 4]);
    }

    /// `call qword ptr [rip + disp32]` targeting `.idata` IAT slot.
    fn call_iat(&mut self, iat_slot: usize) {
        self.emit(&[0xFF, 0x15]);
        self.iat_rip_fixups.push((self.code.len(), iat_slot));
        self.emit(&[0u8; 4]);
    }

    /// Aligns `rsp` to 16 bytes and allocates `frame_size` bytes (>= 32, multiple of 16)
    /// for Windows x64 shadow space + stack arguments.
    fn win_call_begin(&mut self, frame_size: u8) {
        debug_assert!(frame_size >= 32 && frame_size.is_multiple_of(16));
        self.push_r64(RBP);
        self.mov_r64_r64(RBP, RSP);
        self.emit(&[0x48, 0x83, 0xE4, 0xF0]); // and rsp, -16
        self.emit(&[0x48, 0x83, 0xEC, frame_size]); // sub rsp, frame_size
    }

    fn win_call_end(&mut self) {
        self.mov_r64_r64(RSP, RBP);
        self.pop_r64(RBP);
    }

    fn mov_r64_imm64(&mut self, reg: u8, imm: u64) {
        if imm <= 0xFFFF_FFFF {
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

    fn lea_arena_base(&mut self, dst: u8) {
        let rex = 0x48 | if dst >= 8 { 4 } else { 0 };
        let modrm = 0x80 | ((dst & 7) << 3) | RBX;
        self.emit(&[rex, 0x8D, modrm]);
        self.emit(&(ARENA_HEADER_SIZE as i32).to_le_bytes());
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

    fn add_rax_imm_checked(&mut self, imm: u64) {
        if imm == 0 {
            return;
        }
        if imm <= 127 {
            self.add_r64_imm8(RAX, imm as u8);
        } else if imm <= i32::MAX as u64 {
            self.emit(&[0x48, 0x05]);
            self.emit(&(imm as u32).to_le_bytes());
        } else {
            self.mov_r64_imm64(RCX, imm);
            self.add_r64_r64(RAX, RCX);
        }
        self.jcc(CC_JC, "__trap_math");
    }

    fn sub_rax_imm_checked(&mut self, imm: u64) {
        if imm == 0 {
            return;
        }
        if imm <= 127 {
            self.sub_r64_imm8(RAX, imm as u8);
        } else if imm <= i32::MAX as u64 {
            self.emit(&[0x48, 0x2D]);
            self.emit(&(imm as u32).to_le_bytes());
        } else {
            self.mov_r64_imm64(RCX, imm);
            self.sub_r64_r64(RAX, RCX);
        }
        self.jcc(CC_JC, "__trap_math");
    }

    fn cmp_r64_r64(&mut self, a: u8, b: u8) {
        let rex = 0x48 | if b >= 8 { 4 } else { 0 } | if a >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | ((b & 7) << 3) | (a & 7);
        self.emit(&[rex, 0x39, modrm]);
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
            let scratch = if reg == RCX { R11 } else { RCX };
            self.mov_r64_imm64(scratch, imm);
            self.cmp_r64_r64(reg, scratch);
        }
    }

    fn test_r64_r64(&mut self, a: u8, b: u8) {
        let rex = 0x48 | if b >= 8 { 4 } else { 0 } | if a >= 8 { 1 } else { 0 };
        let modrm = 0xC0 | ((b & 7) << 3) | (a & 7);
        self.emit(&[rex, 0x85, modrm]);
    }

    fn setcc_rax(&mut self, setcc_op2: u8) {
        self.emit(&[0x0F, setcc_op2, 0xC0]);
        self.emit(&[0x48, 0x0F, 0xB6, 0xC0]);
    }

    fn imul_rdx_imm(&mut self, imm: u64) {
        if imm <= 127 {
            self.emit(&[0x48, 0x6B, 0xD2, imm as u8]);
        } else if imm <= i32::MAX as u64 {
            self.emit(&[0x48, 0x69, 0xD2]);
            self.emit(&(imm as u32).to_le_bytes());
        } else {
            self.mov_r64_imm64(RCX, imm);
            self.emit(&[0x48, 0x0F, 0xAF, 0xD1]); // imul rdx, rcx
        }
    }

    fn emit_mul_const_checked(&mut self, d: u64) {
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
            self.shl_r64_imm8(RAX, k);
            return;
        }
        if let Some(dp1) = d.checked_add(1) {
            if dp1.is_power_of_two() {
                let k = dp1.trailing_zeros() as u8;
                self.mov_r64_r64(R8, RAX);
                self.mov_r64_imm64(RCX, u64::MAX / d);
                self.cmp_r64_r64(RAX, RCX);
                self.jcc(CC_JA, "__trap_math");
                self.shl_r64_imm8(RAX, k);
                self.sub_r64_r64(RAX, R8);
                return;
            }
        }
        self.mov_r64_imm64(RCX, d);
        self.mul_rcx_checked();
    }

    fn emit_div_rem_const(&mut self, is_rem: bool, d: u64) {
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
            self.mov_r64_imm64(RCX, d);
            self.cmp_r64_r64(RAX, RCX);
            if is_rem {
                self.mov_r64_r64(RDX, RAX);
                self.sub_r64_r64(RDX, RCX);
                self.emit(&[0x48, 0x0F, 0x43, 0xC2]); // cmovae rax, rdx
            } else {
                self.setcc_rax(0x93);
            }
            return;
        }

        let m = magic_u64(d);
        if is_rem || m.add {
            self.mov_r64_r64(R8, RAX);
        }
        self.mov_r64_imm64(RCX, m.magic);
        self.emit(&[0x48, 0xF7, 0xE1]); // mul rcx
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
        self.emit(&[0x48, 0xF7, 0xE1]); // mul rcx
        self.jcc(CC_JC, "__trap_math");
    }

    fn div_rcx_checked(&mut self) {
        self.test_r64_r64(RCX, RCX);
        self.jcc(CC_JE, "__trap_math");
        self.xor_r64_r64(RDX, RDX);
        self.emit(&[0x48, 0xF7, 0xF1]); // div rcx
    }

    fn emit_arena_bounds_check(&mut self, width: u8) {
        // Expects addr in RAX. Preserves RAX. Clobbers RCX, RDX.
        // Invariant I-2: ARENA_BASE <= addr && addr + width <= r13.
        self.lea_arena_base(RCX);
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
        self.lea_arena_base(R9);
        self.cmp_r64_r64(RAX, R9);
        self.jcc(CC_JC, "__trap_oob");
        self.mov_r64_r64(RDX, RAX);
        self.add_r64_r64(RDX, RCX);
        self.jcc(CC_JC, "__trap_oob");
        self.cmp_r64_r64(RDX, R13);
        self.jcc(CC_JA, "__trap_oob");
    }

    fn emit_f64_finite_check_rax(&mut self) {
        // Traps with exit 101 (__trap_math) if IEEE-754 exponent == 0x7FF (NaN or ±Inf).
        self.mov_r64_r64(RCX, RAX);
        self.emit(&[0x48, 0xC1, 0xE9, 0x34]); // shr rcx, 52
        self.emit(&[0x81, 0xE1, 0xFF, 0x07, 0x00, 0x00]); // and ecx, 0x7FF
        self.emit(&[0x81, 0xF9, 0xFF, 0x07, 0x00, 0x00]); // cmp ecx, 0x7FF
        self.jcc(CC_JE, "__trap_math");
    }

    fn emit_f64_binop_arith(&mut self, op: BinOp) {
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
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC9]); // movq xmm1, rcx
        match op {
            BinOp::Gt => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC1]); // ucomisd xmm0, xmm1
                self.setcc_rax(0x97); // seta
            }
            BinOp::Ge => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC1]);
                self.setcc_rax(0x93); // setae
            }
            BinOp::Lt => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC8]); // ucomisd xmm1, xmm0
                self.setcc_rax(0x97);
            }
            BinOp::Le => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC8]);
                self.setcc_rax(0x93);
            }
            BinOp::Eq => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC1]);
                self.emit(&[0x0F, 0x94, 0xC0]); // sete al
                self.emit(&[0x0F, 0x9B, 0xC1]); // setnp cl
                self.emit(&[0x20, 0xC8]); // and al, cl
                self.emit(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
            }
            BinOp::Ne => {
                self.emit(&[0x66, 0x0F, 0x2E, 0xC1]);
                self.emit(&[0x0F, 0x95, 0xC0]); // setne al
                self.emit(&[0x0F, 0x9A, 0xC1]); // setp cl
                self.emit(&[0x08, 0xC8]); // or al, cl
                self.emit(&[0x0F, 0xB6, 0xC0]); // movzx eax, al
            }
            _ => unreachable!(),
        }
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

    fn emit_win_exit(&mut self) {
        // Exit code in RCX. Never returns.
        self.win_call_begin(32);
        self.call_iat(IMP_EXIT_PROCESS);
        self.win_call_end();
        self.emit(&[0xCC]); // int3 unreachable guard
    }

    fn emit_runtime(&mut self) {
        // 1. __rt_write_handle(rcx = handle, rdx = buf_ptr, r8 = len_u32)
        //    Loops/calls WriteFile(handle, buf_ptr, len, &written, NULL).
        self.label("__rt_write_handle");
        self.win_call_begin(48);
        self.emit(&[0xC7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00]); // dword [rsp+0x28] = 0 (written)
        self.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // qword [rsp+0x20] = NULL
        self.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x28]); // lea r9, [rsp+0x28]
        self.call_iat(IMP_WRITE_FILE);
        self.win_call_end();
        self.ret();

        // 2. __rt_write_stdout(rdx = buf_ptr, r8 = len)
        self.label("__rt_write_stdout");
        self.load_slot(RCX, STDOUT_HANDLE_SLOT);
        self.jmp("__rt_write_handle");

        // 3. __rt_write_stderr(rdx = buf_ptr, r8 = len)
        self.label("__rt_write_stderr");
        self.load_slot(RCX, STDERR_HANDLE_SLOT);
        self.jmp("__rt_write_handle");

        // 4. __rt_print_u64(rcx = val)
        self.label("__rt_print_u64");
        self.emit(&[0x48, 0x83, 0xEC, 0x28]); // sub rsp, 40
        self.emit(&[0x48, 0x8D, 0x74, 0x24, 0x20]); // lea rsi, [rsp + 32]
        self.emit(&[0x48, 0xFF, 0xCE]); // dec rsi
        self.emit(&[0xC6, 0x06, 0x0A]); // mov byte ptr [rsi], '\n'
        self.mov_r64_r64(RAX, RCX);
        self.mov_r64_imm64(R8, 10);
        let digit_loop = self.pc();
        self.xor_r64_r64(RDX, RDX);
        self.emit(&[0x49, 0xF7, 0xF0]); // div r8
        self.emit(&[0x80, 0xC2, 0x30]); // add dl, '0'
        self.emit(&[0x48, 0xFF, 0xCE]); // dec rsi
        self.emit(&[0x88, 0x16]); // mov byte ptr [rsi], dl
        self.test_r64_r64(RAX, RAX);
        let rel = (digit_loop as isize - (self.pc() as isize + 2)) as i8;
        self.emit(&[0x75, rel as u8]); // jnz digit_loop
        self.emit(&[0x4C, 0x8D, 0x44, 0x24, 0x20]); // lea r8, [rsp + 32]
        self.sub_r64_r64(R8, RSI); // r8 = len
        self.mov_r64_r64(RDX, RSI); // rdx = ptr
        self.call("__rt_write_stdout");
        self.emit(&[0x48, 0x83, 0xC4, 0x28]); // add rsp, 40
        self.ret();

        // 5. __rt_print_f64(rcx = f64_bits) — 64-byte stack frame, pure SSE2
        self.label("__rt_print_f64");
        self.emit(&[0x48, 0x83, 0xEC, 0x40]); // sub rsp, 64
        self.mov_r64_r64(RAX, RCX);
        self.emit_f64_finite_check_rax();
        self.mov_r64_r64(R9, RAX);
        self.emit(&[0x49, 0xC1, 0xE9, 0x3F]); // shr r9, 63 (sign bit)
        self.mov_r64_imm64(RCX, 0x7FFF_FFFF_FFFF_FFFF);
        self.and_r64_r64(RAX, RCX);
        self.test_r64_r64(RAX, RAX);
        self.emit(&[0x75, 0x00]); // jnz skip_zero_sign
        let zero_sign_fix = self.pc() - 1;
        self.xor_r64_r64(R9, R9);
        let skip_zero_sign = self.pc();
        self.code[zero_sign_fix] = (skip_zero_sign - (zero_sign_fix + 1)) as u8;
        self.mov_r64_imm64(RCX, 0x43E0_0000_0000_0000_u64); // 2^63
        self.cmp_r64_r64(RAX, RCX);
        self.jcc(CC_JAE, "__trap_math");
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
        self.emit(&[0xF2, 0x4C, 0x0F, 0x2C, 0xC0]); // cvttsd2si r8, xmm0
        self.emit(&[0xF2, 0x49, 0x0F, 0x2A, 0xC8]); // cvtsi2sd xmm1, r8
        self.emit(&[0xF2, 0x0F, 0x5C, 0xC1]); // subsd xmm0, xmm1
        self.mov_r64_imm64(RCX, 1_000_000.0_f64.to_bits());
        self.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC9]); // movq xmm1, rcx
        self.emit(&[0xF2, 0x0F, 0x59, 0xC1]); // mulsd xmm0, xmm1
        self.emit(&[0xF2, 0x4C, 0x0F, 0x2C, 0xD0]); // cvttsd2si r10, xmm0
        self.mov_r64_imm64(RCX, 999_999);
        self.cmp_r64_r64(R10, RCX);
        self.emit(&[0x76, 0x03]); // jbe +3
        self.mov_r64_r64(R10, RCX);
        self.emit(&[0x48, 0x8D, 0x74, 0x24, 0x38]); // lea rsi, [rsp + 56]
        self.emit(&[0x48, 0xFF, 0xCE]); // dec rsi
        self.emit(&[0xC6, 0x06, 0x0A]); // mov byte ptr [rsi], '\n'
        self.mov_r64_r64(RAX, R10);
        self.mov_r64_imm64(R10, 10);
        self.mov_r64_imm64(R11, 6);
        let frac_loop = self.pc();
        self.xor_r64_r64(RDX, RDX);
        self.emit(&[0x49, 0xF7, 0xF2]); // div r10
        self.emit(&[0x80, 0xC2, 0x30]); // add dl, '0'
        self.emit(&[0x48, 0xFF, 0xCE]); // dec rsi
        self.emit(&[0x88, 0x16]); // mov byte ptr [rsi], dl
        self.emit(&[0x49, 0xFF, 0xCB]); // dec r11
        let frel = (frac_loop as isize - (self.pc() as isize + 2)) as i8;
        self.emit(&[0x75, frel as u8]);
        self.emit(&[0x48, 0xFF, 0xCE]); // dec rsi
        self.emit(&[0xC6, 0x06, b'.']); // mov byte ptr [rsi], '.'
        self.mov_r64_r64(RAX, R8);
        let int_loop = self.pc();
        self.xor_r64_r64(RDX, RDX);
        self.emit(&[0x49, 0xF7, 0xF2]); // div r10
        self.emit(&[0x80, 0xC2, 0x30]); // add dl, '0'
        self.emit(&[0x48, 0xFF, 0xCE]); // dec rsi
        self.emit(&[0x88, 0x16]); // mov byte ptr [rsi], dl
        self.test_r64_r64(RAX, RAX);
        let irel = (int_loop as isize - (self.pc() as isize + 2)) as i8;
        self.emit(&[0x75, irel as u8]);
        self.test_r64_r64(R9, R9);
        self.emit(&[0x74, 0x06]); // jz +6
        self.emit(&[0x48, 0xFF, 0xCE]); // dec rsi
        self.emit(&[0xC6, 0x06, b'-']); // mov byte ptr [rsi], '-'
        self.emit(&[0x4C, 0x8D, 0x44, 0x24, 0x38]); // lea r8, [rsp + 56]
        self.sub_r64_r64(R8, RSI); // len
        self.mov_r64_r64(RDX, RSI); // ptr
        self.call("__rt_write_stdout");
        self.emit(&[0x48, 0x83, 0xC4, 0x40]); // add rsp, 64
        self.ret();

        // 6. __rt_zong_rax(rax) -> rax = reverse_low_6_bits(rax)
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

        // 7. __rt_parse_cmdline(): calls GetCommandLineA and splits into ARGV_PTRS/LENS/STR_BUF
        self.label("__rt_parse_cmdline");
        self.win_call_begin(32);
        self.call_iat(IMP_GET_COMMAND_LINE_A);
        self.win_call_end();
        self.mov_r64_r64(RSI, RAX); // src cursor
        self.xor_r64_r64(R8, R8); // argc = 0
        self.emit(&[0x48, 0x8D, 0xBB]); // lea rdi, [rbx + ARGV_STR_BUF_OFF]
        self.emit(&(ARGV_STR_BUF_OFF as i32).to_le_bytes());
        self.lea_arena_base(R9); // r9 = rbx + 0x9000 (end of str buffer)

        self.label("__cmd_outer");
        // Skip spaces and tabs
        self.emit(&[0x0F, 0xB6, 0x06]); // movzx eax, byte ptr [rsi]
        self.emit(&[0x84, 0xC0]); // test al, al
        self.jcc(CC_JE, "__cmd_done");
        self.emit(&[0x3C, b' ']); // cmp al, ' '
        self.jcc(CC_JE, "__cmd_skip");
        self.emit(&[0x3C, b'\t']); // cmp al, '\t'
        self.jcc(CC_JE, "__cmd_skip");
        self.jmp("__cmd_arg_start");
        self.label("__cmd_skip");
        self.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
        self.jmp("__cmd_outer");

        self.label("__cmd_arg_start");
        self.cmp_r64_imm(R8, MAX_WIN_ARGS as u64);
        self.jcc(CC_JAE, "__cmd_done");
        // argv_ptrs[r8] = rdi
        self.emit(&[0x4A, 0x89, 0xBC, 0xC3]); // mov [rbx + r8*8 + ARGV_PTRS_OFF], rdi
        self.emit(&(ARGV_PTRS_OFF as i32).to_le_bytes());
        self.mov_r64_r64(R10, RDI); // arg start
        self.xor_r64_r64(R11, R11); // in_quotes = 0

        self.label("__cmd_char");
        self.emit(&[0x0F, 0xB6, 0x06]); // movzx eax, byte ptr [rsi]
        self.emit(&[0x84, 0xC0]); // test al, al
        self.jcc(CC_JE, "__cmd_arg_end");
        // Handle \" escape
        self.emit(&[0x3C, b'\\']);
        self.jcc(CC_JNE, "__cmd_not_bs");
        self.emit(&[0x80, 0x7E, 0x01, b'"']); // cmp byte ptr [rsi + 1], '"'
        self.jcc(CC_JNE, "__cmd_not_bs");
        self.emit(&[0x48, 0x83, 0xC6, 0x02]); // add rsi, 2
        self.mov_r64_r64(RCX, R9);
        self.sub_r64_imm8(RCX, 1);
        self.cmp_r64_r64(RDI, RCX);
        self.jcc(CC_JAE, "__trap_oob");
        self.emit(&[0xC6, 0x07, b'"']); // mov byte ptr [rdi], '"'
        self.emit(&[0x48, 0xFF, 0xC7]); // inc rdi
        self.jmp("__cmd_char");

        self.label("__cmd_not_bs");
        self.emit(&[0x3C, b'"']);
        self.jcc(CC_JNE, "__cmd_not_quote");
        self.xor_r64_imm8(R11, 1);
        self.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
        self.jmp("__cmd_char");

        self.label("__cmd_not_quote");
        self.test_r64_r64(R11, R11);
        self.jcc(CC_JNE, "__cmd_emit_ch");
        self.emit(&[0x3C, b' ']);
        self.jcc(CC_JE, "__cmd_arg_end");
        self.emit(&[0x3C, b'\t']);
        self.jcc(CC_JE, "__cmd_arg_end");

        self.label("__cmd_emit_ch");
        self.mov_r64_r64(RCX, R9);
        self.sub_r64_imm8(RCX, 1);
        self.cmp_r64_r64(RDI, RCX);
        self.jcc(CC_JAE, "__trap_oob");
        self.emit(&[0x88, 0x07]); // mov byte ptr [rdi], al
        self.emit(&[0x48, 0xFF, 0xC7]); // inc rdi
        self.emit(&[0x48, 0xFF, 0xC6]); // inc rsi
        self.jmp("__cmd_char");

        self.label("__cmd_arg_end");
        self.cmp_r64_r64(RDI, R9);
        self.jcc(CC_JAE, "__trap_oob");
        self.emit(&[0xC6, 0x07, 0x00]); // NUL terminator
        self.mov_r64_r64(RAX, RDI);
        self.sub_r64_r64(RAX, R10); // len = rdi - start
        self.emit(&[0x4A, 0x89, 0x84, 0xC3]); // mov [rbx + r8*8 + ARGV_LENS_OFF], rax
        self.emit(&(ARGV_LENS_OFF as i32).to_le_bytes());
        self.emit(&[0x48, 0xFF, 0xC7]); // inc rdi
        self.emit(&[0x49, 0xFF, 0xC0]); // inc r8
        self.jmp("__cmd_outer");

        self.label("__cmd_done");
        self.store_slot(ARGC_SLOT, R8);
        self.ret();

        // 8. Hardware Fail-Stop Traps (101..105)
        let traps: [(&str, &[u8], u64); 5] = [
            (
                "__trap_math",
                b"[FAIL-STOP I-5] Arithmetic overflow/underflow/div0\n",
                101,
            ),
            ("__trap_fuel", b"[FAIL-STOP I-8] Step fuel exhausted\n", 102),
            ("__trap_arena", b"[FAIL-STOP I-6] Fixed arena full\n", 103),
            (
                "__trap_oob",
                b"[FAIL-STOP I-2] Arena bounds violation\n",
                104,
            ),
            ("__trap_io", b"[FAIL-STOP I-4] File I/O error\n", 105),
        ];
        for (name, msg, code) in traps {
            let (off, len) = self.add_rodata(msg);
            self.label(name);
            self.lea_r64_rodata(RDX, off);
            self.mov_r64_imm64(R8, len as u64);
            self.call("__rt_write_stderr");
            self.mov_r64_imm64(RCX, code);
            self.emit_win_exit();
        }
    }

    fn build_pe32_plus(mut self, arena_size: u64) -> Result<Vec<u8>, CompileError> {
        let bss_vsize_u64 = ARENA_HEADER_SIZE + arena_size;
        if bss_vsize_u64 > (u32::MAX as u64) - 0x0020_0000 {
            return Err(CompileError::Parse {
                line: 0,
                msg: format!("PE32+ .bss size {bss_vsize_u64} exceeds 32-bit VirtualSize limit"),
            });
        }

        // Build .rdata payload: user strings followed by Import Directory Table, ILT, Hint/Name, DLL name
        let mut rdata = std::mem::take(&mut self.rodata);
        while !rdata.len().is_multiple_of(8) {
            rdata.push(0);
        }

        let import_dir_off = rdata.len();
        let import_dir_size = 2 * 20; // 1 kernel32 descriptor + 1 null descriptor
        rdata.resize(import_dir_off + import_dir_size, 0);

        let ilt_off = rdata.len();
        let table_len = (IMPORT_NAMES.len() + 1) * 8;
        rdata.resize(ilt_off + table_len, 0);

        let mut hint_name_offs = Vec::with_capacity(IMPORT_NAMES.len());
        for name in IMPORT_NAMES {
            if !rdata.len().is_multiple_of(2) {
                rdata.push(0);
            }
            hint_name_offs.push(rdata.len());
            rdata.extend_from_slice(&0u16.to_le_bytes()); // Hint = 0
            rdata.extend_from_slice(name.as_bytes());
            rdata.push(0);
        }
        let dll_name_off = rdata.len();
        rdata.extend_from_slice(b"kernel32.dll\0");

        // Section layout (RVAs and file offsets)
        let text_rva = SECTION_ALIGN; // 0x1000
        let text_vsize = self.code.len() as u64;
        let text_raw_size = align_up(text_vsize.max(1), FILE_ALIGN);
        let text_raw_ptr = HEADERS_SIZE;

        let rdata_rva = align_up(text_rva + text_vsize.max(1), SECTION_ALIGN);
        let rdata_vsize = rdata.len() as u64;
        let rdata_raw_size = align_up(rdata_vsize.max(1), FILE_ALIGN);
        let rdata_raw_ptr = text_raw_ptr + text_raw_size;

        let idata_rva = align_up(rdata_rva + rdata_vsize.max(1), SECTION_ALIGN);
        let idata_vsize = table_len as u64;
        let idata_raw_size = align_up(idata_vsize, FILE_ALIGN);
        let idata_raw_ptr = rdata_raw_ptr + rdata_raw_size;

        let bss_rva = align_up(idata_rva + idata_vsize, SECTION_ALIGN);
        let bss_vsize = bss_vsize_u64;

        let size_of_image = align_up(bss_rva + bss_vsize, SECTION_ALIGN);
        if size_of_image >= crate::codegen_x64::WIN64_MAX_IMAGE_SIZE {
            return Err(CompileError::Parse {
                line: 0,
                msg: format!(
                    "PE32+ SizeOfImage {size_of_image} exceeds Win64 2 GiB limit ({})",
                    crate::codegen_x64::WIN64_MAX_IMAGE_SIZE
                ),
            });
        }

        // Fill ILT and IAT identically with Hint/Name RVAs
        let mut idata = vec![0u8; table_len];
        for (i, &hn_off) in hint_name_offs.iter().enumerate() {
            let hn_rva = rdata_rva + hn_off as u64;
            let bytes = hn_rva.to_le_bytes();
            let ilt_pos = ilt_off + i * 8;
            rdata[ilt_pos..ilt_pos + 8].copy_from_slice(&bytes);
            idata[i * 8..i * 8 + 8].copy_from_slice(&bytes);
        }

        // Fill Import Directory entry 0 (kernel32.dll)
        let imp_ilt_rva = (rdata_rva + ilt_off as u64) as u32;
        let imp_name_rva = (rdata_rva + dll_name_off as u64) as u32;
        let imp_iat_rva = idata_rva as u32;
        rdata[import_dir_off..import_dir_off + 4].copy_from_slice(&imp_ilt_rva.to_le_bytes());
        rdata[import_dir_off + 12..import_dir_off + 16].copy_from_slice(&imp_name_rva.to_le_bytes());
        rdata[import_dir_off + 16..import_dir_off + 20].copy_from_slice(&imp_iat_rva.to_le_bytes());

        // Resolve relative branch/call fixups
        for (pos, label) in &self.rel_fixups {
            let target = *self
                .labels
                .get(label)
                .unwrap_or_else(|| panic!("missing internal label `{label}`"));
            let rel = (target as isize - (*pos as isize + 4)) as i32;
            self.code[*pos..*pos + 4].copy_from_slice(&rel.to_le_bytes());
        }

        // Resolve RIP-relative .rodata fixups
        for (pos, ro_off) in &self.rodata_rip_fixups {
            let target_rva = rdata_rva + *ro_off as u64;
            let next_rva = text_rva + *pos as u64 + 4;
            let disp = (target_rva as i64 - next_rva as i64) as i32;
            self.code[*pos..*pos + 4].copy_from_slice(&disp.to_le_bytes());
        }

        // Resolve RIP-relative IAT fixups
        for (pos, slot) in &self.iat_rip_fixups {
            let target_rva = idata_rva + (*slot as u64) * 8;
            let next_rva = text_rva + *pos as u64 + 4;
            let disp = (target_rva as i64 - next_rva as i64) as i32;
            self.code[*pos..*pos + 4].copy_from_slice(&disp.to_le_bytes());
        }

        // Resolve RIP-relative .bss fixups
        for (pos, bss_off) in &self.bss_rip_fixups {
            let target_rva = bss_rva + *bss_off;
            let next_rva = text_rva + *pos as u64 + 4;
            let disp = (target_rva as i64 - next_rva as i64) as i32;
            self.code[*pos..*pos + 4].copy_from_slice(&disp.to_le_bytes());
        }

        // Emit PE32+ file
        let total_file_size = (idata_raw_ptr + idata_raw_size) as usize;
        let mut pe = vec![0u8; total_file_size];

        // DOS Header (64 bytes)
        pe[0..2].copy_from_slice(b"MZ");
        pe[0x3C..0x40].copy_from_slice(&(DOS_HEADER_SIZE as u32).to_le_bytes());

        // PE Signature (4 bytes at 0x40)
        let mut cur = DOS_HEADER_SIZE as usize;
        pe[cur..cur + 4].copy_from_slice(b"PE\0\0");
        cur += 4;

        // COFF File Header (20 bytes)
        pe[cur..cur + 2].copy_from_slice(&IMAGE_FILE_MACHINE_AMD64.to_le_bytes());
        pe[cur + 2..cur + 4].copy_from_slice(&SECTION_COUNT.to_le_bytes());
        pe[cur + 16..cur + 18].copy_from_slice(&(OPT_HEADER_SIZE as u16).to_le_bytes());
        let chars = IMAGE_FILE_EXECUTABLE_IMAGE | IMAGE_FILE_LARGE_ADDRESS_AWARE;
        pe[cur + 18..cur + 20].copy_from_slice(&chars.to_le_bytes());
        cur += COFF_HEADER_SIZE as usize;

        // Optional Header PE32+ (240 bytes)
        let opt = cur;
        pe[opt..opt + 2].copy_from_slice(&IMAGE_PE32_PLUS_MAGIC.to_le_bytes());
        pe[opt + 2] = 14; // MajorLinkerVersion
        pe[opt + 4..opt + 8].copy_from_slice(&(text_raw_size as u32).to_le_bytes()); // SizeOfCode
        pe[opt + 8..opt + 12]
            .copy_from_slice(&((rdata_raw_size + idata_raw_size) as u32).to_le_bytes());
        pe[opt + 12..opt + 16].copy_from_slice(&(bss_vsize as u32).to_le_bytes());
        pe[opt + 16..opt + 20].copy_from_slice(&(text_rva as u32).to_le_bytes()); // AddressOfEntryPoint
        pe[opt + 20..opt + 24].copy_from_slice(&(text_rva as u32).to_le_bytes()); // BaseOfCode
        pe[opt + 24..opt + 32].copy_from_slice(&PE_IMAGE_BASE.to_le_bytes());
        pe[opt + 32..opt + 36].copy_from_slice(&(SECTION_ALIGN as u32).to_le_bytes());
        pe[opt + 36..opt + 40].copy_from_slice(&(FILE_ALIGN as u32).to_le_bytes());
        pe[opt + 40..opt + 42].copy_from_slice(&6u16.to_le_bytes()); // MajorOSVersion
        pe[opt + 48..opt + 50].copy_from_slice(&6u16.to_le_bytes()); // MajorSubsystemVersion
        pe[opt + 56..opt + 60].copy_from_slice(&(size_of_image as u32).to_le_bytes());
        pe[opt + 60..opt + 64].copy_from_slice(&(HEADERS_SIZE as u32).to_le_bytes());
        pe[opt + 68..opt + 70].copy_from_slice(&IMAGE_SUBSYSTEM_WINDOWS_CUI.to_le_bytes());
        pe[opt + 70..opt + 72].copy_from_slice(&IMAGE_DLLCHARACTERISTICS_NX_COMPAT.to_le_bytes());
        pe[opt + 72..opt + 80].copy_from_slice(&0x0010_0000u64.to_le_bytes()); // SizeOfStackReserve
        pe[opt + 80..opt + 88].copy_from_slice(&0x0000_1000u64.to_le_bytes()); // SizeOfStackCommit
        pe[opt + 88..opt + 96].copy_from_slice(&0x0010_0000u64.to_le_bytes()); // SizeOfHeapReserve
        pe[opt + 96..opt + 104].copy_from_slice(&0x0000_1000u64.to_le_bytes()); // SizeOfHeapCommit
        pe[opt + 108..opt + 112].copy_from_slice(&16u32.to_le_bytes()); // NumberOfRvaAndSizes

        // DataDirectory[1]: Import Table (offset 112 + 1*8 = 120)
        pe[opt + 120..opt + 124]
            .copy_from_slice(&((rdata_rva + import_dir_off as u64) as u32).to_le_bytes());
        pe[opt + 124..opt + 128].copy_from_slice(&(import_dir_size as u32).to_le_bytes());

        // DataDirectory[12]: IAT (offset 112 + 12*8 = 208)
        pe[opt + 208..opt + 212].copy_from_slice(&(idata_rva as u32).to_le_bytes());
        pe[opt + 212..opt + 216].copy_from_slice(&(idata_vsize as u32).to_le_bytes());
        cur += OPT_HEADER_SIZE as usize;

        // Section headers (4 x 40 bytes)
        let write_section = |buf: &mut [u8],
                             off: usize,
                             name: &[u8; 8],
                             vsize: u32,
                             rva: u32,
                             raw_size: u32,
                             raw_ptr: u32,
                             chars: u32| {
            buf[off..off + 8].copy_from_slice(name);
            buf[off + 8..off + 12].copy_from_slice(&vsize.to_le_bytes());
            buf[off + 12..off + 16].copy_from_slice(&rva.to_le_bytes());
            buf[off + 16..off + 20].copy_from_slice(&raw_size.to_le_bytes());
            buf[off + 20..off + 24].copy_from_slice(&raw_ptr.to_le_bytes());
            buf[off + 36..off + 40].copy_from_slice(&chars.to_le_bytes());
        };

        write_section(
            &mut pe,
            cur,
            b".text\0\0\0",
            text_vsize as u32,
            text_rva as u32,
            text_raw_size as u32,
            text_raw_ptr as u32,
            SCN_TEXT,
        );
        cur += SECTION_HEADER_SIZE as usize;
        write_section(
            &mut pe,
            cur,
            b".rdata\0\0",
            rdata_vsize as u32,
            rdata_rva as u32,
            rdata_raw_size as u32,
            rdata_raw_ptr as u32,
            SCN_RDATA,
        );
        cur += SECTION_HEADER_SIZE as usize;
        write_section(
            &mut pe,
            cur,
            b".idata\0\0",
            idata_vsize as u32,
            idata_rva as u32,
            idata_raw_size as u32,
            idata_raw_ptr as u32,
            SCN_IDATA,
        );
        cur += SECTION_HEADER_SIZE as usize;
        write_section(
            &mut pe,
            cur,
            b".bss\0\0\0\0",
            bss_vsize as u32,
            bss_rva as u32,
            0,
            0,
            SCN_BSS,
        );

        // Copy section raw bytes
        let t_ptr = text_raw_ptr as usize;
        pe[t_ptr..t_ptr + self.code.len()].copy_from_slice(&self.code);
        let r_ptr = rdata_raw_ptr as usize;
        pe[r_ptr..r_ptr + rdata.len()].copy_from_slice(&rdata);
        let i_ptr = idata_raw_ptr as usize;
        pe[i_ptr..i_ptr + idata.len()].copy_from_slice(&idata);

        Ok(pe)
    }
}

// ============================================================================
// 3. IR -> Windows x86-64 Code Generator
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

struct Win64Codegen {
    next_slot: usize,
    label_seq: usize,
    loop_ends: Vec<String>,
    asm: Win64Emitter,
}

impl Win64Codegen {
    fn new() -> Self {
        Self {
            next_slot: 0,
            label_seq: 0,
            loop_ends: Vec::new(),
            asm: Win64Emitter::new(),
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
        let loop_lbl = self.fresh_label("cstr_scan");
        let ok_lbl = self.fresh_label("cstr_ok");
        self.asm.lea_arena_base(RDX);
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

    fn emit_open_file(
        &mut self,
        scope: &Scope,
        path: &IrExpr,
        desired_access: u64,
        share_mode: u64,
        creation_disposition: u64,
    ) -> Result<(), CompileError> {
        // Leaves returned HANDLE in RAX (INVALID_HANDLE_VALUE = -1 on failure).
        if let IrExpr::Str(bytes) = path {
            let mut zbytes = bytes.clone();
            zbytes.push(0);
            let (off, _) = self.asm.add_rodata(&zbytes);
            self.asm.lea_r64_rodata(RCX, off);
        } else {
            self.emit_expr(scope, path)?;
            self.emit_cstr_check_in_arena();
            self.asm.mov_r64_r64(RCX, RAX);
        }
        self.asm.win_call_begin(64);
        self.asm.mov_r64_imm64(RDX, desired_access);
        self.asm.mov_r64_imm64(R8, share_mode);
        self.asm.xor_r64_r64(R9, R9); // lpSecurityAttributes = NULL
        // [rsp+0x20] = dwCreationDisposition, [rsp+0x28] = dwFlagsAndAttributes, [rsp+0x30] = NULL
        self.asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x20]);
        self.asm.emit(&(creation_disposition as u32).to_le_bytes());
        self.asm.emit(&[0x48, 0xC7, 0x44, 0x24, 0x28]);
        self.asm.emit(&(FILE_ATTRIBUTE_NORMAL as u32).to_le_bytes());
        self.asm
            .emit(&[0x48, 0xC7, 0x44, 0x24, 0x30, 0x00, 0x00, 0x00, 0x00]);
        self.asm.call_iat(IMP_CREATE_FILE_A);
        self.asm.win_call_end();
        Ok(())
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
                backend: "win64",
                feature: "string literal in numeric expression".into(),
            }),
            IrExpr::Var { name, .. } => {
                let vs = scope.vars.get(name).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: name.clone(),
                })?;
                self.asm.load_slot(RAX, vs.val_slot);
                Ok(())
            }
            IrExpr::BinOp { op, lhs, rhs, .. } => {
                if expr_is_f64(lhs) {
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
                    (BinOp::Div, IrExpr::Int(d)) => self.asm.emit_div_rem_const(false, *d),
                    (BinOp::Rem, IrExpr::Int(d)) => self.asm.emit_div_rem_const(true, *d),
                    (BinOp::Mul, IrExpr::Int(imm)) => self.asm.emit_mul_const_checked(*imm),
                    (BinOp::Add, IrExpr::Int(imm)) => self.asm.add_rax_imm_checked(*imm),
                    (BinOp::Sub, IrExpr::Int(imm)) => self.asm.sub_rax_imm_checked(*imm),
                    (BinOp::BitAnd, IrExpr::Int(imm)) => self.asm.and_rax_imm(*imm),
                    (BinOp::BitOr, IrExpr::Int(imm)) => self.asm.or_rax_imm(*imm),
                    (BinOp::BitXor, IrExpr::Int(imm)) => self.asm.xor_rax_imm(*imm),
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
                        self.asm.cmp_r64_imm(RAX, *imm);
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
                        self.asm.load_slot(RCX, vs.val_slot);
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
                        self.asm.load_slot(RCX, vs.val_slot);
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
        match op {
            BinOp::Add => {
                self.asm.add_r64_r64(RAX, RCX);
                self.asm.jcc(CC_JC, "__trap_math");
            }
            BinOp::Sub => {
                self.asm.sub_r64_r64(RAX, RCX);
                self.asm.jcc(CC_JC, "__trap_math");
            }
            BinOp::Mul => self.asm.mul_rcx_checked(),
            BinOp::Div => self.asm.div_rcx_checked(),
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
            self.emit_stmt(scope, s)?;
        }
        Ok(())
    }

    fn emit_stmt(&mut self, scope: &mut Scope, s: &IrStmt) -> Result<(), CompileError> {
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
                self.emit_expr(scope, val)?;
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.store_slot(vs.val_slot, RAX);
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
                        let rvs = *scope.vars.get(name).ok_or_else(|| CompileError::UndefinedIdent {
                            line: 0,
                            name: name.clone(),
                        })?;
                        self.asm.load_slot(RCX, rvs.val_slot);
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
            IrStmt::RolU32 { target, shift } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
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
            IrStmt::AddU32 { target, rhs } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                match rhs {
                    IrExpr::Int(imm) => {
                        self.asm.load_slot(RAX, vs.val_slot);
                        self.asm.add_r32_imm(RAX, *imm as u32);
                        self.asm.store_slot(vs.val_slot, RAX);
                    }
                    IrExpr::Var { name, .. } => {
                        let rvs = *scope.vars.get(name).ok_or_else(|| CompileError::UndefinedIdent {
                            line: 0,
                            name: name.clone(),
                        })?;
                        self.asm.load_slot(RAX, vs.val_slot);
                        self.asm.load_slot(RCX, rvs.val_slot);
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
            IrStmt::Diff { lhs, rhs, out, .. } => {
                self.emit_expr(scope, lhs)?;
                self.asm.push_r64(RAX);
                self.emit_expr(scope, rhs)?;
                self.asm.mov_r64_r64(RCX, RAX);
                self.asm.pop_r64(RAX);
                self.emit_binop(BinOp::Sub);
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::XorState { target, mask } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.emit_expr(scope, mask)?;
                self.asm.mov_r64_r64(RCX, RAX);
                self.asm.load_slot(RAX, vs.val_slot);
                self.asm.xor_r64_r64(RAX, RCX);
                self.asm.and_r64_imm8(RAX, 0x3F);
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::CuoFlip { target } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.asm.load_slot(RAX, vs.val_slot);
                self.asm.xor_r64_imm8(RAX, 0x3F);
                self.asm.and_r64_imm8(RAX, 0x3F);
                self.asm.store_slot(vs.val_slot, RAX);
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
                self.asm.xor_r64_r64(RAX, RAX);
                self.asm.emit(&[0xFC, 0xF3, 0xAA]); // cld; rep stosb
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
                        self.asm.emit(&[0x44, 0x88, 0x00]);
                    }
                    MemWidth::U32 => {
                        self.asm.emit_arena_bounds_check(4);
                        self.asm.emit(&[0x44, 0x89, 0x00]);
                    }
                    MemWidth::U64 => {
                        self.asm.emit_arena_bounds_check(8);
                        self.asm.emit(&[0x4C, 0x89, 0x00]);
                    }
                }
            }
            IrStmt::ArenaUsed { out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.mov_r64_r64(RAX, R13);
                self.asm.lea_arena_base(RCX);
                self.asm.sub_r64_r64(RAX, RCX);
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::WipeArena { .. } => {
                self.asm.lea_arena_base(R13);
            }
            IrStmt::LoadMem {
                width, addr, out, ..
            } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.emit_expr(scope, addr)?;
                match width {
                    MemWidth::U8 => {
                        self.asm.emit_arena_bounds_check(1);
                        self.asm.emit(&[0x48, 0x0F, 0xB6, 0x00]);
                    }
                    MemWidth::U32 => {
                        self.asm.emit_arena_bounds_check(4);
                        self.asm.emit(&[0x8B, 0x00]);
                    }
                    MemWidth::U64 => {
                        self.asm.emit_arena_bounds_check(8);
                        self.asm.emit(&[0x48, 0x8B, 0x00]);
                    }
                }
                self.asm.store_slot(vs.val_slot, RAX);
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
                        self.asm.emit(&[0x44, 0x88, 0x00]);
                    }
                    MemWidth::U32 => {
                        self.asm.emit_arena_bounds_check(4);
                        self.asm.emit(&[0x44, 0x89, 0x00]);
                    }
                    MemWidth::U64 => {
                        self.asm.emit_arena_bounds_check(8);
                        self.asm.emit(&[0x4C, 0x89, 0x00]);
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

                self.asm.mov_r64_r64(RAX, RSI);
                self.asm.emit_arena_range_check();
                self.asm.mov_r64_r64(RAX, RDI);
                self.asm.emit_arena_range_check();

                self.asm.test_r64_r64(RCX, RCX);
                self.asm.jcc(CC_JE, &done_lbl);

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
                self.asm.emit(&[0xFD, 0xF3, 0xA4, 0xFC]); // std; rep movsb; cld
                self.asm.jmp(&done_lbl);

                self.asm.label(forward_lbl);
                self.asm.emit(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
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
                self.asm.lea_r64_rodata(RSI, off);
                self.asm.emit(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.store_slot(vs.val_slot, R8);
            }
            IrStmt::ArgCount { out, .. } => {
                self.asm.load_slot(RAX, ARGC_SLOT);
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::ArgLen { idx, out, .. } => {
                self.emit_expr(scope, idx)?;
                self.asm.load_slot(RCX, ARGC_SLOT);
                self.asm.cmp_r64_r64(RAX, RCX);
                self.asm.jcc(CC_JAE, "__trap_oob");
                self.asm.emit(&[0x48, 0x8B, 0x84, 0xC3]); // mov rax, [rbx + rax*8 + ARGV_LENS_OFF]
                self.asm.emit(&(ARGV_LENS_OFF as i32).to_le_bytes());
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::ArgCopy { idx, out, .. } => {
                self.emit_expr(scope, idx)?;
                self.asm.load_slot(RCX, ARGC_SLOT);
                self.asm.cmp_r64_r64(RAX, RCX);
                self.asm.jcc(CC_JAE, "__trap_oob");
                self.asm.emit(&[0x48, 0x8B, 0xB4, 0xC3]); // mov rsi, [rbx + rax*8 + ARGV_PTRS_OFF]
                self.asm.emit(&(ARGV_PTRS_OFF as i32).to_le_bytes());
                self.asm.emit(&[0x48, 0x8B, 0x8C, 0xC3]); // mov rcx, [rbx + rax*8 + ARGV_LENS_OFF]
                self.asm.emit(&(ARGV_LENS_OFF as i32).to_le_bytes());
                // Check r13 + len + 1 <= r14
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
                self.asm.emit(&[0x48, 0xFF, 0xC1]); // inc rcx (trailing NUL)
                self.asm.emit(&[0xFC, 0xF3, 0xA4]); // cld; rep movsb
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.store_slot(vs.val_slot, R8);
            }
            IrStmt::OpenRead { path, out, .. } => {
                self.emit_open_file(scope, path, GENERIC_READ, FILE_SHARE_READ_WRITE, OPEN_EXISTING)?;
                self.asm.cmp_r64_imm(RAX, u64::MAX);
                // INVALID_HANDLE_VALUE is -1 (0xFFFFFFFFFFFFFFFF)
                let ok_lbl = self.fresh_label("open_r_ok");
                self.asm.jcc(CC_JNE, &ok_lbl);
                self.asm.jmp("__trap_io");
                self.asm.label(ok_lbl);
                let vs = self.get_or_alloc_var(scope, out, ValueType::Fd)?;
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::OpenCreate { path, out, .. } => {
                self.emit_open_file(scope, path, GENERIC_WRITE, FILE_SHARE_READ, CREATE_ALWAYS)?;
                self.asm.cmp_r64_imm(RAX, u64::MAX);
                let ok_lbl = self.fresh_label("open_c_ok");
                self.asm.jcc(CC_JNE, &ok_lbl);
                self.asm.jmp("__trap_io");
                self.asm.label(ok_lbl);
                let vs = self.get_or_alloc_var(scope, out, ValueType::Fd)?;
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::TryOpenRead { path, out, .. } => {
                self.emit_open_file(scope, path, GENERIC_READ, FILE_SHARE_READ_WRITE, OPEN_EXISTING)?;
                let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                let ok_lbl = self.fresh_label("try_open_ok");
                let done_lbl = self.fresh_label("try_open_done");
                self.asm.cmp_r64_imm(RAX, u64::MAX);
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
            IrStmt::TryOpenCreate { path, out, .. } => {
                self.emit_open_file(scope, path, GENERIC_WRITE, FILE_SHARE_READ, CREATE_ALWAYS)?;
                let vs = self.get_or_alloc_var(scope, out, ValueType::OptRaw)?;
                let ok_lbl = self.fresh_label("try_creat_ok");
                let done_lbl = self.fresh_label("try_creat_done");
                self.asm.cmp_r64_imm(RAX, u64::MAX);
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
                // ReadFile expects 32-bit DWORD length
                self.asm.cmp_r64_imm(RCX, u32::MAX as u64);
                self.asm.jcc(CC_JA, "__trap_oob");
                self.asm.mov_r64_r64(RDX, RAX); // lpBuffer
                self.asm.mov_r64_r64(R8, RCX); // nNumberOfBytesToRead
                self.asm.load_slot(RCX, vs_fd.val_slot); // hFile
                self.asm.win_call_begin(48);
                self.asm.emit(&[0xC7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00]); // bytesRead = 0
                self.asm
                    .emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // lpOverlapped = NULL
                self.asm.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x28]); // lea r9, [rsp+0x28]
                self.asm.call_iat(IMP_READ_FILE);
                self.asm.emit(&[0x8B, 0x4C, 0x24, 0x28]); // mov ecx, dword ptr [rsp+0x28]
                self.asm.win_call_end();
                self.asm.test_r64_r64(RAX, RAX);
                self.asm.jcc(CC_JE, "__trap_io");
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.store_slot(vs.val_slot, RCX);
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
                self.asm.cmp_r64_imm(RCX, u32::MAX as u64);
                self.asm.jcc(CC_JA, "__trap_oob");
                self.asm.mov_r64_r64(RDX, RAX); // lpBuffer
                self.asm.mov_r64_r64(R8, RCX); // nNumberOfBytesToWrite
                self.asm.load_slot(RCX, vs_fd.val_slot); // hFile
                self.asm.win_call_begin(48);
                self.asm.emit(&[0xC7, 0x44, 0x24, 0x28, 0x00, 0x00, 0x00, 0x00]); // written = 0
                self.asm
                    .emit(&[0x48, 0xC7, 0x44, 0x24, 0x20, 0x00, 0x00, 0x00, 0x00]); // lpOverlapped = NULL
                self.asm.emit(&[0x4C, 0x8D, 0x4C, 0x24, 0x28]); // lea r9, [rsp+0x28]
                self.asm.call_iat(IMP_WRITE_FILE);
                self.asm.emit(&[0x8B, 0x4C, 0x24, 0x28]); // mov ecx, dword ptr [rsp+0x28]
                self.asm.win_call_end();
                self.asm.test_r64_r64(RAX, RAX);
                self.asm.jcc(CC_JE, "__trap_io");
                if let Some(dst) = out {
                    let vs = self.get_or_alloc_var(scope, dst, ValueType::U64)?;
                    self.asm.store_slot(vs.val_slot, RCX);
                }
            }
            IrStmt::CloseFd { fd, .. } => {
                let vs_fd = *scope.vars.get(fd).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: fd.clone(),
                })?;
                self.asm.load_slot(RCX, vs_fd.val_slot);
                self.asm.xor_r64_r64(RAX, RAX);
                self.asm.store_slot(vs_fd.val_slot, RAX);
                self.asm.win_call_begin(32);
                self.asm.call_iat(IMP_CLOSE_HANDLE);
                self.asm.win_call_end();
                self.asm.test_r64_r64(RAX, RAX);
                self.asm.jcc(CC_JE, "__trap_io");
            }
            IrStmt::ClockNs { out, .. } => {
                self.asm.win_call_begin(48);
                self.asm.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x20]); // lea rcx, [rsp+0x20]
                self.asm.call_iat(IMP_QUERY_PERFORMANCE_COUNTER);
                self.asm.emit(&[0x48, 0x8B, 0x44, 0x24, 0x20]); // mov rax, [rsp+0x20]
                self.asm.win_call_end();
                // delta = now - start
                self.asm.load_slot(RCX, QPC_START_SLOT);
                self.asm.sub_r64_r64(RAX, RCX);
                // q = delta / freq; r = delta % freq; ns = q * 1e9 + (r * 1e9) / freq
                self.asm.load_slot(R9, QPC_FREQ_SLOT);
                self.asm.test_r64_r64(R9, R9);
                self.asm.jcc(CC_JE, "__trap_math");
                self.asm.xor_r64_r64(RDX, RDX);
                self.asm.emit(&[0x49, 0xF7, 0xF1]); // div r9 -> rax = q, rdx = r
                self.asm.mov_r64_imm64(R8, 1_000_000_000);
                self.asm.emit(&[0x49, 0x0F, 0xAF, 0xC0]); // imul rax, r8 -> q * 1e9
                self.asm.mov_r64_r64(RCX, RAX); // save q * 1e9
                self.asm.mov_r64_r64(RAX, RDX); // r
                self.asm.emit(&[0x49, 0xF7, 0xE0]); // mul r8 -> rdx:rax = r * 1e9
                self.asm.emit(&[0x49, 0xF7, 0xF1]); // div r9 -> rax = (r * 1e9) / freq
                self.asm.add_r64_r64(RAX, RCX);
                let vs = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::SliceNew { ptr, len, out, .. } => {
                self.emit_expr(scope, ptr)?;
                self.asm.push_r64(RAX);
                self.emit_expr(scope, len)?;
                self.asm.mov_r64_r64(RCX, RAX);
                self.asm.pop_r64(RAX);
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
                self.asm.store_slot(vs_out.val_slot, RAX);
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
                        self.asm.shl_r64_imm8(RDX, 2);
                    }
                    MemWidth::U64 => {
                        self.asm.cmp_r64_imm(RDX, u64::MAX / 8);
                        self.asm.jcc(CC_JA, "__trap_oob");
                        self.asm.shl_r64_imm8(RDX, 3);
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
                    MemWidth::U8 => self.asm.emit(&[0x0F, 0xB6, 0x00]),
                    MemWidth::U32 => self.asm.emit(&[0x8B, 0x00]),
                    MemWidth::U64 => self.asm.emit(&[0x48, 0x8B, 0x00]),
                }
                let vs_out = self.get_or_alloc_var(scope, out, ValueType::U64)?;
                self.asm.store_slot(vs_out.val_slot, RAX);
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
                self.asm.mov_r64_r64(R8, RAX);
                self.asm.pop_r64(RDX);
                match width {
                    MemWidth::U8 => {}
                    MemWidth::U32 => {
                        self.asm.cmp_r64_imm(RDX, u64::MAX / 4);
                        self.asm.jcc(CC_JA, "__trap_oob");
                        self.asm.shl_r64_imm8(RDX, 2);
                    }
                    MemWidth::U64 => {
                        self.asm.cmp_r64_imm(RDX, u64::MAX / 8);
                        self.asm.jcc(CC_JA, "__trap_oob");
                        self.asm.shl_r64_imm8(RDX, 3);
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
                    MemWidth::U8 => self.asm.emit(&[0x44, 0x88, 0x00]),
                    MemWidth::U32 => self.asm.emit(&[0x44, 0x89, 0x00]),
                    MemWidth::U64 => self.asm.emit(&[0x4C, 0x89, 0x00]),
                }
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
                self.asm.lea_r64_rodata(RDX, off);
                self.asm.mov_r64_imm64(R8, len as u64);
                self.asm.call("__rt_write_stdout");
            }
            IrStmt::OutNum { val, .. } => {
                self.emit_expr(scope, val)?;
                self.asm.mov_r64_r64(RCX, RAX);
                self.asm.call("__rt_print_u64");
            }
            IrStmt::SetF64 { val, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                self.emit_expr(scope, val)?;
                self.asm.emit_f64_finite_check_rax();
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::AssignF64BinOp { op, target, rhs } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.emit_expr(scope, rhs)?;
                self.asm.mov_r64_r64(RCX, RAX);
                self.asm.load_slot(RAX, vs.val_slot);
                self.asm.emit_f64_binop_arith(*op);
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::SqrtF64 { src, out } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                self.emit_expr(scope, src)?;
                self.asm.emit(&[0x66, 0x48, 0x0F, 0x6E, 0xC0]); // movq xmm0, rax
                self.asm.emit(&[0xF2, 0x0F, 0x51, 0xC0]); // sqrtsd xmm0, xmm0
                self.asm.emit(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
                self.asm.emit_f64_finite_check_rax();
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::NegF64 { target } => {
                let vs = *scope.vars.get(target).ok_or_else(|| CompileError::UndefinedIdent {
                    line: 0,
                    name: target.clone(),
                })?;
                self.asm.load_slot(RAX, vs.val_slot);
                self.asm.mov_r64_imm64(RCX, 1u64 << 63);
                self.asm.xor_r64_r64(RAX, RCX);
                self.asm.emit_f64_finite_check_rax();
                self.asm.store_slot(vs.val_slot, RAX);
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
                self.asm.emit(&[0xF2, 0x0F, 0x58, 0xC0]); // addsd xmm0, xmm0
                self.asm.label(done_lbl);
                self.asm.emit(&[0x66, 0x48, 0x0F, 0x7E, 0xC0]); // movq rax, xmm0
                self.asm.store_slot(vs.val_slot, RAX);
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
                self.asm.emit(&[0xF2, 0x0F, 0x5C, 0xC1]); // subsd xmm0, xmm1
                self.asm.emit(&[0xF2, 0x48, 0x0F, 0x2C, 0xC0]); // cvttsd2si rax, xmm0
                self.asm.mov_r64_imm64(RCX, 1u64 << 63);
                self.asm.or_r64_r64(RAX, RCX);
                self.asm.label(done_lbl);
                self.asm.store_slot(vs.val_slot, RAX);
            }
            IrStmt::LoadF64 { addr, out, .. } => {
                let vs = self.get_or_alloc_var(scope, out, ValueType::F64)?;
                self.emit_expr(scope, addr)?;
                self.asm.emit_arena_bounds_check(8);
                self.asm.emit(&[0x48, 0x8B, 0x00]); // mov rax, qword ptr [rax]
                self.asm.emit_f64_finite_check_rax();
                self.asm.store_slot(vs.val_slot, RAX);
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
                self.asm.mov_r64_r64(RCX, RAX);
                self.asm.call("__rt_print_f64");
            }
            IrStmt::SealExit { code, .. } => {
                self.emit_expr(scope, code)?;
                self.asm.mov_r64_r64(RCX, RAX);
                self.asm.emit_win_exit();
            }
            IrStmt::Abort => {
                self.asm.mov_r64_imm64(RCX, 1);
                self.asm.emit_win_exit();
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
                let ctr_slot = self.alloc_slot()?;
                let head = self.fresh_label("loop_head");
                let end = self.fresh_label("loop_end");

                self.emit_expr(scope, count)?;
                self.asm.store_slot(ctr_slot, RAX);

                self.asm.label(&head);
                self.asm.load_slot(RAX, ctr_slot);
                self.asm.test_r64_r64(RAX, RAX);
                self.asm.jcc(CC_JE, &end);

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
                self.asm.test_r64_r64(RAX, RAX);
                self.asm.jcc(CC_JE, &else_lbl);
                self.emit_stmts(scope, then_body)?;
                if !else_body.is_empty() {
                    self.asm.jmp(&end_lbl);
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
                let present_slot = vs.present_slot.expect("OptRaw present slot");
                let else_lbl = self.fresh_label("ifno_else");
                let end_lbl = self.fresh_label("ifno_end");
                self.asm.load_slot(RAX, present_slot);
                self.asm.test_r64_r64(RAX, RAX);
                self.asm.jcc(CC_JNE, &else_lbl);
                self.emit_stmts(scope, then_body)?;
                self.asm.jmp(&end_lbl);
                self.asm.label(else_lbl);
                self.emit_stmts(scope, else_body)?;
                self.asm.label(end_lbl);
            }
            IrStmt::Match { subject, arms } => {
                self.emit_expr(scope, subject)?;
                let subj_slot = self.alloc_slot()?;
                self.asm.store_slot(subj_slot, RAX);
                let end_lbl = self.fresh_label("match_end");
                for (tag, body) in arms {
                    let next_lbl = self.fresh_label("match_next");
                    self.asm.load_slot(RAX, subj_slot);
                    self.asm.cmp_r64_imm(RAX, *tag);
                    self.asm.jcc(CC_JNE, &next_lbl);
                    self.emit_stmts(scope, body)?;
                    self.asm.jmp(&end_lbl);
                    self.asm.label(next_lbl);
                }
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
                self.asm.lea_r64_rodata(RDX, off);
                self.asm.mov_r64_imm64(R8, len as u64);
                self.asm.call("__rt_write_stderr");
                self.asm.mov_r64_imm64(RCX, 106);
                self.asm.emit_win_exit();
                self.asm.label(ok_lbl);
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
                    backend: "win64",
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

/// Emits a standalone W^X Windows x86-64 PE32+ executable (`.exe`) for `prog`.
pub fn emit_win64(prog: &IrProgram) -> Result<Vec<u8>, CompileError> {
    let arena_size = if prog.arena_size == 0 {
        DEFAULT_ARENA_SIZE
    } else {
        prog.arena_size
    };
    validate_arena_size(arena_size).map_err(|msg| CompileError::Parse { line: 0, msg })?;

    let mut cg = Win64Codegen::new();
    let mut entry_scope = Scope::default();

    for d in &prog.decls {
        if d.class != ResourceClass::Cap {
            let _ = cg.get_or_alloc_var(&mut entry_scope, &d.name, d.ty)?;
        }
    }

    // Boot prologue: initialize non-volatile invariant registers via RIP-relative LEA.
    cg.asm.lea_r64_bss(RBX, 0); // rbx = VAR_BASE (.bss start)
    cg.asm.mov_r64_imm64(R12, 1_000); // r12 = default fuel
    cg.asm.lea_r64_bss(R13, ARENA_HEADER_SIZE); // r13 = ARENA_BASE
    cg.asm.mov_r64_imm64(R14, arena_size);
    cg.asm.add_r64_r64(R14, R13); // r14 = ARENA_END

    // Cache standard handles (stdin, stdout, stderr)
    for (std_id, slot) in [
        (STD_INPUT_HANDLE, STDIN_HANDLE_SLOT),
        (STD_OUTPUT_HANDLE, STDOUT_HANDLE_SLOT),
        (STD_ERROR_HANDLE, STDERR_HANDLE_SLOT),
    ] {
        cg.asm.win_call_begin(32);
        cg.asm.mov_r64_imm64(RCX, std_id);
        cg.asm.call_iat(IMP_GET_STD_HANDLE);
        cg.asm.win_call_end();
        cg.asm.store_slot(slot, RAX);
    }

    // Initialize QueryPerformanceFrequency & baseline counter for monotonic `clock-ns`
    cg.asm.win_call_begin(48);
    cg.asm.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x20]); // lea rcx, [rsp+0x20]
    cg.asm.call_iat(IMP_QUERY_PERFORMANCE_FREQUENCY);
    cg.asm.emit(&[0x48, 0x8B, 0x44, 0x24, 0x20]); // mov rax, [rsp+0x20]
    cg.asm.win_call_end();
    cg.asm.store_slot(QPC_FREQ_SLOT, RAX);

    cg.asm.win_call_begin(48);
    cg.asm.emit(&[0x48, 0x8D, 0x4C, 0x24, 0x20]); // lea rcx, [rsp+0x20]
    cg.asm.call_iat(IMP_QUERY_PERFORMANCE_COUNTER);
    cg.asm.emit(&[0x48, 0x8B, 0x44, 0x24, 0x20]); // mov rax, [rsp+0x20]
    cg.asm.win_call_end();
    cg.asm.store_slot(QPC_START_SLOT, RAX);

    // Parse Windows command line once at startup
    cg.asm.call("__rt_parse_cmdline");

    cg.emit_stmts(&mut entry_scope, &prog.stmts)?;

    // Clean ExitProcess(0)
    cg.asm.xor_r64_r64(RCX, RCX);
    cg.asm.emit_win_exit();

    for f in &prog.fns {
        cg.emit_fn(f)?;
    }

    cg.asm.emit_runtime();

    cg.asm.build_pe32_plus(arena_size)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::compile_to_ir;

    fn read_u16(buf: &[u8], off: usize) -> u16 {
        u16::from_le_bytes(buf[off..off + 2].try_into().unwrap())
    }

    fn read_u32(buf: &[u8], off: usize) -> u32 {
        u32::from_le_bytes(buf[off..off + 4].try_into().unwrap())
    }

    fn read_u64(buf: &[u8], off: usize) -> u64 {
        u64::from_le_bytes(buf[off..off + 8].try_into().unwrap())
    }

    fn rva_to_file_off(pe: &[u8], rva: u32) -> usize {
        let pe_off = read_u32(pe, 0x3C) as usize;
        let num_sec = read_u16(pe, pe_off + 6) as usize;
        let opt_size = read_u16(pe, pe_off + 20) as usize;
        let sec_base = pe_off + 24 + opt_size;
        for i in 0..num_sec {
            let s = sec_base + i * 40;
            let vsize = read_u32(pe, s + 8);
            let srva = read_u32(pe, s + 12);
            let rsize = read_u32(pe, s + 16);
            let rptr = read_u32(pe, s + 20);
            let span = vsize.max(rsize);
            if rva >= srva && rva < srva + span {
                return (rptr + (rva - srva)) as usize;
            }
        }
        panic!("RVA 0x{rva:x} not mapped in any section");
    }

    #[test]
    fn pe32_plus_headers_wx_sections_and_64m_bss() {
        let src = r#"
            arena 64M
            cap stdout : Stdout
            out-write of "hello win64\n" via stdout
        "#;
        let ir = compile_to_ir(src).unwrap();
        let pe = emit_win64(&ir).unwrap();

        // DOS header
        assert_eq!(&pe[0..2], b"MZ");
        let e_lfanew = read_u32(&pe, 0x3C) as usize;
        assert_eq!(e_lfanew, 0x40);

        // PE signature & COFF header
        assert_eq!(&pe[e_lfanew..e_lfanew + 4], b"PE\0\0");
        assert_eq!(read_u16(&pe, e_lfanew + 4), 0x8664); // AMD64
        assert_eq!(read_u16(&pe, e_lfanew + 6), 4); // 4 sections
        assert_eq!(read_u16(&pe, e_lfanew + 20), 240); // PE32+ opt header size
        assert_eq!(read_u16(&pe, e_lfanew + 22), 0x0022); // EXECUTABLE | LARGE_ADDRESS_AWARE

        // Optional header PE32+
        let opt = e_lfanew + 24;
        assert_eq!(read_u16(&pe, opt), 0x020B); // PE32+
        assert_eq!(read_u64(&pe, opt + 24), 0x0000_0001_4000_0000); // ImageBase
        assert_eq!(read_u32(&pe, opt + 32), 0x1000); // SectionAlignment
        assert_eq!(read_u32(&pe, opt + 36), 0x0200); // FileAlignment
        assert_eq!(read_u16(&pe, opt + 68), 3); // Windows CUI console
        assert_eq!(read_u16(&pe, opt + 70), 0x0100); // NX_COMPAT
        assert_eq!(read_u32(&pe, opt + 108), 16); // NumberOfRvaAndSizes

        // 4 strict W^X sections
        let sec = opt + 240;
        let names: Vec<&[u8]> = (0..4).map(|i| &pe[sec + i * 40..sec + i * 40 + 8]).collect();
        assert_eq!(names[0], b".text\0\0\0");
        assert_eq!(names[1], b".rdata\0\0");
        assert_eq!(names[2], b".idata\0\0");
        assert_eq!(names[3], b".bss\0\0\0\0");

        assert_eq!(read_u32(&pe, sec + 36), 0x6000_0020); // .text RX
        assert_eq!(read_u32(&pe, sec + 40 + 36), 0x4000_0040); // .rdata R
        assert_eq!(read_u32(&pe, sec + 80 + 36), 0xC000_0040); // .idata RW
        assert_eq!(read_u32(&pe, sec + 120 + 36), 0xC000_0080); // .bss RW

        // .bss has zero file bloat and exact VirtualSize = 0x9000 + 64 MiB
        assert_eq!(read_u32(&pe, sec + 120 + 16), 0); // SizeOfRawData == 0
        assert_eq!(read_u32(&pe, sec + 120 + 20), 0); // PointerToRawData == 0
        assert_eq!(read_u32(&pe, sec + 120 + 8), 0x9000 + 64 * 1024 * 1024);

        // File size must be tiny (a few KiB, NOT 64 MiB!)
        assert!(pe.len() < 16 * 1024, "unexpected PE size: {}", pe.len());
    }

    #[test]
    fn kernel32_import_directory_and_iat_are_well_formed() {
        let ir = compile_to_ir(
            r#"
            cap stdout : Stdout
            out-num of 42 via stdout
            "#,
        )
        .unwrap();
        let pe = emit_win64(&ir).unwrap();
        let opt = 0x40 + 24;

        let imp_rva = read_u32(&pe, opt + 120);
        let imp_size = read_u32(&pe, opt + 124);
        assert_eq!(imp_size, 40);
        let imp_off = rva_to_file_off(&pe, imp_rva);

        let ilt_rva = read_u32(&pe, imp_off);
        let dll_rva = read_u32(&pe, imp_off + 12);
        let iat_rva = read_u32(&pe, imp_off + 16);

        assert_eq!(iat_rva, read_u32(&pe, opt + 208)); // Matches DataDirectory[12]
        assert_eq!(read_u32(&pe, opt + 212), ((IMPORT_NAMES.len() + 1) * 8) as u32);

        let dll_off = rva_to_file_off(&pe, dll_rva);
        assert_eq!(&pe[dll_off..dll_off + 13], b"kernel32.dll\0");

        let ilt_off = rva_to_file_off(&pe, ilt_rva);
        let iat_off = rva_to_file_off(&pe, iat_rva);
        for (i, expected_name) in IMPORT_NAMES.iter().enumerate() {
            let ilt_entry = read_u64(&pe, ilt_off + i * 8);
            let iat_entry = read_u64(&pe, iat_off + i * 8);
            assert_eq!(ilt_entry, iat_entry);
            assert_eq!(ilt_entry >> 63, 0); // import by name
            let hn_off = rva_to_file_off(&pe, ilt_entry as u32);
            assert_eq!(read_u16(&pe, hn_off), 0); // hint
            let name_bytes = expected_name.as_bytes();
            assert_eq!(&pe[hn_off + 2..hn_off + 2 + name_bytes.len()], name_bytes);
            assert_eq!(pe[hn_off + 2 + name_bytes.len()], 0);
        }
        assert_eq!(read_u64(&pe, ilt_off + IMPORT_NAMES.len() * 8), 0);
        assert_eq!(read_u64(&pe, iat_off + IMPORT_NAMES.len() * 8), 0);
    }

    #[test]
    fn compiles_bench_scan_f64_and_def_fn() {
        let scan_src = include_str!("../../../bench/scan.kres");
        let scan_ir = compile_to_ir(scan_src).unwrap();
        let scan_pe = emit_win64(&scan_ir).unwrap();
        assert_eq!(&scan_pe[0..2], b"MZ");
        assert!(scan_pe.len() < 32 * 1024);

        let f64_src = r#"
            cap stdout : Stdout
            set-f64 of 2.0 to x
            sqrt-f64 of x to r
            out-f64 of r via stdout
        "#;
        let f64_ir = compile_to_ir(f64_src).unwrap();
        let f64_pe = emit_win64(&f64_ir).unwrap();
        assert_eq!(&f64_pe[0..2], b"MZ");

        let fn_src = r#"
            cap stdout : Stdout
            def-fn add-pair from a against b to out {
                set-val of (a + b) to out
            }
            add-pair from 19 against 23 to ans
            out-num of ans via stdout
        "#;
        let fn_ir = compile_to_ir(fn_src).unwrap();
        let fn_pe = emit_win64(&fn_ir).unwrap();
        assert_eq!(&fn_pe[0..2], b"MZ");

        let extra_src = r#"
            cap clock  : Clock
            cap arena  : Arena
            cap stdout : Stdout
            clock-ns via clock to t0
            alloc-slab in arena of 32 to buf
            slice-new of buf against 16 to sl
            slice-len of sl to slen
            slice-set-u64 !sl against 1 of 777
            slice-get-u64 of sl against 1 to val
            out-num of t0 via stdout
            out-num of slen via stdout
            out-num of val via stdout
        "#;
        let extra_ir = compile_to_ir(extra_src).unwrap();
        let extra_pe = emit_win64(&extra_ir).unwrap();
        assert_eq!(&extra_pe[0..2], b"MZ");
    }

    #[test]
    fn rejects_linux_only_syscalls_with_win64_backend_error() {
        let net_src = r#"
            cap net : Net
            sock-tcp via net to s
            close-sock !s via net
        "#;
        let ir = compile_to_ir(net_src).unwrap();
        let err = emit_win64(&ir).unwrap_err();
        assert!(matches!(
            err,
            CompileError::UnsupportedInBackend {
                backend: "win64",
                ..
            }
        ));
    }
}
