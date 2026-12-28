#![forbid(unsafe_code)]

pub mod arena_epoch;
pub mod ast;
pub mod checker;
pub mod cli;
pub mod codegen_arm64;
pub mod codegen_wgsl;
pub mod codegen_x64;
pub mod emit_arm64;
pub mod emit_macos_arm64;
pub mod emit_rust;
pub mod emit_win64;
pub mod emit_x64;
pub mod fmt;
pub mod gear2_emit;
pub mod ir;
pub mod lexer;
pub mod linearity;
pub mod lsp;
pub mod manifest;
pub mod modules;
pub mod par_check;
pub mod par_ir;
pub mod parser;
pub mod pkg;
pub mod proof_codec;
pub mod proof_gate;
pub mod runtime;
pub mod vcgen;
pub mod verify;

pub use ast::{
    BinOp, Case, CaseSlots, CompileError, Decl, EnumDef, EnumVariant, Expr, FieldType, FnDef,
    FnParams, MatchArm, Program, ResourceClass, RoleArg, Stmt, StructDef, StructField, TestDef,
    UseDecl, ValueType,
};
pub use emit_x64::CompileArtifact;
pub use fmt::format_kres;
pub use ir::{ArenaState, CallGraphStats, IrExpr, IrFn, IrProgram, IrStmt, MemWidth};
pub use lsp::LspServer;
pub use manifest::{
    build_manifest, format_compile_error_json, format_compile_ok_json, manifest_from_ir,
    manifest_to_json, ProgramManifest,
};
pub use modules::{parse_file_with_imports, parse_source_with_base, resolve_imports};
pub use pkg::{DependencySpec, LockEntry, Lockfile, Manifest, PkgError};
pub use runtime::{BufferLogger, Logger, RoutineError};

/// Single unified front-end pipeline: Source -> AST -> (DAG imports) -> Typed/Checked IR.
pub fn compile_to_ir(src: &str) -> Result<IrProgram, CompileError> {
    let prog = modules::parse_source_with_base(src, None)?;
    checker::check_and_lower(&prog)
}

/// Reads a `.kres` file, resolves its static `use` DAG relative to the file's directory,
/// and lowers it to checked IR.
pub fn compile_file_to_ir(path: &std::path::Path) -> Result<IrProgram, CompileError> {
    let prog = modules::parse_file_with_imports(path)?;
    checker::check_and_lower(&prog)
}

/// Compiles a `.kres` file (with `use` DAG resolution) directly to W^X Linux x86-64 ELF64.
pub fn compile_file_to_elf64(path: &std::path::Path) -> Result<CompileArtifact, CompileError> {
    let ir = compile_file_to_ir(path)?;
    emit_x64::emit_elf64(&ir)
}

/// Compiles `src` through the unified front-end to idiomatic Rust code.
pub fn compile_to_rust(fn_name: &str, src: &str) -> Result<String, CompileError> {
    let ir = compile_to_ir(src)?;
    emit_rust::emit_rust(fn_name, &ir)
}

/// Compiles `src` through the unified front-end to standalone Rust code with embedded runtime.
pub fn compile_to_rust_standalone(fn_name: &str, src: &str) -> Result<String, CompileError> {
    let ir = compile_to_ir(src)?;
    emit_rust::emit_rust_with_runtime(fn_name, &ir)
}

/// Compiles `src` through the unified front-end directly to a W^X Linux x86-64 ELF64 binary.
pub fn compile_with_stats(src: &str) -> Result<CompileArtifact, CompileError> {
    let ir = compile_to_ir(src)?;
    emit_x64::emit_elf64(&ir)
}

/// Convenience wrapper returning only raw ELF64 bytes.
pub fn compile_to_elf64(src: &str) -> Result<Vec<u8>, CompileError> {
    Ok(compile_with_stats(src)?.elf)
}

/// Compiles `src` through the unified front-end directly to a W^X Linux AArch64 ELF64 binary.
pub fn compile_arm64_with_stats(src: &str) -> Result<CompileArtifact, CompileError> {
    let ir = compile_to_ir(src)?;
    emit_arm64::emit_arm64_elf64(&ir)
}

/// Convenience wrapper returning only raw AArch64 ELF64 bytes.
pub fn compile_to_arm64_elf64(src: &str) -> Result<Vec<u8>, CompileError> {
    Ok(compile_arm64_with_stats(src)?.elf)
}

/// Compiles a `.kres` file (with `use` DAG resolution) directly to W^X Linux AArch64 ELF64.
pub fn compile_file_to_arm64_elf64(path: &std::path::Path) -> Result<CompileArtifact, CompileError> {
    let ir = compile_file_to_ir(path)?;
    emit_arm64::emit_arm64_elf64(&ir)
}

/// Compiles `src` directly to a W^X Windows x86-64 PE32+ `.exe` importing `kernel32.dll`.
pub fn compile_to_win64_pe(src: &str) -> Result<Vec<u8>, CompileError> {
    let ir = compile_to_ir(src)?;
    emit_win64::emit_win64(&ir)
}

/// Compiles `src` directly to an Apple Silicon Mach-O 64-bit binary with SHA-256 ad-hoc `LC_CODE_SIGNATURE`.
pub fn compile_to_macos_arm64_macho(src: &str) -> Result<Vec<u8>, CompileError> {
    let ir = compile_to_ir(src)?;
    emit_macos_arm64::emit_macos_arm64(&ir)
}

// ============================================================================
// Comprehensive Unified Frontend + Dual Backend Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn run_elf_args(name: &str, elf: &[u8], args: &[&str]) -> (i32, String, String) {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let path = std::env::temp_dir().join(format!(
            "kres_lang_{name}_{}",
            std::process::id()
        ));
        std::fs::write(&path, elf).expect("write temp elf");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x");

        let out = {
            let mut attempt = 0;
            loop {
                match Command::new(&path).args(args).output() {
                    Ok(o) => break o,
                    Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && attempt < 10 => {
                        attempt += 1;
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(e) => panic!("execute emitted ELF64: {e:?}"),
                }
            }
        };
        let _ = std::fs::remove_file(&path);
        (
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        )
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    fn run_elf(name: &str, elf: &[u8]) -> (i32, String, String) {
        run_elf_args(name, elf, &[])
    }

    // ---- 1. Lexer & Ergonomics: No `-` / `-ing` Morphological Guessing ----

    #[test]
    fn identifiers_with_ing_and_hyphens_are_parsed_as_nouns_not_verbs() {
        let src = r#"
            cap log : Logger
            raw ring : U64
            raw string : Bytes
            raw padding : U64
            raw missing : OptRaw
            raw scratch-buf : U64

            set-val of ((ring + padding) * (scratch-buf + 2)) to total
            out-log of string via log
            out-log of total via log
            if no missing {
                out-log of missing via log
                abort
            }
        "#;
        let rust = compile_to_rust("noun_check", src).unwrap();
        assert!(rust.contains("let mut total: u64 ="));
        assert!(rust.contains("scratch_buf"));
        assert!(rust.contains("log.log(&format!(\"{:?}\", &(string)));"));
        assert!(rust.contains("if missing.is_none() {"));
    }

    #[test]
    fn nested_expressions_and_multi_arg_diff_work_across_order_free_and_paren_calls() {
        let a = "
            raw x : U64
            raw y : U64
            diff from x against y to d1
            set-val of diff(of x, of y) to d2
            set-val of ((x + y) * 3) to scaled
        ";
        let b = "
            raw x : U64
            raw y : U64
            to d1 against y from x diff
            to d2 of diff(of x, of y) set-val
            to scaled of ((x + y) * 3) set-val
        ";
        assert_eq!(
            compile_to_rust("expr_fn", a).unwrap(),
            compile_to_rust("expr_fn", b).unwrap()
        );
    }

    // ---- 2. Invariants: OptRaw `if no`, Aliasing Ban, Arena Typestate, Logger Cap ----

    #[test]
    fn enforces_if_no_strictly_on_opt_raw_and_bans_double_negation() {
        let non_opt = "
            raw count : U64
            if no count {
                abort
            }
        ";
        assert_eq!(
            compile_to_rust("bad_opt", non_opt).unwrap_err(),
            CompileError::NonOptionalIfNo {
                line: 3,
                name: "count".into(),
                found: ValueType::U64,
            }
        );

        let double_neg = "
            raw item : OptRaw
            if no no item {
                abort
            }
        ";
        assert_eq!(
            compile_to_rust("double_neg", double_neg).unwrap_err(),
            CompileError::DoubleNegation { line: 3 }
        );

        let write_neg = "
            cap log : Logger
            raw item : OptRaw
            if no item {
                out-log of item via log
                set-some of 1 to item
            }
        ";
        assert_eq!(
            compile_to_rust("write_neg", write_neg).unwrap_err(),
            CompileError::WriteToNegatedAbsence {
                line: 6,
                name: "item".into(),
            }
        );
    }

    #[test]
    fn forbids_aliasing_same_variable_in_accusative_and_dative() {
        let src = "
            cap fuel : Fuel
            def-fn bump !x to out {
                add-val !x of 1
                set-val of x to out
            }
            set-val of 10 to val
            bump !val to val
        ";
        assert_eq!(
            compile_to_rust("alias", src).unwrap_err(),
            CompileError::AliasedArgs {
                line: 8,
                name: "val".into(),
            }
        );
    }

    #[test]
    fn enforces_ping_pong_arena_typestate_statically() {
        // Calling `wipe-standby` without prior `swap-arena` is a compile error.
        let bad_wipe = "
            cap arena : PingPongArena
            wipe-standby !arena
        ";
        assert!(matches!(
            compile_to_rust("bad_wipe", bad_wipe),
            Err(CompileError::InvalidArenaState { .. })
        ));

        // Double `swap-arena` without `wipe-standby` is a compile error.
        let double_swap = "
            cap arena : PingPongArena
            swap-arena !arena
            swap-arena !arena
        ";
        assert!(matches!(
            compile_to_rust("double_swap", double_swap),
            Err(CompileError::InvalidArenaState { .. })
        ));

        // Valid sequence: Idle -> StandbyFlushing -> Idle -> StandbyFlushing -> Idle.
        let ok = "
            cap arena : PingPongArena
            swap-arena !arena
            wipe-standby !arena
            swap-arena !arena
            wipe-standby !arena
        ";
        let emitted = compile_to_rust("ok_arena", ok).unwrap();
        assert!(emitted.contains("arena.swap_for_flush()?;"));
        assert!(emitted.contains("arena.complete_standby_flush(true);"));
    }

    #[test]
    fn out_log_requires_logger_capability_and_never_emits_dead_let() {
        let missing_log = "
            raw x : U64
            out-log of x
        ";
        assert_eq!(
            compile_to_rust("no_log", missing_log).unwrap_err(),
            CompileError::MissingCase {
                line: 3,
                verb: "out-log".into(),
                case: Case::Instrumental,
            }
        );

        let with_log = "
            cap log : Logger
            raw x : U64
            out-log of x via log
        ";
        let rust = compile_to_rust("with_log", with_log).unwrap();
        assert!(rust.contains("log.log("));
        assert!(!rust.contains("let _ = &"));
    }

    #[test]
    fn order_free_permutations_emit_byte_identical_rust() {
        let header = "
            cap  storage : BlockStore
            cap  net     : Transport
            cap  fuel    : Fuel
            live key     : Key16
            raw  payload : Bytes
            raw  peer    : PeerId
        ";

        let v1 = format!(
            "{header}
            fuel boot-wal of key via storage to wal
            fuel add-append !wal of payload via storage to seq
            fuel seal-commit !wal via storage to committed
            send-signal @peer of payload via net
            wipe-secret !key
            seal-close !wal
            "
        );
        let v2 = format!(
            "{header}
            to wal via storage of key boot-wal fuel
            via storage to seq of payload !wal add-append fuel
            to committed !wal via storage seal-commit fuel
            via net of payload send-signal @peer
            !key wipe-secret
            !wal seal-close
            "
        );
        assert_eq!(
            compile_to_rust("archive_step", &v1).unwrap(),
            compile_to_rust("archive_step", &v2).unwrap()
        );
    }

    #[test]
    fn generated_rust_actually_compiles_with_rustc_and_executes() {
        use std::process::Command;

        let src = r#"
            cap log : Logger
            raw a : U64
            raw b : U64
            raw missing : OptRaw

            set-val of ((a + b) * 4) to scaled
            diff from scaled against b to delta
            set-val of diff(of delta, of a) to rem
            out-log of scaled via log
            out-log of rem via log

            if rem > 20 {
                out-log of 999 via log
            } else {
                out-log of 111 via log
            }

            if no missing {
                out-log of missing via log
            }
        "#;

        let generated = compile_to_rust_standalone("compute_demo", src).unwrap();
        let harness = format!(
            "{generated}\nfn main() {{\n    let mut logger = BufferLogger::default();\n    compute_demo(&mut logger, 10, 5, None).expect(\"must succeed\");\n    assert_eq!(logger.entries, vec![\"60\", \"45\", \"999\", \"None\"]);\n}}\n"
        );

        let dir = std::env::temp_dir().join(format!("kres_rustc_check_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let rs_path = dir.join("gen.rs");
        let bin_path = dir.join("gen_bin");
        std::fs::write(&rs_path, harness).unwrap();

        let compile_out = Command::new("rustc")
            .args(["--edition", "2021", "-o"])
            .arg(&bin_path)
            .arg(&rs_path)
            .output()
            .expect("invoke rustc");
        assert!(
            compile_out.status.success(),
            "generated rust failed to compile:\n{}",
            String::from_utf8_lossy(&compile_out.stderr)
        );

        let run_out = Command::new(&bin_path).output().expect("run generated rust binary");
        let _ = std::fs::remove_dir_all(&dir);
        assert!(
            run_out.status.success(),
            "generated rust binary failed:\n{}",
            String::from_utf8_lossy(&run_out.stderr)
        );
    }

    // ---- 3. ELF64 Structure (3 PT_LOAD W^X + PT_GNU_STACK) ----

    #[test]
    fn elf64_emits_3_separate_pt_load_segments_and_non_exec_gnu_stack() {
        let src = r#"
            cap stdout : Stdout
            out-write of "ok\n" via stdout
        "#;
        let elf = compile_to_elf64(src).unwrap();

        assert_eq!(&elf[0..4], b"\x7fELF");
        let e_phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap()) as usize;
        let e_phentsize = u16::from_le_bytes(elf[54..56].try_into().unwrap()) as usize;
        let e_phnum = u16::from_le_bytes(elf[56..58].try_into().unwrap()) as usize;
        assert_eq!(e_phnum, 4);

        let read_ph = |idx: usize| -> (u32, u32, u64, u64, u64, u64) {
            let off = e_phoff + idx * e_phentsize;
            let p_type = u32::from_le_bytes(elf[off..off + 4].try_into().unwrap());
            let p_flags = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
            let p_offset = u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap());
            let p_vaddr = u64::from_le_bytes(elf[off + 16..off + 24].try_into().unwrap());
            let p_filesz = u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap());
            let p_memsz = u64::from_le_bytes(elf[off + 40..off + 48].try_into().unwrap());
            (p_type, p_flags, p_offset, p_vaddr, p_filesz, p_memsz)
        };

        // 0: .text (PT_LOAD, PF_R | PF_X = 5)
        let (t0, f0, _, v0, fs0, ms0) = read_ph(0);
        assert_eq!(t0, 1);
        assert_eq!(f0, 5);
        assert!(fs0 > 0 && ms0 == fs0);

        // 1: .rodata (PT_LOAD, PF_R = 4, separate page after .text)
        let (t1, f1, o1, v1, fs1, ms1) = read_ph(1);
        assert_eq!(t1, 1);
        assert_eq!(f1, 4);
        assert_eq!(o1 % 0x1000, 0);
        assert_eq!(v1 % 0x1000, 0);
        assert!(v1 >= v0 + ms0);
        assert!(fs1 > 0 && ms1 == fs1);

        // 2: .bss (PT_LOAD, PF_R | PF_W = 6, filesz = 0, 4 MiB arena + 36 KiB var/meta)
        let (t2, f2, _, v2, fs2, ms2) = read_ph(2);
        assert_eq!(t2, 1);
        assert_eq!(f2, 6);
        assert!(v2 >= v1 + ms1);
        assert_eq!(fs2, 0);
        assert_eq!(ms2, 0x0040_9000);

        // 3: PT_GNU_STACK (0x6474e551, PF_R | PF_W = 6 — non-executable stack!)
        let (t3, f3, _, _, _, _) = read_ph(3);
        assert_eq!(t3, 0x6474_E551);
        assert_eq!(f3, 6);
    }

    // ---- 4. Order-Free Equivalence & DAG Cycle Detector ----

    #[test]
    fn order_free_def_fn_and_call_sites_emit_byte_identical_elf64() {
        let a = "
            cap stdout : Stdout

            def-fn step-hex of mask !reg to prev via out : Stdout {
                set-val of reg to prev
                xor-state !reg of mask
                kingwen-step !reg
                out-num of reg via out
            }

            set-val of 0b010010 to s
            step-hex of 1 !s to old via stdout
        ";
        let b = "
            cap stdout : Stdout

            def-fn step-hex via out : Stdout to prev !reg of mask {
                to prev of reg set-val
                of mask !reg xor-state
                !reg kingwen-step
                via out of reg out-num
            }

            to s of 0b010010 set-val
            via stdout to old !s of 1 step-hex
        ";
        assert_eq!(compile_to_elf64(a).unwrap(), compile_to_elf64(b).unwrap());
    }

    #[test]
    fn cycle_detector_bans_direct_and_mutual_recursion() {
        let direct = "
            def-fn spin-self {
                spin-self
            }
            spin-self
        ";
        assert_eq!(
            compile_with_stats(direct).unwrap_err(),
            CompileError::RecursionCycle {
                line: 3,
                cycle: vec!["spin-self".into(), "spin-self".into()],
            }
        );

        let mutual = "
            def-fn tri-a { tri-b }
            def-fn tri-b { tri-c }
            def-fn tri-c { tri-a }
            tri-a
        ";
        assert_eq!(
            compile_with_stats(mutual).unwrap_err(),
            CompileError::RecursionCycle {
                line: 4,
                cycle: vec!["tri-a".into(), "tri-b".into(), "tri-c".into(), "tri-a".into()],
            }
        );
    }

    // ---- 5. Native x86-64 Silicon Execution Stress Tests ----

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn executes_arena_write_bounds_checked_read_sum_hash_and_branching_on_silicon() {
        let src = r#"
            cap stdout : Stdout
            cap arena  : Arena
            cap fuel   : Fuel

            // Mixes a byte into a bounded rolling polynomial hash (mod 1_000_000_007)
            // exercising mul, add, xor, rem, and multi-arg role-tagged calls.
            def-fn hash-mix from h against byte to next {
                set-val of (((h * 31) + (byte ^ 17)) % 1000000007) to next
            }

            set-fuel !fuel of 100
            alloc-slab in arena of 32 to buf

            // Write 8 bytes: 1, 2, 3, ..., 8 using nested arithmetic
            set-val of 0 to i
            looping fuel of 8 {
                store-u8 in arena from (buf + i) of (i + 1)
                add-val !i of 1
            }

            // Store and load a u64 sentinel at offset 16
            store-u64 in arena from (buf + 16) of ((100 + 23) * 1000)
            load-u64 in arena of (buf + 16) to sentinel

            // Read back the 8 bytes, sum them, and compute rolling hash
            set-val of 0 to i
            set-val of 0 to sum
            set-val of 7 to h
            looping fuel of 8 {
                load-u8 in arena of (buf + i) to byte
                add-val !sum of byte
                hash-mix from h against byte to h
                add-val !i of 1
            }

            // Exercise div, rem, comparison, and if/else
            set-val of (sum / 4) to quot
            set-val of (sum % 5) to rem
            out-num of sum via stdout
            out-num of quot via stdout
            out-num of rem via stdout
            out-num of sentinel via stdout
            out-num of h via stdout

            if sum == 36 {
                out-write of "SUM_OK\n" via stdout
            } else {
                out-write of "SUM_BAD\n" via stdout
            }

            set-none to maybe_val
            if no maybe_val {
                out-write of "OPT_NONE\n" via stdout
            } else {
                out-write of "OPT_SOME\n" via stdout
            }

            set-some of 42 to maybe_val
            if no maybe_val {
                out-write of "OPT_NONE\n" via stdout
            } else {
                out-write of "OPT_SOME\n" via stdout
            }
        "#;

        let mut expected_h: u64 = 7;
        for byte in 1u64..=8 {
            expected_h = (expected_h * 31 + (byte ^ 17)) % 1_000_000_007;
        }

        let art = compile_with_stats(src).unwrap();
        let (code, stdout, stderr) = run_elf("arena_hash", &art.elf);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(
            stdout,
            format!("36\n9\n1\n123000\n{expected_h}\nSUM_OK\nOPT_NONE\nOPT_SOME\n")
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn checked_mul_overflow_and_div_by_zero_trap_with_exit_101() {
        let div0 = "
            cap stdout : Stdout
            set-val of (42 / 0) to bad
            out-num of bad via stdout
        ";
        let (code, _, stderr) = run_elf("div0_101", &compile_to_elf64(div0).unwrap());
        assert_eq!(code, 101, "expected 101 on div0, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-5"));

        let mul_ovf = "
            cap stdout : Stdout
            set-val of (1000000000000 * 1000000000000) to bad
            out-num of bad via stdout
        ";
        let (code, _, stderr) = run_elf("mul_ovf_101", &compile_to_elf64(mul_ovf).unwrap());
        assert_eq!(code, 101, "expected 101 on mul overflow, got {code} ({stderr})");
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn arena_oob_traps_with_exit_104_and_fuel_exhaustion_traps_with_102() {
        // 1. OOB read past allocated slab (I-2 -> exit 104)
        let oob_src = "
            cap arena : Arena
            alloc-slab in arena of 8 to buf
            load-u8 in arena of (buf + 8) to bad
        ";
        let oob_elf = compile_to_elf64(oob_src).unwrap();
        let (code, _, stderr) = run_elf("oob_104", &oob_elf);
        assert_eq!(code, 104, "expected OOB trap 104, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-2"));

        // 2. OOB u64 load straddling slab end (I-2 -> exit 104)
        let oob_u64_src = "
            cap arena : Arena
            alloc-slab in arena of 8 to buf
            load-u64 in arena of (buf + 4) to bad
        ";
        let oob_u64_elf = compile_to_elf64(oob_u64_src).unwrap();
        let (code, _, stderr) = run_elf("oob_u64_104", &oob_u64_elf);
        assert_eq!(code, 104, "expected OOB u64 trap 104, got {code} ({stderr})");

        // 3. Use-after-wipe (reading freed slab after wipe-arena -> exit 104)
        let uaw_src = "
            cap arena : Arena
            alloc-slab in arena of 16 to buf
            wipe-arena !arena
            load-u8 in arena of buf to ghost
        ";
        let uaw_elf = compile_to_elf64(uaw_src).unwrap();
        let (code, _, _) = run_elf("uaw_104", &uaw_elf);
        assert_eq!(code, 104, "expected use-after-wipe trap 104, got {code}");

        // 4. Shared fuel exhaustion across nested calls (I-8 -> exit 102)
        let fuel_src = "
            cap fuel : Fuel
            def-fn burn-three f : Fuel {
                looping f of 3 {
                    set-val of 1 to x
                }
            }
            set-fuel !fuel of 5
            burn-three fuel
            burn-three fuel
        ";
        let fuel_elf = compile_to_elf64(fuel_src).unwrap();
        let (code, _, stderr) = run_elf("fuel_102", &fuel_elf);
        assert_eq!(code, 102, "expected fuel trap 102, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-8"));
    }

    // ---- 6. Self-Hosting / Bare-Metal Gaps: 4 MiB Arena, Args, File I/O, u32/Copy ----

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn arena_4mib_boundary_and_overflow_trap_103() {
        // Exact 4 MiB allocation succeeds
        let ok_src = "
            cap arena : Arena
            cap stdout : Stdout
            alloc-slab in arena of 0x00400000 to big
            store-u32 in arena from (big + 0x003FFFFC) of 0xDEADBEEF
            load-u32 in arena of (big + 0x003FFFFC) to got
            out-num of got via stdout
        ";
        let (code, stdout, stderr) = run_elf("arena_4mib_ok", &compile_to_elf64(ok_src).unwrap());
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, format!("{}\n", 0xDEAD_BEEFu64));

        // 4 MiB + 1 byte overflows -> trap 103
        let ovf_src = "
            cap arena : Arena
            alloc-slab in arena of 0x00400001 to too_big
        ";
        let (code, _, stderr) = run_elf("arena_4mib_ovf", &compile_to_elf64(ovf_src).unwrap());
        assert_eq!(code, 103, "expected arena trap 103, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-6"));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn cli_args_copy_len_count_and_oob_trap_104() {
        let src = r#"
            cap args   : Args
            cap arena  : Arena
            cap stdout : Stdout

            arg-count via args to n
            out-num of n via stdout
            arg-len of 1 via args to l1
            out-num of l1 via stdout
            arg-copy of 1 in arena via args to p1
            load-u8 in arena of p1 to first_ch
            load-u8 in arena of (p1 + l1) to nul_ch
            out-num of first_ch via stdout
            out-num of nul_ch via stdout
        "#;
        let elf = compile_to_elf64(src).unwrap();
        let (code, stdout, stderr) = run_elf_args("args_ok", &elf, &["hello", "world"]);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, format!("3\n5\n{}\n0\n", b'h'));

        // OOB argv index -> trap 104
        let (code, _, stderr) = run_elf_args("args_oob", &elf, &[]);
        assert_eq!(code, 104, "expected OOB trap 104, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-2"));
    }

    #[test]
    fn linear_fd_invariants_reject_leak_use_after_close_and_seal_close() {
        let leak = r#"
            cap fs : Fs
            open-read of "/dev/null" via fs to fd
        "#;
        assert!(matches!(
            compile_to_elf64(leak),
            Err(CompileError::OrphanedLiveResource { name, .. }) if name == "fd"
        ));

        let use_after_close = r#"
            cap fs    : Fs
            cap arena : Arena
            alloc-slab in arena of 8 to buf
            open-read of "/dev/null" via fs to fd
            close-fd !fd via fs
            read-fd !fd in arena of buf against 8 via fs to n
        "#;
        assert!(matches!(
            compile_to_elf64(use_after_close),
            Err(CompileError::UseAfterConsume { name, .. }) if name == "fd"
        ));

        let cond_close = r#"
            cap fs : Fs
            set-val of 1 to flag
            open-read of "/dev/null" via fs to fd
            if flag == 1 {
                close-fd !fd via fs
            }
        "#;
        assert!(matches!(
            compile_to_elf64(cond_close),
            Err(CompileError::ConditionalLiveConsume { name, .. }) if name == "fd"
        ));

        let wrong_close = r#"
            cap fs : Fs
            open-read of "/dev/null" via fs to fd
            seal-close !fd
        "#;
        assert!(matches!(
            compile_to_elf64(wrong_close),
            Err(CompileError::TypeMismatch { .. })
        ));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn file_io_u32_mem_copy_and_str_copy_roundtrip_and_io_trap_105() {
        let tmp_path = std::env::temp_dir().join(format!(
            "kres_lang_io_rt_{}.bin",
            std::process::id()
        ));
        let path_str = tmp_path.to_str().unwrap();

        let src = format!(
            r#"
            cap fs     : Fs
            cap arena  : Arena
            cap stdout : Stdout

            str-copy in arena of "KRES!" to sptr
            alloc-slab in arena of 16 to dst
            mem-copy in arena !dst from sptr against 5
            // Test overlapping copy within dst (shift right by 2)
            set-val of (dst + 2) to dst_shift
            mem-copy in arena !dst_shift from dst against 5
            store-u32 in arena from (dst + 8) of 0x12345678

            open-create of "{path_str}" via fs to wfd
            write-fd !wfd in arena of dst against 12 via fs to nw
            chmod-fd !wfd of 0o644 via fs
            close-fd !wfd via fs

            alloc-slab in arena of 16 to rbuf
            open-read of "{path_str}" via fs to rfd
            read-fd !rfd in arena of rbuf against 16 via fs to nr
            close-fd !rfd via fs

            load-u8 in arena of (rbuf + 2) to b2
            load-u8 in arena of (rbuf + 6) to b6
            load-u32 in arena of (rbuf + 8) to w32
            out-num of nw via stdout
            out-num of nr via stdout
            out-num of b2 via stdout
            out-num of b6 via stdout
            out-num of w32 via stdout
        "#
        );

        let (code, stdout, stderr) = run_elf("file_io_rt", &compile_to_elf64(&src).unwrap());
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(
            stdout,
            format!("12\n12\n{}\n{}\n{}\n", b'K', b'!', 0x1234_5678u64)
        );

        // Missing file -> trap 105
        let bad_io = r#"
            cap fs : Fs
            open-read of "/nonexistent_kres_path_999999" via fs to fd
            close-fd !fd via fs
        "#;
        let (code, _, stderr) = run_elf("io_trap_105", &compile_to_elf64(bad_io).unwrap());
        assert_eq!(code, 105, "expected I/O trap 105, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-4"));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn write_fd_and_read_fd_oob_trap_104() {
        let tmp_path = std::env::temp_dir().join(format!(
            "kres_lang_oob_io_{}.bin",
            std::process::id()
        ));
        let path_str = tmp_path.to_str().unwrap();

        let src = format!(
            r#"
            cap fs    : Fs
            cap arena : Arena
            alloc-slab in arena of 8 to buf
            open-create of "{path_str}" via fs to wfd
            write-fd !wfd in arena of buf against 9 via fs to nw
            close-fd !wfd via fs
        "#
        );
        let (code, _, stderr) = run_elf("write_fd_oob", &compile_to_elf64(&src).unwrap());
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(code, 104, "expected OOB trap 104, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-2"));
    }

    // ---- 7. Typed Structs in Arena ----

    #[test]
    fn typed_struct_layout_alignment_and_compile_time_field_checks() {
        let src = r#"
            struct Packet {
                tag   : U8,
                seq   : U32,
                flags : U8,
                addr  : U64,
            }
            cap arena : Arena
            alloc-struct of Packet in arena to pkt
            set-field !pkt.tag of 7 in arena
            get-field of pkt.addr in arena to a
        "#;
        let ir = compile_to_ir(src).unwrap();
        assert_eq!(ir.structs.len(), 1);
        let p = &ir.structs[0];
        assert_eq!(p.name, "Packet");
        assert_eq!(p.align, 8);
        assert_eq!(p.fields[0].offset, 0);  // U8 tag
        assert_eq!(p.fields[1].offset, 4);  // U32 seq (aligned to 4)
        assert_eq!(p.fields[2].offset, 8);  // U8 flags
        assert_eq!(p.fields[3].offset, 16); // U64 addr (aligned to 8)
        assert_eq!(p.size, 24);

        let bad_field = r#"
            struct Packet { tag : U8 }
            cap arena : Arena
            alloc-struct of Packet in arena to pkt
            get-field of pkt.missing in arena to v
        "#;
        assert!(matches!(
            compile_to_elf64(bad_field),
            Err(CompileError::UnknownField { struct_name, field, .. })
                if struct_name == "Packet" && field == "missing"
        ));

        let bad_struct = r#"
            cap arena : Arena
            alloc-struct of Nope in arena to p
        "#;
        assert!(matches!(
            compile_to_elf64(bad_struct),
            Err(CompileError::UnknownStruct { name, .. }) if name == "Nope"
        ));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn typed_struct_roundtrip_zero_init_and_oob_trap_104() {
        let src = r#"
            struct Header {
                magic : U32,
                flags : U8,
                ver   : U8,
                len   : U32,
                entry : U64,
            }
            cap arena  : Arena
            cap stdout : Stdout

            alloc-struct of Header in arena to h
            // Verify zero-initialization
            get-field of h.entry in arena to z
            out-num of z via stdout

            // Populate and read back all field widths
            set-field !h.magic of 0x464C457F in arena
            set-field !h.flags of 2 in arena
            set-field !h.ver   of 1 in arena
            set-field !h.len   of 512 in arena
            set-field !h.entry of 0x00400120 in arena

            get-field of h.magic in arena to m
            get-field of h.flags in arena to f
            get-field of h.ver   in arena to v
            get-field of h.len   in arena to l
            get-field of h.entry in arena to e
            out-num of m via stdout
            out-num of f via stdout
            out-num of v via stdout
            out-num of l via stdout
            out-num of e via stdout

            // Wipe arena and allocate again -> must still be zero-initialized
            wipe-arena !arena
            alloc-struct of Header in arena to h2
            get-field of h2.magic in arena to m2
            out-num of m2 via stdout
        "#;
        let (code, stdout, stderr) = run_elf("struct_rt", &compile_to_elf64(src).unwrap());
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(
            stdout,
            format!("0\n{}\n2\n1\n512\n{}\n0\n", 0x464C_457Fu64, 0x0040_0120u64)
        );

        // OOB field access after wipe-arena -> trap 104
        let oob = r#"
            struct Header { magic : U32, entry : U64 }
            cap arena : Arena
            alloc-struct of Header in arena to h
            wipe-arena !arena
            get-field of h.entry in arena to bad
        "#;
        let (code, _, stderr) = run_elf("struct_oob_104", &compile_to_elf64(oob).unwrap());
        assert_eq!(code, 104, "expected OOB trap 104, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-2"));
    }

    // ---- 8. Recoverable I/O Errors via `if no` ----

    #[test]
    fn try_open_and_unwrap_fd_enforce_linear_fd_and_negation_rules() {
        let leak = r#"
            cap fs : Fs
            try-open-read of "/dev/null" via fs to opt_fd
            unwrap-fd !opt_fd to fd
        "#;
        assert!(matches!(
            compile_to_elf64(leak),
            Err(CompileError::OrphanedLiveResource { name, .. }) if name == "fd"
        ));

        let unwrap_in_if_no = r#"
            cap fs : Fs
            try-open-read of "/dev/null" via fs to opt_fd
            if no opt_fd {
                unwrap-fd !opt_fd to fd
                close-fd !fd via fs
            }
        "#;
        assert!(matches!(
            compile_to_elf64(unwrap_in_if_no),
            Err(CompileError::WriteToNegatedAbsence { name, .. }) if name == "opt_fd"
        ));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn recoverable_try_open_handles_missing_file_via_if_no_and_succeeds_with_close_fd() {
        let missing_src = r#"
            cap fs     : Fs
            cap stdout : Stdout
            cap proc   : Process

            try-open-read of "/nonexistent_kres_recoverable_12345" via fs to opt_fd
            if no opt_fd {
                out-write of "RECOVERED_MISSING\n" via stdout
                seal-exit of 42 via proc
            }
            unwrap-fd !opt_fd to fd
            close-fd !fd via fs
            out-write of "UNEXPECTED\n" via stdout
        "#;
        let (code, stdout, stderr) = run_elf("try_open_miss", &compile_to_elf64(missing_src).unwrap());
        assert_eq!(code, 42, "expected clean exit 42 (not trap 105), got {code} ({stderr})");
        assert_eq!(stdout, "RECOVERED_MISSING\n");
        assert!(!stderr.contains("FAIL-STOP"));

        let tmp_path = std::env::temp_dir().join(format!(
            "kres_lang_try_open_ok_{}.txt",
            std::process::id()
        ));
        let path_str = tmp_path.to_str().unwrap();

        let ok_src = format!(
            r#"
            cap fs     : Fs
            cap arena  : Arena
            cap stdout : Stdout
            cap proc   : Process

            str-copy in arena of "HELLO_OPT" to msg
            try-open-create of "{path_str}" via fs to opt_w
            if no opt_w {{
                out-write of "CREATE_FAIL\n" via stdout
                seal-exit of 1 via proc
            }}
            unwrap-fd !opt_w to wfd
            write-fd !wfd in arena of msg against 9 via fs to nw
            close-fd !wfd via fs

            alloc-slab in arena of 16 to rbuf
            try-open-read of "{path_str}" via fs to opt_r
            if no opt_r {{
                out-write of "READ_FAIL\n" via stdout
                seal-exit of 1 via proc
            }}
            unwrap-fd !opt_r to rfd
            read-fd !rfd in arena of rbuf against 16 via fs to nr
            close-fd !rfd via fs

            load-u8 in arena of rbuf to first
            load-u8 in arena of (rbuf + 8) to last
            out-num of nw via stdout
            out-num of nr via stdout
            out-num of first via stdout
            out-num of last via stdout
        "#
        );
        let (code, stdout, stderr) = run_elf("try_open_ok", &compile_to_elf64(&ok_src).unwrap());
        let _ = std::fs::remove_file(&tmp_path);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, format!("9\n9\n{}\n{}\n", b'H', b'T'));
    }

    // ---- 9. Capability-Gated IPC / Sockets ----

    #[test]
    fn socket_capability_and_linear_sock_invariants_enforced() {
        let leaked_sock = r#"
            cap net : Net
            sock-pair via net to a, b
            close-sock !a via net
        "#;
        assert!(matches!(
            compile_to_elf64(leaked_sock),
            Err(CompileError::OrphanedLiveResource { name, .. }) if name == "b"
        ));

        let no_net_cap = r#"
            sock-tcp via net to s
            close-sock !s via net
        "#;
        assert!(matches!(
            compile_to_elf64(no_net_cap),
            Err(CompileError::UndefinedIdent { name, .. }) if name == "net"
        ));

        let wrong_close = r#"
            cap net : Net
            sock-tcp via net to s
            seal-close !s
        "#;
        assert!(matches!(
            compile_to_elf64(wrong_close),
            Err(CompileError::TypeMismatch { .. })
        ));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn socket_pair_ipc_send_recv_roundtrip_and_oob_trap_104_on_silicon() {
        let src = r#"
            cap net    : Net
            cap arena  : Arena
            cap stdout : Stdout

            str-copy in arena of "PING!" to tx
            alloc-slab in arena of 16 to rx

            sock-pair via net to sock_a, sock_b
            sock-send !sock_a in arena of tx against 5 via net to sent
            sock-recv !sock_b in arena of rx against 16 via net to got
            close-sock !sock_a via net
            close-sock !sock_b via net

            load-u8 in arena of (rx + 0) to c0
            load-u8 in arena of (rx + 4) to c4
            out-num of sent via stdout
            out-num of got via stdout
            out-num of c0 via stdout
            out-num of c4 via stdout
        "#;
        let (code, stdout, stderr) = run_elf("sock_ipc", &compile_to_elf64(src).unwrap());
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, format!("5\n5\n{}\n{}\n", b'P', b'!'));

        // sock-recv OOB -> trap 104
        let oob = r#"
            cap net   : Net
            cap arena : Arena
            alloc-slab in arena of 4 to rx
            sock-pair via net to a, b
            sock-recv !b in arena of rx against 8 via net to got
            close-sock !a via net
            close-sock !b via net
        "#;
        let (code, _, stderr) = run_elf("sock_oob_104", &compile_to_elf64(oob).unwrap());
        assert_eq!(code, 104, "expected OOB trap 104, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-2"));
    }

    // ---- 10. Stage-1 Self-Hosting Bootstrap (`examples/mini_kresc.kres`) ----

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn stage1_mini_kresc_compiles_and_executes_kres_program_on_silicon() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let compiler_src = include_str!("../../../examples/mini_kresc.kres");
        let stage1_elf = compile_to_elf64(compiler_src)
            .expect("examples/mini_kresc.kres must compile cleanly");

        let dir = std::env::temp_dir().join(format!("kres_stage1_boot_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stage1_bin = dir.join("stage1_kresc");
        let input_kres = dir.join("hello.kres");
        let out_bin = dir.join("stage1_out");

        std::fs::write(&stage1_bin, &stage1_elf).unwrap();
        std::fs::set_permissions(&stage1_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        // 1. Verify recoverable `if no` path on missing input file
        let miss = Command::new(&stage1_bin)
            .arg(dir.join("does_not_exist.kres"))
            .arg(&out_bin)
            .output()
            .expect("run stage1_kresc on missing file");
        assert_eq!(miss.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&miss.stdout).contains("input file not found"),
            "stdout: {}",
            String::from_utf8_lossy(&miss.stdout)
        );

        // 2. Compile a real `.kres` program using Stage-1 Kres-in-Kres compiler
        let target_src = r#"
// Sample program compiled by Kres-in-Kres Stage-1 compiler!
cap stdout : Stdout
cap proc   : Process

out-write of "Hello from Stage-1 Kres!\n" via stdout
set-val of 100 to acc
set-val of 25 to delta
add-val !acc of delta
sub-val !acc of 83
out-num of acc via stdout
add-val !acc of 500
out-num of acc via stdout
seal-exit of 7 via proc
"#;
        std::fs::write(&input_kres, target_src).unwrap();

        let build = Command::new(&stage1_bin)
            .arg(&input_kres)
            .arg(&out_bin)
            .output()
            .expect("run stage1_kresc");
        assert!(
            build.status.success(),
            "stage1_kresc failed ({:?}): stdout={} stderr={}",
            build.status.code(),
            String::from_utf8_lossy(&build.stdout),
            String::from_utf8_lossy(&build.stderr)
        );

        // 3. Execute the ELF64 binary forged by Stage-1 Kres-in-Kres compiler!
        let run = Command::new(&out_bin)
            .output()
            .expect("execute stage1_out");
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(run.status.code(), Some(7), "expected exit 7, stderr: {}", String::from_utf8_lossy(&run.stderr));
        assert_eq!(
            String::from_utf8_lossy(&run.stdout),
            "Hello from Stage-1 Kres!\n42\n542\n"
        );
    }

    // ---- 11. True Fixed-Point Self-Hosting Bootstrap (`selfhost/kresc.kres`) ----

    #[test]
    fn break_outside_looping_is_rejected() {
        let bad = "
            set-val of 1 to x
            break
        ";
        assert_eq!(
            compile_to_elf64(bad).unwrap_err(),
            CompileError::BreakOutsideLoop { line: 3 }
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn fixed_point_self_hosting_bootstrap_stage2_equals_stage3() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let selfhost_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../selfhost/kresc.kres");
        let selfhost_src = std::fs::read_to_string(&selfhost_path)
            .expect("read selfhost/kresc.kres");

        let dir = std::env::temp_dir().join(format!("kres_fixed_point_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stage1_bin = dir.join("stage1_kresc");
        let stage2_bin = dir.join("stage2_kresc");
        let stage3_bin = dir.join("stage3_kresc");
        let demo_src_path = dir.join("demo.kres");
        let demo_bin = dir.join("demo_bin");

        // Stage 1: Rust `kresc` -> stage1_kresc
        let stage1_elf = compile_to_elf64(&selfhost_src)
            .expect("Rust kresc must compile selfhost/kresc.kres");
        std::fs::write(&stage1_bin, &stage1_elf).unwrap();
        std::fs::set_permissions(&stage1_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        // Stage 2: stage1_kresc -> stage2_kresc
        let s2 = Command::new(&stage1_bin)
            .arg(&selfhost_path)
            .arg(&stage2_bin)
            .output()
            .expect("run stage1_kresc");
        assert!(
            s2.status.success(),
            "stage1 -> stage2 failed ({:?}): stdout={} stderr={}",
            s2.status.code(),
            String::from_utf8_lossy(&s2.stdout),
            String::from_utf8_lossy(&s2.stderr)
        );

        // Stage 3: stage2_kresc -> stage3_kresc
        let s3 = Command::new(&stage2_bin)
            .arg(&selfhost_path)
            .arg(&stage3_bin)
            .output()
            .expect("run stage2_kresc");
        assert!(
            s3.status.success(),
            "stage2 -> stage3 failed ({:?}): stdout={} stderr={}",
            s3.status.code(),
            String::from_utf8_lossy(&s3.stdout),
            String::from_utf8_lossy(&s3.stderr)
        );

        // Fixed-Point Proof: stage2_kresc == stage3_kresc byte-for-byte!
        let stage2_bytes = std::fs::read(&stage2_bin).expect("read stage2_kresc");
        let stage3_bytes = std::fs::read(&stage3_bin).expect("read stage3_kresc");
        assert!(!stage2_bytes.is_empty());
        assert_eq!(stage2_bytes, stage3_bytes, "Stage 2 and Stage 3 must be byte-for-byte identical");

        // Verify W^X ELF64 layout (3 PT_LOAD: R E, R, RW BSS + PT_GNU_STACK RW)
        assert_eq!(&stage3_bytes[0..4], b"\x7fELF");
        let e_phoff = u64::from_le_bytes(stage3_bytes[32..40].try_into().unwrap()) as usize;
        let e_phentsize = u16::from_le_bytes(stage3_bytes[54..56].try_into().unwrap()) as usize;
        let e_phnum = u16::from_le_bytes(stage3_bytes[56..58].try_into().unwrap()) as usize;
        assert_eq!(e_phnum, 4);

        let read_ph = |idx: usize| -> (u32, u32, u64, u64, u64, u64) {
            let off = e_phoff + idx * e_phentsize;
            (
                u32::from_le_bytes(stage3_bytes[off..off + 4].try_into().unwrap()),
                u32::from_le_bytes(stage3_bytes[off + 4..off + 8].try_into().unwrap()),
                u64::from_le_bytes(stage3_bytes[off + 8..off + 16].try_into().unwrap()),
                u64::from_le_bytes(stage3_bytes[off + 16..off + 24].try_into().unwrap()),
                u64::from_le_bytes(stage3_bytes[off + 32..off + 40].try_into().unwrap()),
                u64::from_le_bytes(stage3_bytes[off + 40..off + 48].try_into().unwrap()),
            )
        };
        let (t0, f0, _, v0, fs0, ms0) = read_ph(0);
        assert_eq!((t0, f0), (1, 5)); // PT_LOAD .text PF_R | PF_X
        assert!(fs0 > 0 && ms0 == fs0);
        let (t1, f1, o1, v1, fs1, ms1) = read_ph(1);
        assert_eq!((t1, f1), (1, 4)); // PT_LOAD .rodata PF_R
        assert_eq!(o1 % 0x1000, 0);
        assert_eq!(v1 % 0x1000, 0);
        assert!(v1 >= v0 + ms0);
        assert!(fs1 > 0 && ms1 == fs1);
        let (t2, f2, _, v2, fs2, ms2) = read_ph(2);
        assert_eq!((t2, f2), (1, 6)); // PT_LOAD .bss PF_R | PF_W
        assert!(v2 >= v1 + ms1);
        assert_eq!((fs2, ms2), (0, 0x0040_9000));
        let (t3, f3, _, _, _, _) = read_ph(3);
        assert_eq!((t3, f3), (0x6474_E551, 6)); // PT_GNU_STACK PF_R | PF_W

        // Verify stage3_kresc handles missing input via recoverable `if no`
        let miss = Command::new(&stage3_bin)
            .arg(dir.join("missing.kres"))
            .arg(&demo_bin)
            .output()
            .expect("run stage3_kresc on missing file");
        assert_eq!(miss.status.code(), Some(1));
        assert!(String::from_utf8_lossy(&miss.stdout).contains("input file not found"));

        // End-to-end execution: stage3_kresc compiles & executes a real .kres program
        let demo_src = r#"
cap stdout : Stdout
cap arena  : Arena
cap proc   : Process
cap fuel   : Fuel

def-fn hash-step from h against x to next {
    set-val of (((h * 31) + (x ^ 17)) % 1000000007) to next
}

set-fuel !fuel of 10000
alloc-slab in arena of 32 to buf
set-val of 0 to i
looping fuel of 16 {
    if i == 8 { break }
    store-u8 in arena from (buf + i) of (i + 1)
    add-val !i of 1
}

set-val of 0 to j
set-val of 0 to sum
set-val of 7 to h
looping fuel of 8 {
    load-u8 in arena of (buf + j) to b
    add-val !sum of b
    hash-step from h against b to h
    add-val !j of 1
}

out-write of "Self-hosted Kres stage3 OK!\n" via stdout
out-num of sum via stdout
out-num of h via stdout
if sum == 36 {
    out-write of "CHECK=PASS\n" via stdout
} else {
    out-write of "CHECK=FAIL\n" via stdout
}
seal-exit of 42 via proc
"#;
        std::fs::write(&demo_src_path, demo_src).unwrap();

        let build = Command::new(&stage3_bin)
            .arg(&demo_src_path)
            .arg(&demo_bin)
            .output()
            .expect("stage3_kresc compile demo");
        assert!(
            build.status.success(),
            "stage3_kresc failed to compile demo: {:?}",
            build.status.code()
        );

        let run = Command::new(&demo_bin).output().expect("execute demo_bin");
        let _ = std::fs::remove_dir_all(&dir);

        let mut expected_h: u64 = 7;
        for byte in 1u64..=8 {
            expected_h = (expected_h * 31 + (byte ^ 17)) % 1_000_000_007;
        }
        assert_eq!(run.status.code(), Some(42));
        assert_eq!(
            String::from_utf8_lossy(&run.stdout),
            format!("Self-hosted Kres stage3 OK!\n36\n{expected_h}\nCHECK=PASS\n")
        );
    }

    // ---- 12. Peephole Magic Multiply, `try-alloc-slab`, & 4-Ring Trust ----

    #[test]
    fn magic_u64_is_exact_across_edge_cases_and_add_flag_divisors() {
        let divisors: &[u64] = &[
            3,
            5,
            6,
            7,
            9,
            10,
            11,
            13,
            31,
            63,
            100,
            127,
            255,
            1_000,
            1_000_000_007,
            1_000_000_009,
            (1u64 << 63) - 1,
        ];
        let mut saw_add_true = false;
        let mut saw_add_false = false;
        for &d in divisors {
            let m = emit_x64::magic_u64(d);
            if m.add {
                saw_add_true = true;
                assert!(m.shift >= 1, "shift must be >= 1 when add=true for d={d}");
            } else {
                saw_add_false = true;
            }
            let inputs = [
                0u64,
                1,
                d - 1,
                d,
                d + 1,
                2 * d - 1,
                2 * d,
                2 * d + 1,
                31_000_000_441,
                1u64 << 32,
                (1u64 << 63) - 1,
                1u64 << 63,
                u64::MAX - 1,
                u64::MAX,
            ];
            for n in inputs {
                let hi = (((n as u128) * (m.magic as u128)) >> 64) as u64;
                let q = if m.add {
                    (hi + ((n - hi) >> 1)) >> (m.shift - 1)
                } else {
                    hi >> m.shift
                };
                assert_eq!(q, n / d, "mismatch for n={n} d={d} m={m:?}");
                let r = n - q.wrapping_mul(d);
                assert_eq!(r, n % d, "rem mismatch for n={n} d={d} m={m:?}");
            }
        }
        assert!(saw_add_true && saw_add_false);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn peephole_constant_div_rem_matches_hardware_on_silicon() {
        let src = r#"
            cap stdout : Stdout
            def-fn check-d of n to out {
                out-num of (n / 1) via stdout
                out-num of (n % 1) via stdout
                out-num of (n / 8) via stdout
                out-num of (n % 8) via stdout
                out-num of (n / 7) via stdout
                out-num of (n % 7) via stdout
                out-num of (n / 1000000007) via stdout
                out-num of (n % 1000000007) via stdout
                out-num of (n / 18446744073709551615) via stdout
                out-num of (n % 18446744073709551615) via stdout
                set-val of 0 to out
            }
            set-val of 0 to z
            set-val of 1 to one
            set-val of 1000000006 to dm1
            set-val of 1000000007 to deq
            set-val of 1000000008 to dp1
            set-val of 31000000441 to big
            set-val of 18446744073709551615 to mx
            check-d of z to r
            check-d of one to r
            check-d of dm1 to r
            check-d of deq to r
            check-d of dp1 to r
            check-d of big to r
            check-d of mx to r
        "#;
        // NOTE: check-d uses stdout so let's annotate it ring 2 explicitly too
        let src = src.replace("def-fn check-d of n to out {", "def-fn check-d ring 2 of n to out {");
        // Actually check-d uses outer cap? No, let's pass via out : Stdout properly.
        let _ = src;
        let src = r#"
            cap stdout : Stdout
            def-fn check-d ring 2 of n via out : Stdout {
                out-num of (n / 1) via out
                out-num of (n % 1) via out
                out-num of (n / 8) via out
                out-num of (n % 8) via out
                out-num of (n / 7) via out
                out-num of (n % 7) via out
                out-num of (n / 1000000007) via out
                out-num of (n % 1000000007) via out
                out-num of (n / 18446744073709551615) via out
                out-num of (n % 18446744073709551615) via out
            }
            check-d of 0 via stdout
            check-d of 1 via stdout
            check-d of 1000000006 via stdout
            check-d of 1000000007 via stdout
            check-d of 1000000008 via stdout
            check-d of 31000000441 via stdout
            check-d of 18446744073709551615 via stdout
        "#;
        let mut expected = String::new();
        for n in [
            0u64,
            1,
            1_000_000_006,
            1_000_000_007,
            1_000_000_008,
            31_000_000_441,
            u64::MAX,
        ] {
            for d in [1u64, 8, 7, 1_000_000_007, u64::MAX] {
                expected.push_str(&format!("{}\n{}\n", n / d, n % d));
            }
        }
        let (code, stdout, stderr) = run_elf("peephole_div", &compile_to_elf64(src).unwrap());
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, expected);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn try_alloc_slab_returns_none_on_backpressure_and_advances_on_success() {
        let src = r#"
            cap arena  : Arena
            cap stdout : Stdout

            try-alloc-slab in arena of 0x00500000 to too_big
            if no too_big {
                out-write of "BACKPRESSURE_NO\n" via stdout
            } else {
                out-write of "BAD_YES\n" via stdout
            }
            arena-used in arena to u0
            out-num of u0 via stdout

            try-alloc-slab in arena of 64 to ok_buf
            if no ok_buf {
                out-write of "BAD_NO\n" via stdout
            } else {
                out-write of "ALLOC_OK\n" via stdout
            }
            arena-used in arena to u1
            out-num of u1 via stdout

            try-alloc-slab in arena of 0xFFFFFFFFFFFFFFFF to wrap_big
            if no wrap_big {
                out-write of "WRAP_NO\n" via stdout
            } else {
                out-write of "BAD_WRAP\n" via stdout
            }
        "#;
        let (code, stdout, stderr) = run_elf("try_alloc_slab", &compile_to_elf64(src).unwrap());
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, "BACKPRESSURE_NO\n0\nALLOC_OK\n64\nWRAP_NO\n");
    }

    #[test]
    fn trust_rings_enforce_capability_and_transitive_call_ceilings() {
        // Valid: ring 2 calls ring 1 calls ring 0
        let ok = r#"
            cap arena  : Arena
            cap stdout : Stdout
            def-fn pure-hash ring 0 of x to out {
                set-val of (((x * 31) + 7) % 1000000007) to out
            }
            def-fn arena-work ring 1 of x in a : Arena to out {
                alloc-slab in a of 8 to p
                pure-hash of x to out
                store-u64 in a from p of out
            }
            def-fn os-entry ring 2 of x in a : Arena via s : Stdout {
                arena-work of x in a to h
                out-num of h via s
            }
            os-entry of 42 in arena via stdout
        "#;
        let ir = compile_to_ir(ok).unwrap();
        assert_eq!(ir.fns.len(), 3);

        // Violation 1: ring 0 declaring ring 2 capability (Stdout)
        let bad_cap = r#"
            cap stdout : Stdout
            def-fn bad ring 0 via s : Stdout {
                out-write of "nope\n" via s
            }
        "#;
        assert_eq!(
            compile_to_ir(bad_cap).unwrap_err(),
            CompileError::RingViolation {
                line: 3,
                fn_name: "bad".into(),
                allowed_ring: 0,
                required_ring: 2,
            }
        );

        // Violation 2: ring 1 calling unannotated ring 3 function (Net)
        let bad_call = r#"
            cap net : Net
            def-fn net-op via n : Net {
                sock-tcp via n to s
                close-sock !s via n
            }
            def-fn mid via n : Net {
                net-op via n
            }
            def-fn caller ring 1 via n : Net {
                mid via n
            }
        "#;
        // caller itself declares `via n : Net` (ring 3 > 1) -> caught at cap check
        assert_eq!(
            compile_to_ir(bad_call).unwrap_err(),
            CompileError::RingViolation {
                line: 10,
                fn_name: "caller".into(),
                allowed_ring: 1,
                required_ring: 3,
            }
        );

        // Violation 3: ring 0 calling unannotated ring 0-looking helper? No, test ring 0 calling ring 1/2/3 via pure-looking wrapper:
        // Wait: `def-fn` cannot reference outer caps, so calling a ring 1 fn requires passing its cap, which is caught on cap_r OR transitive callee ring.
        // Let's also verify `ring 2` with `via n : Net` fails with allowed=2, required=3.
        let bad_net = r#"
            cap net : Net
            def-fn ext ring 2 via n : Net {
                sock-tcp via n to s
                close-sock !s via n
            }
        "#;
        assert_eq!(
            compile_to_ir(bad_net).unwrap_err(),
            CompileError::RingViolation {
                line: 3,
                fn_name: "ext".into(),
                allowed_ring: 2,
                required_ring: 3,
            }
        );

        // Violation 4: invalid ring number (4)
        let bad_num = r#"
            def-fn oops ring 4 {
                set-val of 1 to x
            }
        "#;
        assert!(matches!(
            compile_to_ir(bad_num),
            Err(CompileError::Parse { .. })
        ));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn stage3_compiles_and_runs_kres_vault_end_to_end() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let selfhost_path = manifest_dir.join("../../selfhost/kresc.kres");
        let vault_src_path = manifest_dir.join("../../tools/kres_vault.kres");
        let selfhost_src = std::fs::read_to_string(&selfhost_path)
            .expect("read selfhost/kresc.kres");

        let dir = std::env::temp_dir().join(format!("kres_vault_e2e_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let stage1_bin = dir.join("stage1_kresc");
        let stage2_bin = dir.join("stage2_kresc");
        let stage3_bin = dir.join("stage3_kresc");
        let vault_bin = dir.join("kres-vault");

        // Bootstrap stage1 -> stage2 -> stage3 and assert fixed point
        let stage1_elf = compile_to_elf64(&selfhost_src)
            .expect("Rust kresc compiles selfhost/kresc.kres");
        std::fs::write(&stage1_bin, &stage1_elf).unwrap();
        std::fs::set_permissions(&stage1_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let s2 = Command::new(&stage1_bin)
            .arg(&selfhost_path)
            .arg(&stage2_bin)
            .output()
            .expect("run stage1_kresc");
        assert!(s2.status.success(), "stage1 -> stage2 failed: {:?}", s2.status.code());

        let s3 = Command::new(&stage2_bin)
            .arg(&selfhost_path)
            .arg(&stage3_bin)
            .output()
            .expect("run stage2_kresc");
        assert!(s3.status.success(), "stage2 -> stage3 failed: {:?}", s3.status.code());

        assert_eq!(
            std::fs::read(&stage2_bin).unwrap(),
            std::fs::read(&stage3_bin).unwrap(),
            "stage2_kresc and stage3_kresc must be byte-for-byte identical"
        );

        // Verify stage3_kresc enforces ring violations at compile time
        let bad_ring_path = dir.join("bad_ring.kres");
        std::fs::write(
            &bad_ring_path,
            "cap stdout : Stdout\ndef-fn bad ring 0 via s : Stdout {\n    out-write of \"no\" via s\n}\n",
        )
        .unwrap();
        let bad_ring = Command::new(&stage3_bin)
            .arg(&bad_ring_path)
            .arg(dir.join("bad_ring_out"))
            .output()
            .expect("run stage3_kresc on ring violation");
        assert_eq!(bad_ring.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&bad_ring.stdout).contains("ring violation"),
            "stdout: {}",
            String::from_utf8_lossy(&bad_ring.stdout)
        );

        // Compile tools/kres_vault.kres using stage3_kresc itself (not Rust kresc)
        let build_vault = Command::new(&stage3_bin)
            .arg(&vault_src_path)
            .arg(&vault_bin)
            .output()
            .expect("compile kres_vault.kres with stage3_kresc");
        assert!(
            build_vault.status.success(),
            "stage3_kresc failed to compile kres_vault.kres ({:?}): stdout={} stderr={}",
            build_vault.status.code(),
            String::from_utf8_lossy(&build_vault.stdout),
            String::from_utf8_lossy(&build_vault.stderr)
        );

        // Verify W^X ELF64 layout (3 PT_LOAD + PT_GNU_STACK RW)
        let vbytes = std::fs::read(&vault_bin).unwrap();
        assert_eq!(&vbytes[0..4], b"\x7fELF");
        let e_phoff = u64::from_le_bytes(vbytes[32..40].try_into().unwrap()) as usize;
        let e_phentsize = u16::from_le_bytes(vbytes[54..56].try_into().unwrap()) as usize;
        let e_phnum = u16::from_le_bytes(vbytes[56..58].try_into().unwrap()) as usize;
        assert_eq!(e_phnum, 4);
        let ph_flags = |i: usize| -> (u32, u32) {
            let off = e_phoff + i * e_phentsize;
            (
                u32::from_le_bytes(vbytes[off..off + 4].try_into().unwrap()),
                u32::from_le_bytes(vbytes[off + 4..off + 8].try_into().unwrap()),
            )
        };
        assert_eq!(ph_flags(0), (1, 5)); // PT_LOAD .text R E
        assert_eq!(ph_flags(1), (1, 4)); // PT_LOAD .rodata R
        assert_eq!(ph_flags(2), (1, 6)); // PT_LOAD .bss RW
        assert_eq!(ph_flags(3), (0x6474_E551, 6)); // PT_GNU_STACK RW

        // Prepare keyfile, wrong keyfile, and deterministic 64 KiB payload
        let key_path = dir.join("key.bin");
        let wrong_key_path = dir.join("wrong.bin");
        let plain_path = dir.join("plain.bin");
        let vault_path = dir.join("plain.vault");
        let restored_path = dir.join("restored.bin");
        let key: Vec<u8> = (0u8..32).map(|i| i.wrapping_mul(37).wrapping_add(11)).collect();
        let wrong_key: Vec<u8> = (0u8..32).map(|i| i.wrapping_mul(53).wrapping_add(7)).collect();
        let plain: Vec<u8> = (0usize..65_536)
            .map(|i| ((i.wrapping_mul(131) ^ (i >> 3)) & 0xFF) as u8)
            .collect();
        std::fs::write(&key_path, &key).unwrap();
        std::fs::write(&wrong_key_path, &wrong_key).unwrap();
        std::fs::write(&plain_path, &plain).unwrap();

        // 1. Seal 64 KiB payload
        let seal = Command::new(&vault_bin)
            .args(["seal"])
            .arg(&key_path)
            .arg(&plain_path)
            .arg(&vault_path)
            .output()
            .expect("run kres-vault seal");
        assert_eq!(seal.status.code(), Some(0));
        let sealed = std::fs::read(&vault_path).unwrap();
        assert_eq!(sealed.len(), 60 + plain.len());
        assert_eq!(&sealed[0..8], b"KRESVLT1");
        assert_eq!(u64::from_le_bytes(sealed[20..28].try_into().unwrap()) as usize, plain.len());
        assert_ne!(&sealed[60..], plain.as_slice());

        // 2. Verify valid vault
        let verify_ok = Command::new(&vault_bin)
            .args(["verify"])
            .arg(&key_path)
            .arg(&vault_path)
            .output()
            .expect("run kres-vault verify");
        assert_eq!(verify_ok.status.code(), Some(0));
        assert_eq!(String::from_utf8_lossy(&verify_ok.stdout), "VERIFIED_OK\n");

        // 3. Open valid vault and compare byte-for-byte
        let open_ok = Command::new(&vault_bin)
            .args(["open"])
            .arg(&key_path)
            .arg(&vault_path)
            .arg(&restored_path)
            .output()
            .expect("run kres-vault open");
        assert_eq!(open_ok.status.code(), Some(0));
        assert_eq!(std::fs::read(&restored_path).unwrap(), plain);

        // 4. Flip 1 bit in ciphertext -> verify & open fail closed without writing output
        let tamper_ct_path = dir.join("tamper_ct.vault");
        let mut tamper_ct = sealed.clone();
        tamper_ct[1000] ^= 0x01;
        std::fs::write(&tamper_ct_path, &tamper_ct).unwrap();
        let bad_out_ct = dir.join("bad_out_ct.bin");
        let v_ct = Command::new(&vault_bin)
            .args(["verify"])
            .arg(&key_path)
            .arg(&tamper_ct_path)
            .output()
            .unwrap();
        assert_eq!(v_ct.status.code(), Some(1));
        assert_eq!(String::from_utf8_lossy(&v_ct.stdout), "AUTH_FAILED\n");
        let o_ct = Command::new(&vault_bin)
            .args(["open"])
            .arg(&key_path)
            .arg(&tamper_ct_path)
            .arg(&bad_out_ct)
            .output()
            .unwrap();
        assert_eq!(o_ct.status.code(), Some(1));
        assert_eq!(String::from_utf8_lossy(&o_ct.stdout), "AUTH_FAILED\n");
        assert!(!bad_out_ct.exists());

        // 5. Flip 1 bit in header nonce -> verify fails closed
        let tamper_nonce_path = dir.join("tamper_nonce.vault");
        let mut tamper_nonce = sealed;
        tamper_nonce[10] ^= 0x01;
        std::fs::write(&tamper_nonce_path, &tamper_nonce).unwrap();
        let v_nonce = Command::new(&vault_bin)
            .args(["verify"])
            .arg(&key_path)
            .arg(&tamper_nonce_path)
            .output()
            .unwrap();
        assert_eq!(v_nonce.status.code(), Some(1));
        assert_eq!(String::from_utf8_lossy(&v_nonce.stdout), "AUTH_FAILED\n");

        // 6. Wrong key -> verify fails closed
        let v_key = Command::new(&vault_bin)
            .args(["verify"])
            .arg(&wrong_key_path)
            .arg(&vault_path)
            .output()
            .unwrap();
        assert_eq!(v_key.status.code(), Some(1));
        assert_eq!(String::from_utf8_lossy(&v_key.stdout), "AUTH_FAILED\n");

        // 7. Missing input file -> clean exit 1 via `if no`
        let missing = Command::new(&vault_bin)
            .args(["seal"])
            .arg(&key_path)
            .arg(dir.join("does_not_exist.bin"))
            .arg(dir.join("never.vault"))
            .output()
            .unwrap();
        assert_eq!(missing.status.code(), Some(1));
        assert!(
            String::from_utf8_lossy(&missing.stdout).contains("not found"),
            "stdout: {}",
            String::from_utf8_lossy(&missing.stdout)
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn hoisted_leaf_loops_preserve_exact_traps_101_102_104_and_break_fuel() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        // 1. OOB hoisted loop triggers trap 104 (buf has 8 bytes, loop reads 9 bytes)
        let oob_src = r#"
            cap arena  : Arena
            cap stdout : Stdout
            cap fuel   : Fuel
            set-fuel !fuel of 1000
            alloc-slab in arena of 8 to buf
            set-val of 0 to i
            set-val of 0 to acc
            looping fuel of 9 {
                load-u8 in arena of (buf + i) to ch
                add-val !acc of ch
                add-val !i of 1
            }
            out-num of acc via stdout
        "#;
        let (code, _, stderr) = run_elf("hoist_oob", &compile_to_elf64(oob_src).unwrap());
        assert_eq!(code, 104, "expected trap 104, stderr={stderr}");

        // 2. Under-fueled hoisted loop triggers trap 102 (count=10, fuel=9)
        let fuel_src = r#"
            cap arena  : Arena
            cap stdout : Stdout
            cap fuel   : Fuel
            set-fuel !fuel of 9
            alloc-slab in arena of 16 to buf
            set-val of 0 to i
            set-val of 0 to acc
            looping fuel of 10 {
                load-u8 in arena of (buf + i) to ch
                add-val !acc of ch
                add-val !i of 1
            }
            out-num of acc via stdout
        "#;
        let (code, _, stderr) = run_elf("hoist_fuel", &compile_to_elf64(fuel_src).unwrap());
        assert_eq!(code, 102, "expected trap 102, stderr={stderr}");

        // 3. Zero-iteration hoisted loop does NOT trap even with OOB base
        let zero_src = r#"
            cap arena  : Arena
            cap stdout : Stdout
            cap fuel   : Fuel
            set-fuel !fuel of 0
            set-val of 0 to buf
            set-val of 0 to i
            set-val of 42 to acc
            looping fuel of 0 {
                load-u8 in arena of (buf + i) to ch
                add-val !acc of ch
                add-val !i of 1
            }
            out-num of acc via stdout
        "#;
        let (code, stdout, stderr) = run_elf("hoist_zero", &compile_to_elf64(zero_src).unwrap());
        assert_eq!(code, 0, "stderr={stderr}");
        assert_eq!(stdout, "42\n");

        // 4. Loop with `break` keeps exact `fuel-left` accounting
        let brk_src = r#"
            cap stdout : Stdout
            cap fuel   : Fuel
            set-fuel !fuel of 100
            set-val of 0 to i
            looping fuel of 50 {
                add-val !i of 1
                if i == 7 {
                    break
                }
            }
            fuel-left of fuel to rem
            out-num of i via stdout
            out-num of rem via stdout
        "#;
        let (code, stdout, stderr) = run_elf("hoist_brk_fuel", &compile_to_elf64(brk_src).unwrap());
        assert_eq!(code, 0, "stderr={stderr}");
        assert_eq!(stdout, "7\n93\n");

        // 5. Checked shift-sub mul by 31 boundary: exact max safe succeeds, +1 traps 101
        let mul_ok_src = r#"
            cap stdout : Stdout
            set-val of 595056260442243600 to x
            set-val of (x * 31) to y
            out-num of y via stdout
        "#;
        let (code, stdout, stderr) = run_elf("mul31_ok", &compile_to_elf64(mul_ok_src).unwrap());
        assert_eq!(code, 0, "stderr={stderr}");
        assert_eq!(stdout, format!("{}\n", 595_056_260_442_243_600u64 * 31));

        let mul_ovf_src = r#"
            cap stdout : Stdout
            set-val of 595056260442243601 to x
            set-val of (x * 31) to y
            out-num of y via stdout
        "#;
        let (code, _, stderr) = run_elf("mul31_ovf", &compile_to_elf64(mul_ovf_src).unwrap());
        assert_eq!(code, 101, "expected trap 101, stderr={stderr}");

        // 6. Verify stage3_kresc ALSO enforces traps 104, 102, 101 identically!
        let manifest_dir = std::path::Path::new(env!("CARGO_MANIFEST_DIR"));
        let selfhost_path = manifest_dir.join("../../selfhost/kresc.kres");
        let selfhost_src = std::fs::read_to_string(&selfhost_path).unwrap();
        let dir = std::env::temp_dir().join(format!("kres_hoist_s3_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let s1 = dir.join("stage1");
        let s2 = dir.join("stage2");
        let s3 = dir.join("stage3");
        std::fs::write(&s1, compile_to_elf64(&selfhost_src).unwrap()).unwrap();
        std::fs::set_permissions(&s1, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(Command::new(&s1).arg(&selfhost_path).arg(&s2).status().unwrap().success());
        assert!(Command::new(&s2).arg(&selfhost_path).arg(&s3).status().unwrap().success());
        assert_eq!(std::fs::read(&s2).unwrap(), std::fs::read(&s3).unwrap());

        for (name, src, want_code) in [
            ("s3_oob", oob_src, 104),
            ("s3_fuel", fuel_src, 102),
            ("s3_mul_ovf", mul_ovf_src, 101),
            ("s3_zero", zero_src, 0),
        ] {
            let sp = dir.join(format!("{name}.kres"));
            let bp = dir.join(name);
            std::fs::write(&sp, src).unwrap();
            assert!(
                Command::new(&s3).arg(&sp).arg(&bp).status().unwrap().success(),
                "stage3 failed to compile {name}"
            );
            let out = Command::new(&bp).output().unwrap();
            assert_eq!(
                out.status.code(),
                Some(want_code),
                "{name}: stderr={}",
                String::from_utf8_lossy(&out.stderr)
            );
            if want_code == 0 {
                assert_eq!(String::from_utf8_lossy(&out.stdout), "42\n");
            }
        }
        let _ = std::fs::remove_dir_all(&dir);
    }

    // ---- 10. Agent UX: --manifest Certificate & --json Structured Diagnostics ----

    #[test]
    fn manifest_pure_ring0_scan_vault_and_raycaster() {
        let pure_src = r#"
            def-fn add2 ring 0 from a against b to out {
                set-val of (a + b) to out
            }
            add2 from 20 against 22 to ans
        "#;
        let m0 = build_manifest(pure_src).unwrap();
        assert_eq!(m0.max_ring, 0);
        assert!(m0.capabilities.is_empty());
        assert_eq!(m0.syscalls_emitted, vec!["exit_group"]);
        assert_eq!(m0.fn_count, 1);
        assert_eq!(m0.max_call_depth, 1);
        assert_eq!(m0.max_ram_bytes, 4_231_168);
        assert!(m0.recursion_free);
        assert_eq!(m0.linear_leaks, 0);

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let scan_src = std::fs::read_to_string(root.join("bench/scan.kres")).unwrap();
        let ms = build_manifest(&scan_src).unwrap();
        assert_eq!(ms.max_ring, 2);
        assert_eq!(
            ms.capabilities,
            vec!["Arena", "Args", "Fs", "Fuel", "Process", "Stdout"]
        );
        assert_eq!(
            ms.syscalls_emitted,
            vec!["close", "exit_group", "openat", "read", "write"]
        );
        assert!(ms.recursion_free);
        assert_eq!(ms.linear_leaks, 0);

        let vault_src = std::fs::read_to_string(root.join("tools/kres_vault.kres")).unwrap();
        let mv = build_manifest(&vault_src).unwrap();
        assert_eq!(mv.max_ring, 2);
        assert_eq!(
            mv.capabilities,
            vec!["Arena", "Args", "Fs", "Fuel", "Process", "Stdout"]
        );
        assert_eq!(
            mv.syscalls_emitted,
            vec!["close", "exit_group", "openat", "read", "write"]
        );
        assert!(mv.recursion_free);
        assert_eq!(mv.linear_leaks, 0);

        let ray_src = std::fs::read_to_string(root.join("tools/kres_raycaster.kres")).unwrap();
        let mr = build_manifest(&ray_src).unwrap();
        assert_eq!(mr.max_ring, 3);
        assert_eq!(
            mr.capabilities,
            vec!["Arena", "Args", "Clock", "Fs", "Fuel", "Net", "Process", "Stdout"]
        );
        assert_eq!(
            mr.syscalls_emitted,
            vec![
                "clock_gettime",
                "close",
                "connect",
                "exit_group",
                "ftruncate",
                "memfd_create",
                "mmap",
                "munmap",
                "read",
                "sendmsg",
                "socket",
                "write",
            ]
        );
        assert!(mr.recursion_free);
        assert_eq!(mr.linear_leaks, 0);
    }

    #[test]
    fn json_diagnostics_cover_success_and_invariant_errors() {
        let ok_src = "set-val of 42 to x\n";
        let m = build_manifest(ok_src).unwrap();
        let ok_json = format_compile_ok_json("/tmp/out", 4096, &m);
        assert!(ok_json.starts_with("{\"ok\": true, \"output\": \"/tmp/out\", \"bytes\": 4096, \"manifest\": {"));
        assert!(ok_json.contains("\"max_ring\": 0"));
        assert!(ok_json.contains("\"recursion_free\": true"));
        assert!(ok_json.contains("\"linear_leaks\": 0"));

        // OrphanedLiveResource -> I-3
        let orphan = "cap fs : Fs\nopen-read of \"/dev/null\" via fs to fd\n";
        let j = format_compile_error_json(&compile_to_ir(orphan).unwrap_err());
        assert!(j.contains("\"ok\": false"));
        assert!(j.contains("\"invariant\": \"I-3\""));
        assert!(j.contains("\"kind\": \"OrphanedLiveResource\""));
        assert!(j.contains("\"symbol\": \"fd\""));
        assert!(j.contains("close-fd !fd via fs"));

        // RingViolation -> Ring
        let ring_bad = "def-fn pure ring 0 via fs : Fs { }\n";
        let j = format_compile_error_json(&compile_to_ir(ring_bad).unwrap_err());
        assert!(j.contains("\"invariant\": \"Ring\""));
        assert!(j.contains("\"kind\": \"RingViolation\""));
        assert!(j.contains("\"suggested_fix\":"));

        // RecursionCycle -> I-7
        let rec_bad = "def-fn loop_fn { loop_fn }\n";
        let j = format_compile_error_json(&compile_to_ir(rec_bad).unwrap_err());
        assert!(j.contains("\"invariant\": \"I-7\""));
        assert!(j.contains("\"kind\": \"RecursionCycle\""));

        // MissingCase -> Syntax
        let miss_bad = "set-val to x\n";
        let j = format_compile_error_json(&compile_to_ir(miss_bad).unwrap_err());
        assert!(j.contains("\"invariant\": \"Syntax\""));
        assert!(j.contains("\"kind\": \"MissingCase\""));
        assert!(j.contains("\"suggested_fix\":"));
    }

    // ---- 11. Bare-Metal Wayland Syscalls & Headless 3D Raycaster ----

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn wayland_syscalls_env_memfd_mmap_fb_oob_and_clock_on_silicon() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let ok_src = r#"
            cap args   : Args
            cap fs     : Fs
            cap arena  : Arena
            cap stdout : Stdout
            cap clock  : Clock
            cap proc   : Process

            env-copy of "KRES_TEST_VAL" in arena via args to opt_v
            if no opt_v {
                out-write of "MISS\n" via stdout
                seal-exit of 1 via proc
            } else {
                set-val of opt_v to vptr
                load-u8 in arena of (vptr + 0) to c0
                load-u8 in arena of (vptr + 1) to c1
                if c0 == 79 and c1 == 75 {
                    out-write of "ENV_OK\n" via stdout
                }
            }

            env-copy of "KRES_DEFINITELY_UNSET_99" in arena via args to opt_u
            if no opt_u {
                out-write of "UNSET_OK\n" via stdout
            }

            // Ensure prefix-only env name never falsely matches
            env-copy of "KRES_TEST" in arena via args to opt_p
            if no opt_p {
                out-write of "PREFIX_OK\n" via stdout
            }

            memfd-create of "kres-test-fb" via fs to fd
            ftruncate-fd !fd of 4096 via fs
            mmap-fd !fd of 4096 via fs to fb
            fb-store-u32 from fb against 0xFFF12743
            fb-store-u32 from (fb + 4092) against 0xFF9E172C
            munmap-mem of fb against 4096 via fs
            close-fd !fd via fs
            out-write of "FB_OK\n" via stdout

            clock-ns via clock to t1
            clock-ns via clock to t2
            if t1 > 0 and t2 >= t1 {
                out-write of "CLK_OK\n" via stdout
            }
        "#;

        let bin = std::env::temp_dir().join(format!("kres_wl_sys_{}", std::process::id()));
        std::fs::write(&bin, compile_to_elf64(ok_src).unwrap()).unwrap();
        std::fs::set_permissions(&bin, std::fs::Permissions::from_mode(0o755)).unwrap();
        let out = Command::new(&bin)
            .env("KRES_TEST_VAL", "OK")
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&bin);
        assert_eq!(out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            "ENV_OK\nUNSET_OK\nPREFIX_OK\nFB_OK\nCLK_OK\n"
        );

        // fb-store-u32 before mmap must trap 104
        let unmapped_src = r#"
            fb-store-u32 of 0x00609000 against 0xFFF12743
        "#;
        let (code, _, _) = run_elf("fb_unmapped", &compile_to_elf64(unmapped_src).unwrap());
        assert_eq!(code, 104);

        // fb-store-u32 past fb_end must trap 104
        let oob_src = r#"
            cap fs : Fs
            memfd-create of "kres-oob-fb" via fs to fd
            ftruncate-fd !fd of 4096 via fs
            mmap-fd !fd of 4096 via fs to fb
            fb-store-u32 from (fb + 4093) against 0xFFF12743
            munmap-mem of fb against 4096 via fs
            close-fd !fd via fs
        "#;
        let (code, _, _) = run_elf("fb_oob", &compile_to_elf64(oob_src).unwrap());
        assert_eq!(code, 104);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn stage3_compiles_kres_raycaster_and_speaks_wayland_wire_protocol() {
        use std::io::{Read, Write};
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::net::UnixListener;
        use std::process::Command;

        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let selfhost_path = root.join("selfhost/kresc.kres");
        let ray_path = root.join("tools/kres_raycaster.kres");
        let selfhost_src = std::fs::read_to_string(&selfhost_path).unwrap();

        let dir = std::env::temp_dir().join(format!("kres_ray_e2e_{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let s1 = dir.join("stage1");
        let s2 = dir.join("stage2");
        let s3 = dir.join("stage3");
        let ray_bin = dir.join("kres-raycaster");
        let sock_path = dir.join("wayland-0");

        std::fs::write(&s1, compile_to_elf64(&selfhost_src).unwrap()).unwrap();
        std::fs::set_permissions(&s1, std::fs::Permissions::from_mode(0o755)).unwrap();
        assert!(Command::new(&s1).arg(&selfhost_path).arg(&s2).status().unwrap().success());
        assert!(Command::new(&s2).arg(&selfhost_path).arg(&s3).status().unwrap().success());
        assert_eq!(std::fs::read(&s2).unwrap(), std::fs::read(&s3).unwrap());
        assert!(
            Command::new(&s3).arg(&ray_path).arg(&ray_bin).status().unwrap().success(),
            "stage3 failed to compile tools/kres_raycaster.kres"
        );

        let listener = UnixListener::bind(&sock_path).unwrap();
        let server = std::thread::spawn(move || {
            let (mut stream, _) = listener.accept().unwrap();
            stream
                .set_read_timeout(Some(std::time::Duration::from_secs(3)))
                .unwrap();

            fn pack_str(s: &str) -> Vec<u8> {
                let mut v = Vec::new();
                let slen = s.len() + 1;
                v.extend_from_slice(&(slen as u32).to_le_bytes());
                v.extend_from_slice(s.as_bytes());
                v.push(0);
                while v.len() % 4 != 0 {
                    v.push(0);
                }
                v
            }

            fn pack_msg(obj: u32, op: u16, payload: &[u8]) -> Vec<u8> {
                let sz = (8 + payload.len()) as u32;
                let mut v = Vec::with_capacity(sz as usize);
                v.extend_from_slice(&obj.to_le_bytes());
                v.extend_from_slice(&((sz << 16) | u32::from(op)).to_le_bytes());
                v.extend_from_slice(payload);
                v
            }

            let mut buf = Vec::new();
            let mut tmp = [0u8; 4096];
            let mut seen = Vec::new();
            let mut title = String::new();
            while let Ok(n) = stream.read(&mut tmp) {
                if n == 0 {
                    break;
                }
                buf.extend_from_slice(&tmp[..n]);
                while buf.len() >= 8 {
                    let obj = u32::from_le_bytes(buf[0..4].try_into().unwrap());
                    let hdr = u32::from_le_bytes(buf[4..8].try_into().unwrap());
                    let sz = (hdr >> 16) as usize;
                    let op = (hdr & 0xFFFF) as u16;
                    if sz < 8 || buf.len() < sz {
                        break;
                    }
                    let payload = buf[8..sz].to_vec();
                    buf.drain(..sz);
                    seen.push((obj, op));

                    if (obj, op) == (1, 0) {
                        let cb_id = u32::from_le_bytes(payload[0..4].try_into().unwrap());
                        let mut reply = Vec::new();
                        let mut p1 = 1u32.to_le_bytes().to_vec();
                        p1.extend_from_slice(&pack_str("wl_compositor"));
                        p1.extend_from_slice(&5u32.to_le_bytes());
                        reply.extend_from_slice(&pack_msg(2, 0, &p1));
                        let mut p2 = 2u32.to_le_bytes().to_vec();
                        p2.extend_from_slice(&pack_str("wl_shm"));
                        p2.extend_from_slice(&1u32.to_le_bytes());
                        reply.extend_from_slice(&pack_msg(2, 0, &p2));
                        let mut p3 = 3u32.to_le_bytes().to_vec();
                        p3.extend_from_slice(&pack_str("xdg_wm_base"));
                        p3.extend_from_slice(&2u32.to_le_bytes());
                        reply.extend_from_slice(&pack_msg(2, 0, &p3));
                        reply.extend_from_slice(&pack_msg(cb_id, 0, &99u32.to_le_bytes()));
                        stream.write_all(&reply).unwrap();
                    } else if (obj, op) == (9, 2) {
                        let tlen = u32::from_le_bytes(payload[0..4].try_into().unwrap()) as usize;
                        title = String::from_utf8_lossy(&payload[4..4 + tlen - 1]).into_owned();
                    } else if (obj, op) == (8, 1) {
                        let mut reply = Vec::new();
                        reply.extend_from_slice(&pack_msg(6, 0, &777u32.to_le_bytes()));
                        reply.extend_from_slice(&pack_msg(8, 0, &1234u32.to_le_bytes()));
                        stream.write_all(&reply).unwrap();
                    }
                }
            }
            (seen, title)
        });

        let out = Command::new(&ray_bin)
            .env("XDG_RUNTIME_DIR", &dir)
            .env("WAYLAND_DISPLAY", "wayland-0")
            .env("KRES_MAX_FRAMES", "1")
            .output()
            .unwrap();
        let (seen, title) = server.join().unwrap();
        let _ = std::fs::remove_dir_all(&dir);

        assert_eq!(out.status.code(), Some(0), "stderr={}", String::from_utf8_lossy(&out.stderr));
        assert_eq!(title, "Kres Raycaster");
        for needed in [
            (1, 1),  // wl_display.get_registry
            (1, 0),  // wl_display.sync
            (2, 0),  // wl_registry.bind
            (4, 0),  // wl_compositor.create_surface
            (6, 2),  // xdg_wm_base.get_xdg_surface
            (8, 1),  // xdg_surface.get_toplevel
            (9, 2),  // xdg_toplevel.set_title
            (5, 0),  // wl_shm.create_pool
            (10, 0), // wl_shm_pool.create_buffer
            (6, 3),  // xdg_wm_base.pong
            (8, 4),  // xdg_surface.ack_configure
            (7, 1),  // wl_surface.attach
            (7, 2),  // wl_surface.damage
            (7, 3),  // wl_surface.frame (vsync callback)
            (7, 6),  // wl_surface.commit
        ] {
            assert!(seen.contains(&needed), "missing request {needed:?} in {seen:?}");
        }
    }

    // ---- 10. v0.6.0: DAG Modules, Enum/Match, Slices, Test/Fmt, Getrandom/Epoll ----

    #[test]
    fn enum_and_exhaustive_match_enforce_safety_and_emit_rust() {
        let missing_arm = r#"
            enum Color { Red, Green, Blue }
            set-val of Color.Red to c
            match c {
                Color.Red => { set-val of 1 to x }
                Color.Green => { set-val of 2 to x }
            }
        "#;
        assert_eq!(
            compile_to_ir(missing_arm).unwrap_err(),
            CompileError::NonExhaustiveMatch {
                line: 4,
                enum_name: "Color".into(),
                missing: vec!["Blue".into()],
            }
        );

        let dup_arm = r#"
            enum Color { Red, Green }
            set-val of Color.Red to c
            match c {
                Color.Red => { set-val of 1 to x }
                Color.Red => { set-val of 2 to x }
                Color.Green => { set-val of 3 to x }
            }
        "#;
        assert_eq!(
            compile_to_ir(dup_arm).unwrap_err(),
            CompileError::DuplicateMatchArm {
                line: 6,
                enum_name: "Color".into(),
                variant: "Red".into(),
            }
        );

        let bad_variant = r#"
            enum Color { Red, Green }
            set-val of Color.Yellow to c
        "#;
        assert_eq!(
            compile_to_ir(bad_variant).unwrap_err(),
            CompileError::UnknownVariant {
                line: 3,
                enum_name: "Color".into(),
                variant: "Yellow".into(),
            }
        );

        let cond_consume = r#"
            cap fs : Fs
            enum Mode { Close, Keep }
            open-read of "/dev/null" via fs to fd
            set-val of Mode.Close to m
            match m {
                Mode.Close => { close-fd !fd via fs }
                Mode.Keep => { set-val of 1 to x }
            }
        "#;
        assert!(matches!(
            compile_to_ir(cond_consume),
            Err(CompileError::ConditionalLiveConsume { name, .. }) if name == "fd"
        ));

        let ok = r#"
            cap log : Logger
            enum State { Idle, Active, Stopped }
            set-val of State.Active to s
            match s {
                Idle => { out-log of 10 via log }
                State.Active => { out-log of 20 via log }
                State.Stopped => { out-log of 30 via log }
            }
        "#;
        let rust = compile_to_rust("match_demo", ok).unwrap();
        assert!(rust.contains("match s {"));
        assert!(rust.contains("1u64 => {"));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn enum_match_executes_on_silicon() {
        let src = r#"
            cap stdout : Stdout
            enum Op { Add, Mul, Sub }
            def-fn apply from op against x to out {
                set-val of 0 to out
                match op {
                    Op.Add => { set-val of (x + 5) to out }
                    Op.Mul => { set-val of (x * 5) to out }
                    Op.Sub => { set-val of (x - 5) to out }
                }
            }
            apply from Op.Add against 10 to a
            apply from Op.Mul against 10 to b
            apply from Op.Sub against 10 to c
            out-num of a via stdout
            out-num of b via stdout
            out-num of c via stdout
        "#;
        let (code, stdout, stderr) = run_elf("enum_match", &compile_to_elf64(src).unwrap());
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, "15\n50\n5\n");
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn typed_slices_roundtrip_and_trap_104_on_oob_and_wipe() {
        let ok = r#"
            cap arena  : Arena
            cap stdout : Stdout
            alloc-slab in arena of 32 to raw_buf
            slice-new of raw_buf against 16 to s
            slice-len of s to n
            slice-set-u8 !s against 0 of 42
            slice-set-u32 !s against 1 of 0xCAFEBABE
            slice-set-u64 !s against 1 of 0x0102030405060708
            slice-get-u8 of s against 0 to b0
            slice-get-u32 of s against 1 to w1
            slice-get-u64 of s against 1 to q1
            out-num of n via stdout
            out-num of b0 via stdout
            out-num of w1 via stdout
            out-num of q1 via stdout
        "#;
        let (code, stdout, stderr) = run_elf("slice_ok", &compile_to_elf64(ok).unwrap());
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(
            stdout,
            format!("16\n42\n{}\n{}\n", 0xCAFE_BABEu64, 0x0102_0304_0506_0708u64)
        );

        let oob_new = r#"
            cap arena : Arena
            alloc-slab in arena of 8 to raw_buf
            slice-new of raw_buf against 9 to s
        "#;
        assert_eq!(run_elf("slice_new_oob", &compile_to_elf64(oob_new).unwrap()).0, 104);

        let oob_u32 = r#"
            cap arena : Arena
            alloc-slab in arena of 16 to raw_buf
            slice-new of raw_buf against 10 to s
            slice-get-u32 of s against 2 to bad
        "#;
        assert_eq!(run_elf("slice_u32_oob", &compile_to_elf64(oob_u32).unwrap()).0, 104);

        let oob_u64 = r#"
            cap arena : Arena
            alloc-slab in arena of 16 to raw_buf
            slice-new of raw_buf against 15 to s
            slice-set-u64 !s against 1 of 99
        "#;
        assert_eq!(run_elf("slice_u64_oob", &compile_to_elf64(oob_u64).unwrap()).0, 104);

        let uaw = r#"
            cap arena : Arena
            alloc-slab in arena of 16 to raw_buf
            slice-new of raw_buf against 16 to s
            wipe-arena !arena
            slice-get-u8 of s against 0 to bad
        "#;
        assert_eq!(run_elf("slice_uaw", &compile_to_elf64(uaw).unwrap()).0, 104);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn dag_modules_dedup_diamonds_reject_cycles_and_compose_std() {
        let dir = std::env::temp_dir().join(format!("kres_mod_dag_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        // Diamond DAG: main -> a, b -> common
        std::fs::write(
            dir.join("common.kres"),
            "def-fn add-one ring 0 of x to out { set-val of (x + 1) to out }\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("a.kres"),
            "use \"common.kres\"\ndef-fn inc-two ring 0 of x to out { add-one of x to t; add-one of t to out }\n",
        )
        .unwrap();
        std::fs::write(
            dir.join("b.kres"),
            "use \"common.kres\"\ndef-fn inc-three ring 0 of x to out { add-one of x to t; add-one of t to u; add-one of u to out }\n",
        )
        .unwrap();
        let main_path = dir.join("main.kres");
        std::fs::write(
            &main_path,
            r#"
                use "a.kres"
                use "b.kres"
                use std.math
                use std.hash
                cap arena  : Arena
                cap fuel   : Fuel
                cap stdout : Stdout
                enum Tag { Low, High }
                set-fuel !fuel of 100
                inc-two of 5 to v2
                inc-three of 5 to v3
                min-u64 from v2 against v3 to lo
                max-u64 from v2 against v3 to hi
                str-copy in arena of "abc" to p
                slice-new of p against 3 to s
                slice-get-u8 of s against 1 to b1
                rolling-hash-buf from p against 3 in arena fuel to h
                set-val of Tag.High to tag
                match tag {
                    Tag.Low => { out-num of lo via stdout }
                    Tag.High => { out-num of hi via stdout }
                }
                out-num of b1 via stdout
                out-num of h via stdout
            "#,
        )
        .unwrap();

        let art = compile_file_to_elf64(&main_path).unwrap();
        let (code, stdout, stderr) = run_elf("mod_dag_std", &art.elf);
        assert_eq!(code, 0, "stderr: {stderr}");
        let lines: Vec<&str> = stdout.lines().collect();
        assert_eq!(lines[0], "8");
        assert_eq!(lines[1], "98"); // 'b'
        assert!(lines[2].parse::<u64>().unwrap() > 0);

        // Cycle detection: cyc_a -> cyc_b -> cyc_a
        let cyc_a = dir.join("cyc_a.kres");
        let cyc_b = dir.join("cyc_b.kres");
        std::fs::write(&cyc_a, "use \"cyc_b.kres\"\n").unwrap();
        std::fs::write(&cyc_b, "use \"cyc_a.kres\"\n").unwrap();
        let err = compile_file_to_ir(&cyc_a).unwrap_err();
        assert!(
            matches!(err, CompileError::ImportCycle { ref cycle, .. } if cycle.len() >= 3),
            "expected ImportCycle, got {err:?}"
        );

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn getrandom_and_epoll_work_on_live_silicon_and_enforce_linear_cleanup() {
        // Linear cleanup check: leaking EpollFd rejected
        let leak_ep = r#"
            cap net : Net
            epoll-create via net to ep
        "#;
        assert!(matches!(
            compile_to_elf64(leak_ep),
            Err(CompileError::OrphanedLiveResource { name, .. }) if name == "ep"
        ));

        // Wrong closer rejected
        let bad_close = r#"
            cap net : Net
            epoll-create via net to ep
            wipe-live !ep
        "#;
        assert!(matches!(
            compile_to_elf64(bad_close),
            Err(CompileError::TypeMismatch { .. })
        ));

        // Live getrandom test + manifest check
        let rng_src = r#"
            cap arena  : Arena
            cap rng    : Rng
            cap stdout : Stdout
            alloc-slab in arena of 32 to buf
            rand-bytes in arena of buf against 32 via rng
            load-u64 in arena of buf to r0
            load-u64 in arena of (buf + 8) to r1
            load-u64 in arena of (buf + 16) to r2
            load-u64 in arena of (buf + 24) to r3
            out-num of (r0 | r1 | r2 | r3) via stdout
        "#;
        let ir = compile_to_ir(rng_src).unwrap();
        let m = manifest_from_ir(&ir);
        assert!(m.syscalls_emitted.iter().any(|s| s == "getrandom"));
        assert!(m.capabilities.iter().any(|c| c == "Rng"));
        let (code, stdout, stderr) = run_elf("rng_ok", &emit_x64::emit_elf64(&ir).unwrap().elf);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_ne!(stdout.trim(), "0", "expected non-zero random bytes");

        // getrandom OOB trap 104
        let rng_oob = r#"
            cap arena : Arena
            cap rng   : Rng
            alloc-slab in arena of 8 to buf
            rand-bytes in arena of buf against 9 via rng
        "#;
        assert_eq!(run_elf("rng_oob", &compile_to_elf64(rng_oob).unwrap()).0, 104);

        // Live epoll + sock-pair test
        let ep_src = r#"
            cap arena  : Arena
            cap net    : Net
            cap stdout : Stdout
            str-copy in arena of "X" to msg
            alloc-slab in arena of 8 to rbuf
            sock-pair via net to a, b
            epoll-create via net to ep
            // EPOLLIN = 1
            epoll-add !ep of b against 1 via net
            // Non-blocking poll before send -> timeout (0)
            epoll-wait !ep of 0 via net to ready0
            // Send 1 byte on `a`, epoll-wait wakes immediately with `b`
            sock-send !a in arena of msg against 1 via net to nw
            epoll-wait !ep of 100 via net to ready1
            sock-recv !b in arena of rbuf against 8 via net to nr
            load-u8 in arena of rbuf to ch
            if ready1 >= 3 {
                out-write of "WAKE_OK\n" via stdout
            } else {
                out-write of "WAKE_BAD\n" via stdout
            }
            close-epoll !ep via net
            close-sock !a via net
            close-sock !b via net
            out-num of ready0 via stdout
            out-num of nw via stdout
            out-num of nr via stdout
            out-num of ch via stdout
        "#;
        let ep_ir = compile_to_ir(ep_src).unwrap();
        let ep_m = manifest_from_ir(&ep_ir);
        for sc in ["epoll_create1", "epoll_ctl", "epoll_wait"] {
            assert!(
                ep_m.syscalls_emitted.iter().any(|s| s == sc),
                "missing {sc} in {:?}",
                ep_m.syscalls_emitted
            );
        }
        let (code, stdout, stderr) =
            run_elf("epoll_ok", &emit_x64::emit_elf64(&ep_ir).unwrap().elf);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, format!("WAKE_OK\n0\n1\n1\n{}\n", b'X'));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn stage3_selfhost_compiles_multifile_use_program() {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let dir = std::env::temp_dir().join(format!("kres_stage3_use_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();

        let selfhost_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("selfhost")
            .join("kresc.kres");
        let selfhost_src = std::fs::read_to_string(&selfhost_path).unwrap();
        let stage1_bin = dir.join("stage1_kresc");
        let stage2_bin = dir.join("stage2_kresc");
        std::fs::write(&stage1_bin, compile_to_elf64(&selfhost_src).unwrap()).unwrap();
        std::fs::set_permissions(&stage1_bin, std::fs::Permissions::from_mode(0o755)).unwrap();

        let s2 = Command::new(&stage1_bin)
            .arg(&selfhost_path)
            .arg(&stage2_bin)
            .output()
            .unwrap();
        assert!(s2.status.success(), "stage1->stage2 failed");

        std::fs::write(
            dir.join("helper.kres"),
            "def-fn triple of x to out { set-val of (x * 3) to out }\n",
        )
        .unwrap();
        let app_src = dir.join("app.kres");
        let app_bin = dir.join("app_bin");
        std::fs::write(
            &app_src,
            "use \"helper.kres\"\ncap stdout : Stdout\ntriple of 14 to res\nout-num of res via stdout\n",
        )
        .unwrap();

        let compile = Command::new(&stage2_bin)
            .arg(&app_src)
            .arg(&app_bin)
            .output()
            .unwrap();
        assert!(
            compile.status.success(),
            "stage2 multi-file compile failed: stdout={} stderr={}",
            String::from_utf8_lossy(&compile.stdout),
            String::from_utf8_lossy(&compile.stderr),
        );
        let run = Command::new(&app_bin).output().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(run.status.code(), Some(0));
        assert_eq!(String::from_utf8_lossy(&run.stdout), "42\n");
    }

    // ---- 7. v0.7.0: Fail-Closed IEEE-754 F64 Floating-Point ----

    #[test]
    fn f64_lexer_keeps_dot_field_and_enum_unambiguous() {
        let src = r#"
            enum Mode { Fast, Safe }
            set-val of Mode.Fast to m
            set-f64 of 3.14159 to pi
            set-f64 of -0.5 to half
            set-f64 of (pi + half) to sum
            if sum > 2.0 {
                set-val of 1 to ok
            }
        "#;
        let ir = compile_to_ir(src).unwrap();
        assert!(!ir.stmts.is_empty());
    }

    #[test]
    fn f64_emits_finite_checked_rust() {
        let src = r#"
            set-f64 of 3.5 to a
            add-f64 !a of 1.5
            mul-f64 !a of 2.0
            div-f64 !a of 4.0
            sqrt-f64 of 2.0 to r2
            neg-f64 !r2
            u64-to-f64 of 7 to f7
            f64-to-u64 of f7 to u7
            set-f64 of (a + 0.25) to b
            if b > 2.5 {
                set-val of 1 to flag
            }
        "#;
        let rs = compile_to_rust_standalone("f64_demo", src).unwrap();
        assert!(rs.contains(".is_finite()"));
        assert!(rs.contains(".sqrt()"));
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn f64_sse2_math_arena_cmp_and_print_on_silicon() {
        let src = r#"
            cap stdout : Stdout
            cap arena  : Arena

            sqrt-f64 of 2.0 to r2
            out-f64 of r2 via stdout

            set-f64 of ((3.5 + 1.5) * 2.0 / 4.0) to calc
            out-f64 of calc via stdout

            set-f64 of 3.5 to negv
            neg-f64 !negv
            out-f64 of negv via stdout

            set-f64 of -0.0 to nz
            out-f64 of nz via stdout

            u64-to-f64 of 42 to f42
            f64-to-u64 of f42 to u42
            out-num of u42 via stdout

            alloc-slab in arena of 16 to buf
            store-f64 in arena from buf of r2
            load-f64 in arena of buf to r2_loaded
            out-f64 of r2_loaded via stdout

            if calc == 2.5 {
                out-write of "EQ_OK\n" via stdout
            }
            if negv < 0.0 {
                out-write of "LT_OK\n" via stdout
            }
            if r2 <= 1.5 {
                out-write of "LE_OK\n" via stdout
            }
            if r2 > 1.4 {
                out-write of "GT_OK\n" via stdout
            }
            if r2 >= 1.414 {
                out-write of "GE_OK\n" via stdout
            }
            if calc != 3.0 {
                out-write of "NE_OK\n" via stdout
            }
        "#;
        let (code, stdout, stderr) = run_elf("f64_x64_ok", &compile_to_elf64(src).unwrap());
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(
            stdout,
            "1.414213\n2.500000\n-3.500000\n0.000000\n42\n1.414213\nEQ_OK\nLT_OK\nLE_OK\nGT_OK\nGE_OK\nNE_OK\n"
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn f64_fail_closed_traps_101_on_div0_neg_sqrt_and_neg_to_u64() {
        let div0 = "
            set-f64 of 1.0 to x
            div-f64 !x of 0.0
        ";
        let (code, _, stderr) = run_elf("f64_div0", &compile_to_elf64(div0).unwrap());
        assert_eq!(code, 101, "expected 101 on f64 div0, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-5"));

        let neg_sqrt = "
            sqrt-f64 of -1.0 to bad
        ";
        let (code, _, stderr) = run_elf("f64_nsqrt", &compile_to_elf64(neg_sqrt).unwrap());
        assert_eq!(code, 101, "expected 101 on sqrt(-1), got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-5"));

        let neg_cast = "
            f64-to-u64 of -1.0 to bad
        ";
        let (code, _, stderr) = run_elf("f64_ncast", &compile_to_elf64(neg_cast).unwrap());
        assert_eq!(code, 101, "expected 101 on f64-to-u64(-1), got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-5"));

        let inf_ovf = "
            set-f64 of 100000000000000000000000000000000000000000000000000.0 to big
            mul-f64 !big of big
            mul-f64 !big of big
            mul-f64 !big of big
            mul-f64 !big of big
        ";
        let (code, _, stderr) = run_elf("f64_inf", &compile_to_elf64(inf_ovf).unwrap());
        assert_eq!(code, 101, "expected 101 on f64 overflow->Inf, got {code} ({stderr})");
        assert!(stderr.contains("FAIL-STOP I-5"));
    }

    // ---- 8. v0.7.0: Bare-Metal AArch64 Linux ELF64 Backend ----

    #[test]
    fn arm64_elf64_has_em_aarch64_and_3_wx_pt_load_plus_gnu_stack() {
        let src = r#"
            cap stdout : Stdout
            out-write of "arm64 ok\n" via stdout
        "#;
        let elf = compile_to_arm64_elf64(src).unwrap();
        assert_eq!(&elf[0..4], b"\x7fELF");
        let e_machine = u16::from_le_bytes(elf[18..20].try_into().unwrap());
        assert_eq!(e_machine, 183, "expected EM_AARCH64 (183)");
        let e_phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap()) as usize;
        let e_phentsize = u16::from_le_bytes(elf[54..56].try_into().unwrap()) as usize;
        let e_phnum = u16::from_le_bytes(elf[56..58].try_into().unwrap()) as usize;
        assert_eq!(e_phnum, 4);

        let read_ph = |idx: usize| -> (u32, u32, u64, u64, u64, u64) {
            let off = e_phoff + idx * e_phentsize;
            (
                u32::from_le_bytes(elf[off..off + 4].try_into().unwrap()),
                u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap()),
                u64::from_le_bytes(elf[off + 8..off + 16].try_into().unwrap()),
                u64::from_le_bytes(elf[off + 16..off + 24].try_into().unwrap()),
                u64::from_le_bytes(elf[off + 32..off + 40].try_into().unwrap()),
                u64::from_le_bytes(elf[off + 40..off + 48].try_into().unwrap()),
            )
        };
        let (t0, f0, _, v0, fs0, ms0) = read_ph(0);
        assert_eq!((t0, f0), (1, 5));
        assert!(fs0 > 0 && ms0 == fs0);

        let (t1, f1, o1, v1, fs1, ms1) = read_ph(1);
        assert_eq!((t1, f1), (1, 4));
        assert_eq!(o1 % 0x1000, 0);
        assert_eq!(v1 % 0x1000, 0);
        assert!(v1 >= v0 + ms0);
        assert!(fs1 > 0 && ms1 == fs1);

        let (t2, f2, _, _, fs2, ms2) = read_ph(2);
        assert_eq!((t2, f2), (1, 6));
        assert_eq!(fs2, 0);
        assert_eq!(ms2, 0x0040_9000);

        let (t3, f3, _, _, _, _) = read_ph(3);
        assert_eq!((t3, f3), (0x6474_E551, 6));
    }

    #[cfg(target_os = "linux")]
    fn run_arm64_qemu(name: &str, elf: &[u8], args: &[&str]) -> Option<(i32, String, String)> {
        use std::os::unix::fs::PermissionsExt;
        use std::process::Command;

        let qemu = ["qemu-aarch64", "qemu-aarch64-static"]
            .into_iter()
            .find(|bin| {
                Command::new("which")
                    .arg(bin)
                    .output()
                    .is_ok_and(|o| o.status.success())
            })?;

        let path = std::env::temp_dir().join(format!("kres_arm64_{name}_{}", std::process::id()));
        std::fs::write(&path, elf).expect("write temp arm64 elf");
        std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x");
        let out = Command::new(qemu)
            .arg(&path)
            .args(args)
            .output()
            .expect("run qemu-aarch64");
        let _ = std::fs::remove_file(&path);
        Some((
            out.status.code().unwrap_or(-1),
            String::from_utf8_lossy(&out.stdout).into_owned(),
            String::from_utf8_lossy(&out.stderr).into_owned(),
        ))
    }

    #[cfg(target_os = "linux")]
    #[test]
    fn arm64_executes_f64_functions_arena_scan_and_traps_under_qemu() {
        // 1. F64 + def-fn + arena + enum/match + slice + loop
        let src = r#"
            cap stdout : Stdout
            cap arena  : Arena
            cap fuel   : Fuel

            enum Kind { Alpha, Beta }

            def-fn mix from h against x to next {
                set-val of (((h * 31) + x) % 1000000007) to next
            }

            set-fuel !fuel of 100
            alloc-slab in arena of 32 to buf
            set-val of 0 to h
            set-val of 1 to i
            looping fuel of 5 {
                mix from h against i to h
                store-u8 in arena from (buf + (i - 1)) of i
                add-val !i of 1
            }
            out-num of h via stdout

            slice-new in arena from buf against 5 to sl
            slice-get-u8 in arena from sl against 4 to last_b
            out-num of last_b via stdout

            set-val of Kind.Beta to k
            match k {
                Kind.Alpha => { out-write of "A\n" via stdout },
                Kind.Beta  => { out-write of "B\n" via stdout },
            }

            sqrt-f64 of 2.0 to r2
            out-f64 of r2 via stdout
            set-f64 of ((3.5 + 1.5) * 2.0 / 4.0) to q
            out-f64 of q via stdout
            set-f64 of 3.5 to negv
            neg-f64 !negv
            out-f64 of negv via stdout
            store-f64 in arena from (buf + 16) of r2
            load-f64 in arena of (buf + 16) to r2b
            out-f64 of r2b via stdout
            if r2 > 1.4 {
                out-write of "ARM_F64_OK\n" via stdout
            }
        "#;
        let mut expected_h = 0u64;
        for i in 1u64..=5 {
            expected_h = (expected_h * 31 + i) % 1_000_000_007;
        }
        let elf = compile_to_arm64_elf64(src).unwrap();
        let Some((code, stdout, stderr)) = run_arm64_qemu("full", &elf, &[]) else {
            return;
        };
        assert_eq!(code, 0, "qemu stderr: {stderr}");
        assert_eq!(
            stdout,
            format!("{expected_h}\n5\nB\n1.414213\n2.500000\n-3.500000\n1.414213\nARM_F64_OK\n")
        );

        // 2. Fail-closed traps 101 / 102 / 103 / 104 on AArch64
        let trap_cases: [(&str, &str, i32); 6] = [
            ("div0", "set-val of (5 / 0) to bad", 101),
            ("fdiv0", "set-f64 of 1.0 to x; div-f64 !x of 0.0", 101),
            ("fsqrt", "sqrt-f64 of -1.0 to x", 101),
            ("fuel", "cap fuel : Fuel; set-fuel !fuel of 2; looping fuel of 3 { set-val of 1 to x }", 102),
            ("arena", "cap arena : Arena; alloc-slab in arena of 0x00400001 to big", 103),
            ("oob", "cap arena : Arena; alloc-slab in arena of 4 to b; load-u8 in arena of (b + 4) to x", 104),
        ];
        for (name, tsrc, want_code) in trap_cases {
            let telf = compile_to_arm64_elf64(tsrc).unwrap();
            let (c, _, err) = run_arm64_qemu(name, &telf, &[]).unwrap();
            assert_eq!(c, want_code, "arm64 trap `{name}` expected {want_code}, got {c} ({err})");
        }

        // 3. Compile & execute bench/scan.kres on AArch64 QEMU!
        let scan_path = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("bench")
            .join("scan.kres");
        let scan_elf = compile_file_to_arm64_elf64(&scan_path).unwrap().elf;
        let sample = std::env::temp_dir().join(format!("kres_arm64_scan_in_{}.txt", std::process::id()));
        std::fs::write(&sample, b"hello world\nsecond line\n").unwrap();
        let (sc_x64, out_x64, err_x64) = {
            let x64_elf = compile_file_to_elf64(&scan_path).unwrap().elf;
            #[cfg(target_arch = "x86_64")]
            {
                run_elf_args("scan_x64_cmp", &x64_elf, &[sample.to_str().unwrap()])
            }
            #[cfg(not(target_arch = "x86_64"))]
            {
                let _ = x64_elf;
                (0, String::new(), String::new())
            }
        };
        let (sc_arm, out_arm, err_arm) =
            run_arm64_qemu("scan", &scan_elf, &[sample.to_str().unwrap()]).unwrap();
        let _ = std::fs::remove_file(&sample);
        assert_eq!(sc_arm, 0, "arm64 scan stderr: {err_arm}");
        #[cfg(target_arch = "x86_64")]
        {
            assert_eq!(sc_x64, 0, "x64 scan stderr: {err_x64}");
            assert_eq!(out_arm, out_x64, "arm64 and x64 bench/scan.kres output must match bit-for-bit!");
        }
    }

    // ---- v0.8.0: Configurable Boot-Time Arena & Ring 3 Dynamic FFI ----

    #[test]
    fn arena_decl_validation_and_manifest_ram_and_dynamic_ffi_flags() {
        // Reject out-of-bounds, unaligned, bad unit, and duplicate arena declarations.
        for bad in [
            "arena 32K\n",
            "arena 8192M\n",
            "arena 65K\n",
            "arena 16G\n",
            "arena 16M\narena 32M\n",
        ] {
            assert!(
                compile_to_ir(bad).is_err(),
                "expected invalid arena decl to fail: {bad:?}"
            );
        }

        // Valid arena 64M static program: dynamic_ffi = false, max_ram_bytes = 0x9000 + 64 MiB.
        let static_src = r#"
            arena 64M
            cap arena : Arena
            alloc-slab in arena of 64 to b
        "#;
        let m_static = build_manifest(static_src).unwrap();
        assert_eq!(m_static.max_ram_bytes, 0x9000 + 64 * 1024 * 1024);
        assert!(!m_static.dynamic_ffi);
        let static_json = manifest_to_json(&m_static);
        assert!(static_json.contains("\"dynamic_ffi\": false"), "{static_json}");

        // Valid arena 256K compiles cleanly.
        let small_src = r#"
            arena 256K
            cap arena : Arena
            alloc-slab in arena of 1024 to b
        "#;
        let m_small = build_manifest(small_src).unwrap();
        assert_eq!(m_small.max_ram_bytes, 0x9000 + 256 * 1024);
        assert!(!m_small.dynamic_ffi);

        // Ring 3 FFI program: max_ring = 3, dynamic_ffi = true.
        let ffi_src = r#"
            cap ffi : Ffi
            cap proc : Process
            try-ffi-open of "libc.so.6" via ffi to opt_lib
            if no opt_lib {
                seal-exit of 1 via proc
            } else {
                unwrap-lib !opt_lib to lib
                ffi-close !lib via ffi
            }
        "#;
        let m_ffi = build_manifest(ffi_src).unwrap();
        assert_eq!(m_ffi.max_ring, 3);
        assert!(m_ffi.dynamic_ffi);
        let ffi_json = manifest_to_json(&m_ffi);
        assert!(ffi_json.contains("\"dynamic_ffi\": true"), "{ffi_json}");
        assert!(ffi_json.contains("\"max_ring\": 3"), "{ffi_json}");
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn arena_64m_allocates_32mib_handles_try_alloc_no_and_traps_oob_104() {
        let src = r#"
            arena 64M
            cap arena  : Arena
            cap stdout : Stdout
            cap proc   : Process

            alloc-slab in arena of 33554432 to big
            store-u64 in arena from (big + 33554424) of 0xCAFEBABEDEADBEEF
            load-u64 in arena of (big + 33554424) to got
            out-num of got via stdout

            try-alloc-slab in arena of 41943040 to opt_too_big
            if no opt_too_big {
                out-write of "TRY_NO\n" via stdout
            } else {
                out-write of "BAD\n" via stdout
                seal-exit of 2 via proc
            }
        "#;
        let elf = compile_to_elf64(src).unwrap();
        // Zero disk bloat: 64 MiB arena lives purely in p_memsz with p_filesz = 0.
        assert!(elf.len() < 65536, "arena 64M ELF bloated to {} bytes", elf.len());
        let (code, stdout, stderr) = run_elf("arena_64m_ok", &elf);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, format!("{}\nTRY_NO\n", 0xCAFE_BABE_DEAD_BEEFu64));

        // OOB past 32 MiB allocated slab must still trap 104!
        let oob_src = r#"
            arena 64M
            cap arena : Arena
            alloc-slab in arena of 33554432 to big
            load-u8 in arena of (big + 33554432) to bad
        "#;
        let oob_elf = compile_to_elf64(oob_src).unwrap();
        let (oob_code, _, _) = run_elf("arena_64m_oob", &oob_elf);
        assert_eq!(oob_code, 104);

        // Self-host stage3_kresc also honors `arena 64M`!
        let dir = std::env::temp_dir().join(format!("kres_stage3_arena_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        let selfhost_src = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("..")
            .join("..")
            .join("selfhost")
            .join("kresc.kres");
        let s1 = dir.join("stage1");
        let s2 = dir.join("stage2");
        let test_kres = dir.join("a64.kres");
        let test_bin = dir.join("a64");
        let s1_elf = compile_file_to_elf64(&selfhost_src).unwrap().elf;
        std::fs::write(&s1, &s1_elf).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&s1, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let st2 = std::process::Command::new(&s1)
            .arg(&selfhost_src)
            .arg(&s2)
            .output()
            .unwrap();
        assert!(st2.status.success(), "stage1->stage2 failed");
        std::fs::write(&test_kres, src).unwrap();
        let st_a = std::process::Command::new(&s2)
            .arg(&test_kres)
            .arg(&test_bin)
            .output()
            .unwrap();
        assert!(st_a.status.success(), "stage2 failed to compile arena 64M");
        let out_a = std::process::Command::new(&test_bin).output().unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(out_a.status.code(), Some(0));
        assert_eq!(
            String::from_utf8_lossy(&out_a.stdout),
            format!("{}\nTRY_NO\n", 0xCAFE_BABE_DEAD_BEEFu64)
        );
    }

    #[test]
    fn arena_64m_executes_under_qemu_arm64() {
        let has_qemu = std::process::Command::new("qemu-aarch64")
            .arg("--version")
            .output()
            .map(|o| o.status.success())
            .unwrap_or(false);
        if !has_qemu {
            eprintln!("skipping arena_64m_executes_under_qemu_arm64: qemu-aarch64 not installed");
            return;
        }
        let src = r#"
            arena 64M
            cap arena  : Arena
            cap stdout : Stdout
            cap proc   : Process

            alloc-slab in arena of 33554432 to big
            store-u64 in arena from (big + 33554424) of 0x1122334455667788
            load-u64 in arena of (big + 33554424) to got
            out-num of got via stdout

            try-alloc-slab in arena of 41943040 to opt_too_big
            if no opt_too_big {
                out-write of "ARM_TRY_NO\n" via stdout
            } else {
                seal-exit of 2 via proc
            }
        "#;
        let elf = compile_to_arm64_elf64(src).unwrap();
        assert!(elf.len() < 65536, "arm64 arena 64M ELF bloated to {} bytes", elf.len());
        let path = std::env::temp_dir().join(format!("kres_arm64_a64_{}", std::process::id()));
        std::fs::write(&path, &elf).unwrap();
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::set_permissions(&path, std::fs::Permissions::from_mode(0o755)).unwrap();
        }
        let out = std::process::Command::new("qemu-aarch64")
            .arg(&path)
            .output()
            .unwrap();
        let _ = std::fs::remove_file(&path);
        assert_eq!(out.status.code(), Some(0));
        assert_eq!(
            String::from_utf8_lossy(&out.stdout),
            format!("{}\nARM_TRY_NO\n", 0x1122_3344_5566_7788u64)
        );
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn ring3_dynamic_ffi_calls_libc_strlen_handles_missing_lib_and_enforces_linear_dynlib() {
        // 1. Compile-time linear & ring checks for Ffi / DynLib
        let leak_src = r#"
            cap ffi : Ffi
            try-ffi-open of "libc.so.6" via ffi to opt_lib
            unwrap-lib !opt_lib to lib
        "#;
        assert!(matches!(
            compile_to_ir(leak_src).unwrap_err(),
            CompileError::OrphanedLiveResource { .. }
        ));

        let double_close_src = r#"
            cap ffi : Ffi
            try-ffi-open of "libc.so.6" via ffi to opt_lib
            unwrap-lib !opt_lib to lib
            ffi-close !lib via ffi
            ffi-close !lib via ffi
        "#;
        assert!(matches!(
            compile_to_ir(double_close_src).unwrap_err(),
            CompileError::UseAfterConsume { .. }
        ));

        let bad_seal_close = r#"
            cap ffi : Ffi
            try-ffi-open of "libc.so.6" via ffi to opt_lib
            unwrap-lib !opt_lib to lib
            seal-close !lib
        "#;
        assert!(matches!(
            compile_to_ir(bad_seal_close).unwrap_err(),
            CompileError::TypeMismatch { .. }
        ));

        let ring_violation = r#"
            cap ffi : Ffi
            def-fn bad ring 2 via f : Ffi {
                try-ffi-open of "libc.so.6" via f to o
            }
        "#;
        assert!(matches!(
            compile_to_ir(ring_violation).unwrap_err(),
            CompileError::RingViolation {
                allowed_ring: 2,
                required_ring: 3,
                ..
            }
        ));

        // 2. Runtime silicon verification against live libc.so.6
        let src = r#"
            cap ffi    : Ffi
            cap arena  : Arena
            cap stdout : Stdout
            cap proc   : Process
            cap fuel   : Fuel

            set-fuel !fuel of 500
            str-copy in arena of "hello kres ffi!" to msg
            arena-used in arena to used_before

            // Missing library cleanly hits `if no`
            try-ffi-open of "libdefinitely_nonexistent_99.so" via ffi to opt_missing
            if no opt_missing {
                out-write of "MISS_OK\n" via stdout
            } else {
                seal-exit of 2 via proc
            }

            // Open libc.so.6, resolve strlen, call it, verify r12 fuel & r13 arena survive!
            try-ffi-open of "libc.so.6" via ffi to opt_lib
            if no opt_lib {
                seal-exit of 3 via proc
            } else {
                unwrap-lib !opt_lib to lib
                ffi-sym !lib of "strlen" via ffi to opt_fn
                if no opt_fn {
                    out-write of "NOSYM\n" via stdout
                } else {
                    set-val of opt_fn to fn_strlen
                    ffi-call(of fn_strlen, of msg) via ffi to len1
                    out-num of len1 via stdout
                    ffi-call(fn_strlen, msg) via ffi to len2
                    out-num of len2 via stdout
                }
                ffi-close !lib via ffi
            }

            fuel-left of fuel to f_after
            arena-used in arena to used_after
            out-num of f_after via stdout
            if used_after == used_before {
                out-write of "ARENA_INTACT\n" via stdout
            } else {
                seal-exit of 4 via proc
            }
        "#;
        let elf = compile_to_elf64(src).unwrap();

        // Verify W^X across dynamic ELF64 program headers
        let e_phoff = u64::from_le_bytes(elf[32..40].try_into().unwrap()) as usize;
        let e_phentsize = u16::from_le_bytes(elf[54..56].try_into().unwrap()) as usize;
        let e_phnum = u16::from_le_bytes(elf[56..58].try_into().unwrap()) as usize;
        assert_eq!(e_phnum, 8);
        let mut saw_interp = false;
        let mut saw_dynamic = false;
        let mut saw_gnu_stack_rw = false;
        for i in 0..e_phnum {
            let off = e_phoff + i * e_phentsize;
            let p_type = u32::from_le_bytes(elf[off..off + 4].try_into().unwrap());
            let p_flags = u32::from_le_bytes(elf[off + 4..off + 8].try_into().unwrap());
            if p_type == 1 {
                assert_ne!(p_flags & 3, 3, "PT_LOAD #{i} must not be both W and X");
            } else if p_type == 3 {
                saw_interp = true;
            } else if p_type == 2 {
                saw_dynamic = true;
            } else if p_type == 0x6474_E551 {
                assert_eq!(p_flags, 6, "PT_GNU_STACK must be RW (non-exec)");
                saw_gnu_stack_rw = true;
            }
        }
        assert!(saw_interp && saw_dynamic && saw_gnu_stack_rw);

        let (code, stdout, stderr) = run_elf("ffi_libc_strlen", &elf);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, "MISS_OK\n15\n15\n500\nARENA_INTACT\n");
    }

    #[test]
    fn pkg_init_add_lock_verify_and_use_module_import_end_to_end() {
        let root = std::env::temp_dir().join(format!("kres_pkg_e2e_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&root);
        let lib_dir = root.join("mylib");
        let app_dir = root.join("myapp");
        std::fs::create_dir_all(&lib_dir).unwrap();
        std::fs::create_dir_all(&app_dir).unwrap();

        // 1. Scaffold library & app packages via pkg API
        pkg::init_package(&lib_dir, "mylib").unwrap();
        pkg::init_package(&app_dir, "myapp").unwrap();
        std::fs::write(
            lib_dir.join("src/math.kres"),
            "def-fn triple-it of x to out {\n    set-val of (x * 3) to out\n}\n",
        )
        .unwrap();

        // 2. Add local path dependency -> writes kres.toml + SHA-256 kres.lock
        let entry = pkg::add_path_dependency(&app_dir, "mylib", "../mylib").unwrap();
        assert_eq!(entry.sha256.len(), 64, "SHA-256 hex digest must be 64 chars");
        assert!(app_dir.join("kres.lock").is_file());

        // Round-trip manifest & lockfile verification
        let lock = pkg::verify_lock(&app_dir).unwrap();
        assert_eq!(lock.packages["mylib"].sha256, entry.sha256);

        let list_out = pkg::format_dependency_list(&app_dir).unwrap();
        assert!(list_out.contains("myapp v0.1.0"));
        assert!(list_out.contains(&entry.sha256));

        // 3. Import `use mylib.math`, compile, and execute on silicon
        let main_path = app_dir.join("src/main.kres");
        std::fs::write(
            &main_path,
            "use mylib.math\ncap stdout : Stdout\ntriple-it of 14 to res\nout-num of res via stdout\n",
        )
        .unwrap();

        let elf = compile_file_to_elf64(&main_path).unwrap();
        let (code, stdout, stderr) = run_elf("pkg_mylib_math", &elf.elf);
        assert_eq!(code, 0, "stderr: {stderr}");
        assert_eq!(stdout, "42\n");

        // 4. Tamper with a single byte in mylib -> verify_lock AND compile MUST fail closed!
        std::fs::write(
            lib_dir.join("src/math.kres"),
            "def-fn triple-it of x to out {\n    set-val of (x * 4) to out\n}\n",
        )
        .unwrap();
        assert!(matches!(
            pkg::verify_lock(&app_dir),
            Err(PkgError::LockMismatch { ref name, .. }) if name == "mylib"
        ));
        let tampered_err = compile_file_to_elf64(&main_path).unwrap_err();
        assert!(
            format!("{tampered_err:?}").contains("sha256 mismatch"),
            "expected sha256 mismatch error, got {tampered_err:?}"
        );

        let _ = std::fs::remove_dir_all(&root);
    }

    #[test]
    fn lsp_initialize_diagnostics_hover_definition_and_formatting_roundtrip() {
        let mut server = LspServer::new();

        // 1. initialize
        let init_replies = server.handle_message(
            r#"{"jsonrpc":"2.0","id":1,"method":"initialize","params":{"capabilities":{}}}"#,
        );
        assert_eq!(init_replies.len(), 1);
        assert!(init_replies[0].contains("\"textDocumentSync\":1"));
        assert!(init_replies[0].contains("\"hoverProvider\":true"));
        assert!(init_replies[0].contains("\"definitionProvider\":true"));
        assert!(init_replies[0].contains("\"documentFormattingProvider\":true"));

        // initialized notification yields no response
        assert!(server
            .handle_message(r#"{"jsonrpc":"2.0","method":"initialized","params":{}}"#)
            .is_empty());

        // 2. didOpen with valid messy source -> 0 diagnostics
        let valid_src = "cap   stdout :  Stdout\n\n\nstruct Point {\n    x : U64\n    y : U32\n}\n\ndef-fn greet of n via s : Stdout {\n    out-num of n via s\n}\n\ngreet of 7 via stdout\n";
        let escaped_valid = manifest::json_escape(valid_src);
        let open_ok = server.handle_message(&format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didOpen\",\"params\":{{\"textDocument\":{{\"uri\":\"file:///tmp/demo.kres\",\"languageId\":\"kres\",\"version\":1,\"text\":\"{escaped_valid}\"}}}}}}"
        ));
        assert_eq!(open_ok.len(), 1);
        assert!(open_ok[0].contains("textDocument/publishDiagnostics"));
        assert!(open_ok[0].contains("\"diagnostics\":[]"));

        // 3. hover on `greet` shows signature + inferred ring 2
        let hover_fn = server.handle_message(
            r#"{"jsonrpc":"2.0","id":2,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///tmp/demo.kres"},"position":{"line":12,"character":2}}}"#,
        );
        assert_eq!(hover_fn.len(), 1);
        assert!(hover_fn[0].contains("def-fn greet"));
        assert!(hover_fn[0].contains("ring 2"));

        // hover on `Point` shows fields & byte size
        let hover_struct = server.handle_message(
            r#"{"jsonrpc":"2.0","id":3,"method":"textDocument/hover","params":{"textDocument":{"uri":"file:///tmp/demo.kres"},"position":{"line":3,"character":8}}}"#,
        );
        assert_eq!(hover_struct.len(), 1);
        assert!(hover_struct[0].contains("struct Point"));
        assert!(hover_struct[0].contains("16 bytes"));

        // 4. definition on call to `greet` jumps to line 8 (0-indexed)
        let def_reply = server.handle_message(
            r#"{"jsonrpc":"2.0","id":4,"method":"textDocument/definition","params":{"textDocument":{"uri":"file:///tmp/demo.kres"},"position":{"line":12,"character":2}}}"#,
        );
        assert_eq!(def_reply.len(), 1);
        assert!(def_reply[0].contains("\"line\":8"));

        // 5. formatting returns a TextEdit normalizing whitespace
        let fmt_reply = server.handle_message(
            r#"{"jsonrpc":"2.0","id":5,"method":"textDocument/formatting","params":{"textDocument":{"uri":"file:///tmp/demo.kres"},"options":{"tabSize":4,"insertSpaces":true}}}"#,
        );
        assert_eq!(fmt_reply.len(), 1);
        assert!(fmt_reply[0].contains("cap stdout : Stdout"));

        // 6. didChange to invalid source -> emits diagnostic with invariant code + suggested fix
        let bad_src = "raw count : U64\nif no count {\n    abort\n}\n";
        let escaped_bad = manifest::json_escape(bad_src);
        let change_bad = server.handle_message(&format!(
            "{{\"jsonrpc\":\"2.0\",\"method\":\"textDocument/didChange\",\"params\":{{\"textDocument\":{{\"uri\":\"file:///tmp/demo.kres\",\"version\":2}},\"contentChanges\":[{{\"text\":\"{escaped_bad}\"}}]}}}}"
        ));
        assert_eq!(change_bad.len(), 1);
        assert!(change_bad[0].contains("I-1:NonOptionalIfNo"));
        assert!(change_bad[0].contains("Fix:"));

        // 7. shutdown + exit lifecycle
        let shut = server.handle_message(r#"{"jsonrpc":"2.0","id":6,"method":"shutdown"}"#);
        assert_eq!(shut.len(), 1);
        assert!(shut[0].contains("\"result\":null"));
        assert!(!server.should_exit());
        assert!(server
            .handle_message(r#"{"jsonrpc":"2.0","method":"exit"}"#)
            .is_empty());
        assert!(server.should_exit());
    }

    #[test]
    fn shifts_rol_u32_and_add_u32_on_x64_arm64_and_rust() {
        let src = r#"
cap stdout : Stdout
cap proc   : Process
cap fuel   : Fuel

set-fuel !fuel of 100

// Shift precedence: `+` binds tighter than `<<`/`>>`, which bind tighter than `&`/`^`/`|`.
set-val of (1 << 4) to s1
set-val of (0xFF00 >> 8) to s2
set-val of (1 << 2 + 1) to s3       // 1 << 3 = 8
set-val of 3 to sh
set-val of (5 << sh) to s4          // 40
set-val of (160 >> sh) to s5        // 20
set-val of (1 << 0) to s6           // 1
set-val of (0x8000000000000000 >> 63) to s7 // 1

// rol-u32 (constant, 0, 32, and dynamic) + zero-extension of upper 32 bits.
set-val of 0x1000000012345678 to r1
rol-u32 !r1 of 16                   // 0x56781234
set-val of 0x10000000AABBCCDD to r0
rol-u32 !r0 of 0                    // 0xAABBCCDD (zero-extended)
set-val of 0x10000000AABBCCDD to r32
rol-u32 !r32 of 32                  // 0xAABBCCDD (zero-extended)
set-val of 0x12345678 to rd
set-val of 8 to k
rol-u32 !rd of k                    // 0x34567812

// Wrapping add-u32 without overflow trap + zero-extension.
set-val of 0xFFFFFFFF to w1
add-u32 !w1 of 1                    // 0
set-val of 0x10000000FFFFFFF0 to w2
set-val of 0x20 to d2
add-u32 !w2 of d2                   // 0x10

// Leaf-loop cached path for rol-u32 and add-u32.
set-val of 0x11111111 to a
set-val of 0x01020304 to b
set-val of 0x9b8d6f43 to c
set-val of 0x01234567 to d
looping fuel of 1 {
    add-u32 !a of b
    set-val of (d ^ a) to d
    rol-u32 !d of 16
    add-u32 !c of d
    set-val of (b ^ c) to b
    rol-u32 !b of 12
    add-u32 !a of b
    set-val of (d ^ a) to d
    rol-u32 !d of 8
    add-u32 !c of d
    set-val of (b ^ c) to b
    rol-u32 !b of 7
}

out-num of s1 via stdout
out-num of s2 via stdout
out-num of s3 via stdout
out-num of s4 via stdout
out-num of s5 via stdout
out-num of s6 via stdout
out-num of s7 via stdout
out-num of r1 via stdout
out-num of r0 via stdout
out-num of r32 via stdout
out-num of rd via stdout
out-num of w1 via stdout
out-num of w2 via stdout
out-num of a via stdout
out-num of b via stdout
out-num of c via stdout
out-num of d via stdout
seal-exit of 0 via proc
"#;
        let expected = format!(
            "{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n{}\n",
            16,
            255,
            8,
            40,
            20,
            1,
            1,
            0x5678_1234u64,
            0xAABB_CCDDu64,
            0xAABB_CCDDu64,
            0x3456_7812u64,
            0,
            0x10,
            0xea2a_92f4u64,
            0xcb1c_f8ceu64,
            0x4581_472eu64,
            0x5881_c4bbu64,
        );

        let elf_x64 = compile_to_elf64(src).expect("compile x64");
        let (code, out, err) = run_elf("shifts_arx_x64", &elf_x64);
        assert_eq!(code, 0, "x64 stderr={err}");
        assert_eq!(out, expected);

        let elf_arm64 = compile_to_arm64_elf64(src).expect("compile arm64");
        if let Some((acode, aout, aerr)) = run_arm64_qemu("shifts_arx_arm64", &elf_arm64, &[]) {
            assert_eq!(acode, 0, "arm64 stderr={aerr}");
            assert_eq!(aout, expected);
        }

        let rs_src = compile_to_rust(
            "run_arx",
            r#"
raw a : U64
raw b : U64
raw c : U64
raw d : U64
set-val of (1 << 4) to s1
set-val of (0xFF00 >> 8) to s2
set-val of s1 to a
set-val of s2 to b
add-u32 !a of b
rol-u32 !a of 16
"#,
        )
        .expect("emit rust");
        assert!(rs_src.contains("checked_shl"), "rs={rs_src}");
        assert!(rs_src.contains("checked_shr"), "rs={rs_src}");
        assert!(rs_src.contains("rotate_left"), "rs={rs_src}");
        assert!(rs_src.contains("wrapping_add"), "rs={rs_src}");
    }

    #[test]
    fn shifts_trap_101_on_ge_64() {
        let cases = [
            "cap proc : Process\nset-val of (1 << 64) to x\nseal-exit of 0 via proc\n",
            "cap proc : Process\nset-val of (1 >> 64) to x\nseal-exit of 0 via proc\n",
            "cap proc : Process\nset-val of 64 to s\nset-val of (1 << s) to x\nseal-exit of 0 via proc\n",
            "cap proc : Process\nset-val of 65 to s\nset-val of (1 >> s) to x\nseal-exit of 0 via proc\n",
        ];
        for (i, src) in cases.iter().enumerate() {
            let elf_x64 = compile_to_elf64(src).expect("compile x64");
            let (code, _, _) = run_elf(&format!("shift_trap_{i}_x64"), &elf_x64);
            assert_eq!(code, 101, "x64 case {i} must trap 101");

            let elf_arm64 = compile_to_arm64_elf64(src).expect("compile arm64");
            if let Some((acode, _, _)) =
                run_arm64_qemu(&format!("shift_trap_{i}_arm64"), &elf_arm64, &[])
            {
                assert_eq!(acode, 101, "arm64 case {i} must trap 101");
            }
        }
    }

    #[test]
    fn stage3_compiles_shifts_rol_u32_add_u32_and_chacha() {
        let selfhost_src = include_str!("../../../selfhost/kresc.kres");
        let s1 = compile_to_elf64(selfhost_src).expect("stage1");
        let s1_path = std::env::temp_dir().join("kres_s1_arx_test");
        let s2_path = std::env::temp_dir().join("kres_s2_arx_test");
        let sh_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../selfhost/kresc.kres");
        {
            use std::os::unix::fs::PermissionsExt;
            std::fs::write(&s1_path, &s1).expect("write s1");
            std::fs::set_permissions(&s1_path, std::fs::Permissions::from_mode(0o755))
                .expect("chmod s1");
        }
        let st = std::process::Command::new(&s1_path)
            .arg(&sh_path)
            .arg(&s2_path)
            .status()
            .expect("run s1");
        assert!(st.success(), "stage2 build failed");

        let chacha_path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../bench/suite/chacha.kres");
        let chacha_bin = std::env::temp_dir().join("kres_chacha_s2_test");
        let st2 = std::process::Command::new(&s2_path)
            .arg(&chacha_path)
            .arg(&chacha_bin)
            .status()
            .expect("s2 compile chacha");
        assert!(st2.success(), "stage2 failed compiling chacha.kres");
        let out = std::process::Command::new(&chacha_bin)
            .output()
            .expect("run chacha");
        assert!(out.status.success());
        assert_eq!(String::from_utf8_lossy(&out.stdout).trim(), "2252289454800938");

        let shift_src = r#"
cap stdout : Stdout
cap proc   : Process
set-val of (1 << 4) to a
set-val of (0xFF00 >> 8) to b
set-val of 3 to sh
set-val of (5 << sh) to c
set-val of (160 >> sh) to d
out-num of (a + b + c + d) via stdout
seal-exit of 0 via proc
"#;
        let shift_kres = std::env::temp_dir().join("kres_shift_s2_test.kres");
        let shift_bin = std::env::temp_dir().join("kres_shift_s2_test");
        std::fs::write(&shift_kres, shift_src).expect("write shift_kres");
        let st3 = std::process::Command::new(&s2_path)
            .arg(&shift_kres)
            .arg(&shift_bin)
            .status()
            .expect("s2 compile shift");
        assert!(st3.success());
        let sout = std::process::Command::new(&shift_bin)
            .output()
            .expect("run shift");
        assert!(sout.status.success());
        assert_eq!(String::from_utf8_lossy(&sout.stdout).trim(), "331");

        let _ = std::fs::remove_file(&s1_path);
        let _ = std::fs::remove_file(&s2_path);
        let _ = std::fs::remove_file(&chacha_bin);
        let _ = std::fs::remove_file(&shift_kres);
        let _ = std::fs::remove_file(&shift_bin);
    }

    #[test]
    fn f64_xmm_cached_leaf_loop_mandel_and_trap_101() {
        let mandel_src = include_str!("../../../bench/suite/mandel.kres");
        let elf = compile_to_elf64(mandel_src).expect("compile mandel");
        let (code, out, err) = run_elf("mandel_xmm_cached", &elf);
        assert_eq!(code, 0, "stderr={err}");
        assert_eq!(out.trim(), "5509521");

        // Verify I-5 NaN/±Inf trap 101 stays intact inside XMM-cached leaf loop.
        let trap_src = r#"
cap proc : Process
cap fuel : Fuel
set-fuel !fuel of 100
set-f64 of 1.0 to x
set-f64 of 0.0 to z
looping fuel of 10 {
    set-f64 of (x / z) to y
    set-f64 of (x + y) to x
}
seal-exit of 0 via proc
"#;
        let t_elf = compile_to_elf64(trap_src).expect("compile trap");
        let (tcode, _, _) = run_elf("f64_xmm_loop_div0_trap", &t_elf);
        assert_eq!(tcode, 101, "div0 inside XMM-cached leaf loop must trap 101");

        let ovf_src = r#"
cap proc : Process
cap fuel : Fuel
set-fuel !fuel of 100
set-f64 of 1000000000000000000000000000000.0 to x
looping fuel of 20 {
    set-f64 of (x * x) to x
}
seal-exit of 0 via proc
"#;
        let o_elf = compile_to_elf64(ovf_src).expect("compile ovf");
        let (ocode, _, _) = run_elf("f64_xmm_loop_inf_trap", &o_elf);
        assert_eq!(ocode, 101, "±Inf overflow inside XMM-cached leaf loop must trap 101");

        // Verify `1.0 / (big * big)` traps 101 even though IEEE-754 `1.0 / +Inf == 0.0`.
        let div_inf_src = r#"
cap proc : Process
cap fuel : Fuel
set-fuel !fuel of 100
set-f64 of 10000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000.0 to big
looping fuel of 2 {
    set-f64 of (1.0 / (big * big)) to r
}
seal-exit of 0 via proc
"#;
        let di_elf = compile_to_elf64(div_inf_src).expect("compile div_inf");
        let (dicode, _, _) = run_elf("f64_xmm_loop_div_inf_trap", &di_elf);
        assert_eq!(dicode, 101, "1.0 / (big * big) must trap 101, not silently produce 0.0");
    }

    #[cfg(all(target_os = "linux", target_arch = "x86_64"))]
    #[test]
    fn kres_http_mcp_serves_http_and_mcp_jsonrpc_over_epoll() {
        use std::io::{Read, Write};
        use std::os::unix::fs::PermissionsExt;
        use std::os::unix::net::UnixStream;
        use std::process::Command;
        use std::time::{Duration, Instant};

        // Ensure linear I-3 enforcement on server socket primitives.
        let leaked_srv = r#"
            cap net : Net
            sock-listen-tcp of 8080 via net to srv
        "#;
        assert!(matches!(
            compile_to_elf64(leaked_srv),
            Err(CompileError::OrphanedLiveResource { name, .. }) if name == "srv"
        ));
        let leaked_client = r#"
            cap net : Net
            sock-listen-unix of "/tmp/unused_kres.sock" via net to srv
            try-sock-accept !srv via net to opt_c
            if no opt_c {
            } else {
                unwrap-sock !opt_c to c
            }
            close-sock !srv via net
        "#;
        assert!(matches!(
            compile_to_elf64(leaked_client),
            Err(CompileError::OrphanedLiveResource { name, .. }) if name == "c"
        ));

        let src = include_str!("../../../tools/kres_http_mcp.kres");
        let elf = compile_to_elf64(src).expect("compile tools/kres_http_mcp.kres");
        let bin_path = std::env::temp_dir().join(format!("kres_mcp_bin_{}", std::process::id()));
        let sock_path = std::env::temp_dir().join(format!("kres_mcp_test_{}.sock", std::process::id()));
        let _ = std::fs::remove_file(&sock_path);
        std::fs::write(&bin_path, &elf).expect("write mcp binary");
        std::fs::set_permissions(&bin_path, std::fs::Permissions::from_mode(0o755))
            .expect("chmod +x");

        let mut child = Command::new(&bin_path)
            .env("KRES_UNIX_SOCK", &sock_path)
            .env("KRES_MAX_REQUESTS", "6")
            .spawn()
            .expect("spawn kres_http_mcp");

        let deadline = Instant::now() + Duration::from_secs(5);
        while !sock_path.exists() {
            assert!(
                Instant::now() < deadline,
                "timed out waiting for unix socket {}",
                sock_path.display()
            );
            std::thread::sleep(Duration::from_millis(10));
        }

        let send_http = |req: &str| -> String {
            let mut stream = UnixStream::connect(&sock_path).expect("connect to kres-mcp");
            stream
                .set_read_timeout(Some(Duration::from_secs(3)))
                .expect("set_read_timeout");
            stream.write_all(req.as_bytes()).expect("write HTTP request");
            let mut resp = String::new();
            stream.read_to_string(&mut resp).expect("read HTTP response");
            resp
        };

        // 1. GET /health
        let r1 = send_http("GET /health HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r1.starts_with("HTTP/1.1 200 OK\r\n"), "r1={r1}");
        assert!(r1.contains("\"status\":\"ok\""), "r1={r1}");
        assert!(r1.contains("\"engine\":\"kres\""), "r1={r1}");

        // 2. GET /
        let r2 = send_http("GET / HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r2.starts_with("HTTP/1.1 200 OK\r\n"), "r2={r2}");
        assert!(r2.contains("text/html"), "r2={r2}");
        assert!(r2.contains("#E11D3E"), "r2={r2}");

        // 3. POST /mcp (initialize)
        let init_body = r#"{"jsonrpc":"2.0","id":7,"method":"initialize","params":{}}"#;
        let r3 = send_http(&format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            init_body.len(),
            init_body
        ));
        assert!(r3.starts_with("HTTP/1.1 200 OK\r\n"), "r3={r3}");
        assert!(r3.contains("\"id\":7"), "r3={r3}");
        assert!(r3.contains("\"protocolVersion\":\"2024-11-05\""), "r3={r3}");
        assert!(r3.contains("kres-mcp"), "r3={r3}");

        // 4. POST /mcp (tools/list)
        let list_body = r#"{"jsonrpc":"2.0","id":8,"method":"tools/list"}"#;
        let r4 = send_http(&format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            list_body.len(),
            list_body
        ));
        assert!(r4.starts_with("HTTP/1.1 200 OK\r\n"), "r4={r4}");
        assert!(r4.contains("kres_stats"), "r4={r4}");
        assert!(r4.contains("kres_rand"), "r4={r4}");
        assert!(r4.contains("kres_hash"), "r4={r4}");

        // 5. POST /mcp (tools/call kres_rand)
        let rand_body = r#"{"jsonrpc":"2.0","id":9,"method":"tools/call","params":{"name":"kres_rand","arguments":{}}}"#;
        let r5 = send_http(&format!(
            "POST /mcp HTTP/1.1\r\nHost: localhost\r\nContent-Type: application/json\r\nContent-Length: {}\r\n\r\n{}",
            rand_body.len(),
            rand_body
        ));
        assert!(r5.starts_with("HTTP/1.1 200 OK\r\n"), "r5={r5}");
        assert!(r5.contains("\"id\":9"), "r5={r5}");
        let text_marker = "\"text\":\"";
        let start = r5.find(text_marker).expect("kres_rand text field") + text_marker.len();
        let end = start + r5[start..].find('"').expect("closing quote");
        let num_str = &r5[start..end];
        let parsed: u64 = num_str.parse().expect("numeric CSPRNG value");
        assert!(parsed > 0, "expected non-zero CSPRNG u64, got {parsed}");

        // 6. GET /nope
        let r6 = send_http("GET /nope HTTP/1.1\r\nHost: localhost\r\n\r\n");
        assert!(r6.starts_with("HTTP/1.1 404 Not Found\r\n"), "r6={r6}");
        assert!(r6.contains("\"error\":\"not_found\""), "r6={r6}");

        let status = child.wait().expect("wait for kres_http_mcp exit");
        let _ = std::fs::remove_file(&sock_path);
        let _ = std::fs::remove_file(&bin_path);
        assert_eq!(status.code(), Some(0), "expected clean exit 0, got {status:?}");
    }
}
