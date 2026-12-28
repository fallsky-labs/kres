use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::process::Command;

fn run_tests_cli(in_path: &str) {
    let path = Path::new(in_path);
    let prog = match crate::parse_file_with_imports(path) {
        Ok(p) => p,
        Err(e) => {
            eprintln!("compile error: {e:?}");
            process::exit(1);
        }
    };
    if prog.tests.is_empty() {
        println!("0 tests found in {in_path}");
        return;
    }

    let mut passed = 0usize;
    let mut failed = 0usize;
    for (idx, test) in prog.tests.iter().enumerate() {
        let ir = match crate::checker::check_test_def(&prog, test) {
            Ok(ir) => ir,
            Err(e) => {
                println!("FAIL {} (compile error: {e:?})", test.name);
                failed += 1;
                continue;
            }
        };
        let artifact = match crate::emit_x64::emit_elf64(&ir) {
            Ok(a) => a,
            Err(e) => {
                println!("FAIL {} (emit error: {e:?})", test.name);
                failed += 1;
                continue;
            }
        };
        let tmp_bin = env::temp_dir().join(format!("kresc_test_{}_{}", process::id(), idx));
        if let Err(e) = fs::write(&tmp_bin, &artifact.elf) {
            eprintln!("failed to write temp test binary: {e}");
            process::exit(1);
        }
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&tmp_bin, fs::Permissions::from_mode(0o755));
        }
        let out = {
            let mut attempt = 0;
            loop {
                match Command::new(&tmp_bin).output() {
                    Ok(o) => break o,
                    Err(e) if e.kind() == std::io::ErrorKind::ExecutableFileBusy && attempt < 10 => {
                        attempt += 1;
                        std::thread::sleep(std::time::Duration::from_millis(5));
                    }
                    Err(e) => {
                        let _ = fs::remove_file(&tmp_bin);
                        eprintln!("failed to execute test `{}`: {e}", test.name);
                        process::exit(1);
                    }
                }
            }
        };
        let _ = fs::remove_file(&tmp_bin);
        if out.status.success() {
            println!("PASS {}", test.name);
            passed += 1;
        } else {
            let code = out.status.code().unwrap_or(-1);
            let stderr = String::from_utf8_lossy(&out.stderr);
            println!("FAIL {} (exit {code})", test.name);
            if !stderr.is_empty() {
                eprint!("{stderr}");
            }
            failed += 1;
        }
    }

    println!("{passed} passed, {failed} failed");
    if failed > 0 {
        process::exit(1);
    }
}

fn run_fmt_cli(args: &[String]) {
    let mut check_only = false;
    let mut files = Vec::new();
    for a in &args[2..] {
        if a == "--check" {
            check_only = true;
        } else {
            files.push(a.as_str());
        }
    }
    if files.is_empty() {
        eprintln!("Usage: kresc fmt [--check] <file.kres>...");
        process::exit(2);
    }
    let mut needs_fmt = false;
    for f in files {
        let src = fs::read_to_string(f).unwrap_or_else(|e| {
            eprintln!("failed to read `{f}`: {e}");
            process::exit(1);
        });
        let formatted = crate::format_kres(&src);
        if src != formatted {
            if check_only {
                eprintln!("needs formatting: {f}");
                needs_fmt = true;
            } else {
                fs::write(f, formatted).unwrap_or_else(|e| {
                    eprintln!("failed to write `{f}`: {e}");
                    process::exit(1);
                });
            }
        }
    }
    if check_only && needs_fmt {
        process::exit(1);
    }
}

fn run_pkg_cli(args: &[String]) {
    if args.len() < 3 {
        eprintln!("Usage: kresc pkg init <name>");
        eprintln!("       kresc pkg add <name> --path <dir>");
        eprintln!("       kresc pkg add <name> --git <url> [--rev <rev>]");
        eprintln!("       kresc pkg lock [--verify]");
        eprintln!("       kresc pkg list");
        process::exit(2);
    }
    let cwd = env::current_dir().unwrap_or_else(|e| {
        eprintln!("failed to get cwd: {e}");
        process::exit(1);
    });
    match args[2].as_str() {
        "init" => {
            if args.len() != 4 {
                eprintln!("Usage: kresc pkg init <name>");
                process::exit(2);
            }
            if let Err(e) = crate::pkg::init_package(&cwd, &args[3]) {
                eprintln!("pkg error: {e}");
                process::exit(1);
            }
            println!(
                "initialized `{}` ({} + {})",
                args[3],
                crate::pkg::MANIFEST_FILE,
                crate::pkg::DEFAULT_ENTRY
            );
        }
        "add" => {
            if args.len() < 6 {
                eprintln!("Usage: kresc pkg add <name> --path <dir>");
                eprintln!("       kresc pkg add <name> --git <url> [--rev <rev>]");
                process::exit(2);
            }
            let dep_name = args[3].as_str();
            let mut dep_path: Option<&str> = None;
            let mut git_url: Option<&str> = None;
            let mut git_rev: Option<&str> = None;
            let mut i = 4usize;
            while i < args.len() {
                match args[i].as_str() {
                    "--path" if i + 1 < args.len() => {
                        dep_path = Some(args[i + 1].as_str());
                        i += 2;
                    }
                    "--git" if i + 1 < args.len() => {
                        git_url = Some(args[i + 1].as_str());
                        i += 2;
                    }
                    "--rev" if i + 1 < args.len() => {
                        git_rev = Some(args[i + 1].as_str());
                        i += 2;
                    }
                    other => {
                        eprintln!("unknown or incomplete flag `{other}`");
                        process::exit(2);
                    }
                }
            }
            let res = match (dep_path, git_url) {
                (Some(p), None) => crate::pkg::add_path_dependency(&cwd, dep_name, p),
                (None, Some(u)) => crate::pkg::add_git_dependency(&cwd, dep_name, u, git_rev),
                _ => {
                    eprintln!("specify exactly one of --path <dir> or --git <url>");
                    process::exit(2);
                }
            };
            match res {
                Ok(entry) => println!("added `{}` [sha256:{}]", entry.name, entry.sha256),
                Err(e) => {
                    eprintln!("pkg error: {e}");
                    process::exit(1);
                }
            }
        }
        "lock" => {
            let verify_only = args.len() == 4 && args[3] == "--verify";
            if args.len() > 4 || (args.len() == 4 && !verify_only) {
                eprintln!("Usage: kresc pkg lock [--verify]");
                process::exit(2);
            }
            let res = if verify_only {
                crate::pkg::verify_lock(&cwd)
            } else {
                crate::pkg::generate_lock(&cwd)
            };
            match res {
                Ok(lock) => {
                    let verb = if verify_only { "verified" } else { "locked" };
                    println!("{verb} {} package(s)", lock.packages.len());
                }
                Err(e) => {
                    eprintln!("pkg error: {e}");
                    process::exit(1);
                }
            }
        }
        "list" => match crate::pkg::format_dependency_list(&cwd) {
            Ok(out) => print!("{out}"),
            Err(e) => {
                eprintln!("pkg error: {e}");
                process::exit(1);
            }
        },
        other => {
            eprintln!("unknown pkg subcommand `{other}`");
            process::exit(2);
        }
    }
}

pub fn run() {
    let args: Vec<String> = env::args().collect();
    if args.len() >= 2 && args[1] == "test" {
        if args.len() != 3 {
            eprintln!("Usage: kresc test <file.kres>");
            process::exit(2);
        }
        run_tests_cli(&args[2]);
        return;
    }
    if args.len() >= 2 && args[1] == "fmt" {
        run_fmt_cli(&args);
        return;
    }
    if args.len() >= 2 && args[1] == "pkg" {
        run_pkg_cli(&args);
        return;
    }
    if args.len() >= 2 && args[1] == "lsp" {
        if let Err(e) = crate::lsp::LspServer::run_stdio() {
            eprintln!("lsp error: {e}");
            process::exit(1);
        }
        return;
    }

    let mut json_mode = false;
    let mut manifest_mode = false;
    let mut emit_vc_mode = false;
    let mut emit_vc_out: Option<&str> = None;
    let mut verify_mode = false;
    let mut proof_path: Option<&str> = None;
    let mut arena_mb_override: Option<u64> = None;
    let mut target = "x64";
    let mut positional: Vec<&str> = Vec::new();

    let mut i = 1usize;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => {
                json_mode = true;
                i += 1;
            }
            "--manifest" => {
                manifest_mode = true;
                i += 1;
            }
            "--emit-vc" => {
                emit_vc_mode = true;
                if i + 1 < args.len()
                    && (args[i + 1] == "-"
                        || (!args[i + 1].starts_with('-') && !args[i + 1].ends_with(".kres")))
                {
                    emit_vc_out = Some(args[i + 1].as_str());
                    i += 2;
                } else {
                    i += 1;
                }
            }
            "--verify" => {
                verify_mode = true;
                i += 1;
            }
            "--proof" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --proof");
                    process::exit(2);
                }
                proof_path = Some(args[i + 1].as_str());
                verify_mode = true;
                i += 2;
            }
            "--arena-mb" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --arena-mb");
                    process::exit(2);
                }
                let mb: u64 = args[i + 1].parse().unwrap_or_else(|_| {
                    eprintln!("invalid integer for --arena-mb: {}", args[i + 1]);
                    process::exit(2);
                });
                let bytes = mb.checked_mul(1024 * 1024).unwrap_or_else(|| {
                    eprintln!("--arena-mb overflows u64: {mb}");
                    process::exit(2);
                });
                if let Err(msg) = crate::emit_x64::validate_arena_size(bytes) {
                    eprintln!("invalid --arena-mb {mb}: {msg}");
                    process::exit(2);
                }
                arena_mb_override = Some(bytes);
                i += 2;
            }
            "--target" => {
                if i + 1 >= args.len() {
                    eprintln!("missing value for --target");
                    process::exit(2);
                }
                target = args[i + 1].as_str();
                i += 2;
            }
            s => {
                positional.push(s);
                i += 1;
            }
        }
    }

    // Reject conflicting proof/output CLI flags with exit code 2.
    if emit_vc_mode && verify_mode {
        eprintln!("conflicting flags: --emit-vc cannot be combined with --verify or --proof");
        process::exit(2);
    }
    if emit_vc_mode && manifest_mode {
        eprintln!("conflicting flags: --emit-vc cannot be combined with --manifest");
        process::exit(2);
    }
    if emit_vc_mode && emit_vc_out == Some("-") && json_mode {
        eprintln!("conflicting flags: --emit-vc - cannot be combined with --json");
        process::exit(2);
    }

    let handle_compile_err = |e: &crate::ast::CompileError| -> ! {
        if json_mode {
            println!("{}", crate::format_compile_error_json(e));
        } else {
            eprintln!("compile error: {e:?}");
        }
        process::exit(1);
    };

    let run_proof_step =
        |in_path: &str,
         prog: &crate::ast::Program,
         fn_rings: &[u8]|
         -> crate::proof_gate::ProofSummary {
            let contracts = match crate::vcgen::collect_contracted_fns(prog, fn_rings) {
                Ok(c) => c,
                Err(e) => handle_compile_err(&e),
            };
            if !verify_mode {
                return crate::proof_gate::ProofSummary::unverified_for(&contracts);
            }
            if contracts.is_empty() {
                return crate::proof_gate::ProofSummary {
                    proof_mode: crate::proof_gate::ProofMode::Verified,
                    unverified_contracts: 0,
                    verified_no_trap: Default::default(),
                    verified_assoc: Default::default(),
                    verified_fns: Vec::new(),
                    verify_us: 0,
                };
            }
            let explicit = proof_path.map(Path::new);
            match crate::proof_gate::run_proof_gate(
                Path::new(in_path),
                explicit,
                &contracts,
                crate::proof_gate::ProofGateLimits::default(),
            ) {
                Ok(summary) => summary,
                Err(err) => {
                    if json_mode {
                        println!("{}", crate::proof_gate::format_proof_gate_error_json(&err));
                    } else {
                        eprintln!("proof error [{}]: {err}", err.invariant());
                    }
                    process::exit(1);
                }
            }
        };

    if emit_vc_mode {
        let (in_path, out_spec): (&str, String) = match (positional.as_slice(), emit_vc_out) {
            ([in_p], Some(out_p)) => (*in_p, out_p.to_string()),
            ([in_p], None) => {
                let p = Path::new(in_p).with_extension("kvc");
                (*in_p, p.to_string_lossy().into_owned())
            }
            ([in_p, out_p], None) => (*in_p, (*out_p).to_string()),
            _ => {
                eprintln!("Usage: kresc --emit-vc [output.kvc|-] [--json] <input.kres>");
                process::exit(2);
            }
        };
        let prog = match crate::parse_file_with_imports(Path::new(in_path)) {
            Ok(p) => p,
            Err(e) => handle_compile_err(&e),
        };
        let _ir = match crate::checker::check_and_lower(&prog) {
            Ok(ir) => ir,
            Err(e) => handle_compile_err(&e),
        };
        let fn_rings = crate::checker::infer_fn_rings(&prog);
        let contracts = match crate::vcgen::collect_contracted_fns(&prog, &fn_rings) {
            Ok(c) => c,
            Err(e) => handle_compile_err(&e),
        };
        let kvc = crate::proof_codec::KvcFile {
            functions: contracts.into_iter().map(|c| c.bundle).collect(),
        };
        let bytes = match crate::proof_codec::encode_kvc(&kvc) {
            Ok(b) => b,
            Err(e) => {
                eprintln!("vc encode error: {e}");
                process::exit(1);
            }
        };
        if out_spec == "-" {
            use std::io::Write as _;
            let stdout = std::io::stdout();
            let mut lock = stdout.lock();
            if let Err(e) = lock.write_all(&bytes) {
                eprintln!("failed to write .kvc to stdout: {e}");
                process::exit(1);
            }
            return;
        }
        fs::write(&out_spec, &bytes).unwrap_or_else(|e| {
            eprintln!("failed to write `{out_spec}`: {e}");
            process::exit(1);
        });
        if json_mode {
            let mut fns_json = String::from("[");
            for (idx, b) in kvc.functions.iter().enumerate() {
                if idx > 0 {
                    fns_json.push_str(", ");
                }
                fns_json.push_str(&format!(
                    "{{\"name\": \"{}\", \"vc_hash\": \"{}\", \"obligations\": {}}}",
                    crate::manifest::json_escape(&b.name),
                    crate::proof_codec::hex_hash(&b.vc_hash),
                    b.obligations.len(),
                ));
            }
            fns_json.push(']');
            println!(
                "{{\"ok\": true, \"output\": \"{}\", \"bytes\": {}, \"functions\": {}}}",
                crate::manifest::json_escape(&out_spec),
                bytes.len(),
                fns_json
            );
        } else {
            eprintln!(
                "emitted {} bytes ({} contracted fn(s)) -> {out_spec}",
                bytes.len(),
                kvc.functions.len()
            );
        }
        return;
    }

    if manifest_mode {
        if positional.len() != 1 {
            eprintln!(
                "Usage: kresc --manifest [--verify] [--proof <file.kproof>] [--arena-mb <N>] <input.kres>"
            );
            process::exit(2);
        }
        let in_path = positional[0];
        let prog = match crate::parse_file_with_imports(Path::new(in_path)) {
            Ok(p) => p,
            Err(e) => handle_compile_err(&e),
        };
        let mut ir = match crate::checker::check_and_lower(&prog) {
            Ok(ir) => ir,
            Err(e) => handle_compile_err(&e),
        };
        if let Some(sz) = arena_mb_override {
            ir.arena_size = sz;
        }
        let fn_rings = crate::checker::infer_fn_rings(&prog);
        let proof_summary = run_proof_step(in_path, &prog, &fn_rings);
        let m = crate::manifest_from_ir(&ir);
        println!(
            "{}",
            crate::manifest::manifest_to_json_with_proof(&m, &proof_summary)
        );
        return;
    }

    if positional.len() != 2 {
        eprintln!(
            "Usage: kresc [--json] [--verify] [--proof <file.kproof>] [--arena-mb <N>] [--target x64|arm64|win64|macos-arm64|rust|wgsl] <input.kres> <output>"
        );
        eprintln!("       kresc --emit-vc [output.kvc|-] [--json] <input.kres>");
        eprintln!("       kresc --manifest [--verify] [--proof <file.kproof>] [--arena-mb <N>] <input.kres>");
        eprintln!("       kresc test <input.kres>");
        eprintln!("       kresc fmt [--check] <input.kres>...");
        eprintln!("       kresc pkg <init|add|lock|list> ...");
        eprintln!("       kresc lsp");
        process::exit(2);
    }
    let in_path = positional[0];
    let out_path = positional[1];

    let prog = match crate::parse_file_with_imports(Path::new(in_path)) {
        Ok(p) => p,
        Err(e) => handle_compile_err(&e),
    };
    let fn_rings = crate::checker::infer_fn_rings(&prog);

    if target == "wgsl" {
        let proof_summary = run_proof_step(in_path, &prog, &fn_rings);
        let (op, kernel) = match crate::vcgen::extract_first_wgsl_dispatch(&prog, &fn_rings) {
            Ok(v) => v,
            Err(e) => handle_compile_err(&e),
        };
        let verified_no_trap = proof_summary.is_no_trap_verified(&kernel.name);
        let verified_assoc = proof_summary.is_assoc_verified(&kernel.name);
        let spec = crate::codegen_wgsl::ParDispatchSpec {
            op,
            kernel: &kernel,
            kernel_fuel_bound: 1,
            verified_no_trap,
            verified_assoc,
        };
        let wgsl_out = match crate::codegen_wgsl::emit_wgsl(&spec) {
            Ok(w) => w,
            Err(e) => {
                if json_mode {
                    println!(
                        "{{\"ok\": false, \"errors\": [{{\"line\": {}, \"invariant\": \"I-9\", \"kind\": \"WgslEmitError\", \"message\": \"{}\"}}]}}",
                        kernel.decl_line,
                        crate::manifest::json_escape(&e.to_string()),
                    );
                } else {
                    eprintln!("wgsl error: {e}");
                }
                process::exit(1);
            }
        };
        let manifest_path = format!("{out_path}.json");
        fs::write(out_path, &wgsl_out.wgsl).unwrap_or_else(|e| {
            eprintln!("failed to write `{out_path}`: {e}");
            process::exit(1);
        });
        fs::write(&manifest_path, &wgsl_out.manifest_json).unwrap_or_else(|e| {
            eprintln!("failed to write `{manifest_path}`: {e}");
            process::exit(1);
        });
        if json_mode {
            println!(
                "{{\"ok\": true, \"output\": \"{}\", \"manifest_path\": \"{}\", \"bytes\": {}, \"proof_mode\": \"{}\"}}",
                crate::manifest::json_escape(out_path),
                crate::manifest::json_escape(&manifest_path),
                wgsl_out.wgsl.len(),
                proof_summary.proof_mode.as_str(),
            );
        } else {
            eprintln!(
                "emitted {} bytes (wgsl) -> {out_path} (+ {manifest_path})",
                wgsl_out.wgsl.len()
            );
        }
        return;
    }

    let mut ir = match crate::checker::check_and_lower(&prog) {
        Ok(ir) => ir,
        Err(e) => handle_compile_err(&e),
    };
    if let Some(sz) = arena_mb_override {
        ir.arena_size = sz;
    }
    let proof_summary = run_proof_step(in_path, &prog, &fn_rings);
    let manifest = crate::manifest_from_ir(&ir);

    match target {
        "x64" => {
            let artifact = match crate::emit_x64::emit_elf64(&ir) {
                Ok(a) => a,
                Err(e) => handle_compile_err(&e),
            };
            fs::write(out_path, &artifact.elf).unwrap_or_else(|e| {
                eprintln!("failed to write `{out_path}`: {e}");
                process::exit(1);
            });
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(out_path, fs::Permissions::from_mode(0o755)).unwrap_or_else(
                    |e| {
                        eprintln!("failed to chmod `{out_path}`: {e}");
                        process::exit(1);
                    },
                );
            }
            if json_mode {
                if verify_mode {
                    println!(
                        "{}",
                        crate::proof_gate::format_verify_build_json(
                            Path::new(out_path),
                            &proof_summary
                        )
                    );
                } else {
                    println!(
                        "{}",
                        crate::manifest::format_compile_ok_json_with_proof(
                            out_path,
                            artifact.elf.len(),
                            &manifest,
                            &proof_summary,
                        )
                    );
                }
            } else {
                eprintln!(
                    "emitted {} bytes -> {out_path} (fns: {}, max_call_depth: {}, max_stack: {} bytes)",
                    artifact.elf.len(),
                    artifact.stats.fn_count,
                    artifact.stats.max_call_depth,
                    artifact.stats.max_stack_bytes,
                );
            }
        }
        "arm64" => {
            let artifact = match crate::emit_arm64::emit_arm64_elf64(&ir) {
                Ok(a) => a,
                Err(e) => handle_compile_err(&e),
            };
            fs::write(out_path, &artifact.elf).unwrap_or_else(|e| {
                eprintln!("failed to write `{out_path}`: {e}");
                process::exit(1);
            });
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(out_path, fs::Permissions::from_mode(0o755)).unwrap_or_else(
                    |e| {
                        eprintln!("failed to chmod `{out_path}`: {e}");
                        process::exit(1);
                    },
                );
            }
            if json_mode {
                if verify_mode {
                    println!(
                        "{}",
                        crate::proof_gate::format_verify_build_json(
                            Path::new(out_path),
                            &proof_summary
                        )
                    );
                } else {
                    println!(
                        "{}",
                        crate::manifest::format_compile_ok_json_with_proof(
                            out_path,
                            artifact.elf.len(),
                            &manifest,
                            &proof_summary,
                        )
                    );
                }
            } else {
                eprintln!(
                    "emitted {} bytes (arm64) -> {out_path} (fns: {}, max_call_depth: {}, max_stack: {} bytes)",
                    artifact.elf.len(),
                    artifact.stats.fn_count,
                    artifact.stats.max_call_depth,
                    artifact.stats.max_stack_bytes,
                );
            }
        }
        "win64" => {
            let pe = match crate::emit_win64::emit_win64(&ir) {
                Ok(b) => b,
                Err(e) => handle_compile_err(&e),
            };
            fs::write(out_path, &pe).unwrap_or_else(|e| {
                eprintln!("failed to write `{out_path}`: {e}");
                process::exit(1);
            });
            if json_mode {
                if verify_mode {
                    println!(
                        "{}",
                        crate::proof_gate::format_verify_build_json(
                            Path::new(out_path),
                            &proof_summary
                        )
                    );
                } else {
                    println!(
                        "{}",
                        crate::manifest::format_compile_ok_json_with_proof(
                            out_path,
                            pe.len(),
                            &manifest,
                            &proof_summary,
                        )
                    );
                }
            } else {
                eprintln!(
                    "emitted {} bytes (win64 PE32+) -> {out_path} (fns: {}, max_call_depth: {}, max_stack: {} bytes)",
                    pe.len(),
                    ir.stats.fn_count,
                    ir.stats.max_call_depth,
                    ir.stats.max_stack_bytes,
                );
            }
        }
        "macos-arm64" => {
            let macho = match crate::emit_macos_arm64::emit_macos_arm64(&ir) {
                Ok(b) => b,
                Err(e) => handle_compile_err(&e),
            };
            fs::write(out_path, &macho).unwrap_or_else(|e| {
                eprintln!("failed to write `{out_path}`: {e}");
                process::exit(1);
            });
            #[cfg(unix)]
            {
                use std::os::unix::fs::PermissionsExt;
                fs::set_permissions(out_path, fs::Permissions::from_mode(0o755)).unwrap_or_else(
                    |e| {
                        eprintln!("failed to chmod `{out_path}`: {e}");
                        process::exit(1);
                    },
                );
            }
            if json_mode {
                if verify_mode {
                    println!(
                        "{}",
                        crate::proof_gate::format_verify_build_json(
                            Path::new(out_path),
                            &proof_summary
                        )
                    );
                } else {
                    println!(
                        "{}",
                        crate::manifest::format_compile_ok_json_with_proof(
                            out_path,
                            macho.len(),
                            &manifest,
                            &proof_summary,
                        )
                    );
                }
            } else {
                eprintln!(
                    "emitted {} bytes (macos-arm64 Mach-O) -> {out_path} (fns: {}, max_call_depth: {}, max_stack: {} bytes)",
                    macho.len(),
                    ir.stats.fn_count,
                    ir.stats.max_call_depth,
                    ir.stats.max_stack_bytes,
                );
            }
        }
        "rust" => {
            let rs = match crate::emit_rust::emit_rust_with_runtime("kres_entry", &ir) {
                Ok(rs) => rs,
                Err(e) => handle_compile_err(&e),
            };
            let byte_len = rs.len();
            fs::write(out_path, rs).unwrap_or_else(|e| {
                eprintln!("failed to write `{out_path}`: {e}");
                process::exit(1);
            });
            if json_mode {
                if verify_mode {
                    println!(
                        "{}",
                        crate::proof_gate::format_verify_build_json(
                            Path::new(out_path),
                            &proof_summary
                        )
                    );
                } else {
                    println!(
                        "{}",
                        crate::manifest::format_compile_ok_json_with_proof(
                            out_path,
                            byte_len,
                            &manifest,
                            &proof_summary,
                        )
                    );
                }
            } else {
                eprintln!("emitted Rust source -> {out_path}");
            }
        }
        other => {
            eprintln!("unknown target `{other}`; expected `x64`, `arm64`, `win64`, `macos-arm64`, `rust`, or `wgsl`");
            process::exit(2);
        }
    }
}
