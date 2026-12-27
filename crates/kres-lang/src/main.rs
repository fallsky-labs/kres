#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::path::Path;
use std::process;
use std::process::Command;

fn run_tests_cli(in_path: &str) {
    let path = Path::new(in_path);
    let prog = match kres_lang::parse_file_with_imports(path) {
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
        let ir = match kres_lang::checker::check_test_def(&prog, test) {
            Ok(ir) => ir,
            Err(e) => {
                println!("FAIL {} (compile error: {e:?})", test.name);
                failed += 1;
                continue;
            }
        };
        let artifact = match kres_lang::emit_x64::emit_elf64(&ir) {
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
        let formatted = kres_lang::format_kres(&src);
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
            if let Err(e) = kres_lang::pkg::init_package(&cwd, &args[3]) {
                eprintln!("pkg error: {e}");
                process::exit(1);
            }
            println!(
                "initialized `{}` ({} + {})",
                args[3],
                kres_lang::pkg::MANIFEST_FILE,
                kres_lang::pkg::DEFAULT_ENTRY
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
                (Some(p), None) => kres_lang::pkg::add_path_dependency(&cwd, dep_name, p),
                (None, Some(u)) => kres_lang::pkg::add_git_dependency(&cwd, dep_name, u, git_rev),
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
                kres_lang::pkg::verify_lock(&cwd)
            } else {
                kres_lang::pkg::generate_lock(&cwd)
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
        "list" => match kres_lang::pkg::format_dependency_list(&cwd) {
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

fn main() {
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
        if let Err(e) = kres_lang::lsp::LspServer::run_stdio() {
            eprintln!("lsp error: {e}");
            process::exit(1);
        }
        return;
    }

    let mut json_mode = false;
    let mut manifest_mode = false;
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
                if let Err(msg) = kres_lang::emit_x64::validate_arena_size(bytes) {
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

    if manifest_mode {
        if positional.len() != 1 {
            eprintln!("Usage: kresc --manifest [--arena-mb <N>] <input.kres>");
            process::exit(2);
        }
        let in_path = positional[0];
        let mut ir = match kres_lang::compile_file_to_ir(Path::new(in_path)) {
            Ok(ir) => ir,
            Err(e) => {
                if json_mode {
                    println!("{}", kres_lang::format_compile_error_json(&e));
                } else {
                    eprintln!("compile error: {e:?}");
                }
                process::exit(1);
            }
        };
        if let Some(sz) = arena_mb_override {
            ir.arena_size = sz;
        }
        let m = kres_lang::manifest_from_ir(&ir);
        println!("{}", kres_lang::manifest_to_json(&m));
        return;
    }

    if positional.len() != 2 {
        eprintln!(
            "Usage: kresc [--json] [--arena-mb <N>] [--target x64|arm64|win64|macos-arm64|rust] <input.kres> <output>"
        );
        eprintln!("       kresc --manifest [--arena-mb <N>] <input.kres>");
        eprintln!("       kresc test <input.kres>");
        eprintln!("       kresc fmt [--check] <input.kres>...");
        eprintln!("       kresc pkg <init|add|lock|list> ...");
        eprintln!("       kresc lsp");
        process::exit(2);
    }
    let in_path = positional[0];
    let out_path = positional[1];

    match target {
        "x64" => {
            let mut ir = match kres_lang::compile_file_to_ir(Path::new(in_path)) {
                Ok(ir) => ir,
                Err(e) => {
                    if json_mode {
                        println!("{}", kres_lang::format_compile_error_json(&e));
                    } else {
                        eprintln!("compile error: {e:?}");
                    }
                    process::exit(1);
                }
            };
            if let Some(sz) = arena_mb_override {
                ir.arena_size = sz;
            }
            let manifest = kres_lang::manifest_from_ir(&ir);
            let artifact = match kres_lang::emit_x64::emit_elf64(&ir) {
                Ok(a) => a,
                Err(e) => {
                    if json_mode {
                        println!("{}", kres_lang::format_compile_error_json(&e));
                    } else {
                        eprintln!("compile error: {e:?}");
                    }
                    process::exit(1);
                }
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
                println!(
                    "{}",
                    kres_lang::format_compile_ok_json(out_path, artifact.elf.len(), &manifest)
                );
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
            let mut ir = match kres_lang::compile_file_to_ir(Path::new(in_path)) {
                Ok(ir) => ir,
                Err(e) => {
                    if json_mode {
                        println!("{}", kres_lang::format_compile_error_json(&e));
                    } else {
                        eprintln!("compile error: {e:?}");
                    }
                    process::exit(1);
                }
            };
            if let Some(sz) = arena_mb_override {
                ir.arena_size = sz;
            }
            let manifest = kres_lang::manifest_from_ir(&ir);
            let artifact = match kres_lang::emit_arm64::emit_arm64_elf64(&ir) {
                Ok(a) => a,
                Err(e) => {
                    if json_mode {
                        println!("{}", kres_lang::format_compile_error_json(&e));
                    } else {
                        eprintln!("compile error: {e:?}");
                    }
                    process::exit(1);
                }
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
                println!(
                    "{}",
                    kres_lang::format_compile_ok_json(out_path, artifact.elf.len(), &manifest)
                );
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
            let mut ir = match kres_lang::compile_file_to_ir(Path::new(in_path)) {
                Ok(ir) => ir,
                Err(e) => {
                    if json_mode {
                        println!("{}", kres_lang::format_compile_error_json(&e));
                    } else {
                        eprintln!("compile error: {e:?}");
                    }
                    process::exit(1);
                }
            };
            if let Some(sz) = arena_mb_override {
                ir.arena_size = sz;
            }
            let manifest = kres_lang::manifest_from_ir(&ir);
            let pe = match kres_lang::emit_win64::emit_win64(&ir) {
                Ok(b) => b,
                Err(e) => {
                    if json_mode {
                        println!("{}", kres_lang::format_compile_error_json(&e));
                    } else {
                        eprintln!("compile error: {e:?}");
                    }
                    process::exit(1);
                }
            };
            fs::write(out_path, &pe).unwrap_or_else(|e| {
                eprintln!("failed to write `{out_path}`: {e}");
                process::exit(1);
            });
            if json_mode {
                println!(
                    "{}",
                    kres_lang::format_compile_ok_json(out_path, pe.len(), &manifest)
                );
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
            let mut ir = match kres_lang::compile_file_to_ir(Path::new(in_path)) {
                Ok(ir) => ir,
                Err(e) => {
                    if json_mode {
                        println!("{}", kres_lang::format_compile_error_json(&e));
                    } else {
                        eprintln!("compile error: {e:?}");
                    }
                    process::exit(1);
                }
            };
            if let Some(sz) = arena_mb_override {
                ir.arena_size = sz;
            }
            let manifest = kres_lang::manifest_from_ir(&ir);
            let macho = match kres_lang::emit_macos_arm64::emit_macos_arm64(&ir) {
                Ok(b) => b,
                Err(e) => {
                    if json_mode {
                        println!("{}", kres_lang::format_compile_error_json(&e));
                    } else {
                        eprintln!("compile error: {e:?}");
                    }
                    process::exit(1);
                }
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
                println!(
                    "{}",
                    kres_lang::format_compile_ok_json(out_path, macho.len(), &manifest)
                );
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
            let ir = match kres_lang::compile_file_to_ir(Path::new(in_path)) {
                Ok(ir) => ir,
                Err(e) => {
                    if json_mode {
                        println!("{}", kres_lang::format_compile_error_json(&e));
                    } else {
                        eprintln!("compile error: {e:?}");
                    }
                    process::exit(1);
                }
            };
            let manifest = kres_lang::manifest_from_ir(&ir);
            let rs = match kres_lang::emit_rust::emit_rust_with_runtime("kres_entry", &ir) {
                Ok(rs) => rs,
                Err(e) => {
                    if json_mode {
                        println!("{}", kres_lang::format_compile_error_json(&e));
                    } else {
                        eprintln!("compile error: {e:?}");
                    }
                    process::exit(1);
                }
            };
            let byte_len = rs.len();
            fs::write(out_path, rs).unwrap_or_else(|e| {
                eprintln!("failed to write `{out_path}`: {e}");
                process::exit(1);
            });
            if json_mode {
                println!(
                    "{}",
                    kres_lang::format_compile_ok_json(out_path, byte_len, &manifest)
                );
            } else {
                eprintln!("emitted Rust source -> {out_path}");
            }
        }
        other => {
            eprintln!("unknown target `{other}`; expected `x64`, `arm64`, `win64`, `macos-arm64`, or `rust`");
            process::exit(2);
        }
    }
}
