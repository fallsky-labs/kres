#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    let mut json_mode = false;
    let mut manifest_mode = false;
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
            eprintln!("Usage: kresc --manifest <input.kres>");
            process::exit(2);
        }
        let in_path = positional[0];
        let src = fs::read_to_string(in_path).unwrap_or_else(|e| {
            eprintln!("failed to read `{in_path}`: {e}");
            process::exit(1);
        });
        match kres_lang::build_manifest(&src) {
            Ok(m) => {
                println!("{}", kres_lang::manifest_to_json(&m));
            }
            Err(e) => {
                if json_mode {
                    println!("{}", kres_lang::format_compile_error_json(&e));
                } else {
                    eprintln!("compile error: {e:?}");
                }
                process::exit(1);
            }
        }
        return;
    }

    if positional.len() != 2 {
        eprintln!("Usage: kresc [--json] [--target x64|rust] <input.kres> <output>");
        eprintln!("       kresc --manifest <input.kres>");
        process::exit(2);
    }
    let in_path = positional[0];
    let out_path = positional[1];

    let src = fs::read_to_string(in_path).unwrap_or_else(|e| {
        eprintln!("failed to read `{in_path}`: {e}");
        process::exit(1);
    });

    match target {
        "x64" => {
            let ir = match kres_lang::compile_to_ir(&src) {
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
        "rust" => {
            let ir = match kres_lang::compile_to_ir(&src) {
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
            eprintln!("unknown target `{other}`; expected `x64` or `rust`");
            process::exit(2);
        }
    }
}
