#![forbid(unsafe_code)]

use std::env;
use std::fs;
use std::process;

fn main() {
    let args: Vec<String> = env::args().collect();
    let (target, in_path, out_path) = match args.as_slice() {
        [_, in_p, out_p] => ("x64", in_p.as_str(), out_p.as_str()),
        [_, flag, tgt, in_p, out_p] if flag == "--target" => {
            (tgt.as_str(), in_p.as_str(), out_p.as_str())
        }
        _ => {
            eprintln!("Usage: kresc [--target x64|rust] <input.kres> <output>");
            process::exit(2);
        }
    };

    let src = fs::read_to_string(in_path).unwrap_or_else(|e| {
        eprintln!("failed to read `{in_path}`: {e}");
        process::exit(1);
    });

    match target {
        "x64" => {
            let artifact = kres_lang::compile_with_stats(&src).unwrap_or_else(|e| {
                eprintln!("compile error: {e:?}");
                process::exit(1);
            });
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
            eprintln!(
                "emitted {} bytes -> {out_path} (fns: {}, max_call_depth: {}, max_stack: {} bytes)",
                artifact.elf.len(),
                artifact.stats.fn_count,
                artifact.stats.max_call_depth,
                artifact.stats.max_stack_bytes,
            );
        }
        "rust" => {
            let rs = kres_lang::compile_to_rust_standalone("kres_entry", &src).unwrap_or_else(
                |e| {
                    eprintln!("compile error: {e:?}");
                    process::exit(1);
                },
            );
            fs::write(out_path, rs).unwrap_or_else(|e| {
                eprintln!("failed to write `{out_path}`: {e}");
                process::exit(1);
            });
            eprintln!("emitted Rust source -> {out_path}");
        }
        other => {
            eprintln!("unknown target `{other}`; expected `x64` or `rust`");
            process::exit(2);
        }
    }
}
