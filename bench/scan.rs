// bench/scan.rs — Byte/line/rolling-hash scanner benchmark (Rust)

use std::env;
use std::fs::File;
use std::io::Read;
use std::process;

const MAX_BYTES: usize = 3 * 1024 * 1024;
const MOD: u64 = 1_000_000_007;

fn main() {
    let path = match env::args_os().nth(1) {
        Some(p) => p,
        None => {
            eprintln!("usage: scan <input_file>");
            process::exit(2);
        }
    };

    let mut file = match File::open(&path) {
        Ok(f) => f,
        Err(_) => {
            eprintln!("error: file not found");
            process::exit(1);
        }
    };

    let mut buf = vec![0u8; MAX_BYTES];
    let mut total: usize = 0;
    while total < MAX_BYTES {
        match file.read(&mut buf[total..]) {
            Ok(0) => break,
            Ok(n) => total += n,
            Err(_) => {
                eprintln!("error: read failed");
                process::exit(1);
            }
        }
    }

    let mut lines: u64 = 0;
    let mut h: u64 = 0;
    for &b in &buf[..total] {
        if b == 0x0A {
            lines = lines.checked_add(1).unwrap();
        }
        h = h
            .checked_mul(31)
            .and_then(|v| v.checked_add(u64::from(b)))
            .unwrap()
            % MOD;
    }

    println!("{total}\n{lines}\n{h}");
}
