use std::fs;
use std::io::{Read, Write};
use std::path::PathBuf;
use std::process::{Child, Command, Output, Stdio};
use std::sync::atomic::{AtomicU64, Ordering};
use std::thread;
use std::time::{Duration, Instant};

use kres_bitblast::{blast_refutation, BlastLimits};
use kres_lang::proof_codec::ObligationEntry;

use crate::ProveConfig;

static TMP_SEQ: AtomicU64 = AtomicU64::new(0);

pub enum BvResult {
    Proved(Vec<u8>),
    Counterexample(Vec<u64>),
    Error(String),
}

struct TempGuard(PathBuf);
impl Drop for TempGuard {
    fn drop(&mut self) {
        let _ = fs::remove_file(&self.0);
    }
}

pub fn prove_bv_lrat(entry: &ObligationEntry, cfg: &ProveConfig) -> BvResult {
    let cnf = match blast_refutation(&entry.vc, BlastLimits::default()) {
        Ok(c) => c,
        Err(e) => return BvResult::Error(format!("bit-blast error: {e}")),
    };

    let mut dimacs = String::with_capacity(cnf.clauses.len() * 16);
    if let Err(e) = cnf.write_dimacs(&mut dimacs) {
        return BvResult::Error(format!("dimacs format error: {e}"));
    }

    let seq = TMP_SEQ.fetch_add(1, Ordering::Relaxed);
    let tmp_dir = std::env::temp_dir();
    let base = format!("kres_prove_{}_{seq}", std::process::id());
    let cnf_path = tmp_dir.join(format!("{base}.cnf"));
    let lrat_path = tmp_dir.join(format!("{base}.lrat"));
    let _g1 = TempGuard(cnf_path.clone());
    let _g2 = TempGuard(lrat_path.clone());

    if let Err(e) = fs::write(&cnf_path, dimacs.as_bytes()) {
        return BvResult::Error(format!("failed writing temp CNF: {e}"));
    }

    // Pure-RUP CaDiCaL flags: disables BVE/BCE/etc. so no negative RAT hints appear.
    let child = match Command::new(&cfg.cadical_bin)
        .args([
            "--lrat=true",
            "--binary=true",
            "--elim=0",
            "--block=0",
            "--cover=0",
            "--decompose=0",
            "--tern=0",
        ])
        .arg(&cnf_path)
        .arg(&lrat_path)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
    {
        Ok(c) => c,
        Err(e) => {
            return BvResult::Error(format!(
                "failed spawning cadical `{}`: {e}",
                cfg.cadical_bin.display()
            ))
        }
    };

    let output = match wait_with_timeout(child, cfg.timeout) {
        Ok(o) => o,
        Err(msg) => return BvResult::Error(msg),
    };

    match output.status.code() {
        Some(20) => {
            // 20 = UNSATISFIABLE: raw binary LRAT payload is directly wire-compatible with verify.rs.
            match fs::read(&lrat_path) {
                Ok(bytes) if !bytes.is_empty() => BvResult::Proved(bytes),
                Ok(_) => BvResult::Error("cadical returned UNSAT with empty LRAT file".into()),
                Err(e) => BvResult::Error(format!("failed reading LRAT output: {e}")),
            }
        }
        Some(10) => {
            // 10 = SATISFIABLE: decode concrete U64 inputs from `v ...` lines.
            let stdout = String::from_utf8_lossy(&output.stdout);
            let sat_assign = parse_cadical_model(&stdout, cnf.num_vars);
            let model = cnf.decode_u64_model(&sat_assign);
            BvResult::Counterexample(model)
        }
        code => {
            let stderr = String::from_utf8_lossy(&output.stderr);
            BvResult::Error(format!("cadical exited with {code:?}: {}", stderr.trim()))
        }
    }
}

fn parse_cadical_model(stdout: &str, num_vars: u32) -> Vec<bool> {
    let mut assign = vec![false; (num_vars as usize) + 1];
    for line in stdout.lines() {
        let Some(rest) = line.strip_prefix("v ") else {
            continue;
        };
        for tok in rest.split_whitespace() {
            if let Ok(lit) = tok.parse::<i32>() {
                if lit == 0 {
                    continue;
                }
                let var = lit.unsigned_abs() as usize;
                if var < assign.len() {
                    assign[var] = lit > 0;
                }
            }
        }
    }
    assign
}

pub fn wait_with_timeout(child: Child, timeout: Duration) -> Result<Output, String> {
    wait_with_stdin_and_timeout(child, None, timeout)
}

/// Runs a spawned solver to completion under a hard timeout without pipe-buffer deadlocks:
/// `stdout` and `stderr` are drained concurrently while optional `stdin_bytes` are streamed
/// and closed (EOF).
pub fn wait_with_stdin_and_timeout(
    mut child: Child,
    stdin_bytes: Option<Vec<u8>>,
    timeout: Duration,
) -> Result<Output, String> {
    let stdout_pipe = child.stdout.take();
    let stderr_pipe = child.stderr.take();
    let stdin_pipe = child.stdin.take();

    let out_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stdout_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let err_handle = thread::spawn(move || {
        let mut buf = Vec::new();
        if let Some(mut r) = stderr_pipe {
            let _ = r.read_to_end(&mut buf);
        }
        buf
    });

    let in_handle = stdin_bytes.map(|bytes| {
        thread::spawn(move || {
            if let Some(mut w) = stdin_pipe {
                let _ = w.write_all(&bytes);
                // Dropping `w` closes the write end so Z3 receives EOF.
            }
        })
    });
    // If `stdin_bytes` was None, `stdin_pipe` drops here immediately.

    let deadline = Instant::now() + timeout;
    let status = loop {
        match child.try_wait() {
            Ok(Some(st)) => break Ok(st),
            Ok(None) => {
                if Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    break Err(format!("solver timed out after {} ms", timeout.as_millis()));
                }
                thread::sleep(Duration::from_millis(2));
            }
            Err(e) => {
                let _ = child.kill();
                let _ = child.wait();
                break Err(format!("failed polling solver process: {e}"));
            }
        }
    };

    // Always join threads after child exits/kills so no FDs or threads leak.
    if let Some(h) = in_handle {
        let _ = h.join();
    }
    let stdout = out_handle.join().unwrap_or_default();
    let stderr = err_handle.join().unwrap_or_default();

    status.map(|st| Output {
        status: st,
        stdout,
        stderr,
    })
}

#[cfg(all(test, unix))]
mod timeout_pipe_tests {
    use super::*;

    #[test]
    fn test_large_concurrent_stdout_stderr_does_not_deadlock() {
        // Writes 256 KiB to stdout AND 256 KiB to stderr (> 4x Linux 64 KiB pipe buffer).
        let child = Command::new("sh")
            .args([
                "-c",
                "head -c 262144 /dev/zero | tr '\\0' 'A'; head -c 262144 /dev/zero | tr '\\0' 'B' >&2",
            ])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        let out = wait_with_timeout(child, Duration::from_secs(3)).unwrap();
        assert!(out.status.success());
        assert_eq!(out.stdout.len(), 262_144);
        assert_eq!(out.stderr.len(), 262_144);
    }

    #[test]
    fn test_timeout_kills_runaway_process_cleanly() {
        let child = Command::new("sh")
            .args(["-c", "sleep 5"])
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped())
            .spawn()
            .unwrap();

        let err = wait_with_timeout(child, Duration::from_millis(60)).unwrap_err();
        assert!(err.contains("timed out"), "{err}");
    }
}
