//! End-to-end integration tests for Kres ring 0 Proof-Carrying Code:
//!   kres --emit-vc  ->  kres-prove (Z3 + CaDiCaL)  ->  kres --verify  ->  native exec
//!
//! Run with:
//!   cargo test --workspace --test pcc_e2e
//!   KRES_REQUIRE_SOLVERS=1 cargo test -p kres-prove --test pcc_e2e -- --nocapture

use std::fs;
use std::path::{Path, PathBuf};
use std::process::{Command, Output};
use std::sync::atomic::{AtomicU64, Ordering};

use kres_lang::proof_codec::{decode_kproof, encode_kproof, CodecLimits, ProofKind};

static TEST_SEQ: AtomicU64 = AtomicU64::new(0);

// ---------------------------------------------------------------------------
// Test Fixtures (Valid + Broken Kres Programs)
// ---------------------------------------------------------------------------

/// Combines all three verification paths:
/// - `safe-mid`: linear arithmetic + `no-trap` (`0x01 ArithRewrite` + `0x00 Trivial`)
/// - `clamp-range`: `if`/`else` `Ite` + `SplitOr` (`0x01 ArithRewrite`)
/// - `mix-hash`: 32-bit wrapping ARX (`add-u32`, `rol-u32`, `^`) (`0x02 BvLrat`)
const VALID_RING0_SRC: &str = r#"
cap stdout : Stdout

def-fn safe-mid ring 0 from a against b to out
    no-trap
    requires a <= b
    ensures out >= a and out <= b
{
    set-val of (a + ((b - a) >> 1)) to out
}

def-fn clamp-range ring 0 from x against hi to out
    no-trap
    ensures out <= hi
    ensures (x <= hi and out == x) or (x > hi and out == hi)
{
    if x > hi {
        set-val of hi to out
    } else {
        set-val of x to out
    }
}

def-fn mix-hash ring 0 from a against b to out
    no-trap
    ensures out <= 4294967295
{
    set-val of a to h
    add-u32 !h of b
    rol-u32 !h of 13
    set-val of (h ^ (b & 0xFFFFFFFF)) to out
}

safe-mid from 18446744073709551610 against 18446744073709551614 to mid
clamp-range from 42 against 10 to c
mix-hash from 0x12345678 against 0x9ABCDEF0 to h
out-write of "mid=" via stdout
out-num of mid via stdout
out-write of "clamp=" via stdout
out-num of c via stdout
out-write of "hash=" via stdout
out-num of h via stdout
"#;

/// Same semantics as `VALID_RING0_SRC`, but reordered functions, added comments,
/// and renamed local variable `h` -> `acc`. Must verify against the ORIGINAL
/// `.kproof` without re-running `kres-prove` (tests `vc_hash` stability).
const REFORMATTED_VALID_SRC: &str = r#"
// Reordered functions and comments should never bust a .kproof certificate.
cap stdout : Stdout

def-fn mix-hash ring 0 from a against b to out
    no-trap
    ensures out <= 4294967295
{
    // Renamed local binding `h` -> `acc`
    set-val of a to acc
    add-u32 !acc of b
    rol-u32 !acc of 13
    set-val of (acc ^ (b & 0xFFFFFFFF)) to out
}

def-fn clamp-range ring 0 from x against hi to out
    no-trap
    ensures out <= hi
    ensures (x <= hi and out == x) or (x > hi and out == hi)
{
    if x > hi {
        set-val of hi to out
    } else {
        set-val of x to out
    }
}

def-fn safe-mid ring 0 from a against b to out
    no-trap
    requires a <= b
    ensures out >= a and out <= b
{
    set-val of (a + ((b - a) >> 1)) to out
}

safe-mid from 10 against 20 to mid
out-num of mid via stdout
"#;

/// Broken `safe-mid`: `(a + b) >> 1` overflows U64 when `a + b > u64::MAX`.
const BROKEN_OVERFLOW_SRC: &str = r#"
cap stdout : Stdout

def-fn broken-mid ring 0 from a against b to out
    no-trap
    requires a <= b
    ensures out >= a and out <= b
{
    set-val of ((a + b) >> 1) to out
}

broken-mid from 10 against 20 to m
out-num of m via stdout
"#;

// ---------------------------------------------------------------------------
// Test Harness Helpers
// ---------------------------------------------------------------------------

struct WorkDir(PathBuf);

impl WorkDir {
    fn new(tag: &str) -> Self {
        let seq = TEST_SEQ.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "kres_pcc_e2e_{}_{}_{}",
            tag,
            std::process::id(),
            seq
        ));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).expect("failed to create test workdir");
        Self(dir)
    }

    fn path(&self, name: &str) -> PathBuf {
        self.0.join(name)
    }

    fn write(&self, name: &str, contents: &str) -> PathBuf {
        let p = self.path(name);
        fs::write(&p, contents).expect("failed to write test fixture");
        p
    }
}

impl Drop for WorkDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

struct Bins {
    kres: PathBuf,
    kres_prove: PathBuf,
    z3: PathBuf,
    cadical: PathBuf,
}

fn find_kres_bin() -> PathBuf {
    if let Ok(p) = std::env::var("KRES_BIN") {
        return PathBuf::from(p);
    }
    if let Ok(p) = std::env::var("CARGO_BIN_EXE_kres") {
        return PathBuf::from(p);
    }
    // Sibling of `kres-prove` inside `target/{debug,release}/`.
    let prove = PathBuf::from(env!("CARGO_BIN_EXE_kres-prove"));
    let sibling = prove.parent().unwrap().join("kres");
    assert!(
        sibling.exists(),
        "could not locate `kres` binary at `{}` (build `kres-lang` first or set KRES_BIN)",
        sibling.display()
    );
    sibling
}

fn tool_available(bin: &Path, flag: &str) -> bool {
    Command::new(bin)
        .arg(flag)
        .output()
        .map_or(false, |o| o.status.success())
}

fn locate_bins_or_skip() -> Option<Bins> {
    let kres = find_kres_bin();
    let kres_prove = PathBuf::from(env!("CARGO_BIN_EXE_kres-prove"));
    let z3 = PathBuf::from(std::env::var("Z3_BIN").unwrap_or_else(|_| "z3".into()));
    let cadical = PathBuf::from(std::env::var("CADICAL_BIN").unwrap_or_else(|_| "cadical".into()));

    let require = std::env::var("KRES_REQUIRE_SOLVERS").as_deref() == Ok("1");
    let has_z3 = tool_available(&z3, "--version");
    let has_cadical = tool_available(&cadical, "--version");

    if !has_z3 || !has_cadical {
        let msg = format!(
            "skipping solver E2E test (z3={}, cadical={}; set KRES_REQUIRE_SOLVERS=1 to fail)",
            has_z3, has_cadical
        );
        if require {
            panic!("{msg}");
        }
        eprintln!("{msg}");
        return None;
    }

    Some(Bins {
        kres,
        kres_prove,
        z3,
        cadical,
    })
}

fn run(bin: &Path, args: &[&str]) -> Output {
    Command::new(bin)
        .args(args)
        .output()
        .unwrap_or_else(|e| panic!("failed running `{}` {:?}: {e}", bin.display(), args))
}

fn stdout_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stdout).into_owned()
}

fn stderr_str(out: &Output) -> String {
    String::from_utf8_lossy(&out.stderr).into_owned()
}

/// Minimal zero-dep extractor for `"key": <u64>` inside compact JSON output.
fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    let needle = format!("\"{key}\":");
    let start = json.find(&needle)? + needle.len();
    let rest = json[start..].trim_start();
    let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
    digits.parse().ok()
}

// ---------------------------------------------------------------------------
// 1. Happy Path: Emit -> Prove -> Cache Hit -> Manifest -> Verify -> Native Run
// ---------------------------------------------------------------------------

#[test]
fn e2e_emit_prove_verify_and_execute_valid_ring0() {
    let Some(bins) = locate_bins_or_skip() else {
        return;
    };
    let wd = WorkDir::new("happy");
    let src = wd.write("ring0.kres", VALID_RING0_SRC);
    let kvc = wd.path("ring0.kvc");
    let kproof = wd.path("ring0.kproof");
    let cache_dir = wd.path("cache");
    let bin_out = wd.path("ring0_bin");

    // Step 1: `kres --emit-vc --json`
    let emit = run(
        &bins.kres,
        &[
            "--emit-vc",
            "--json",
            src.to_str().unwrap(),
            kvc.to_str().unwrap(),
        ],
    );
    assert!(
        emit.status.success(),
        "--emit-vc failed:\nstdout: {}\nstderr: {}",
        stdout_str(&emit),
        stderr_str(&emit)
    );
    let emit_json = stdout_str(&emit);
    assert!(emit_json.contains("\"ok\": true"), "{emit_json}");
    assert!(emit_json.contains("\"safe-mid\""), "{emit_json}");
    assert!(emit_json.contains("\"clamp-range\""), "{emit_json}");
    assert!(emit_json.contains("\"mix-hash\""), "{emit_json}");
    assert!(kvc.exists());

    // Step 2: `kres-prove` (cold run)
    let prove_cold = run(
        &bins.kres_prove,
        &[
            kvc.to_str().unwrap(),
            "-o",
            kproof.to_str().unwrap(),
            "--z3",
            bins.z3.to_str().unwrap(),
            "--cadical",
            bins.cadical.to_str().unwrap(),
            "--cache-dir",
            cache_dir.to_str().unwrap(),
            "--json",
        ],
    );
    assert!(
        prove_cold.status.success(),
        "kres-prove failed:\nstdout: {}\nstderr: {}",
        stdout_str(&prove_cold),
        stderr_str(&prove_cold)
    );
    let cold_json = stdout_str(&prove_cold);
    assert!(cold_json.contains("\"ok\": true"), "{cold_json}");
    assert_eq!(extract_json_u64(&cold_json, "functions"), Some(3));
    assert_eq!(extract_json_u64(&cold_json, "cache_hits"), Some(0));

    // Step 3: `kres-prove` (warm cache run must reuse cached obligations)
    let prove_warm = run(
        &bins.kres_prove,
        &[
            kvc.to_str().unwrap(),
            "-o",
            kproof.to_str().unwrap(),
            "--z3",
            bins.z3.to_str().unwrap(),
            "--cadical",
            bins.cadical.to_str().unwrap(),
            "--cache-dir",
            cache_dir.to_str().unwrap(),
            "--json",
        ],
    );
    assert!(prove_warm.status.success());
    let warm_json = stdout_str(&prove_warm);
    assert!(
        extract_json_u64(&warm_json, "cache_hits").unwrap_or(0) > 0,
        "expected warm cache hits, got: {warm_json}"
    );

    // Step 4: `kres --manifest --verify` (deterministic attestation)
    let manifest1 = run(
        &bins.kres,
        &[
            "--manifest",
            "--verify",
            "--proof",
            kproof.to_str().unwrap(),
            src.to_str().unwrap(),
        ],
    );
    assert!(
        manifest1.status.success(),
        "--manifest --verify failed:\n{}",
        stderr_str(&manifest1)
    );
    let m1 = stdout_str(&manifest1);
    assert!(m1.contains("\"proof_mode\": \"verified\""), "{m1}");
    assert!(m1.contains("\"unverified_contracts\": 0"), "{m1}");
    assert!(m1.contains("\"name\": \"safe-mid\""), "{m1}");
    assert!(m1.contains("\"name\": \"clamp-range\""), "{m1}");
    assert!(m1.contains("\"name\": \"mix-hash\""), "{m1}");
    assert!(m1.contains("\"no_trap\": true"), "{m1}");

    // Manifest output must be byte-for-byte deterministic across invocations.
    let manifest2 = run(
        &bins.kres,
        &[
            "--manifest",
            "--verify",
            "--proof",
            kproof.to_str().unwrap(),
            src.to_str().unwrap(),
        ],
    );
    assert_eq!(manifest1.stdout, manifest2.stdout, "manifest is not deterministic");

    // Step 5: `kres --verify --json` compiles standalone native binary
    let build = run(
        &bins.kres,
        &[
            "--verify",
            "--json",
            src.to_str().unwrap(),
            bin_out.to_str().unwrap(),
        ],
    );
    assert!(
        build.status.success(),
        "--verify compile failed:\nstdout: {}\nstderr: {}",
        stdout_str(&build),
        stderr_str(&build)
    );
    let build_json = stdout_str(&build);
    assert!(build_json.contains("\"ok\": true"), "{build_json}");
    assert!(build_json.contains("\"verify_us\":"), "{build_json}");

    // Step 6: Execute compiled native binary and assert exact U64 results
    let exec = run(&bin_out, &[]);
    assert!(exec.status.success(), "compiled binary trapped: {}", stderr_str(&exec));
    let out_text = stdout_str(&exec);
    let expected_hash =
        (0x1234_5678u32.wrapping_add(0x9ABC_DEF0u32)).rotate_left(13) ^ 0x9ABC_DEF0u32;
    assert!(
        out_text.contains("mid=18446744073709551612"),
        "unexpected mid output: {out_text}"
    );
    assert!(out_text.contains("clamp=10"), "unexpected clamp output: {out_text}");
    assert!(
        out_text.contains(&format!("hash={expected_hash}")),
        "expected hash={expected_hash}, got: {out_text}"
    );
}

// ---------------------------------------------------------------------------
// 2. Formatting, Comment, Local-Rename & Function-Reorder Invariance
// ---------------------------------------------------------------------------

#[test]
fn e2e_proof_survives_reordering_comments_and_local_renames() {
    let Some(bins) = locate_bins_or_skip() else {
        return;
    };
    let wd = WorkDir::new("invariance");
    let src_orig = wd.write("orig.kres", VALID_RING0_SRC);
    let src_reordered = wd.write("reordered.kres", REFORMATTED_VALID_SRC);
    let kvc = wd.path("orig.kvc");
    let kproof = wd.path("orig.kproof");

    assert!(run(
        &bins.kres,
        &["--emit-vc", src_orig.to_str().unwrap(), kvc.to_str().unwrap()]
    )
    .status
    .success());
    assert!(run(
        &bins.kres_prove,
        &[
            kvc.to_str().unwrap(),
            "-o",
            kproof.to_str().unwrap(),
            "--z3",
            bins.z3.to_str().unwrap(),
            "--cadical",
            bins.cadical.to_str().unwrap(),
        ]
    )
    .status
    .success());

    // Verify `reordered.kres` directly against `orig.kproof` without re-proving!
    let verify = run(
        &bins.kres,
        &[
            "--manifest",
            "--verify",
            "--proof",
            kproof.to_str().unwrap(),
            src_reordered.to_str().unwrap(),
        ],
    );
    assert!(
        verify.status.success(),
        "reordered/commented source should still verify against orig.kproof:\n{}",
        stderr_str(&verify)
    );
}

// ---------------------------------------------------------------------------
// 3. Negative Test: Stale Certificate (`ProofHashMismatch`)
// ---------------------------------------------------------------------------

#[test]
fn e2e_rejects_stale_proof_after_semantic_edit() {
    let Some(bins) = locate_bins_or_skip() else {
        return;
    };
    let wd = WorkDir::new("stale");
    let src = wd.write("math.kres", VALID_RING0_SRC);
    let kvc = wd.path("math.kvc");
    let kproof = wd.path("math.kproof");
    let out_bin = wd.path("math_bin");

    assert!(run(
        &bins.kres,
        &["--emit-vc", src.to_str().unwrap(), kvc.to_str().unwrap()]
    )
    .status
    .success());
    assert!(run(
        &bins.kres_prove,
        &[
            kvc.to_str().unwrap(),
            "-o",
            kproof.to_str().unwrap(),
            "--z3",
            bins.z3.to_str().unwrap(),
            "--cadical",
            bins.cadical.to_str().unwrap(),
        ]
    )
    .status
    .success());

    // Mutate `safe-mid` semantics (`>> 1` -> `>> 2`) without re-proving.
    let edited = VALID_RING0_SRC.replace(">> 1", ">> 2");
    fs::write(&src, edited).unwrap();

    let verify = run(
        &bins.kres,
        &[
            "--verify",
            "--json",
            src.to_str().unwrap(),
            out_bin.to_str().unwrap(),
        ],
    );
    assert!(!verify.status.success(), "stale proof must be rejected");
    assert!(!out_bin.exists(), "compiler must not emit binary on stale proof");

    let json = stdout_str(&verify);
    assert!(json.contains("\"ok\": false"), "{json}");
    assert!(json.contains("\"invariant\": \"I-9\""), "{json}");
    assert!(json.contains("\"kind\": \"ProofHashMismatch\""), "{json}");
    assert!(json.contains("\"symbol\": \"safe-mid\""), "{json}");
}

// ---------------------------------------------------------------------------
// 4. Negative Test: Tampered Payload With Valid `vc_hash` (`ProofVerificationFailed`)
// ---------------------------------------------------------------------------

#[test]
fn e2e_rejects_tampered_proof_payload_even_with_valid_vc_hash() {
    let Some(bins) = locate_bins_or_skip() else {
        return;
    };
    let wd = WorkDir::new("tamper");
    let src = wd.write("math.kres", VALID_RING0_SRC);
    let kvc = wd.path("math.kvc");
    let kproof = wd.path("math.kproof");
    let out_bin = wd.path("math_bin");

    assert!(run(
        &bins.kres,
        &["--emit-vc", src.to_str().unwrap(), kvc.to_str().unwrap()]
    )
    .status
    .success());
    assert!(run(
        &bins.kres_prove,
        &[
            kvc.to_str().unwrap(),
            "-o",
            kproof.to_str().unwrap(),
            "--z3",
            bins.z3.to_str().unwrap(),
            "--cadical",
            bins.cadical.to_str().unwrap(),
        ]
    )
    .status
    .success());

    // Decode valid `.kproof`, keep all `vc_hash`es intact, and corrupt one non-trivial obligation.
    let mut parsed = decode_kproof(&fs::read(&kproof).unwrap(), CodecLimits::default()).unwrap();
    let mut mutated = false;
    for fp in &mut parsed.functions {
        for ob in &mut fp.obligations {
            if ob.kind != ProofKind::Trivial && !ob.payload.is_empty() {
                // Corrupt last byte of proof tape / LRAT stream.
                let last = ob.payload.len() - 1;
                ob.payload[last] ^= 0xFF;
                mutated = true;
                break;
            }
        }
        if mutated {
            break;
        }
    }
    assert!(mutated, "expected at least one non-trivial obligation payload");
    fs::write(&kproof, encode_kproof(&parsed).unwrap()).unwrap();

    let verify = run(
        &bins.kres,
        &[
            "--verify",
            "--json",
            src.to_str().unwrap(),
            out_bin.to_str().unwrap(),
        ],
    );
    assert!(!verify.status.success(), "tampered proof payload must fail TCB check");
    assert!(!out_bin.exists());

    let json = stdout_str(&verify);
    assert!(json.contains("\"invariant\": \"I-9\""), "{json}");
    assert!(json.contains("\"kind\": \"ProofVerificationFailed\""), "{json}");
}

// ---------------------------------------------------------------------------
// 5. Negative Test: Broken Contract Yields Verified U64 Counterexample
// ---------------------------------------------------------------------------

#[test]
fn e2e_broken_contract_reports_valid_u64_counterexample() {
    let Some(bins) = locate_bins_or_skip() else {
        return;
    };
    let wd = WorkDir::new("broken");
    let src = wd.write("broken.kres", BROKEN_OVERFLOW_SRC);
    let kvc = wd.path("broken.kvc");
    let kproof = wd.path("broken.kproof");

    let emit = run(
        &bins.kres,
        &["--emit-vc", src.to_str().unwrap(), kvc.to_str().unwrap()],
    );
    assert!(emit.status.success(), "emit-vc failed: {}", stderr_str(&emit));

    let prove = run(
        &bins.kres_prove,
        &[
            kvc.to_str().unwrap(),
            "-o",
            kproof.to_str().unwrap(),
            "--z3",
            bins.z3.to_str().unwrap(),
            "--cadical",
            bins.cadical.to_str().unwrap(),
            "--json",
        ],
    );
    assert!(!prove.status.success(), "broken-mid must fail proving");
    assert!(!kproof.exists(), "must not emit .kproof on failed proof");

    let json = stdout_str(&prove);
    assert!(json.contains("\"status\": \"counterexample\""), "{json}");
    assert!(json.contains("\"kind\": \"TrapAddOverflow\""), "{json}");

    // Independently check that the returned (s0, s1) counterexample actually
    // satisfies `requires a <= b` AND triggers U64 overflow on `a + b`!
    let a = extract_json_u64(&json, "s0").expect("missing s0 in counterexample");
    let b = extract_json_u64(&json, "s1").expect("missing s1 in counterexample");
    assert!(a <= b, "counterexample violated precondition: a={a}, b={b}");
    assert!(
        a.checked_add(b).is_none(),
        "counterexample did not actually overflow a + b: a={a}, b={b}"
    );
}

// ---------------------------------------------------------------------------
// 6. Fast Offline Checks (No External Solvers Required)
// ---------------------------------------------------------------------------

#[test]
fn e2e_missing_proof_file_and_cli_flag_conflicts() {
    let kres = find_kres_bin();
    let wd = WorkDir::new("cli_errors");
    let src = wd.write("solo.kres", VALID_RING0_SRC);
    let out_bin = wd.path("solo_bin");

    // 6a. `--verify` with missing `.kproof` -> structured I-9 ProofFileMissing
    let missing = run(
        &kres,
        &[
            "--verify",
            "--json",
            src.to_str().unwrap(),
            out_bin.to_str().unwrap(),
        ],
    );
    assert_eq!(missing.status.code(), Some(1));
    let json = stdout_str(&missing);
    assert!(json.contains("\"invariant\": \"I-9\""), "{json}");
    assert!(json.contains("\"kind\": \"ProofFileMissing\""), "{json}");
    assert!(!out_bin.exists());

    // 6b. Default unverified build still compiles in 1-3 ms and flags `unverified_contracts: 3`
    let manifest_unverified = run(&kres, &["--manifest", src.to_str().unwrap()]);
    assert!(manifest_unverified.status.success());
    let m = stdout_str(&manifest_unverified);
    assert!(m.contains("\"proof_mode\": \"unverified\""), "{m}");
    assert!(m.contains("\"unverified_contracts\": 3"), "{m}");

    // 6c. Mutual-exclusion CLI conflict (`--emit-vc` + `--verify`) exits 2
    let conflict = run(
        &kres,
        &[
            "--emit-vc",
            "--verify",
            src.to_str().unwrap(),
            out_bin.to_str().unwrap(),
        ],
    );
    assert_eq!(conflict.status.code(), Some(2));
}
