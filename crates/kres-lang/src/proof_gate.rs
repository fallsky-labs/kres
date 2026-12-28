//! Zero-dependency TCB proof verification gate and `--manifest` attestation
//! formatter for Kres ring 0 Proof-Carrying Code (`I-9`).
//!
//! Responsibilities:
//! - Resolves `.kproof` path (`--proof <path>` or `input.with_extension("kproof")`).
//! - Matches every contracted `FnVcBundle` by `vc_hash` and checks every obligation
//!   against `crate::verify::verify_obligation_with_limits`.
//! - Populates `ProofSummary::{verified_no_trap, verified_assoc, verified_fns}` for
//!   downstream codegen (`codegen_x64`, `codegen_arm64`, `codegen_wgsl`) and Gear-2.
//! - Emits deterministic `--manifest` attestation JSON and structured `I-9` errors.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt::{self, Write as _};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use crate::proof_codec::{
    decode_kproof, hex_hash, CodecError, CodecLimits, FnVcBundle, FunctionProof, KproofFile,
    ObligKind, ObligationProof,
};
use crate::verify::{verify_obligation_with_limits, VerifyError, VerifyLimits};

// ---------------------------------------------------------------------------
// Public Gate Input / Output Types
// ---------------------------------------------------------------------------

/// One contracted `ring 0` function submitted to the proof gate.
#[derive(Clone, Debug)]
pub struct ContractedFn {
    pub name: String,
    pub no_trap: bool,
    pub associative: bool,
    pub identity: Option<u64>,
    pub bundle: FnVcBundle,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProofMode {
    /// No `ring 0` functions in the program declare contracts.
    None,
    /// Default 1-3 ms build without `--verify`: contracts exist but were not checked.
    Unverified,
    /// `--verify` succeeded on every contracted function against `.kproof`.
    Verified,
}

impl ProofMode {
    #[inline]
    pub fn as_str(self) -> &'static str {
        match self {
            Self::None => "none",
            Self::Unverified => "unverified",
            Self::Verified => "verified",
        }
    }
}

/// Deterministic per-function attestation entry included in `--manifest`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct VerifiedFnAttestation {
    pub name: String,
    pub vc_hash: [u8; 32],
    pub obligation_count: usize,
    pub no_trap: bool,
    pub associative: bool,
    pub identity: Option<u64>,
}

/// Output of the proof gate, consumed by `--manifest`, `--verify --json`,
/// SIMD/WGSL lowering, and offline Gear-2 optimization.
#[derive(Clone, Debug)]
pub struct ProofSummary {
    pub proof_mode: ProofMode,
    pub unverified_contracts: usize,
    /// Verified `no-trap` functions (safe for trap elision & SIMD/WGSL fast paths).
    pub verified_no_trap: BTreeSet<String>,
    /// Verified `no-trap` + `associative` functions (safe for parallel `par-fold`/`par-scan`).
    pub verified_assoc: BTreeSet<String>,
    /// Sorted deterministically by function name (`BTreeMap`-ordered).
    pub verified_fns: Vec<VerifiedFnAttestation>,
    /// Wall-clock verification duration (emitted in `--verify --json`, never in `--manifest`).
    pub verify_us: u128,
}

impl ProofSummary {
    /// Constructs the unverified / no-contract summary for default builds without `--verify`.
    pub fn unverified_for(contracts: &[ContractedFn]) -> Self {
        let count = contracts.len();
        Self {
            proof_mode: if count == 0 {
                ProofMode::None
            } else {
                ProofMode::Unverified
            },
            unverified_contracts: count,
            verified_no_trap: BTreeSet::new(),
            verified_assoc: BTreeSet::new(),
            verified_fns: Vec::new(),
            verify_us: 0,
        }
    }

    #[inline]
    pub fn is_no_trap_verified(&self, fn_name: &str) -> bool {
        self.verified_no_trap.contains(fn_name)
    }

    #[inline]
    pub fn is_assoc_verified(&self, fn_name: &str) -> bool {
        self.verified_assoc.contains(fn_name)
    }
}

#[derive(Clone, Copy, Debug, Default)]
pub struct ProofGateLimits {
    pub codec: CodecLimits,
    pub verify: VerifyLimits,
}

// ---------------------------------------------------------------------------
// Structured `I-9` Proof Gate Errors
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ProofGateError {
    ProofFileMissing {
        path: PathBuf,
    },
    ProofFileReadError {
        path: PathBuf,
        message: String,
    },
    ProofDecodeFailed {
        path: PathBuf,
        error: String,
    },
    DuplicateProofBundle {
        vc_hash: [u8; 32],
    },
    ProofHashMismatch {
        fn_name: String,
        expected_hash: [u8; 32],
    },
    ObligationCountMismatch {
        fn_name: String,
        expected: usize,
        got: usize,
    },
    DuplicateObligationProof {
        fn_name: String,
        oblig_idx: u16,
    },
    MissingObligationProof {
        fn_name: String,
        oblig_idx: u16,
    },
    ProofVerificationFailed {
        fn_name: String,
        oblig_idx: u16,
        oblig_kind: ObligKind,
        line: u32,
        error: VerifyError,
    },
}

impl ProofGateError {
    #[inline]
    pub fn invariant(&self) -> &'static str {
        "I-9"
    }

    #[inline]
    pub fn kind_str(&self) -> &'static str {
        match self {
            Self::ProofFileMissing { .. } => "ProofFileMissing",
            Self::ProofFileReadError { .. } => "ProofFileReadError",
            Self::ProofDecodeFailed { .. } => "ProofDecodeFailed",
            Self::DuplicateProofBundle { .. } => "ProofDecodeFailed",
            Self::ProofHashMismatch { .. } => "ProofHashMismatch",
            Self::ObligationCountMismatch { .. }
            | Self::DuplicateObligationProof { .. }
            | Self::MissingObligationProof { .. }
            | Self::ProofVerificationFailed { .. } => "ProofVerificationFailed",
        }
    }

    #[inline]
    pub fn symbol(&self) -> Option<&str> {
        match self {
            Self::ProofHashMismatch { fn_name, .. }
            | Self::ObligationCountMismatch { fn_name, .. }
            | Self::DuplicateObligationProof { fn_name, .. }
            | Self::MissingObligationProof { fn_name, .. }
            | Self::ProofVerificationFailed { fn_name, .. } => Some(fn_name.as_str()),
            _ => None,
        }
    }

    #[inline]
    pub fn line(&self) -> Option<u32> {
        match self {
            Self::ProofVerificationFailed { line, .. } => Some(*line),
            _ => None,
        }
    }

    pub fn suggested_fix(&self) -> &'static str {
        match self {
            Self::ProofFileMissing { .. } => {
                "run `kres --emit-vc <src.kres>` followed by `kres-prove <src.kvc> -o <src.kproof>`"
            }
            Self::ProofFileReadError { .. }
            | Self::ProofDecodeFailed { .. }
            | Self::DuplicateProofBundle { .. } => {
                "regenerate the .kproof file with `kres-prove` or check file permissions"
            }
            Self::ProofHashMismatch { .. } => {
                "function semantics changed since proving; re-run `kres --emit-vc` and `kres-prove`"
            }
            Self::ObligationCountMismatch { .. }
            | Self::DuplicateObligationProof { .. }
            | Self::MissingObligationProof { .. }
            | Self::ProofVerificationFailed { .. } => {
                "certificate payload failed TCB verification; regenerate .kproof with `kres-prove`"
            }
        }
    }
}

impl fmt::Display for ProofGateError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::ProofFileMissing { path } => {
                write!(f, "proof file not found: `{}`", path.display())
            }
            Self::ProofFileReadError { path, message } => {
                write!(
                    f,
                    "failed reading proof file `{}`: {message}",
                    path.display()
                )
            }
            Self::ProofDecodeFailed { path, error } => {
                write!(f, "malformed .kproof `{}`: {error}", path.display())
            }
            Self::DuplicateProofBundle { vc_hash } => {
                write!(
                    f,
                    "duplicate function proof bundle for vc_hash {}",
                    hex_hash(vc_hash)
                )
            }
            Self::ProofHashMismatch {
                fn_name,
                expected_hash,
            } => write!(
                f,
                "stale or missing proof for fn `{fn_name}` (expected vc_hash {})",
                hex_hash(expected_hash)
            ),
            Self::ObligationCountMismatch {
                fn_name,
                expected,
                got,
            } => write!(
                f,
                "fn `{fn_name}` proof obligation count mismatch (expected {expected}, got {got})"
            ),
            Self::DuplicateObligationProof { fn_name, oblig_idx } => {
                write!(
                    f,
                    "fn `{fn_name}` has duplicate proof for oblig #{oblig_idx}"
                )
            }
            Self::MissingObligationProof { fn_name, oblig_idx } => {
                write!(f, "fn `{fn_name}` is missing proof for oblig #{oblig_idx}")
            }
            Self::ProofVerificationFailed {
                fn_name,
                oblig_idx,
                oblig_kind,
                line,
                error,
            } => write!(
                f,
                "fn `{fn_name}` line {line} oblig #{oblig_idx} ({oblig_kind:?}) failed verification: {error}"
            ),
        }
    }
}

impl std::error::Error for ProofGateError {}

// ---------------------------------------------------------------------------
// Path Resolution & Verification Gate Entry Points
// ---------------------------------------------------------------------------

/// Resolves the `.kproof` path: uses `--proof <path>` when provided,
/// otherwise defaults to `input_kres.with_extension("kproof")`.
pub fn resolve_proof_path(input_kres: &Path, explicit_proof: Option<&Path>) -> PathBuf {
    match explicit_proof {
        Some(p) => p.to_path_buf(),
        None => input_kres.with_extension("kproof"),
    }
}

/// Top-level CLI entry point for `--verify` / `--manifest --verify`.
/// Reads and decodes `<explicit_proof | input.with_extension("kproof")>`,
/// then verifies every contracted function in `contracts`.
pub fn run_proof_gate(
    input_kres: &Path,
    explicit_proof: Option<&Path>,
    contracts: &[ContractedFn],
    limits: ProofGateLimits,
) -> Result<ProofSummary, ProofGateError> {
    if contracts.is_empty() {
        return Ok(ProofSummary::unverified_for(contracts));
    }

    let proof_path = resolve_proof_path(input_kres, explicit_proof);
    let raw_bytes = match fs::read(&proof_path) {
        Ok(b) => b,
        Err(e) if e.kind() == std::io::ErrorKind::NotFound => {
            return Err(ProofGateError::ProofFileMissing { path: proof_path });
        }
        Err(e) => {
            return Err(ProofGateError::ProofFileReadError {
                path: proof_path,
                message: e.to_string(),
            });
        }
    };

    let kproof = decode_kproof(&raw_bytes, limits.codec).map_err(|e: CodecError| {
        ProofGateError::ProofDecodeFailed {
            path: proof_path,
            error: e.to_string(),
        }
    })?;

    verify_contracts_against_kproof(contracts, &kproof, limits.verify)
}

/// Pure in-memory verification core (no filesystem I/O; ideal for unit tests).
pub fn verify_contracts_against_kproof(
    contracts: &[ContractedFn],
    kproof: &KproofFile,
    verify_limits: VerifyLimits,
) -> Result<ProofSummary, ProofGateError> {
    if contracts.is_empty() {
        return Ok(ProofSummary::unverified_for(contracts));
    }

    let start = Instant::now();

    // Index decoded proofs by content-addressed `vc_hash` (rejecting duplicates).
    let mut proof_by_hash: BTreeMap<[u8; 32], &FunctionProof> = BTreeMap::new();
    for fp in &kproof.functions {
        if proof_by_hash.insert(fp.vc_hash, fp).is_some() {
            return Err(ProofGateError::DuplicateProofBundle {
                vc_hash: fp.vc_hash,
            });
        }
    }

    // Sort functions by name so verification order & `--manifest` output are
    // invariant to source declaration order.
    let mut ordered: Vec<&ContractedFn> = contracts.iter().collect();
    ordered.sort_by(|a, b| a.name.cmp(&b.name));

    let mut verified_no_trap = BTreeSet::new();
    let mut verified_assoc = BTreeSet::new();
    let mut verified_fns = Vec::with_capacity(ordered.len());

    for cfn in ordered {
        let fp = proof_by_hash
            .get(&cfn.bundle.vc_hash)
            .copied()
            .ok_or_else(|| ProofGateError::ProofHashMismatch {
                fn_name: cfn.name.clone(),
                expected_hash: cfn.bundle.vc_hash,
            })?;

        verify_function_proof(cfn, fp, verify_limits)?;

        // Promote to `verified_no_trap` and `verified_assoc` only after EVERY
        // obligation in `cfn.bundle` passed TCB verification.
        if cfn.no_trap {
            verified_no_trap.insert(cfn.name.clone());
        }
        let assoc_verified = cfn.no_trap && cfn.associative;
        if assoc_verified {
            verified_assoc.insert(cfn.name.clone());
        }

        verified_fns.push(VerifiedFnAttestation {
            name: cfn.name.clone(),
            vc_hash: cfn.bundle.vc_hash,
            obligation_count: cfn.bundle.obligations.len(),
            no_trap: cfn.no_trap,
            associative: assoc_verified,
            identity: if assoc_verified { cfn.identity } else { None },
        });
    }

    Ok(ProofSummary {
        proof_mode: ProofMode::Verified,
        unverified_contracts: 0,
        verified_no_trap,
        verified_assoc,
        verified_fns,
        verify_us: start.elapsed().as_micros(),
    })
}

fn verify_function_proof(
    cfn: &ContractedFn,
    fp: &FunctionProof,
    limits: VerifyLimits,
) -> Result<(), ProofGateError> {
    let expected = cfn.bundle.obligations.len();
    let got = fp.obligations.len();
    if expected != got {
        return Err(ProofGateError::ObligationCountMismatch {
            fn_name: cfn.name.clone(),
            expected,
            got,
        });
    }

    let mut ob_by_idx: BTreeMap<u16, &ObligationProof> = BTreeMap::new();
    for obp in &fp.obligations {
        if ob_by_idx.insert(obp.oblig_idx, obp).is_some() {
            return Err(ProofGateError::DuplicateObligationProof {
                fn_name: cfn.name.clone(),
                oblig_idx: obp.oblig_idx,
            });
        }
    }

    for entry in &cfn.bundle.obligations {
        let obp = ob_by_idx.get(&entry.oblig_idx).copied().ok_or_else(|| {
            ProofGateError::MissingObligationProof {
                fn_name: cfn.name.clone(),
                oblig_idx: entry.oblig_idx,
            }
        })?;

        verify_obligation_with_limits(&entry.vc, obp.kind as u8, &obp.payload, limits).map_err(
            |error| ProofGateError::ProofVerificationFailed {
                fn_name: cfn.name.clone(),
                oblig_idx: entry.oblig_idx,
                oblig_kind: entry.oblig_kind,
                line: entry.line,
                error,
            },
        )?;
    }

    Ok(())
}

// ---------------------------------------------------------------------------
// Reconciled Deterministic `--manifest` & `--verify --json` Formatters
// ---------------------------------------------------------------------------

/// Appends the reconciled `I-9` attestation fields into an open `--manifest` JSON object
/// (right after `"dynamic_ffi": ...`). Deterministic: excludes wall-clock `verify_us`.
pub fn append_manifest_proof_fields(out: &mut String, summary: &ProofSummary) {
    writeln!(
        out,
        "  \"proof_mode\": \"{}\",",
        summary.proof_mode.as_str()
    )
    .unwrap();
    writeln!(
        out,
        "  \"unverified_contracts\": {},",
        summary.unverified_contracts
    )
    .unwrap();

    if summary.verified_fns.is_empty() {
        writeln!(out, "  \"verified_fns\": [],").unwrap();
    } else {
        writeln!(out, "  \"verified_fns\": [").unwrap();
        for (i, vf) in summary.verified_fns.iter().enumerate() {
            let comma = if i + 1 < summary.verified_fns.len() {
                ","
            } else {
                ""
            };
            let id_json = match vf.identity {
                Some(v) => v.to_string(),
                None => "null".to_owned(),
            };
            out.push_str("    {\"name\": ");
            push_json_str(out, &vf.name);
            writeln!(
                out,
                ", \"vc_hash\": \"{}\", \"obligations\": {}, \"no_trap\": {}, \"associative\": {}, \"identity\": {id_json}}}{comma}",
                hex_hash(&vf.vc_hash),
                vf.obligation_count,
                vf.no_trap,
                vf.associative,
            )
            .unwrap();
        }
        writeln!(out, "  ],").unwrap();
    }

    out.push_str("  \"verified_assoc\": [");
    for (i, name) in summary.verified_assoc.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        push_json_str(out, name);
    }
    writeln!(out, "]").unwrap();
}

/// Formats a standalone JSON block for `--manifest` tests or callers merging sections.
pub fn format_manifest_proof_json(summary: &ProofSummary) -> String {
    let mut out = String::with_capacity(512);
    writeln!(out, "{{").unwrap();
    append_manifest_proof_fields(&mut out, summary);
    write!(out, "}}").unwrap();
    out
}

/// Formats the `--verify --json` compilation success object (includes `verify_us`).
pub fn format_verify_build_json(output_bin: &Path, summary: &ProofSummary) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"ok\": true, \"output\": ");
    push_json_str(&mut out, &output_bin.display().to_string());
    write!(
        out,
        ", \"proof_mode\": \"{}\", \"verified_fns\": {}, \"verified_no_trap\": {}, \
         \"verified_assoc\": {}, \"verify_us\": {}}}",
        summary.proof_mode.as_str(),
        summary.verified_fns.len(),
        summary.verified_no_trap.len(),
        summary.verified_assoc.len(),
        summary.verify_us
    )
    .unwrap();
    out
}

/// Formats a structured `I-9` error JSON object for `--verify --json`.
pub fn format_proof_gate_error_json(err: &ProofGateError) -> String {
    let mut out = String::with_capacity(256);
    out.push_str("{\"ok\": false, \"invariant\": \"");
    out.push_str(err.invariant());
    out.push_str("\", \"kind\": \"");
    out.push_str(err.kind_str());
    out.push('"');
    if let Some(sym) = err.symbol() {
        out.push_str(", \"symbol\": ");
        push_json_str(&mut out, sym);
    }
    if let Some(line) = err.line() {
        write!(out, ", \"line\": {line}").unwrap();
    }
    out.push_str(", \"message\": ");
    push_json_str(&mut out, &err.to_string());
    out.push_str(", \"suggested_fix\": ");
    push_json_str(&mut out, err.suggested_fix());
    out.push('}');
    out
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => write!(out, "\\u{:04x}", c as u32).unwrap(),
            c => out.push(c),
        }
    }
    out.push('"');
}

// ---------------------------------------------------------------------------
// Zero-Dependency Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;
    use crate::proof_codec::{build_fn_vc_bundle, encode_kproof, ProofKind};
    use kres_bitblast::{CmpOp, ObligationVc, Prop, PropId, SsaId, Term, TermId};
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn farkas_tape(pairs: &[(u32, u64)]) -> Vec<u8> {
        let mut t = Vec::new();
        t.push(0x01); // OP_FARKAS
        t.extend_from_slice(&(pairs.len() as u16).to_le_bytes());
        for &(fid, w) in pairs {
            t.extend_from_slice(&fid.to_le_bytes());
            t.extend_from_slice(&w.to_le_bytes());
        }
        t
    }

    fn safe_mid_contract() -> (ContractedFn, FunctionProof) {
        let vc = ObligationVc {
            sym_count: 2,
            terms: vec![Term::Sym(SsaId(0)), Term::Sym(SsaId(1))],
            props: vec![
                Prop::True,
                Prop::False,
                Prop::Cmp(CmpOp::Le, TermId(0), TermId(1)),
                Prop::NoSubUnderflow(TermId(1), TermId(0)),
            ],
            premise: PropId(2),
            goal: PropId(3),
        };
        let bundle = build_fn_vc_bundle("safe-mid", &[(ObligKind::TrapSubUnderflow, 7, &vc)], 128)
            .unwrap();
        let fp = FunctionProof {
            vc_hash: bundle.vc_hash,
            obligations: vec![ObligationProof {
                oblig_idx: 0,
                kind: ProofKind::ArithRewrite,
                payload: farkas_tape(&[(0, 1), (1, 1)]),
            }],
        };
        let cfn = ContractedFn {
            name: "safe-mid".into(),
            no_trap: true,
            associative: false,
            identity: None,
            bundle,
        };
        (cfn, fp)
    }

    fn xor_u64_assoc_contract() -> (ContractedFn, FunctionProof) {
        let id_vc = ObligationVc {
            sym_count: 1,
            terms: vec![
                Term::Sym(SsaId(0)),
                Term::Const(0),
                Term::BitXor(TermId(1), TermId(0)),
                Term::BitXor(TermId(0), TermId(1)),
            ],
            props: vec![
                Prop::True,
                Prop::False,
                Prop::Cmp(CmpOp::Eq, TermId(2), TermId(0)),
                Prop::Cmp(CmpOp::Eq, TermId(3), TermId(0)),
                Prop::And(PropId(2), PropId(3)),
            ],
            premise: PropId::TRUE,
            goal: PropId(4),
        };
        let assoc_vc = ObligationVc {
            sym_count: 0,
            terms: vec![Term::Const(0)],
            props: vec![
                Prop::True,
                Prop::False,
                Prop::Cmp(CmpOp::Eq, TermId(0), TermId(0)),
            ],
            premise: PropId::TRUE,
            goal: PropId(2),
        };
        let bundle = build_fn_vc_bundle(
            "xor-u64",
            &[
                (ObligKind::Identity, 12, &id_vc),
                (ObligKind::Associative, 12, &assoc_vc),
            ],
            128,
        )
        .unwrap();
        let fp = FunctionProof {
            vc_hash: bundle.vc_hash,
            obligations: vec![
                ObligationProof {
                    oblig_idx: 0,
                    kind: ProofKind::BvLrat,
                    payload: vec![b'a', 0x06, 0x00, 0x02, 0x04, 0x00],
                },
                ObligationProof {
                    oblig_idx: 1,
                    kind: ProofKind::Trivial,
                    payload: vec![],
                },
            ],
        };
        let cfn = ContractedFn {
            name: "xor-u64".into(),
            no_trap: true,
            associative: true,
            identity: Some(0),
            bundle,
        };
        (cfn, fp)
    }

    #[test]
    fn test_resolve_proof_path_defaults_to_kproof_extension() {
        assert_eq!(
            resolve_proof_path(Path::new("/tmp/math.kres"), None),
            PathBuf::from("/tmp/math.kproof")
        );
        assert_eq!(
            resolve_proof_path(Path::new("kernel"), None),
            PathBuf::from("kernel.kproof")
        );
        assert_eq!(
            resolve_proof_path(
                Path::new("/tmp/math.kres"),
                Some(Path::new("/opt/custom.kproof"))
            ),
            PathBuf::from("/opt/custom.kproof")
        );
    }

    #[test]
    fn test_gate_populates_verified_assoc_and_deterministic_manifest_from_default_path() {
        let (mid_cfn, mid_fp) = safe_mid_contract();
        let (xor_cfn, xor_fp) = xor_u64_assoc_contract();

        let dir = std::env::temp_dir().join(format!(
            "kres_gate_test_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&dir).unwrap();
        let src_path = dir.join("prog.kres");
        let kproof_path = dir.join("prog.kproof");
        let encoded = encode_kproof(&KproofFile {
            functions: vec![xor_fp, mid_fp],
        })
        .unwrap();
        fs::write(&kproof_path, &encoded).unwrap();

        let s1 = run_proof_gate(
            &src_path,
            None,
            &[xor_cfn.clone(), mid_cfn.clone()],
            ProofGateLimits::default(),
        )
        .unwrap();
        let s2 = run_proof_gate(
            &src_path,
            None,
            &[mid_cfn, xor_cfn],
            ProofGateLimits::default(),
        )
        .unwrap();
        let _ = fs::remove_dir_all(&dir);

        assert_eq!(s1.proof_mode, ProofMode::Verified);
        assert_eq!(s1.unverified_contracts, 0);
        assert!(s1.is_no_trap_verified("safe-mid"));
        assert!(s1.is_no_trap_verified("xor-u64"));
        assert!(!s1.is_assoc_verified("safe-mid"));
        assert!(s1.is_assoc_verified("xor-u64"));

        let m1 = format_manifest_proof_json(&s1);
        let m2 = format_manifest_proof_json(&s2);
        assert_eq!(m1, m2, "manifest JSON must be invariant to function order");
        assert!(m1.contains("\"proof_mode\": \"verified\","), "{m1}");
        assert!(m1.contains("\"unverified_contracts\": 0,"), "{m1}");
        assert!(m1.contains("\"name\": \"safe-mid\""), "{m1}");
        assert!(m1.contains("\"name\": \"xor-u64\""), "{m1}");
        assert!(m1.contains("\"associative\": true, \"identity\": 0"), "{m1}");
        assert!(m1.contains("\"verified_assoc\": [\"xor-u64\"]"), "{m1}");
        assert!(
            !m1.contains("verify_us"),
            "wall-clock timing must not leak into manifest"
        );

        let build_json = format_verify_build_json(Path::new("prog_bin"), &s1);
        assert!(build_json.contains("\"ok\": true"), "{build_json}");
        assert!(build_json.contains("\"verify_us\":"), "{build_json}");
    }

    #[test]
    fn test_unverified_none_and_i9_error_diagnostics() {
        let none_json = format_manifest_proof_json(&ProofSummary::unverified_for(&[]));
        assert!(none_json.contains("\"proof_mode\": \"none\","));
        assert!(none_json.contains("\"unverified_contracts\": 0,"));
        assert!(none_json.contains("\"verified_assoc\": []"));

        let (mid_cfn, mut mid_fp) = safe_mid_contract();
        let unv_json = format_manifest_proof_json(&ProofSummary::unverified_for(&[mid_cfn.clone()]));
        assert!(unv_json.contains("\"proof_mode\": \"unverified\","));
        assert!(unv_json.contains("\"unverified_contracts\": 1,"));

        let miss = run_proof_gate(
            Path::new("/tmp/definitely_missing_kres_12345.kres"),
            None,
            &[mid_cfn.clone()],
            ProofGateLimits::default(),
        )
        .unwrap_err();
        let miss_json = format_proof_gate_error_json(&miss);
        assert!(miss_json.contains("\"invariant\": \"I-9\""), "{miss_json}");
        assert!(
            miss_json.contains("\"kind\": \"ProofFileMissing\""),
            "{miss_json}"
        );

        let mut stale_fp = mid_fp.clone();
        stale_fp.vc_hash[0] ^= 0xFF;
        let stale = verify_contracts_against_kproof(
            &[mid_cfn.clone()],
            &KproofFile {
                functions: vec![stale_fp],
            },
            VerifyLimits::default(),
        )
        .unwrap_err();
        let stale_json = format_proof_gate_error_json(&stale);
        assert!(
            stale_json.contains("\"kind\": \"ProofHashMismatch\""),
            "{stale_json}"
        );
        assert!(
            stale_json.contains("\"symbol\": \"safe-mid\""),
            "{stale_json}"
        );

        mid_fp.obligations[0].payload[0] ^= 0xFF;
        let bad = verify_contracts_against_kproof(
            &[mid_cfn.clone()],
            &KproofFile {
                functions: vec![mid_fp],
            },
            VerifyLimits::default(),
        )
        .unwrap_err();
        let bad_json = format_proof_gate_error_json(&bad);
        assert!(bad_json.contains("\"invariant\": \"I-9\""), "{bad_json}");
        assert!(
            bad_json.contains("\"kind\": \"ProofVerificationFailed\""),
            "{bad_json}"
        );
        assert!(bad_json.contains("\"symbol\": \"safe-mid\""), "{bad_json}");

        let (mut no_nt_cfn, no_nt_fp) = xor_u64_assoc_contract();
        no_nt_cfn.no_trap = false;
        let sum = verify_contracts_against_kproof(
            &[no_nt_cfn],
            &KproofFile {
                functions: vec![no_nt_fp],
            },
            VerifyLimits::default(),
        )
        .unwrap();
        assert!(!sum.is_no_trap_verified("xor-u64"));
        assert!(!sum.is_assoc_verified("xor-u64"));
    }
}
