mod arith_prover;
mod bv_prover;

use std::fs;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::time::{Duration, Instant};

use rayon::prelude::*;

use kres_bitblast::PropId;
use kres_lang::proof_codec::{
    decode_kvc, encode_kproof, hex_hash, CodecLimits, FnVcBundle, FunctionProof, KproofFile,
    ObligKind, ObligationEntry, ObligationProof, ProofKind,
};
use kres_lang::verify::verify_obligation;

pub struct ProveConfig {
    pub input_kvc: PathBuf,
    pub output_kproof: PathBuf,
    pub z3_bin: PathBuf,
    pub cadical_bin: PathBuf,
    pub cache_dir: Option<PathBuf>,
    pub timeout: Duration,
    pub json: bool,
}

#[derive(Debug)]
pub enum ObligOutcome {
    Proved {
        proof: ObligationProof,
        cached: bool,
    },
    Counterexample {
        fn_name: String,
        oblig_idx: u16,
        oblig_kind: ObligKind,
        line: u32,
        backend: &'static str,
        model: Vec<u64>,
    },
    Failed {
        fn_name: String,
        oblig_idx: u16,
        oblig_kind: ObligKind,
        line: u32,
        reason: String,
    },
}

fn main() -> ExitCode {
    let cfg = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("error: {msg}");
            eprintln!(
                "usage: kres-prove <in.kvc> -o <out.kproof> [--z3 PATH] [--cadical PATH] \
                 [--cache-dir DIR] [--timeout-ms N] [--json]"
            );
            return ExitCode::from(2);
        }
    };

    if let Some(dir) = &cfg.cache_dir {
        let _ = fs::create_dir_all(dir);
    }

    let raw_kvc = match fs::read(&cfg.input_kvc) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: cannot read `{}`: {e}", cfg.input_kvc.display());
            return ExitCode::from(1);
        }
    };

    let kvc = match decode_kvc(&raw_kvc, CodecLimits::default()) {
        Ok(k) => k,
        Err(e) => {
            eprintln!("error: malformed .kvc `{}`: {e}", cfg.input_kvc.display());
            return ExitCode::from(1);
        }
    };

    let start = Instant::now();
    let cache_hits = AtomicUsize::new(0);
    let mut fn_proofs: Vec<FunctionProof> = Vec::with_capacity(kvc.functions.len());
    let mut failures: Vec<ObligOutcome> = Vec::new();

    for bundle in &kvc.functions {
        match prove_bundle(bundle, &cfg, &cache_hits) {
            Ok(fp) => fn_proofs.push(fp),
            Err(mut errs) => failures.append(&mut errs),
        }
    }

    if !failures.is_empty() {
        report_failures(&failures, cfg.json);
        return ExitCode::from(1);
    }

    let kproof = KproofFile {
        functions: fn_proofs,
    };
    let encoded = match encode_kproof(&kproof) {
        Ok(b) => b,
        Err(e) => {
            eprintln!("error: failed encoding .kproof: {e}");
            return ExitCode::from(1);
        }
    };

    if let Err(e) = fs::write(&cfg.output_kproof, &encoded) {
        eprintln!("error: cannot write `{}`: {e}", cfg.output_kproof.display());
        return ExitCode::from(1);
    }

    let elapsed_ms = start.elapsed().as_millis();
    let hits = cache_hits.load(Ordering::Relaxed);
    if cfg.json {
        println!(
            "{{\"ok\": true, \"output\": \"{}\", \"bytes\": {}, \"functions\": {}, \
             \"cache_hits\": {}, \"elapsed_ms\": {}}}",
            escape_json(&cfg.output_kproof.display().to_string()),
            encoded.len(),
            kproof.functions.len(),
            hits,
            elapsed_ms
        );
    } else {
        eprintln!(
            "kres-prove: verified {} fn(s) -> `{}` ({} bytes, {} cached, {} ms)",
            kproof.functions.len(),
            cfg.output_kproof.display(),
            encoded.len(),
            hits,
            elapsed_ms
        );
    }
    ExitCode::SUCCESS
}

fn prove_bundle(
    bundle: &FnVcBundle,
    cfg: &ProveConfig,
    cache_hits: &AtomicUsize,
) -> Result<FunctionProof, Vec<ObligOutcome>> {
    // Prove all obligations in parallel with Rayon; deterministic order is preserved by collect().
    let outcomes: Vec<ObligOutcome> = bundle
        .obligations
        .par_iter()
        .map(|entry| prove_single_obligation(&bundle.name, entry, cfg))
        .collect();

    let mut proofs = Vec::with_capacity(outcomes.len());
    let mut errors = Vec::new();

    for out in outcomes {
        match out {
            ObligOutcome::Proved { proof, cached } => {
                if cached {
                    cache_hits.fetch_add(1, Ordering::Relaxed);
                }
                proofs.push(proof);
            }
            fail => errors.push(fail),
        }
    }

    if !errors.is_empty() {
        return Err(errors);
    }

    Ok(FunctionProof {
        vc_hash: bundle.vc_hash,
        obligations: proofs,
    })
}

fn prove_single_obligation(
    fn_name: &str,
    entry: &ObligationEntry,
    cfg: &ProveConfig,
) -> ObligOutcome {
    // Stage 1a: Per-obligation disk cache keyed by `oblig_hash`.
    if let Some(cached) = cache_read(cfg.cache_dir.as_deref(), &entry.oblig_hash, entry.oblig_idx) {
        if verify_obligation(&entry.vc, cached.kind as u8, &cached.payload).is_ok() {
            return ObligOutcome::Proved {
                proof: cached,
                cached: true,
            };
        }
    }

    // Stage 1b: Syntactic triviality (`premise == FALSE` or `goal == TRUE`).
    if entry.vc.premise == PropId::FALSE || entry.vc.goal == PropId::TRUE {
        let proof = ObligationProof {
            oblig_idx: entry.oblig_idx,
            kind: ProofKind::Trivial,
            payload: Vec::new(),
        };
        if verify_obligation(&entry.vc, proof.kind as u8, &proof.payload).is_ok() {
            return ObligOutcome::Proved {
                proof,
                cached: false,
            };
        }
    }

    // Stage 2: Linear arithmetic (`ArithRewrite` via Rust SplitOr + Z3 Farkas).
    let mut arith_err: Option<String> = None;
    if arith_prover::is_arith_candidate(&entry.vc) {
        match arith_prover::prove_arith(entry, cfg) {
            arith_prover::ArithResult::Proved(payload) => {
                // Untrusted prover self-checks against the exact TCB verifier!
                if verify_obligation(&entry.vc, ProofKind::ArithRewrite as u8, &payload).is_ok() {
                    let proof = ObligationProof {
                        oblig_idx: entry.oblig_idx,
                        kind: ProofKind::ArithRewrite,
                        payload,
                    };
                    cache_write(cfg.cache_dir.as_deref(), &entry.oblig_hash, &proof);
                    return ObligOutcome::Proved {
                        proof,
                        cached: false,
                    };
                } else {
                    arith_err = Some("ArithRewrite failed TCB self-check; escalating".into());
                }
            }
            arith_prover::ArithResult::Counterexample(model) => {
                return ObligOutcome::Counterexample {
                    fn_name: fn_name.to_owned(),
                    oblig_idx: entry.oblig_idx,
                    oblig_kind: entry.oblig_kind,
                    line: entry.line,
                    backend: "z3-arith",
                    model,
                };
            }
            arith_prover::ArithResult::Escalate(reason) => {
                arith_err = Some(reason);
            }
        }
    }

    // Stage 4: Bitvector SAT refutation (`kres-bitblast` -> CaDiCaL binary LRAT).
    match bv_prover::prove_bv_lrat(entry, cfg) {
        bv_prover::BvResult::Proved(payload) => {
            match verify_obligation(&entry.vc, ProofKind::BvLrat as u8, &payload) {
                Ok(()) => {
                    let proof = ObligationProof {
                        oblig_idx: entry.oblig_idx,
                        kind: ProofKind::BvLrat,
                        payload,
                    };
                    cache_write(cfg.cache_dir.as_deref(), &entry.oblig_hash, &proof);
                    ObligOutcome::Proved {
                        proof,
                        cached: false,
                    }
                }
                Err(e) => ObligOutcome::Failed {
                    fn_name: fn_name.to_owned(),
                    oblig_idx: entry.oblig_idx,
                    oblig_kind: entry.oblig_kind,
                    line: entry.line,
                    reason: format!("BvLrat failed TCB self-check: {e:?}"),
                },
            }
        }
        bv_prover::BvResult::Counterexample(model) => ObligOutcome::Counterexample {
            fn_name: fn_name.to_owned(),
            oblig_idx: entry.oblig_idx,
            oblig_kind: entry.oblig_kind,
            line: entry.line,
            backend: "cadical-bv",
            model,
        },
        bv_prover::BvResult::Error(bv_err) => {
            let reason = match arith_err {
                Some(ae) => format!("arith: {ae}; bv: {bv_err}"),
                None => bv_err,
            };
            ObligOutcome::Failed {
                fn_name: fn_name.to_owned(),
                oblig_idx: entry.oblig_idx,
                oblig_kind: entry.oblig_kind,
                line: entry.line,
                reason,
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Per-Obligation Disk Cache (`<cache_dir>/<oblig_hash>.obp`: [kind: u8 | payload])
// ---------------------------------------------------------------------------

fn cache_read(dir: Option<&Path>, hash: &[u8; 32], oblig_idx: u16) -> Option<ObligationProof> {
    let path = dir?.join(format!("{}.obp", hex_hash(hash)));
    let bytes = fs::read(path).ok()?;
    let (&tag, payload) = bytes.split_first()?;
    let kind = ProofKind::from_u8(tag)?;
    Some(ObligationProof {
        oblig_idx,
        kind,
        payload: payload.to_vec(),
    })
}

fn cache_write(dir: Option<&Path>, hash: &[u8; 32], proof: &ObligationProof) {
    let Some(dir) = dir else { return };
    let path = dir.join(format!("{}.obp", hex_hash(hash)));
    let tmp = dir.join(format!("{}.{}.tmp", hex_hash(hash), std::process::id()));
    let mut buf = Vec::with_capacity(1 + proof.payload.len());
    buf.push(proof.kind as u8);
    buf.extend_from_slice(&proof.payload);
    if fs::write(&tmp, &buf).is_ok() {
        let _ = fs::rename(&tmp, &path);
    }
}

// ---------------------------------------------------------------------------
// CLI Parsing & Diagnostic Output
// ---------------------------------------------------------------------------

fn parse_args() -> Result<ProveConfig, String> {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let mut input: Option<PathBuf> = None;
    let mut output: Option<PathBuf> = None;
    let mut z3_bin = PathBuf::from("z3");
    let mut cadical_bin = PathBuf::from("cadical");
    let mut cache_dir: Option<PathBuf> = None;
    let mut timeout_ms: u64 = 5_000;
    let mut json = false;

    let mut i = 0;
    while i < args.len() {
        match args[i].as_str() {
            "-o" | "--output" => {
                i += 1;
                output = Some(PathBuf::from(args.get(i).ok_or("missing path after -o")?));
            }
            "--z3" => {
                i += 1;
                z3_bin = PathBuf::from(args.get(i).ok_or("missing path after --z3")?);
            }
            "--cadical" => {
                i += 1;
                cadical_bin = PathBuf::from(args.get(i).ok_or("missing path after --cadical")?);
            }
            "--cache-dir" => {
                i += 1;
                cache_dir = Some(PathBuf::from(
                    args.get(i).ok_or("missing dir after --cache-dir")?,
                ));
            }
            "--timeout-ms" => {
                i += 1;
                timeout_ms = args
                    .get(i)
                    .ok_or("missing value after --timeout-ms")?
                    .parse()
                    .map_err(|_| "invalid --timeout-ms integer")?;
            }
            "--json" => json = true,
            flag if flag.starts_with('-') => return Err(format!("unknown flag `{flag}`")),
            pos => {
                if input.is_none() {
                    input = Some(PathBuf::from(pos));
                } else {
                    return Err(format!("unexpected positional argument `{pos}`"));
                }
            }
        }
        i += 1;
    }

    let input_kvc = input.ok_or("missing <in.kvc> input path")?;
    let output_kproof = output.unwrap_or_else(|| input_kvc.with_extension("kproof"));

    Ok(ProveConfig {
        input_kvc,
        output_kproof,
        z3_bin,
        cadical_bin,
        cache_dir,
        timeout: Duration::from_millis(timeout_ms),
        json,
    })
}

fn report_failures(failures: &[ObligOutcome], json: bool) {
    if !json {
        for f in failures {
            match f {
                ObligOutcome::Counterexample {
                    fn_name,
                    oblig_idx,
                    oblig_kind,
                    line,
                    backend,
                    model,
                } => {
                    eprintln!(
                        "COUNTEREXAMPLE [{backend}] fn `{fn_name}` line {line} oblig #{oblig_idx} \
                         ({oblig_kind:?}): syms = {model:?}"
                    );
                }
                ObligOutcome::Failed {
                    fn_name,
                    oblig_idx,
                    oblig_kind,
                    line,
                    reason,
                } => {
                    eprintln!(
                        "FAILED fn `{fn_name}` line {line} oblig #{oblig_idx} ({oblig_kind:?}): {reason}"
                    );
                }
                ObligOutcome::Proved { .. } => {}
            }
        }
        return;
    }

    let mut out = String::from("{\"ok\": false, \"failures\": [");
    for (idx, f) in failures.iter().enumerate() {
        if idx > 0 {
            out.push(',');
        }
        match f {
            ObligOutcome::Counterexample {
                fn_name,
                oblig_idx,
                oblig_kind,
                line,
                backend,
                model,
            } => {
                let syms: Vec<String> = model
                    .iter()
                    .enumerate()
                    .map(|(i, v)| format!("\"s{i}\": {v}"))
                    .collect();
                out.push_str(&format!(
                    "{{\"status\": \"counterexample\", \"fn\": \"{}\", \"oblig_idx\": {oblig_idx}, \
                     \"kind\": \"{oblig_kind:?}\", \"line\": {line}, \"backend\": \"{backend}\", \
                     \"counterexample\": {{{}}}}}",
                    escape_json(fn_name),
                    syms.join(", ")
                ));
            }
            ObligOutcome::Failed {
                fn_name,
                oblig_idx,
                oblig_kind,
                line,
                reason,
            } => {
                out.push_str(&format!(
                    "{{\"status\": \"error\", \"fn\": \"{}\", \"oblig_idx\": {oblig_idx}, \
                     \"kind\": \"{oblig_kind:?}\", \"line\": {line}, \"reason\": \"{}\"}}",
                    escape_json(fn_name),
                    escape_json(reason)
                ));
            }
            ObligOutcome::Proved { .. } => {}
        }
    }
    out.push_str("]}");
    println!("{out}");
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace('\n', "\\n")
}
