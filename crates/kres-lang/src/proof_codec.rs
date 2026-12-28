//! Zero-dependency binary codec for `.kvc` (`KVCC`) and `.kproof` (`KPRF`) files,
//! plus canonical post-order obligation normalization and SHA-256 `vc_hash`.
//!
//! Shared between `kres` (TCB) and `kres-prove` (offline prover). Line numbers
//! and function names are stored as metadata only and excluded from `oblig_hash`
//! and `vc_hash`, so comments, formatting, and local renamings never bust proofs.

use std::collections::HashMap;
use std::fmt;

use kres_bitblast::{CmpOp, ObligationVc, Prop, PropId, SsaId, Term, TermId};

pub const KVC_MAGIC: [u8; 4] = *b"KVCC";
pub const KPROOF_MAGIC: [u8; 4] = *b"KPRF";
pub const FORMAT_VERSION: u16 = 1;

const DOMAIN_OBLIG_V1: &[u8] = b"KRES-OBLIG-V1\0";
const DOMAIN_VC_V1: &[u8] = b"KRES-VC-V1\0";

// ---------------------------------------------------------------------------
// Shared Wire Enums & Structs
// ---------------------------------------------------------------------------

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ObligKind {
    TrapAddOverflow = 0,
    TrapSubUnderflow = 1,
    TrapMulOverflow = 2,
    TrapDivByZero = 3,
    TrapShiftRange = 4,
    TrapFuelExhausted = 5,
    TrapEnumTagRange = 6,
    CalleeRequires = 7,
    LoopInvInit = 8,
    LoopInvPreserve = 9,
    Ensures = 10,
    Associative = 11,
    Identity = 12,
    LaneRange = 13,
}

impl ObligKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0 => Some(Self::TrapAddOverflow),
            1 => Some(Self::TrapSubUnderflow),
            2 => Some(Self::TrapMulOverflow),
            3 => Some(Self::TrapDivByZero),
            4 => Some(Self::TrapShiftRange),
            5 => Some(Self::TrapFuelExhausted),
            6 => Some(Self::TrapEnumTagRange),
            7 => Some(Self::CalleeRequires),
            8 => Some(Self::LoopInvInit),
            9 => Some(Self::LoopInvPreserve),
            10 => Some(Self::Ensures),
            11 => Some(Self::Associative),
            12 => Some(Self::Identity),
            13 => Some(Self::LaneRange),
            _ => None,
        }
    }
}

#[repr(u8)]
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ProofKind {
    Trivial = 0x00,
    ArithRewrite = 0x01,
    BvLrat = 0x02,
}

impl ProofKind {
    pub fn from_u8(v: u8) -> Option<Self> {
        match v {
            0x00 => Some(Self::Trivial),
            0x01 => Some(Self::ArithRewrite),
            0x02 => Some(Self::BvLrat),
            _ => None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct ObligationEntry {
    pub oblig_idx: u16,
    pub oblig_kind: ObligKind,
    pub line: u32,
    pub oblig_hash: [u8; 32],
    pub vc: ObligationVc,
}

#[derive(Clone, Debug)]
pub struct FnVcBundle {
    pub name: String,
    pub vc_hash: [u8; 32],
    pub obligations: Vec<ObligationEntry>,
}

#[derive(Clone, Debug)]
pub struct KvcFile {
    pub functions: Vec<FnVcBundle>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ObligationProof {
    pub oblig_idx: u16,
    pub kind: ProofKind,
    pub payload: Vec<u8>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct FunctionProof {
    pub vc_hash: [u8; 32],
    pub obligations: Vec<ObligationProof>,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct KproofFile {
    pub functions: Vec<FunctionProof>,
}

/// Hard decoding limits protecting `kres` from malformed or hostile files.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct CodecLimits {
    pub max_functions: usize,
    pub max_obligations_per_fn: usize,
    pub max_name_len: usize,
    pub max_terms: usize,
    pub max_props: usize,
    pub max_syms: u32,
    pub max_ast_depth: u16,
    pub max_payload_bytes: usize,
    pub max_total_payload_bytes: usize,
}

impl Default for CodecLimits {
    fn default() -> Self {
        Self {
            max_functions: 4_096,
            max_obligations_per_fn: 1_024,
            max_name_len: 256,
            max_terms: 65_536,
            max_props: 65_536,
            max_syms: 16_384,
            max_ast_depth: 512,
            max_payload_bytes: 4 * 1024 * 1024,
            max_total_payload_bytes: 32 * 1024 * 1024,
        }
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CodecError {
    UnexpectedEof,
    BadMagic([u8; 4]),
    UnsupportedVersion(u16),
    NonZeroHeaderField,
    TrailingBytes(usize),
    LimitExceeded(&'static str),
    InvalidUtf8,
    UnknownObligKind(u8),
    UnknownProofKind(u8),
    UnknownTermTag(u8),
    UnknownPropTag(u8),
    UnknownCmpOp(u8),
    BadSymId(u32),
    BadTermId(u32),
    BadPropId(u32),
    InvalidBaseProps,
    AstDepthExceeded,
    NonSequentialObligIdx { expected: u16, got: u16 },
    ObligHashMismatch { fn_idx: usize, oblig_idx: u16 },
    VcHashMismatch { fn_idx: usize },
    CountOverflow(&'static str),
}

impl fmt::Display for CodecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CodecError {}

// ---------------------------------------------------------------------------
// Canonical Post-Order Normalization & SHA-256 `vc_hash`
// ---------------------------------------------------------------------------

/// Rewrites an obligation into a unique canonical post-order form:
/// - unreachable terms, props, and `SsaId`s are dropped;
/// - reachable `SsaId`s are alpha-renumbered `0, 1, ...` in first-visit order;
/// - identical subterms/subprops are deduplicated (hash-consed);
/// - `PropId::TRUE` (0) and `PropId::FALSE` (1) remain pinned at indices 0 and 1.
pub fn canonicalize_obligation(
    raw: &ObligationVc,
    max_depth: u16,
) -> Result<ObligationVc, CodecError> {
    let mut norm = Canonicalizer {
        raw,
        max_depth,
        sym_map: vec![None; raw.sym_count as usize],
        next_sym: 0,
        term_memo: vec![None; raw.terms.len()],
        prop_memo: vec![None; raw.props.len()],
        term_intern: HashMap::new(),
        prop_intern: HashMap::new(),
        out_terms: Vec::new(),
        out_props: vec![Prop::True, Prop::False],
    };
    norm.prop_intern.insert(Prop::True, PropId::TRUE);
    norm.prop_intern.insert(Prop::False, PropId::FALSE);

    let premise = norm.visit_prop(raw.premise, 0)?;
    let goal = norm.visit_prop(raw.goal, 0)?;

    Ok(ObligationVc {
        sym_count: norm.next_sym,
        terms: norm.out_terms,
        props: norm.out_props,
        premise,
        goal,
    })
}

struct Canonicalizer<'a> {
    raw: &'a ObligationVc,
    max_depth: u16,
    sym_map: Vec<Option<SsaId>>,
    next_sym: u32,
    term_memo: Vec<Option<TermId>>,
    prop_memo: Vec<Option<PropId>>,
    term_intern: HashMap<Term, TermId>,
    prop_intern: HashMap<Prop, PropId>,
    out_terms: Vec<Term>,
    out_props: Vec<Prop>,
}

impl<'a> Canonicalizer<'a> {
    fn intern_term(&mut self, t: Term) -> TermId {
        if let Some(&id) = self.term_intern.get(&t) {
            return id;
        }
        let id = TermId(self.out_terms.len() as u32);
        self.out_terms.push(t);
        self.term_intern.insert(t, id);
        id
    }

    fn intern_prop(&mut self, p: Prop) -> PropId {
        if let Some(&id) = self.prop_intern.get(&p) {
            return id;
        }
        let id = PropId(self.out_props.len() as u32);
        self.out_props.push(p);
        self.prop_intern.insert(p, id);
        id
    }

    fn visit_sym(&mut self, id: SsaId) -> Result<SsaId, CodecError> {
        let slot = self
            .sym_map
            .get_mut(id.0 as usize)
            .ok_or(CodecError::BadSymId(id.0))?;
        if let Some(mapped) = *slot {
            return Ok(mapped);
        }
        let fresh = SsaId(self.next_sym);
        self.next_sym += 1;
        *slot = Some(fresh);
        Ok(fresh)
    }

    fn visit_term(&mut self, id: TermId, depth: u16) -> Result<TermId, CodecError> {
        if depth > self.max_depth {
            return Err(CodecError::AstDepthExceeded);
        }
        let idx = id.0 as usize;
        if idx >= self.raw.terms.len() {
            return Err(CodecError::BadTermId(id.0));
        }
        if let Some(cached) = self.term_memo[idx] {
            return Ok(cached);
        }

        let d = depth + 1;
        let rebuilt = match self.raw.terms[idx] {
            Term::Const(v) => Term::Const(v),
            Term::Sym(s) => Term::Sym(self.visit_sym(s)?),
            Term::Add(a, b) => Term::Add(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::Sub(a, b) => Term::Sub(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::Mul(a, b) => Term::Mul(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::Div(a, b) => Term::Div(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::Rem(a, b) => Term::Rem(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::BitAnd(a, b) => Term::BitAnd(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::BitOr(a, b) => Term::BitOr(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::BitXor(a, b) => Term::BitXor(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::Shl(a, b) => Term::Shl(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::Shr(a, b) => Term::Shr(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::AddU32(a, b) => Term::AddU32(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::RolU32(a, b) => Term::RolU32(self.visit_term(a, d)?, self.visit_term(b, d)?),
            Term::Ite(c, t, e) => Term::Ite(
                self.visit_prop(c, d)?,
                self.visit_term(t, d)?,
                self.visit_term(e, d)?,
            ),
        };

        let out_id = self.intern_term(rebuilt);
        self.term_memo[idx] = Some(out_id);
        Ok(out_id)
    }

    fn visit_prop(&mut self, id: PropId, depth: u16) -> Result<PropId, CodecError> {
        if depth > self.max_depth {
            return Err(CodecError::AstDepthExceeded);
        }
        let idx = id.0 as usize;
        if idx >= self.raw.props.len() {
            return Err(CodecError::BadPropId(id.0));
        }
        if let Some(cached) = self.prop_memo[idx] {
            return Ok(cached);
        }

        let d = depth + 1;
        let rebuilt = match self.raw.props[idx] {
            Prop::True => Prop::True,
            Prop::False => Prop::False,
            Prop::Cmp(op, a, b) => Prop::Cmp(op, self.visit_term(a, d)?, self.visit_term(b, d)?),
            Prop::NoAddOverflow(a, b) => {
                Prop::NoAddOverflow(self.visit_term(a, d)?, self.visit_term(b, d)?)
            }
            Prop::NoSubUnderflow(a, b) => {
                Prop::NoSubUnderflow(self.visit_term(a, d)?, self.visit_term(b, d)?)
            }
            Prop::NoMulOverflow(a, b) => {
                Prop::NoMulOverflow(self.visit_term(a, d)?, self.visit_term(b, d)?)
            }
            Prop::InShiftRange(s) => Prop::InShiftRange(self.visit_term(s, d)?),
            Prop::Not(p) => Prop::Not(self.visit_prop(p, d)?),
            Prop::And(a, b) => Prop::And(self.visit_prop(a, d)?, self.visit_prop(b, d)?),
            Prop::Or(a, b) => Prop::Or(self.visit_prop(a, d)?, self.visit_prop(b, d)?),
            Prop::Implies(a, b) => Prop::Implies(self.visit_prop(a, d)?, self.visit_prop(b, d)?),
        };

        let out_id = self.intern_prop(rebuilt);
        self.prop_memo[idx] = Some(out_id);
        Ok(out_id)
    }
}

/// Computes the canonical per-obligation SHA-256 cache key over a normalized `ObligationVc`.
pub fn compute_oblig_hash(kind: ObligKind, canon_vc: &ObligationVc) -> [u8; 32] {
    let mut buf = Vec::with_capacity(64 + canon_vc.terms.len() * 9 + canon_vc.props.len() * 9);
    buf.extend_from_slice(DOMAIN_OBLIG_V1);
    buf.push(kind as u8);
    encode_vc_body(&mut buf, canon_vc);
    sha256(&buf)
}

/// Computes the function-level `vc_hash` from its ordered obligation hashes.
pub fn compute_vc_hash(oblig_hashes: &[[u8; 32]]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(DOMAIN_VC_V1);
    h.update(&(oblig_hashes.len() as u32).to_le_bytes());
    for oh in oblig_hashes {
        h.update(oh);
    }
    h.finalize()
}

/// Builds a canonicalized, hashed `FnVcBundle` directly from VC-Gen output.
pub fn build_fn_vc_bundle(
    name: impl Into<String>,
    raw_obligations: &[(ObligKind, u32, &ObligationVc)],
    max_depth: u16,
) -> Result<FnVcBundle, CodecError> {
    if raw_obligations.len() > u16::MAX as usize {
        return Err(CodecError::CountOverflow("oblig_count"));
    }
    let mut entries = Vec::with_capacity(raw_obligations.len());
    let mut hashes = Vec::with_capacity(raw_obligations.len());

    for (idx, &(kind, line, raw_vc)) in raw_obligations.iter().enumerate() {
        let vc = canonicalize_obligation(raw_vc, max_depth)?;
        let oblig_hash = compute_oblig_hash(kind, &vc);
        hashes.push(oblig_hash);
        entries.push(ObligationEntry {
            oblig_idx: idx as u16,
            oblig_kind: kind,
            line,
            oblig_hash,
            vc,
        });
    }

    let vc_hash = compute_vc_hash(&hashes);
    Ok(FnVcBundle {
        name: name.into(),
        vc_hash,
        obligations: entries,
    })
}

// ---------------------------------------------------------------------------
// `.kvc` Binary Encoder / Decoder
// ---------------------------------------------------------------------------

pub fn encode_kvc(file: &KvcFile) -> Result<Vec<u8>, CodecError> {
    let fn_count = u32::try_from(file.functions.len())
        .map_err(|_| CodecError::CountOverflow("fn_count"))?;
    let mut out = Vec::with_capacity(256);

    // 16-byte header
    out.extend_from_slice(&KVC_MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // flags
    out.extend_from_slice(&fn_count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved

    for f in &file.functions {
        let name_bytes = f.name.as_bytes();
        let name_len = u16::try_from(name_bytes.len())
            .map_err(|_| CodecError::CountOverflow("name_len"))?;
        let oblig_count = u16::try_from(f.obligations.len())
            .map_err(|_| CodecError::CountOverflow("oblig_count"))?;

        out.extend_from_slice(&name_len.to_le_bytes());
        out.extend_from_slice(name_bytes);
        out.extend_from_slice(&f.vc_hash);
        out.extend_from_slice(&oblig_count.to_le_bytes());

        for (i, ob) in f.obligations.iter().enumerate() {
            if ob.oblig_idx != i as u16 {
                return Err(CodecError::NonSequentialObligIdx {
                    expected: i as u16,
                    got: ob.oblig_idx,
                });
            }
            out.extend_from_slice(&ob.oblig_idx.to_le_bytes());
            out.push(ob.oblig_kind as u8);
            out.extend_from_slice(&ob.line.to_le_bytes());
            out.extend_from_slice(&ob.oblig_hash);
            encode_vc_body(&mut out, &ob.vc);
        }
    }
    Ok(out)
}

pub fn decode_kvc(bytes: &[u8], limits: CodecLimits) -> Result<KvcFile, CodecError> {
    let mut r = BinReader::new(bytes);

    let magic = r.read_array::<4>()?;
    if magic != KVC_MAGIC {
        return Err(CodecError::BadMagic(magic));
    }
    let version = r.read_u16()?;
    if version != FORMAT_VERSION {
        return Err(CodecError::UnsupportedVersion(version));
    }
    let flags = r.read_u16()?;
    let fn_count = r.read_u32()? as usize;
    let reserved = r.read_u32()?;
    if flags != 0 || reserved != 0 {
        return Err(CodecError::NonZeroHeaderField);
    }
    if fn_count > limits.max_functions {
        return Err(CodecError::LimitExceeded("max_functions"));
    }

    let mut functions = Vec::with_capacity(fn_count);
    for fn_idx in 0..fn_count {
        let name_len = r.read_u16()? as usize;
        if name_len > limits.max_name_len {
            return Err(CodecError::LimitExceeded("max_name_len"));
        }
        let name_slice = r.read_slice(name_len)?;
        let name = std::str::from_utf8(name_slice)
            .map_err(|_| CodecError::InvalidUtf8)?
            .to_owned();

        let vc_hash = r.read_array::<32>()?;
        let oblig_count = r.read_u16()? as usize;
        if oblig_count > limits.max_obligations_per_fn {
            return Err(CodecError::LimitExceeded("max_obligations_per_fn"));
        }

        let mut obligations = Vec::with_capacity(oblig_count);
        let mut oblig_hashes = Vec::with_capacity(oblig_count);

        for i in 0..oblig_count {
            let oblig_idx = r.read_u16()?;
            if oblig_idx != i as u16 {
                return Err(CodecError::NonSequentialObligIdx {
                    expected: i as u16,
                    got: oblig_idx,
                });
            }
            let raw_kind = r.read_u8()?;
            let oblig_kind = ObligKind::from_u8(raw_kind)
                .ok_or(CodecError::UnknownObligKind(raw_kind))?;
            let line = r.read_u32()?;
            let oblig_hash = r.read_array::<32>()?;
            let vc = decode_vc_body(&mut r, limits)?;

            // Verify cryptographic integrity of the decoded obligation.
            if compute_oblig_hash(oblig_kind, &vc) != oblig_hash {
                return Err(CodecError::ObligHashMismatch { fn_idx, oblig_idx });
            }

            oblig_hashes.push(oblig_hash);
            obligations.push(ObligationEntry {
                oblig_idx,
                oblig_kind,
                line,
                oblig_hash,
                vc,
            });
        }

        if compute_vc_hash(&oblig_hashes) != vc_hash {
            return Err(CodecError::VcHashMismatch { fn_idx });
        }

        functions.push(FnVcBundle {
            name,
            vc_hash,
            obligations,
        });
    }

    if r.remaining() != 0 {
        return Err(CodecError::TrailingBytes(r.remaining()));
    }
    Ok(KvcFile { functions })
}

// ---------------------------------------------------------------------------
// `.kproof` Binary Encoder / Decoder
// ---------------------------------------------------------------------------

pub fn encode_kproof(file: &KproofFile) -> Result<Vec<u8>, CodecError> {
    let fn_count = u32::try_from(file.functions.len())
        .map_err(|_| CodecError::CountOverflow("fn_count"))?;
    let mut out = Vec::with_capacity(256);

    // 16-byte header
    out.extend_from_slice(&KPROOF_MAGIC);
    out.extend_from_slice(&FORMAT_VERSION.to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes()); // flags
    out.extend_from_slice(&fn_count.to_le_bytes());
    out.extend_from_slice(&0u32.to_le_bytes()); // reserved

    for f in &file.functions {
        let oblig_count = u16::try_from(f.obligations.len())
            .map_err(|_| CodecError::CountOverflow("oblig_count"))?;
        out.extend_from_slice(&f.vc_hash);
        out.extend_from_slice(&oblig_count.to_le_bytes());

        for (i, ob) in f.obligations.iter().enumerate() {
            if ob.oblig_idx != i as u16 {
                return Err(CodecError::NonSequentialObligIdx {
                    expected: i as u16,
                    got: ob.oblig_idx,
                });
            }
            let byte_len = u32::try_from(ob.payload.len())
                .map_err(|_| CodecError::CountOverflow("payload_len"))?;
            out.extend_from_slice(&ob.oblig_idx.to_le_bytes());
            out.push(ob.kind as u8);
            out.extend_from_slice(&byte_len.to_le_bytes());
            out.extend_from_slice(&ob.payload);
        }
    }
    Ok(out)
}

pub fn decode_kproof(bytes: &[u8], limits: CodecLimits) -> Result<KproofFile, CodecError> {
    let mut r = BinReader::new(bytes);

    let magic = r.read_array::<4>()?;
    if magic != KPROOF_MAGIC {
        return Err(CodecError::BadMagic(magic));
    }
    let version = r.read_u16()?;
    if version != FORMAT_VERSION {
        return Err(CodecError::UnsupportedVersion(version));
    }
    let flags = r.read_u16()?;
    let fn_count = r.read_u32()? as usize;
    let reserved = r.read_u32()?;
    if flags != 0 || reserved != 0 {
        return Err(CodecError::NonZeroHeaderField);
    }
    if fn_count > limits.max_functions {
        return Err(CodecError::LimitExceeded("max_functions"));
    }

    let mut total_payload: usize = 0;
    let mut functions = Vec::with_capacity(fn_count);

    for _ in 0..fn_count {
        let vc_hash = r.read_array::<32>()?;
        let oblig_count = r.read_u16()? as usize;
        if oblig_count > limits.max_obligations_per_fn {
            return Err(CodecError::LimitExceeded("max_obligations_per_fn"));
        }

        let mut obligations = Vec::with_capacity(oblig_count);
        for i in 0..oblig_count {
            let oblig_idx = r.read_u16()?;
            if oblig_idx != i as u16 {
                return Err(CodecError::NonSequentialObligIdx {
                    expected: i as u16,
                    got: oblig_idx,
                });
            }
            let raw_kind = r.read_u8()?;
            let kind = ProofKind::from_u8(raw_kind)
                .ok_or(CodecError::UnknownProofKind(raw_kind))?;
            let byte_len = r.read_u32()? as usize;
            if byte_len > limits.max_payload_bytes {
                return Err(CodecError::LimitExceeded("max_payload_bytes"));
            }
            total_payload = total_payload
                .checked_add(byte_len)
                .ok_or(CodecError::LimitExceeded("max_total_payload_bytes"))?;
            if total_payload > limits.max_total_payload_bytes {
                return Err(CodecError::LimitExceeded("max_total_payload_bytes"));
            }
            let payload = r.read_slice(byte_len)?.to_vec();
            obligations.push(ObligationProof {
                oblig_idx,
                kind,
                payload,
            });
        }
        functions.push(FunctionProof {
            vc_hash,
            obligations,
        });
    }

    if r.remaining() != 0 {
        return Err(CodecError::TrailingBytes(r.remaining()));
    }
    Ok(KproofFile { functions })
}

// ---------------------------------------------------------------------------
// Term / Prop Wire Encoding (Shared by `.kvc` and `compute_oblig_hash`)
// ---------------------------------------------------------------------------

fn encode_cmp(op: CmpOp) -> u8 {
    match op {
        CmpOp::Eq => 0,
        CmpOp::Ne => 1,
        CmpOp::Lt => 2,
        CmpOp::Le => 3,
        CmpOp::Gt => 4,
        CmpOp::Ge => 5,
    }
}

fn decode_cmp(b: u8) -> Result<CmpOp, CodecError> {
    match b {
        0 => Ok(CmpOp::Eq),
        1 => Ok(CmpOp::Ne),
        2 => Ok(CmpOp::Lt),
        3 => Ok(CmpOp::Le),
        4 => Ok(CmpOp::Gt),
        5 => Ok(CmpOp::Ge),
        other => Err(CodecError::UnknownCmpOp(other)),
    }
}

fn encode_vc_body(out: &mut Vec<u8>, vc: &ObligationVc) {
    out.extend_from_slice(&vc.sym_count.to_le_bytes());
    out.extend_from_slice(&(vc.terms.len() as u32).to_le_bytes());
    for t in &vc.terms {
        match *t {
            Term::Const(v) => {
                out.push(0x00);
                out.extend_from_slice(&v.to_le_bytes());
            }
            Term::Sym(SsaId(s)) => {
                out.push(0x01);
                out.extend_from_slice(&s.to_le_bytes());
            }
            Term::Add(a, b) => push_bin(out, 0x02, a.0, b.0),
            Term::Sub(a, b) => push_bin(out, 0x03, a.0, b.0),
            Term::Mul(a, b) => push_bin(out, 0x04, a.0, b.0),
            Term::Div(a, b) => push_bin(out, 0x05, a.0, b.0),
            Term::Rem(a, b) => push_bin(out, 0x06, a.0, b.0),
            Term::BitAnd(a, b) => push_bin(out, 0x07, a.0, b.0),
            Term::BitOr(a, b) => push_bin(out, 0x08, a.0, b.0),
            Term::BitXor(a, b) => push_bin(out, 0x09, a.0, b.0),
            Term::Shl(a, b) => push_bin(out, 0x0A, a.0, b.0),
            Term::Shr(a, b) => push_bin(out, 0x0B, a.0, b.0),
            Term::AddU32(a, b) => push_bin(out, 0x0C, a.0, b.0),
            Term::RolU32(a, b) => push_bin(out, 0x0D, a.0, b.0),
            Term::Ite(c, th, el) => {
                out.push(0x0E);
                out.extend_from_slice(&c.0.to_le_bytes());
                out.extend_from_slice(&th.0.to_le_bytes());
                out.extend_from_slice(&el.0.to_le_bytes());
            }
        }
    }

    out.extend_from_slice(&(vc.props.len() as u32).to_le_bytes());
    for p in &vc.props {
        match *p {
            Prop::True => out.push(0x00),
            Prop::False => out.push(0x01),
            Prop::Cmp(op, a, b) => {
                out.push(0x02);
                out.push(encode_cmp(op));
                out.extend_from_slice(&a.0.to_le_bytes());
                out.extend_from_slice(&b.0.to_le_bytes());
            }
            Prop::NoAddOverflow(a, b) => push_bin(out, 0x03, a.0, b.0),
            Prop::NoSubUnderflow(a, b) => push_bin(out, 0x04, a.0, b.0),
            Prop::NoMulOverflow(a, b) => push_bin(out, 0x05, a.0, b.0),
            Prop::InShiftRange(s) => {
                out.push(0x06);
                out.extend_from_slice(&s.0.to_le_bytes());
            }
            Prop::Not(p_id) => {
                out.push(0x07);
                out.extend_from_slice(&p_id.0.to_le_bytes());
            }
            Prop::And(a, b) => push_bin(out, 0x08, a.0, b.0),
            Prop::Or(a, b) => push_bin(out, 0x09, a.0, b.0),
            Prop::Implies(a, b) => push_bin(out, 0x0A, a.0, b.0),
        }
    }

    out.extend_from_slice(&vc.premise.0.to_le_bytes());
    out.extend_from_slice(&vc.goal.0.to_le_bytes());
}

#[inline]
fn push_bin(out: &mut Vec<u8>, tag: u8, a: u32, b: u32) {
    out.push(tag);
    out.extend_from_slice(&a.to_le_bytes());
    out.extend_from_slice(&b.to_le_bytes());
}

fn decode_vc_body(r: &mut BinReader<'_>, limits: CodecLimits) -> Result<ObligationVc, CodecError> {
    let sym_count = r.read_u32()?;
    if sym_count > limits.max_syms {
        return Err(CodecError::LimitExceeded("max_syms"));
    }

    let term_count = r.read_u32()? as usize;
    if term_count > limits.max_terms {
        return Err(CodecError::LimitExceeded("max_terms"));
    }
    let mut terms = Vec::with_capacity(term_count);
    for _ in 0..term_count {
        let tag = r.read_u8()?;
        let t = match tag {
            0x00 => Term::Const(r.read_u64()?),
            0x01 => Term::Sym(SsaId(r.read_u32()?)),
            0x02 => Term::Add(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x03 => Term::Sub(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x04 => Term::Mul(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x05 => Term::Div(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x06 => Term::Rem(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x07 => Term::BitAnd(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x08 => Term::BitOr(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x09 => Term::BitXor(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x0A => Term::Shl(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x0B => Term::Shr(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x0C => Term::AddU32(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x0D => Term::RolU32(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x0E => Term::Ite(
                PropId(r.read_u32()?),
                TermId(r.read_u32()?),
                TermId(r.read_u32()?),
            ),
            other => return Err(CodecError::UnknownTermTag(other)),
        };
        terms.push(t);
    }

    let prop_count = r.read_u32()? as usize;
    if prop_count > limits.max_props {
        return Err(CodecError::LimitExceeded("max_props"));
    }
    let mut props = Vec::with_capacity(prop_count);
    for _ in 0..prop_count {
        let tag = r.read_u8()?;
        let p = match tag {
            0x00 => Prop::True,
            0x01 => Prop::False,
            0x02 => {
                let op = decode_cmp(r.read_u8()?)?;
                Prop::Cmp(op, TermId(r.read_u32()?), TermId(r.read_u32()?))
            }
            0x03 => Prop::NoAddOverflow(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x04 => Prop::NoSubUnderflow(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x05 => Prop::NoMulOverflow(TermId(r.read_u32()?), TermId(r.read_u32()?)),
            0x06 => Prop::InShiftRange(TermId(r.read_u32()?)),
            0x07 => Prop::Not(PropId(r.read_u32()?)),
            0x08 => Prop::And(PropId(r.read_u32()?), PropId(r.read_u32()?)),
            0x09 => Prop::Or(PropId(r.read_u32()?), PropId(r.read_u32()?)),
            0x0A => Prop::Implies(PropId(r.read_u32()?), PropId(r.read_u32()?)),
            other => return Err(CodecError::UnknownPropTag(other)),
        };
        props.push(p);
    }

    let premise = PropId(r.read_u32()?);
    let goal = PropId(r.read_u32()?);

    let vc = ObligationVc {
        sym_count,
        terms,
        props,
        premise,
        goal,
    };
    validate_vc_indices(&vc)?;
    Ok(vc)
}

fn validate_vc_indices(vc: &ObligationVc) -> Result<(), CodecError> {
    if vc.props.len() < 2 || vc.props[0] != Prop::True || vc.props[1] != Prop::False {
        return Err(CodecError::InvalidBaseProps);
    }
    let check_t = |id: TermId| -> Result<(), CodecError> {
        if (id.0 as usize) < vc.terms.len() {
            Ok(())
        } else {
            Err(CodecError::BadTermId(id.0))
        }
    };
    let check_p = |id: PropId| -> Result<(), CodecError> {
        if (id.0 as usize) < vc.props.len() {
            Ok(())
        } else {
            Err(CodecError::BadPropId(id.0))
        }
    };

    for t in &vc.terms {
        match *t {
            Term::Const(_) => {}
            Term::Sym(SsaId(s)) => {
                if s >= vc.sym_count {
                    return Err(CodecError::BadSymId(s));
                }
            }
            Term::Add(a, b)
            | Term::Sub(a, b)
            | Term::Mul(a, b)
            | Term::Div(a, b)
            | Term::Rem(a, b)
            | Term::BitAnd(a, b)
            | Term::BitOr(a, b)
            | Term::BitXor(a, b)
            | Term::Shl(a, b)
            | Term::Shr(a, b)
            | Term::AddU32(a, b)
            | Term::RolU32(a, b) => {
                check_t(a)?;
                check_t(b)?;
            }
            Term::Ite(c, th, el) => {
                check_p(c)?;
                check_t(th)?;
                check_t(el)?;
            }
        }
    }

    for p in &vc.props {
        match *p {
            Prop::True | Prop::False => {}
            Prop::Cmp(_, a, b)
            | Prop::NoAddOverflow(a, b)
            | Prop::NoSubUnderflow(a, b)
            | Prop::NoMulOverflow(a, b) => {
                check_t(a)?;
                check_t(b)?;
            }
            Prop::InShiftRange(s) => check_t(s)?,
            Prop::Not(x) => check_p(x)?,
            Prop::And(a, b) | Prop::Or(a, b) | Prop::Implies(a, b) => {
                check_p(a)?;
                check_p(b)?;
            }
        }
    }

    check_p(vc.premise)?;
    check_p(vc.goal)?;
    Ok(())
}

// ---------------------------------------------------------------------------
// Zero-Dependency FIPS 180-4 SHA-256
// ---------------------------------------------------------------------------

const SHA256_IV: [u32; 8] = [
    0x6a09_e667,
    0xbb67_ae85,
    0x3c6e_f372,
    0xa54f_f53a,
    0x510e_527f,
    0x9b05_688c,
    0x1f83_d9ab,
    0x5be0_cd19,
];

const SHA256_K: [u32; 64] = [
    0x428a_2f98, 0x7137_4491, 0xb5c0_fbcf, 0xe9b5_dba5, 0x3956_c25b, 0x59f1_11f1, 0x923f_82a4,
    0xab1c_5ed5, 0xd807_aa98, 0x1283_5b01, 0x2431_85be, 0x550c_7dc3, 0x72be_5d74, 0x80de_b1fe,
    0x9bdc_06a7, 0xc19b_f174, 0xe49b_69c1, 0xefbe_4786, 0x0fc1_9dc6, 0x240c_a1cc, 0x2de9_2c6f,
    0x4a74_84aa, 0x5cb0_a9dc, 0x76f9_88da, 0x983e_5152, 0xa831_c66d, 0xb003_27c8, 0xbf59_7fc7,
    0xc6e0_0bf3, 0xd5a7_9147, 0x06ca_6351, 0x1429_2967, 0x27b7_0a85, 0x2e1b_2138, 0x4d2c_6dfc,
    0x5338_0d13, 0x650a_7354, 0x766a_0abb, 0x81c2_c92e, 0x9272_2c85, 0xa2bf_e8a1, 0xa81a_664b,
    0xc24b_8b70, 0xc76c_51a3, 0xd192_e819, 0xd699_0624, 0xf40e_3585, 0x106a_a070, 0x19a4_c116,
    0x1e37_6c08, 0x2748_774c, 0x34b0_bcb5, 0x391c_0cb3, 0x4ed8_aa4a, 0x5b9c_ca4f, 0x682e_6ff3,
    0x748f_82ee, 0x78a5_636f, 0x84c8_7814, 0x8cc7_0208, 0x90be_fffa, 0xa450_6ceb, 0xbef9_a3f7,
    0xc671_78f2,
];

pub struct Sha256 {
    state: [u32; 8],
    buf: [u8; 64],
    buf_len: usize,
    total_bytes: u64,
}

impl Default for Sha256 {
    fn default() -> Self {
        Self::new()
    }
}

impl Sha256 {
    pub fn new() -> Self {
        Self {
            state: SHA256_IV,
            buf: [0u8; 64],
            buf_len: 0,
            total_bytes: 0,
        }
    }

    pub fn update(&mut self, mut data: &[u8]) {
        self.total_bytes = self.total_bytes.wrapping_add(data.len() as u64);

        if self.buf_len > 0 {
            let take = (64 - self.buf_len).min(data.len());
            self.buf[self.buf_len..self.buf_len + take].copy_from_slice(&data[..take]);
            self.buf_len += take;
            data = &data[take..];
            if self.buf_len == 64 {
                let block = self.buf;
                self.compress(&block);
                self.buf_len = 0;
            }
        }

        while data.len() >= 64 {
            let block: [u8; 64] = data[..64].try_into().unwrap();
            self.compress(&block);
            data = &data[64..];
        }

        if !data.is_empty() {
            self.buf[..data.len()].copy_from_slice(data);
            self.buf_len = data.len();
        }
    }

    pub fn finalize(mut self) -> [u8; 32] {
        let bit_len = self.total_bytes.wrapping_mul(8);
        self.buf[self.buf_len] = 0x80;
        self.buf_len += 1;

        if self.buf_len > 56 {
            self.buf[self.buf_len..64].fill(0);
            let block = self.buf;
            self.compress(&block);
            self.buf_len = 0;
        }

        self.buf[self.buf_len..56].fill(0);
        self.buf[56..64].copy_from_slice(&bit_len.to_be_bytes());
        let block = self.buf;
        self.compress(&block);

        let mut out = [0u8; 32];
        for (i, &word) in self.state.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&word.to_be_bytes());
        }
        out
    }

    fn compress(&mut self, block: &[u8; 64]) {
        let mut w = [0u32; 64];
        for i in 0..16 {
            let off = i * 4;
            w[i] = u32::from_be_bytes([block[off], block[off + 1], block[off + 2], block[off + 3]]);
        }
        for i in 16..64 {
            let s0 = w[i - 15].rotate_right(7) ^ w[i - 15].rotate_right(18) ^ (w[i - 15] >> 3);
            let s1 = w[i - 2].rotate_right(17) ^ w[i - 2].rotate_right(19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16]
                .wrapping_add(s0)
                .wrapping_add(w[i - 7])
                .wrapping_add(s1);
        }

        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut h] = self.state;
        for i in 0..64 {
            let s1 = e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ ((!e) & g);
            let t1 = h
                .wrapping_add(s1)
                .wrapping_add(ch)
                .wrapping_add(SHA256_K[i])
                .wrapping_add(w[i]);
            let s0 = a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = s0.wrapping_add(maj);

            h = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }

        self.state[0] = self.state[0].wrapping_add(a);
        self.state[1] = self.state[1].wrapping_add(b);
        self.state[2] = self.state[2].wrapping_add(c);
        self.state[3] = self.state[3].wrapping_add(d);
        self.state[4] = self.state[4].wrapping_add(e);
        self.state[5] = self.state[5].wrapping_add(f);
        self.state[6] = self.state[6].wrapping_add(g);
        self.state[7] = self.state[7].wrapping_add(h);
    }
}

pub fn sha256(data: &[u8]) -> [u8; 32] {
    let mut h = Sha256::new();
    h.update(data);
    h.finalize()
}

pub fn hex_hash(digest: &[u8; 32]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(64);
    for &b in digest {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

// ---------------------------------------------------------------------------
// Little-Endian Binary Reader
// ---------------------------------------------------------------------------

struct BinReader<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> BinReader<'a> {
    #[inline]
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.data.len().saturating_sub(self.pos)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8, CodecError> {
        let b = *self.data.get(self.pos).ok_or(CodecError::UnexpectedEof)?;
        self.pos += 1;
        Ok(b)
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16, CodecError> {
        Ok(u16::from_le_bytes(self.read_array::<2>()?))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32, CodecError> {
        Ok(u32::from_le_bytes(self.read_array::<4>()?))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64, CodecError> {
        Ok(u64::from_le_bytes(self.read_array::<8>()?))
    }

    #[inline]
    fn read_array<const N: usize>(&mut self) -> Result<[u8; N], CodecError> {
        let s = self.read_slice(N)?;
        Ok(s.try_into().unwrap())
    }

    #[inline]
    fn read_slice(&mut self, len: usize) -> Result<&'a [u8], CodecError> {
        let end = self.pos.checked_add(len).ok_or(CodecError::UnexpectedEof)?;
        if end > self.data.len() {
            return Err(CodecError::UnexpectedEof);
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sha256_nist_vectors() {
        assert_eq!(
            hex_hash(&sha256(b"")),
            "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
        );
        assert_eq!(
            hex_hash(&sha256(b"abc")),
            "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
        );
        assert_eq!(
            hex_hash(&sha256(
                b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"
            )),
            "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
        );
    }

    #[test]
    fn test_canonicalization_alpha_and_dead_node_invariance() {
        let vc_a = ObligationVc {
            sym_count: 2,
            terms: vec![
                Term::Sym(SsaId(0)),
                Term::Sym(SsaId(1)),
                Term::Sub(TermId(1), TermId(0)),
                Term::Const(1),
                Term::Shr(TermId(2), TermId(3)),
            ],
            props: vec![
                Prop::True,
                Prop::False,
                Prop::Cmp(CmpOp::Le, TermId(0), TermId(1)),
                Prop::NoAddOverflow(TermId(0), TermId(4)),
            ],
            premise: PropId(2),
            goal: PropId(3),
        };

        let vc_b = ObligationVc {
            sym_count: 10,
            terms: vec![
                Term::Const(999_999),            // dead
                Term::Sym(SsaId(7)),             // corresponds to SsaId(0)
                Term::Sym(SsaId(3)),             // corresponds to SsaId(1)
                Term::Sym(SsaId(7)),             // duplicate node
                Term::Const(1),                  // live
                Term::Sub(TermId(2), TermId(3)), // live
                Term::Shr(TermId(5), TermId(4)), // live
            ],
            props: vec![
                Prop::True,
                Prop::False,
                Prop::InShiftRange(TermId(0)),              // dead
                Prop::Cmp(CmpOp::Le, TermId(1), TermId(2)), // premise
                Prop::NoAddOverflow(TermId(3), TermId(6)),  // goal
            ],
            premise: PropId(3),
            goal: PropId(4),
        };

        let bundle_a = build_fn_vc_bundle(
            "safe-mid",
            &[(ObligKind::TrapAddOverflow, 10, &vc_a)],
            256,
        )
        .unwrap();
        let bundle_b = build_fn_vc_bundle(
            "midpoint-v2",
            &[(ObligKind::TrapAddOverflow, 999, &vc_b)],
            256,
        )
        .unwrap();

        assert_eq!(
            bundle_a.obligations[0].oblig_hash,
            bundle_b.obligations[0].oblig_hash
        );
        assert_eq!(bundle_a.vc_hash, bundle_b.vc_hash);
        assert_eq!(bundle_b.obligations[0].vc.sym_count, 2);
        assert_eq!(bundle_b.obligations[0].vc.terms.len(), 5);
    }

    #[test]
    fn test_kvc_and_kproof_roundtrip() {
        let vc = ObligationVc {
            sym_count: 2,
            terms: vec![Term::Sym(SsaId(0)), Term::Sym(SsaId(1))],
            props: vec![
                Prop::True,
                Prop::False,
                Prop::Cmp(CmpOp::Ge, TermId(0), TermId(1)),
                Prop::NoSubUnderflow(TermId(0), TermId(1)),
            ],
            premise: PropId(2),
            goal: PropId(3),
        };
        let bundle = build_fn_vc_bundle(
            "checked-sub",
            &[(ObligKind::TrapSubUnderflow, 14, &vc)],
            256,
        )
        .unwrap();
        let expected_hash = bundle.vc_hash;

        let kvc = KvcFile {
            functions: vec![bundle],
        };
        let kvc_bytes = encode_kvc(&kvc).unwrap();
        let decoded_kvc = decode_kvc(&kvc_bytes, CodecLimits::default()).unwrap();
        assert_eq!(decoded_kvc.functions.len(), 1);
        assert_eq!(decoded_kvc.functions[0].name, "checked-sub");
        assert_eq!(decoded_kvc.functions[0].vc_hash, expected_hash);

        let kproof = KproofFile {
            functions: vec![FunctionProof {
                vc_hash: expected_hash,
                obligations: vec![ObligationProof {
                    oblig_idx: 0,
                    kind: ProofKind::ArithRewrite,
                    payload: vec![0x01, 0x02, 0x00, 0x00, 0x00],
                }],
            }],
        };
        let kp_bytes = encode_kproof(&kproof).unwrap();
        let decoded_kp = decode_kproof(&kp_bytes, CodecLimits::default()).unwrap();
        assert_eq!(decoded_kp, kproof);
    }

    #[test]
    fn test_decode_rejects_tampered_hash_and_trailing_bytes() {
        let vc = ObligationVc {
            sym_count: 1,
            terms: vec![Term::Sym(SsaId(0))],
            props: vec![
                Prop::True,
                Prop::False,
                Prop::Cmp(CmpOp::Eq, TermId(0), TermId(0)),
            ],
            premise: PropId::TRUE,
            goal: PropId(2),
        };
        let bundle = build_fn_vc_bundle("id", &[(ObligKind::Ensures, 1, &vc)], 128).unwrap();
        let mut bytes = encode_kvc(&KvcFile {
            functions: vec![bundle],
        })
        .unwrap();

        let mut tampered = bytes.clone();
        tampered[20] ^= 0x01;
        assert_eq!(
            decode_kvc(&tampered, CodecLimits::default()).unwrap_err(),
            CodecError::VcHashMismatch { fn_idx: 0 }
        );

        bytes.push(0xAA);
        assert_eq!(
            decode_kvc(&bytes, CodecLimits::default()).unwrap_err(),
            CodecError::TrailingBytes(1)
        );
    }

    #[test]
    fn test_oblig_kind_parallel_variants() {
        assert_eq!(ObligKind::from_u8(11), Some(ObligKind::Associative));
        assert_eq!(ObligKind::from_u8(12), Some(ObligKind::Identity));
        assert_eq!(ObligKind::from_u8(13), Some(ObligKind::LaneRange));
        assert_eq!(ObligKind::from_u8(14), None);
    }
}
