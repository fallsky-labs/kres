#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::fmt::Write as _;

use crate::ast::{Case, CompileError, ResourceClass, ValueType};
use crate::emit_x64::{rw_total_size_for, DEFAULT_ARENA_SIZE};
use crate::ir::{IrProgram, IrStmt};

/// Pre-execution static capability/syscall proof certificate for a Kres program.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgramManifest {
    pub max_ring: u8,
    pub capabilities: Vec<String>,
    pub syscalls_emitted: Vec<String>,
    pub fn_count: usize,
    pub max_call_depth: usize,
    pub max_stack_bytes: usize,
    pub max_ram_bytes: u64,
    pub recursion_free: bool,
    pub linear_leaks: usize,
    pub dynamic_ffi: bool,
}

const fn cap_ring(ty: ValueType) -> u8 {
    match ty {
        ValueType::Fuel => 0,
        ValueType::Arena | ValueType::PingPongArena | ValueType::FixedPool => 1,
        ValueType::Net | ValueType::Transport | ValueType::Epoll | ValueType::Ffi => 3,
        ValueType::Fs
        | ValueType::Args
        | ValueType::Stdout
        | ValueType::Process
        | ValueType::Clock
        | ValueType::Rng
        | ValueType::BlockStore
        | ValueType::Logger
        | ValueType::Controller => 2,
        _ => 0,
    }
}

fn cap_type_name(ty: ValueType) -> &'static str {
    match ty {
        ValueType::BlockStore => "BlockStore",
        ValueType::Transport => "Transport",
        ValueType::Logger => "Logger",
        ValueType::Fuel => "Fuel",
        ValueType::PingPongArena => "PingPongArena",
        ValueType::FixedPool => "FixedPool",
        ValueType::Controller => "Controller",
        ValueType::Stdout => "Stdout",
        ValueType::Process => "Process",
        ValueType::Arena => "Arena",
        ValueType::Args => "Args",
        ValueType::Fs => "Fs",
        ValueType::Net => "Net",
        ValueType::Clock => "Clock",
        ValueType::Rng => "Rng",
        ValueType::Epoll => "Epoll",
        ValueType::Ffi => "Ffi",
        _ => "Unknown",
    }
}

fn collect_syscalls(stmts: &[IrStmt], out: &mut BTreeSet<&'static str>) {
    for stmt in stmts {
        match stmt {
            IrStmt::OpenRead { .. }
            | IrStmt::OpenCreate { .. }
            | IrStmt::TryOpenRead { .. }
            | IrStmt::TryOpenCreate { .. } => {
                out.insert("openat");
            }
            IrStmt::ReadFd { .. } | IrStmt::SockRecv { .. } => {
                out.insert("read");
            }
            IrStmt::WriteFd { .. }
            | IrStmt::SockSend { .. }
            | IrStmt::OutWrite { .. }
            | IrStmt::OutNum { .. }
            | IrStmt::OutF64 { .. } => {
                out.insert("write");
            }
            IrStmt::ChmodFd { .. } => {
                out.insert("fchmod");
            }
            IrStmt::CloseFd { .. } | IrStmt::CloseSock { .. } | IrStmt::CloseEpoll { .. } => {
                out.insert("close");
            }
            IrStmt::RandBytes { .. } => {
                out.insert("getrandom");
            }
            IrStmt::EpollCreate { .. } => {
                out.insert("epoll_create1");
            }
            IrStmt::EpollAdd { .. } => {
                out.insert("epoll_ctl");
            }
            IrStmt::EpollWait { .. } => {
                out.insert("epoll_wait");
            }
            IrStmt::MemfdCreate { .. } => {
                out.insert("memfd_create");
            }
            IrStmt::FtruncateFd { .. } => {
                out.insert("ftruncate");
            }
            IrStmt::MmapFd { .. } => {
                out.insert("mmap");
            }
            IrStmt::MunmapMem { .. } => {
                out.insert("munmap");
            }
            IrStmt::SockPair { .. } => {
                out.insert("socketpair");
            }
            IrStmt::SockTcp { .. } => {
                out.insert("socket");
            }
            IrStmt::SockListenTcp { .. } => {
                out.insert("socket");
                out.insert("setsockopt");
                out.insert("bind");
                out.insert("listen");
            }
            IrStmt::SockListenUnix { .. } => {
                out.insert("socket");
                out.insert("bind");
                out.insert("listen");
            }
            IrStmt::TrySockAccept { .. } => {
                out.insert("accept");
            }
            IrStmt::SockUnixConnect { .. } => {
                out.insert("socket");
                out.insert("connect");
            }
            IrStmt::SockSendFd { .. } => {
                out.insert("sendmsg");
            }
            IrStmt::ClockNs { .. } => {
                out.insert("clock_gettime");
            }
            IrStmt::SealExit { .. } | IrStmt::Abort => {
                out.insert("exit_group");
            }
            IrStmt::If {
                then_body,
                else_body,
                ..
            }
            | IrStmt::IfNo {
                then_body,
                else_body,
                ..
            } => {
                collect_syscalls(then_body, out);
                collect_syscalls(else_body, out);
            }
            IrStmt::Looping { body, .. } | IrStmt::Replaying { body, .. } => {
                collect_syscalls(body, out);
            }
            IrStmt::Match { arms, .. } => {
                for (_, body) in arms {
                    collect_syscalls(body, out);
                }
            }
            IrStmt::Assert { .. } => {
                out.insert("write");
                out.insert("exit_group");
            }
            _ => {}
        }
    }
}

/// Builds a `ProgramManifest` from a checked `IrProgram`.
pub fn manifest_from_ir(ir: &IrProgram) -> ProgramManifest {
    let mut max_ring = 0u8;
    let mut caps = BTreeSet::new();
    for d in &ir.decls {
        if d.class == ResourceClass::Cap {
            max_ring = max_ring.max(cap_ring(d.ty));
            caps.insert(cap_type_name(d.ty).to_string());
        }
    }

    let mut syscalls = BTreeSet::new();
    // Standalone ELF64 epilogue always terminates via exit_group(0).
    syscalls.insert("exit_group");
    for f in &ir.fns {
        collect_syscalls(&f.body, &mut syscalls);
    }
    collect_syscalls(&ir.stmts, &mut syscalls);

    let dynamic_ffi = ir
        .decls
        .iter()
        .any(|d| d.class == ResourceClass::Cap && d.ty == ValueType::Ffi);
    let arena_size = if ir.arena_size == 0 {
        DEFAULT_ARENA_SIZE
    } else {
        ir.arena_size
    };

    ProgramManifest {
        max_ring,
        capabilities: caps.into_iter().collect(),
        syscalls_emitted: syscalls.into_iter().map(str::to_string).collect(),
        fn_count: ir.stats.fn_count,
        max_call_depth: ir.stats.max_call_depth,
        max_stack_bytes: ir.stats.max_stack_bytes,
        max_ram_bytes: rw_total_size_for(arena_size),
        recursion_free: true,
        linear_leaks: 0,
        dynamic_ffi,
    }
}

/// Runs lex -> parse -> check -> IR without emitting or executing a binary.
pub fn build_manifest(src: &str) -> Result<ProgramManifest, CompileError> {
    let ir = crate::compile_to_ir(src)?;
    Ok(manifest_from_ir(&ir))
}

pub fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let _ = write!(out, "\\u{:04x}", c as u32);
            }
            c => out.push(c),
        }
    }
    out
}

fn json_str_array(items: &[String]) -> String {
    let mut out = String::from("[");
    for (i, item) in items.iter().enumerate() {
        if i > 0 {
            out.push_str(", ");
        }
        out.push('"');
        out.push_str(&json_escape(item));
        out.push('"');
    }
    out.push(']');
    out
}

/// Deterministic zero-dependency JSON serialization of a `ProgramManifest`
/// with reconciled `I-9` proof attestation fields.
pub fn manifest_to_json_with_proof(
    m: &ProgramManifest,
    proof: &crate::proof_gate::ProofSummary,
) -> String {
    let mut out = format!(
        "{{\n  \"max_ring\": {},\n  \"capabilities\": {},\n  \"syscalls_emitted\": {},\n  \"fn_count\": {},\n  \"max_call_depth\": {},\n  \"max_stack_bytes\": {},\n  \"max_ram_bytes\": {},\n  \"recursion_free\": {},\n  \"linear_leaks\": {},\n  \"dynamic_ffi\": {},\n",
        m.max_ring,
        json_str_array(&m.capabilities),
        json_str_array(&m.syscalls_emitted),
        m.fn_count,
        m.max_call_depth,
        m.max_stack_bytes,
        m.max_ram_bytes,
        m.recursion_free,
        m.linear_leaks,
        m.dynamic_ffi,
    );
    crate::proof_gate::append_manifest_proof_fields(&mut out, proof);
    out.push('}');
    out
}

/// Deterministic zero-dependency JSON serialization of a `ProgramManifest`.
pub fn manifest_to_json(m: &ProgramManifest) -> String {
    manifest_to_json_with_proof(m, &crate::proof_gate::ProofSummary::unverified_for(&[]))
}

/// Structured JSON output for a successful `kresc --json` build with `I-9` proof summary.
pub fn format_compile_ok_json_with_proof(
    output: &str,
    bytes: usize,
    m: &ProgramManifest,
    proof: &crate::proof_gate::ProofSummary,
) -> String {
    format!(
        "{{\"ok\": true, \"output\": \"{}\", \"bytes\": {}, \"manifest\": {}}}",
        json_escape(output),
        bytes,
        manifest_to_json_with_proof(m, proof),
    )
}

/// Structured JSON output for a successful `kresc --json` build.
pub fn format_compile_ok_json(output: &str, bytes: usize, m: &ProgramManifest) -> String {
    format_compile_ok_json_with_proof(
        output,
        bytes,
        m,
        &crate::proof_gate::ProofSummary::unverified_for(&[]),
    )
}

pub(crate) struct ErrorDetails {
    pub(crate) line: usize,
    pub(crate) invariant: &'static str,
    pub(crate) kind: &'static str,
    pub(crate) message: String,
    pub(crate) symbol: String,
    pub(crate) suggested_fix: String,
}

fn case_label(c: Case) -> &'static str {
    match c {
        Case::Nominative => "<fuel>",
        Case::Accusative => "!<target>",
        Case::Genitive => "of <expr>",
        Case::AblativeFrom => "from <expr>",
        Case::AblativeAgainst => "against <expr>",
        Case::Dative => "to <out>",
        Case::Instrumental => "via <cap>",
        Case::Locative => "in <arena>",
        Case::Vocative => "@<peer>",
    }
}

pub(crate) fn error_details(err: &CompileError) -> ErrorDetails {
    match err {
        CompileError::Lex { line, msg } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "Lex",
            message: msg.clone(),
            symbol: String::new(),
            suggested_fix: "Check string quotes, escape sequences, and integer literals.".into(),
        },
        CompileError::Parse { line, msg } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "Parse",
            message: msg.clone(),
            symbol: String::new(),
            suggested_fix: "Check statement syntax, matching braces, and preposition roles.".into(),
        },
        CompileError::DuplicateCase { line, case } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "DuplicateCase",
            message: format!("duplicate case role `{}` in statement", case_label(*case)),
            symbol: case_label(*case).into(),
            suggested_fix: "Remove the duplicate preposition/role marker in this call.".into(),
        },
        CompileError::MultipleVerbs { line, first, second } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "MultipleVerbs",
            message: format!("multiple verbs `{first}` and `{second}` in one statement"),
            symbol: second.clone(),
            suggested_fix: "Split the two verb calls onto separate statements separated by `;` or newline.".into(),
        },
        CompileError::MissingVerb { line } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "MissingVerb",
            message: "statement has no verb".into(),
            symbol: String::new(),
            suggested_fix: "Include a built-in verb or declared `def-fn` name in the statement.".into(),
        },
        CompileError::UnknownVerb { line, verb } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "UnknownVerb",
            message: format!("unknown verb `{verb}`"),
            symbol: verb.clone(),
            suggested_fix: format!("Check spelling of `{verb}` or declare `def-fn {verb}`."),
        },
        CompileError::UnknownType { line, ty } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "UnknownType",
            message: format!("unknown type `{ty}`"),
            symbol: ty.clone(),
            suggested_fix: "Use a valid Kres type such as U64, OptRaw, Arena, Fs, Net, Clock, Args, Stdout, Process, or Fuel.".into(),
        },
        CompileError::UnknownStruct { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "UnknownStruct",
            message: format!("unknown struct `{name}`"),
            symbol: name.clone(),
            suggested_fix: format!("Declare `struct {name} {{ ... }}` before using it."),
        },
        CompileError::UnknownField {
            line,
            struct_name,
            field,
        } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "UnknownField",
            message: format!("struct `{struct_name}` has no field `{field}`"),
            symbol: field.clone(),
            suggested_fix: format!("Add field `{field}` to `struct {struct_name}` or fix the field name."),
        },
        CompileError::DuplicateStruct { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "DuplicateStruct",
            message: format!("duplicate struct definition `{name}`"),
            symbol: name.clone(),
            suggested_fix: format!("Rename or remove the duplicate `struct {name}` declaration."),
        },
        CompileError::DuplicateField {
            line,
            struct_name,
            field,
        } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "DuplicateField",
            message: format!("duplicate field `{field}` in struct `{struct_name}`"),
            symbol: field.clone(),
            suggested_fix: format!("Rename or remove the duplicate field `{field}`."),
        },
        CompileError::UndefinedIdent { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "UndefinedIdent",
            message: format!("undefined identifier `{name}`"),
            symbol: name.clone(),
            suggested_fix: format!("Bind `{name}` with `to {name}` or declare `cap {name}` / `raw {name}` before use."),
        },
        CompileError::DuplicateBinding { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "DuplicateBinding",
            message: format!("duplicate binding `{name}` in scope"),
            symbol: name.clone(),
            suggested_fix: format!("Choose a unique name instead of redeclaring `{name}`."),
        },
        CompileError::ReservedVerb { line, name } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "ReservedVerb",
            message: format!("cannot redefine built-in verb `{name}`"),
            symbol: name.clone(),
            suggested_fix: format!("Rename your `def-fn` to something other than `{name}`."),
        },
        CompileError::CapDeclInFn { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-4",
            kind: "CapDeclInFn",
            message: format!("capability `{name}` cannot be declared inside `def-fn`"),
            symbol: name.clone(),
            suggested_fix: format!("Move `cap {name}` to module scope and pass it into the function as a parameter."),
        },
        CompileError::MissingCase { line, verb, case } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "MissingCase",
            message: format!("verb `{verb}` is missing required role `{}`", case_label(*case)),
            symbol: verb.clone(),
            suggested_fix: format!("Supply `{}` to `{verb}`.", case_label(*case)),
        },
        CompileError::UnexpectedCase { line, verb, case } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "UnexpectedCase",
            message: format!("verb `{verb}` does not accept role `{}`", case_label(*case)),
            symbol: verb.clone(),
            suggested_fix: format!("Remove `{}` from the `{verb}` call.", case_label(*case)),
        },
        CompileError::TypeMismatch {
            line,
            case,
            expected,
            found,
        } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "TypeMismatch",
            message: format!("type mismatch for `{}`: expected {expected}, found {found}", case_label(*case)),
            symbol: found.clone(),
            suggested_fix: format!("Pass a `{expected}` value for `{}`.", case_label(*case)),
        },
        CompileError::DoubleNegation { line } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "DoubleNegation",
            message: "double negation `if no no` is forbidden".into(),
            symbol: "if no".into(),
            suggested_fix: "Use a single `if no <opt> { ... } else { ... }`.".into(),
        },
        CompileError::WriteToNegatedAbsence { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "WriteToNegatedAbsence",
            message: format!("cannot mutate or consume `{name}` inside its `if no {name}` branch"),
            symbol: name.clone(),
            suggested_fix: format!("Move mutation/unwrapping of `{name}` into the `else` branch or outside `if no {name}`."),
        },
        CompileError::NonOptionalIfNo { line, name, found } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "NonOptionalIfNo",
            message: format!("`if no {name}` requires OptRaw, found {found:?}"),
            symbol: name.clone(),
            suggested_fix: format!("Bind `{name}` as an `OptRaw` (e.g. from `try-open-read`, `env-copy`, or `try-alloc-slab`) or use `if {name} == 0`."),
        },
        CompileError::AliasedArgs { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-3",
            kind: "AliasedArgs",
            message: format!("cannot alias `{name}` across `!{name}` and `to {name}`"),
            symbol: name.clone(),
            suggested_fix: format!("Write the result `to <other_var>` instead of `{name}`."),
        },
        CompileError::InvalidArenaState {
            line,
            verb,
            name,
            expected,
        } => ErrorDetails {
            line: *line,
            invariant: "I-6",
            kind: "InvalidArenaState",
            message: format!("`{verb}` on `{name}` requires arena state `{expected}`"),
            symbol: name.clone(),
            suggested_fix: format!("Transition `{name}` to `{expected}` before calling `{verb}`."),
        },
        CompileError::UseAfterConsume { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-3",
            kind: "UseAfterConsume",
            message: format!("use of linear resource `{name}` after it was consumed"),
            symbol: name.clone(),
            suggested_fix: format!("Stop using `{name}` after closing/consuming it, or acquire a new handle."),
        },
        CompileError::ResourceLocked { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-3",
            kind: "ResourceLocked",
            message: format!("resource `{name}` is currently locked"),
            symbol: name.clone(),
            suggested_fix: format!("Wait until `{name}` is unlocked before accessing it."),
        },
        CompileError::ConditionalLiveConsume { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-3",
            kind: "ConditionalLiveConsume",
            message: format!("linear resource `{name}` is consumed in only one branch of `if`"),
            symbol: name.clone(),
            suggested_fix: format!("Close/consume `{name}` in both branches or unconditionally after the `if`."),
        },
        CompileError::OrphanedLiveResource { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-3",
            kind: "OrphanedLiveResource",
            message: format!("linear resource `{name}` is never closed/consumed before scope exit"),
            symbol: name.clone(),
            suggested_fix: format!("Consume `{name}` with `close-fd !{name} via fs`, `close-sock !{name} via net`, `seal-close !{name}`, or `wipe-live !{name}`."),
        },
        CompileError::SlotTableFull { line } => ErrorDetails {
            line: *line,
            invariant: "I-6",
            kind: "SlotTableFull",
            message: "static variable slot table (4096 slots) is full".into(),
            symbol: String::new(),
            suggested_fix: "Reuse existing variables or move temporary state into arena slabs.".into(),
        },
        CompileError::RecursionCycle { line, cycle } => {
            let cyc = cycle.join(" -> ");
            ErrorDetails {
                line: *line,
                invariant: "I-7",
                kind: "RecursionCycle",
                message: format!("recursion cycle detected: {cyc}"),
                symbol: cycle.first().cloned().unwrap_or_default(),
                suggested_fix: "Replace recursion with a bounded `looping f of N { ... }` loop.".into(),
            }
        }
        CompileError::RingViolation {
            line,
            fn_name,
            allowed_ring,
            required_ring,
        } => ErrorDetails {
            line: *line,
            invariant: "Ring",
            kind: "RingViolation",
            message: format!("`def-fn {fn_name}` declared `ring {allowed_ring}` but requires `ring {required_ring}`"),
            symbol: fn_name.clone(),
            suggested_fix: format!("Raise `{fn_name}` to `ring {required_ring}` or remove its dependency on ring {required_ring} capabilities/callees."),
        },
        CompileError::StackBudgetExceeded {
            max_depth,
            max_stack_bytes,
        } => ErrorDetails {
            line: 0,
            invariant: "I-7",
            kind: "StackBudgetExceeded",
            message: format!("call graph exceeds static stack budget (depth={max_depth}, stack={max_stack_bytes} bytes)"),
            symbol: String::new(),
            suggested_fix: "Reduce call nesting depth below 64 and stack usage below 4096 bytes.".into(),
        },
        CompileError::UnsupportedInBackend {
            line,
            backend,
            feature,
        } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "UnsupportedInBackend",
            message: format!("feature `{feature}` is not supported by backend `{backend}`"),
            symbol: feature.clone(),
            suggested_fix: "Compile with `--target x64` or avoid bare-metal-only verbs.".into(),
        },
        CompileError::BreakOutsideLoop { line } => ErrorDetails {
            line: *line,
            invariant: "I-8",
            kind: "BreakOutsideLoop",
            message: "`break` used outside of a `looping` block".into(),
            symbol: "break".into(),
            suggested_fix: "Move `break` inside a `looping f of N { ... }` block.".into(),
        },
        CompileError::ImportCycle { line, cycle } => {
            let cyc = cycle.join(" -> ");
            ErrorDetails {
                line: *line,
                invariant: "I-7",
                kind: "ImportCycle",
                message: format!("circular module import cycle: {cyc}"),
                symbol: cycle.first().cloned().unwrap_or_default(),
                suggested_fix: "Break the circular `use` dependency so module imports form a DAG.".into(),
            }
        }
        CompileError::ImportNotFound { line, path } => ErrorDetails {
            line: *line,
            invariant: "Syntax",
            kind: "ImportNotFound",
            message: format!("imported module not found: `{path}`"),
            symbol: path.clone(),
            suggested_fix: "Check the relative path or set `KRES_STD_DIR` for `std.<name>` imports.".into(),
        },
        CompileError::DuplicateEnum { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "DuplicateEnum",
            message: format!("duplicate enum definition `{name}`"),
            symbol: name.clone(),
            suggested_fix: format!("Rename or remove the duplicate `enum {name}` declaration."),
        },
        CompileError::DuplicateVariant {
            line,
            enum_name,
            variant,
        } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "DuplicateVariant",
            message: format!("duplicate variant `{variant}` in enum `{enum_name}`"),
            symbol: variant.clone(),
            suggested_fix: format!("Rename or remove the duplicate variant `{variant}`."),
        },
        CompileError::UnknownEnum { line, name } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "UnknownEnum",
            message: format!("unknown enum `{name}`"),
            symbol: name.clone(),
            suggested_fix: format!("Declare `enum {name} {{ ... }}` or qualify match arms as `Enum.Variant`."),
        },
        CompileError::UnknownVariant {
            line,
            enum_name,
            variant,
        } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "UnknownVariant",
            message: format!("enum `{enum_name}` has no variant `{variant}`"),
            symbol: variant.clone(),
            suggested_fix: format!("Add `{variant}` to `enum {enum_name}` or fix the variant name."),
        },
        CompileError::NonExhaustiveMatch {
            line,
            enum_name,
            missing,
        } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "NonExhaustiveMatch",
            message: format!(
                "non-exhaustive match on `{enum_name}`: missing {}",
                missing.join(", ")
            ),
            symbol: enum_name.clone(),
            suggested_fix: format!("Add match arms for: {}.", missing.join(", ")),
        },
        CompileError::DuplicateMatchArm {
            line,
            enum_name,
            variant,
        } => ErrorDetails {
            line: *line,
            invariant: "I-1",
            kind: "DuplicateMatchArm",
            message: format!("duplicate match arm `{enum_name}.{variant}`"),
            symbol: variant.clone(),
            suggested_fix: format!("Remove the duplicate `{enum_name}.{variant}` arm."),
        },
    }
}

/// Structured JSON output for a failed `kresc --json` build.
pub fn format_compile_error_json(err: &CompileError) -> String {
    let d = error_details(err);
    format!(
        "{{\"ok\": false, \"errors\": [{{\"line\": {}, \"invariant\": \"{}\", \"kind\": \"{}\", \"message\": \"{}\", \"symbol\": \"{}\", \"suggested_fix\": \"{}\"}}]}}",
        d.line,
        json_escape(d.invariant),
        json_escape(d.kind),
        json_escape(&d.message),
        json_escape(&d.symbol),
        json_escape(&d.suggested_fix),
    )
}
