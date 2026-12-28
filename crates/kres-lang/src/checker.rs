#![forbid(unsafe_code)]

use std::collections::{BTreeMap, BTreeSet};

use crate::ast::{
    BinOp, Case, CaseSlots, CompileError, EnumDef, Expr, FieldType, FnDef, Program, ResourceClass,
    Stmt, StructDef, TestDef, ValueType,
};
use crate::ir::{
    ArenaState, CallGraphStats, FnSig, IrExpr, IrFn, IrProgram, IrStmt, MemWidth,
};
use crate::parser::BUILTIN_VERBS;

const MAX_CALL_DEPTH: usize = 64;
const MAX_STACK_BYTES: usize = 4096;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BindingState {
    Active,
    Consumed,
    Locked,
    NegatedAbsence,
}

#[derive(Debug, Clone)]
struct Binding {
    line: usize,
    class: ResourceClass,
    ty: ValueType,
    state: BindingState,
    arena_state: ArenaState,
    struct_name: Option<String>,
    enum_name: Option<String>,
    proven_some: bool,
}

impl Binding {
    fn simple(line: usize, class: ResourceClass, ty: ValueType) -> Self {
        Self {
            line,
            class,
            ty,
            state: BindingState::Active,
            arena_state: ArenaState::Idle,
            struct_name: None,
            enum_name: None,
            proven_some: false,
        }
    }
}

#[derive(Debug, Clone, Default)]
struct Scope {
    bindings: BTreeMap<String, Binding>,
}

impl Scope {
    fn insert_new(&mut self, name: String, binding: Binding) -> Result<(), CompileError> {
        if self.bindings.contains_key(&name) {
            return Err(CompileError::DuplicateBinding {
                line: binding.line,
                name,
            });
        }
        self.bindings.insert(name, binding);
        Ok(())
    }

    fn get_checked(
        &self,
        name: &str,
        line: usize,
        allow_negated: bool,
    ) -> Result<&Binding, CompileError> {
        let b = self.bindings.get(name).ok_or_else(|| CompileError::UndefinedIdent {
            line,
            name: name.to_string(),
        })?;
        match b.state {
            BindingState::Consumed => Err(CompileError::UseAfterConsume {
                line,
                name: name.to_string(),
            }),
            BindingState::Locked => Err(CompileError::ResourceLocked {
                line,
                name: name.to_string(),
            }),
            BindingState::NegatedAbsence if !allow_negated => {
                Err(CompileError::WriteToNegatedAbsence {
                    line,
                    name: name.to_string(),
                })
            }
            _ => Ok(b),
        }
    }

    fn expect_type(
        &self,
        name: &str,
        line: usize,
        case: Case,
        expected: ValueType,
        require_cap: bool,
        allow_negated: bool,
    ) -> Result<(), CompileError> {
        let b = self.get_checked(name, line, allow_negated)?;
        if require_cap && b.class != ResourceClass::Cap {
            return Err(CompileError::TypeMismatch {
                line,
                case,
                expected: "cap",
                found: format!("{:?} {:?}", b.class, b.ty),
            });
        }
        if b.ty != expected {
            return Err(CompileError::TypeMismatch {
                line,
                case,
                expected: type_name(expected),
                found: format!("{:?}", b.ty),
            });
        }
        Ok(())
    }

    fn check_live_cleanup(&self) -> Result<(), CompileError> {
        for (name, b) in &self.bindings {
            if b.class == ResourceClass::Live && b.state == BindingState::Active {
                return Err(CompileError::OrphanedLiveResource {
                    line: b.line,
                    name: name.clone(),
                });
            }
        }
        Ok(())
    }
}

fn type_name(ty: ValueType) -> &'static str {
    match ty {
        ValueType::BlockStore => "BlockStore",
        ValueType::Transport => "Transport",
        ValueType::Logger => "Logger",
        ValueType::Fuel => "Fuel",
        ValueType::PingPongArena => "PingPongArena",
        ValueType::FixedPool => "FixedPool",
        ValueType::Controller => "Controller",
        ValueType::Wal => "Wal",
        ValueType::Key16 => "Key16",
        ValueType::Bytes => "Bytes",
        ValueType::BytesMut => "BytesMut",
        ValueType::U64 => "U64",
        ValueType::F64 => "F64",
        ValueType::PeerId => "PeerId",
        ValueType::Telemetry => "Telemetry",
        ValueType::Decision => "Decision",
        ValueType::Ticket => "Ticket",
        ValueType::Handle => "Handle",
        ValueType::OptRaw => "OptRaw",
        ValueType::Stdout => "Stdout",
        ValueType::Process => "Process",
        ValueType::Arena => "Arena",
        ValueType::Key => "Key",
        ValueType::Args => "Args",
        ValueType::Fs => "Fs",
        ValueType::Fd => "Fd",
        ValueType::Net => "Net",
        ValueType::Sock => "Sock",
        ValueType::Ptr => "Ptr",
        ValueType::Clock => "Clock",
        ValueType::Slice => "Slice",
        ValueType::Rng => "Rng",
        ValueType::Epoll => "Epoll",
        ValueType::EpollFd => "EpollFd",
        ValueType::Ffi => "Ffi",
        ValueType::DynLib => "DynLib",
    }
}

fn forbid_cases(
    cases: &CaseSlots,
    line: usize,
    verb: &str,
    allowed: &[Case],
) -> Result<(), CompileError> {
    let flags = [
        (Case::Nominative, cases.nominative.is_some()),
        (Case::Accusative, cases.accusative.is_some()),
        (Case::Genitive, cases.genitive.is_some()),
        (Case::AblativeFrom, cases.from.is_some()),
        (Case::AblativeAgainst, cases.against.is_some()),
        (Case::Dative, cases.dative.is_some()),
        (Case::Instrumental, cases.instrumental.is_some()),
        (Case::Locative, cases.locative.is_some()),
        (Case::Vocative, cases.vocative.is_some()),
    ];
    for (c, present) in flags {
        if present && !allowed.contains(&c) {
            return Err(CompileError::UnexpectedCase {
                line,
                verb: verb.to_string(),
                case: c,
            });
        }
    }
    Ok(())
}

fn req<'a>(
    opt: &'a Option<String>,
    line: usize,
    verb: &str,
    case: Case,
) -> Result<&'a str, CompileError> {
    opt.as_deref().ok_or_else(|| CompileError::MissingCase {
        line,
        verb: verb.to_string(),
        case,
    })
}

fn req_expr<'a>(
    opt: &'a Option<Expr>,
    line: usize,
    verb: &str,
    case: Case,
) -> Result<&'a Expr, CompileError> {
    opt.as_ref().ok_or_else(|| CompileError::MissingCase {
        line,
        verb: verb.to_string(),
        case,
    })
}

/// Forbids aliasing the same variable in `!x` (Accusative) and `to x` (Dative).
fn forbid_acc_dat_alias(cases: &CaseSlots, line: usize) -> Result<(), CompileError> {
    if let (Some(acc), Some(dat)) = (&cases.accusative, &cases.dative) {
        if acc == dat {
            return Err(CompileError::AliasedArgs {
                line,
                name: acc.clone(),
            });
        }
    }
    Ok(())
}

// ============================================================================
// Iterative DAG Cycle Detector & Exact Static Stack-Byte Bounder (Invariant I-7)
// ============================================================================

#[derive(Clone, Copy)]
struct CallEdge {
    callee: usize,
    line: usize,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Color {
    White,
    Gray,
    Black,
}

fn expr_stack_depth(expr: &Expr) -> usize {
    match expr {
        Expr::Int(_) | Expr::Float(_) | Expr::Str(_) | Expr::Ident(_) | Expr::Field { .. } => 0,
        Expr::BinOp { lhs, rhs, .. } => {
            (8 + expr_stack_depth(rhs)).max(expr_stack_depth(lhs))
        }
        Expr::Call { args, .. } => args
            .iter()
            .map(|a| expr_stack_depth(&a.expr))
            .max()
            .unwrap_or(0),
    }
}

fn collect_expr_edges(
    expr: &Expr,
    fn_index: &BTreeMap<String, usize>,
    edges: &mut Vec<CallEdge>,
) -> Result<(), CompileError> {
    match expr {
        Expr::BinOp { lhs, rhs, .. } => {
            collect_expr_edges(lhs, fn_index, edges)?;
            collect_expr_edges(rhs, fn_index, edges)?;
        }
        Expr::Call { verb, args, line: cl } => {
            if verb != "diff" && !BUILTIN_VERBS.contains(&verb.as_str()) {
                let &callee = fn_index.get(verb).ok_or_else(|| CompileError::UnknownVerb {
                    line: *cl,
                    verb: verb.clone(),
                })?;
                edges.push(CallEdge { callee, line: *cl });
            }
            for arg in args {
                collect_expr_edges(&arg.expr, fn_index, edges)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn scan_edges_iterative(
    root: &[Stmt],
    fn_index: &BTreeMap<String, usize>,
) -> Result<(Vec<CallEdge>, usize), CompileError> {
    let mut edges = Vec::new();
    let mut local_stack = 0usize;
    let mut worklist: Vec<&[Stmt]> = vec![root];

    while let Some(slice) = worklist.pop() {
        for s in slice {
            match s {
                Stmt::VerbCall { line, verb, cases, body } => {
                    if verb == "out-num" {
                        local_stack = local_stack.max(48);
                    } else if verb == "out-f64" {
                        local_stack = local_stack.max(64);
                    } else if verb == "sock-listen-unix" {
                        local_stack = local_stack.max(128);
                    } else if verb == "sock-listen-tcp" {
                        local_stack = local_stack.max(32);
                    } else if verb == "sock-pair"
                        || verb == "epoll-add"
                        || verb == "epoll-wait"
                    {
                        local_stack = local_stack.max(16);
                    } else if verb == "zong-swap" || verb == "kingwen-step" {
                        local_stack = local_stack.max(8);
                    } else if crate::parser::lookup_par_verb(verb).is_some() {
                        if let Some(Expr::Ident(kernel)) = &cases.genitive {
                            let &callee = fn_index.get(kernel).ok_or_else(|| {
                                CompileError::UnknownVerb {
                                    line: *line,
                                    verb: kernel.clone(),
                                }
                            })?;
                            edges.push(CallEdge {
                                callee,
                                line: *line,
                            });
                        }
                    } else if !BUILTIN_VERBS.contains(&verb.as_str()) {
                        let &callee =
                            fn_index.get(verb).ok_or_else(|| CompileError::UnknownVerb {
                                line: *line,
                                verb: verb.clone(),
                            })?;
                        edges.push(CallEdge {
                            callee,
                            line: *line,
                        });
                    }
                    for e in [&cases.genitive, &cases.from, &cases.against]
                        .into_iter()
                        .flatten()
                        .chain(cases.extra_genitives.iter())
                    {
                        collect_expr_edges(e, fn_index, &mut edges)?;
                        local_stack = local_stack.max(expr_stack_depth(e));
                    }
                    if let Some(b) = body {
                        worklist.push(b.as_slice());
                    }
                }
                Stmt::If {
                    cond,
                    then_body,
                    else_body,
                    ..
                } => {
                    collect_expr_edges(cond, fn_index, &mut edges)?;
                    local_stack = local_stack.max(expr_stack_depth(cond));
                    worklist.push(then_body.as_slice());
                    worklist.push(else_body.as_slice());
                }
                Stmt::IfNo {
                    then_body,
                    else_body,
                    ..
                } => {
                    worklist.push(then_body.as_slice());
                    worklist.push(else_body.as_slice());
                }
                Stmt::Match { subject, arms, .. } => {
                    collect_expr_edges(subject, fn_index, &mut edges)?;
                    local_stack = local_stack.max(expr_stack_depth(subject));
                    for arm in arms {
                        worklist.push(arm.body.as_slice());
                    }
                }
                Stmt::Assert { expr, .. } => {
                    collect_expr_edges(expr, fn_index, &mut edges)?;
                    local_stack = local_stack.max(expr_stack_depth(expr));
                }
                Stmt::Abort { .. } | Stmt::Break { .. } => {}
            }
        }
    }

    Ok((edges, local_stack))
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

fn declared_fn_ring(f: &FnDef) -> u8 {
    let mut r = 0u8;
    if let Some((_, ty, _)) = &f.params.arena_cap {
        r = r.max(cap_ring(*ty));
    }
    if let Some((_, ty, _)) = &f.params.via_cap {
        r = r.max(cap_ring(*ty));
    }
    for (_, ty, _) in &f.params.extra_via_caps {
        r = r.max(cap_ring(*ty));
    }
    if f.params.fuel_cap.is_some() {
        r = r.max(cap_ring(ValueType::Fuel));
    }
    r
}

/// Computes the effective privilege ring (`0..=3`) for each `def-fn` in `prog`.
/// Falls back to declared capability/annotation rings when the call graph has errors.
pub(crate) fn infer_fn_rings(prog: &Program) -> Vec<u8> {
    if let Ok((_, rings)) = verify_acyclic_call_graph(prog) {
        rings
    } else {
        prog.fns
            .iter()
            .map(|f| f.ring.unwrap_or_else(|| declared_fn_ring(f)))
            .collect()
    }
}

fn verify_acyclic_call_graph(prog: &Program) -> Result<(CallGraphStats, Vec<u8>), CompileError> {
    let mut fn_index: BTreeMap<String, usize> = BTreeMap::new();
    let mut node_names: Vec<String> = Vec::with_capacity(prog.fns.len() + 1);
    node_names.push("__entry".into());

    for f in &prog.fns {
        if fn_index.contains_key(&f.name) {
            return Err(CompileError::DuplicateBinding {
                line: f.line,
                name: f.name.clone(),
            });
        }
        let idx = node_names.len();
        fn_index.insert(f.name.clone(), idx);
        node_names.push(f.name.clone());
    }

    let n = node_names.len();
    let mut adj: Vec<Vec<CallEdge>> = Vec::with_capacity(n);
    let mut local_stack: Vec<usize> = Vec::with_capacity(n);

    let (e0, s0) = scan_edges_iterative(&prog.stmts, &fn_index)?;
    adj.push(e0);
    local_stack.push(s0);

    for f in &prog.fns {
        let (ef, sf) = scan_edges_iterative(&f.body, &fn_index)?;
        adj.push(ef);
        local_stack.push(sf);
    }

    let mut color = vec![Color::White; n];
    let mut max_depth = vec![0usize; n];
    let mut max_stack = vec![0usize; n];
    let mut eff_ring = vec![0u8; n];
    for (i, f) in prog.fns.iter().enumerate() {
        let cap_r = declared_fn_ring(f);
        if let Some(allowed) = f.ring {
            if cap_r > allowed {
                return Err(CompileError::RingViolation {
                    line: f.line,
                    fn_name: f.name.clone(),
                    allowed_ring: allowed,
                    required_ring: cap_r,
                });
            }
        }
        eff_ring[i + 1] = cap_r;
    }

    for start in 0..n {
        if color[start] != Color::White {
            continue;
        }
        color[start] = Color::Gray;
        let mut active_path: Vec<usize> = vec![start];
        let mut dfs_stack: Vec<(usize, usize)> = vec![(start, 0)];

        while let Some((u, edge_idx)) = dfs_stack.last_mut() {
            let u_idx = *u;
            if *edge_idx < adj[u_idx].len() {
                let edge = adj[u_idx][*edge_idx];
                *edge_idx += 1;
                let v = edge.callee;

                match color[v] {
                    Color::Gray => {
                        let pos = active_path
                            .iter()
                            .position(|&x| x == v)
                            .expect("gray node on active_path");
                        let mut cycle: Vec<String> = active_path[pos..]
                            .iter()
                            .map(|&idx| node_names[idx].clone())
                            .collect();
                        cycle.push(node_names[v].clone());
                        return Err(CompileError::RecursionCycle {
                            line: edge.line,
                            cycle,
                        });
                    }
                    Color::White => {
                        color[v] = Color::Gray;
                        active_path.push(v);
                        dfs_stack.push((v, 0));
                    }
                    Color::Black => {}
                }
            } else {
                let mut best_depth = 0usize;
                let mut best_bytes = local_stack[u_idx];
                let mut best_ring = eff_ring[u_idx];
                for edge in &adj[u_idx] {
                    let v = edge.callee;
                    best_depth = best_depth.max(1 + max_depth[v]);
                    best_bytes = best_bytes.max(8 + max_stack[v]);
                    let callee_ring = eff_ring[v];
                    if u_idx > 0 {
                        let caller = &prog.fns[u_idx - 1];
                        if let Some(allowed) = caller.ring {
                            if callee_ring > allowed {
                                return Err(CompileError::RingViolation {
                                    line: edge.line,
                                    fn_name: caller.name.clone(),
                                    allowed_ring: allowed,
                                    required_ring: callee_ring,
                                });
                            }
                        }
                    }
                    best_ring = best_ring.max(callee_ring);
                }
                max_depth[u_idx] = best_depth;
                max_stack[u_idx] = best_bytes;
                eff_ring[u_idx] = best_ring;
                color[u_idx] = Color::Black;
                active_path.pop();
                dfs_stack.pop();
            }
        }
    }

    let entry_depth = max_depth[0];
    let entry_stack_bytes = max_stack[0];
    if entry_depth > MAX_CALL_DEPTH || entry_stack_bytes > MAX_STACK_BYTES {
        return Err(CompileError::StackBudgetExceeded {
            max_depth: entry_depth,
            max_stack_bytes: entry_stack_bytes,
        });
    }

    Ok((
        CallGraphStats {
            fn_count: prog.fns.len(),
            max_call_depth: entry_depth,
            max_stack_bytes: entry_stack_bytes,
        },
        eff_ring[1..].to_vec(),
    ))
}

// ============================================================================
// Unified Type, Invariant, Alias, Typestate & IR Lowering Checker
// ============================================================================

struct Checker {
    fn_sigs: BTreeMap<String, FnSig>,
    fn_extra_via: BTreeMap<String, Vec<ValueType>>,
    structs: BTreeMap<String, StructDef>,
    enums: BTreeMap<String, EnumDef>,
    test_label: Option<String>,
}

fn field_width(ty: FieldType) -> MemWidth {
    match ty {
        FieldType::U8 => MemWidth::U8,
        FieldType::U32 => MemWidth::U32,
        FieldType::U64 => MemWidth::U64,
    }
}

fn check_new_live_cleanup(branch: &Scope, parent: &Scope) -> Result<(), CompileError> {
    for (name, b) in &branch.bindings {
        if !parent.bindings.contains_key(name)
            && b.class == ResourceClass::Live
            && b.state == BindingState::Active
        {
            return Err(CompileError::OrphanedLiveResource {
                line: b.line,
                name: name.clone(),
            });
        }
    }
    Ok(())
}

impl Checker {
    fn check_expr(&self, scope: &Scope, expr: &Expr, line: usize) -> Result<(IrExpr, ValueType), CompileError> {
        match expr {
            Expr::Int(n) => Ok((IrExpr::Int(*n), ValueType::U64)),
            Expr::Float(bits) => Ok((IrExpr::Float(*bits), ValueType::F64)),
            Expr::Str(b) => Ok((IrExpr::Str(b.clone()), ValueType::Bytes)),
            Expr::Field { base, field } => {
                if let Some(en) = self.enums.get(base) {
                    let var = en.find_variant(field).ok_or_else(|| CompileError::UnknownVariant {
                        line,
                        enum_name: base.clone(),
                        variant: field.clone(),
                    })?;
                    Ok((IrExpr::Int(var.tag), ValueType::U64))
                } else {
                    Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "enum variant or value expression (use `get-field` for struct fields)",
                        found: format!("{base}.{field}"),
                    })
                }
            }
            Expr::Ident(name) => {
                let b = scope.get_checked(name, line, true)?;
                Ok((
                    IrExpr::Var {
                        name: name.clone(),
                        ty: b.ty,
                    },
                    b.ty,
                ))
            }
            Expr::BinOp { op, lhs, rhs } => {
                let (ir_l, lt) = self.check_expr(scope, lhs, line)?;
                let (ir_r, rt) = self.check_expr(scope, rhs, line)?;
                if lt == ValueType::F64 && rt == ValueType::F64 {
                    let out_ty = match op {
                        BinOp::Add | BinOp::Sub | BinOp::Mul | BinOp::Div => ValueType::F64,
                        BinOp::Eq | BinOp::Ne | BinOp::Lt | BinOp::Le | BinOp::Gt | BinOp::Ge => {
                            ValueType::U64
                        }
                        _ => {
                            return Err(CompileError::TypeMismatch {
                                line,
                                case: Case::Genitive,
                                expected: "F64 arithmetic or comparison operator",
                                found: format!("{op:?}"),
                            });
                        }
                    };
                    return Ok((
                        IrExpr::BinOp {
                            op: *op,
                            lhs: Box::new(ir_l),
                            rhs: Box::new(ir_r),
                            ty: out_ty,
                        },
                        out_ty,
                    ));
                }
                if lt != ValueType::U64 || rt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{lt:?}, {rt:?}"),
                    });
                }
                let out_ty = match op {
                    BinOp::Add
                    | BinOp::Sub
                    | BinOp::Mul
                    | BinOp::Div
                    | BinOp::Rem
                    | BinOp::BitAnd
                    | BinOp::BitOr
                    | BinOp::BitXor
                    | BinOp::Shl
                    | BinOp::Shr
                    | BinOp::Eq
                    | BinOp::Ne
                    | BinOp::Lt
                    | BinOp::Le
                    | BinOp::Gt
                    | BinOp::Ge
                    | BinOp::And
                    | BinOp::Or => ValueType::U64,
                };
                Ok((
                    IrExpr::BinOp {
                        op: *op,
                        lhs: Box::new(ir_l),
                        rhs: Box::new(ir_r),
                        ty: out_ty,
                    },
                    out_ty,
                ))
            }
            Expr::Call { verb, args, line: cl } => {
                if verb == "diff" {
                    let mut read_args = Vec::new();
                    for a in args {
                        if !matches!(
                            a.case,
                            Case::Genitive | Case::AblativeFrom | Case::AblativeAgainst
                        ) {
                            return Err(CompileError::UnexpectedCase {
                                line: a.line,
                                verb: verb.clone(),
                                case: a.case,
                            });
                        }
                        let (ir_a, at) = self.check_expr(scope, &a.expr, a.line)?;
                        if at != ValueType::U64 {
                            return Err(CompileError::TypeMismatch {
                                line: a.line,
                                case: a.case,
                                expected: "U64",
                                found: format!("{at:?}"),
                            });
                        }
                        read_args.push(ir_a);
                    }
                    if read_args.len() != 2 {
                        return Err(CompileError::MissingCase {
                            line: *cl,
                            verb: verb.clone(),
                            case: Case::AblativeAgainst,
                        });
                    }
                    let rhs = read_args.pop().expect("len 2");
                    let lhs = read_args.pop().expect("len 2");
                    return Ok((
                        IrExpr::BuiltinDiff {
                            lhs: Box::new(lhs),
                            rhs: Box::new(rhs),
                        },
                        ValueType::U64,
                    ));
                }

                let sig = self
                    .fn_sigs
                    .get(verb)
                    .copied()
                    .ok_or_else(|| CompileError::UnknownVerb {
                        line: *cl,
                        verb: verb.clone(),
                    })?;

                let mut in_arg = None;
                let mut in2_arg = None;
                let mut mut_arg = None;
                let mut via_cap = None;
                let mut arena_cap = None;
                let mut fuel_cap = None;

                for a in args {
                    match a.case {
                        Case::Genitive => {
                            let (e, t) = self.check_expr(scope, &a.expr, a.line)?;
                            if t != ValueType::U64 {
                                return Err(CompileError::TypeMismatch {
                                    line: a.line,
                                    case: a.case,
                                    expected: "U64",
                                    found: format!("{t:?}"),
                                });
                            }
                            if in_arg.is_none() {
                                in_arg = Some(Box::new(e));
                            } else if in2_arg.is_none() {
                                in2_arg = Some(Box::new(e));
                            } else {
                                return Err(CompileError::DuplicateCase {
                                    line: a.line,
                                    case: a.case,
                                });
                            }
                        }
                        Case::AblativeFrom => {
                            let (e, t) = self.check_expr(scope, &a.expr, a.line)?;
                            if t != ValueType::U64 {
                                return Err(CompileError::TypeMismatch {
                                    line: a.line,
                                    case: a.case,
                                    expected: "U64",
                                    found: format!("{t:?}"),
                                });
                            }
                            in_arg = Some(Box::new(e));
                        }
                        Case::AblativeAgainst => {
                            let (e, t) = self.check_expr(scope, &a.expr, a.line)?;
                            if t != ValueType::U64 {
                                return Err(CompileError::TypeMismatch {
                                    line: a.line,
                                    case: a.case,
                                    expected: "U64",
                                    found: format!("{t:?}"),
                                });
                            }
                            in2_arg = Some(Box::new(e));
                        }
                        Case::Accusative => {
                            let Expr::Ident(n) = &a.expr else {
                                return Err(CompileError::TypeMismatch {
                                    line: a.line,
                                    case: a.case,
                                    expected: "identifier",
                                    found: "expr".into(),
                                });
                            };
                            scope.expect_type(n, a.line, a.case, ValueType::U64, false, false)?;
                            mut_arg = Some(n.clone());
                        }
                        Case::Instrumental => {
                            let Expr::Ident(n) = &a.expr else {
                                return Err(CompileError::TypeMismatch {
                                    line: a.line,
                                    case: a.case,
                                    expected: "cap",
                                    found: "expr".into(),
                                });
                            };
                            let ty = sig.via_cap.ok_or_else(|| CompileError::UnexpectedCase {
                                line: a.line,
                                verb: verb.clone(),
                                case: a.case,
                            })?;
                            scope.expect_type(n, a.line, a.case, ty, true, false)?;
                            via_cap = Some(n.clone());
                        }
                        Case::Locative => {
                            let Expr::Ident(n) = &a.expr else {
                                return Err(CompileError::TypeMismatch {
                                    line: a.line,
                                    case: a.case,
                                    expected: "arena cap",
                                    found: "expr".into(),
                                });
                            };
                            let ty = sig.arena_cap.ok_or_else(|| CompileError::UnexpectedCase {
                                line: a.line,
                                verb: verb.clone(),
                                case: a.case,
                            })?;
                            scope.expect_type(n, a.line, a.case, ty, true, false)?;
                            arena_cap = Some(n.clone());
                        }
                        Case::Nominative => {
                            let Expr::Ident(n) = &a.expr else {
                                return Err(CompileError::TypeMismatch {
                                    line: a.line,
                                    case: a.case,
                                    expected: "Fuel cap",
                                    found: "expr".into(),
                                });
                            };
                            scope.expect_type(n, a.line, a.case, ValueType::Fuel, true, false)?;
                            fuel_cap = Some(n.clone());
                        }
                        Case::Dative | Case::Vocative => {
                            return Err(CompileError::UnexpectedCase {
                                line: a.line,
                                verb: verb.clone(),
                                case: a.case,
                            });
                        }
                    }
                }

                if sig.has_in && in_arg.is_none() {
                    return Err(CompileError::MissingCase {
                        line: *cl,
                        verb: verb.clone(),
                        case: Case::Genitive,
                    });
                }
                if sig.has_in2 && in2_arg.is_none() {
                    return Err(CompileError::MissingCase {
                        line: *cl,
                        verb: verb.clone(),
                        case: Case::AblativeAgainst,
                    });
                }
                if sig.has_mut && mut_arg.is_none() {
                    return Err(CompileError::MissingCase {
                        line: *cl,
                        verb: verb.clone(),
                        case: Case::Accusative,
                    });
                }
                if sig.via_cap.is_some() && via_cap.is_none() {
                    return Err(CompileError::MissingCase {
                        line: *cl,
                        verb: verb.clone(),
                        case: Case::Instrumental,
                    });
                }
                if sig.arena_cap.is_some() && arena_cap.is_none() {
                    return Err(CompileError::MissingCase {
                        line: *cl,
                        verb: verb.clone(),
                        case: Case::Locative,
                    });
                }
                if sig.needs_fuel && fuel_cap.is_none() {
                    return Err(CompileError::MissingCase {
                        line: *cl,
                        verb: verb.clone(),
                        case: Case::Nominative,
                    });
                }

                Ok((
                    IrExpr::UserCallExpr {
                        verb: verb.clone(),
                        in_arg,
                        in2_arg,
                        mut_arg,
                        via_cap,
                        arena_cap,
                        fuel_cap,
                    },
                    ValueType::U64,
                ))
            }
        }
    }

    fn bind_or_get_u64(
        &self,
        scope: &mut Scope,
        name: &str,
        line: usize,
    ) -> Result<bool, CompileError> {
        if let Some(b) = scope.bindings.get(name) {
            if b.state == BindingState::Consumed {
                return Err(CompileError::UseAfterConsume {
                    line,
                    name: name.to_string(),
                });
            }
            if b.state == BindingState::NegatedAbsence {
                return Err(CompileError::WriteToNegatedAbsence {
                    line,
                    name: name.to_string(),
                });
            }
            if b.ty != ValueType::U64 {
                return Err(CompileError::TypeMismatch {
                    line,
                    case: Case::Dative,
                    expected: "U64",
                    found: format!("{:?}", b.ty),
                });
            }
            Ok(false)
        } else {
            scope.insert_new(
                name.to_string(),
                Binding::simple(line, ResourceClass::Raw, ValueType::U64),
            )?;
            Ok(true)
        }
    }

    fn bind_or_get_f64(
        &self,
        scope: &mut Scope,
        name: &str,
        line: usize,
    ) -> Result<bool, CompileError> {
        if let Some(b) = scope.bindings.get(name) {
            if b.state == BindingState::Consumed {
                return Err(CompileError::UseAfterConsume {
                    line,
                    name: name.to_string(),
                });
            }
            if b.state == BindingState::NegatedAbsence {
                return Err(CompileError::WriteToNegatedAbsence {
                    line,
                    name: name.to_string(),
                });
            }
            if b.ty != ValueType::F64 {
                return Err(CompileError::TypeMismatch {
                    line,
                    case: Case::Dative,
                    expected: "F64",
                    found: format!("{:?}", b.ty),
                });
            }
            Ok(false)
        } else {
            scope.insert_new(
                name.to_string(),
                Binding::simple(line, ResourceClass::Raw, ValueType::F64),
            )?;
            Ok(true)
        }
    }

    fn bind_or_get_opt(
        &self,
        scope: &mut Scope,
        name: &str,
        line: usize,
    ) -> Result<bool, CompileError> {
        if let Some(b) = scope.bindings.get(name) {
            if b.state == BindingState::Consumed {
                return Err(CompileError::UseAfterConsume {
                    line,
                    name: name.to_string(),
                });
            }
            if b.state == BindingState::NegatedAbsence {
                return Err(CompileError::WriteToNegatedAbsence {
                    line,
                    name: name.to_string(),
                });
            }
            if b.ty != ValueType::OptRaw {
                return Err(CompileError::TypeMismatch {
                    line,
                    case: Case::Dative,
                    expected: "OptRaw",
                    found: format!("{:?}", b.ty),
                });
            }
            Ok(false)
        } else {
            scope.insert_new(
                name.to_string(),
                Binding::simple(line, ResourceClass::Raw, ValueType::OptRaw),
            )?;
            Ok(true)
        }
    }

    fn check_stmts(
        &self,
        stmts: &[Stmt],
        scope: &mut Scope,
        in_conditional: bool,
        in_loop: bool,
    ) -> Result<Vec<IrStmt>, CompileError> {
        let mut out = Vec::with_capacity(stmts.len());

        for stmt in stmts {
            match stmt {
                Stmt::Abort { .. } => out.push(IrStmt::Abort),
                Stmt::Break { line } => {
                    if !in_loop {
                        return Err(CompileError::BreakOutsideLoop { line: *line });
                    }
                    out.push(IrStmt::Break);
                }
                Stmt::If {
                    line,
                    cond,
                    then_body,
                    else_body,
                } => {
                    let (ir_cond, ct) = self.check_expr(scope, cond, *line)?;
                    if ct != ValueType::U64 {
                        return Err(CompileError::TypeMismatch {
                            line: *line,
                            case: Case::Genitive,
                            expected: "U64 condition",
                            found: format!("{ct:?}"),
                        });
                    }
                    let mut then_scope = scope.clone();
                    let ir_then = self.check_stmts(then_body, &mut then_scope, true, in_loop)?;
                    let mut else_scope = scope.clone();
                    let ir_else = self.check_stmts(else_body, &mut else_scope, true, in_loop)?;

                    for (name, orig_b) in &scope.bindings {
                        if orig_b.class == ResourceClass::Live
                            && orig_b.state == BindingState::Active
                            && (then_scope.bindings.get(name).map(|b| b.state)
                                == Some(BindingState::Consumed)
                                || else_scope.bindings.get(name).map(|b| b.state)
                                    == Some(BindingState::Consumed))
                        {
                            return Err(CompileError::ConditionalLiveConsume {
                                line: *line,
                                name: name.clone(),
                            });
                        }
                    }

                    check_new_live_cleanup(&then_scope, scope)?;
                    check_new_live_cleanup(&else_scope, scope)?;

                    out.push(IrStmt::If {
                        cond: ir_cond,
                        then_body: ir_then,
                        else_body: ir_else,
                    });
                }
                Stmt::IfNo {
                    line,
                    target,
                    then_body,
                    else_body,
                } => {
                    let b = scope.get_checked(target, *line, true)?;
                    if b.state == BindingState::NegatedAbsence {
                        return Err(CompileError::DoubleNegation { line: *line });
                    }
                    // Strictly enforce `if no x` on `OptRaw` only.
                    if b.ty != ValueType::OptRaw {
                        return Err(CompileError::NonOptionalIfNo {
                            line: *line,
                            name: target.clone(),
                            found: b.ty,
                        });
                    }

                    let mut then_scope = scope.clone();
                    // Genitive downgrade inside `if no x`: `!x` is illegal, `of x` allowed.
                    then_scope.bindings.get_mut(target).expect("exists").state =
                        BindingState::NegatedAbsence;
                    let ir_then = self.check_stmts(then_body, &mut then_scope, true, in_loop)?;

                    let mut else_scope = scope.clone();
                    if let Some(b) = else_scope.bindings.get_mut(target) {
                        b.proven_some = true;
                    }
                    let ir_else = self.check_stmts(else_body, &mut else_scope, true, in_loop)?;

                    for (name, orig_b) in &scope.bindings {
                        if orig_b.class == ResourceClass::Live
                            && orig_b.state == BindingState::Active
                            && (then_scope.bindings.get(name).map(|b| b.state)
                                == Some(BindingState::Consumed)
                                || else_scope.bindings.get(name).map(|b| b.state)
                                    == Some(BindingState::Consumed))
                        {
                            return Err(CompileError::ConditionalLiveConsume {
                                line: *line,
                                name: name.clone(),
                            });
                        }
                    }

                    check_new_live_cleanup(&then_scope, scope)?;
                    check_new_live_cleanup(&else_scope, scope)?;

                    out.push(IrStmt::IfNo {
                        target: target.clone(),
                        then_body: ir_then,
                        else_body: ir_else,
                    });
                }
                Stmt::Match {
                    line,
                    subject,
                    arms,
                } => {
                    let (ir_subj, st) = self.check_expr(scope, subject, *line)?;
                    if st != ValueType::U64 {
                        return Err(CompileError::TypeMismatch {
                            line: *line,
                            case: Case::Genitive,
                            expected: "enum value (U64)",
                            found: format!("{st:?}"),
                        });
                    }

                    let mut enum_name = self.infer_enum_name(scope, subject);
                    if enum_name.is_none() {
                        enum_name = arms.iter().find_map(|a| a.enum_name.clone());
                    }
                    let enum_name = enum_name.ok_or_else(|| CompileError::UnknownEnum {
                        line: *line,
                        name: "<inferred>".into(),
                    })?;
                    let enum_def = self
                        .enums
                        .get(&enum_name)
                        .ok_or_else(|| CompileError::UnknownEnum {
                            line: *line,
                            name: enum_name.clone(),
                        })?;

                    let mut covered = BTreeSet::new();
                    let mut ir_arms = Vec::with_capacity(arms.len());
                    for arm in arms {
                        if let Some(ref arm_en) = arm.enum_name {
                            if arm_en != &enum_name {
                                return Err(CompileError::TypeMismatch {
                                    line: arm.line,
                                    case: Case::Genitive,
                                    expected: "matching enum type",
                                    found: format!("{arm_en} (expected {enum_name})"),
                                });
                            }
                        }
                        let variant = enum_def.find_variant(&arm.variant).ok_or_else(|| {
                            CompileError::UnknownVariant {
                                line: arm.line,
                                enum_name: enum_name.clone(),
                                variant: arm.variant.clone(),
                            }
                        })?;
                        if !covered.insert(variant.name.clone()) {
                            return Err(CompileError::DuplicateMatchArm {
                                line: arm.line,
                                enum_name: enum_name.clone(),
                                variant: variant.name.clone(),
                            });
                        }

                        let mut arm_scope = scope.clone();
                        let ir_body = self.check_stmts(&arm.body, &mut arm_scope, true, in_loop)?;
                        for (name, orig_b) in &scope.bindings {
                            if orig_b.class == ResourceClass::Live
                                && orig_b.state == BindingState::Active
                                && arm_scope.bindings.get(name).map(|b| b.state)
                                    == Some(BindingState::Consumed)
                            {
                                return Err(CompileError::ConditionalLiveConsume {
                                    line: arm.line,
                                    name: name.clone(),
                                });
                            }
                        }
                        check_new_live_cleanup(&arm_scope, scope)?;
                        ir_arms.push((variant.tag, ir_body));
                    }

                    let missing: Vec<String> = enum_def
                        .variants
                        .iter()
                        .filter(|v| !covered.contains(&v.name))
                        .map(|v| v.name.clone())
                        .collect();
                    if !missing.is_empty() {
                        return Err(CompileError::NonExhaustiveMatch {
                            line: *line,
                            enum_name,
                            missing,
                        });
                    }

                    out.push(IrStmt::Match {
                        subject: ir_subj,
                        arms: ir_arms,
                    });
                }
                Stmt::Assert { line, expr } => {
                    let (ir_expr, et) = self.check_expr(scope, expr, *line)?;
                    if et != ValueType::U64 {
                        return Err(CompileError::TypeMismatch {
                            line: *line,
                            case: Case::Genitive,
                            expected: "U64 assertion condition",
                            found: format!("{et:?}"),
                        });
                    }
                    let label = self
                        .test_label
                        .clone()
                        .unwrap_or_else(|| "assert".to_string());
                    out.push(IrStmt::Assert {
                        line: *line,
                        label,
                        expr: ir_expr,
                    });
                }
                Stmt::VerbCall {
                    line,
                    verb,
                    cases,
                    body,
                } => {
                    // 1. Forbid `!x` and `to x` aliasing at every call site.
                    forbid_acc_dat_alias(cases, *line)?;
                    // 2. Fail-closed Genitive downgrade check on `!x`.
                    if let Some(acc) = &cases.accusative {
                        let _ = scope.get_checked(acc, *line, false)?;
                    }

                    if let Some(sig) = self.fn_sigs.get(verb).copied() {
                        if cases.accusative2.is_some() {
                            return Err(CompileError::DuplicateCase {
                                line: *line,
                                case: Case::Accusative,
                            });
                        }
                        if body.is_some() {
                            return Err(CompileError::Parse {
                                line: *line,
                                msg: format!("user function `{verb}` does not take a block"),
                            });
                        }
                        let ir = self.check_user_call(scope, *line, verb, cases, sig)?;
                        out.push(ir);
                        continue;
                    }

                    if verb != "sock-send-fd" && cases.accusative2.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: *line,
                            case: Case::Accusative,
                        });
                    }
                    if !cases.extra_instrumentals.is_empty() {
                        return Err(CompileError::DuplicateCase {
                            line: *line,
                            case: Case::Instrumental,
                        });
                    }

                    let ir = self.check_builtin_call(scope, *line, verb, cases, body.as_deref(), in_conditional)?;
                    out.push(ir);
                }
            }
        }

        Ok(out)
    }

    fn check_user_call(
        &self,
        scope: &mut Scope,
        line: usize,
        verb: &str,
        cases: &CaseSlots,
        sig: FnSig,
    ) -> Result<IrStmt, CompileError> {
        let mut allowed = Vec::new();
        if sig.needs_fuel {
            allowed.push(Case::Nominative);
        }
        if sig.has_mut {
            allowed.push(Case::Accusative);
        }
        if sig.has_in {
            allowed.push(Case::Genitive);
            allowed.push(Case::AblativeFrom);
        }
        if sig.has_in2 {
            allowed.push(Case::AblativeAgainst);
        }
        if sig.has_out {
            allowed.push(Case::Dative);
        }
        if sig.via_cap.is_some() {
            allowed.push(Case::Instrumental);
        }
        if sig.arena_cap.is_some() {
            allowed.push(Case::Locative);
        }
        forbid_cases(cases, line, verb, &allowed)?;

        let fuel_cap = if sig.needs_fuel {
            let f = req(&cases.nominative, line, verb, Case::Nominative)?;
            scope.expect_type(f, line, Case::Nominative, ValueType::Fuel, true, false)?;
            Some(f.to_string())
        } else {
            None
        };

        let via_cap = if let Some(ty) = sig.via_cap {
            let c = req(&cases.instrumental, line, verb, Case::Instrumental)?;
            scope.expect_type(c, line, Case::Instrumental, ty, true, false)?;
            Some(c.to_string())
        } else {
            None
        };
        if let Some(extra_tys) = self.fn_extra_via.get(verb) {
            if cases.extra_instrumentals.len() != extra_tys.len() {
                return Err(if cases.extra_instrumentals.len() < extra_tys.len() {
                    CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Instrumental,
                    }
                } else {
                    CompileError::DuplicateCase {
                        line,
                        case: Case::Instrumental,
                    }
                });
            }
            for (cname, ty) in cases.extra_instrumentals.iter().zip(extra_tys.iter()) {
                scope.expect_type(cname, line, Case::Instrumental, *ty, true, false)?;
            }
        } else if !cases.extra_instrumentals.is_empty() {
            return Err(CompileError::DuplicateCase {
                line,
                case: Case::Instrumental,
            });
        }

        let arena_cap = if let Some(ty) = sig.arena_cap {
            let a = req(&cases.locative, line, verb, Case::Locative)?;
            scope.expect_type(a, line, Case::Locative, ty, true, false)?;
            Some(a.to_string())
        } else {
            None
        };

        let in_arg = if sig.has_in {
            let e = cases
                .genitive
                .as_ref()
                .or(cases.from.as_ref())
                .ok_or_else(|| CompileError::MissingCase {
                    line,
                    verb: verb.to_string(),
                    case: Case::Genitive,
                })?;
            let (ir_e, et) = self.check_expr(scope, e, line)?;
            if et != ValueType::U64 {
                return Err(CompileError::TypeMismatch {
                    line,
                    case: Case::Genitive,
                    expected: "U64",
                    found: format!("{et:?}"),
                });
            }
            Some(ir_e)
        } else {
            None
        };

        let in2_arg = if sig.has_in2 {
            let e = req_expr(&cases.against, line, verb, Case::AblativeAgainst)?;
            let (ir_e, et) = self.check_expr(scope, e, line)?;
            if et != ValueType::U64 {
                return Err(CompileError::TypeMismatch {
                    line,
                    case: Case::AblativeAgainst,
                    expected: "U64",
                    found: format!("{et:?}"),
                });
            }
            Some(ir_e)
        } else {
            None
        };

        let mut_arg = if sig.has_mut {
            let t = req(&cases.accusative, line, verb, Case::Accusative)?;
            scope.expect_type(t, line, Case::Accusative, ValueType::U64, false, false)?;
            Some(t.to_string())
        } else {
            None
        };

        let out_arg = if sig.has_out {
            let d = req(&cases.dative, line, verb, Case::Dative)?;
            let _ = self.bind_or_get_u64(scope, d, line)?;
            Some(d.to_string())
        } else {
            None
        };

        Ok(IrStmt::UserCall {
            verb: verb.to_string(),
            in_arg,
            in2_arg,
            mut_arg,
            out_arg,
            via_cap,
            arena_cap,
            fuel_cap,
        })
    }

    fn check_builtin_call(
        &self,
        scope: &mut Scope,
        line: usize,
        verb: &str,
        cases: &CaseSlots,
        body: Option<&[Stmt]>,
        _in_conditional: bool,
    ) -> Result<IrStmt, CompileError> {
        let is_block_verb = matches!(verb, "replaying" | "looping");
        if is_block_verb && body.is_none() {
            return Err(CompileError::Parse {
                line,
                msg: format!("`{verb}` requires a `{{ ... }}` block"),
            });
        }
        if !is_block_verb && body.is_some() {
            return Err(CompileError::Parse {
                line,
                msg: format!("`{verb}` does not accept a block"),
            });
        }

        if !matches!(verb, "set-field") && cases.accusative_field.is_some() {
            return Err(CompileError::UnexpectedCase {
                line,
                verb: verb.to_string(),
                case: Case::Accusative,
            });
        }
        if !matches!(verb, "sock-pair") && cases.dative2.is_some() {
            return Err(CompileError::UnexpectedCase {
                line,
                verb: verb.to_string(),
                case: Case::Dative,
            });
        }

        match verb {
            "boot-wal" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Nominative,
                        Case::Genitive,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let fuel = req(&cases.nominative, line, verb, Case::Nominative)?;
                scope.expect_type(fuel, line, Case::Nominative, ValueType::Fuel, true, false)?;
                let (key_ir, kt) =
                    self.check_expr(scope, req_expr(&cases.genitive, line, verb, Case::Genitive)?, line)?;
                if kt != ValueType::Key16 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Key16",
                        found: format!("{kt:?}"),
                    });
                }
                let storage = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(
                    storage,
                    line,
                    Case::Instrumental,
                    ValueType::BlockStore,
                    true,
                    false,
                )?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Wal),
                )?;
                Ok(IrStmt::BootWal {
                    fuel: fuel.to_string(),
                    key: key_ir,
                    storage: storage.to_string(),
                    out: out.to_string(),
                })
            }
            "add-append" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Nominative,
                        Case::Accusative,
                        Case::Genitive,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let fuel = req(&cases.nominative, line, verb, Case::Nominative)?;
                scope.expect_type(fuel, line, Case::Nominative, ValueType::Fuel, true, false)?;
                let wal = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(wal, line, Case::Accusative, ValueType::Wal, false, false)?;
                let (payload, pt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if pt != ValueType::Bytes {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Bytes",
                        found: format!("{pt:?}"),
                    });
                }
                let storage = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(
                    storage,
                    line,
                    Case::Instrumental,
                    ValueType::BlockStore,
                    true,
                    false,
                )?;
                if let Some(d) = &cases.dative {
                    let _ = self.bind_or_get_u64(scope, d, line)?;
                }
                Ok(IrStmt::AddAppend {
                    fuel: fuel.to_string(),
                    wal: wal.to_string(),
                    payload,
                    storage: storage.to_string(),
                    out: cases.dative.clone(),
                })
            }
            "seal-commit" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Nominative,
                        Case::Accusative,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let fuel = req(&cases.nominative, line, verb, Case::Nominative)?;
                scope.expect_type(fuel, line, Case::Nominative, ValueType::Fuel, true, false)?;
                let wal = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(wal, line, Case::Accusative, ValueType::Wal, false, false)?;
                let storage = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(
                    storage,
                    line,
                    Case::Instrumental,
                    ValueType::BlockStore,
                    true,
                    false,
                )?;
                if let Some(d) = &cases.dative {
                    let _ = self.bind_or_get_u64(scope, d, line)?;
                }
                Ok(IrStmt::SealCommit {
                    fuel: fuel.to_string(),
                    wal: wal.to_string(),
                    storage: storage.to_string(),
                    out: cases.dative.clone(),
                })
            }
            "seal-close" => {
                forbid_cases(cases, line, verb, &[Case::Accusative])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                let b = scope.get_checked(target, line, false)?;
                if b.class != ResourceClass::Live {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "live resource",
                        found: format!("{:?} {:?}", b.class, b.ty),
                    });
                }
                if b.ty == ValueType::Fd {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "non-Fd live resource (use close-fd)",
                        found: "Fd".into(),
                    });
                }
                if b.ty == ValueType::Sock {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "non-Sock live resource (use close-sock)",
                        found: "Sock".into(),
                    });
                }
                if b.ty == ValueType::EpollFd {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "non-EpollFd live resource (use close-epoll)",
                        found: "EpollFd".into(),
                    });
                }
                if b.ty == ValueType::DynLib {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "non-DynLib live resource (use ffi-close)",
                        found: "DynLib".into(),
                    });
                }
                scope.bindings.get_mut(target).expect("exists").state = BindingState::Consumed;
                Ok(IrStmt::SealClose {
                    target: target.to_string(),
                })
            }
            "wipe-secret" => {
                forbid_cases(cases, line, verb, &[Case::Accusative])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(target, line, Case::Accusative, ValueType::Key16, false, false)?;
                scope.bindings.get_mut(target).expect("exists").state = BindingState::Consumed;
                Ok(IrStmt::WipeSecret {
                    target: target.to_string(),
                })
            }
            "alloc-bytes" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Genitive, Case::Dative],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(
                    arena,
                    line,
                    Case::Locative,
                    ValueType::PingPongArena,
                    true,
                    false,
                )?;
                let (len, lt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if lt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{lt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Raw, ValueType::BytesMut),
                )?;
                Ok(IrStmt::AllocBytes {
                    arena: arena.to_string(),
                    len,
                    out: out.to_string(),
                })
            }
            "swap-arena" => {
                forbid_cases(cases, line, verb, &[Case::Accusative])?;
                let arena = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(
                    arena,
                    line,
                    Case::Accusative,
                    ValueType::PingPongArena,
                    true,
                    false,
                )?;
                let b = scope.bindings.get_mut(arena).expect("exists");
                if b.arena_state != ArenaState::Idle {
                    return Err(CompileError::InvalidArenaState {
                        line,
                        verb: verb.to_string(),
                        name: arena.to_string(),
                        expected: "Idle",
                    });
                }
                b.arena_state = ArenaState::StandbyFlushing;
                Ok(IrStmt::SwapArena {
                    arena: arena.to_string(),
                })
            }
            "wipe-standby" => {
                forbid_cases(cases, line, verb, &[Case::Accusative])?;
                let arena = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(
                    arena,
                    line,
                    Case::Accusative,
                    ValueType::PingPongArena,
                    true,
                    false,
                )?;
                let b = scope.bindings.get_mut(arena).expect("exists");
                if b.arena_state != ArenaState::StandbyFlushing {
                    return Err(CompileError::InvalidArenaState {
                        line,
                        verb: verb.to_string(),
                        name: arena.to_string(),
                        expected: "StandbyFlushing (must call swap-arena first)",
                    });
                }
                b.arena_state = ArenaState::Idle;
                Ok(IrStmt::WipeStandby {
                    arena: arena.to_string(),
                })
            }
            "alloc-slot" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Accusative, Case::Dative],
                )?;
                let pool = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(pool, line, Case::Locative, ValueType::FixedPool, true, false)?;
                let item = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(item, line, Case::Accusative, ValueType::Ticket, false, false)?;
                if scope.bindings.get(item).expect("exists").class == ResourceClass::Live {
                    scope.bindings.get_mut(item).expect("exists").state = BindingState::Consumed;
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Handle),
                )?;
                Ok(IrStmt::AllocSlot {
                    pool: pool.to_string(),
                    item: item.to_string(),
                    out: out.to_string(),
                })
            }
            "free-slot" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Accusative, Case::Dative],
                )?;
                let pool = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(pool, line, Case::Locative, ValueType::FixedPool, true, false)?;
                let handle = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(handle, line, Case::Accusative, ValueType::Handle, false, false)?;
                scope.bindings.get_mut(handle).expect("exists").state = BindingState::Consumed;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Raw, ValueType::OptRaw),
                )?;
                Ok(IrStmt::FreeSlot {
                    pool: pool.to_string(),
                    handle: handle.to_string(),
                    out: out.to_string(),
                })
            }
            "step-ctrl" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Accusative, Case::Genitive, Case::Dative],
                )?;
                let ctrl = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(
                    ctrl,
                    line,
                    Case::Accusative,
                    ValueType::Controller,
                    true,
                    false,
                )?;
                let (tel, tt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if tt != ValueType::Telemetry {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Telemetry",
                        found: format!("{tt:?}"),
                    });
                }
                if let Some(d) = &cases.dative {
                    scope.insert_new(
                        d.clone(),
                        Binding::simple(line, ResourceClass::Raw, ValueType::Decision),
                    )?;
                }
                Ok(IrStmt::StepCtrl {
                    ctrl: ctrl.to_string(),
                    telemetry: tel,
                    out: cases.dative.clone(),
                })
            }
            "send-signal" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Vocative, Case::Genitive, Case::Instrumental],
                )?;
                let peer = req(&cases.vocative, line, verb, Case::Vocative)?;
                scope.expect_type(peer, line, Case::Vocative, ValueType::PeerId, false, false)?;
                let (frame, ft) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if ft != ValueType::Bytes {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Bytes",
                        found: format!("{ft:?}"),
                    });
                }
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(
                    net,
                    line,
                    Case::Instrumental,
                    ValueType::Transport,
                    true,
                    false,
                )?;
                Ok(IrStmt::SendSignal {
                    peer: peer.to_string(),
                    frame,
                    net: net.to_string(),
                })
            }
            "out-log" => {
                // `out-log` strictly requires an explicit `via log: Logger` capability.
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Instrumental])?;
                let (val, _) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                let logger = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(
                    logger,
                    line,
                    Case::Instrumental,
                    ValueType::Logger,
                    true,
                    false,
                )?;
                Ok(IrStmt::OutLog {
                    val,
                    logger: logger.to_string(),
                })
            }
            "replaying" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Nominative,
                        Case::Genitive,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let fuel = req(&cases.nominative, line, verb, Case::Nominative)?;
                scope.expect_type(fuel, line, Case::Nominative, ValueType::Fuel, true, false)?;
                let (wal_ir, wt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                let IrExpr::Var { name: wal_name, .. } = wal_ir else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Wal identifier",
                        found: format!("{wt:?}"),
                    });
                };
                if wt != ValueType::Wal {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Wal",
                        found: format!("{wt:?}"),
                    });
                }
                let storage = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(
                    storage,
                    line,
                    Case::Instrumental,
                    ValueType::BlockStore,
                    true,
                    false,
                )?;
                let rec = req(&cases.dative, line, verb, Case::Dative)?;

                let mut inner = scope.clone();
                inner.bindings.get_mut(fuel).expect("exists").state = BindingState::Locked;
                inner.bindings.get_mut(storage).expect("exists").state = BindingState::Locked;
                inner.bindings.get_mut(&wal_name).expect("exists").state = BindingState::Locked;
                inner.insert_new(
                    rec.to_string(),
                    Binding::simple(line, ResourceClass::Raw, ValueType::Bytes),
                )?;
                let ir_body = self.check_stmts(body.expect("block"), &mut inner, true, false)?;
                for (name, b) in &inner.bindings {
                    if !scope.bindings.contains_key(name)
                        && b.class == ResourceClass::Live
                        && b.state == BindingState::Active
                    {
                        return Err(CompileError::OrphanedLiveResource {
                            line: b.line,
                            name: name.clone(),
                        });
                    }
                }
                Ok(IrStmt::Replaying {
                    fuel: fuel.to_string(),
                    wal: wal_name,
                    storage: storage.to_string(),
                    rec: rec.to_string(),
                    body: ir_body,
                })
            }

            // ---- Shared / x64 Bare-Metal Verbs ----
            "set-fuel" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Genitive])?;
                let fuel = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(fuel, line, Case::Accusative, ValueType::Fuel, true, false)?;
                let (amount, at) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if at != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{at:?}"),
                    });
                }
                Ok(IrStmt::SetFuel {
                    fuel: fuel.to_string(),
                    amount,
                })
            }
            "fuel-left" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Dative])?;
                let (f_ir, ft) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                let IrExpr::Var { name: fuel, .. } = f_ir else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "cap Fuel",
                        found: format!("{ft:?}"),
                    });
                };
                scope.expect_type(&fuel, line, Case::Genitive, ValueType::Fuel, true, false)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::FuelLeft {
                    fuel,
                    out: out.to_string(),
                })
            }
            "set-val" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Dative])?;
                let gen_expr = req_expr(&cases.genitive, line, verb, Case::Genitive)?;
                let (val, vt) = self.check_expr(scope, gen_expr, line)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                if vt == ValueType::F64 {
                    let is_new = self.bind_or_get_f64(scope, out, line)?;
                    return Ok(IrStmt::SetF64 {
                        val,
                        out: out.to_string(),
                        is_new,
                    });
                }
                let is_proven_opt = matches!(&val, IrExpr::Var { name, ty: ValueType::OptRaw }
                    if scope.bindings.get(name).is_some_and(|b| b.proven_some));
                if vt != ValueType::U64 && !is_proven_opt {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{vt:?}"),
                    });
                }
                let is_new = self.bind_or_get_u64(scope, out, line)?;
                let enum_hint = self.infer_enum_name(scope, gen_expr);
                if let Some(b) = scope.bindings.get_mut(out) {
                    b.enum_name = enum_hint;
                }
                Ok(IrStmt::SetVal {
                    val,
                    out: out.to_string(),
                    is_new,
                })
            }
            "set-f64" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Dative])?;
                let gen_expr = req_expr(&cases.genitive, line, verb, Case::Genitive)?;
                let (val, vt) = self.check_expr(scope, gen_expr, line)?;
                if vt != ValueType::F64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "F64",
                        found: format!("{vt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let is_new = self.bind_or_get_f64(scope, out, line)?;
                Ok(IrStmt::SetF64 {
                    val,
                    out: out.to_string(),
                    is_new,
                })
            }
            "add-f64" | "sub-f64" | "mul-f64" | "div-f64" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Genitive])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(target, line, Case::Accusative, ValueType::F64, false, false)?;
                let (rhs, rt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if rt != ValueType::F64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "F64",
                        found: format!("{rt:?}"),
                    });
                }
                let op = match verb {
                    "add-f64" => BinOp::Add,
                    "sub-f64" => BinOp::Sub,
                    "mul-f64" => BinOp::Mul,
                    _ => BinOp::Div,
                };
                Ok(IrStmt::AssignF64BinOp {
                    op,
                    target: target.to_string(),
                    rhs,
                })
            }
            "sqrt-f64" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Dative])?;
                let (src, st) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if st != ValueType::F64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "F64",
                        found: format!("{st:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_f64(scope, out, line)?;
                Ok(IrStmt::SqrtF64 {
                    src,
                    out: out.to_string(),
                })
            }
            "neg-f64" => {
                forbid_cases(cases, line, verb, &[Case::Accusative])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(target, line, Case::Accusative, ValueType::F64, false, false)?;
                Ok(IrStmt::NegF64 {
                    target: target.to_string(),
                })
            }
            "u64-to-f64" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Dative])?;
                let (src, st) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if st != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{st:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_f64(scope, out, line)?;
                Ok(IrStmt::U64ToF64 {
                    src,
                    out: out.to_string(),
                })
            }
            "f64-to-u64" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Dative])?;
                let (src, st) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if st != ValueType::F64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "F64",
                        found: format!("{st:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::F64ToU64 {
                    src,
                    out: out.to_string(),
                })
            }
            "load-f64" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Genitive, Case::AblativeFrom, Case::Dative],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let addr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (addr, at) = self.check_expr(scope, addr_expr, line)?;
                if at != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 address",
                        found: format!("{at:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_f64(scope, out, line)?;
                Ok(IrStmt::LoadF64 {
                    arena: arena.to_string(),
                    addr,
                    out: out.to_string(),
                })
            }
            "store-f64" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::AblativeFrom, Case::Genitive],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let (addr, at) = self.check_expr(
                    scope,
                    req_expr(&cases.from, line, verb, Case::AblativeFrom)?,
                    line,
                )?;
                let (val, vt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if at != ValueType::U64 || vt != ValueType::F64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::AblativeFrom,
                        expected: "U64 addr, F64 val",
                        found: format!("{at:?}, {vt:?}"),
                    });
                }
                Ok(IrStmt::StoreF64 {
                    arena: arena.to_string(),
                    addr,
                    val,
                })
            }
            "out-f64" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Instrumental])?;
                let stdout = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(
                    stdout,
                    line,
                    Case::Instrumental,
                    ValueType::Stdout,
                    true,
                    false,
                )?;
                let (val, vt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if vt != ValueType::F64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "F64",
                        found: format!("{vt:?}"),
                    });
                }
                Ok(IrStmt::OutF64 {
                    val,
                    stdout: stdout.to_string(),
                })
            }
            "set-some" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Dative])?;
                let (val, vt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                let is_proven_opt = matches!(&val, IrExpr::Var { name, ty: ValueType::OptRaw }
                    if scope.bindings.get(name).is_some_and(|b| b.proven_some));
                if vt != ValueType::U64 && !is_proven_opt {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{vt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let is_new = self.bind_or_get_opt(scope, out, line)?;
                Ok(IrStmt::SetSome {
                    val,
                    out: out.to_string(),
                    is_new,
                })
            }
            "set-none" => {
                forbid_cases(cases, line, verb, &[Case::Dative])?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let is_new = self.bind_or_get_opt(scope, out, line)?;
                Ok(IrStmt::SetNone {
                    out: out.to_string(),
                    is_new,
                })
            }
            "add-val" | "sub-val" | "mul-val" | "div-val" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Genitive])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(target, line, Case::Accusative, ValueType::U64, false, false)?;
                let (rhs, rt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if rt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{rt:?}"),
                    });
                }
                let op = match verb {
                    "add-val" => BinOp::Add,
                    "sub-val" => BinOp::Sub,
                    "mul-val" => BinOp::Mul,
                    _ => BinOp::Div,
                };
                Ok(IrStmt::AssignBinOp {
                    op,
                    target: target.to_string(),
                    rhs,
                })
            }
            "rol-u32" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Genitive])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(target, line, Case::Accusative, ValueType::U64, false, false)?;
                let (shift, st) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if st != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{st:?}"),
                    });
                }
                Ok(IrStmt::RolU32 {
                    target: target.to_string(),
                    shift,
                })
            }
            "add-u32" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Genitive])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(target, line, Case::Accusative, ValueType::U64, false, false)?;
                let (rhs, rt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if rt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{rt:?}"),
                    });
                }
                Ok(IrStmt::AddU32 {
                    target: target.to_string(),
                    rhs,
                })
            }
            "diff" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::AblativeFrom, Case::AblativeAgainst, Case::Dative],
                )?;
                let (lhs, lt) = self.check_expr(
                    scope,
                    req_expr(&cases.from, line, verb, Case::AblativeFrom)?,
                    line,
                )?;
                let (rhs, rt) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if lt != ValueType::U64 || rt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::AblativeFrom,
                        expected: "U64",
                        found: format!("{lt:?}, {rt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let is_new = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::Diff {
                    lhs,
                    rhs,
                    out: out.to_string(),
                    is_new,
                })
            }
            "xor-state" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Genitive])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(target, line, Case::Accusative, ValueType::U64, false, false)?;
                let (mask, mt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if mt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{mt:?}"),
                    });
                }
                Ok(IrStmt::XorState {
                    target: target.to_string(),
                    mask,
                })
            }
            "cuo-flip" => {
                forbid_cases(cases, line, verb, &[Case::Accusative])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(target, line, Case::Accusative, ValueType::U64, false, false)?;
                Ok(IrStmt::CuoFlip {
                    target: target.to_string(),
                })
            }
            "zong-swap" => {
                forbid_cases(cases, line, verb, &[Case::Accusative])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(target, line, Case::Accusative, ValueType::U64, false, false)?;
                Ok(IrStmt::ZongSwap {
                    target: target.to_string(),
                })
            }
            "kingwen-step" => {
                forbid_cases(cases, line, verb, &[Case::Accusative])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(target, line, Case::Accusative, ValueType::U64, false, false)?;
                Ok(IrStmt::KingWenStep {
                    target: target.to_string(),
                })
            }
            "alloc-slab" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Genitive, Case::Dative],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let (size, st) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if st != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{st:?}"),
                    });
                }
                if let Some(d) = &cases.dative {
                    let _ = self.bind_or_get_u64(scope, d, line)?;
                }
                Ok(IrStmt::AllocSlab {
                    arena: arena.to_string(),
                    size,
                    out: cases.dative.clone(),
                })
            }
            "try-alloc-slab" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Genitive, Case::Dative],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let (size, st) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if st != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{st:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_opt(scope, out, line)?;
                Ok(IrStmt::TryAllocSlab {
                    arena: arena.to_string(),
                    size,
                    out: out.to_string(),
                })
            }
            "alloc-struct" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Genitive, Case::Dative],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let Expr::Ident(struct_name) = req_expr(&cases.genitive, line, verb, Case::Genitive)? else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "struct name",
                        found: "expression".into(),
                    });
                };
                let sdef = self.structs.get(struct_name).ok_or_else(|| {
                    CompileError::UnknownStruct {
                        line,
                        name: struct_name.clone(),
                    }
                })?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding {
                        line,
                        class: ResourceClass::Raw,
                        ty: ValueType::Ptr,
                        state: BindingState::Active,
                        arena_state: ArenaState::Idle,
                        struct_name: Some(struct_name.clone()),
                        enum_name: None,
                        proven_some: false,
                    },
                )?;
                Ok(IrStmt::AllocStruct {
                    arena: arena.to_string(),
                    struct_name: struct_name.clone(),
                    size: sdef.size,
                    out: out.to_string(),
                })
            }
            "get-field" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Genitive, Case::Dative],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let Expr::Field { base, field } = req_expr(&cases.genitive, line, verb, Case::Genitive)? else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "ptr.field",
                        found: "non-field expression".into(),
                    });
                };
                let b = scope.get_checked(base, line, false)?;
                if b.ty != ValueType::Ptr {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Ptr",
                        found: format!("{:?}", b.ty),
                    });
                }
                let sname = b.struct_name.as_deref().ok_or_else(|| CompileError::UnknownStruct {
                    line,
                    name: base.clone(),
                })?;
                let sdef = self.structs.get(sname).ok_or_else(|| CompileError::UnknownStruct {
                    line,
                    name: sname.to_string(),
                })?;
                let sf = sdef.find_field(field).ok_or_else(|| CompileError::UnknownField {
                    line,
                    struct_name: sname.to_string(),
                    field: field.clone(),
                })?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::GetField {
                    arena: arena.to_string(),
                    ptr: base.clone(),
                    field: field.clone(),
                    offset: sf.offset,
                    width: field_width(sf.ty),
                    out: out.to_string(),
                })
            }
            "set-field" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Accusative, Case::Genitive],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let base = req(&cases.accusative, line, verb, Case::Accusative)?;
                let field = cases.accusative_field.as_deref().ok_or_else(|| CompileError::TypeMismatch {
                    line,
                    case: Case::Accusative,
                    expected: "!ptr.field",
                    found: format!("!{base}"),
                })?;
                let b = scope.get_checked(base, line, false)?;
                if b.ty != ValueType::Ptr {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "Ptr",
                        found: format!("{:?}", b.ty),
                    });
                }
                let sname = b.struct_name.as_deref().ok_or_else(|| CompileError::UnknownStruct {
                    line,
                    name: base.to_string(),
                })?;
                let sdef = self.structs.get(sname).ok_or_else(|| CompileError::UnknownStruct {
                    line,
                    name: sname.to_string(),
                })?;
                let sf = sdef.find_field(field).ok_or_else(|| CompileError::UnknownField {
                    line,
                    struct_name: sname.to_string(),
                    field: field.to_string(),
                })?;
                let (val, vt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                let is_proven_opt = matches!(&val, IrExpr::Var { name, ty: ValueType::OptRaw }
                    if scope.bindings.get(name).is_some_and(|b| b.proven_some));
                if vt != ValueType::U64 && !is_proven_opt {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{vt:?}"),
                    });
                }
                Ok(IrStmt::SetField {
                    arena: arena.to_string(),
                    ptr: base.to_string(),
                    field: field.to_string(),
                    offset: sf.offset,
                    width: field_width(sf.ty),
                    val,
                })
            }
            "arena-used" => {
                forbid_cases(cases, line, verb, &[Case::Locative, Case::Dative])?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::ArenaUsed {
                    arena: arena.to_string(),
                    out: out.to_string(),
                })
            }
            "wipe-arena" => {
                forbid_cases(cases, line, verb, &[Case::Accusative])?;
                let arena = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(arena, line, Case::Accusative, ValueType::Arena, true, false)?;
                Ok(IrStmt::WipeArena {
                    arena: arena.to_string(),
                })
            }
            "load-u8" | "load-u32" | "load-u64" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Genitive, Case::AblativeFrom, Case::Dative],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let addr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (addr, at) = self.check_expr(scope, addr_expr, line)?;
                if at != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 address",
                        found: format!("{at:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                let width = match verb {
                    "load-u8" => MemWidth::U8,
                    "load-u32" => MemWidth::U32,
                    _ => MemWidth::U64,
                };
                Ok(IrStmt::LoadMem {
                    width,
                    arena: arena.to_string(),
                    addr,
                    out: out.to_string(),
                })
            }
            "store-u8" | "store-u32" | "store-u64" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::AblativeFrom, Case::Genitive],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let (addr, at) = self.check_expr(
                    scope,
                    req_expr(&cases.from, line, verb, Case::AblativeFrom)?,
                    line,
                )?;
                let (val, vt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if at != ValueType::U64 || vt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::AblativeFrom,
                        expected: "U64",
                        found: format!("{at:?}, {vt:?}"),
                    });
                }
                let width = match verb {
                    "store-u8" => MemWidth::U8,
                    "store-u32" => MemWidth::U32,
                    _ => MemWidth::U64,
                };
                Ok(IrStmt::StoreMem {
                    width,
                    arena: arena.to_string(),
                    addr,
                    val,
                })
            }
            "mem-copy" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Locative,
                        Case::Accusative,
                        Case::AblativeFrom,
                        Case::AblativeAgainst,
                    ],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let dst = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(dst, line, Case::Accusative, ValueType::U64, false, false)?;
                let (src, st) = self.check_expr(
                    scope,
                    req_expr(&cases.from, line, verb, Case::AblativeFrom)?,
                    line,
                )?;
                let (len, lt) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if st != ValueType::U64 || lt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::AblativeFrom,
                        expected: "U64",
                        found: format!("{st:?}, {lt:?}"),
                    });
                }
                Ok(IrStmt::MemCopy {
                    arena: arena.to_string(),
                    dst: dst.to_string(),
                    src,
                    len,
                })
            }
            "str-copy" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Locative, Case::Genitive, Case::Dative],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let Expr::Str(bytes) = req_expr(&cases.genitive, line, verb, Case::Genitive)? else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "string literal",
                        found: "non-string".into(),
                    });
                };
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::StrCopy {
                    arena: arena.to_string(),
                    bytes: bytes.clone(),
                    out: out.to_string(),
                })
            }
            "arg-count" => {
                forbid_cases(cases, line, verb, &[Case::Instrumental, Case::Dative])?;
                let args = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(args, line, Case::Instrumental, ValueType::Args, true, false)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::ArgCount {
                    args: args.to_string(),
                    out: out.to_string(),
                })
            }
            "arg-len" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Genitive, Case::Instrumental, Case::Dative],
                )?;
                let args = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(args, line, Case::Instrumental, ValueType::Args, true, false)?;
                let (idx, it) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if it != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 index",
                        found: format!("{it:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::ArgLen {
                    args: args.to_string(),
                    idx,
                    out: out.to_string(),
                })
            }
            "arg-copy" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Genitive,
                        Case::Locative,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let args = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(args, line, Case::Instrumental, ValueType::Args, true, false)?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let (idx, it) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if it != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 index",
                        found: format!("{it:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::ArgCopy {
                    args: args.to_string(),
                    arena: arena.to_string(),
                    idx,
                    out: out.to_string(),
                })
            }
            "env-copy" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Genitive,
                        Case::Locative,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let args = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(args, line, Case::Instrumental, ValueType::Args, true, false)?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let (key, kt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if kt != ValueType::U64 && !matches!(key, IrExpr::Str(_)) {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "string literal or U64 pointer",
                        found: format!("{kt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_opt(scope, out, line)?;
                Ok(IrStmt::EnvCopy {
                    args: args.to_string(),
                    arena: arena.to_string(),
                    key,
                    out: out.to_string(),
                })
            }
            "memfd-create" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Genitive, Case::Instrumental, Case::Dative],
                )?;
                let fs = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(fs, line, Case::Instrumental, ValueType::Fs, true, false)?;
                let (name, nt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if nt != ValueType::U64 && !matches!(name, IrExpr::Str(_)) {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "string literal or U64 pointer",
                        found: format!("{nt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Fd),
                )?;
                Ok(IrStmt::MemfdCreate {
                    fs: fs.to_string(),
                    name,
                    out: out.to_string(),
                })
            }
            "ftruncate-fd" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Accusative, Case::Genitive, Case::Instrumental],
                )?;
                let fd = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(fd, line, Case::Accusative, ValueType::Fd, false, false)?;
                let (size, st) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if st != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{st:?}"),
                    });
                }
                let fs = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(fs, line, Case::Instrumental, ValueType::Fs, true, false)?;
                Ok(IrStmt::FtruncateFd {
                    fs: fs.to_string(),
                    fd: fd.to_string(),
                    size,
                })
            }
            "mmap-fd" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Accusative,
                        Case::Genitive,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let fd = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(fd, line, Case::Accusative, ValueType::Fd, false, false)?;
                let (size, st) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if st != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{st:?}"),
                    });
                }
                let fs = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(fs, line, Case::Instrumental, ValueType::Fs, true, false)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::MmapFd {
                    fs: fs.to_string(),
                    fd: fd.to_string(),
                    size,
                    out: out.to_string(),
                })
            }
            "munmap-mem" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Genitive,
                        Case::AblativeFrom,
                        Case::AblativeAgainst,
                        Case::Instrumental,
                    ],
                )?;
                let ptr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (ptr, pt) = self.check_expr(scope, ptr_expr, line)?;
                let (size, st) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) || st != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64/Ptr and U64",
                        found: format!("{pt:?}, {st:?}"),
                    });
                }
                let fs = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(fs, line, Case::Instrumental, ValueType::Fs, true, false)?;
                Ok(IrStmt::MunmapMem {
                    fs: fs.to_string(),
                    ptr,
                    size,
                })
            }
            "fb-store-u32" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Genitive, Case::AblativeFrom, Case::AblativeAgainst],
                )?;
                let ptr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (ptr, pt) = self.check_expr(scope, ptr_expr, line)?;
                let (val, vt) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) || vt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64/Ptr and U64",
                        found: format!("{pt:?}, {vt:?}"),
                    });
                }
                Ok(IrStmt::FbStoreU32 { ptr, val })
            }
            "clock-ns" => {
                forbid_cases(cases, line, verb, &[Case::Instrumental, Case::Dative])?;
                let clock = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(clock, line, Case::Instrumental, ValueType::Clock, true, false)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::ClockNs {
                    clock: clock.to_string(),
                    out: out.to_string(),
                })
            }
            "open-read" | "open-create" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Genitive, Case::Instrumental, Case::Dative],
                )?;
                let fs = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(fs, line, Case::Instrumental, ValueType::Fs, true, false)?;
                let (path, pt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if pt != ValueType::U64 && !matches!(path, IrExpr::Str(_)) {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 path pointer or string literal",
                        found: format!("{pt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Fd),
                )?;
                if verb == "open-read" {
                    Ok(IrStmt::OpenRead {
                        fs: fs.to_string(),
                        path,
                        out: out.to_string(),
                    })
                } else {
                    Ok(IrStmt::OpenCreate {
                        fs: fs.to_string(),
                        path,
                        out: out.to_string(),
                    })
                }
            }
            "try-open-read" | "try-open-create" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Genitive, Case::Instrumental, Case::Dative],
                )?;
                let fs = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(fs, line, Case::Instrumental, ValueType::Fs, true, false)?;
                let (path, pt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if pt != ValueType::U64 && !matches!(path, IrExpr::Str(_)) {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 path pointer or string literal",
                        found: format!("{pt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_opt(scope, out, line)?;
                if verb == "try-open-read" {
                    Ok(IrStmt::TryOpenRead {
                        fs: fs.to_string(),
                        path,
                        out: out.to_string(),
                    })
                } else {
                    Ok(IrStmt::TryOpenCreate {
                        fs: fs.to_string(),
                        path,
                        out: out.to_string(),
                    })
                }
            }
            "unwrap-fd" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Dative])?;
                let opt_fd = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(opt_fd, line, Case::Accusative, ValueType::OptRaw, false, false)?;
                scope.bindings.get_mut(opt_fd).expect("exists").state = BindingState::Consumed;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Fd),
                )?;
                Ok(IrStmt::UnwrapFd {
                    opt_fd: opt_fd.to_string(),
                    out: out.to_string(),
                })
            }
            "read-fd" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Accusative,
                        Case::Locative,
                        Case::Genitive,
                        Case::AblativeFrom,
                        Case::AblativeAgainst,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let fd = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(fd, line, Case::Accusative, ValueType::Fd, false, false)?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let ptr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (ptr, pt) = self.check_expr(scope, ptr_expr, line)?;
                let (max_len, lt) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) || lt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64/Ptr",
                        found: format!("{pt:?}, {lt:?}"),
                    });
                }
                let fs = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(fs, line, Case::Instrumental, ValueType::Fs, true, false)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::ReadFd {
                    fs: fs.to_string(),
                    fd: fd.to_string(),
                    arena: arena.to_string(),
                    ptr,
                    max_len,
                    out: out.to_string(),
                })
            }
            "write-fd" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Accusative,
                        Case::Locative,
                        Case::Genitive,
                        Case::AblativeFrom,
                        Case::AblativeAgainst,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let fd = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(fd, line, Case::Accusative, ValueType::Fd, false, false)?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let ptr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (ptr, pt) = self.check_expr(scope, ptr_expr, line)?;
                let (len, lt) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) || lt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64/Ptr",
                        found: format!("{pt:?}, {lt:?}"),
                    });
                }
                let fs = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(fs, line, Case::Instrumental, ValueType::Fs, true, false)?;
                if let Some(d) = &cases.dative {
                    let _ = self.bind_or_get_u64(scope, d, line)?;
                }
                Ok(IrStmt::WriteFd {
                    fs: fs.to_string(),
                    fd: fd.to_string(),
                    arena: arena.to_string(),
                    ptr,
                    len,
                    out: cases.dative.clone(),
                })
            }
            "chmod-fd" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Accusative, Case::Genitive, Case::Instrumental],
                )?;
                let fd = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(fd, line, Case::Accusative, ValueType::Fd, false, false)?;
                let (mode, mt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if mt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 mode",
                        found: format!("{mt:?}"),
                    });
                }
                let fs = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(fs, line, Case::Instrumental, ValueType::Fs, true, false)?;
                Ok(IrStmt::ChmodFd {
                    fs: fs.to_string(),
                    fd: fd.to_string(),
                    mode,
                })
            }
            "close-fd" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Instrumental])?;
                let fd = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(fd, line, Case::Accusative, ValueType::Fd, false, false)?;
                let fs = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(fs, line, Case::Instrumental, ValueType::Fs, true, false)?;
                scope.bindings.get_mut(fd).expect("exists").state = BindingState::Consumed;
                Ok(IrStmt::CloseFd {
                    fs: fs.to_string(),
                    fd: fd.to_string(),
                })
            }
            "sock-pair" => {
                forbid_cases(cases, line, verb, &[Case::Instrumental, Case::Dative])?;
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(net, line, Case::Instrumental, ValueType::Net, true, false)?;
                let out_a = req(&cases.dative, line, verb, Case::Dative)?;
                let out_b = cases.dative2.as_deref().ok_or_else(|| CompileError::MissingCase {
                    line,
                    verb: verb.to_string(),
                    case: Case::Dative,
                })?;
                if out_a == out_b {
                    return Err(CompileError::AliasedArgs {
                        line,
                        name: out_a.to_string(),
                    });
                }
                scope.insert_new(
                    out_a.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Sock),
                )?;
                scope.insert_new(
                    out_b.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Sock),
                )?;
                Ok(IrStmt::SockPair {
                    net: net.to_string(),
                    out_a: out_a.to_string(),
                    out_b: out_b.to_string(),
                })
            }
            "sock-tcp" => {
                forbid_cases(cases, line, verb, &[Case::Instrumental, Case::Dative])?;
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(net, line, Case::Instrumental, ValueType::Net, true, false)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Sock),
                )?;
                Ok(IrStmt::SockTcp {
                    net: net.to_string(),
                    out: out.to_string(),
                })
            }
            "sock-listen-tcp" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Genitive, Case::Instrumental, Case::Dative],
                )?;
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(net, line, Case::Instrumental, ValueType::Net, true, false)?;
                let (port, pt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if pt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 port",
                        found: format!("{pt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Sock),
                )?;
                Ok(IrStmt::SockListenTcp {
                    net: net.to_string(),
                    port,
                    out: out.to_string(),
                })
            }
            "sock-listen-unix" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Genitive, Case::Instrumental, Case::Dative],
                )?;
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(net, line, Case::Instrumental, ValueType::Net, true, false)?;
                let (path, pt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) && !matches!(path, IrExpr::Str(_)) {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 path pointer or string literal",
                        found: format!("{pt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Sock),
                )?;
                Ok(IrStmt::SockListenUnix {
                    net: net.to_string(),
                    path,
                    out: out.to_string(),
                })
            }
            "try-sock-accept" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Accusative, Case::Instrumental, Case::Dative],
                )?;
                let srv = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(srv, line, Case::Accusative, ValueType::Sock, false, false)?;
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(net, line, Case::Instrumental, ValueType::Net, true, false)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_opt(scope, out, line)?;
                Ok(IrStmt::TrySockAccept {
                    net: net.to_string(),
                    srv: srv.to_string(),
                    out: out.to_string(),
                })
            }
            "unwrap-sock" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Dative])?;
                let opt_sock = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(opt_sock, line, Case::Accusative, ValueType::OptRaw, false, false)?;
                scope.bindings.get_mut(opt_sock).expect("exists").state = BindingState::Consumed;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Sock),
                )?;
                Ok(IrStmt::UnwrapSock {
                    opt_sock: opt_sock.to_string(),
                    out: out.to_string(),
                })
            }
            "sock-unix-connect" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Genitive, Case::Instrumental, Case::Dative],
                )?;
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(net, line, Case::Instrumental, ValueType::Net, true, false)?;
                let (path, pt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) && !matches!(path, IrExpr::Str(_)) {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 path pointer or string literal",
                        found: format!("{pt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::Sock),
                )?;
                Ok(IrStmt::SockUnixConnect {
                    net: net.to_string(),
                    path,
                    out: out.to_string(),
                })
            }
            "sock-send-fd" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Accusative,
                        Case::Locative,
                        Case::Genitive,
                        Case::AblativeFrom,
                        Case::AblativeAgainst,
                        Case::Instrumental,
                    ],
                )?;
                let sock = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(sock, line, Case::Accusative, ValueType::Sock, false, false)?;
                let fd = req(&cases.accusative2, line, verb, Case::Accusative)?;
                scope.expect_type(fd, line, Case::Accusative, ValueType::Fd, false, false)?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let ptr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (ptr, pt) = self.check_expr(scope, ptr_expr, line)?;
                let (len, lt) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) || lt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64/Ptr and U64",
                        found: format!("{pt:?}, {lt:?}"),
                    });
                }
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(net, line, Case::Instrumental, ValueType::Net, true, false)?;
                Ok(IrStmt::SockSendFd {
                    net: net.to_string(),
                    sock: sock.to_string(),
                    fd: fd.to_string(),
                    arena: arena.to_string(),
                    ptr,
                    len,
                })
            }
            "sock-send" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Accusative,
                        Case::Locative,
                        Case::Genitive,
                        Case::AblativeFrom,
                        Case::AblativeAgainst,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let sock = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(sock, line, Case::Accusative, ValueType::Sock, false, false)?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let ptr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (ptr, pt) = self.check_expr(scope, ptr_expr, line)?;
                let (len, lt) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) || lt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64/Ptr",
                        found: format!("{pt:?}, {lt:?}"),
                    });
                }
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(net, line, Case::Instrumental, ValueType::Net, true, false)?;
                if let Some(d) = &cases.dative {
                    let _ = self.bind_or_get_u64(scope, d, line)?;
                }
                Ok(IrStmt::SockSend {
                    net: net.to_string(),
                    sock: sock.to_string(),
                    arena: arena.to_string(),
                    ptr,
                    len,
                    out: cases.dative.clone(),
                })
            }
            "sock-recv" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Accusative,
                        Case::Locative,
                        Case::Genitive,
                        Case::AblativeFrom,
                        Case::AblativeAgainst,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let sock = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(sock, line, Case::Accusative, ValueType::Sock, false, false)?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let ptr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (ptr, pt) = self.check_expr(scope, ptr_expr, line)?;
                let (max_len, lt) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) || lt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64/Ptr",
                        found: format!("{pt:?}, {lt:?}"),
                    });
                }
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(net, line, Case::Instrumental, ValueType::Net, true, false)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::SockRecv {
                    net: net.to_string(),
                    sock: sock.to_string(),
                    arena: arena.to_string(),
                    ptr,
                    max_len,
                    out: out.to_string(),
                })
            }
            "close-sock" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Instrumental])?;
                let sock = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(sock, line, Case::Accusative, ValueType::Sock, false, false)?;
                let net = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(net, line, Case::Instrumental, ValueType::Net, true, false)?;
                scope.bindings.get_mut(sock).expect("exists").state = BindingState::Consumed;
                Ok(IrStmt::CloseSock {
                    net: net.to_string(),
                    sock: sock.to_string(),
                })
            }
            "slice-new" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Locative,
                        Case::Genitive,
                        Case::AblativeFrom,
                        Case::AblativeAgainst,
                        Case::Dative,
                    ],
                )?;
                if let Some(arena) = &cases.locative {
                    scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                }
                let ptr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (ptr, pt) = self.check_expr(scope, ptr_expr, line)?;
                let (len, lt) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) || lt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64/Ptr and U64",
                        found: format!("{pt:?}, {lt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Raw, ValueType::Slice),
                )?;
                Ok(IrStmt::SliceNew {
                    arena: cases.locative.clone(),
                    ptr,
                    len,
                    out: out.to_string(),
                })
            }
            "slice-len" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Dative])?;
                let (s_ir, st) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                let IrExpr::Var { name: slice, .. } = s_ir else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Slice",
                        found: format!("{st:?}"),
                    });
                };
                scope.expect_type(&slice, line, Case::Genitive, ValueType::Slice, false, false)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::SliceLen {
                    slice,
                    out: out.to_string(),
                })
            }
            "slice-get-u8" | "slice-get-u32" | "slice-get-u64" => {
                let width = match verb {
                    "slice-get-u8" => MemWidth::U8,
                    "slice-get-u32" => MemWidth::U32,
                    "slice-get-u64" => MemWidth::U64,
                    _ => unreachable!(),
                };
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Locative,
                        Case::Genitive,
                        Case::AblativeFrom,
                        Case::AblativeAgainst,
                        Case::Dative,
                    ],
                )?;
                if let Some(arena) = &cases.locative {
                    scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                }
                let s_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (s_ir, st) = self.check_expr(scope, s_expr, line)?;
                let IrExpr::Var { name: slice, .. } = s_ir else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Slice",
                        found: format!("{st:?}"),
                    });
                };
                scope.expect_type(&slice, line, Case::Genitive, ValueType::Slice, false, false)?;
                let (idx, it) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if it != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::AblativeAgainst,
                        expected: "U64 index",
                        found: format!("{it:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::SliceGet {
                    width,
                    arena: cases.locative.clone(),
                    slice,
                    idx,
                    out: out.to_string(),
                })
            }
            "slice-set-u8" | "slice-set-u32" | "slice-set-u64" => {
                let width = match verb {
                    "slice-set-u8" => MemWidth::U8,
                    "slice-set-u32" => MemWidth::U32,
                    "slice-set-u64" => MemWidth::U64,
                    _ => unreachable!(),
                };
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Locative,
                        Case::Accusative,
                        Case::AblativeAgainst,
                        Case::Genitive,
                    ],
                )?;
                if let Some(arena) = &cases.locative {
                    scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                }
                let slice = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(slice, line, Case::Accusative, ValueType::Slice, false, false)?;
                let (idx, it) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if it != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::AblativeAgainst,
                        expected: "U64 index",
                        found: format!("{it:?}"),
                    });
                }
                let (val, vt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if vt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{vt:?}"),
                    });
                }
                Ok(IrStmt::SliceSet {
                    width,
                    arena: cases.locative.clone(),
                    slice: slice.to_string(),
                    idx,
                    val,
                })
            }
            "rand-bytes" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Locative,
                        Case::Genitive,
                        Case::AblativeFrom,
                        Case::AblativeAgainst,
                        Case::Instrumental,
                    ],
                )?;
                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;
                let ptr_expr = cases
                    .genitive
                    .as_ref()
                    .or(cases.from.as_ref())
                    .ok_or_else(|| CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    })?;
                let (ptr, pt) = self.check_expr(scope, ptr_expr, line)?;
                let (len, lt) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if !matches!(pt, ValueType::U64 | ValueType::Ptr) || lt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64/Ptr and U64",
                        found: format!("{pt:?}, {lt:?}"),
                    });
                }
                let rng = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(rng, line, Case::Instrumental, ValueType::Rng, true, false)?;
                Ok(IrStmt::RandBytes {
                    arena: arena.to_string(),
                    rng: rng.to_string(),
                    ptr,
                    len,
                })
            }
            "epoll-create" => {
                forbid_cases(cases, line, verb, &[Case::Instrumental, Case::Dative])?;
                let cap = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                self.expect_epoll_cap(scope, cap, line)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::EpollFd),
                )?;
                Ok(IrStmt::EpollCreate {
                    cap: cap.to_string(),
                    out: out.to_string(),
                })
            }
            "epoll-add" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Accusative,
                        Case::Genitive,
                        Case::AblativeAgainst,
                        Case::Instrumental,
                    ],
                )?;
                let ep = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(ep, line, Case::Accusative, ValueType::EpollFd, false, false)?;
                let (fd_ir, ft) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                let IrExpr::Var { name: fd, .. } = fd_ir else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Sock or Fd",
                        found: format!("{ft:?}"),
                    });
                };
                if !matches!(ft, ValueType::Sock | ValueType::Fd) {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "Sock or Fd",
                        found: format!("{ft:?}"),
                    });
                }
                let (events, et) = self.check_expr(
                    scope,
                    req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                    line,
                )?;
                if et != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::AblativeAgainst,
                        expected: "U64 events bitmask",
                        found: format!("{et:?}"),
                    });
                }
                let cap = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                self.expect_epoll_cap(scope, cap, line)?;
                Ok(IrStmt::EpollAdd {
                    cap: cap.to_string(),
                    ep: ep.to_string(),
                    fd,
                    events,
                })
            }
            "epoll-wait" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[
                        Case::Accusative,
                        Case::Genitive,
                        Case::Instrumental,
                        Case::Dative,
                    ],
                )?;
                let ep = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(ep, line, Case::Accusative, ValueType::EpollFd, false, false)?;
                let (timeout_ms, tt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if tt != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64 timeout_ms",
                        found: format!("{tt:?}"),
                    });
                }
                let cap = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                self.expect_epoll_cap(scope, cap, line)?;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_u64(scope, out, line)?;
                Ok(IrStmt::EpollWait {
                    cap: cap.to_string(),
                    ep: ep.to_string(),
                    timeout_ms,
                    out: out.to_string(),
                })
            }
            "close-epoll" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Instrumental])?;
                let ep = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(ep, line, Case::Accusative, ValueType::EpollFd, false, false)?;
                let cap = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                self.expect_epoll_cap(scope, cap, line)?;
                scope.bindings.get_mut(ep).expect("exists").state = BindingState::Consumed;
                Ok(IrStmt::CloseEpoll {
                    cap: cap.to_string(),
                    ep: ep.to_string(),
                })
            }
            "try-ffi-open" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Instrumental, Case::Dative])?;
                let ffi = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(ffi, line, Case::Instrumental, ValueType::Ffi, true, false)?;
                let path_expr = req_expr(&cases.genitive, line, verb, Case::Genitive)?;
                let (path, pt) = self.check_expr(scope, path_expr, line)?;
                if !matches!(pt, ValueType::Bytes | ValueType::U64 | ValueType::Ptr) {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "string literal or U64/Ptr C-string",
                        found: format!("{pt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_opt(scope, out, line)?;
                Ok(IrStmt::TryFfiOpen {
                    ffi: ffi.to_string(),
                    path,
                    out: out.to_string(),
                })
            }
            "unwrap-lib" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Dative])?;
                let opt_lib = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(opt_lib, line, Case::Accusative, ValueType::OptRaw, false, false)?;
                scope.bindings.get_mut(opt_lib).expect("exists").state = BindingState::Consumed;
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                scope.insert_new(
                    out.to_string(),
                    Binding::simple(line, ResourceClass::Live, ValueType::DynLib),
                )?;
                Ok(IrStmt::UnwrapLib {
                    opt_lib: opt_lib.to_string(),
                    out: out.to_string(),
                })
            }
            "ffi-sym" => {
                forbid_cases(
                    cases,
                    line,
                    verb,
                    &[Case::Accusative, Case::Genitive, Case::Instrumental, Case::Dative],
                )?;
                let lib = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(lib, line, Case::Accusative, ValueType::DynLib, false, false)?;
                let ffi = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(ffi, line, Case::Instrumental, ValueType::Ffi, true, false)?;
                let name_expr = req_expr(&cases.genitive, line, verb, Case::Genitive)?;
                let (name, nt) = self.check_expr(scope, name_expr, line)?;
                if !matches!(nt, ValueType::Bytes | ValueType::U64 | ValueType::Ptr) {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "string literal or U64/Ptr C-string",
                        found: format!("{nt:?}"),
                    });
                }
                let out = req(&cases.dative, line, verb, Case::Dative)?;
                let _ = self.bind_or_get_opt(scope, out, line)?;
                Ok(IrStmt::FfiSym {
                    ffi: ffi.to_string(),
                    lib: lib.to_string(),
                    name,
                    out: out.to_string(),
                })
            }
            "ffi-close" => {
                forbid_cases(cases, line, verb, &[Case::Accusative, Case::Instrumental])?;
                let lib = req(&cases.accusative, line, verb, Case::Accusative)?;
                scope.expect_type(lib, line, Case::Accusative, ValueType::DynLib, false, false)?;
                let ffi = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(ffi, line, Case::Instrumental, ValueType::Ffi, true, false)?;
                scope.bindings.get_mut(lib).expect("exists").state = BindingState::Consumed;
                Ok(IrStmt::FfiClose {
                    ffi: ffi.to_string(),
                    lib: lib.to_string(),
                })
            }
            "ffi-call" => {
                forbid_cases(cases, line, verb, &[Case::Instrumental, Case::Dative])?;
                let ffi = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(ffi, line, Case::Instrumental, ValueType::Ffi, true, false)?;
                if cases.extra_genitives.is_empty() {
                    return Err(CompileError::MissingCase {
                        line,
                        verb: verb.to_string(),
                        case: Case::Genitive,
                    });
                }
                if cases.extra_genitives.len() > 7 {
                    return Err(CompileError::Parse {
                        line,
                        msg: format!(
                            "ffi-call supports 0..=6 arguments (got {})",
                            cases.extra_genitives.len() - 1
                        ),
                    });
                }
                let (func, ft) = self.check_expr(scope, &cases.extra_genitives[0], line)?;
                let fn_is_proven_opt = matches!(&func, IrExpr::Var { name, ty: ValueType::OptRaw }
                    if scope.bindings.get(name).is_some_and(|b| b.proven_some));
                if !matches!(ft, ValueType::U64 | ValueType::Ptr) && !fn_is_proven_opt {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64/Ptr function pointer",
                        found: format!("{ft:?}"),
                    });
                }
                let mut ir_args = Vec::with_capacity(cases.extra_genitives.len() - 1);
                for arg_expr in &cases.extra_genitives[1..] {
                    let (a, at) = self.check_expr(scope, arg_expr, line)?;
                    if !matches!(at, ValueType::U64 | ValueType::Ptr | ValueType::F64) {
                        return Err(CompileError::TypeMismatch {
                            line,
                            case: Case::Genitive,
                            expected: "U64/Ptr/F64 argument",
                            found: format!("{at:?}"),
                        });
                    }
                    ir_args.push(a);
                }
                if let Some(d) = &cases.dative {
                    let _ = self.bind_or_get_u64(scope, d, line)?;
                }
                Ok(IrStmt::FfiCall {
                    ffi: ffi.to_string(),
                    func,
                    args: ir_args,
                    out: cases.dative.clone(),
                })
            }
            "wipe-live" => {
                forbid_cases(cases, line, verb, &[Case::Accusative])?;
                let target = req(&cases.accusative, line, verb, Case::Accusative)?;
                let b = scope.get_checked(target, line, false)?;
                if b.class != ResourceClass::Live {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "live resource",
                        found: format!("{:?} {:?}", b.class, b.ty),
                    });
                }
                if b.ty == ValueType::Fd {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "non-Fd live resource (use close-fd)",
                        found: "Fd".into(),
                    });
                }
                if b.ty == ValueType::Sock {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "non-Sock live resource (use close-sock)",
                        found: "Sock".into(),
                    });
                }
                if b.ty == ValueType::EpollFd {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "non-EpollFd live resource (use close-epoll)",
                        found: "EpollFd".into(),
                    });
                }
                if b.ty == ValueType::DynLib {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Accusative,
                        expected: "non-DynLib live resource (use ffi-close)",
                        found: "DynLib".into(),
                    });
                }
                scope.bindings.get_mut(target).expect("exists").state = BindingState::Consumed;
                Ok(IrStmt::WipeLive {
                    target: target.to_string(),
                })
            }
            "out-write" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Instrumental])?;
                let stdout = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(
                    stdout,
                    line,
                    Case::Instrumental,
                    ValueType::Stdout,
                    true,
                    false,
                )?;
                let Expr::Str(bytes) = req_expr(&cases.genitive, line, verb, Case::Genitive)? else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "string literal",
                        found: "non-string".into(),
                    });
                };
                Ok(IrStmt::OutWrite {
                    bytes: bytes.clone(),
                    stdout: stdout.to_string(),
                })
            }
            "out-num" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Instrumental])?;
                let stdout = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(
                    stdout,
                    line,
                    Case::Instrumental,
                    ValueType::Stdout,
                    true,
                    false,
                )?;
                let (val, vt) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                let is_proven_opt = matches!(&val, IrExpr::Var { name, ty: ValueType::OptRaw }
                    if scope.bindings.get(name).is_some_and(|b| b.proven_some));
                if vt != ValueType::U64 && !is_proven_opt {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{vt:?}"),
                    });
                }
                Ok(IrStmt::OutNum {
                    val,
                    stdout: stdout.to_string(),
                })
            }
            "seal-exit" => {
                forbid_cases(cases, line, verb, &[Case::Genitive, Case::Instrumental])?;
                let process = req(&cases.instrumental, line, verb, Case::Instrumental)?;
                scope.expect_type(
                    process,
                    line,
                    Case::Instrumental,
                    ValueType::Process,
                    true,
                    false,
                )?;
                let (code, ct) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if ct != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{ct:?}"),
                    });
                }
                Ok(IrStmt::SealExit {
                    code,
                    process: process.to_string(),
                })
            }
            "looping" => {
                forbid_cases(cases, line, verb, &[Case::Nominative, Case::Genitive])?;
                let fuel = req(&cases.nominative, line, verb, Case::Nominative)?;
                scope.expect_type(fuel, line, Case::Nominative, ValueType::Fuel, true, false)?;
                let (count, ct) = self.check_expr(
                    scope,
                    req_expr(&cases.genitive, line, verb, Case::Genitive)?,
                    line,
                )?;
                if ct != ValueType::U64 {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "U64",
                        found: format!("{ct:?}"),
                    });
                }
                let ir_body = self.check_stmts(body.expect("block"), scope, false, true)?;
                Ok(IrStmt::Looping {
                    fuel: fuel.to_string(),
                    count,
                    body: ir_body,
                })
            }
            v if crate::parser::lookup_par_verb(v).is_some() => {
                use crate::par_ir::ParOp;
                use crate::parser::RoleRule;

                let spec = crate::parser::lookup_par_verb(v).expect("matched above");
                let mut allowed = vec![
                    Case::Nominative,
                    Case::Genitive,
                    Case::AblativeFrom,
                    Case::Locative,
                ];
                if spec.acc_dst != RoleRule::Banned {
                    allowed.push(Case::Accusative);
                }
                if spec.abl_against != RoleRule::Banned {
                    allowed.push(Case::AblativeAgainst);
                }
                if spec.dat_to != RoleRule::Banned {
                    allowed.push(Case::Dative);
                }
                forbid_cases(cases, line, verb, &allowed)?;

                let fuel = req(&cases.nominative, line, verb, Case::Nominative)?;
                scope.expect_type(fuel, line, Case::Nominative, ValueType::Fuel, true, false)?;

                let arena = req(&cases.locative, line, verb, Case::Locative)?;
                scope.expect_type(arena, line, Case::Locative, ValueType::Arena, true, false)?;

                let kernel_expr = req_expr(&cases.genitive, line, verb, Case::Genitive)?;
                let Expr::Ident(kernel) = kernel_expr else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "ring 0 kernel def-fn name",
                        found: format!("{kernel_expr:?}"),
                    });
                };
                let sig = self
                    .fn_sigs
                    .get(kernel)
                    .copied()
                    .ok_or_else(|| CompileError::UnknownVerb {
                        line,
                        verb: kernel.clone(),
                    })?;
                if sig.ring > 0 {
                    return Err(CompileError::RingViolation {
                        line,
                        fn_name: kernel.clone(),
                        allowed_ring: 0,
                        required_ring: sig.ring,
                    });
                }
                if sig.has_mut || sig.via_cap.is_some() || sig.arena_cap.is_some() || !sig.has_out {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: "pure ring 0 scalar kernel without !mut or capabilities",
                        found: kernel.clone(),
                    });
                }
                let arity_ok = match spec.op {
                    ParOp::Map => sig.has_in && !sig.has_in2,
                    ParOp::Zip | ParOp::Fold | ParOp::Scan => sig.has_in && sig.has_in2,
                };
                if !arity_ok {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::Genitive,
                        expected: if spec.op == ParOp::Map {
                            "unary ring 0 kernel (of x to out)"
                        } else {
                            "binary ring 0 kernel (from a against b to out)"
                        },
                        found: kernel.clone(),
                    });
                }

                let (src_ir, src_ty) = self.check_expr(
                    scope,
                    req_expr(&cases.from, line, verb, Case::AblativeFrom)?,
                    line,
                )?;
                let IrExpr::Var { name: src, .. } = src_ir else {
                    return Err(CompileError::TypeMismatch {
                        line,
                        case: Case::AblativeFrom,
                        expected: "Slice",
                        found: format!("{src_ty:?}"),
                    });
                };
                scope.expect_type(&src, line, Case::AblativeFrom, ValueType::Slice, false, false)?;

                let against = match spec.abl_against {
                    RoleRule::Required => {
                        let (ag_ir, ag_ty) = self.check_expr(
                            scope,
                            req_expr(&cases.against, line, verb, Case::AblativeAgainst)?,
                            line,
                        )?;
                        if spec.op == ParOp::Zip {
                            let IrExpr::Var { ref name, .. } = ag_ir else {
                                return Err(CompileError::TypeMismatch {
                                    line,
                                    case: Case::AblativeAgainst,
                                    expected: "Slice",
                                    found: format!("{ag_ty:?}"),
                                });
                            };
                            scope.expect_type(
                                name,
                                line,
                                Case::AblativeAgainst,
                                ValueType::Slice,
                                false,
                                false,
                            )?;
                        } else if ag_ty != ValueType::U64 {
                            return Err(CompileError::TypeMismatch {
                                line,
                                case: Case::AblativeAgainst,
                                expected: "U64",
                                found: format!("{ag_ty:?}"),
                            });
                        }
                        Some(ag_ir)
                    }
                    RoleRule::Optional | RoleRule::Banned => None,
                };

                let dst = match spec.acc_dst {
                    RoleRule::Required => {
                        let d = req(&cases.accusative, line, verb, Case::Accusative)?;
                        scope.expect_type(d, line, Case::Accusative, ValueType::Slice, false, false)?;
                        Some(d.to_string())
                    }
                    RoleRule::Optional | RoleRule::Banned => None,
                };

                let out = match spec.dat_to {
                    RoleRule::Required => {
                        let o = req(&cases.dative, line, verb, Case::Dative)?;
                        if o == src
                            || dst.as_deref() == Some(o)
                            || o == arena
                            || o == fuel
                        {
                            return Err(CompileError::AliasedArgs {
                                line,
                                name: o.to_string(),
                            });
                        }
                        let _ = self.bind_or_get_u64(scope, o, line)?;
                        Some(o.to_string())
                    }
                    RoleRule::Optional => {
                        if let Some(o) = cases.dative.as_deref() {
                            if o == src
                                || dst.as_deref() == Some(o)
                                || o == arena
                                || o == fuel
                            {
                                return Err(CompileError::AliasedArgs {
                                    line,
                                    name: o.to_string(),
                                });
                            }
                            let _ = self.bind_or_get_u64(scope, o, line)?;
                            Some(o.to_string())
                        } else {
                            None
                        }
                    }
                    RoleRule::Banned => None,
                };

                Ok(IrStmt::ParCall {
                    op: spec.op,
                    lane: spec.width,
                    kernel: kernel.clone(),
                    src,
                    against,
                    dst,
                    out,
                    arena: arena.to_string(),
                    fuel: fuel.to_string(),
                })
            }
            _ => Err(CompileError::UnknownVerb {
                line,
                verb: verb.to_string(),
            }),
        }
    }

    fn check_fn_def(&self, f: &FnDef) -> Result<IrFn, CompileError> {
        let mut scope = Scope::default();

        if let Some((name, line)) = &f.params.in_param {
            scope.insert_new(
                name.clone(),
                Binding::simple(*line, ResourceClass::Raw, ValueType::U64),
            )?;
        }
        if let Some((name, line)) = &f.params.in2_param {
            scope.insert_new(
                name.clone(),
                Binding::simple(*line, ResourceClass::Raw, ValueType::U64),
            )?;
        }
        if let Some((name, line)) = &f.params.mut_param {
            scope.insert_new(
                name.clone(),
                Binding::simple(*line, ResourceClass::Raw, ValueType::U64),
            )?;
        }
        if let Some((name, line)) = &f.params.out_param {
            scope.insert_new(
                name.clone(),
                Binding::simple(*line, ResourceClass::Raw, ValueType::U64),
            )?;
        }
        if let Some((name, ty, line)) = &f.params.via_cap {
            scope.insert_new(
                name.clone(),
                Binding::simple(*line, ResourceClass::Cap, *ty),
            )?;
        }
        for (name, ty, line) in &f.params.extra_via_caps {
            scope.insert_new(
                name.clone(),
                Binding::simple(*line, ResourceClass::Cap, *ty),
            )?;
        }
        if let Some((name, ty, line)) = &f.params.arena_cap {
            scope.insert_new(
                name.clone(),
                Binding::simple(*line, ResourceClass::Cap, *ty),
            )?;
        }
        if let Some((name, line)) = &f.params.fuel_cap {
            scope.insert_new(
                name.clone(),
                Binding::simple(*line, ResourceClass::Cap, ValueType::Fuel),
            )?;
        }

        for d in &f.local_decls {
            scope.insert_new(
                d.name.clone(),
                Binding::simple(d.line, d.class, d.ty),
            )?;
        }

        let ir_body = self.check_stmts(&f.body, &mut scope, false, false)?;
        scope.check_live_cleanup()?;

        Ok(IrFn {
            name: f.name.clone(),
            params: f.params.clone(),
            local_decls: f.local_decls.clone(),
            body: ir_body,
        })
    }

    fn infer_enum_name(&self, scope: &Scope, expr: &Expr) -> Option<String> {
        match expr {
            Expr::Field { base, .. } if self.enums.contains_key(base) => Some(base.clone()),
            Expr::Ident(name) => scope.bindings.get(name).and_then(|b| b.enum_name.clone()),
            _ => None,
        }
    }

    fn expect_epoll_cap(
        &self,
        scope: &Scope,
        name: &str,
        line: usize,
    ) -> Result<(), CompileError> {
        let b = scope.get_checked(name, line, false)?;
        if b.class != ResourceClass::Cap {
            return Err(CompileError::TypeMismatch {
                line,
                case: Case::Instrumental,
                expected: "cap Epoll or cap Net",
                found: format!("{:?} {:?}", b.class, b.ty),
            });
        }
        if !matches!(b.ty, ValueType::Epoll | ValueType::Net) {
            return Err(CompileError::TypeMismatch {
                line,
                case: Case::Instrumental,
                expected: "Epoll or Net",
                found: format!("{:?}", b.ty),
            });
        }
        Ok(())
    }
}

fn build_checker(
    prog: &Program,
    fn_rings: &[u8],
    test_label: Option<String>,
) -> Result<Checker, CompileError> {
    let mut structs = BTreeMap::new();
    for s in &prog.structs {
        if structs.contains_key(&s.name) {
            return Err(CompileError::DuplicateStruct {
                line: s.line,
                name: s.name.clone(),
            });
        }
        structs.insert(s.name.clone(), s.clone());
    }

    let mut enums = BTreeMap::new();
    for e in &prog.enums {
        if enums.contains_key(&e.name) {
            return Err(CompileError::DuplicateEnum {
                line: e.line,
                name: e.name.clone(),
            });
        }
        enums.insert(e.name.clone(), e.clone());
    }

    let mut fn_sigs = BTreeMap::new();
    let mut fn_extra_via = BTreeMap::new();
    for (i, f) in prog.fns.iter().enumerate() {
        fn_sigs.insert(
            f.name.clone(),
            FnSig {
                has_in: f.params.in_param.is_some(),
                has_in2: f.params.in2_param.is_some(),
                has_mut: f.params.mut_param.is_some(),
                has_out: f.params.out_param.is_some(),
                via_cap: f.params.via_cap.as_ref().map(|(_, ty, _)| *ty),
                arena_cap: f.params.arena_cap.as_ref().map(|(_, ty, _)| *ty),
                needs_fuel: f.params.fuel_cap.is_some(),
                ring: fn_rings[i],
            },
        );
        if !f.params.extra_via_caps.is_empty() {
            fn_extra_via.insert(
                f.name.clone(),
                f.params.extra_via_caps.iter().map(|(_, ty, _)| *ty).collect(),
            );
        }
    }

    Ok(Checker {
        fn_sigs,
        fn_extra_via,
        structs,
        enums,
        test_label,
    })
}

pub fn check_and_lower(prog: &Program) -> Result<IrProgram, CompileError> {
    let (stats, fn_rings) = verify_acyclic_call_graph(prog)?;
    let checker = build_checker(prog, &fn_rings, None)?;

    let mut entry_scope = Scope::default();
    for d in &prog.decls {
        entry_scope.insert_new(
            d.name.clone(),
            Binding::simple(d.line, d.class, d.ty),
        )?;
    }

    let mut ir_fns = Vec::with_capacity(prog.fns.len());
    for f in &prog.fns {
        ir_fns.push(checker.check_fn_def(f)?);
    }

    let ir_stmts = checker.check_stmts(&prog.stmts, &mut entry_scope, false, false)?;
    entry_scope.check_live_cleanup()?;

    Ok(IrProgram {
        arena_size: prog.arena_size.unwrap_or(crate::emit_x64::DEFAULT_ARENA_SIZE),
        structs: prog.structs.clone(),
        enums: prog.enums.clone(),
        decls: prog.decls.clone(),
        fns: ir_fns,
        stmts: ir_stmts,
        stats,
    })
}

/// Lowers a single `test "name" { ... }` block against `prog`'s types and functions.
pub fn check_test_def(prog: &Program, test: &TestDef) -> Result<IrProgram, CompileError> {
    let synthetic = Program {
        arena_size: prog.arena_size,
        uses: Vec::new(),
        structs: prog.structs.clone(),
        enums: prog.enums.clone(),
        decls: test.decls.clone(),
        fns: prog.fns.clone(),
        tests: Vec::new(),
        stmts: test.body.clone(),
    };
    let (stats, fn_rings) = verify_acyclic_call_graph(&synthetic)?;
    let checker = build_checker(&synthetic, &fn_rings, Some(test.name.clone()))?;

    let mut decls = Vec::new();
    let mut entry_scope = Scope::default();
    let test_decl_names: BTreeSet<&str> = test.decls.iter().map(|d| d.name.as_str()).collect();
    for d in &prog.decls {
        if d.class == ResourceClass::Cap && !test_decl_names.contains(d.name.as_str()) {
            entry_scope.insert_new(d.name.clone(), Binding::simple(d.line, d.class, d.ty))?;
            decls.push(d.clone());
        }
    }
    for d in &test.decls {
        entry_scope.insert_new(d.name.clone(), Binding::simple(d.line, d.class, d.ty))?;
        decls.push(d.clone());
    }

    let mut ir_fns = Vec::with_capacity(prog.fns.len());
    for f in &prog.fns {
        ir_fns.push(checker.check_fn_def(f)?);
    }

    let ir_stmts = checker.check_stmts(&test.body, &mut entry_scope, false, false)?;
    entry_scope.check_live_cleanup()?;

    Ok(IrProgram {
        arena_size: prog.arena_size.unwrap_or(crate::emit_x64::DEFAULT_ARENA_SIZE),
        structs: prog.structs.clone(),
        enums: prog.enums.clone(),
        decls,
        fns: ir_fns,
        stmts: ir_stmts,
        stats,
    })
}
