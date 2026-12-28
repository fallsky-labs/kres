//! Zero-dependency linearity, typed-optional, and singleton-capability checker
//! for `crates/kres-lang/src/`.
//!
//! Enforces:
//! 1. Typed `Opt(OptInner)` provenance + linear-optional conservation (I-1 / I-3).
//! 2. Singleton `Fuel` (`r12`/`x20`) and `Arena` (`r13..r14`/`x21..x22`) masking (I-6 / I-8).
//! 3. Loop-invariant outer linear handles + leak-free `break` / diverging merges (I-3).

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

// ---------------------------------------------------------------------------
// Core Checker Types
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum OptInner {
    /// Non-linear optional (`set-none`, `set-some`, `try-alloc-slab`, `env-copy`, `ffi-sym`).
    Raw,
    /// Linear file descriptor optional (`try-open-read`, `try-open-create`).
    Fd,
    /// Linear socket optional (`try-sock-accept`).
    Sock,
    /// Linear dynamic library optional (`try-ffi-open`).
    DynLib,
}

impl OptInner {
    #[inline]
    pub fn is_linear(self) -> bool {
        !matches!(self, Self::Raw)
    }

    #[inline]
    pub fn unwrapped_type(self) -> Option<ValueType> {
        match self {
            Self::Raw => None,
            Self::Fd => Some(ValueType::Fd),
            Self::Sock => Some(ValueType::Sock),
            Self::DynLib => Some(ValueType::DynLib),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ValueType {
    U64,
    F64,
    Ptr,
    Slice,
    Opt(OptInner),
    // Linear handles (`live`)
    Fd,
    Sock,
    EpollFd,
    DynLib,
    Wal,
    Key,
    // Capabilities (`cap`)
    Fuel,
    Arena,
    Fs,
    Net,
    Ffi,
    Stdout,
    Process,
}

impl ValueType {
    #[inline]
    pub fn is_linear_handle(self) -> bool {
        matches!(
            self,
            Self::Fd | Self::Sock | Self::EpollFd | Self::DynLib | Self::Wal | Self::Key
        )
    }

    #[inline]
    pub fn is_linear_opt(self) -> bool {
        matches!(self, Self::Opt(inner) if inner.is_linear())
    }

    #[inline]
    pub fn is_linear_or_linear_opt(self) -> bool {
        self.is_linear_handle() || self.is_linear_opt()
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum LiveState {
    NotLinear,
    /// Standard `live` handle (`Fd`, `Sock`, `EpollFd`, `DynLib`, `Wal`, `Key`).
    Alive,
    /// `Opt(Fd | Sock | DynLib)` not yet branched on `if no`.
    MaybeAlive,
    /// `Opt(Fd | Sock | DynLib)` proven present (`else` or post-diverging `if no`).
    ProvenAlive,
    /// Closed, wiped, unwrapped, or locally proven absent inside `if no` `then`.
    Consumed,
}

impl LiveState {
    #[inline]
    pub fn is_unconsumed(self) -> bool {
        matches!(self, Self::Alive | Self::MaybeAlive | Self::ProvenAlive)
    }
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct Binding {
    pub ty: ValueType,
    pub live_state: LiveState,
    pub proven_some: bool,
    pub negated_absence: bool,
    pub decl_loop_depth: u32,
    pub decl_line: u32,
}

impl Binding {
    fn non_linear(ty: ValueType, loop_depth: u32, line: u32) -> Self {
        Self {
            ty,
            live_state: LiveState::NotLinear,
            proven_some: false,
            negated_absence: false,
            decl_loop_depth: loop_depth,
            decl_line: line,
        }
    }

    fn linear_handle(ty: ValueType, loop_depth: u32, line: u32) -> Self {
        Self {
            ty,
            live_state: LiveState::Alive,
            proven_some: false,
            negated_absence: false,
            decl_loop_depth: loop_depth,
            decl_line: line,
        }
    }

    fn linear_opt(inner: OptInner, loop_depth: u32, line: u32) -> Self {
        Self {
            ty: ValueType::Opt(inner),
            live_state: LiveState::MaybeAlive,
            proven_some: false,
            negated_absence: false,
            decl_loop_depth: loop_depth,
            decl_line: line,
        }
    }

    #[inline]
    pub fn is_unconsumed_linear(&self) -> bool {
        self.live_state.is_unconsumed()
    }
}

/// Tracks singleton hardware-backed capabilities (`Fuel` -> `r12`/`x20`,
/// `Arena` -> `r13..r14`/`x21..x22`) so two bindings never silently alias.
#[derive(Clone, Default, Debug)]
pub struct SingletonCaps {
    pub local_fuel: Option<String>,
    pub local_arena: Option<String>,
    pub inherited_fuel: Option<String>,
    pub inherited_arena: Option<String>,
    pub used_inherited_fuel: bool,
    pub used_inherited_arena: bool,
    /// `old_module_cap_name -> new_local_test_cap_name`
    pub shadowed: BTreeMap<String, String>,
}

#[derive(Clone, Default, Debug)]
pub struct Scope {
    pub bindings: BTreeMap<String, Binding>,
    pub singletons: SingletonCaps,
}

impl Scope {
    /// Creates an isolated `test "..." { ... }` scope inheriting module-level `cap`s.
    pub fn for_test_from_module(module_scope: &Scope) -> Self {
        let mut s = Scope::default();
        for (name, b) in &module_scope.bindings {
            if matches!(
                b.ty,
                ValueType::Fuel
                    | ValueType::Arena
                    | ValueType::Fs
                    | ValueType::Net
                    | ValueType::Ffi
                    | ValueType::Stdout
                    | ValueType::Process
            ) {
                s.bindings.insert(name.clone(), b.clone());
            }
        }
        s.singletons.inherited_fuel = module_scope
            .singletons
            .local_fuel
            .clone()
            .or_else(|| module_scope.singletons.inherited_fuel.clone());
        s.singletons.inherited_arena = module_scope
            .singletons
            .local_arena
            .clone()
            .or_else(|| module_scope.singletons.inherited_arena.clone());
        s
    }

    fn merge_singleton_usage_from(&mut self, child: &Scope) {
        self.singletons.used_inherited_fuel |= child.singletons.used_inherited_fuel;
        self.singletons.used_inherited_arena |= child.singletons.used_inherited_arena;
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct BranchOutcome {
    /// True iff every control path through the block exits via `break`, `abort`, or `seal-exit`.
    pub diverges: bool,
}

// ---------------------------------------------------------------------------
// Checker Errors
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum CheckError {
    UndefinedVar {
        line: u32,
        name: String,
    },
    TypeMismatch {
        line: u32,
        expected: ValueType,
        got: ValueType,
        symbol: String,
    },
    NonOptionalIfNo {
        line: u32,
        name: String,
        got: ValueType,
    },
    DoubleNegation {
        line: u32,
        name: String,
    },
    WriteToNegatedAbsence {
        line: u32,
        name: String,
    },
    UnprovenUnwrap {
        line: u32,
        name: String,
    },
    UseAfterConsume {
        line: u32,
        name: String,
    },
    OrphanedLiveResource {
        decl_line: u32,
        exit_line: u32,
        name: String,
    },
    ConditionalLiveConsume {
        line: u32,
        name: String,
    },
    LinearConsumeInLoop {
        line: u32,
        name: String,
    },
    BreakOutsideLoop {
        line: u32,
    },
    DuplicateSingletonCap {
        line: u32,
        kind: ValueType,
        existing: String,
        duplicate: String,
    },
    ShadowedSingletonCap {
        line: u32,
        old_name: String,
        shadowed_by: String,
    },
}

impl fmt::Display for CheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CheckError {}

// ---------------------------------------------------------------------------
// Minimal AST Surface Exercising All Three Invariant Groups
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum Stmt {
    CapDecl {
        line: u32,
        name: String,
        ty: ValueType,
    },
    SetValFromVar {
        line: u32,
        src: String,
        dst: String,
    },
    SetValConst {
        line: u32,
        dst: String,
    },
    SetNone {
        line: u32,
        dst: String,
    },
    SetSome {
        line: u32,
        dst: String,
    },
    TryAllocSlab {
        line: u32,
        arena: String,
        dst: String,
    },
    OpenRead {
        line: u32,
        fs: String,
        dst: String,
    },
    TryOpenRead {
        line: u32,
        fs: String,
        dst: String,
    },
    TrySockAccept {
        line: u32,
        net: String,
        dst: String,
    },
    TryFfiOpen {
        line: u32,
        ffi: String,
        dst: String,
    },
    Unwrap {
        line: u32,
        opt: String,
        expect_inner: OptInner,
        dst: String,
    },
    ReadFd {
        line: u32,
        fd: String,
        arena: String,
        fs: String,
        dst: String,
    },
    CloseHandle {
        line: u32,
        handle: String,
        expected_ty: ValueType,
        cap: String,
        cap_ty: ValueType,
    },
    SetFuel {
        line: u32,
        fuel: String,
    },
    UseFuelCall {
        line: u32,
        fuel: String,
    },
    Looping {
        line: u32,
        end_line: u32,
        fuel: String,
        body: Vec<Stmt>,
    },
    Break {
        line: u32,
    },
    Abort {
        line: u32,
    },
    SealExit {
        line: u32,
        proc_cap: String,
    },
    If {
        line: u32,
        end_line: u32,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    IfNo {
        line: u32,
        end_line: u32,
        opt: String,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    Match {
        line: u32,
        end_line: u32,
        arms: Vec<Vec<Stmt>>,
    },
}

// ---------------------------------------------------------------------------
// Checker Engine
// ---------------------------------------------------------------------------

pub struct LinearityChecker {
    pub loop_depth: u32,
}

impl Default for LinearityChecker {
    fn default() -> Self {
        Self::new()
    }
}

impl LinearityChecker {
    pub fn new() -> Self {
        Self { loop_depth: 0 }
    }

    /// Checks a module body, then checks an isolated `test` block inheriting its caps.
    pub fn check_module_and_test(
        &mut self,
        module_stmts: &[Stmt],
        module_end_line: u32,
        test_stmts: &[Stmt],
        test_end_line: u32,
    ) -> Result<(), CheckError> {
        let mut mod_scope = Scope::default();
        let mut diverges = false;
        for stmt in module_stmts {
            if diverges {
                break;
            }
            if self.check_stmt(stmt, &mut mod_scope)?.diverges {
                diverges = true;
            }
        }
        if !diverges {
            for (name, b) in &mod_scope.bindings {
                if b.is_unconsumed_linear() {
                    return Err(CheckError::OrphanedLiveResource {
                        decl_line: b.decl_line,
                        exit_line: module_end_line,
                        name: name.clone(),
                    });
                }
            }
        }

        let mut test_scope = Scope::for_test_from_module(&mod_scope);
        let inherited_keys: BTreeSet<String> = test_scope.bindings.keys().cloned().collect();
        self.check_block(test_stmts, &mut test_scope, &inherited_keys, test_end_line)?;
        Ok(())
    }

    pub fn check_block(
        &mut self,
        stmts: &[Stmt],
        scope: &mut Scope,
        parent_keys: &BTreeSet<String>,
        end_line: u32,
    ) -> Result<BranchOutcome, CheckError> {
        let mut diverges = false;

        for stmt in stmts {
            if diverges {
                break;
            }
            let out = self.check_stmt(stmt, scope)?;
            if out.diverges {
                diverges = true;
            }
        }

        if !diverges {
            for (name, b) in &scope.bindings {
                if !parent_keys.contains(name) && b.is_unconsumed_linear() {
                    return Err(CheckError::OrphanedLiveResource {
                        decl_line: b.decl_line,
                        exit_line: end_line,
                        name: name.clone(),
                    });
                }
            }
            scope.bindings.retain(|k, _| parent_keys.contains(k));
        }

        Ok(BranchOutcome { diverges })
    }

    fn check_stmt(&mut self, stmt: &Stmt, scope: &mut Scope) -> Result<BranchOutcome, CheckError> {
        match stmt {
            Stmt::CapDecl { line, name, ty } => {
                self.declare_cap(scope, *line, name, *ty)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::SetValConst { line, dst } => {
                self.bind_or_assign(scope, *line, dst, ValueType::U64, false)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::SetValFromVar { line, src, dst } => {
                let b = self.lookup_var(scope, *line, src)?.clone();
                match b.ty {
                    ValueType::U64 => {}
                    ValueType::Opt(OptInner::Raw) if b.proven_some => {}
                    other => {
                        return Err(CheckError::TypeMismatch {
                            line: *line,
                            expected: ValueType::U64,
                            got: other,
                            symbol: src.clone(),
                        });
                    }
                }
                self.bind_or_assign(scope, *line, dst, ValueType::U64, false)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::SetNone { line, dst } | Stmt::SetSome { line, dst } => {
                self.bind_or_assign(scope, *line, dst, ValueType::Opt(OptInner::Raw), true)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::TryAllocSlab { line, arena, dst } => {
                self.use_cap(scope, *line, arena, ValueType::Arena)?;
                self.bind_or_assign(scope, *line, dst, ValueType::Opt(OptInner::Raw), false)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::OpenRead { line, fs, dst } => {
                self.use_cap(scope, *line, fs, ValueType::Fs)?;
                self.bind_or_assign(scope, *line, dst, ValueType::Fd, false)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::TryOpenRead { line, fs, dst } => {
                self.use_cap(scope, *line, fs, ValueType::Fs)?;
                self.bind_or_assign(scope, *line, dst, ValueType::Opt(OptInner::Fd), false)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::TrySockAccept { line, net, dst } => {
                self.use_cap(scope, *line, net, ValueType::Net)?;
                self.bind_or_assign(scope, *line, dst, ValueType::Opt(OptInner::Sock), false)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::TryFfiOpen { line, ffi, dst } => {
                self.use_cap(scope, *line, ffi, ValueType::Ffi)?;
                self.bind_or_assign(scope, *line, dst, ValueType::Opt(OptInner::DynLib), false)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::Unwrap {
                line,
                opt,
                expect_inner,
                dst,
            } => {
                self.check_unwrap(scope, *line, opt, *expect_inner, dst)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::ReadFd {
                line,
                fd,
                arena,
                fs,
                dst,
            } => {
                self.use_cap(scope, *line, arena, ValueType::Arena)?;
                self.use_cap(scope, *line, fs, ValueType::Fs)?;
                self.borrow_live_handle(scope, *line, fd, ValueType::Fd)?;
                self.bind_or_assign(scope, *line, dst, ValueType::U64, false)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::CloseHandle {
                line,
                handle,
                expected_ty,
                cap,
                cap_ty,
            } => {
                self.use_cap(scope, *line, cap, *cap_ty)?;
                self.consume_live_handle(scope, *line, handle, *expected_ty)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::SetFuel { line, fuel } | Stmt::UseFuelCall { line, fuel } => {
                self.use_cap(scope, *line, fuel, ValueType::Fuel)?;
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::Looping {
                line,
                end_line,
                fuel,
                body,
            } => {
                self.use_cap(scope, *line, fuel, ValueType::Fuel)?;
                let outer_keys: BTreeSet<String> = scope.bindings.keys().cloned().collect();
                let mut body_scope = scope.clone();

                self.loop_depth += 1;
                let res = self.check_block(body, &mut body_scope, &outer_keys, *end_line);
                self.loop_depth -= 1;
                res?;

                scope.merge_singleton_usage_from(&body_scope);
                Ok(BranchOutcome { diverges: false })
            }
            Stmt::Break { line } => {
                if self.loop_depth == 0 {
                    return Err(CheckError::BreakOutsideLoop { line: *line });
                }
                for (name, b) in &scope.bindings {
                    if b.decl_loop_depth == self.loop_depth && b.is_unconsumed_linear() {
                        return Err(CheckError::OrphanedLiveResource {
                            decl_line: b.decl_line,
                            exit_line: *line,
                            name: name.clone(),
                        });
                    }
                }
                Ok(BranchOutcome { diverges: true })
            }
            Stmt::Abort { .. } => Ok(BranchOutcome { diverges: true }),
            Stmt::SealExit { line, proc_cap } => {
                self.use_cap(scope, *line, proc_cap, ValueType::Process)?;
                Ok(BranchOutcome { diverges: true })
            }
            Stmt::If {
                line,
                end_line,
                then_body,
                else_body,
            } => self.check_if(*line, *end_line, then_body, else_body, scope),
            Stmt::IfNo {
                line,
                end_line,
                opt,
                then_body,
                else_body,
            } => self.check_if_no(*line, *end_line, opt, then_body, else_body, scope),
            Stmt::Match {
                line,
                end_line,
                arms,
            } => self.check_match(*line, *end_line, arms, scope),
        }
    }

    fn declare_cap(
        &self,
        scope: &mut Scope,
        line: u32,
        name: &str,
        ty: ValueType,
    ) -> Result<(), CheckError> {
        match ty {
            ValueType::Fuel => {
                if let Some(existing) = &scope.singletons.local_fuel {
                    return Err(CheckError::DuplicateSingletonCap {
                        line,
                        kind: ValueType::Fuel,
                        existing: existing.clone(),
                        duplicate: name.to_owned(),
                    });
                }
                if scope.singletons.used_inherited_fuel {
                    let existing = scope.singletons.inherited_fuel.clone().unwrap_or_default();
                    return Err(CheckError::DuplicateSingletonCap {
                        line,
                        kind: ValueType::Fuel,
                        existing,
                        duplicate: name.to_owned(),
                    });
                }
                if let Some(inherited) = scope.singletons.inherited_fuel.take() {
                    if inherited != name {
                        scope.bindings.remove(&inherited);
                        scope
                            .singletons
                            .shadowed
                            .insert(inherited, name.to_owned());
                    }
                }
                scope.singletons.local_fuel = Some(name.to_owned());
            }
            ValueType::Arena => {
                if let Some(existing) = &scope.singletons.local_arena {
                    return Err(CheckError::DuplicateSingletonCap {
                        line,
                        kind: ValueType::Arena,
                        existing: existing.clone(),
                        duplicate: name.to_owned(),
                    });
                }
                if scope.singletons.used_inherited_arena {
                    let existing = scope.singletons.inherited_arena.clone().unwrap_or_default();
                    return Err(CheckError::DuplicateSingletonCap {
                        line,
                        kind: ValueType::Arena,
                        existing,
                        duplicate: name.to_owned(),
                    });
                }
                if let Some(inherited) = scope.singletons.inherited_arena.take() {
                    if inherited != name {
                        scope.bindings.remove(&inherited);
                        scope
                            .singletons
                            .shadowed
                            .insert(inherited, name.to_owned());
                    }
                }
                scope.singletons.local_arena = Some(name.to_owned());
            }
            _ => {}
        }

        scope.bindings.insert(
            name.to_owned(),
            Binding::non_linear(ty, self.loop_depth, line),
        );
        Ok(())
    }

    fn use_cap(
        &self,
        scope: &mut Scope,
        line: u32,
        name: &str,
        expected: ValueType,
    ) -> Result<(), CheckError> {
        if let Some(shadowed_by) = scope.singletons.shadowed.get(name) {
            return Err(CheckError::ShadowedSingletonCap {
                line,
                old_name: name.to_owned(),
                shadowed_by: shadowed_by.clone(),
            });
        }
        let b = scope
            .bindings
            .get(name)
            .ok_or_else(|| CheckError::UndefinedVar {
                line,
                name: name.to_owned(),
            })?;
        if b.ty != expected {
            return Err(CheckError::TypeMismatch {
                line,
                expected,
                got: b.ty,
                symbol: name.to_owned(),
            });
        }
        if expected == ValueType::Fuel && scope.singletons.inherited_fuel.as_deref() == Some(name) {
            scope.singletons.used_inherited_fuel = true;
        }
        if expected == ValueType::Arena && scope.singletons.inherited_arena.as_deref() == Some(name)
        {
            scope.singletons.used_inherited_arena = true;
        }
        Ok(())
    }

    fn lookup_var<'a>(
        &self,
        scope: &'a Scope,
        line: u32,
        name: &str,
    ) -> Result<&'a Binding, CheckError> {
        scope
            .bindings
            .get(name)
            .ok_or_else(|| CheckError::UndefinedVar {
                line,
                name: name.to_owned(),
            })
    }

    fn bind_or_assign(
        &self,
        scope: &mut Scope,
        line: u32,
        dst: &str,
        new_ty: ValueType,
        strict_raw_opt_provenance: bool,
    ) -> Result<(), CheckError> {
        if let Some(existing) = scope.bindings.get(dst) {
            if existing.negated_absence {
                return Err(CheckError::WriteToNegatedAbsence {
                    line,
                    name: dst.to_owned(),
                });
            }
            if strict_raw_opt_provenance && existing.ty.is_linear_opt() {
                return Err(CheckError::TypeMismatch {
                    line,
                    expected: ValueType::Opt(OptInner::Raw),
                    got: existing.ty,
                    symbol: dst.to_owned(),
                });
            }
            if existing.is_unconsumed_linear() {
                return Err(CheckError::OrphanedLiveResource {
                    decl_line: existing.decl_line,
                    exit_line: line,
                    name: dst.to_owned(),
                });
            }
            if existing.ty != new_ty {
                return Err(CheckError::TypeMismatch {
                    line,
                    expected: existing.ty,
                    got: new_ty,
                    symbol: dst.to_owned(),
                });
            }
            if existing.decl_loop_depth < self.loop_depth
                && (existing.ty.is_linear_or_linear_opt() || new_ty.is_linear_or_linear_opt())
            {
                return Err(CheckError::LinearConsumeInLoop {
                    line,
                    name: dst.to_owned(),
                });
            }
        }

        let binding = match new_ty {
            ty if ty.is_linear_handle() => Binding::linear_handle(ty, self.loop_depth, line),
            ValueType::Opt(inner) if inner.is_linear() => {
                Binding::linear_opt(inner, self.loop_depth, line)
            }
            ty => Binding::non_linear(ty, self.loop_depth, line),
        };
        scope.bindings.insert(dst.to_owned(), binding);
        Ok(())
    }

    fn check_unwrap(
        &self,
        scope: &mut Scope,
        line: u32,
        opt: &str,
        expect_inner: OptInner,
        dst: &str,
    ) -> Result<(), CheckError> {
        let b = self.lookup_var(scope, line, opt)?;
        if b.negated_absence {
            return Err(CheckError::WriteToNegatedAbsence {
                line,
                name: opt.to_owned(),
            });
        }
        let expected_opt_ty = ValueType::Opt(expect_inner);
        if b.ty != expected_opt_ty {
            return Err(CheckError::TypeMismatch {
                line,
                expected: expected_opt_ty,
                got: b.ty,
                symbol: opt.to_owned(),
            });
        }
        if b.live_state == LiveState::Consumed {
            return Err(CheckError::UseAfterConsume {
                line,
                name: opt.to_owned(),
            });
        }
        if !b.proven_some || b.live_state != LiveState::ProvenAlive {
            return Err(CheckError::UnprovenUnwrap {
                line,
                name: opt.to_owned(),
            });
        }
        if b.decl_loop_depth < self.loop_depth {
            return Err(CheckError::LinearConsumeInLoop {
                line,
                name: opt.to_owned(),
            });
        }

        let handle_ty = expect_inner
            .unwrapped_type()
            .expect("unwrap targets a linear OptInner");

        let opt_mut = scope.bindings.get_mut(opt).unwrap();
        opt_mut.live_state = LiveState::Consumed;
        opt_mut.proven_some = false;

        self.bind_or_assign(scope, line, dst, handle_ty, false)
    }

    fn borrow_live_handle(
        &self,
        scope: &Scope,
        line: u32,
        name: &str,
        expected: ValueType,
    ) -> Result<(), CheckError> {
        let b = self.lookup_var(scope, line, name)?;
        if b.ty != expected {
            return Err(CheckError::TypeMismatch {
                line,
                expected,
                got: b.ty,
                symbol: name.to_owned(),
            });
        }
        if b.live_state == LiveState::Consumed {
            return Err(CheckError::UseAfterConsume {
                line,
                name: name.to_owned(),
            });
        }
        Ok(())
    }

    fn consume_live_handle(
        &self,
        scope: &mut Scope,
        line: u32,
        name: &str,
        expected: ValueType,
    ) -> Result<(), CheckError> {
        let b = self.lookup_var(scope, line, name)?;
        if b.ty != expected {
            return Err(CheckError::TypeMismatch {
                line,
                expected,
                got: b.ty,
                symbol: name.to_owned(),
            });
        }
        if b.live_state == LiveState::Consumed {
            return Err(CheckError::UseAfterConsume {
                line,
                name: name.to_owned(),
            });
        }
        if b.decl_loop_depth < self.loop_depth {
            return Err(CheckError::LinearConsumeInLoop {
                line,
                name: name.to_owned(),
            });
        }
        scope.bindings.get_mut(name).unwrap().live_state = LiveState::Consumed;
        Ok(())
    }

    fn check_if(
        &mut self,
        line: u32,
        end_line: u32,
        then_body: &[Stmt],
        else_body: &[Stmt],
        scope: &mut Scope,
    ) -> Result<BranchOutcome, CheckError> {
        let parent_keys: BTreeSet<String> = scope.bindings.keys().cloned().collect();

        let mut then_scope = scope.clone();
        let then_out = self.check_block(then_body, &mut then_scope, &parent_keys, end_line)?;

        let mut else_scope = scope.clone();
        let else_out = self.check_block(else_body, &mut else_scope, &parent_keys, end_line)?;

        scope.merge_singleton_usage_from(&then_scope);
        scope.merge_singleton_usage_from(&else_scope);

        self.merge_branches(
            line,
            scope,
            None,
            &[(then_scope, then_out), (else_scope, else_out)],
        )
    }

    fn check_if_no(
        &mut self,
        line: u32,
        end_line: u32,
        opt: &str,
        then_body: &[Stmt],
        else_body: &[Stmt],
        scope: &mut Scope,
    ) -> Result<BranchOutcome, CheckError> {
        let scrut = self.lookup_var(scope, line, opt)?.clone();
        let ValueType::Opt(inner) = scrut.ty else {
            return Err(CheckError::NonOptionalIfNo {
                line,
                name: opt.to_owned(),
                got: scrut.ty,
            });
        };
        if scrut.negated_absence {
            return Err(CheckError::DoubleNegation {
                line,
                name: opt.to_owned(),
            });
        }
        if scrut.live_state == LiveState::Consumed {
            return Err(CheckError::UseAfterConsume {
                line,
                name: opt.to_owned(),
            });
        }

        let parent_keys: BTreeSet<String> = scope.bindings.keys().cloned().collect();

        let mut then_scope = scope.clone();
        {
            let tb = then_scope.bindings.get_mut(opt).unwrap();
            tb.negated_absence = true;
            tb.proven_some = false;
            if inner.is_linear() {
                tb.live_state = LiveState::Consumed;
            }
        }
        let then_out = self.check_block(then_body, &mut then_scope, &parent_keys, end_line)?;

        let mut else_scope = scope.clone();
        {
            let eb = else_scope.bindings.get_mut(opt).unwrap();
            eb.proven_some = true;
            eb.negated_absence = false;
            if inner.is_linear() {
                eb.live_state = LiveState::ProvenAlive;
            }
        }
        let else_out = self.check_block(else_body, &mut else_scope, &parent_keys, end_line)?;

        scope.merge_singleton_usage_from(&then_scope);
        scope.merge_singleton_usage_from(&else_scope);

        self.merge_branches(
            line,
            scope,
            Some(opt),
            &[(then_scope, then_out), (else_scope, else_out)],
        )
    }

    fn check_match(
        &mut self,
        line: u32,
        end_line: u32,
        arms: &[Vec<Stmt>],
        scope: &mut Scope,
    ) -> Result<BranchOutcome, CheckError> {
        let parent_keys: BTreeSet<String> = scope.bindings.keys().cloned().collect();
        let mut results = Vec::with_capacity(arms.len());

        for arm in arms {
            let mut arm_scope = scope.clone();
            let arm_out = self.check_block(arm, &mut arm_scope, &parent_keys, end_line)?;
            scope.merge_singleton_usage_from(&arm_scope);
            results.push((arm_scope, arm_out));
        }

        self.merge_branches(line, scope, None, &results)
    }

    fn merge_branches(
        &self,
        line: u32,
        parent: &mut Scope,
        if_no_scrutinee: Option<&str>,
        arms: &[(Scope, BranchOutcome)],
    ) -> Result<BranchOutcome, CheckError> {
        let surviving: Vec<&Scope> = arms
            .iter()
            .filter_map(|(s, out)| if !out.diverges { Some(s) } else { None })
            .collect();

        if surviving.is_empty() {
            return Ok(BranchOutcome { diverges: true });
        }

        if surviving.len() == 1 {
            let only = surviving[0];
            for (name, pb) in parent.bindings.iter_mut() {
                if let Some(sb) = only.bindings.get(name) {
                    pb.live_state = sb.live_state;
                    pb.proven_some = sb.proven_some;
                    pb.negated_absence = sb.negated_absence;
                }
            }
            return Ok(BranchOutcome { diverges: false });
        }

        for (name, pb) in parent.bindings.iter_mut() {
            if if_no_scrutinee == Some(name.as_str()) && pb.ty.is_linear_opt() {
                let then_st = surviving[0].bindings[name].live_state;
                let else_st = surviving[1].bindings[name].live_state;
                match (then_st, else_st) {
                    (LiveState::Consumed, LiveState::Consumed) => {
                        pb.live_state = LiveState::Consumed;
                        pb.proven_some = false;
                        pb.negated_absence = false;
                    }
                    (LiveState::Consumed, LiveState::ProvenAlive) => {
                        pb.live_state = LiveState::MaybeAlive;
                        pb.proven_some = false;
                        pb.negated_absence = false;
                    }
                    _ => {
                        return Err(CheckError::ConditionalLiveConsume {
                            line,
                            name: name.clone(),
                        });
                    }
                }
                continue;
            }

            let first = &surviving[0].bindings[name];
            if pb.ty.is_linear_or_linear_opt() {
                for other in &surviving[1..] {
                    if other.bindings[name].live_state != first.live_state {
                        return Err(CheckError::ConditionalLiveConsume {
                            line,
                            name: name.clone(),
                        });
                    }
                }
                pb.live_state = first.live_state;
            }
            pb.proven_some = surviving.iter().all(|s| s.bindings[name].proven_some);
            pb.negated_absence = surviving.iter().all(|s| s.bindings[name].negated_absence);
        }

        Ok(BranchOutcome { diverges: false })
    }
}

// ---------------------------------------------------------------------------
// Comprehensive Unit Test Suite
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn run_single_block(stmts: &[Stmt]) -> Result<(), CheckError> {
        let mut chk = LinearityChecker::new();
        let mut scope = Scope::default();
        let empty = BTreeSet::new();
        chk.check_block(stmts, &mut scope, &empty, 999).map(|_| ())
    }

    fn cap(line: u32, name: &str, ty: ValueType) -> Stmt {
        Stmt::CapDecl {
            line,
            name: name.into(),
            ty,
        }
    }

    #[test]
    fn test_valid_try_open_if_no_else_unwrap_and_close() {
        let prog = vec![
            cap(1, "fs", ValueType::Fs),
            cap(2, "arena", ValueType::Arena),
            Stmt::TryOpenRead {
                line: 3,
                fs: "fs".into(),
                dst: "opt_fd".into(),
            },
            Stmt::IfNo {
                line: 4,
                end_line: 10,
                opt: "opt_fd".into(),
                then_body: vec![],
                else_body: vec![
                    Stmt::Unwrap {
                        line: 6,
                        opt: "opt_fd".into(),
                        expect_inner: OptInner::Fd,
                        dst: "fd".into(),
                    },
                    Stmt::ReadFd {
                        line: 7,
                        fd: "fd".into(),
                        arena: "arena".into(),
                        fs: "fs".into(),
                        dst: "n".into(),
                    },
                    Stmt::CloseHandle {
                        line: 8,
                        handle: "fd".into(),
                        expected_ty: ValueType::Fd,
                        cap: "fs".into(),
                        cap_ty: ValueType::Fs,
                    },
                ],
            },
        ];
        assert_eq!(run_single_block(&prog), Ok(()));
    }

    #[test]
    fn test_valid_guard_clause_promotion_on_seal_exit() {
        let prog = vec![
            cap(1, "fs", ValueType::Fs),
            cap(2, "proc", ValueType::Process),
            Stmt::TryOpenRead {
                line: 3,
                fs: "fs".into(),
                dst: "opt_fd".into(),
            },
            Stmt::IfNo {
                line: 4,
                end_line: 6,
                opt: "opt_fd".into(),
                then_body: vec![Stmt::SealExit {
                    line: 5,
                    proc_cap: "proc".into(),
                }],
                else_body: vec![],
            },
            Stmt::Unwrap {
                line: 7,
                opt: "opt_fd".into(),
                expect_inner: OptInner::Fd,
                dst: "fd".into(),
            },
            Stmt::CloseHandle {
                line: 8,
                handle: "fd".into(),
                expected_ty: ValueType::Fd,
                cap: "fs".into(),
                cap_ty: ValueType::Fs,
            },
        ];
        assert_eq!(run_single_block(&prog), Ok(()));
    }

    #[test]
    fn test_rejects_set_some_fd_forgery() {
        let prog = vec![
            Stmt::SetSome {
                line: 1,
                dst: "fake".into(),
            },
            Stmt::IfNo {
                line: 2,
                end_line: 6,
                opt: "fake".into(),
                then_body: vec![],
                else_body: vec![Stmt::Unwrap {
                    line: 4,
                    opt: "fake".into(),
                    expect_inner: OptInner::Fd,
                    dst: "fd".into(),
                }],
            },
        ];
        assert_eq!(
            run_single_block(&prog),
            Err(CheckError::TypeMismatch {
                line: 4,
                expected: ValueType::Opt(OptInner::Fd),
                got: ValueType::Opt(OptInner::Raw),
                symbol: "fake".into(),
            })
        );
    }

    #[test]
    fn test_rejects_cross_kind_sock_unwrap_on_fd_opt() {
        let prog = vec![
            cap(1, "fs", ValueType::Fs),
            Stmt::TryOpenRead {
                line: 2,
                fs: "fs".into(),
                dst: "opt_fd".into(),
            },
            Stmt::IfNo {
                line: 3,
                end_line: 7,
                opt: "opt_fd".into(),
                then_body: vec![],
                else_body: vec![Stmt::Unwrap {
                    line: 5,
                    opt: "opt_fd".into(),
                    expect_inner: OptInner::Sock,
                    dst: "s".into(),
                }],
            },
        ];
        assert_eq!(
            run_single_block(&prog),
            Err(CheckError::TypeMismatch {
                line: 5,
                expected: ValueType::Opt(OptInner::Sock),
                got: ValueType::Opt(OptInner::Fd),
                symbol: "opt_fd".into(),
            })
        );
    }

    #[test]
    fn test_rejects_set_none_overwriting_linear_opt() {
        let prog = vec![
            cap(1, "fs", ValueType::Fs),
            Stmt::TryOpenRead {
                line: 2,
                fs: "fs".into(),
                dst: "opt_fd".into(),
            },
            Stmt::SetNone {
                line: 3,
                dst: "opt_fd".into(),
            },
        ];
        assert_eq!(
            run_single_block(&prog),
            Err(CheckError::TypeMismatch {
                line: 3,
                expected: ValueType::Opt(OptInner::Raw),
                got: ValueType::Opt(OptInner::Fd),
                symbol: "opt_fd".into(),
            })
        );
    }

    #[test]
    fn test_rejects_unproven_unwrap_and_write_to_negated_absence() {
        let unproven = vec![
            cap(1, "fs", ValueType::Fs),
            Stmt::TryOpenRead {
                line: 2,
                fs: "fs".into(),
                dst: "opt_fd".into(),
            },
            Stmt::Unwrap {
                line: 3,
                opt: "opt_fd".into(),
                expect_inner: OptInner::Fd,
                dst: "fd".into(),
            },
        ];
        assert_eq!(
            run_single_block(&unproven),
            Err(CheckError::UnprovenUnwrap {
                line: 3,
                name: "opt_fd".into()
            })
        );

        let negated = vec![
            cap(1, "fs", ValueType::Fs),
            Stmt::TryOpenRead {
                line: 2,
                fs: "fs".into(),
                dst: "opt_fd".into(),
            },
            Stmt::IfNo {
                line: 3,
                end_line: 6,
                opt: "opt_fd".into(),
                then_body: vec![Stmt::Unwrap {
                    line: 4,
                    opt: "opt_fd".into(),
                    expect_inner: OptInner::Fd,
                    dst: "fd".into(),
                }],
                else_body: vec![],
            },
        ];
        assert_eq!(
            run_single_block(&negated),
            Err(CheckError::WriteToNegatedAbsence {
                line: 4,
                name: "opt_fd".into()
            })
        );
    }

    #[test]
    fn test_rejects_orphaned_linear_opt_on_scope_exit() {
        let prog = vec![
            cap(1, "fs", ValueType::Fs),
            Stmt::TryOpenRead {
                line: 2,
                fs: "fs".into(),
                dst: "opt_fd".into(),
            },
            Stmt::IfNo {
                line: 3,
                end_line: 5,
                opt: "opt_fd".into(),
                then_body: vec![Stmt::SetValConst {
                    line: 4,
                    dst: "flag".into(),
                }],
                else_body: vec![],
            },
        ];
        assert_eq!(
            run_single_block(&prog),
            Err(CheckError::OrphanedLiveResource {
                decl_line: 2,
                exit_line: 999,
                name: "opt_fd".into(),
            })
        );
    }

    #[test]
    fn test_valid_non_diverging_if_no_then_second_guard_consumes() {
        let prog = vec![
            cap(1, "fs", ValueType::Fs),
            Stmt::SetValConst {
                line: 2,
                dst: "missing".into(),
            },
            Stmt::TryOpenRead {
                line: 3,
                fs: "fs".into(),
                dst: "opt_fd".into(),
            },
            Stmt::IfNo {
                line: 4,
                end_line: 6,
                opt: "opt_fd".into(),
                then_body: vec![Stmt::SetValConst {
                    line: 5,
                    dst: "missing".into(),
                }],
                else_body: vec![],
            },
            Stmt::IfNo {
                line: 7,
                end_line: 11,
                opt: "opt_fd".into(),
                then_body: vec![],
                else_body: vec![
                    Stmt::Unwrap {
                        line: 8,
                        opt: "opt_fd".into(),
                        expect_inner: OptInner::Fd,
                        dst: "fd".into(),
                    },
                    Stmt::CloseHandle {
                        line: 9,
                        handle: "fd".into(),
                        expected_ty: ValueType::Fd,
                        cap: "fs".into(),
                        cap_ty: ValueType::Fs,
                    },
                ],
            },
        ];
        assert_eq!(run_single_block(&prog), Ok(()));
    }

    #[test]
    fn test_example2_catches_shadowed_module_fuel_in_test_block() {
        let module = vec![
            cap(1, "fuel", ValueType::Fuel),
            Stmt::SetFuel {
                line: 2,
                fuel: "fuel".into(),
            },
        ];
        let test_block = vec![
            cap(10, "f", ValueType::Fuel),
            Stmt::SetFuel {
                line: 11,
                fuel: "f".into(),
            },
            Stmt::UseFuelCall {
                line: 12,
                fuel: "fuel".into(),
            },
        ];
        let mut chk = LinearityChecker::new();
        assert_eq!(
            chk.check_module_and_test(&module, 5, &test_block, 15),
            Err(CheckError::ShadowedSingletonCap {
                line: 12,
                old_name: "fuel".into(),
                shadowed_by: "f".into(),
            })
        );
    }

    #[test]
    fn test_rejects_duplicate_singleton_arena_and_mid_test_re_alias() {
        let dup_arena = vec![
            cap(1, "a1", ValueType::Arena),
            cap(2, "a2", ValueType::Arena),
        ];
        assert_eq!(
            run_single_block(&dup_arena),
            Err(CheckError::DuplicateSingletonCap {
                line: 2,
                kind: ValueType::Arena,
                existing: "a1".into(),
                duplicate: "a2".into(),
            })
        );

        let module = vec![cap(1, "fuel", ValueType::Fuel)];
        let bad_test = vec![
            Stmt::SetFuel {
                line: 10,
                fuel: "fuel".into(),
            },
            cap(11, "f", ValueType::Fuel),
        ];
        let mut chk = LinearityChecker::new();
        assert_eq!(
            chk.check_module_and_test(&module, 5, &bad_test, 15),
            Err(CheckError::DuplicateSingletonCap {
                line: 11,
                kind: ValueType::Fuel,
                existing: "fuel".into(),
                duplicate: "f".into(),
            })
        );
    }

    #[test]
    fn test_valid_loop_local_handle_closed_before_break_and_fallthrough() {
        let prog = vec![
            cap(1, "fuel", ValueType::Fuel),
            cap(2, "arena", ValueType::Arena),
            cap(3, "fs", ValueType::Fs),
            Stmt::Looping {
                line: 4,
                end_line: 14,
                fuel: "fuel".into(),
                body: vec![
                    Stmt::OpenRead {
                        line: 5,
                        fs: "fs".into(),
                        dst: "fd".into(),
                    },
                    Stmt::ReadFd {
                        line: 6,
                        fd: "fd".into(),
                        arena: "arena".into(),
                        fs: "fs".into(),
                        dst: "n".into(),
                    },
                    Stmt::If {
                        line: 7,
                        end_line: 11,
                        then_body: vec![
                            Stmt::CloseHandle {
                                line: 8,
                                handle: "fd".into(),
                                expected_ty: ValueType::Fd,
                                cap: "fs".into(),
                                cap_ty: ValueType::Fs,
                            },
                            Stmt::Break { line: 9 },
                        ],
                        else_body: vec![],
                    },
                    Stmt::CloseHandle {
                        line: 12,
                        handle: "fd".into(),
                        expected_ty: ValueType::Fd,
                        cap: "fs".into(),
                        cap_ty: ValueType::Fs,
                    },
                ],
            },
        ];
        assert_eq!(run_single_block(&prog), Ok(()));
    }

    #[test]
    fn test_valid_try_open_guard_break_inside_loop() {
        let prog = vec![
            cap(1, "fuel", ValueType::Fuel),
            cap(2, "fs", ValueType::Fs),
            Stmt::Looping {
                line: 3,
                end_line: 12,
                fuel: "fuel".into(),
                body: vec![
                    Stmt::TryOpenRead {
                        line: 4,
                        fs: "fs".into(),
                        dst: "opt_fd".into(),
                    },
                    Stmt::IfNo {
                        line: 5,
                        end_line: 7,
                        opt: "opt_fd".into(),
                        then_body: vec![Stmt::Break { line: 6 }],
                        else_body: vec![],
                    },
                    Stmt::Unwrap {
                        line: 8,
                        opt: "opt_fd".into(),
                        expect_inner: OptInner::Fd,
                        dst: "fd".into(),
                    },
                    Stmt::CloseHandle {
                        line: 9,
                        handle: "fd".into(),
                        expected_ty: ValueType::Fd,
                        cap: "fs".into(),
                        cap_ty: ValueType::Fs,
                    },
                ],
            },
        ];
        assert_eq!(run_single_block(&prog), Ok(()));
    }

    #[test]
    fn test_rejects_loop_local_handle_leaked_on_break() {
        let prog = vec![
            cap(1, "fuel", ValueType::Fuel),
            cap(2, "fs", ValueType::Fs),
            Stmt::Looping {
                line: 3,
                end_line: 10,
                fuel: "fuel".into(),
                body: vec![
                    Stmt::OpenRead {
                        line: 4,
                        fs: "fs".into(),
                        dst: "fd".into(),
                    },
                    Stmt::If {
                        line: 5,
                        end_line: 7,
                        then_body: vec![Stmt::Break { line: 6 }],
                        else_body: vec![],
                    },
                    Stmt::CloseHandle {
                        line: 8,
                        handle: "fd".into(),
                        expected_ty: ValueType::Fd,
                        cap: "fs".into(),
                        cap_ty: ValueType::Fs,
                    },
                ],
            },
        ];
        assert_eq!(
            run_single_block(&prog),
            Err(CheckError::OrphanedLiveResource {
                decl_line: 4,
                exit_line: 6,
                name: "fd".into(),
            })
        );
    }

    #[test]
    fn test_rejects_consuming_outer_handle_inside_loop_but_allows_borrowing() {
        let bad = vec![
            cap(1, "fuel", ValueType::Fuel),
            cap(2, "fs", ValueType::Fs),
            Stmt::OpenRead {
                line: 3,
                fs: "fs".into(),
                dst: "fd".into(),
            },
            Stmt::Looping {
                line: 4,
                end_line: 7,
                fuel: "fuel".into(),
                body: vec![Stmt::CloseHandle {
                    line: 5,
                    handle: "fd".into(),
                    expected_ty: ValueType::Fd,
                    cap: "fs".into(),
                    cap_ty: ValueType::Fs,
                }],
            },
        ];
        assert_eq!(
            run_single_block(&bad),
            Err(CheckError::LinearConsumeInLoop {
                line: 5,
                name: "fd".into()
            })
        );

        let good = vec![
            cap(1, "fuel", ValueType::Fuel),
            cap(2, "arena", ValueType::Arena),
            cap(3, "fs", ValueType::Fs),
            Stmt::OpenRead {
                line: 4,
                fs: "fs".into(),
                dst: "fd".into(),
            },
            Stmt::Looping {
                line: 5,
                end_line: 8,
                fuel: "fuel".into(),
                body: vec![Stmt::ReadFd {
                    line: 6,
                    fd: "fd".into(),
                    arena: "arena".into(),
                    fs: "fs".into(),
                    dst: "n".into(),
                }],
            },
            Stmt::CloseHandle {
                line: 9,
                handle: "fd".into(),
                expected_ty: ValueType::Fd,
                cap: "fs".into(),
                cap_ty: ValueType::Fs,
            },
        ];
        assert_eq!(run_single_block(&good), Ok(()));
    }

    #[test]
    fn test_abort_exempts_cleanup_and_conditional_consume_still_fails() {
        let abort_ok = vec![
            cap(1, "fs", ValueType::Fs),
            Stmt::OpenRead {
                line: 2,
                fs: "fs".into(),
                dst: "fd".into(),
            },
            Stmt::If {
                line: 3,
                end_line: 6,
                then_body: vec![Stmt::Abort { line: 4 }],
                else_body: vec![],
            },
            Stmt::CloseHandle {
                line: 7,
                handle: "fd".into(),
                expected_ty: ValueType::Fd,
                cap: "fs".into(),
                cap_ty: ValueType::Fs,
            },
        ];
        assert_eq!(run_single_block(&abort_ok), Ok(()));

        let cond_fail = vec![
            cap(1, "fs", ValueType::Fs),
            Stmt::OpenRead {
                line: 2,
                fs: "fs".into(),
                dst: "fd".into(),
            },
            Stmt::Match {
                line: 3,
                end_line: 10,
                arms: vec![
                    vec![Stmt::CloseHandle {
                        line: 4,
                        handle: "fd".into(),
                        expected_ty: ValueType::Fd,
                        cap: "fs".into(),
                        cap_ty: ValueType::Fs,
                    }],
                    vec![],
                ],
            },
        ];
        assert_eq!(
            run_single_block(&cond_fail),
            Err(CheckError::ConditionalLiveConsume {
                line: 3,
                name: "fd".into()
            })
        );
    }
}
