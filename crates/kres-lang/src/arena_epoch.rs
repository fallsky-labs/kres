//! Zero-dependency compile-time `arena_epoch` checker for Kres `wipe-arena` safety.
//!
//! Guarantees that no `Ptr`, `Slice`, or arena-derived `Opt`/`U64` can be dereferenced
//! after `wipe-arena !arena` across branches, `looping` iterations, or `def-fn` calls,
//! with 0 B and 0 ns runtime overhead.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

// ---------------------------------------------------------------------------
// Core Types & Errors
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum EpochValType {
    U64,
    Ptr,
    Slice,
    OptRaw,
    MmapPtr, // Non-arena kernel mmap pointer (`mmap-fd`) -> exempt from wipe-arena
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub struct EpochBinding {
    pub ty: EpochValType,
    /// `Some(e)` if this value points into the `.bss` arena at epoch `e`; `None` otherwise.
    pub arena_epoch: Option<u32>,
    pub alloc_line: u32,
}

#[derive(Clone, Debug)]
pub struct EpochScope {
    pub arena_epoch: u32,
    pub bindings: BTreeMap<String, EpochBinding>,
}

impl EpochScope {
    pub fn new(initial_epoch: u32) -> Self {
        Self {
            arena_epoch: initial_epoch,
            bindings: BTreeMap::new(),
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct EpochOutcome {
    pub diverges: bool,
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum EpochError {
    UndefinedVar {
        line: u32,
        name: String,
    },
    UseAfterArenaWipe {
        use_line: u32,
        alloc_line: u32,
        name: String,
        ptr_epoch: u32,
        current_epoch: u32,
    },
    UnknownFn {
        line: u32,
        name: String,
    },
}

impl fmt::Display for EpochError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UndefinedVar { line, name } => write!(f, "line {line}: undefined var `{name}`"),
            Self::UseAfterArenaWipe {
                use_line,
                alloc_line,
                name,
                ptr_epoch,
                current_epoch,
            } => write!(
                f,
                "line {use_line}: use of arena handle `{name}` (allocated at line {alloc_line}, \
                 epoch {ptr_epoch}) after `wipe-arena` advanced epoch to {current_epoch}"
            ),
            Self::UnknownFn { line, name } => write!(f, "line {line}: unknown def-fn `{name}`"),
        }
    }
}

impl std::error::Error for EpochError {}

// ---------------------------------------------------------------------------
// Minimal AST Surface Exercising Arena Epochs
// ---------------------------------------------------------------------------

#[derive(Clone, Debug)]
pub enum EpochStmt {
    AllocSlab {
        line: u32,
        dst: String,
    },
    TryAllocSlab {
        line: u32,
        dst: String,
    },
    SliceNew {
        line: u32,
        ptr: String,
        dst: String,
    },
    MmapFd {
        line: u32,
        dst: String,
    },
    SetValConst {
        line: u32,
        dst: String,
    },
    /// Models `set-val of <src> to <dst>` and pointer arithmetic `set-val of (src + off) to dst`.
    CopyOrOffset {
        line: u32,
        src: String,
        dst: String,
    },
    /// Any arena read/write (`load-*`, `store-*`, `get-field`, `set-field`, `slice-get/set-*`, `read-fd`).
    ArenaAccess {
        line: u32,
        handle: String,
    },
    WipeArena {
        line: u32,
    },
    CallFn {
        line: u32,
        callee: String,
        args: Vec<String>,
        out: Option<String>,
    },
    Looping {
        line: u32,
        body: Vec<EpochStmt>,
    },
    If {
        then_body: Vec<EpochStmt>,
        else_body: Vec<EpochStmt>,
    },
    Match {
        arms: Vec<Vec<EpochStmt>>,
    },
    Break,
    Abort,
}

#[derive(Clone, Debug)]
pub struct FnDef {
    pub name: String,
    pub params: Vec<(String, EpochValType)>,
    pub returns_arena_ptr: bool,
    pub body: Vec<EpochStmt>,
}

// ---------------------------------------------------------------------------
// Pass 1: DAG `wipes_arena` Function Summary
// ---------------------------------------------------------------------------

/// Computes `wipes_arena: bool` for every `def-fn` in the module.
/// Assumes Kres's I-7 DAG check has already rejected recursion cycles.
pub fn compute_fn_wipes_arena(fns: &[FnDef]) -> BTreeMap<String, bool> {
    let mut direct_wipe: BTreeMap<String, bool> = BTreeMap::new();
    let mut callees: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for f in fns {
        let mut wipes = false;
        let mut calls = BTreeSet::new();
        scan_stmts_for_wipes_and_calls(&f.body, &mut wipes, &mut calls);
        direct_wipe.insert(f.name.clone(), wipes);
        callees.insert(f.name.clone(), calls);
    }

    let mut summary = direct_wipe;
    loop {
        let mut changed = false;
        for f in fns {
            if summary[&f.name] {
                continue;
            }
            if callees[&f.name]
                .iter()
                .any(|c| summary.get(c).copied().unwrap_or(false))
            {
                summary.insert(f.name.clone(), true);
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
    summary
}

fn scan_stmts_for_wipes_and_calls(
    stmts: &[EpochStmt],
    wipes: &mut bool,
    calls: &mut BTreeSet<String>,
) {
    for s in stmts {
        match s {
            EpochStmt::WipeArena { .. } => *wipes = true,
            EpochStmt::CallFn { callee, .. } => {
                calls.insert(callee.clone());
            }
            EpochStmt::Looping { body, .. } => scan_stmts_for_wipes_and_calls(body, wipes, calls),
            EpochStmt::If {
                then_body,
                else_body,
            } => {
                scan_stmts_for_wipes_and_calls(then_body, wipes, calls);
                scan_stmts_for_wipes_and_calls(else_body, wipes, calls);
            }
            EpochStmt::Match { arms } => {
                for arm in arms {
                    scan_stmts_for_wipes_and_calls(arm, wipes, calls);
                }
            }
            _ => {}
        }
    }
}

// ---------------------------------------------------------------------------
// Pass 2: `ArenaEpochChecker`
// ---------------------------------------------------------------------------

pub struct ArenaEpochChecker {
    next_epoch_id: u32,
    fn_wipes: BTreeMap<String, bool>,
    fn_returns_arena: BTreeMap<String, bool>,
}

impl ArenaEpochChecker {
    pub fn new(fns: &[FnDef]) -> Self {
        let fn_wipes = compute_fn_wipes_arena(fns);
        let fn_returns_arena = fns
            .iter()
            .map(|f| (f.name.clone(), f.returns_arena_ptr))
            .collect();
        Self {
            next_epoch_id: 1,
            fn_wipes,
            fn_returns_arena,
        }
    }

    #[inline]
    fn fresh_epoch(&mut self) -> u32 {
        let id = self.next_epoch_id;
        self.next_epoch_id += 1;
        id
    }

    /// Checks all `def-fn` bodies and the top-level entry block.
    pub fn check_program(&mut self, fns: &[FnDef], entry: &[EpochStmt]) -> Result<(), EpochError> {
        for f in fns {
            let entry_epoch = self.fresh_epoch();
            let mut scope = EpochScope::new(entry_epoch);
            for (name, ty) in &f.params {
                let ep = match ty {
                    EpochValType::Ptr | EpochValType::Slice => Some(entry_epoch),
                    _ => None,
                };
                scope.bindings.insert(
                    name.clone(),
                    EpochBinding {
                        ty: *ty,
                        arena_epoch: ep,
                        alloc_line: 0,
                    },
                );
            }
            let parent_keys: BTreeSet<String> = scope.bindings.keys().cloned().collect();
            self.check_block(&f.body, &mut scope, &parent_keys)?;
        }

        let top_epoch = self.fresh_epoch();
        let mut top_scope = EpochScope::new(top_epoch);
        let empty = BTreeSet::new();
        self.check_block(entry, &mut top_scope, &empty)?;
        Ok(())
    }

    pub fn check_block(
        &mut self,
        stmts: &[EpochStmt],
        scope: &mut EpochScope,
        parent_keys: &BTreeSet<String>,
    ) -> Result<EpochOutcome, EpochError> {
        let mut diverges = false;
        for stmt in stmts {
            if diverges {
                break;
            }
            if self.check_stmt(stmt, scope)?.diverges {
                diverges = true;
            }
        }
        if !diverges {
            scope.bindings.retain(|k, _| parent_keys.contains(k));
        }
        Ok(EpochOutcome { diverges })
    }

    fn check_stmt(
        &mut self,
        stmt: &EpochStmt,
        scope: &mut EpochScope,
    ) -> Result<EpochOutcome, EpochError> {
        match stmt {
            EpochStmt::AllocSlab { line, dst } => {
                scope.bindings.insert(
                    dst.clone(),
                    EpochBinding {
                        ty: EpochValType::Ptr,
                        arena_epoch: Some(scope.arena_epoch),
                        alloc_line: *line,
                    },
                );
                Ok(EpochOutcome { diverges: false })
            }
            EpochStmt::TryAllocSlab { line, dst } => {
                scope.bindings.insert(
                    dst.clone(),
                    EpochBinding {
                        ty: EpochValType::OptRaw,
                        arena_epoch: Some(scope.arena_epoch),
                        alloc_line: *line,
                    },
                );
                Ok(EpochOutcome { diverges: false })
            }
            EpochStmt::SliceNew { line, ptr, dst } => {
                self.require_valid_handle(scope, *line, ptr)?;
                scope.bindings.insert(
                    dst.clone(),
                    EpochBinding {
                        ty: EpochValType::Slice,
                        arena_epoch: Some(scope.arena_epoch),
                        alloc_line: *line,
                    },
                );
                Ok(EpochOutcome { diverges: false })
            }
            EpochStmt::MmapFd { line, dst } => {
                scope.bindings.insert(
                    dst.clone(),
                    EpochBinding {
                        ty: EpochValType::MmapPtr,
                        arena_epoch: None,
                        alloc_line: *line,
                    },
                );
                Ok(EpochOutcome { diverges: false })
            }
            EpochStmt::SetValConst { line, dst } => {
                scope.bindings.insert(
                    dst.clone(),
                    EpochBinding {
                        ty: EpochValType::U64,
                        arena_epoch: None,
                        alloc_line: *line,
                    },
                );
                Ok(EpochOutcome { diverges: false })
            }
            EpochStmt::CopyOrOffset { line, src, dst } => {
                let b = scope
                    .bindings
                    .get(src)
                    .ok_or_else(|| EpochError::UndefinedVar {
                        line: *line,
                        name: src.clone(),
                    })?
                    .clone();
                scope.bindings.insert(
                    dst.clone(),
                    EpochBinding {
                        ty: b.ty,
                        arena_epoch: b.arena_epoch,
                        alloc_line: if b.arena_epoch.is_some() {
                            b.alloc_line
                        } else {
                            *line
                        },
                    },
                );
                Ok(EpochOutcome { diverges: false })
            }
            EpochStmt::ArenaAccess { line, handle } => {
                self.require_valid_handle(scope, *line, handle)?;
                Ok(EpochOutcome { diverges: false })
            }
            EpochStmt::WipeArena { .. } => {
                scope.arena_epoch = self.fresh_epoch();
                Ok(EpochOutcome { diverges: false })
            }
            EpochStmt::CallFn {
                line,
                callee,
                args,
                out,
            } => {
                let Some(&wipes) = self.fn_wipes.get(callee) else {
                    return Err(EpochError::UnknownFn {
                        line: *line,
                        name: callee.clone(),
                    });
                };
                for arg in args {
                    self.require_valid_handle(scope, *line, arg)?;
                }
                if wipes {
                    scope.arena_epoch = self.fresh_epoch();
                }
                if let Some(dst) = out {
                    let returns_arena = self.fn_returns_arena[callee];
                    scope.bindings.insert(
                        dst.clone(),
                        EpochBinding {
                            ty: if returns_arena {
                                EpochValType::Ptr
                            } else {
                                EpochValType::U64
                            },
                            arena_epoch: if returns_arena {
                                Some(scope.arena_epoch)
                            } else {
                                None
                            },
                            alloc_line: *line,
                        },
                    );
                }
                Ok(EpochOutcome { diverges: false })
            }
            EpochStmt::Looping { body, .. } => {
                let body_wipes = self.stmts_may_wipe(body);
                let parent_keys: BTreeSet<String> = scope.bindings.keys().cloned().collect();
                let mut body_scope = scope.clone();

                if body_wipes {
                    body_scope.arena_epoch = self.fresh_epoch();
                }
                self.check_block(body, &mut body_scope, &parent_keys)?;
                if body_wipes {
                    scope.arena_epoch = self.fresh_epoch();
                }
                Ok(EpochOutcome { diverges: false })
            }
            EpochStmt::If {
                then_body,
                else_body,
            } => self.check_branches(&[then_body.as_slice(), else_body.as_slice()], scope),
            EpochStmt::Match { arms } => {
                let slices: Vec<&[EpochStmt]> = arms.iter().map(Vec::as_slice).collect();
                self.check_branches(&slices, scope)
            }
            EpochStmt::Break | EpochStmt::Abort => Ok(EpochOutcome { diverges: true }),
        }
    }

    fn require_valid_handle(
        &self,
        scope: &EpochScope,
        use_line: u32,
        name: &str,
    ) -> Result<(), EpochError> {
        let b = scope
            .bindings
            .get(name)
            .ok_or_else(|| EpochError::UndefinedVar {
                line: use_line,
                name: name.to_owned(),
            })?;
        if let Some(ptr_epoch) = b.arena_epoch {
            if ptr_epoch != scope.arena_epoch {
                return Err(EpochError::UseAfterArenaWipe {
                    use_line,
                    alloc_line: b.alloc_line,
                    name: name.to_owned(),
                    ptr_epoch,
                    current_epoch: scope.arena_epoch,
                });
            }
        }
        Ok(())
    }

    fn stmts_may_wipe(&self, stmts: &[EpochStmt]) -> bool {
        let mut wipes = false;
        let mut calls = BTreeSet::new();
        scan_stmts_for_wipes_and_calls(stmts, &mut wipes, &mut calls);
        wipes || calls.iter().any(|c| self.fn_wipes.get(c).copied().unwrap_or(false))
    }

    fn check_branches(
        &mut self,
        arms: &[&[EpochStmt]],
        parent: &mut EpochScope,
    ) -> Result<EpochOutcome, EpochError> {
        let parent_keys: BTreeSet<String> = parent.bindings.keys().cloned().collect();
        let mut surviving: Vec<EpochScope> = Vec::with_capacity(arms.len());

        for arm in arms {
            let mut arm_scope = parent.clone();
            let out = self.check_block(arm, &mut arm_scope, &parent_keys)?;
            if !out.diverges {
                surviving.push(arm_scope);
            }
        }

        if surviving.is_empty() {
            return Ok(EpochOutcome { diverges: true });
        }

        if surviving.len() == 1 {
            let only = surviving.pop().unwrap();
            parent.arena_epoch = only.arena_epoch;
            parent.bindings = only.bindings;
            return Ok(EpochOutcome { diverges: false });
        }

        let any_wiped = surviving.iter().any(|s| s.arena_epoch != parent.arena_epoch);
        let merged_epoch = if any_wiped {
            self.fresh_epoch()
        } else {
            parent.arena_epoch
        };

        for (name, pb) in parent.bindings.iter_mut() {
            let any_arena = surviving
                .iter()
                .any(|s| s.bindings[name].arena_epoch.is_some());
            if !any_arena {
                pb.arena_epoch = None;
                continue;
            }
            let valid_in_all = surviving
                .iter()
                .all(|s| s.bindings[name].arena_epoch == Some(s.arena_epoch));
            if valid_in_all {
                pb.arena_epoch = Some(merged_epoch);
            } else {
                pb.arena_epoch = Some(0);
            }
        }

        parent.arena_epoch = merged_epoch;
        Ok(EpochOutcome { diverges: false })
    }
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn run(fns: &[FnDef], entry: &[EpochStmt]) -> Result<(), EpochError> {
        let mut chk = ArenaEpochChecker::new(fns);
        chk.check_program(fns, entry)
    }

    #[test]
    fn test_rejects_direct_use_after_wipe_and_propagated_alias() {
        let prog = vec![
            EpochStmt::AllocSlab {
                line: 1,
                dst: "buf".into(),
            },
            EpochStmt::CopyOrOffset {
                line: 2,
                src: "buf".into(),
                dst: "off".into(),
            },
            EpochStmt::WipeArena { line: 3 },
            EpochStmt::ArenaAccess {
                line: 4,
                handle: "off".into(),
            },
        ];
        assert!(matches!(
            run(&[], &prog),
            Err(EpochError::UseAfterArenaWipe { use_line: 4, alloc_line: 1, ref name, .. })
                if name == "off"
        ));
    }

    #[test]
    fn test_conditional_wipe_invalidates_untouched_ptr_but_keeps_reallocated_ptr() {
        let bad = vec![
            EpochStmt::AllocSlab {
                line: 1,
                dst: "stale".into(),
            },
            EpochStmt::If {
                then_body: vec![EpochStmt::WipeArena { line: 2 }],
                else_body: vec![],
            },
            EpochStmt::ArenaAccess {
                line: 3,
                handle: "stale".into(),
            },
        ];
        assert!(matches!(
            run(&[], &bad),
            Err(EpochError::UseAfterArenaWipe { use_line: 3, ref name, .. }) if name == "stale"
        ));

        let good = vec![
            EpochStmt::AllocSlab {
                line: 1,
                dst: "p".into(),
            },
            EpochStmt::If {
                then_body: vec![
                    EpochStmt::WipeArena { line: 2 },
                    EpochStmt::AllocSlab {
                        line: 3,
                        dst: "p".into(),
                    },
                ],
                else_body: vec![],
            },
            EpochStmt::ArenaAccess {
                line: 4,
                handle: "p".into(),
            },
        ];
        assert_eq!(run(&[], &good), Ok(()));
    }

    #[test]
    fn test_diverging_wipe_branch_does_not_invalidate_fallthrough() {
        let prog = vec![
            EpochStmt::AllocSlab {
                line: 1,
                dst: "p".into(),
            },
            EpochStmt::If {
                then_body: vec![EpochStmt::WipeArena { line: 2 }, EpochStmt::Abort],
                else_body: vec![],
            },
            EpochStmt::ArenaAccess {
                line: 3,
                handle: "p".into(),
            },
        ];
        assert_eq!(run(&[], &prog), Ok(()));
    }

    #[test]
    fn test_loop_wiping_rejects_pre_loop_ptr_but_allows_loop_local_alloc_before_wipe() {
        let bad = vec![
            EpochStmt::AllocSlab {
                line: 1,
                dst: "outer".into(),
            },
            EpochStmt::Looping {
                line: 2,
                body: vec![
                    EpochStmt::ArenaAccess {
                        line: 3,
                        handle: "outer".into(),
                    },
                    EpochStmt::WipeArena { line: 4 },
                ],
            },
        ];
        assert!(matches!(
            run(&[], &bad),
            Err(EpochError::UseAfterArenaWipe { use_line: 3, ref name, .. }) if name == "outer"
        ));

        let good = vec![EpochStmt::Looping {
            line: 1,
            body: vec![
                EpochStmt::AllocSlab {
                    line: 2,
                    dst: "scratch".into(),
                },
                EpochStmt::ArenaAccess {
                    line: 3,
                    handle: "scratch".into(),
                },
                EpochStmt::WipeArena { line: 4 },
            ],
        }];
        assert_eq!(run(&[], &good), Ok(()));
    }

    #[test]
    fn test_transitive_def_fn_wipe_invalidates_caller_ptr_and_returns_fresh_ptr() {
        let fns = vec![
            FnDef {
                name: "reset-inner".into(),
                params: vec![],
                returns_arena_ptr: false,
                body: vec![EpochStmt::WipeArena { line: 10 }],
            },
            FnDef {
                name: "reset-and-alloc".into(),
                params: vec![],
                returns_arena_ptr: true,
                body: vec![
                    EpochStmt::CallFn {
                        line: 20,
                        callee: "reset-inner".into(),
                        args: vec![],
                        out: None,
                    },
                    EpochStmt::AllocSlab {
                        line: 21,
                        dst: "out".into(),
                    },
                ],
            },
        ];

        let bad = vec![
            EpochStmt::AllocSlab {
                line: 1,
                dst: "old_p".into(),
            },
            EpochStmt::CallFn {
                line: 2,
                callee: "reset-and-alloc".into(),
                args: vec![],
                out: Some("new_p".into()),
            },
            EpochStmt::ArenaAccess {
                line: 3,
                handle: "new_p".into(),
            },
            EpochStmt::ArenaAccess {
                line: 4,
                handle: "old_p".into(),
            },
        ];
        assert!(matches!(
            run(&fns, &bad),
            Err(EpochError::UseAfterArenaWipe { use_line: 4, ref name, .. }) if name == "old_p"
        ));
    }

    #[test]
    fn test_mmap_ptr_is_exempt_from_wipe_arena() {
        let prog = vec![
            EpochStmt::MmapFd {
                line: 1,
                dst: "fb".into(),
            },
            EpochStmt::WipeArena { line: 2 },
            EpochStmt::ArenaAccess {
                line: 3,
                handle: "fb".into(),
            },
        ];
        assert_eq!(run(&[], &prog), Ok(()));
    }
}
