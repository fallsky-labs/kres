//! Static verb/kernel eligibility pass and DAG-memoized `kernel_fuel_bound`
//! computation for `par-map`, `par-zip`, `par-fold`, and `par-scan`.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;

use crate::par_ir::{LaneWidth, ParOp};

/// Maximum constant trip count for any single `looping` block inside a parallel kernel.
pub const MAX_INNER_LOOP_TRIPS: u64 = 16;
/// Maximum worst-case fuel cost per element (`W_k = 1 + loop_fuel(kernel)`).
/// Bounds nested-loop unroll blowup and guarantees safe conversion to `u32` for WGSL.
pub const MAX_KERNEL_FUEL_BOUND: u64 = 64;
/// Matches Kres Invariant I-7 call-depth ceiling.
pub const MAX_DAG_CALL_DEPTH: usize = 64;

// ---------------------------------------------------------------------------
// Minimal Adapter Structs (Wire Directly to `parser.rs` / `checker.rs` Types)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParValType {
    U64,
    F64,
    Ptr,
    Slice,
    OptRaw,
    Arena,
    Fuel,
    LinearHandle,
    OtherCap,
}

#[derive(Clone, Debug)]
pub struct ParScopeBinding {
    pub ty: ParValType,
    pub arena_epoch: Option<u32>,
    pub negated_absence: bool,
    pub unconsumed_linear: bool,
}

#[derive(Clone, Debug)]
pub struct ParCallSite {
    pub line: u32,
    pub verb: &'static str,
    pub op: ParOp,
    pub width: LaneWidth,
    pub kernel_name: String,
    pub src_a: String,
    /// `against` slice for `par-zip`.
    pub src_b: Option<String>,
    /// `against` U64 var for `par-fold` / `par-scan`.
    pub init_var: Option<String>,
    /// Populated if `against` is a literal integer.
    pub init_const: Option<u64>,
    /// `!dst` slice for `map` / `zip` / `scan`.
    pub dst: Option<String>,
    /// `to acc` / `to total`.
    pub out_var: Option<String>,
    pub arena: String,
    pub fuel: String,
}

/// Output attached to `IrStmt::ParMap/Zip/Fold/Scan` and `codegen_wgsl::ParDispatchSpec`.
#[derive(Clone, PartialEq, Eq, Debug)]
pub struct ParCallInfo {
    pub op: ParOp,
    pub width: LaneWidth,
    pub kernel_name: String,
    /// `W_k >= 1`.
    pub kernel_fuel_bound: u32,
    /// `1` for Map/Zip/Fold, `2` for Scan.
    pub fuel_multiplier: u32,
    pub requires_assoc_proof: bool,
    pub declared_identity: Option<u64>,
}

#[derive(Clone, Debug)]
pub enum KernelIrStmt {
    PureScalarOp,
    Call {
        line: u32,
        callee: String,
    },
    If {
        then_body: Vec<KernelIrStmt>,
        else_body: Vec<KernelIrStmt>,
    },
    Match {
        arms: Vec<Vec<KernelIrStmt>>,
    },
    Looping {
        line: u32,
        const_count: Option<u64>,
        body: Vec<KernelIrStmt>,
    },
    Break {
        line: u32,
    },
    Disallowed {
        line: u32,
        reason: &'static str,
    },
}

#[derive(Clone, Debug)]
pub struct KernelFnDef {
    pub name: String,
    pub decl_line: u32,
    pub effective_ring: u8,
    pub has_in_param: bool,
    pub has_in2_param: bool,
    pub has_mut_param: bool,
    pub has_out_param: bool,
    pub has_arena_cap: bool,
    pub has_fuel_cap: bool,
    pub has_via_cap: bool,
    pub no_trap: bool,
    pub associative: bool,
    pub identity: Option<u64>,
    pub body: Vec<KernelIrStmt>,
}

// ---------------------------------------------------------------------------
// Structured Errors (Maps to Kres Invariants I-1, I-2, I-3, I-4, I-7, I-8, I-9)
// ---------------------------------------------------------------------------

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum ParCheckError {
    UndefinedVar {
        line: u32,
        name: String,
    },
    WrongRoleType {
        line: u32,
        role: &'static str,
        name: String,
        expected: ParValType,
        got: ParValType,
    },
    UseAfterArenaWipe {
        line: u32,
        name: String,
    },
    AliasedArgs {
        line: u32,
        a: String,
        b: String,
    },
    WriteToNegatedAbsence {
        line: u32,
        name: String,
    },
    OrphanedLiveResource {
        line: u32,
        name: String,
    },
    InitOutOfLaneRange {
        line: u32,
        width: LaneWidth,
        value: u64,
    },
    UnknownKernel {
        line: u32,
        name: String,
    },
    KernelNotRing0 {
        line: u32,
        kernel: String,
        ring: u8,
    },
    KernelHasForbiddenCap {
        line: u32,
        kernel: String,
        cap_kind: &'static str,
    },
    KernelArityMismatch {
        line: u32,
        kernel: String,
        expected: &'static str,
    },
    KernelLoopNotConstant {
        line: u32,
        kernel: String,
    },
    KernelLoopExceedsLimit {
        line: u32,
        kernel: String,
        count: u64,
        max: u64,
    },
    KernelBreakForbidden {
        line: u32,
        kernel: String,
    },
    KernelDisallowedStmt {
        line: u32,
        kernel: String,
        reason: &'static str,
    },
    KernelFuelBoundExceeded {
        line: u32,
        kernel: String,
        bound: u64,
        max: u64,
    },
    KernelFuelOverflow {
        line: u32,
        kernel: String,
    },
    KernelCallDepthExceeded {
        line: u32,
        kernel: String,
    },
    KernelRecursionCycle {
        line: u32,
        kernel: String,
    },
    KernelIdentityOutOfRange {
        line: u32,
        kernel: String,
        value: u64,
    },
}

impl ParCheckError {
    pub const fn invariant(&self) -> &'static str {
        match self {
            Self::UseAfterArenaWipe { .. } => "I-2",
            Self::OrphanedLiveResource { .. } => "I-3",
            Self::KernelNotRing0 { .. } | Self::KernelHasForbiddenCap { .. } => "I-4",
            Self::KernelCallDepthExceeded { .. } | Self::KernelRecursionCycle { .. } => "I-7",
            Self::KernelLoopNotConstant { .. }
            | Self::KernelLoopExceedsLimit { .. }
            | Self::KernelFuelBoundExceeded { .. }
            | Self::KernelFuelOverflow { .. } => "I-8",
            Self::KernelIdentityOutOfRange { .. } => "I-9",
            _ => "I-1",
        }
    }
}

impl fmt::Display for ParCheckError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "[{}] {self:?}", self.invariant())
    }
}

impl std::error::Error for ParCheckError {}

// ---------------------------------------------------------------------------
// Pass A: Call-Site Eligibility Check
// ---------------------------------------------------------------------------

pub struct ParAnalyzer<'a> {
    fns: &'a BTreeMap<String, KernelFnDef>,
    /// Memoized `loop_fuel(fn_name)` across the DAG (excludes entry `+1` step).
    loop_fuel_memo: BTreeMap<String, u64>,
    /// Defensive 3-color cycle guard in case caller invokes this before I-7 check.
    visiting: BTreeSet<String>,
}

impl<'a> ParAnalyzer<'a> {
    pub fn new(fns: &'a BTreeMap<String, KernelFnDef>) -> Self {
        Self {
            fns,
            loop_fuel_memo: BTreeMap::new(),
            visiting: BTreeSet::new(),
        }
    }

    /// Validates a `par-map` / `par-zip` / `par-fold` / `par-scan` call site,
    /// checks transitive kernel eligibility, computes `W_k`, and binds `to <var>`
    /// if present.
    pub fn check_par_call(
        &mut self,
        site: &ParCallSite,
        scope: &mut BTreeMap<String, ParScopeBinding>,
        current_arena_epoch: u32,
    ) -> Result<ParCallInfo, ParCheckError> {
        // 1. Capabilities (`in arena : Arena`, `<fuel> : Fuel`).
        require_cap(scope, site.line, "in", &site.arena, ParValType::Arena)?;
        require_cap(scope, site.line, "fuel", &site.fuel, ParValType::Fuel)?;

        // 2. Slice arguments & compile-time `arena_epoch` checks.
        require_slice(scope, site.line, "from", &site.src_a, current_arena_epoch)?;
        if let Some(src_b) = &site.src_b {
            require_slice(scope, site.line, "against", src_b, current_arena_epoch)?;
        }
        if let Some(dst) = &site.dst {
            require_slice(scope, site.line, "!", dst, current_arena_epoch)?;
        }

        // 3. Initial scalar operand for `par-fold` / `par-scan`.
        if let Some(init_var) = &site.init_var {
            let b = scope
                .get(init_var)
                .ok_or_else(|| ParCheckError::UndefinedVar {
                    line: site.line,
                    name: init_var.clone(),
                })?;
            if b.ty != ParValType::U64 {
                return Err(ParCheckError::WrongRoleType {
                    line: site.line,
                    role: "against",
                    name: init_var.clone(),
                    expected: ParValType::U64,
                    got: b.ty,
                });
            }
        }
        if let Some(c) = site.init_const {
            if c > site.width.max_val() {
                return Err(ParCheckError::InitOutOfLaneRange {
                    line: site.line,
                    width: site.width,
                    value: c,
                });
            }
        }

        // 4. `to` destination aliasing & overwrite safety (`src == dst` stays allowed on map/zip/scan).
        if let Some(out) = &site.out_var {
            if out == &site.src_a || out == &site.arena || out == &site.fuel {
                return Err(ParCheckError::AliasedArgs {
                    line: site.line,
                    a: out.clone(),
                    b: site.src_a.clone(),
                });
            }
            if let Some(dst) = &site.dst {
                if out == dst {
                    return Err(ParCheckError::AliasedArgs {
                        line: site.line,
                        a: out.clone(),
                        b: dst.clone(),
                    });
                }
            }
            if let Some(existing) = scope.get(out) {
                if existing.negated_absence {
                    return Err(ParCheckError::WriteToNegatedAbsence {
                        line: site.line,
                        name: out.clone(),
                    });
                }
                if existing.unconsumed_linear {
                    return Err(ParCheckError::OrphanedLiveResource {
                        line: site.line,
                        name: out.clone(),
                    });
                }
                if existing.ty != ParValType::U64 {
                    return Err(ParCheckError::WrongRoleType {
                        line: site.line,
                        role: "to",
                        name: out.clone(),
                        expected: ParValType::U64,
                        got: existing.ty,
                    });
                }
            }
        }

        // 5. Kernel header eligibility + transitive vectorizability + `kernel_fuel_bound`.
        let k = self
            .fns
            .get(&site.kernel_name)
            .ok_or_else(|| ParCheckError::UnknownKernel {
                line: site.line,
                name: site.kernel_name.clone(),
            })?;

        self.check_entry_kernel_header(site, k)?;

        let inner_fuel = self.compute_loop_fuel(&k.name, 0)?;
        let w_k = 1u64
            .checked_add(inner_fuel)
            .ok_or_else(|| ParCheckError::KernelFuelOverflow {
                line: site.line,
                kernel: k.name.clone(),
            })?;
        if w_k > MAX_KERNEL_FUEL_BOUND {
            return Err(ParCheckError::KernelFuelBoundExceeded {
                line: site.line,
                kernel: k.name.clone(),
                bound: w_k,
                max: MAX_KERNEL_FUEL_BOUND,
            });
        }

        // 6. Bind `to <acc|total>` as a pure non-arena `U64`.
        if let Some(out) = &site.out_var {
            scope.insert(
                out.clone(),
                ParScopeBinding {
                    ty: ParValType::U64,
                    arena_epoch: None,
                    negated_absence: false,
                    unconsumed_linear: false,
                },
            );
        }

        Ok(ParCallInfo {
            op: site.op,
            width: site.width,
            kernel_name: k.name.clone(),
            kernel_fuel_bound: w_k as u32,
            fuel_multiplier: site.op.fuel_multiplier(),
            requires_assoc_proof: site.op.needs_assoc_proof(),
            declared_identity: k.identity,
        })
    }

    fn check_entry_kernel_header(
        &self,
        site: &ParCallSite,
        k: &KernelFnDef,
    ) -> Result<(), ParCheckError> {
        self.check_pure_ring0_header(site.line, k)?;

        if site.op.is_binary() {
            if !k.has_in_param || !k.has_in2_param || !k.has_out_param || k.has_mut_param {
                return Err(ParCheckError::KernelArityMismatch {
                    line: site.line,
                    kernel: k.name.clone(),
                    expected: "from a against b to out (no !mut)",
                });
            }
        } else if !k.has_in_param || k.has_in2_param || !k.has_out_param || k.has_mut_param {
            return Err(ParCheckError::KernelArityMismatch {
                line: site.line,
                kernel: k.name.clone(),
                expected: "of x to out (no against, no !mut)",
            });
        }

        if let Some(id) = k.identity {
            if id > site.width.max_val() {
                return Err(ParCheckError::KernelIdentityOutOfRange {
                    line: site.line,
                    kernel: k.name.clone(),
                    value: id,
                });
            }
        }
        Ok(())
    }

    fn check_pure_ring0_header(
        &self,
        call_line: u32,
        k: &KernelFnDef,
    ) -> Result<(), ParCheckError> {
        if k.effective_ring != 0 {
            return Err(ParCheckError::KernelNotRing0 {
                line: call_line,
                kernel: k.name.clone(),
                ring: k.effective_ring,
            });
        }
        if k.has_arena_cap {
            return Err(ParCheckError::KernelHasForbiddenCap {
                line: call_line,
                kernel: k.name.clone(),
                cap_kind: "Arena",
            });
        }
        if k.has_via_cap {
            return Err(ParCheckError::KernelHasForbiddenCap {
                line: call_line,
                kernel: k.name.clone(),
                cap_kind: "via",
            });
        }
        Ok(())
    }

    // -----------------------------------------------------------------------
    // Pass B: Transitive Vectorizability & DAG-Memoized `loop_fuel`
    // -----------------------------------------------------------------------

    /// Returns the exact worst-case `looping` fuel consumed inside `fn_name`
    /// and all transitive callees (0 for loop-free functions).
    pub fn compute_loop_fuel(&mut self, fn_name: &str, depth: usize) -> Result<u64, ParCheckError> {
        if let Some(&cached) = self.loop_fuel_memo.get(fn_name) {
            return Ok(cached);
        }
        let k = self
            .fns
            .get(fn_name)
            .ok_or_else(|| ParCheckError::UnknownKernel {
                line: 0,
                name: fn_name.to_owned(),
            })?;
        if depth > MAX_DAG_CALL_DEPTH {
            return Err(ParCheckError::KernelCallDepthExceeded {
                line: k.decl_line,
                kernel: fn_name.to_owned(),
            });
        }
        if self.visiting.contains(fn_name) {
            return Err(ParCheckError::KernelRecursionCycle {
                line: k.decl_line,
                kernel: fn_name.to_owned(),
            });
        }

        // Helpers may have any pure scalar arity, but must still be strict ring 0.
        self.check_pure_ring0_header(k.decl_line, k)?;

        self.visiting.insert(fn_name.to_owned());
        let body_cost = self.compute_block_fuel(fn_name, &k.body, depth);
        self.visiting.remove(fn_name);

        let cost = body_cost?;
        self.loop_fuel_memo.insert(fn_name.to_owned(), cost);
        Ok(cost)
    }

    fn compute_block_fuel(
        &mut self,
        owner: &str,
        stmts: &[KernelIrStmt],
        depth: usize,
    ) -> Result<u64, ParCheckError> {
        let mut total: u64 = 0;

        for stmt in stmts {
            let step_cost = match stmt {
                KernelIrStmt::PureScalarOp => 0,
                KernelIrStmt::Call { line, callee } => {
                    if !self.fns.contains_key(callee) {
                        return Err(ParCheckError::UnknownKernel {
                            line: *line,
                            name: callee.clone(),
                        });
                    }
                    self.compute_loop_fuel(callee, depth + 1)?
                }
                KernelIrStmt::If {
                    then_body,
                    else_body,
                } => {
                    let t = self.compute_block_fuel(owner, then_body, depth)?;
                    let e = self.compute_block_fuel(owner, else_body, depth)?;
                    t.max(e)
                }
                KernelIrStmt::Match { arms } => {
                    let mut best = 0u64;
                    for arm in arms {
                        let c = self.compute_block_fuel(owner, arm, depth)?;
                        if c > best {
                            best = c;
                        }
                    }
                    best
                }
                KernelIrStmt::Looping {
                    line,
                    const_count,
                    body,
                } => {
                    let Some(k) = *const_count else {
                        return Err(ParCheckError::KernelLoopNotConstant {
                            line: *line,
                            kernel: owner.to_owned(),
                        });
                    };
                    if k > MAX_INNER_LOOP_TRIPS {
                        return Err(ParCheckError::KernelLoopExceedsLimit {
                            line: *line,
                            kernel: owner.to_owned(),
                            count: k,
                            max: MAX_INNER_LOOP_TRIPS,
                        });
                    }
                    // Validate body even when `k == 0` so disallowed ops/breaks are still caught.
                    let inner = self.compute_block_fuel(owner, body, depth)?;
                    let per_iter =
                        1u64.checked_add(inner)
                            .ok_or_else(|| ParCheckError::KernelFuelOverflow {
                                line: *line,
                                kernel: owner.to_owned(),
                            })?;
                    k.checked_mul(per_iter)
                        .ok_or_else(|| ParCheckError::KernelFuelOverflow {
                            line: *line,
                            kernel: owner.to_owned(),
                        })?
                }
                KernelIrStmt::Break { line } => {
                    return Err(ParCheckError::KernelBreakForbidden {
                        line: *line,
                        kernel: owner.to_owned(),
                    });
                }
                KernelIrStmt::Disallowed { line, reason } => {
                    return Err(ParCheckError::KernelDisallowedStmt {
                        line: *line,
                        kernel: owner.to_owned(),
                        reason,
                    });
                }
            };

            total = total
                .checked_add(step_cost)
                .ok_or_else(|| ParCheckError::KernelFuelOverflow {
                    line: 0,
                    kernel: owner.to_owned(),
                })?;
        }

        Ok(total)
    }
}

/// Exact upfront fuel deduction emitted before SIMD wave or GPU launch:
/// `elem_count * fuel_multiplier * kernel_fuel_bound` (checked `U64` mul -> trap `101` on overflow,
/// `fuel >= cost` check -> trap `102` before touching memory).
#[must_use]
pub fn static_dispatch_fuel_cost(elem_count: u64, info: &ParCallInfo) -> Option<u64> {
    elem_count
        .checked_mul(info.fuel_multiplier as u64)?
        .checked_mul(info.kernel_fuel_bound as u64)
}

fn require_cap(
    scope: &BTreeMap<String, ParScopeBinding>,
    line: u32,
    role: &'static str,
    name: &str,
    expected: ParValType,
) -> Result<(), ParCheckError> {
    let b = scope.get(name).ok_or_else(|| ParCheckError::UndefinedVar {
        line,
        name: name.to_owned(),
    })?;
    if b.ty != expected {
        return Err(ParCheckError::WrongRoleType {
            line,
            role,
            name: name.to_owned(),
            expected,
            got: b.ty,
        });
    }
    Ok(())
}

fn require_slice(
    scope: &BTreeMap<String, ParScopeBinding>,
    line: u32,
    role: &'static str,
    name: &str,
    current_arena_epoch: u32,
) -> Result<(), ParCheckError> {
    let b = scope.get(name).ok_or_else(|| ParCheckError::UndefinedVar {
        line,
        name: name.to_owned(),
    })?;
    if b.ty != ParValType::Slice {
        return Err(ParCheckError::WrongRoleType {
            line,
            role,
            name: name.to_owned(),
            expected: ParValType::Slice,
            got: b.ty,
        });
    }
    if let Some(ep) = b.arena_epoch {
        if ep != current_arena_epoch {
            return Err(ParCheckError::UseAfterArenaWipe {
                line,
                name: name.to_owned(),
            });
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Unit Tests
// ---------------------------------------------------------------------------

#[cfg(test)]
mod tests {
    use super::*;

    fn base_scope() -> BTreeMap<String, ParScopeBinding> {
        let mut s = BTreeMap::new();
        let ins = |m: &mut BTreeMap<String, ParScopeBinding>, k: &str, ty, ep| {
            m.insert(
                k.into(),
                ParScopeBinding {
                    ty,
                    arena_epoch: ep,
                    negated_absence: false,
                    unconsumed_linear: false,
                },
            );
        };
        ins(&mut s, "arena", ParValType::Arena, None);
        ins(&mut s, "fuel", ParValType::Fuel, None);
        ins(&mut s, "src", ParValType::Slice, Some(0));
        ins(&mut s, "src_b", ParValType::Slice, Some(0));
        ins(&mut s, "dst", ParValType::Slice, Some(0));
        ins(&mut s, "init", ParValType::U64, None);
        s
    }

    fn mk_fn(name: &str, binary: bool, body: Vec<KernelIrStmt>) -> KernelFnDef {
        KernelFnDef {
            name: name.into(),
            decl_line: 1,
            effective_ring: 0,
            has_in_param: true,
            has_in2_param: binary,
            has_mut_param: false,
            has_out_param: true,
            has_arena_cap: false,
            has_fuel_cap: true,
            has_via_cap: false,
            no_trap: true,
            associative: binary,
            identity: if binary { Some(0) } else { None },
            body,
        }
    }

    #[test]
    fn test_fuel_bound_loop_free_nested_branch_and_diamond_dag() {
        let mut fns = BTreeMap::new();
        // Loop-free unary -> W_k = 1
        fns.insert(
            "inc".into(),
            mk_fn("inc", false, vec![KernelIrStmt::PureScalarOp]),
        );
        // Single loop of 4 -> W_k = 1 + 4 = 5
        fns.insert(
            "mix4".into(),
            mk_fn(
                "mix4",
                false,
                vec![KernelIrStmt::Looping {
                    line: 2,
                    const_count: Some(4),
                    body: vec![KernelIrStmt::PureScalarOp],
                }],
            ),
        );
        // Nested 4x3 loop -> 4 * (1 + 3) = 16 -> W_k = 17
        fns.insert(
            "nested".into(),
            mk_fn(
                "nested",
                false,
                vec![KernelIrStmt::Looping {
                    line: 2,
                    const_count: Some(4),
                    body: vec![KernelIrStmt::Looping {
                        line: 3,
                        const_count: Some(3),
                        body: vec![KernelIrStmt::PureScalarOp],
                    }],
                }],
            ),
        );
        // Diamond DAG: h=2, g=2*h=4, f_diamond=max(2*g, h)=8 -> W_k = 9
        fns.insert(
            "h".into(),
            mk_fn(
                "h",
                false,
                vec![KernelIrStmt::Looping {
                    line: 2,
                    const_count: Some(2),
                    body: vec![KernelIrStmt::PureScalarOp],
                }],
            ),
        );
        fns.insert(
            "g".into(),
            mk_fn(
                "g",
                true,
                vec![
                    KernelIrStmt::Call {
                        line: 3,
                        callee: "h".into(),
                    },
                    KernelIrStmt::Call {
                        line: 4,
                        callee: "h".into(),
                    },
                ],
            ),
        );
        fns.insert(
            "f_diamond".into(),
            mk_fn(
                "f_diamond",
                true,
                vec![KernelIrStmt::If {
                    then_body: vec![
                        KernelIrStmt::Call {
                            line: 5,
                            callee: "g".into(),
                        },
                        KernelIrStmt::Call {
                            line: 6,
                            callee: "g".into(),
                        },
                    ],
                    else_body: vec![KernelIrStmt::Call {
                        line: 7,
                        callee: "h".into(),
                    }],
                }],
            ),
        );

        let mut az = ParAnalyzer::new(&fns);
        let mut scope = base_scope();

        let mk_map = |k: &str| ParCallSite {
            line: 10,
            verb: "par-map-u32",
            op: ParOp::Map,
            width: LaneWidth::U32,
            kernel_name: k.into(),
            src_a: "src".into(),
            src_b: None,
            init_var: None,
            init_const: None,
            dst: Some("dst".into()),
            out_var: None,
            arena: "arena".into(),
            fuel: "fuel".into(),
        };

        assert_eq!(
            az.check_par_call(&mk_map("inc"), &mut scope, 0)
                .unwrap()
                .kernel_fuel_bound,
            1
        );
        assert_eq!(
            az.check_par_call(&mk_map("mix4"), &mut scope, 0)
                .unwrap()
                .kernel_fuel_bound,
            5
        );
        assert_eq!(
            az.check_par_call(&mk_map("nested"), &mut scope, 0)
                .unwrap()
                .kernel_fuel_bound,
            17
        );

        let scan_site = ParCallSite {
            line: 12,
            verb: "par-scan-u32",
            op: ParOp::Scan,
            width: LaneWidth::U32,
            kernel_name: "f_diamond".into(),
            src_a: "src".into(),
            src_b: None,
            init_var: Some("init".into()),
            init_const: Some(0),
            dst: Some("dst".into()),
            out_var: Some("total".into()),
            arena: "arena".into(),
            fuel: "fuel".into(),
        };
        let info = az.check_par_call(&scan_site, &mut scope, 0).unwrap();
        assert_eq!(info.kernel_fuel_bound, 9);
        assert_eq!(info.fuel_multiplier, 2);
        assert_eq!(static_dispatch_fuel_cost(10, &info), Some(180));
        assert_eq!(scope["total"].ty, ParValType::U64);
    }

    #[test]
    fn test_rejects_unroll_violations_rings_epochs_and_aliasing() {
        let mut fns = BTreeMap::new();
        fns.insert(
            "dyn_loop".into(),
            mk_fn(
                "dyn_loop",
                false,
                vec![KernelIrStmt::Looping {
                    line: 2,
                    const_count: None,
                    body: vec![],
                }],
            ),
        );
        fns.insert(
            "too_big_loop".into(),
            mk_fn(
                "too_big_loop",
                false,
                vec![KernelIrStmt::Looping {
                    line: 2,
                    const_count: Some(17),
                    body: vec![],
                }],
            ),
        );
        fns.insert(
            "blowup".into(),
            mk_fn(
                "blowup",
                false,
                vec![KernelIrStmt::Looping {
                    line: 2,
                    const_count: Some(16),
                    body: vec![KernelIrStmt::Looping {
                        line: 3,
                        const_count: Some(16),
                        body: vec![],
                    }],
                }],
            ),
        );
        fns.insert(
            "has_break".into(),
            mk_fn(
                "has_break",
                false,
                vec![KernelIrStmt::Looping {
                    line: 2,
                    const_count: Some(4),
                    body: vec![KernelIrStmt::Break { line: 3 }],
                }],
            ),
        );
        let mut ring1 = mk_fn("ring1", false, vec![]);
        ring1.effective_ring = 1;
        ring1.has_arena_cap = true;
        fns.insert("ring1".into(), ring1);
        fns.insert("bin_only".into(), mk_fn("bin_only", true, vec![]));

        let mut az = ParAnalyzer::new(&fns);
        let mut scope = base_scope();
        let mk_map = |k: &str| ParCallSite {
            line: 20,
            verb: "par-map-u32",
            op: ParOp::Map,
            width: LaneWidth::U32,
            kernel_name: k.into(),
            src_a: "src".into(),
            src_b: None,
            init_var: None,
            init_const: None,
            dst: Some("dst".into()),
            out_var: None,
            arena: "arena".into(),
            fuel: "fuel".into(),
        };

        assert!(matches!(
            az.check_par_call(&mk_map("dyn_loop"), &mut scope, 0),
            Err(ParCheckError::KernelLoopNotConstant { .. })
        ));
        assert!(matches!(
            az.check_par_call(&mk_map("too_big_loop"), &mut scope, 0),
            Err(ParCheckError::KernelLoopExceedsLimit { .. })
        ));
        assert!(matches!(
            az.check_par_call(&mk_map("blowup"), &mut scope, 0),
            Err(ParCheckError::KernelFuelBoundExceeded { bound: 273, .. })
        ));
        assert!(matches!(
            az.check_par_call(&mk_map("has_break"), &mut scope, 0),
            Err(ParCheckError::KernelBreakForbidden { .. })
        ));
        assert!(matches!(
            az.check_par_call(&mk_map("ring1"), &mut scope, 0),
            Err(ParCheckError::KernelNotRing0 { .. })
        ));
        assert!(matches!(
            az.check_par_call(&mk_map("bin_only"), &mut scope, 0),
            Err(ParCheckError::KernelArityMismatch { .. })
        ));

        // Stale `arena_epoch` rejected (`src` is epoch 0, current epoch is 1).
        fns.insert("ok".into(), mk_fn("ok", false, vec![]));
        let mut az2 = ParAnalyzer::new(&fns);
        assert!(matches!(
            az2.check_par_call(&mk_map("ok"), &mut scope, 1),
            Err(ParCheckError::UseAfterArenaWipe { .. })
        ));

        // `to total` aliasing `!dst` on `par-scan` rejected.
        let alias_scan = ParCallSite {
            line: 25,
            verb: "par-scan-u32",
            op: ParOp::Scan,
            width: LaneWidth::U32,
            kernel_name: "bin_only".into(),
            src_a: "src".into(),
            src_b: None,
            init_var: Some("init".into()),
            init_const: Some(0),
            dst: Some("dst".into()),
            out_var: Some("dst".into()),
            arena: "arena".into(),
            fuel: "fuel".into(),
        };
        assert!(matches!(
            az2.check_par_call(&alias_scan, &mut scope, 0),
            Err(ParCheckError::AliasedArgs { .. })
        ));
    }
}
