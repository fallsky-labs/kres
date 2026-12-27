#![forbid(unsafe_code)]

use std::fmt::Write as _;

use crate::ast::{BinOp, CompileError, ResourceClass, ValueType};
use crate::ir::{IrExpr, IrProgram, IrStmt};
use crate::runtime::STANDALONE_RUNTIME_RS;

fn ident_to_rust(name: &str) -> String {
    name.replace('-', "_")
}

fn expr_is_f64(expr: &IrExpr) -> bool {
    match expr {
        IrExpr::Float(_) => true,
        IrExpr::Var { ty, .. } => *ty == ValueType::F64,
        IrExpr::BinOp { ty, .. } => *ty == ValueType::F64,
        _ => false,
    }
}

fn format_expr(expr: &IrExpr, in_replay_closure: bool) -> Result<String, CompileError> {
    match expr {
        IrExpr::Int(n) => Ok(format!("{n}u64")),
        IrExpr::Float(bits) => Ok(format!("f64::from_bits(0x{bits:016x}u64)")),
        IrExpr::Str(bytes) => {
            let escaped: String = bytes
                .iter()
                .map(|b| match *b {
                    b'\\' => "\\\\".to_string(),
                    b'"' => "\\\"".to_string(),
                    b'\n' => "\\n".to_string(),
                    b'\r' => "\\r".to_string(),
                    b'\t' => "\\t".to_string(),
                    0x20..=0x7E => (*b as char).to_string(),
                    other => format!("\\x{other:02x}"),
                })
                .collect();
            Ok(format!("b\"{escaped}\".as_slice()"))
        }
        IrExpr::Var { name, .. } => Ok(ident_to_rust(name)),
        IrExpr::BinOp { op, lhs, rhs, .. } => {
            let l = format_expr(lhs, in_replay_closure)?;
            let r = format_expr(rhs, in_replay_closure)?;
            if expr_is_f64(lhs) {
                let s = match op {
                    BinOp::Add => format!("({{ let __v: f64 = ({l}) + ({r}); if !__v.is_finite() {{ return Err(RoutineError::MathOverflow); }} __v }})"),
                    BinOp::Sub => format!("({{ let __v: f64 = ({l}) - ({r}); if !__v.is_finite() {{ return Err(RoutineError::MathOverflow); }} __v }})"),
                    BinOp::Mul => format!("({{ let __v: f64 = ({l}) * ({r}); if !__v.is_finite() {{ return Err(RoutineError::MathOverflow); }} __v }})"),
                    BinOp::Div => format!("({{ let __v: f64 = ({l}) / ({r}); if !__v.is_finite() {{ return Err(RoutineError::MathOverflow); }} __v }})"),
                    BinOp::Eq => format!("u64::from(({l}) == ({r}))"),
                    BinOp::Ne => format!("u64::from(({l}) != ({r}))"),
                    BinOp::Lt => format!("u64::from(({l}) < ({r}))"),
                    BinOp::Le => format!("u64::from(({l}) <= ({r}))"),
                    BinOp::Gt => format!("u64::from(({l}) > ({r}))"),
                    BinOp::Ge => format!("u64::from(({l}) >= ({r}))"),
                    _ => unreachable!(),
                };
                return Ok(s);
            }
            let s = match op {
                BinOp::Add => format!("({l}).checked_add({r}).ok_or(RoutineError::MathOverflow)?"),
                BinOp::Sub => format!("({l}).checked_sub({r}).ok_or(RoutineError::MathOverflow)?"),
                BinOp::Mul => format!("({l}).checked_mul({r}).ok_or(RoutineError::MathOverflow)?"),
                BinOp::Div => format!("({l}).checked_div({r}).ok_or(RoutineError::DivisionByZero)?"),
                BinOp::Rem => format!("({l}).checked_rem({r}).ok_or(RoutineError::DivisionByZero)?"),
                BinOp::BitAnd => format!("({l} & {r})"),
                BinOp::BitOr => format!("({l} | {r})"),
                BinOp::BitXor => format!("({l} ^ {r})"),
                BinOp::Shl => format!(
                    "({l}).checked_shl(u32::try_from({r}).unwrap_or(64)).ok_or(RoutineError::MathOverflow)?"
                ),
                BinOp::Shr => format!(
                    "({l}).checked_shr(u32::try_from({r}).unwrap_or(64)).ok_or(RoutineError::MathOverflow)?"
                ),
                BinOp::Eq => format!("u64::from(({l}) == ({r}))"),
                BinOp::Ne => format!("u64::from(({l}) != ({r}))"),
                BinOp::Lt => format!("u64::from(({l}) < ({r}))"),
                BinOp::Le => format!("u64::from(({l}) <= ({r}))"),
                BinOp::Gt => format!("u64::from(({l}) > ({r}))"),
                BinOp::Ge => format!("u64::from(({l}) >= ({r}))"),
                BinOp::And => format!("u64::from((({l}) != 0) && (({r}) != 0))"),
                BinOp::Or => format!("u64::from((({l}) != 0) || (({r}) != 0))"),
            };
            if in_replay_closure && s.ends_with('?') {
                let inner = &s[..s.len() - 1];
                Ok(format!(
                    "match {inner} {{ Ok(v) => v, Err(e) => {{ __replay_err = Some(e); return; }} }}"
                ))
            } else {
                Ok(s)
            }
        }
        IrExpr::BuiltinDiff { lhs, rhs } => {
            let l = format_expr(lhs, in_replay_closure)?;
            let r = format_expr(rhs, in_replay_closure)?;
            Ok(format!(
                "({l}).checked_sub({r}).ok_or(RoutineError::MathOverflow)?"
            ))
        }
        IrExpr::UserCallExpr {
            verb,
            in_arg,
            in2_arg,
            mut_arg,
            via_cap,
            arena_cap,
            fuel_cap,
        } => {
            let mut args = Vec::new();
            if let Some(a) = in_arg {
                args.push(format_expr(a, in_replay_closure)?);
            }
            if let Some(a) = in2_arg {
                args.push(format_expr(a, in_replay_closure)?);
            }
            if let Some(m) = mut_arg {
                args.push(format!("&mut {}", ident_to_rust(m)));
            }
            if let Some(v) = via_cap {
                args.push(ident_to_rust(v));
            }
            if let Some(a) = arena_cap {
                args.push(ident_to_rust(a));
            }
            if let Some(f) = fuel_cap {
                args.push(ident_to_rust(f));
            }
            Ok(format!("{}({})?", ident_to_rust(verb), args.join(", ")))
        }
    }
}

fn emit_stmts(
    stmts: &[IrStmt],
    out: &mut String,
    indent: usize,
    in_replay_closure: bool,
) -> Result<(), CompileError> {
    let pad = " ".repeat(indent);

    for stmt in stmts {
        match stmt {
            IrStmt::Abort => {
                if in_replay_closure {
                    writeln!(out, "{pad}__replay_err = Some(RoutineError::Aborted);").unwrap();
                    writeln!(out, "{pad}return;").unwrap();
                } else {
                    writeln!(out, "{pad}return Err(RoutineError::Aborted);").unwrap();
                }
            }
            IrStmt::Break => {
                writeln!(out, "{pad}break;").unwrap();
            }
            IrStmt::If {
                cond,
                then_body,
                else_body,
            } => {
                let c = format_expr(cond, in_replay_closure)?;
                writeln!(out, "{pad}if ({c}) != 0 {{").unwrap();
                emit_stmts(then_body, out, indent + 4, in_replay_closure)?;
                if !else_body.is_empty() {
                    writeln!(out, "{pad}}} else {{").unwrap();
                    emit_stmts(else_body, out, indent + 4, in_replay_closure)?;
                }
                writeln!(out, "{pad}}}").unwrap();
            }
            IrStmt::IfNo {
                target,
                then_body,
                else_body,
            } => {
                let t = ident_to_rust(target);
                writeln!(out, "{pad}if {t}.is_none() {{").unwrap();
                emit_stmts(then_body, out, indent + 4, in_replay_closure)?;
                if !else_body.is_empty() {
                    writeln!(out, "{pad}}} else {{").unwrap();
                    emit_stmts(else_body, out, indent + 4, in_replay_closure)?;
                }
                writeln!(out, "{pad}}}").unwrap();
            }
            IrStmt::Match { subject, arms } => {
                let s = format_expr(subject, in_replay_closure)?;
                writeln!(out, "{pad}match {s} {{").unwrap();
                for (tag, body) in arms {
                    writeln!(out, "{pad}    {tag}u64 => {{").unwrap();
                    emit_stmts(body, out, indent + 8, in_replay_closure)?;
                    writeln!(out, "{pad}    }}").unwrap();
                }
                writeln!(out, "{pad}    _ => return Err(RoutineError::Aborted),").unwrap();
                writeln!(out, "{pad}}}").unwrap();
            }
            IrStmt::Assert { expr, .. } => {
                let e = format_expr(expr, in_replay_closure)?;
                if in_replay_closure {
                    writeln!(
                        out,
                        "{pad}if ({e}) == 0 {{ __replay_err = Some(RoutineError::Aborted); return; }}"
                    )
                    .unwrap();
                } else {
                    writeln!(out, "{pad}if ({e}) == 0 {{ return Err(RoutineError::Aborted); }}")
                        .unwrap();
                }
            }
            IrStmt::BootWal {
                fuel,
                key,
                storage,
                out: out_wal,
            } => {
                let k = format_expr(key, in_replay_closure)?;
                writeln!(
                    out,
                    "{pad}let (mut {}, _) = kres_wal::Wal::recover({}, {k}, {})?;",
                    ident_to_rust(out_wal),
                    ident_to_rust(storage),
                    ident_to_rust(fuel),
                )
                .unwrap();
                let _ = &k;
            }
            IrStmt::AddAppend {
                fuel,
                wal,
                payload,
                storage,
                out: out_seq,
            } => {
                let p = format_expr(payload, in_replay_closure)?;
                let lhs = match out_seq {
                    Some(d) => format!("let {} = ", ident_to_rust(d)),
                    None => "let _ = ".into(),
                };
                writeln!(
                    out,
                    "{pad}{lhs}{}.append({}, {p}, {})?;",
                    ident_to_rust(wal),
                    ident_to_rust(storage),
                    ident_to_rust(fuel),
                )
                .unwrap();
            }
            IrStmt::SealCommit {
                fuel,
                wal,
                storage,
                out: out_seq,
            } => {
                let lhs = match out_seq {
                    Some(d) => format!("let {} = ", ident_to_rust(d)),
                    None => "let _ = ".into(),
                };
                writeln!(
                    out,
                    "{pad}{lhs}{}.commit_sync({}, {})?;",
                    ident_to_rust(wal),
                    ident_to_rust(storage),
                    ident_to_rust(fuel),
                )
                .unwrap();
            }
            IrStmt::SealClose { target } => {
                writeln!(out, "{pad}core::mem::drop({});", ident_to_rust(target)).unwrap();
            }
            IrStmt::WipeSecret { target } => {
                let t = ident_to_rust(target);
                writeln!(out, "{pad}{t}.fill(0);").unwrap();
                writeln!(out, "{pad}core::mem::drop({t});").unwrap();
            }
            IrStmt::AllocBytes {
                arena,
                len,
                out: dst,
            } => {
                let l = format_expr(len, in_replay_closure)?;
                if in_replay_closure {
                    writeln!(
                        out,
                        "{pad}let {} = match {}.active_mut().alloc_bytes({l} as usize) {{ Ok(s) => s, Err(e) => {{ __replay_err = Some(e.into()); return; }} }};",
                        ident_to_rust(dst),
                        ident_to_rust(arena),
                    )
                    .unwrap();
                } else {
                    writeln!(
                        out,
                        "{pad}let {} = {}.active_mut().alloc_bytes({l} as usize)?;",
                        ident_to_rust(dst),
                        ident_to_rust(arena),
                    )
                    .unwrap();
                }
            }
            IrStmt::SwapArena { arena } => {
                writeln!(out, "{pad}{}.swap_for_flush()?;", ident_to_rust(arena)).unwrap();
            }
            IrStmt::WipeStandby { arena } => {
                writeln!(
                    out,
                    "{pad}{}.complete_standby_flush(true);",
                    ident_to_rust(arena)
                )
                .unwrap();
            }
            IrStmt::AllocSlot {
                pool,
                item,
                out: dst,
            } => {
                writeln!(
                    out,
                    "{pad}let {} = {}.alloc({}).map_err(|_| RoutineError::PoolFull)?;",
                    ident_to_rust(dst),
                    ident_to_rust(pool),
                    ident_to_rust(item),
                )
                .unwrap();
            }
            IrStmt::FreeSlot {
                pool,
                handle,
                out: dst,
            } => {
                writeln!(
                    out,
                    "{pad}let {} = {}.free({});",
                    ident_to_rust(dst),
                    ident_to_rust(pool),
                    ident_to_rust(handle),
                )
                .unwrap();
            }
            IrStmt::StepCtrl {
                ctrl,
                telemetry,
                out: dst,
            } => {
                let t = format_expr(telemetry, in_replay_closure)?;
                let lhs = match dst {
                    Some(d) => format!("let {} = ", ident_to_rust(d)),
                    None => "let _ = ".into(),
                };
                writeln!(out, "{pad}{lhs}{}.step({t}, true);", ident_to_rust(ctrl)).unwrap();
            }
            IrStmt::SendSignal { peer, frame, net } => {
                let f = format_expr(frame, in_replay_closure)?;
                if in_replay_closure {
                    writeln!(
                        out,
                        "{pad}if let Err(e) = {}.send({}, {f}) {{ __replay_err = Some(e.into()); return; }}",
                        ident_to_rust(net),
                        ident_to_rust(peer),
                    )
                    .unwrap();
                } else {
                    writeln!(
                        out,
                        "{pad}{}.send({}, {f})?;",
                        ident_to_rust(net),
                        ident_to_rust(peer),
                    )
                    .unwrap();
                }
            }
            IrStmt::OutLog { val, logger } => {
                let v = format_expr(val, in_replay_closure)?;
                writeln!(
                    out,
                    "{pad}{}.log(&format!(\"{{:?}}\", &({v})));",
                    ident_to_rust(logger)
                )
                .unwrap();
            }
            IrStmt::Replaying {
                fuel,
                wal,
                storage,
                rec,
                body,
            } => {
                writeln!(out, "{pad}let mut __replay_err: Option<RoutineError> = None;").unwrap();
                writeln!(
                    out,
                    "{pad}{}.replay({}, {}, |_seq, _epoch, {}| {{",
                    ident_to_rust(wal),
                    ident_to_rust(storage),
                    ident_to_rust(fuel),
                    ident_to_rust(rec),
                )
                .unwrap();
                writeln!(out, "{pad}    if __replay_err.is_some() {{ return; }}").unwrap();
                emit_stmts(body, out, indent + 4, true)?;
                writeln!(out, "{pad}}})?;").unwrap();
                writeln!(
                    out,
                    "{pad}if let Some(err) = __replay_err {{ return Err(err); }}"
                )
                .unwrap();
            }
            IrStmt::SetVal { val, out: dst, is_new } => {
                let v = format_expr(val, in_replay_closure)?;
                let d = ident_to_rust(dst);
                if *is_new {
                    writeln!(out, "{pad}let mut {d}: u64 = {v};").unwrap();
                } else {
                    writeln!(out, "{pad}{d} = {v};").unwrap();
                }
            }
            IrStmt::SetF64 { val, out: dst, is_new } => {
                let v = format_expr(val, in_replay_closure)?;
                let d = ident_to_rust(dst);
                if *is_new {
                    writeln!(out, "{pad}let mut {d}: f64 = {v};").unwrap();
                } else {
                    writeln!(out, "{pad}{d} = {v};").unwrap();
                }
                writeln!(
                    out,
                    "{pad}if !{d}.is_finite() {{ return Err(RoutineError::MathOverflow); }}"
                )
                .unwrap();
            }
            IrStmt::AssignF64BinOp { op, target, rhs } => {
                let t = ident_to_rust(target);
                let r = format_expr(rhs, in_replay_closure)?;
                let sym = match op {
                    BinOp::Add => "+",
                    BinOp::Sub => "-",
                    BinOp::Mul => "*",
                    BinOp::Div => "/",
                    _ => unreachable!(),
                };
                writeln!(out, "{pad}{t} = {t} {sym} ({r});").unwrap();
                writeln!(
                    out,
                    "{pad}if !{t}.is_finite() {{ return Err(RoutineError::MathOverflow); }}"
                )
                .unwrap();
            }
            IrStmt::SqrtF64 { src, out: dst } => {
                let s = format_expr(src, in_replay_closure)?;
                let d = ident_to_rust(dst);
                writeln!(out, "{pad}let mut {d}: f64 = ({s}).sqrt();").unwrap();
                writeln!(
                    out,
                    "{pad}if !{d}.is_finite() {{ return Err(RoutineError::MathOverflow); }}"
                )
                .unwrap();
            }
            IrStmt::NegF64 { target } => {
                let t = ident_to_rust(target);
                writeln!(out, "{pad}{t} = -{t};").unwrap();
                writeln!(
                    out,
                    "{pad}if !{t}.is_finite() {{ return Err(RoutineError::MathOverflow); }}"
                )
                .unwrap();
            }
            IrStmt::U64ToF64 { src, out: dst } => {
                let s = format_expr(src, in_replay_closure)?;
                let d = ident_to_rust(dst);
                writeln!(out, "{pad}let mut {d}: f64 = ({s}) as f64;").unwrap();
            }
            IrStmt::F64ToU64 { src, out: dst } => {
                let s = format_expr(src, in_replay_closure)?;
                let d = ident_to_rust(dst);
                writeln!(out, "{pad}let __fv: f64 = {s};").unwrap();
                writeln!(
                    out,
                    "{pad}if !__fv.is_finite() || __fv < 0.0 || __fv >= 18446744073709551616.0 {{ return Err(RoutineError::MathOverflow); }}"
                )
                .unwrap();
                writeln!(out, "{pad}let mut {d}: u64 = __fv as u64;").unwrap();
            }
            IrStmt::OutF64 { val, .. } => {
                let v = format_expr(val, in_replay_closure)?;
                writeln!(out, "{pad}println!(\"{{:.6}}\", {v});").unwrap();
            }
            IrStmt::SetSome { val, out: dst, is_new } => {
                let v = format_expr(val, in_replay_closure)?;
                let d = ident_to_rust(dst);
                if *is_new {
                    writeln!(out, "{pad}let mut {d}: Option<u64> = Some({v});").unwrap();
                } else {
                    writeln!(out, "{pad}{d} = Some({v});").unwrap();
                }
            }
            IrStmt::SetNone { out: dst, is_new } => {
                let d = ident_to_rust(dst);
                if *is_new {
                    writeln!(out, "{pad}let mut {d}: Option<u64> = None;").unwrap();
                } else {
                    writeln!(out, "{pad}{d} = None;").unwrap();
                }
            }
            IrStmt::AssignBinOp { op, target, rhs } => {
                let t = ident_to_rust(target);
                let r = format_expr(rhs, in_replay_closure)?;
                let method = match op {
                    BinOp::Add => "checked_add",
                    BinOp::Sub => "checked_sub",
                    BinOp::Mul => "checked_mul",
                    BinOp::Div => "checked_div",
                    _ => unreachable!(),
                };
                let err = if matches!(op, BinOp::Div) {
                    "RoutineError::DivisionByZero"
                } else {
                    "RoutineError::MathOverflow"
                };
                writeln!(out, "{pad}{t} = {t}.{method}({r}).ok_or({err})?;").unwrap();
            }
            IrStmt::RolU32 { target, shift } => {
                let t = ident_to_rust(target);
                let s = format_expr(shift, in_replay_closure)?;
                writeln!(out, "{pad}{t} = ({t} as u32).rotate_left(({s}) as u32) as u64;").unwrap();
            }
            IrStmt::AddU32 { target, rhs } => {
                let t = ident_to_rust(target);
                let r = format_expr(rhs, in_replay_closure)?;
                writeln!(out, "{pad}{t} = ({t} as u32).wrapping_add(({r}) as u32) as u64;").unwrap();
            }
            IrStmt::Diff {
                lhs,
                rhs,
                out: dst,
                is_new,
            } => {
                let l = format_expr(lhs, in_replay_closure)?;
                let r = format_expr(rhs, in_replay_closure)?;
                let d = ident_to_rust(dst);
                let expr = format!("({l}).checked_sub({r}).ok_or(RoutineError::MathOverflow)?");
                if *is_new {
                    writeln!(out, "{pad}let mut {d}: u64 = {expr};").unwrap();
                } else {
                    writeln!(out, "{pad}{d} = {expr};").unwrap();
                }
            }
            IrStmt::UserCall {
                verb,
                in_arg,
                in2_arg,
                mut_arg,
                out_arg,
                via_cap,
                arena_cap,
                fuel_cap,
            } => {
                let mut args = Vec::new();
                if let Some(a) = in_arg {
                    args.push(format_expr(a, in_replay_closure)?);
                }
                if let Some(a) = in2_arg {
                    args.push(format_expr(a, in_replay_closure)?);
                }
                if let Some(m) = mut_arg {
                    args.push(format!("&mut {}", ident_to_rust(m)));
                }
                if let Some(v) = via_cap {
                    args.push(ident_to_rust(v));
                }
                if let Some(a) = arena_cap {
                    args.push(ident_to_rust(a));
                }
                if let Some(f) = fuel_cap {
                    args.push(ident_to_rust(f));
                }
                let call = format!("{}({})?", ident_to_rust(verb), args.join(", "));
                match out_arg {
                    Some(d) => writeln!(out, "{pad}let {} = {call};", ident_to_rust(d)).unwrap(),
                    None => writeln!(out, "{pad}{call};").unwrap(),
                }
            }
            other => {
                return Err(CompileError::UnsupportedInBackend {
                    line: 0,
                    backend: "emit-rust",
                    feature: format!("{other:?}"),
                });
            }
        }
    }

    Ok(())
}

pub fn emit_rust(fn_name: &str, prog: &IrProgram) -> Result<String, CompileError> {
    let mut out = String::new();

    for f in &prog.fns {
        let mut params = Vec::new();
        let mut generics = Vec::new();
        if let Some((n, _)) = &f.params.in_param {
            params.push(format!("{}: u64", ident_to_rust(n)));
        }
        if let Some((n, _)) = &f.params.in2_param {
            params.push(format!("{}: u64", ident_to_rust(n)));
        }
        if let Some((n, _)) = &f.params.mut_param {
            params.push(format!("{}: &mut u64", ident_to_rust(n)));
        }
        if let Some((n, ty, _)) = &f.params.via_cap {
            if *ty == ValueType::Logger {
                generics.push("L: Logger");
                params.push(format!("{}: &mut L", ident_to_rust(n)));
            }
        }
        let gen = if generics.is_empty() {
            String::new()
        } else {
            format!("<{}>", generics.join(", "))
        };
        let ret = if f.params.out_param.is_some() {
            "Result<u64, RoutineError>"
        } else {
            "Result<(), RoutineError>"
        };
        writeln!(out, "pub fn {}{gen}({}) -> {ret} {{", ident_to_rust(&f.name), params.join(", ")).unwrap();
        if let Some((n, _)) = &f.params.out_param {
            writeln!(out, "    let mut {}: u64 = 0;", ident_to_rust(n)).unwrap();
        }
        emit_stmts(&f.body, &mut out, 4, false)?;
        if let Some((n, _)) = &f.params.out_param {
            writeln!(out, "    Ok({})", ident_to_rust(n)).unwrap();
        } else {
            writeln!(out, "    Ok(())").unwrap();
        }
        writeln!(out, "}}\n").unwrap();
    }

    let uses_storage = prog.decls.iter().any(|d| d.ty == ValueType::BlockStore);
    let uses_net = prog.decls.iter().any(|d| d.ty == ValueType::Transport);
    let uses_log = prog.decls.iter().any(|d| d.ty == ValueType::Logger);

    let mut generics = Vec::new();
    if uses_storage {
        generics.push("S: kres_env::BlockStore");
    }
    if uses_net {
        generics.push("T: kres_env::Transport");
    }
    if uses_log {
        generics.push("L: Logger");
    }
    let gen_clause = if generics.is_empty() {
        String::new()
    } else {
        format!("<{}>", generics.join(", "))
    };

    writeln!(out, "pub fn {fn_name}{gen_clause}(").unwrap();
    for decl in &prog.decls {
        let mut_kw = if matches!(decl.class, ResourceClass::Live) && decl.ty == ValueType::Key16 {
            "mut "
        } else {
            ""
        };
        writeln!(
            out,
            "    {mut_kw}{}: {},",
            ident_to_rust(&decl.name),
            decl.ty.rust_param_type(decl.class)
        )
        .unwrap();
    }
    writeln!(out, ") -> Result<(), RoutineError> {{").unwrap();

    emit_stmts(&prog.stmts, &mut out, 4, false)?;

    writeln!(out, "    Ok(())").unwrap();
    writeln!(out, "}}").unwrap();
    Ok(out)
}

/// Emits a self-contained Rust source file including the shared `RoutineError` and `Logger` runtime.
pub fn emit_rust_with_runtime(fn_name: &str, prog: &IrProgram) -> Result<String, CompileError> {
    let body = emit_rust(fn_name, prog)?;
    Ok(format!("{STANDALONE_RUNTIME_RS}\n{body}"))
}
