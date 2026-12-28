#![forbid(unsafe_code)]

use std::collections::BTreeSet;

use crate::ast::{
    BinOp, Case, CaseSlots, CompileError, Decl, EnumDef, EnumVariant, Expr, FieldType,
    FnContracts, FnDef, FnParams, MatchArm, Program, ResourceClass, RoleArg, Stmt, StructDef,
    StructField, TestDef, UseDecl, ValueType,
};
use crate::lexer::{tokenize, Token, TokenKind};
use crate::par_ir::{LaneWidth, ParOp};

/// Fixed symbol table of all built-in verbs.
/// Morphological `-` and `-ing` verb guessing is completely gone.
pub const BUILTIN_VERBS: &[&str] = &[
    // Rust / Kres runtime verbs
    "boot-wal",
    "add-append",
    "seal-commit",
    "seal-close",
    "wipe-secret",
    "alloc-bytes",
    "swap-arena",
    "wipe-standby",
    "alloc-slot",
    "free-slot",
    "step-ctrl",
    "send-signal",
    "out-log",
    "replaying",
    // Shared arithmetic, option, state, memory, I/O, and control verbs
    "set-fuel",
    "fuel-left",
    "set-val",
    "set-some",
    "set-none",
    "add-val",
    "sub-val",
    "mul-val",
    "div-val",
    "rol-u32",
    "add-u32",
    "diff",
    "xor-state",
    "cuo-flip",
    "zong-swap",
    "kingwen-step",
    "alloc-slab",
    "try-alloc-slab",
    "alloc-struct",
    "get-field",
    "set-field",
    "arena-used",
    "wipe-arena",
    "load-u8",
    "store-u8",
    "load-u32",
    "store-u32",
    "load-u64",
    "store-u64",
    "mem-copy",
    "str-copy",
    "arg-count",
    "arg-len",
    "arg-copy",
    "env-copy",
    "open-read",
    "open-create",
    "try-open-read",
    "try-open-create",
    "unwrap-fd",
    "read-fd",
    "write-fd",
    "chmod-fd",
    "close-fd",
    "memfd-create",
    "ftruncate-fd",
    "mmap-fd",
    "munmap-mem",
    "fb-store-u32",
    "sock-pair",
    "sock-tcp",
    "sock-listen-tcp",
    "sock-listen-unix",
    "sock-unix-connect",
    "try-sock-accept",
    "unwrap-sock",
    "sock-send",
    "sock-send-fd",
    "sock-recv",
    "close-sock",
    "clock-ns",
    "slice-new",
    "slice-len",
    "slice-get-u8",
    "slice-get-u32",
    "slice-get-u64",
    "slice-set-u8",
    "slice-set-u32",
    "slice-set-u64",
    "rand-bytes",
    "epoll-create",
    "epoll-add",
    "epoll-wait",
    "close-epoll",
    "try-ffi-open",
    "unwrap-lib",
    "ffi-sym",
    "ffi-close",
    "ffi-call",
    "wipe-live",
    "out-write",
    "out-num",
    "set-f64",
    "add-f64",
    "sub-f64",
    "mul-f64",
    "div-f64",
    "sqrt-f64",
    "neg-f64",
    "u64-to-f64",
    "f64-to-u64",
    "load-f64",
    "store-f64",
    "out-f64",
    "seal-exit",
    "looping",
    // Parallel data-plane verbs (ring 1+ dispatch of ring 0 scalar kernels)
    "par-map-u32",
    "par-map-u64",
    "par-zip-u32",
    "par-zip-u64",
    "par-fold-u32",
    "par-fold-u64",
    "par-scan-u32",
    "par-scan-u64",
];

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum RoleRule {
    Banned,
    Optional,
    Required,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct ParVerbSpec {
    pub name: &'static str,
    pub op: ParOp,
    pub width: LaneWidth,
    pub min_ring: u8,
    pub nom_fuel: RoleRule,    // bare <fuel>
    pub acc_dst: RoleRule,     // !<slice>
    pub gen_of: RoleRule,      // of <fn_ident>
    pub abl_from: RoleRule,    // from <slice>
    pub abl_against: RoleRule, // against <slice_b | init>
    pub dat_to: RoleRule,      // to <acc | total>
    pub loc_in: RoleRule,      // in <arena>
    pub inst_via: RoleRule,    // via <cap>
    pub voc_at: RoleRule,      // @<peer>
}

pub const PAR_BUILTIN_VERBS: &[ParVerbSpec] = &[
    ParVerbSpec {
        name: "par-map-u32",
        op: ParOp::Map,
        width: LaneWidth::U32,
        min_ring: 1,
        nom_fuel: RoleRule::Required,
        acc_dst: RoleRule::Required,
        gen_of: RoleRule::Required,
        abl_from: RoleRule::Required,
        abl_against: RoleRule::Banned,
        dat_to: RoleRule::Banned,
        loc_in: RoleRule::Required,
        inst_via: RoleRule::Banned,
        voc_at: RoleRule::Banned,
    },
    ParVerbSpec {
        name: "par-map-u64",
        op: ParOp::Map,
        width: LaneWidth::U64,
        min_ring: 1,
        nom_fuel: RoleRule::Required,
        acc_dst: RoleRule::Required,
        gen_of: RoleRule::Required,
        abl_from: RoleRule::Required,
        abl_against: RoleRule::Banned,
        dat_to: RoleRule::Banned,
        loc_in: RoleRule::Required,
        inst_via: RoleRule::Banned,
        voc_at: RoleRule::Banned,
    },
    ParVerbSpec {
        name: "par-zip-u32",
        op: ParOp::Zip,
        width: LaneWidth::U32,
        min_ring: 1,
        nom_fuel: RoleRule::Required,
        acc_dst: RoleRule::Required,
        gen_of: RoleRule::Required,
        abl_from: RoleRule::Required,
        abl_against: RoleRule::Required,
        dat_to: RoleRule::Banned,
        loc_in: RoleRule::Required,
        inst_via: RoleRule::Banned,
        voc_at: RoleRule::Banned,
    },
    ParVerbSpec {
        name: "par-zip-u64",
        op: ParOp::Zip,
        width: LaneWidth::U64,
        min_ring: 1,
        nom_fuel: RoleRule::Required,
        acc_dst: RoleRule::Required,
        gen_of: RoleRule::Required,
        abl_from: RoleRule::Required,
        abl_against: RoleRule::Required,
        dat_to: RoleRule::Banned,
        loc_in: RoleRule::Required,
        inst_via: RoleRule::Banned,
        voc_at: RoleRule::Banned,
    },
    ParVerbSpec {
        name: "par-fold-u32",
        op: ParOp::Fold,
        width: LaneWidth::U32,
        min_ring: 1,
        nom_fuel: RoleRule::Required,
        acc_dst: RoleRule::Banned,
        gen_of: RoleRule::Required,
        abl_from: RoleRule::Required,
        abl_against: RoleRule::Required,
        dat_to: RoleRule::Required,
        loc_in: RoleRule::Required,
        inst_via: RoleRule::Banned,
        voc_at: RoleRule::Banned,
    },
    ParVerbSpec {
        name: "par-fold-u64",
        op: ParOp::Fold,
        width: LaneWidth::U64,
        min_ring: 1,
        nom_fuel: RoleRule::Required,
        acc_dst: RoleRule::Banned,
        gen_of: RoleRule::Required,
        abl_from: RoleRule::Required,
        abl_against: RoleRule::Required,
        dat_to: RoleRule::Required,
        loc_in: RoleRule::Required,
        inst_via: RoleRule::Banned,
        voc_at: RoleRule::Banned,
    },
    ParVerbSpec {
        name: "par-scan-u32",
        op: ParOp::Scan,
        width: LaneWidth::U32,
        min_ring: 1,
        nom_fuel: RoleRule::Required,
        acc_dst: RoleRule::Required,
        gen_of: RoleRule::Required,
        abl_from: RoleRule::Required,
        abl_against: RoleRule::Required,
        dat_to: RoleRule::Optional,
        loc_in: RoleRule::Required,
        inst_via: RoleRule::Banned,
        voc_at: RoleRule::Banned,
    },
    ParVerbSpec {
        name: "par-scan-u64",
        op: ParOp::Scan,
        width: LaneWidth::U64,
        min_ring: 1,
        nom_fuel: RoleRule::Required,
        acc_dst: RoleRule::Required,
        gen_of: RoleRule::Required,
        abl_from: RoleRule::Required,
        abl_against: RoleRule::Required,
        dat_to: RoleRule::Optional,
        loc_in: RoleRule::Required,
        inst_via: RoleRule::Banned,
        voc_at: RoleRule::Banned,
    },
];

pub fn lookup_par_verb(name: &str) -> Option<&'static ParVerbSpec> {
    PAR_BUILTIN_VERBS.iter().find(|v| v.name == name)
}

fn build_verb_table(tokens: &[Token]) -> BTreeSet<String> {
    let mut table: BTreeSet<String> = BUILTIN_VERBS.iter().map(|s| (*s).to_string()).collect();
    // Pre-scan all `def-fn <name>` declarations so user verbs are known unambiguously
    // anywhere in the file (including forward calls) without morphological guessing.
    let mut i = 0usize;
    while i + 1 < tokens.len() {
        if let TokenKind::Ident(w) = &tokens[i].kind {
            if w == "def-fn" {
                if let TokenKind::Ident(name) = &tokens[i + 1].kind {
                    table.insert(name.clone());
                }
            }
        }
        i += 1;
    }
    table
}

pub fn parse_program(src: &str) -> Result<Program, CompileError> {
    parse_program_with_extra_verbs(src, &BTreeSet::new())
}

pub fn parse_program_with_extra_verbs(
    src: &str,
    extra_verbs: &BTreeSet<String>,
) -> Result<Program, CompileError> {
    let tokens = tokenize(src)?;
    let mut verbs = build_verb_table(&tokens);
    verbs.extend(extra_verbs.iter().cloned());
    let mut parser = Parser {
        tokens,
        pos: 0,
        verbs,
    };
    parser.parse_program()
}

/// Lightweight token scan extracting only top-level `use` declarations so callers
/// can resolve imported verb names before full statement parsing.
pub fn scan_uses(src: &str) -> Result<Vec<UseDecl>, CompileError> {
    let tokens = tokenize(src)?;
    let mut uses = Vec::new();
    let mut i = 0usize;
    while i < tokens.len() {
        if let TokenKind::Ident(w) = &tokens[i].kind {
            if w == "use" {
                let line = tokens[i].line;
                if let Some(tok) = tokens.get(i + 1) {
                    match &tok.kind {
                        TokenKind::Str(bytes) => {
                            let path = String::from_utf8(bytes.clone()).map_err(|_| {
                                CompileError::Parse {
                                    line: tok.line,
                                    msg: "import path must be valid UTF-8".into(),
                                }
                            })?;
                            uses.push(UseDecl {
                                line,
                                path,
                                is_std: false,
                                is_pkg: false,
                            });
                            i += 2;
                            continue;
                        }
                        TokenKind::Ident(root) => {
                            let is_std = root == "std";
                            let mut j = i + 2;
                            let mut parts = Vec::new();
                            while matches!(
                                tokens.get(j).map(|t| &t.kind),
                                Some(TokenKind::Dot)
                            ) {
                                if let Some(Token {
                                    kind: TokenKind::Ident(seg),
                                    ..
                                }) = tokens.get(j + 1)
                                {
                                    parts.push(seg.clone());
                                    j += 2;
                                } else {
                                    break;
                                }
                            }
                            if !parts.is_empty() {
                                let path = if is_std {
                                    parts.join(".")
                                } else {
                                    format!("{root}.{}", parts.join("."))
                                };
                                uses.push(UseDecl {
                                    line,
                                    path,
                                    is_std,
                                    is_pkg: !is_std,
                                });
                                i = j;
                                continue;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        i += 1;
    }
    Ok(uses)
}

struct Parser {
    tokens: Vec<Token>,
    pos: usize,
    verbs: BTreeSet<String>,
}

impl Parser {
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    fn peek_at(&self, offset: usize) -> Option<&Token> {
        self.tokens.get(self.pos + offset)
    }

    fn bump(&mut self) -> Option<Token> {
        if self.pos < self.tokens.len() {
            let t = self.tokens[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn skip_newlines(&mut self) {
        while matches!(self.peek(), Some(Token { kind: TokenKind::Newline, .. })) {
            self.pos += 1;
        }
    }

    fn expect_ident(&mut self, fallback: usize) -> Result<(String, usize), CompileError> {
        match self.bump() {
            Some(Token { kind: TokenKind::Ident(s), line }) => Ok((s, line)),
            Some(tok) => Err(CompileError::Parse {
                line: tok.line,
                msg: format!("expected identifier, got {:?}", tok.kind),
            }),
            None => Err(CompileError::Parse {
                line: fallback,
                msg: "unexpected EOF; expected identifier".into(),
            }),
        }
    }

    fn expect_colon(&mut self, fallback: usize) -> Result<(), CompileError> {
        match self.bump() {
            Some(Token { kind: TokenKind::Colon, .. }) => Ok(()),
            Some(tok) => Err(CompileError::Parse {
                line: tok.line,
                msg: format!("expected `:`, got {:?}", tok.kind),
            }),
            None => Err(CompileError::Parse {
                line: fallback,
                msg: "unexpected EOF; expected `:`".into(),
            }),
        }
    }

    fn parse_program(&mut self) -> Result<Program, CompileError> {
        let mut arena_size = None;
        let mut uses = Vec::new();
        let mut structs = Vec::new();
        let mut enums = Vec::new();
        let mut decls = Vec::new();
        let mut fns = Vec::new();
        let mut tests = Vec::new();
        let mut stmts = Vec::new();

        loop {
            self.skip_newlines();
            let Some(tok) = self.peek() else { break };

            if let TokenKind::Ident(w) = &tok.kind {
                if w == "arena"
                    && matches!(self.peek_at(1).map(|t| &t.kind), Some(TokenKind::Int(_)))
                {
                    let size = self.parse_arena_decl()?;
                    if arena_size.is_some() {
                        return Err(CompileError::Parse {
                            line: self.peek().map(|t| t.line).unwrap_or(0),
                            msg: "duplicate `arena` declaration".into(),
                        });
                    }
                    arena_size = Some(size);
                    continue;
                }
                if w == "use" {
                    uses.push(self.parse_use_decl()?);
                    continue;
                }
                if w == "struct" {
                    structs.push(self.parse_struct_def()?);
                    continue;
                }
                if w == "enum" {
                    enums.push(self.parse_enum_def()?);
                    continue;
                }
                if w == "def-fn" {
                    fns.push(self.parse_fn_def()?);
                    continue;
                }
                if w == "test" {
                    tests.push(self.parse_test_def()?);
                    continue;
                }
                if let Some(class) = match w.as_str() {
                    "cap" => Some(ResourceClass::Cap),
                    "live" => Some(ResourceClass::Live),
                    "raw" => Some(ResourceClass::Raw),
                    "pack" => Some(ResourceClass::Pack),
                    _ => None,
                } {
                    decls.push(self.parse_decl(class)?);
                    continue;
                }
            }

            stmts.push(self.parse_stmt()?);
        }

        Ok(Program {
            arena_size,
            uses,
            structs,
            enums,
            decls,
            fns,
            tests,
            stmts,
        })
    }

    fn parse_arena_decl(&mut self) -> Result<u64, CompileError> {
        let kw = self.bump().expect("arena keyword");
        let n = match self.bump() {
            Some(Token { kind: TokenKind::Int(v), .. }) => v,
            Some(tok) => {
                return Err(CompileError::Parse {
                    line: tok.line,
                    msg: format!("expected integer size after `arena`, got {:?}", tok.kind),
                });
            }
            None => {
                return Err(CompileError::Parse {
                    line: kw.line,
                    msg: "unexpected EOF after `arena`".into(),
                });
            }
        };
        let (unit, uline) = self.expect_ident(kw.line)?;
        let mult: u64 = match unit.as_str() {
            "K" | "k" => 1024,
            "M" | "m" => 1024 * 1024,
            other => {
                return Err(CompileError::Parse {
                    line: uline,
                    msg: format!("expected arena unit `K` or `M`, got `{other}`"),
                });
            }
        };
        let size = n.checked_mul(mult).ok_or_else(|| CompileError::Parse {
            line: kw.line,
            msg: "arena size overflows u64".into(),
        })?;
        crate::emit_x64::validate_arena_size(size).map_err(|msg| CompileError::Parse {
            line: kw.line,
            msg,
        })?;
        Ok(size)
    }

    fn parse_use_decl(&mut self) -> Result<UseDecl, CompileError> {
        let kw = self.bump().expect("use keyword");
        match self.bump() {
            Some(Token { kind: TokenKind::Str(bytes), line }) => {
                let path = String::from_utf8(bytes).map_err(|_| CompileError::Parse {
                    line,
                    msg: "import path must be valid UTF-8".into(),
                })?;
                Ok(UseDecl {
                    line: kw.line,
                    path,
                    is_std: false,
                    is_pkg: false,
                })
            }
            Some(Token { kind: TokenKind::Ident(root), line }) => {
                if !matches!(self.peek(), Some(Token { kind: TokenKind::Dot, .. })) {
                    return Err(CompileError::Parse {
                        line,
                        msg: format!("expected `.<module>` after `use {root}`"),
                    });
                }
                let mut parts = Vec::new();
                while matches!(self.peek(), Some(Token { kind: TokenKind::Dot, .. })) {
                    self.bump();
                    let (seg, _) = self.expect_ident(line)?;
                    parts.push(seg);
                }
                let is_std = root == "std";
                let path = if is_std {
                    parts.join(".")
                } else {
                    format!("{root}.{}", parts.join("."))
                };
                Ok(UseDecl {
                    line: kw.line,
                    path,
                    is_std,
                    is_pkg: !is_std,
                })
            }
            Some(tok) => Err(CompileError::Parse {
                line: tok.line,
                msg: format!("expected string path or `std.<module>` after `use`, got {:?}", tok.kind),
            }),
            None => Err(CompileError::Parse {
                line: kw.line,
                msg: "unexpected EOF after `use`".into(),
            }),
        }
    }

    fn parse_enum_def(&mut self) -> Result<EnumDef, CompileError> {
        let kw = self.bump().expect("enum keyword");
        let (name, _) = self.expect_ident(kw.line)?;
        self.skip_newlines();
        let open = self.bump().ok_or_else(|| CompileError::Parse {
            line: kw.line,
            msg: format!("expected `{{` after `enum {name}`"),
        })?;
        if open.kind != TokenKind::LBrace {
            return Err(CompileError::Parse {
                line: open.line,
                msg: format!("expected `{{`, got {:?}", open.kind),
            });
        }

        let mut variants = Vec::new();
        let mut seen = BTreeSet::new();
        let mut next_tag = 0u64;

        loop {
            self.skip_newlines();
            match self.peek() {
                Some(Token { kind: TokenKind::RBrace, .. }) => {
                    self.bump();
                    break;
                }
                None => {
                    return Err(CompileError::Parse {
                        line: open.line,
                        msg: format!("unclosed `{{` in `enum {name}`"),
                    });
                }
                _ => {
                    let (vname, vline) = self.expect_ident(open.line)?;
                    if !seen.insert(vname.clone()) {
                        return Err(CompileError::DuplicateVariant {
                            line: vline,
                            enum_name: name,
                            variant: vname,
                        });
                    }
                    variants.push(EnumVariant {
                        line: vline,
                        name: vname,
                        tag: next_tag,
                    });
                    next_tag += 1;
                    if matches!(self.peek(), Some(Token { kind: TokenKind::Comma, .. })) {
                        self.bump();
                    }
                }
            }
        }

        if variants.is_empty() {
            return Err(CompileError::Parse {
                line: kw.line,
                msg: format!("`enum {name}` must declare at least one variant"),
            });
        }

        Ok(EnumDef {
            line: kw.line,
            name,
            variants,
        })
    }

    fn parse_test_def(&mut self) -> Result<TestDef, CompileError> {
        let kw = self.bump().expect("test keyword");
        let name = match self.bump() {
            Some(Token { kind: TokenKind::Str(bytes), line }) => {
                String::from_utf8(bytes).map_err(|_| CompileError::Parse {
                    line,
                    msg: "test name must be valid UTF-8".into(),
                })?
            }
            Some(tok) => {
                return Err(CompileError::Parse {
                    line: tok.line,
                    msg: format!("expected test name string after `test`, got {:?}", tok.kind),
                });
            }
            None => {
                return Err(CompileError::Parse {
                    line: kw.line,
                    msg: "unexpected EOF after `test`".into(),
                });
            }
        };
        self.skip_newlines();
        let open = self.bump().ok_or_else(|| CompileError::Parse {
            line: kw.line,
            msg: format!("expected `{{` after `test \"{name}\"`"),
        })?;
        if open.kind != TokenKind::LBrace {
            return Err(CompileError::Parse {
                line: open.line,
                msg: format!("expected `{{`, got {:?}", open.kind),
            });
        }

        let mut decls = Vec::new();
        let mut body = Vec::new();
        loop {
            self.skip_newlines();
            match self.peek() {
                Some(Token { kind: TokenKind::RBrace, .. }) => {
                    self.bump();
                    break;
                }
                None => {
                    return Err(CompileError::Parse {
                        line: open.line,
                        msg: format!("unclosed `{{` in `test \"{name}\"`"),
                    });
                }
                Some(Token { kind: TokenKind::Ident(w), .. }) => {
                    if let Some(class) = match w.as_str() {
                        "cap" => Some(ResourceClass::Cap),
                        "live" => Some(ResourceClass::Live),
                        "raw" => Some(ResourceClass::Raw),
                        "pack" => Some(ResourceClass::Pack),
                        _ => None,
                    } {
                        decls.push(self.parse_decl(class)?);
                        continue;
                    }
                    body.push(self.parse_stmt()?);
                }
                _ => body.push(self.parse_stmt()?),
            }
        }

        Ok(TestDef {
            line: kw.line,
            name,
            decls,
            body,
        })
    }

    fn parse_struct_def(&mut self) -> Result<StructDef, CompileError> {
        let kw = self.bump().expect("struct keyword");
        let (name, _) = self.expect_ident(kw.line)?;
        self.skip_newlines();
        let open = self.bump().ok_or_else(|| CompileError::Parse {
            line: kw.line,
            msg: format!("expected `{{` after `struct {name}`"),
        })?;
        if open.kind != TokenKind::LBrace {
            return Err(CompileError::Parse {
                line: open.line,
                msg: format!("expected `{{`, got {:?}", open.kind),
            });
        }

        let mut fields = Vec::new();
        let mut seen = BTreeSet::new();
        let mut offset = 0usize;
        let mut max_align = 1usize;

        loop {
            self.skip_newlines();
            match self.peek() {
                Some(Token { kind: TokenKind::RBrace, .. }) => {
                    self.bump();
                    break;
                }
                None => {
                    return Err(CompileError::Parse {
                        line: open.line,
                        msg: format!("unclosed `{{` in `struct {name}`"),
                    });
                }
                _ => {
                    let (field_name, field_line) = self.expect_ident(open.line)?;
                    if !seen.insert(field_name.clone()) {
                        return Err(CompileError::DuplicateField {
                            line: field_line,
                            struct_name: name,
                            field: field_name,
                        });
                    }
                    self.expect_colon(field_line)?;
                    let (ty_name, ty_line) = self.expect_ident(field_line)?;
                    let ty = FieldType::from_name(&ty_name).ok_or(CompileError::UnknownType {
                        line: ty_line,
                        ty: ty_name,
                    })?;
                    let f_align = ty.align_bytes();
                    let f_size = ty.size_bytes();
                    max_align = max_align.max(f_align);
                    offset = (offset + f_align - 1) & !(f_align - 1);
                    fields.push(StructField {
                        line: field_line,
                        name: field_name,
                        ty,
                        offset,
                    });
                    offset += f_size;
                    if matches!(self.peek(), Some(Token { kind: TokenKind::Comma, .. })) {
                        self.bump();
                    }
                }
            }
        }

        let size = (offset + max_align - 1) & !(max_align - 1);
        Ok(StructDef {
            line: kw.line,
            name,
            fields,
            size,
            align: max_align,
        })
    }

    fn parse_decl(&mut self, class: ResourceClass) -> Result<Decl, CompileError> {
        let kw = self.bump().expect("decl keyword");
        let (name, _) = self.expect_ident(kw.line)?;
        self.expect_colon(kw.line)?;
        let (ty_name, ty_line) = self.expect_ident(kw.line)?;
        let ty = ValueType::from_name(&ty_name).ok_or(CompileError::UnknownType {
            line: ty_line,
            ty: ty_name,
        })?;
        Ok(Decl {
            line: kw.line,
            class,
            name,
            ty,
        })
    }

    fn parse_fn_def(&mut self) -> Result<FnDef, CompileError> {
        let kw = self.bump().expect("def-fn");
        let (name, name_line) = self.expect_ident(kw.line)?;

        if BUILTIN_VERBS.contains(&name.as_str()) || name == "def-fn" {
            return Err(CompileError::ReservedVerb {
                line: name_line,
                name,
            });
        }

        let mut params = FnParams::default();
        let mut contracts = FnContracts::default();
        let mut ring: Option<u8> = None;
        if matches!(
            self.peek(),
            Some(Token { kind: TokenKind::Ident(w), .. }) if w == "ring"
        ) {
            let rtok = self.bump().expect("ring");
            match self.bump() {
                Some(Token { kind: TokenKind::Int(n), line }) if n <= 3 => {
                    ring = Some(n as u8);
                    let _ = line;
                }
                Some(tok) => {
                    return Err(CompileError::Parse {
                        line: tok.line,
                        msg: format!("expected ring level 0..=3, got {:?}", tok.kind),
                    });
                }
                None => {
                    return Err(CompileError::Parse {
                        line: rtok.line,
                        msg: "expected ring level 0..=3 after `ring`".into(),
                    });
                }
            }
        }
        let in_parens = matches!(self.peek(), Some(Token { kind: TokenKind::LParen, .. }));
        if in_parens {
            self.bump();
        }

        loop {
            self.skip_newlines();
            let Some(tok) = self.peek().cloned() else {
                return Err(CompileError::Parse {
                    line: kw.line,
                    msg: format!("unexpected EOF in header of `def-fn {name}`"),
                });
            };

            if matches!(tok.kind, TokenKind::Comma) && in_parens {
                self.bump();
                continue;
            }
            if matches!(tok.kind, TokenKind::RParen) && in_parens {
                self.bump();
                self.parse_fn_contract_clauses(&name, &mut contracts)?;
                self.skip_newlines();
                let open = self.bump().ok_or_else(|| CompileError::Parse {
                    line: tok.line,
                    msg: format!("expected `{{` after `def-fn {name}` header"),
                })?;
                if open.kind != TokenKind::LBrace {
                    return Err(CompileError::Parse {
                        line: open.line,
                        msg: format!("expected `{{`, got {:?}", open.kind),
                    });
                }
                let (local_decls, body) = self.parse_fn_block(open.line)?;
                return Ok(FnDef {
                    line: kw.line,
                    name,
                    ring,
                    params,
                    contracts,
                    local_decls,
                    body,
                });
            }

            match tok.kind {
                TokenKind::LBrace if !in_parens => {
                    self.bump();
                    let (local_decls, body) = self.parse_fn_block(tok.line)?;
                    return Ok(FnDef {
                        line: kw.line,
                        name,
                        ring,
                        params,
                        contracts,
                        local_decls,
                        body,
                    });
                }
                TokenKind::Ident(ref w)
                    if !in_parens
                        && matches!(
                            w.as_str(),
                            "no-trap" | "associative" | "identity" | "requires" | "ensures"
                        ) =>
                {
                    self.parse_single_contract_clause(&name, &mut contracts)?;
                }
                TokenKind::Bang => {
                    self.bump();
                    let (p, l) = self.expect_ident(tok.line)?;
                    if params.mut_param.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: l,
                            case: Case::Accusative,
                        });
                    }
                    params.mut_param = Some((p, l));
                }
                TokenKind::Ident(ref w) if w == "ring" => {
                    let rtok = self.bump().expect("ring");
                    if ring.is_some() {
                        return Err(CompileError::Parse {
                            line: rtok.line,
                            msg: format!("duplicate `ring` annotation on `def-fn {name}`"),
                        });
                    }
                    match self.bump() {
                        Some(Token { kind: TokenKind::Int(n), .. }) if n <= 3 => {
                            ring = Some(n as u8);
                        }
                        Some(tok) => {
                            return Err(CompileError::Parse {
                                line: tok.line,
                                msg: format!("expected ring level 0..=3, got {:?}", tok.kind),
                            });
                        }
                        None => {
                            return Err(CompileError::Parse {
                                line: rtok.line,
                                msg: "expected ring level 0..=3 after `ring`".into(),
                            });
                        }
                    }
                }
                TokenKind::Ident(ref w) if w == "of" => {
                    self.bump();
                    let (p, l) = self.expect_ident(tok.line)?;
                    if params.in_param.is_none() {
                        params.in_param = Some((p, l));
                    } else if params.in2_param.is_none() && in_parens {
                        params.in2_param = Some((p, l));
                    } else {
                        return Err(CompileError::DuplicateCase {
                            line: l,
                            case: Case::Genitive,
                        });
                    }
                }
                TokenKind::Ident(ref w) if w == "from" => {
                    self.bump();
                    let (p, l) = self.expect_ident(tok.line)?;
                    if params.in_param.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: l,
                            case: Case::AblativeFrom,
                        });
                    }
                    params.in_param = Some((p, l));
                }
                TokenKind::Ident(ref w) if w == "against" => {
                    self.bump();
                    let (p, l) = self.expect_ident(tok.line)?;
                    if params.in2_param.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: l,
                            case: Case::AblativeAgainst,
                        });
                    }
                    params.in2_param = Some((p, l));
                }
                TokenKind::Ident(ref w) if w == "to" => {
                    self.bump();
                    let (p, l) = self.expect_ident(tok.line)?;
                    if params.out_param.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: l,
                            case: Case::Dative,
                        });
                    }
                    params.out_param = Some((p, l));
                }
                TokenKind::Ident(ref w) if w == "via" => {
                    self.bump();
                    let (p, l) = self.expect_ident(tok.line)?;
                    self.expect_colon(l)?;
                    let (ty_name, ty_line) = self.expect_ident(l)?;
                    let ty = ValueType::from_name(&ty_name).ok_or(CompileError::UnknownType {
                        line: ty_line,
                        ty: ty_name,
                    })?;
                    if params.via_cap.is_none() {
                        params.via_cap = Some((p, ty, l));
                    } else {
                        params.extra_via_caps.push((p, ty, l));
                    }
                }
                TokenKind::Ident(ref w) if w == "in" => {
                    self.bump();
                    let (p, l) = self.expect_ident(tok.line)?;
                    self.expect_colon(l)?;
                    let (ty_name, ty_line) = self.expect_ident(l)?;
                    let ty = ValueType::from_name(&ty_name).ok_or(CompileError::UnknownType {
                        line: ty_line,
                        ty: ty_name,
                    })?;
                    if params.arena_cap.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: l,
                            case: Case::Locative,
                        });
                    }
                    params.arena_cap = Some((p, ty, l));
                }
                TokenKind::Ident(p) => {
                    self.bump();
                    self.expect_colon(tok.line)?;
                    let (ty_name, ty_line) = self.expect_ident(tok.line)?;
                    let ty = ValueType::from_name(&ty_name).ok_or(CompileError::UnknownType {
                        line: ty_line,
                        ty: ty_name,
                    })?;
                    if ty != ValueType::Fuel {
                        return Err(CompileError::TypeMismatch {
                            line: ty_line,
                            case: Case::Nominative,
                            expected: "Fuel",
                            found: format!("{ty:?}"),
                        });
                    }
                    if params.fuel_cap.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: tok.line,
                            case: Case::Nominative,
                        });
                    }
                    params.fuel_cap = Some((p, tok.line));
                }
                _ => {
                    return Err(CompileError::Parse {
                        line: tok.line,
                        msg: format!("unexpected token {:?} in `def-fn {name}` header", tok.kind),
                    });
                }
            }
        }
    }

    fn parse_fn_contract_clauses(
        &mut self,
        fn_name: &str,
        contracts: &mut FnContracts,
    ) -> Result<(), CompileError> {
        loop {
            self.skip_newlines();
            let is_clause = matches!(
                self.peek(),
                Some(Token { kind: TokenKind::Ident(w), .. })
                    if matches!(
                        w.as_str(),
                        "no-trap" | "associative" | "identity" | "requires" | "ensures"
                    )
            );
            if !is_clause {
                break;
            }
            self.parse_single_contract_clause(fn_name, contracts)?;
        }
        Ok(())
    }

    fn parse_single_contract_clause(
        &mut self,
        fn_name: &str,
        contracts: &mut FnContracts,
    ) -> Result<(), CompileError> {
        let tok = self.bump().expect("contract clause keyword");
        let TokenKind::Ident(ref kw) = tok.kind else {
            unreachable!();
        };
        match kw.as_str() {
            "no-trap" => {
                if contracts.no_trap {
                    return Err(CompileError::Parse {
                        line: tok.line,
                        msg: format!("duplicate `no-trap` clause on `def-fn {fn_name}`"),
                    });
                }
                contracts.no_trap = true;
            }
            "associative" => {
                if contracts.associative {
                    return Err(CompileError::Parse {
                        line: tok.line,
                        msg: format!("duplicate `associative` clause on `def-fn {fn_name}`"),
                    });
                }
                contracts.associative = true;
            }
            "identity" => {
                if contracts.identity.is_some() {
                    return Err(CompileError::Parse {
                        line: tok.line,
                        msg: format!("duplicate `identity` clause on `def-fn {fn_name}`"),
                    });
                }
                match self.bump() {
                    Some(Token { kind: TokenKind::Int(v), .. }) => {
                        contracts.identity = Some(v);
                    }
                    Some(other) => {
                        return Err(CompileError::Parse {
                            line: other.line,
                            msg: format!(
                                "expected integer literal after `identity` on `def-fn {fn_name}`, got {:?}",
                                other.kind
                            ),
                        });
                    }
                    None => {
                        return Err(CompileError::Parse {
                            line: tok.line,
                            msg: format!(
                                "unexpected EOF after `identity` on `def-fn {fn_name}`"
                            ),
                        });
                    }
                }
            }
            "requires" => {
                let expr = self.parse_expr()?;
                contracts.requires.push(expr);
            }
            "ensures" => {
                let expr = self.parse_expr()?;
                contracts.ensures.push(expr);
            }
            _ => unreachable!(),
        }
        Ok(())
    }

    fn parse_fn_block(
        &mut self,
        open_line: usize,
    ) -> Result<(Vec<Decl>, Vec<Stmt>), CompileError> {
        let mut local_decls = Vec::new();
        let mut body = Vec::new();
        loop {
            self.skip_newlines();
            match self.peek() {
                Some(Token { kind: TokenKind::RBrace, .. }) => {
                    self.bump();
                    return Ok((local_decls, body));
                }
                None => {
                    return Err(CompileError::Parse {
                        line: open_line,
                        msg: "unclosed `{` in `def-fn` body".into(),
                    });
                }
                Some(Token { kind: TokenKind::Ident(w), .. }) => {
                    if w == "cap" {
                        let d = self.parse_decl(ResourceClass::Cap)?;
                        return Err(CompileError::CapDeclInFn {
                            line: d.line,
                            name: d.name,
                        });
                    }
                    if w == "live" {
                        local_decls.push(self.parse_decl(ResourceClass::Live)?);
                        continue;
                    }
                    if w == "raw" {
                        local_decls.push(self.parse_decl(ResourceClass::Raw)?);
                        continue;
                    }
                    if w == "pack" {
                        local_decls.push(self.parse_decl(ResourceClass::Pack)?);
                        continue;
                    }
                    body.push(self.parse_stmt()?);
                }
                _ => body.push(self.parse_stmt()?),
            }
        }
    }

    fn parse_block(&mut self, open_line: usize) -> Result<Vec<Stmt>, CompileError> {
        let mut body = Vec::new();
        loop {
            self.skip_newlines();
            match self.peek() {
                Some(Token { kind: TokenKind::RBrace, .. }) => {
                    self.bump();
                    return Ok(body);
                }
                None => {
                    return Err(CompileError::Parse {
                        line: open_line,
                        msg: "unclosed `{` block".into(),
                    });
                }
                _ => body.push(self.parse_stmt()?),
            }
        }
    }

    fn parse_optional_else(&mut self) -> Result<Vec<Stmt>, CompileError> {
        if matches!(
            self.peek(),
            Some(Token { kind: TokenKind::Ident(w), .. }) if w == "else"
        ) {
            let ew = self.bump().expect("else");
            match self.bump() {
                Some(Token { kind: TokenKind::LBrace, line }) => self.parse_block(line),
                Some(tok) => Err(CompileError::Parse {
                    line: tok.line,
                    msg: format!("expected `{{` after `else`, got {:?}", tok.kind),
                }),
                None => Err(CompileError::Parse {
                    line: ew.line,
                    msg: "unexpected EOF after `else`".into(),
                }),
            }
        } else {
            Ok(Vec::new())
        }
    }

    fn parse_stmt(&mut self) -> Result<Stmt, CompileError> {
        let stmt_line = self.peek().map(|t| t.line).unwrap_or(0);

        if let Some(Token { kind: TokenKind::Ident(w), line }) = self.peek().cloned() {
            if w == "abort" {
                self.bump();
                return Ok(Stmt::Abort { line });
            }
            if w == "break" {
                self.bump();
                return Ok(Stmt::Break { line });
            }
            if w == "assert" {
                self.bump();
                let expr = self.parse_expr()?;
                return Ok(Stmt::Assert { line, expr });
            }
            if w == "match" {
                self.bump();
                let subject = self.parse_expr()?;
                self.skip_newlines();
                let open = self.bump().ok_or_else(|| CompileError::Parse {
                    line,
                    msg: "expected `{` after `match` subject".into(),
                })?;
                if open.kind != TokenKind::LBrace {
                    return Err(CompileError::Parse {
                        line: open.line,
                        msg: format!("expected `{{`, got {:?}", open.kind),
                    });
                }
                let mut arms = Vec::new();
                loop {
                    self.skip_newlines();
                    match self.peek() {
                        Some(Token { kind: TokenKind::RBrace, .. }) => {
                            self.bump();
                            break;
                        }
                        None => {
                            return Err(CompileError::Parse {
                                line: open.line,
                                msg: "unclosed `{` in `match`".into(),
                            });
                        }
                        _ => {
                            let (first, fline) = self.expect_ident(open.line)?;
                            let (enum_name, variant) = if matches!(
                                self.peek(),
                                Some(Token { kind: TokenKind::Dot, .. })
                            ) {
                                self.bump();
                                let (v, _) = self.expect_ident(fline)?;
                                (Some(first), v)
                            } else {
                                (None, first)
                            };
                            if matches!(
                                self.peek(),
                                Some(Token { kind: TokenKind::FatArrow, .. })
                            ) {
                                self.bump();
                            }
                            self.skip_newlines();
                            let arm_open = self.bump().ok_or_else(|| CompileError::Parse {
                                line: fline,
                                msg: "expected `{` for `match` arm body".into(),
                            })?;
                            if arm_open.kind != TokenKind::LBrace {
                                return Err(CompileError::Parse {
                                    line: arm_open.line,
                                    msg: format!("expected `{{`, got {:?}", arm_open.kind),
                                });
                            }
                            let body = self.parse_block(arm_open.line)?;
                            arms.push(MatchArm {
                                line: fline,
                                enum_name,
                                variant,
                                body,
                            });
                            if matches!(
                                self.peek(),
                                Some(Token { kind: TokenKind::Comma, .. })
                            ) {
                                self.bump();
                            }
                        }
                    }
                }
                return Ok(Stmt::Match {
                    line,
                    subject,
                    arms,
                });
            }
            if w == "if" {
                self.bump();
                // Check `if no <target>` vs `if <expr>`.
                if matches!(
                    self.peek(),
                    Some(Token { kind: TokenKind::Ident(k), .. }) if k == "no"
                ) {
                    let no_tok = self.bump().expect("no");
                    if matches!(
                        self.peek(),
                        Some(Token { kind: TokenKind::Ident(k), .. }) if k == "no"
                    ) {
                        return Err(CompileError::DoubleNegation { line: no_tok.line });
                    }
                    let (target, _) = self.expect_ident(no_tok.line)?;
                    let open = self.bump().ok_or_else(|| CompileError::Parse {
                        line: no_tok.line,
                        msg: "expected `{` after `if no`".into(),
                    })?;
                    if open.kind != TokenKind::LBrace {
                        return Err(CompileError::Parse {
                            line: open.line,
                            msg: format!("expected `{{`, got {:?}", open.kind),
                        });
                    }
                    let then_body = self.parse_block(open.line)?;
                    let else_body = self.parse_optional_else()?;
                    return Ok(Stmt::IfNo {
                        line,
                        target,
                        then_body,
                        else_body,
                    });
                }

                let cond = self.parse_expr()?;
                let open = self.bump().ok_or_else(|| CompileError::Parse {
                    line,
                    msg: "expected `{` after `if` condition".into(),
                })?;
                if open.kind != TokenKind::LBrace {
                    return Err(CompileError::Parse {
                        line: open.line,
                        msg: format!("expected `{{`, got {:?}", open.kind),
                    });
                }
                let then_body = self.parse_block(open.line)?;
                let else_body = self.parse_optional_else()?;
                return Ok(Stmt::If {
                    line,
                    cond,
                    then_body,
                    else_body,
                });
            }
        }

        let mut verb: Option<String> = None;
        let mut cases = CaseSlots::default();
        let mut body = None;

        while let Some(tok) = self.peek().cloned() {
            match tok.kind {
                TokenKind::Newline => {
                    self.bump();
                    break;
                }
                TokenKind::RBrace => break,
                TokenKind::LBrace => {
                    self.bump();
                    body = Some(self.parse_block(tok.line)?);
                    break;
                }
                TokenKind::Bang => {
                    self.bump();
                    let (id, l) = self.expect_ident(tok.line)?;
                    if cases.accusative.is_none() {
                        cases.accusative = Some(id);
                        if matches!(self.peek(), Some(Token { kind: TokenKind::Dot, .. })) {
                            self.bump();
                            let (fld, _) = self.expect_ident(l)?;
                            cases.accusative_field = Some(fld);
                        }
                    } else if cases.accusative2.is_none() {
                        cases.accusative2 = Some(id);
                    } else {
                        return Err(CompileError::DuplicateCase {
                            line: l,
                            case: Case::Accusative,
                        });
                    }
                }
                TokenKind::At => {
                    self.bump();
                    let (id, l) = self.expect_ident(tok.line)?;
                    if cases.vocative.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: l,
                            case: Case::Vocative,
                        });
                    }
                    cases.vocative = Some(id);
                }
                TokenKind::Ident(ref w)
                    if w == "invariant" && verb.as_deref() == Some("looping") =>
                {
                    self.bump();
                    if cases.invariant.is_some() {
                        return Err(CompileError::Parse {
                            line: tok.line,
                            msg: "duplicate `invariant` clause on `looping`".into(),
                        });
                    }
                    let expr = self.parse_expr()?;
                    cases.invariant = Some(expr);
                }
                TokenKind::Ident(ref w) if w == "of" => {
                    self.bump();
                    let expr = self.parse_expr()?;
                    if cases.genitive.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: tok.line,
                            case: Case::Genitive,
                        });
                    }
                    cases.genitive = Some(expr);
                }
                TokenKind::Ident(ref w) if w == "from" => {
                    self.bump();
                    let expr = self.parse_expr()?;
                    if cases.from.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: tok.line,
                            case: Case::AblativeFrom,
                        });
                    }
                    cases.from = Some(expr);
                }
                TokenKind::Ident(ref w) if w == "against" => {
                    self.bump();
                    let expr = self.parse_expr()?;
                    if cases.against.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: tok.line,
                            case: Case::AblativeAgainst,
                        });
                    }
                    cases.against = Some(expr);
                }
                TokenKind::Ident(ref w) if w == "to" => {
                    self.bump();
                    let (id, l) = self.expect_ident(tok.line)?;
                    if cases.dative.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: l,
                            case: Case::Dative,
                        });
                    }
                    cases.dative = Some(id);
                    if matches!(self.peek(), Some(Token { kind: TokenKind::Comma, .. })) {
                        self.bump();
                        let (id2, _) = self.expect_ident(l)?;
                        cases.dative2 = Some(id2);
                    }
                }
                TokenKind::Ident(ref w) if w == "via" => {
                    self.bump();
                    let (id, _l) = self.expect_ident(tok.line)?;
                    if cases.instrumental.is_none() {
                        cases.instrumental = Some(id);
                    } else {
                        cases.extra_instrumentals.push(id);
                    }
                }
                TokenKind::Ident(ref w) if w == "in" => {
                    self.bump();
                    let (id, l) = self.expect_ident(tok.line)?;
                    if cases.locative.is_some() {
                        return Err(CompileError::DuplicateCase {
                            line: l,
                            case: Case::Locative,
                        });
                    }
                    cases.locative = Some(id);
                }
                TokenKind::Ident(ref w) => {
                    let is_call = matches!(
                        self.peek_at(1),
                        Some(Token { kind: TokenKind::LParen, .. })
                    );
                    if is_call || self.verbs.contains(w) {
                        self.bump();
                        if let Some(prev) = &verb {
                            return Err(CompileError::MultipleVerbs {
                                line: tok.line,
                                first: prev.clone(),
                                second: w.clone(),
                            });
                        }
                        verb = Some(w.clone());
                        if is_call {
                            self.parse_paren_args_into(&mut cases, tok.line, w == "ffi-call")?;
                        }
                    } else {
                        self.bump();
                        if cases.nominative.is_some() {
                            return Err(CompileError::DuplicateCase {
                                line: tok.line,
                                case: Case::Nominative,
                            });
                        }
                        cases.nominative = Some(w.clone());
                    }
                }
                _ => {
                    return Err(CompileError::Parse {
                        line: tok.line,
                        msg: format!("unexpected token {:?}", tok.kind),
                    });
                }
            }
        }

        let v = verb.ok_or(CompileError::MissingVerb { line: stmt_line })?;
        if lookup_par_verb(&v).is_some() {
            if let Some(expr) = &cases.genitive {
                if !matches!(expr, Expr::Ident(_)) {
                    return Err(CompileError::Parse {
                        line: stmt_line,
                        msg: format!(
                            "`{v}` expects a bare kernel function identifier after `of`"
                        ),
                    });
                }
            }
        }
        Ok(Stmt::VerbCall {
            line: stmt_line,
            verb: v,
            cases: Box::new(cases),
            body,
        })
    }

    fn parse_paren_args_into(
        &mut self,
        cases: &mut CaseSlots,
        call_line: usize,
        is_variadic_genitive: bool,
    ) -> Result<(), CompileError> {
        let lp = self.bump().expect("(");
        debug_assert_eq!(lp.kind, TokenKind::LParen);
        let mut of_count = 0usize;

        loop {
            self.skip_newlines();
            match self.peek().cloned() {
                Some(Token { kind: TokenKind::RParen, .. }) => {
                    self.bump();
                    return Ok(());
                }
                None => {
                    return Err(CompileError::Parse {
                        line: call_line,
                        msg: "unclosed `(` in call".into(),
                    });
                }
                Some(tok) => {
                    match tok.kind {
                        TokenKind::Bang => {
                            self.bump();
                            let (id, l) = self.expect_ident(tok.line)?;
                            if cases.accusative.is_none() {
                                cases.accusative = Some(id);
                                if matches!(self.peek(), Some(Token { kind: TokenKind::Dot, .. })) {
                                    self.bump();
                                    let (fld, _) = self.expect_ident(l)?;
                                    cases.accusative_field = Some(fld);
                                }
                            } else if cases.accusative2.is_none() {
                                cases.accusative2 = Some(id);
                            } else {
                                return Err(CompileError::DuplicateCase {
                                    line: l,
                                    case: Case::Accusative,
                                });
                            }
                        }
                        TokenKind::At => {
                            self.bump();
                            let (id, l) = self.expect_ident(tok.line)?;
                            if cases.vocative.is_some() {
                                return Err(CompileError::DuplicateCase {
                                    line: l,
                                    case: Case::Vocative,
                                });
                            }
                            cases.vocative = Some(id);
                        }
                        TokenKind::Ident(ref w) if w == "of" => {
                            self.bump();
                            let expr = self.parse_expr()?;
                            if is_variadic_genitive {
                                cases.extra_genitives.push(expr);
                            } else if of_count == 0
                                && cases.genitive.is_none()
                                && cases.from.is_none()
                            {
                                cases.genitive = Some(expr);
                            } else if of_count == 1 && cases.against.is_none() {
                                // Multi-arg `diff(of a, of b)`: move first `of` into `from` and
                                // place second `of` into `against`.
                                if let Some(first) = cases.genitive.take() {
                                    cases.from = Some(first);
                                }
                                cases.against = Some(expr);
                            } else {
                                return Err(CompileError::DuplicateCase {
                                    line: tok.line,
                                    case: Case::Genitive,
                                });
                            }
                            of_count += 1;
                        }
                        TokenKind::Ident(ref w) if w == "from" => {
                            self.bump();
                            let expr = self.parse_expr()?;
                            if cases.from.is_some() {
                                return Err(CompileError::DuplicateCase {
                                    line: tok.line,
                                    case: Case::AblativeFrom,
                                });
                            }
                            cases.from = Some(expr);
                        }
                        TokenKind::Ident(ref w) if w == "against" => {
                            self.bump();
                            let expr = self.parse_expr()?;
                            if cases.against.is_some() {
                                return Err(CompileError::DuplicateCase {
                                    line: tok.line,
                                    case: Case::AblativeAgainst,
                                });
                            }
                            cases.against = Some(expr);
                        }
                        TokenKind::Ident(ref w) if w == "to" => {
                            self.bump();
                            let (id, l) = self.expect_ident(tok.line)?;
                            if cases.dative.is_some() {
                                return Err(CompileError::DuplicateCase {
                                    line: l,
                                    case: Case::Dative,
                                });
                            }
                            cases.dative = Some(id);
                        }
                        TokenKind::Ident(ref w) if w == "via" => {
                            self.bump();
                            let (id, l) = self.expect_ident(tok.line)?;
                            if cases.instrumental.is_some() {
                                return Err(CompileError::DuplicateCase {
                                    line: l,
                                    case: Case::Instrumental,
                                });
                            }
                            cases.instrumental = Some(id);
                        }
                        TokenKind::Ident(ref w) if w == "in" => {
                            self.bump();
                            let (id, l) = self.expect_ident(tok.line)?;
                            if cases.locative.is_some() {
                                return Err(CompileError::DuplicateCase {
                                    line: l,
                                    case: Case::Locative,
                                });
                            }
                            cases.locative = Some(id);
                        }
                        TokenKind::Ident(_) if is_variadic_genitive => {
                            let expr = self.parse_expr()?;
                            cases.extra_genitives.push(expr);
                        }
                        TokenKind::Ident(w) => {
                            self.bump();
                            if cases.nominative.is_some() {
                                return Err(CompileError::DuplicateCase {
                                    line: tok.line,
                                    case: Case::Nominative,
                                });
                            }
                            cases.nominative = Some(w);
                        }
                        _ if is_variadic_genitive => {
                            let expr = self.parse_expr()?;
                            cases.extra_genitives.push(expr);
                        }
                        _ => {
                            return Err(CompileError::Parse {
                                line: tok.line,
                                msg: format!("unexpected token {:?} in call args", tok.kind),
                            });
                        }
                    }

                    if matches!(self.peek(), Some(Token { kind: TokenKind::Comma, .. })) {
                        self.bump();
                    }
                }
            }
        }
    }

    // ---- Recursive-Descent Expression Parser (Full Precedence) ----

    fn parse_expr(&mut self) -> Result<Expr, CompileError> {
        self.parse_or()
    }

    fn parse_or(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_and()?;
        while matches!(
            self.peek(),
            Some(Token { kind: TokenKind::Ident(w), .. }) if w == "or"
        ) {
            self.bump();
            let rhs = self.parse_and()?;
            lhs = Expr::BinOp {
                op: BinOp::Or,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_cmp()?;
        while matches!(
            self.peek(),
            Some(Token { kind: TokenKind::Ident(w), .. }) if w == "and"
        ) {
            self.bump();
            let rhs = self.parse_cmp()?;
            lhs = Expr::BinOp {
                op: BinOp::And,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_bitor()?;
        loop {
            let op = match self.peek().map(|t| &t.kind) {
                Some(TokenKind::EqEq) => BinOp::Eq,
                Some(TokenKind::NotEq) => BinOp::Ne,
                Some(TokenKind::Lt) => BinOp::Lt,
                Some(TokenKind::Le) => BinOp::Le,
                Some(TokenKind::Gt) => BinOp::Gt,
                Some(TokenKind::Ge) => BinOp::Ge,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_bitor()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_bitxor()?;
        while matches!(self.peek(), Some(Token { kind: TokenKind::Pipe, .. })) {
            self.bump();
            let rhs = self.parse_bitxor()?;
            lhs = Expr::BinOp {
                op: BinOp::BitOr,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_bitand()?;
        while matches!(self.peek(), Some(Token { kind: TokenKind::Caret, .. })) {
            self.bump();
            let rhs = self.parse_bitand()?;
            lhs = Expr::BinOp {
                op: BinOp::BitXor,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_shift()?;
        while matches!(self.peek(), Some(Token { kind: TokenKind::Amp, .. })) {
            self.bump();
            let rhs = self.parse_shift()?;
            lhs = Expr::BinOp {
                op: BinOp::BitAnd,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek().map(|t| &t.kind) {
                Some(TokenKind::Shl) => BinOp::Shl,
                Some(TokenKind::Shr) => BinOp::Shr,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_add()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek().map(|t| &t.kind) {
                Some(TokenKind::Plus) => BinOp::Add,
                Some(TokenKind::Minus) => BinOp::Sub,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_mul()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, CompileError> {
        let mut lhs = self.parse_primary()?;
        loop {
            let op = match self.peek().map(|t| &t.kind) {
                Some(TokenKind::Star) => BinOp::Mul,
                Some(TokenKind::Slash) => BinOp::Div,
                Some(TokenKind::Percent) => BinOp::Rem,
                _ => break,
            };
            self.bump();
            let rhs = self.parse_primary()?;
            lhs = Expr::BinOp {
                op,
                lhs: Box::new(lhs),
                rhs: Box::new(rhs),
            };
        }
        Ok(lhs)
    }

    fn parse_primary(&mut self) -> Result<Expr, CompileError> {
        let tok = self.bump().ok_or_else(|| CompileError::Parse {
            line: 0,
            msg: "unexpected EOF in expression".into(),
        })?;
        match tok.kind {
            TokenKind::Int(n) => Ok(Expr::Int(n)),
            TokenKind::Float(bits) => Ok(Expr::Float(bits)),
            TokenKind::Minus => match self.bump() {
                Some(Token { kind: TokenKind::Float(bits), .. }) => {
                    Ok(Expr::Float(bits ^ (1u64 << 63)))
                }
                Some(t) => Err(CompileError::Parse {
                    line: t.line,
                    msg: format!("expected float literal after unary `-`, got {:?}", t.kind),
                }),
                None => Err(CompileError::Parse {
                    line: tok.line,
                    msg: "unexpected EOF after unary `-`".into(),
                }),
            },
            TokenKind::Str(b) => Ok(Expr::Str(b)),
            TokenKind::LParen => {
                let inner = self.parse_expr()?;
                match self.bump() {
                    Some(Token { kind: TokenKind::RParen, .. }) => Ok(inner),
                    Some(t) => Err(CompileError::Parse {
                        line: t.line,
                        msg: format!("expected `)`, got {:?}", t.kind),
                    }),
                    None => Err(CompileError::Parse {
                        line: tok.line,
                        msg: "unclosed `(` in expression".into(),
                    }),
                }
            }
            TokenKind::Ident(name) => {
                if matches!(self.peek(), Some(Token { kind: TokenKind::LParen, .. })) {
                    let args = self.parse_expr_call_args(tok.line)?;
                    Ok(Expr::Call {
                        verb: name,
                        args,
                        line: tok.line,
                    })
                } else if matches!(self.peek(), Some(Token { kind: TokenKind::Dot, .. })) {
                    self.bump();
                    let (field, _) = self.expect_ident(tok.line)?;
                    Ok(Expr::Field { base: name, field })
                } else {
                    Ok(Expr::Ident(name))
                }
            }
            other => Err(CompileError::Parse {
                line: tok.line,
                msg: format!("unexpected token {other:?} in expression"),
            }),
        }
    }

    fn parse_expr_call_args(&mut self, call_line: usize) -> Result<Vec<RoleArg>, CompileError> {
        let _lp = self.bump();
        let mut args = Vec::new();

        loop {
            self.skip_newlines();
            match self.peek().cloned() {
                Some(Token { kind: TokenKind::RParen, .. }) => {
                    self.bump();
                    return Ok(args);
                }
                None => {
                    return Err(CompileError::Parse {
                        line: call_line,
                        msg: "unclosed `(` in call expression".into(),
                    });
                }
                Some(tok) => {
                    let (case, expr) = match tok.kind {
                        TokenKind::Bang => {
                            self.bump();
                            let (id, _) = self.expect_ident(tok.line)?;
                            (Case::Accusative, Expr::Ident(id))
                        }
                        TokenKind::Ident(ref w) if w == "of" => {
                            self.bump();
                            (Case::Genitive, self.parse_expr()?)
                        }
                        TokenKind::Ident(ref w) if w == "from" => {
                            self.bump();
                            (Case::AblativeFrom, self.parse_expr()?)
                        }
                        TokenKind::Ident(ref w) if w == "against" => {
                            self.bump();
                            (Case::AblativeAgainst, self.parse_expr()?)
                        }
                        TokenKind::Ident(ref w) if w == "via" => {
                            self.bump();
                            let (id, _) = self.expect_ident(tok.line)?;
                            (Case::Instrumental, Expr::Ident(id))
                        }
                        TokenKind::Ident(ref w) if w == "in" => {
                            self.bump();
                            let (id, _) = self.expect_ident(tok.line)?;
                            (Case::Locative, Expr::Ident(id))
                        }
                        _ => (Case::Genitive, self.parse_expr()?),
                    };
                    args.push(RoleArg {
                        case,
                        expr,
                        line: tok.line,
                    });
                    if matches!(self.peek(), Some(Token { kind: TokenKind::Comma, .. })) {
                        self.bump();
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn par_builtin_verbs_table_and_lookup() {
        assert_eq!(PAR_BUILTIN_VERBS.len(), 8);
        for spec in PAR_BUILTIN_VERBS {
            assert!(
                BUILTIN_VERBS.contains(&spec.name),
                "{} missing from BUILTIN_VERBS",
                spec.name
            );
            assert_eq!(lookup_par_verb(spec.name), Some(spec));
            assert_eq!(spec.min_ring, 1);
            assert_eq!(spec.nom_fuel, RoleRule::Required);
            assert_eq!(spec.gen_of, RoleRule::Required);
            assert_eq!(spec.abl_from, RoleRule::Required);
            assert_eq!(spec.loc_in, RoleRule::Required);
            assert_eq!(spec.inst_via, RoleRule::Banned);
            assert_eq!(spec.voc_at, RoleRule::Banned);
        }
        assert_eq!(lookup_par_verb("par-map-u32").unwrap().acc_dst, RoleRule::Required);
        assert_eq!(lookup_par_verb("par-map-u32").unwrap().dat_to, RoleRule::Banned);
        assert_eq!(lookup_par_verb("par-fold-u64").unwrap().acc_dst, RoleRule::Banned);
        assert_eq!(lookup_par_verb("par-fold-u64").unwrap().dat_to, RoleRule::Required);
        assert_eq!(lookup_par_verb("par-scan-u32").unwrap().dat_to, RoleRule::Optional);
        assert!(lookup_par_verb("not-a-par-verb").is_none());
    }

    #[test]
    fn contextual_contracts_and_par_kernel_refs_parse_cleanly() {
        let src = r#"
            def-fn add-wrap-u32 ring 0 from a against b to out no-trap associative identity 0 {
                set-val of a to acc
                add-u32 !acc of b
                set-val of acc to out
            }
            def-fn safe-mid ring 0 (from lo, against hi, to out) no-trap requires lo <= hi ensures out == (hi - lo) {
                set-val of (hi - lo) to out
            }
            def-fn uses-contract-names-as-vars of x to out {
                set-val of x to associative
                set-val of associative to identity
                set-val of identity to invariant
                set-val of invariant to out
            }
            cap fuel : Fuel
            cap arena : Arena
            set-fuel !fuel of 16
            looping fuel of 4 invariant x >= 0 {
                set-val of 1 to x
            }
            par-fold-u32 of add-wrap-u32 from src against 0 to total in arena fuel
            in arena fuel to total2 against 0 from src of add-wrap-u32 par-fold-u32
        "#;
        let prog = parse_program(src).expect("should parse");
        assert_eq!(prog.fns.len(), 3);
        assert!(prog.fns[0].contracts.no_trap);
        assert!(prog.fns[0].contracts.associative);
        assert_eq!(prog.fns[0].contracts.identity, Some(0));
        assert!(prog.fns[1].contracts.no_trap);
        assert_eq!(prog.fns[1].contracts.requires.len(), 1);
        assert_eq!(prog.fns[1].contracts.ensures.len(), 1);
        assert!(!prog.fns[2].contracts.has_any());

        // Non-identifier kernel reference rejected.
        let bad = "par-map-u32 of 42 from src !dst in arena fuel";
        assert!(parse_program(bad).is_err());

        // Redefining a parallel verb raises ReservedVerb.
        let redef = "def-fn par-map-u32 of x to out { set-val of x to out }";
        assert!(matches!(
            parse_program(redef),
            Err(CompileError::ReservedVerb { name, .. }) if name == "par-map-u32"
        ));
    }
}
