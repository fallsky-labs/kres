#![forbid(unsafe_code)]

use std::collections::BTreeSet;
use std::env;
use std::fs;
use std::path::{Path, PathBuf};

use crate::ast::{CompileError, EnumDef, FnDef, Program, StructDef, UseDecl};
use crate::parser::{parse_program, parse_program_with_extra_verbs, scan_uses};
use crate::pkg;

fn find_std_dir(base_dir: Option<&Path>) -> Option<PathBuf> {
    if let Ok(custom) = env::var("KRES_STD_DIR") {
        let p = PathBuf::from(custom);
        if p.is_dir() {
            return Some(p);
        }
    }

    if let Ok(exe) = env::current_exe() {
        let mut cur = exe.parent();
        for _ in 0..4 {
            let Some(dir) = cur else { break };
            let candidate = dir.join("std");
            if candidate.is_dir() {
                return Some(candidate);
            }
            cur = dir.parent();
        }
    }

    let manifest_std = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("..")
        .join("std");
    if manifest_std.is_dir() {
        return Some(manifest_std);
    }

    if let Some(base) = base_dir {
        let mut cur = Some(base);
        for _ in 0..6 {
            let Some(dir) = cur else { break };
            let candidate = dir.join("std");
            if candidate.is_dir() {
                return Some(candidate);
            }
            cur = dir.parent();
        }
    }

    let cwd_std = PathBuf::from("std");
    if cwd_std.is_dir() {
        return Some(cwd_std);
    }

    None
}

fn resolve_use_path(u: &UseDecl, base_dir: Option<&Path>) -> Result<PathBuf, CompileError> {
    let raw_path = if u.is_std {
        let std_dir = find_std_dir(base_dir).ok_or_else(|| CompileError::ImportNotFound {
            line: u.line,
            path: format!("std.{}", u.path),
        })?;
        let rel = u.path.replace('.', "/") + ".kres";
        std_dir.join(rel)
    } else if u.is_pkg {
        let (pkg_name, mod_name) =
            u.path
                .split_once('.')
                .ok_or_else(|| CompileError::ImportNotFound {
                    line: u.line,
                    path: u.path.clone(),
                })?;
        let start = base_dir.unwrap_or_else(|| Path::new("."));
        let manifest_dir =
            pkg::find_manifest_dir(start).ok_or_else(|| CompileError::ImportNotFound {
                line: u.line,
                path: format!("{} (no {} found)", u.path, pkg::MANIFEST_FILE),
            })?;
        let pkg_dir = pkg::resolve_dependency_dir(&manifest_dir, pkg_name).map_err(|e| {
            CompileError::ImportNotFound {
                line: u.line,
                path: format!("{} ({e})", u.path),
            }
        })?;
        let rel = mod_name.replace('.', "/") + ".kres";
        let in_src = pkg_dir.join("src").join(&rel);
        if in_src.is_file() {
            in_src
        } else {
            pkg_dir.join(rel)
        }
    } else if let Some(base) = base_dir {
        base.join(&u.path)
    } else {
        PathBuf::from(&u.path)
    };

    fs::canonicalize(&raw_path).map_err(|_| CompileError::ImportNotFound {
        line: u.line,
        path: if u.is_std {
            format!("std.{}", u.path)
        } else {
            u.path.clone()
        },
    })
}

fn display_path(p: &Path) -> String {
    p.file_name()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| p.to_string_lossy().into_owned())
}

#[derive(Default)]
struct ModuleLoader {
    visiting: Vec<PathBuf>,
    visited: BTreeSet<PathBuf>,
    structs: Vec<StructDef>,
    enums: Vec<EnumDef>,
    fns: Vec<FnDef>,
    extra_verbs: BTreeSet<String>,
}

impl ModuleLoader {
    fn load_dep(&mut self, path: &Path, use_line: usize) -> Result<(), CompileError> {
        if let Some(pos) = self.visiting.iter().position(|p| p == path) {
            let mut cycle: Vec<String> =
                self.visiting[pos..].iter().map(|p| display_path(p)).collect();
            cycle.push(display_path(path));
            return Err(CompileError::ImportCycle {
                line: use_line,
                cycle,
            });
        }
        if self.visited.contains(path) {
            return Ok(());
        }

        let src = fs::read_to_string(path).map_err(|_| CompileError::ImportNotFound {
            line: use_line,
            path: path.to_string_lossy().into_owned(),
        })?;
        let uses = scan_uses(&src)?;

        self.visiting.push(path.to_path_buf());
        let dep_dir = path.parent();
        for u in &uses {
            let target = resolve_use_path(u, dep_dir)?;
            self.load_dep(&target, u.line)?;
        }
        let prog = parse_program_with_extra_verbs(&src, &self.extra_verbs)?;
        self.visiting.pop();
        self.visited.insert(path.to_path_buf());

        for f in &prog.fns {
            self.extra_verbs.insert(f.name.clone());
        }
        // Merge only reusable definitions; imported modules' tests, top-level decls, and stmts
        // are intentionally ignored unless compiling/testing that file directly.
        self.structs.extend(prog.structs);
        self.enums.extend(prog.enums);
        self.fns.extend(prog.fns);
        Ok(())
    }

    fn finish(mut self, mut root_prog: Program) -> Program {
        self.structs.extend(root_prog.structs);
        self.enums.extend(root_prog.enums);
        self.fns.extend(root_prog.fns);
        root_prog.uses.clear();
        root_prog.structs = self.structs;
        root_prog.enums = self.enums;
        root_prog.fns = self.fns;
        root_prog
    }
}

/// Resolves all `use` imports in `root_prog` as an acyclic static DAG.
///
/// Diamond imports are deduplicated; circular imports fail closed with
/// [`CompileError::ImportCycle`].
pub fn resolve_imports(
    root_prog: Program,
    root_path: Option<&Path>,
    base_dir: Option<&Path>,
) -> Result<Program, CompileError> {
    if root_prog.uses.is_empty() {
        return Ok(root_prog);
    }

    let mut loader = ModuleLoader::default();
    if let Some(rp) = root_path {
        if let Ok(canon) = fs::canonicalize(rp) {
            loader.visiting.push(canon);
        }
    }

    for u in &root_prog.uses {
        let target = resolve_use_path(u, base_dir)?;
        loader.load_dep(&target, u.line)?;
    }

    Ok(loader.finish(root_prog))
}

fn parse_with_deps(
    src: &str,
    root_path: Option<&Path>,
    base_dir: Option<&Path>,
) -> Result<Program, CompileError> {
    let uses = scan_uses(src)?;
    if uses.is_empty() {
        return parse_program(src);
    }

    let mut loader = ModuleLoader::default();
    if let Some(rp) = root_path {
        if let Ok(canon) = fs::canonicalize(rp) {
            loader.visiting.push(canon);
        }
    }

    for u in &uses {
        let target = resolve_use_path(u, base_dir)?;
        loader.load_dep(&target, u.line)?;
    }

    let root_prog = parse_program_with_extra_verbs(src, &loader.extra_verbs)?;
    Ok(loader.finish(root_prog))
}

/// Parses `src` and resolves any `use` imports relative to `base_dir`.
pub fn parse_source_with_base(src: &str, base_dir: Option<&Path>) -> Result<Program, CompileError> {
    parse_with_deps(src, None, base_dir)
}

/// Reads `path`, parses it, and resolves all `use` imports relative to its directory.
pub fn parse_file_with_imports(path: &Path) -> Result<Program, CompileError> {
    let src = fs::read_to_string(path).map_err(|_| CompileError::ImportNotFound {
        line: 0,
        path: path.to_string_lossy().into_owned(),
    })?;
    parse_with_deps(&src, Some(path), path.parent())
}
