#![forbid(unsafe_code)]

//! Serverless package manager for Kres (`kres.toml` + content-addressed `kres.lock`).

use std::collections::BTreeMap;
use std::fmt;
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use kres_wal::sha256_slices;

/// Name of the package manifest file.
pub const MANIFEST_FILE: &str = "kres.toml";
/// Name of the content-addressed lockfile.
pub const LOCK_FILE: &str = "kres.lock";
/// Local checkout directory for git dependencies.
const DEPS_DIR: &str = ".kres/deps";
/// Default entry source file created by `kresc pkg init`.
pub const DEFAULT_ENTRY: &str = "src/main.kres";

/// Errors produced while reading, updating, or verifying Kres packages.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PkgError {
    Io(String),
    Parse(String),
    InvalidName(String),
    UnknownDependency {
        name: String,
    },
    MissingLockfile {
        dir: String,
    },
    MissingLockEntry {
        name: String,
    },
    LockMismatch {
        name: String,
        expected: String,
        actual: String,
    },
    GitFailed {
        name: String,
        msg: String,
    },
}

impl fmt::Display for PkgError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Io(msg) => write!(f, "io error: {msg}"),
            Self::Parse(msg) => write!(f, "parse error: {msg}"),
            Self::InvalidName(name) => write!(f, "invalid package name `{name}`"),
            Self::UnknownDependency { name } => write!(f, "unknown dependency `{name}`"),
            Self::MissingLockfile { dir } => write!(f, "missing `{LOCK_FILE}` in `{dir}`"),
            Self::MissingLockEntry { name } => {
                write!(f, "dependency `{name}` missing from `{LOCK_FILE}`")
            }
            Self::LockMismatch {
                name,
                expected,
                actual,
            } => write!(
                f,
                "sha256 mismatch for `{name}`: lockfile expects {expected}, found {actual}"
            ),
            Self::GitFailed { name, msg } => {
                write!(f, "failed to fetch git dependency `{name}`: {msg}")
            }
        }
    }
}

impl std::error::Error for PkgError {}

/// Source location for a declared dependency in `kres.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DependencySpec {
    Path { path: String },
    Git { git: String, rev: Option<String> },
}

/// Parsed representation of `kres.toml`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Manifest {
    pub name: String,
    pub version: String,
    pub entry: String,
    pub dependencies: BTreeMap<String, DependencySpec>,
}

/// Single locked dependency record in `kres.lock`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct LockEntry {
    pub name: String,
    pub source: DependencySpec,
    pub sha256: String,
}

/// Parsed representation of `kres.lock`.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct Lockfile {
    pub version: u32,
    pub packages: BTreeMap<String, LockEntry>,
}

impl Manifest {
    /// Creates a new manifest with default version `0.1.0` and entry `src/main.kres`.
    #[must_use]
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            version: "0.1.0".to_string(),
            entry: DEFAULT_ENTRY.to_string(),
            dependencies: BTreeMap::new(),
        }
    }
}

fn validate_pkg_name(name: &str) -> Result<(), PkgError> {
    if name.is_empty()
        || !name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'-' || b == b'_')
    {
        return Err(PkgError::InvalidName(name.to_string()));
    }
    Ok(())
}

fn strip_toml_comment(line: &str) -> &str {
    let bytes = line.as_bytes();
    let mut in_str = false;
    let mut esc = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b'#' {
            return &line[..i];
        }
    }
    line
}

fn unquote_toml_string(raw: &str, line_no: usize) -> Result<String, PkgError> {
    let s = raw.trim();
    if !(s.starts_with('"') && s.ends_with('"') && s.len() >= 2) {
        return Err(PkgError::Parse(format!(
            "line {line_no}: expected quoted string, got `{s}`"
        )));
    }
    let inner = &s[1..s.len() - 1];
    let mut out = String::with_capacity(inner.len());
    let mut chars = inner.chars();
    while let Some(c) = chars.next() {
        if c == '\\' {
            match chars.next() {
                Some('"') => out.push('"'),
                Some('\\') => out.push('\\'),
                Some('n') => out.push('\n'),
                Some('r') => out.push('\r'),
                Some('t') => out.push('\t'),
                Some(other) => {
                    return Err(PkgError::Parse(format!(
                        "line {line_no}: unsupported escape `\\{other}`"
                    )));
                }
                None => {
                    return Err(PkgError::Parse(format!(
                        "line {line_no}: trailing backslash in string"
                    )));
                }
            }
        } else {
            out.push(c);
        }
    }
    Ok(out)
}

fn escape_toml_string(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for c in s.chars() {
        match c {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            other => out.push(other),
        }
    }
    out
}

fn split_top_level_commas(s: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let mut in_str = false;
    let mut esc = false;
    for (i, b) in s.bytes().enumerate() {
        if in_str {
            if esc {
                esc = false;
            } else if b == b'\\' {
                esc = true;
            } else if b == b'"' {
                in_str = false;
            }
        } else if b == b'"' {
            in_str = true;
        } else if b == b',' {
            parts.push(&s[start..i]);
            start = i + 1;
        }
    }
    parts.push(&s[start..]);
    parts
}

fn split_key_value(line: &str, line_no: usize) -> Result<(&str, &str), PkgError> {
    let Some((k, v)) = line.split_once('=') else {
        return Err(PkgError::Parse(format!(
            "line {line_no}: expected `key = value`, got `{line}`"
        )));
    };
    let key = k.trim();
    if key.is_empty() {
        return Err(PkgError::Parse(format!("line {line_no}: empty key")));
    }
    Ok((key, v.trim()))
}

fn parse_dep_spec(raw: &str, line_no: usize) -> Result<DependencySpec, PkgError> {
    let s = raw.trim();
    if !(s.starts_with('{') && s.ends_with('}')) {
        return Err(PkgError::Parse(format!(
            "line {line_no}: expected inline table `{{ path = \"...\" }}` or `{{ git = \"...\" }}`, got `{s}`"
        )));
    }
    let inner = s[1..s.len() - 1].trim();
    let mut path_val: Option<String> = None;
    let mut git_val: Option<String> = None;
    let mut rev_val: Option<String> = None;

    for part in split_top_level_commas(inner) {
        let p = part.trim();
        if p.is_empty() {
            continue;
        }
        let (k, v) = split_key_value(p, line_no)?;
        let val = unquote_toml_string(v, line_no)?;
        match k {
            "path" => path_val = Some(val),
            "git" => git_val = Some(val),
            "rev" => rev_val = Some(val),
            other => {
                return Err(PkgError::Parse(format!(
                    "line {line_no}: unknown dependency key `{other}`"
                )));
            }
        }
    }

    match (path_val, git_val) {
        (Some(path), None) => {
            if rev_val.is_some() {
                return Err(PkgError::Parse(format!(
                    "line {line_no}: `rev` is only valid with `git` dependencies"
                )));
            }
            Ok(DependencySpec::Path { path })
        }
        (None, Some(git)) => Ok(DependencySpec::Git { git, rev: rev_val }),
        (Some(_), Some(_)) => Err(PkgError::Parse(format!(
            "line {line_no}: dependency cannot specify both `path` and `git`"
        ))),
        (None, None) => Err(PkgError::Parse(format!(
            "line {line_no}: dependency must specify `path` or `git`"
        ))),
    }
}

/// Parses a `kres.toml` manifest string into a [`Manifest`].
pub fn parse_manifest(src: &str) -> Result<Manifest, PkgError> {
    #[derive(Clone, Copy, PartialEq, Eq)]
    enum Section {
        None,
        Package,
        Dependencies,
    }

    let mut section = Section::None;
    let mut name: Option<String> = None;
    let mut version = "0.1.0".to_string();
    let mut entry = DEFAULT_ENTRY.to_string();
    let mut dependencies = BTreeMap::new();

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line.starts_with('[') && line.ends_with(']') {
            let header = line[1..line.len() - 1].trim();
            section = match header {
                "package" => Section::Package,
                "dependencies" => Section::Dependencies,
                other => {
                    return Err(PkgError::Parse(format!(
                        "line {line_no}: unknown section `[{other}]`"
                    )));
                }
            };
            continue;
        }

        let (key, val) = split_key_value(line, line_no)?;
        match section {
            Section::None => {
                return Err(PkgError::Parse(format!(
                    "line {line_no}: key `{key}` appears outside a section"
                )));
            }
            Section::Package => {
                let s = unquote_toml_string(val, line_no)?;
                match key {
                    "name" => name = Some(s),
                    "version" => version = s,
                    "entry" => entry = s,
                    other => {
                        return Err(PkgError::Parse(format!(
                            "line {line_no}: unknown `[package]` key `{other}`"
                        )));
                    }
                }
            }
            Section::Dependencies => {
                validate_pkg_name(key)?;
                let spec = parse_dep_spec(val, line_no)?;
                dependencies.insert(key.to_string(), spec);
            }
        }
    }

    let name = name.ok_or_else(|| PkgError::Parse("missing `[package] name`".into()))?;
    validate_pkg_name(&name)?;

    Ok(Manifest {
        name,
        version,
        entry,
        dependencies,
    })
}

/// Emits canonical deterministic TOML for a [`Manifest`].
#[must_use]
pub fn emit_manifest(m: &Manifest) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "[package]");
    let _ = writeln!(out, "name = \"{}\"", escape_toml_string(&m.name));
    let _ = writeln!(out, "version = \"{}\"", escape_toml_string(&m.version));
    let _ = writeln!(out, "entry = \"{}\"", escape_toml_string(&m.entry));
    if !m.dependencies.is_empty() {
        out.push('\n');
        let _ = writeln!(out, "[dependencies]");
        for (dep, spec) in &m.dependencies {
            match spec {
                DependencySpec::Path { path } => {
                    let _ = writeln!(
                        out,
                        "{dep} = {{ path = \"{}\" }}",
                        escape_toml_string(path)
                    );
                }
                DependencySpec::Git { git, rev } => {
                    if let Some(r) = rev {
                        let _ = writeln!(
                            out,
                            "{dep} = {{ git = \"{}\", rev = \"{}\" }}",
                            escape_toml_string(git),
                            escape_toml_string(r)
                        );
                    } else {
                        let _ = writeln!(
                            out,
                            "{dep} = {{ git = \"{}\" }}",
                            escape_toml_string(git)
                        );
                    }
                }
            }
        }
    }
    out
}

fn finalize_lock_entry(
    name: Option<String>,
    path: Option<String>,
    git: Option<String>,
    rev: Option<String>,
    sha256: Option<String>,
    out: &mut BTreeMap<String, LockEntry>,
) -> Result<(), PkgError> {
    let name = name.ok_or_else(|| PkgError::Parse("`[[package]]` entry missing `name`".into()))?;
    let sha256 =
        sha256.ok_or_else(|| PkgError::Parse(format!("lock entry `{name}` missing `sha256`")))?;
    let source = match (path, git) {
        (Some(p), None) => DependencySpec::Path { path: p },
        (None, Some(g)) => DependencySpec::Git { git: g, rev },
        _ => {
            return Err(PkgError::Parse(format!(
                "lock entry `{name}` must specify exactly one of `path` or `git`"
            )));
        }
    };
    out.insert(
        name.clone(),
        LockEntry {
            name,
            source,
            sha256,
        },
    );
    Ok(())
}

/// Parses a `kres.lock` lockfile string into a [`Lockfile`].
pub fn parse_lockfile(src: &str) -> Result<Lockfile, PkgError> {
    let mut version = 1u32;
    let mut packages = BTreeMap::new();
    let mut in_pkg = false;
    let mut cur_name: Option<String> = None;
    let mut cur_path: Option<String> = None;
    let mut cur_git: Option<String> = None;
    let mut cur_rev: Option<String> = None;
    let mut cur_sha: Option<String> = None;

    for (idx, raw_line) in src.lines().enumerate() {
        let line_no = idx + 1;
        let line = strip_toml_comment(raw_line).trim();
        if line.is_empty() {
            continue;
        }
        if line == "[[package]]" {
            if in_pkg {
                finalize_lock_entry(
                    cur_name.take(),
                    cur_path.take(),
                    cur_git.take(),
                    cur_rev.take(),
                    cur_sha.take(),
                    &mut packages,
                )?;
            }
            in_pkg = true;
            continue;
        }

        let (key, val) = split_key_value(line, line_no)?;
        if !in_pkg {
            if key == "version" {
                version = val.parse::<u32>().map_err(|_| {
                    PkgError::Parse(format!("line {line_no}: invalid lockfile version `{val}`"))
                })?;
                continue;
            }
            return Err(PkgError::Parse(format!(
                "line {line_no}: unexpected top-level key `{key}` in `{LOCK_FILE}`"
            )));
        }

        let s = unquote_toml_string(val, line_no)?;
        match key {
            "name" => cur_name = Some(s),
            "path" => cur_path = Some(s),
            "git" => cur_git = Some(s),
            "rev" => cur_rev = Some(s),
            "sha256" => cur_sha = Some(s),
            other => {
                return Err(PkgError::Parse(format!(
                    "line {line_no}: unknown lockfile key `{other}`"
                )));
            }
        }
    }

    if in_pkg {
        finalize_lock_entry(
            cur_name.take(),
            cur_path.take(),
            cur_git.take(),
            cur_rev.take(),
            cur_sha.take(),
            &mut packages,
        )?;
    }

    Ok(Lockfile { version, packages })
}

/// Emits canonical deterministic TOML for a [`Lockfile`].
#[must_use]
pub fn emit_lockfile(lock: &Lockfile) -> String {
    let mut out = String::new();
    let _ = writeln!(out, "# Generated by kresc pkg lock. Do not edit manually.");
    let _ = writeln!(out, "version = {}", lock.version.max(1));
    for entry in lock.packages.values() {
        out.push('\n');
        let _ = writeln!(out, "[[package]]");
        let _ = writeln!(out, "name = \"{}\"", escape_toml_string(&entry.name));
        match &entry.source {
            DependencySpec::Path { path } => {
                let _ = writeln!(out, "path = \"{}\"", escape_toml_string(path));
            }
            DependencySpec::Git { git, rev } => {
                let _ = writeln!(out, "git = \"{}\"", escape_toml_string(git));
                if let Some(r) = rev {
                    let _ = writeln!(out, "rev = \"{}\"", escape_toml_string(r));
                }
            }
        }
        let _ = writeln!(out, "sha256 = \"{}\"", escape_toml_string(&entry.sha256));
    }
    out
}

fn hex_encode(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn collect_kres_files(root: &Path, dir: &Path, out: &mut Vec<(String, PathBuf)>) -> Result<(), PkgError> {
    let entries = fs::read_dir(dir)
        .map_err(|e| PkgError::Io(format!("read_dir `{}`: {e}", dir.display())))?;
    for entry in entries {
        let entry = entry.map_err(|e| PkgError::Io(format!("dir entry `{}`: {e}", dir.display())))?;
        let path = entry.path();
        let file_name = entry.file_name();
        if path.is_dir() {
            if file_name == ".git" || file_name == "target" {
                continue;
            }
            collect_kres_files(root, &path, out)?;
        } else if path.extension().and_then(|s| s.to_str()) == Some("kres") {
            let rel = path
                .strip_prefix(root)
                .map_err(|e| PkgError::Io(format!("strip_prefix `{}`: {e}", path.display())))?;
            let rel_norm = rel
                .components()
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/");
            out.push((rel_norm, path));
        }
    }
    Ok(())
}

/// Computes a deterministic SHA-256 hex digest over every `.kres` file in `dir`
/// in lexicographically sorted relative-path order.
pub fn hash_package_dir(dir: &Path) -> Result<String, PkgError> {
    if !dir.is_dir() {
        return Err(PkgError::Io(format!(
            "package directory does not exist: `{}`",
            dir.display()
        )));
    }
    let mut files = Vec::new();
    collect_kres_files(dir, dir, &mut files)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));

    let mut records = Vec::with_capacity(files.len());
    for (rel, full_path) in &files {
        let data = fs::read(full_path)
            .map_err(|e| PkgError::Io(format!("read `{}`: {e}", full_path.display())))?;
        let file_digest = sha256_slices(&[&data]);
        let mut line = Vec::with_capacity(rel.len() + 1 + 64 + 1);
        line.extend_from_slice(rel.as_bytes());
        line.push(0);
        line.extend_from_slice(hex_encode(&file_digest).as_bytes());
        line.push(b'\n');
        records.push(line);
    }

    let slices: Vec<&[u8]> = records.iter().map(Vec::as_slice).collect();
    Ok(hex_encode(&sha256_slices(&slices)))
}

/// Walks upward from `start` to find the nearest directory containing `kres.toml`.
#[must_use]
pub fn find_manifest_dir(start: &Path) -> Option<PathBuf> {
    let mut cur = if start.is_file() {
        start.parent()
    } else {
        Some(start)
    };
    while let Some(dir) = cur {
        if dir.join(MANIFEST_FILE).is_file() {
            return Some(dir.to_path_buf());
        }
        cur = dir.parent();
    }
    None
}

/// Reads and parses `<project_dir>/kres.toml`.
pub fn load_manifest(project_dir: &Path) -> Result<Manifest, PkgError> {
    let path = project_dir.join(MANIFEST_FILE);
    let src = fs::read_to_string(&path)
        .map_err(|e| PkgError::Io(format!("read `{}`: {e}", path.display())))?;
    parse_manifest(&src)
}

/// Reads and parses `<project_dir>/kres.lock`.
pub fn load_lockfile(project_dir: &Path) -> Result<Lockfile, PkgError> {
    let path = project_dir.join(LOCK_FILE);
    if !path.is_file() {
        return Err(PkgError::MissingLockfile {
            dir: project_dir.display().to_string(),
        });
    }
    let src = fs::read_to_string(&path)
        .map_err(|e| PkgError::Io(format!("read `{}`: {e}", path.display())))?;
    parse_lockfile(&src)
}

fn write_manifest(project_dir: &Path, m: &Manifest) -> Result<(), PkgError> {
    let path = project_dir.join(MANIFEST_FILE);
    fs::write(&path, emit_manifest(m))
        .map_err(|e| PkgError::Io(format!("write `{}`: {e}", path.display())))
}

fn write_lockfile(project_dir: &Path, lock: &Lockfile) -> Result<(), PkgError> {
    let path = project_dir.join(LOCK_FILE);
    fs::write(&path, emit_lockfile(lock))
        .map_err(|e| PkgError::Io(format!("write `{}`: {e}", path.display())))
}

/// Scaffolds `kres.toml` and `src/main.kres` in `dir`.
pub fn init_package(dir: &Path, name: &str) -> Result<(), PkgError> {
    validate_pkg_name(name)?;
    let manifest_path = dir.join(MANIFEST_FILE);
    if manifest_path.exists() {
        return Err(PkgError::Io(format!(
            "`{}` already exists",
            manifest_path.display()
        )));
    }
    let src_dir = dir.join("src");
    fs::create_dir_all(&src_dir)
        .map_err(|e| PkgError::Io(format!("create_dir_all `{}`: {e}", src_dir.display())))?;
    let manifest = Manifest::new(name);
    write_manifest(dir, &manifest)?;

    let entry_path = dir.join(DEFAULT_ENTRY);
    if !entry_path.exists() {
        let template = format!(
            "cap stdout : Stdout\n\nout-write of \"hello from {name}\\n\" via stdout\n"
        );
        fs::write(&entry_path, template)
            .map_err(|e| PkgError::Io(format!("write `{}`: {e}", entry_path.display())))?;
    }
    Ok(())
}

fn fetch_git_dep(
    project_dir: &Path,
    name: &str,
    url: &str,
    rev: Option<&str>,
) -> Result<PathBuf, PkgError> {
    let target = project_dir.join(DEPS_DIR).join(name);
    if !target.exists() {
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent)
                .map_err(|e| PkgError::Io(format!("create_dir_all `{}`: {e}", parent.display())))?;
        }
        let status = Command::new("git")
            .args(["clone", "--quiet", url])
            .arg(&target)
            .status()
            .map_err(|e| PkgError::GitFailed {
                name: name.to_string(),
                msg: format!("could not invoke `git`: {e}"),
            })?;
        if !status.success() {
            return Err(PkgError::GitFailed {
                name: name.to_string(),
                msg: format!("`git clone` exited with status {status}"),
            });
        }
    }
    if let Some(r) = rev {
        let status = Command::new("git")
            .arg("-C")
            .arg(&target)
            .args(["checkout", "--quiet", r])
            .status()
            .map_err(|e| PkgError::GitFailed {
                name: name.to_string(),
                msg: format!("could not invoke `git checkout`: {e}"),
            })?;
        if !status.success() {
            return Err(PkgError::GitFailed {
                name: name.to_string(),
                msg: format!("`git checkout {r}` exited with status {status}"),
            });
        }
    }
    Ok(target)
}

fn dep_dir_without_fetch(project_dir: &Path, name: &str, spec: &DependencySpec) -> PathBuf {
    match spec {
        DependencySpec::Path { path } => {
            let p = Path::new(path);
            if p.is_absolute() {
                p.to_path_buf()
            } else {
                project_dir.join(p)
            }
        }
        DependencySpec::Git { .. } => project_dir.join(DEPS_DIR).join(name),
    }
}

/// Adds or updates a local `path` dependency in `kres.toml` and refreshes `kres.lock`.
pub fn add_path_dependency(
    project_dir: &Path,
    dep_name: &str,
    dep_path: &str,
) -> Result<LockEntry, PkgError> {
    validate_pkg_name(dep_name)?;
    let mut manifest = load_manifest(project_dir)?;
    let spec = DependencySpec::Path {
        path: dep_path.to_string(),
    };
    let resolved = dep_dir_without_fetch(project_dir, dep_name, &spec);
    let sha256 = hash_package_dir(&resolved)?;
    manifest.dependencies.insert(dep_name.to_string(), spec.clone());
    write_manifest(project_dir, &manifest)?;

    let mut lock = load_lockfile(project_dir).unwrap_or(Lockfile {
        version: 1,
        packages: BTreeMap::new(),
    });
    let entry = LockEntry {
        name: dep_name.to_string(),
        source: spec,
        sha256,
    };
    lock.version = 1;
    lock.packages.insert(dep_name.to_string(), entry.clone());
    write_lockfile(project_dir, &lock)?;
    Ok(entry)
}

/// Adds or updates a `git` dependency in `kres.toml`, fetches it with `git` if available,
/// and records its content SHA-256 in `kres.lock`.
pub fn add_git_dependency(
    project_dir: &Path,
    dep_name: &str,
    url: &str,
    rev: Option<&str>,
) -> Result<LockEntry, PkgError> {
    validate_pkg_name(dep_name)?;
    let mut manifest = load_manifest(project_dir)?;
    let spec = DependencySpec::Git {
        git: url.to_string(),
        rev: rev.map(str::to_string),
    };
    let resolved = fetch_git_dep(project_dir, dep_name, url, rev)?;
    let sha256 = hash_package_dir(&resolved)?;
    manifest.dependencies.insert(dep_name.to_string(), spec.clone());
    write_manifest(project_dir, &manifest)?;

    let mut lock = load_lockfile(project_dir).unwrap_or(Lockfile {
        version: 1,
        packages: BTreeMap::new(),
    });
    let entry = LockEntry {
        name: dep_name.to_string(),
        source: spec,
        sha256,
    };
    lock.version = 1;
    lock.packages.insert(dep_name.to_string(), entry.clone());
    write_lockfile(project_dir, &lock)?;
    Ok(entry)
}

/// Recomputes SHA-256 digests for all dependencies in `kres.toml` and writes `kres.lock`.
pub fn generate_lock(project_dir: &Path) -> Result<Lockfile, PkgError> {
    let manifest = load_manifest(project_dir)?;
    let mut packages = BTreeMap::new();
    for (name, spec) in &manifest.dependencies {
        let dir = match spec {
            DependencySpec::Path { .. } => dep_dir_without_fetch(project_dir, name, spec),
            DependencySpec::Git { git, rev } => {
                let existing = project_dir.join(DEPS_DIR).join(name);
                if existing.is_dir() {
                    existing
                } else {
                    fetch_git_dep(project_dir, name, git, rev.as_deref())?
                }
            }
        };
        let sha256 = hash_package_dir(&dir)?;
        packages.insert(
            name.clone(),
            LockEntry {
                name: name.clone(),
                source: spec.clone(),
                sha256,
            },
        );
    }
    let lock = Lockfile {
        version: 1,
        packages,
    };
    write_lockfile(project_dir, &lock)?;
    Ok(lock)
}

/// Verifies every dependency in `kres.toml` against its recorded SHA-256 digest in `kres.lock`.
/// Fails closed if `kres.lock` is missing, incomplete, or any file digest differs.
pub fn verify_lock(project_dir: &Path) -> Result<Lockfile, PkgError> {
    let manifest = load_manifest(project_dir)?;
    let lock = load_lockfile(project_dir)?;
    for (name, spec) in &manifest.dependencies {
        let locked = lock
            .packages
            .get(name)
            .ok_or_else(|| PkgError::MissingLockEntry { name: name.clone() })?;
        let dir = dep_dir_without_fetch(project_dir, name, spec);
        let actual = hash_package_dir(&dir)?;
        if actual != locked.sha256 {
            return Err(PkgError::LockMismatch {
                name: name.clone(),
                expected: locked.sha256.clone(),
                actual,
            });
        }
    }
    Ok(lock)
}

/// Resolves a dependency directory from `kres.toml`, failing closed on SHA-256 mismatch
/// whenever `kres.lock` is present.
pub fn resolve_dependency_dir(project_dir: &Path, pkg_name: &str) -> Result<PathBuf, PkgError> {
    let manifest = load_manifest(project_dir)?;
    let spec = manifest
        .dependencies
        .get(pkg_name)
        .ok_or_else(|| PkgError::UnknownDependency {
            name: pkg_name.to_string(),
        })?;
    let dir = dep_dir_without_fetch(project_dir, pkg_name, spec);
    if project_dir.join(LOCK_FILE).is_file() {
        let lock = load_lockfile(project_dir)?;
        let locked = lock.packages.get(pkg_name).ok_or_else(|| {
            PkgError::MissingLockEntry {
                name: pkg_name.to_string(),
            }
        })?;
        let actual = hash_package_dir(&dir)?;
        if actual != locked.sha256 {
            return Err(PkgError::LockMismatch {
                name: pkg_name.to_string(),
                expected: locked.sha256.clone(),
                actual,
            });
        }
    }
    Ok(dir)
}

/// Formats the resolved dependency list and SHA-256 hashes for `kresc pkg list`.
pub fn format_dependency_list(project_dir: &Path) -> Result<String, PkgError> {
    let manifest = load_manifest(project_dir)?;
    let lock = if project_dir.join(LOCK_FILE).is_file() {
        Some(load_lockfile(project_dir)?)
    } else {
        None
    };

    let mut out = String::new();
    let _ = writeln!(out, "{} v{}", manifest.name, manifest.version);
    if manifest.dependencies.is_empty() {
        let _ = writeln!(out, "  (no dependencies)");
        return Ok(out);
    }

    let len = manifest.dependencies.len();
    for (idx, (name, spec)) in manifest.dependencies.iter().enumerate() {
        let branch = if idx + 1 == len { "└──" } else { "├──" };
        let src_desc = match spec {
            DependencySpec::Path { path } => format!("path:{path}"),
            DependencySpec::Git { git, rev } => match rev {
                Some(r) => format!("git:{git}#{r}"),
                None => format!("git:{git}"),
            },
        };
        let hash_desc = match lock.as_ref().and_then(|l| l.packages.get(name)) {
            Some(entry) => format!("sha256:{}", entry.sha256),
            None => "unlocked".to_string(),
        };
        let _ = writeln!(out, "{branch} {name} ({src_desc}) [{hash_desc}]");
    }
    Ok(out)
}
