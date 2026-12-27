#![forbid(unsafe_code)]

use std::fmt;

/// Shared runtime error type for Rust routines emitted by `kres-lang`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoutineError {
    Aborted,
    PoolFull,
    Arena(kres_arena::ArenaError),
    FuelExhausted,
    Net(kres_env::NetError),
    Wal(kres_wal::WalError),
    MathOverflow,
    DivisionByZero,
    BoundsViolation,
}

impl fmt::Display for RoutineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RoutineError::Aborted => f.write_str("routine aborted"),
            RoutineError::PoolFull => f.write_str("fixed pool full"),
            RoutineError::Arena(e) => write!(f, "arena error: {e:?}"),
            RoutineError::FuelExhausted => f.write_str("step fuel exhausted"),
            RoutineError::Net(e) => write!(f, "network error: {e:?}"),
            RoutineError::Wal(e) => write!(f, "wal error: {e:?}"),
            RoutineError::MathOverflow => f.write_str("arithmetic overflow"),
            RoutineError::DivisionByZero => f.write_str("division by zero"),
            RoutineError::BoundsViolation => f.write_str("arena bounds violation"),
        }
    }
}

impl std::error::Error for RoutineError {}

impl From<kres_arena::ArenaError> for RoutineError {
    fn from(e: kres_arena::ArenaError) -> Self {
        Self::Arena(e)
    }
}

impl From<kres_arena::FuelExhausted> for RoutineError {
    fn from(_: kres_arena::FuelExhausted) -> Self {
        Self::FuelExhausted
    }
}

impl From<kres_env::NetError> for RoutineError {
    fn from(e: kres_env::NetError) -> Self {
        Self::Net(e)
    }
}

impl From<kres_wal::WalError> for RoutineError {
    fn from(e: kres_wal::WalError) -> Self {
        Self::Wal(e)
    }
}

/// Explicit logging capability (`via log: Logger`) wired to `out-log`.
pub trait Logger {
    fn log(&mut self, msg: &str);
}

/// In-memory logger useful for deterministic tests and diagnostics.
#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BufferLogger {
    pub entries: Vec<String>,
}

impl Logger for BufferLogger {
    fn log(&mut self, msg: &str) {
        self.entries.push(msg.to_string());
    }
}

/// Standalone Rust source defining `RoutineError`, `Logger`, and `BufferLogger`
/// for compiling emitted Rust snippets without external crates.
pub const STANDALONE_RUNTIME_RS: &str = r#"
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RoutineError {
    Aborted,
    PoolFull,
    FuelExhausted,
    MathOverflow,
    DivisionByZero,
    BoundsViolation,
}

impl std::fmt::Display for RoutineError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for RoutineError {}

pub trait Logger {
    fn log(&mut self, msg: &str);
}

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct BufferLogger {
    pub entries: Vec<String>,
}

impl Logger for BufferLogger {
    fn log(&mut self, msg: &str) {
        self.entries.push(msg.to_string());
    }
}
"#;
