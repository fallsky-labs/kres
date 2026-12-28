#![forbid(unsafe_code)]

use std::fmt;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Case {
    /// Bare `x` — Actor / Step Fuel driving execution
    Nominative,
    /// `!x` — Direct mutable target or linear consumer
    Accusative,
    /// `of x` — Read-only view, literal, or negated absence
    Genitive,
    /// `from x` — Primary read-only source (disambiguates dual read-only calls)
    AblativeFrom,
    /// `against x` — Secondary read-only comparison input
    AblativeAgainst,
    /// `to x` — Output sink / destination binding
    Dative,
    /// `via x` — Explicit hardware capability (`BlockStore`, `Transport`, `Logger`, `Stdout`, `Process`, `Args`, `Fs`)
    Instrumental,
    /// `in x` — Memory container (`PingPongArena`, `FixedPool`, `Arena`)
    Locative,
    /// `@x` — Direct signal target (`PeerId`)
    Vocative,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResourceClass {
    Cap,
    Live,
    Raw,
    Pack,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ValueType {
    BlockStore,
    Transport,
    Logger,
    Fuel,
    PingPongArena,
    FixedPool,
    Controller,
    Wal,
    Key16,
    Bytes,
    BytesMut,
    U64,
    F64,
    PeerId,
    Telemetry,
    Decision,
    Ticket,
    Handle,
    OptRaw,
    // x64 bare-metal capability/resource types
    Stdout,
    Process,
    Arena,
    Key,
    Args,
    Fs,
    Fd,
    Net,
    Sock,
    Ptr,
    Clock,
    Slice,
    Rng,
    Epoll,
    EpollFd,
    Ffi,
    DynLib,
}

impl ValueType {
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "BlockStore" => Some(Self::BlockStore),
            "Transport" => Some(Self::Transport),
            "Logger" => Some(Self::Logger),
            "Fuel" => Some(Self::Fuel),
            "PingPongArena" => Some(Self::PingPongArena),
            "FixedPool" => Some(Self::FixedPool),
            "Controller" => Some(Self::Controller),
            "Wal" => Some(Self::Wal),
            "Key16" => Some(Self::Key16),
            "Bytes" => Some(Self::Bytes),
            "BytesMut" => Some(Self::BytesMut),
            "U64" => Some(Self::U64),
            "F64" => Some(Self::F64),
            "PeerId" => Some(Self::PeerId),
            "Telemetry" => Some(Self::Telemetry),
            "Decision" => Some(Self::Decision),
            "Ticket" => Some(Self::Ticket),
            "Handle" => Some(Self::Handle),
            "OptRaw" => Some(Self::OptRaw),
            "Stdout" => Some(Self::Stdout),
            "Process" => Some(Self::Process),
            "Arena" => Some(Self::Arena),
            "Key" => Some(Self::Key),
            "Args" => Some(Self::Args),
            "Fs" => Some(Self::Fs),
            "Fd" => Some(Self::Fd),
            "Net" => Some(Self::Net),
            "Sock" => Some(Self::Sock),
            "Ptr" => Some(Self::Ptr),
            "Clock" => Some(Self::Clock),
            "Slice" => Some(Self::Slice),
            "Rng" => Some(Self::Rng),
            "Epoll" => Some(Self::Epoll),
            "EpollFd" => Some(Self::EpollFd),
            "Ffi" => Some(Self::Ffi),
            "DynLib" => Some(Self::DynLib),
            _ => None,
        }
    }

    pub fn rust_param_type(self, class: ResourceClass) -> &'static str {
        match (class, self) {
            (ResourceClass::Cap, ValueType::BlockStore) => "&mut S",
            (ResourceClass::Cap, ValueType::Transport) => "&mut T",
            (ResourceClass::Cap, ValueType::Logger) => "&mut L",
            (ResourceClass::Cap, ValueType::Fuel) => "&mut kres_arena::Fuel",
            (ResourceClass::Cap, ValueType::PingPongArena) => "&mut kres_arena::PingPongArena",
            (ResourceClass::Cap, ValueType::FixedPool) => "&mut kres_arena::FixedPool<u64>",
            (ResourceClass::Cap, ValueType::Controller) => {
                "&mut kres_iching::HomeostaticController"
            }
            (_, ValueType::Key16) => "[u8; 16]",
            (_, ValueType::Bytes) => "&[u8]",
            (_, ValueType::U64) => "u64",
            (_, ValueType::F64) => "f64",
            (_, ValueType::PeerId) => "kres_env::PeerId",
            (_, ValueType::Telemetry) => "kres_iching::LoadTelemetry",
            (_, ValueType::Ticket) => "u64",
            (_, ValueType::Handle) => "kres_arena::Handle<u64>",
            (_, ValueType::OptRaw) => "Option<u64>",
            (_, ValueType::Wal) => "kres_wal::Wal",
            (_, ValueType::BytesMut) => "&mut [u8]",
            (_, ValueType::Decision) => "kres_iching::ControlDecision",
            _ => "()",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Rem,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FieldType {
    U8,
    U32,
    U64,
}

impl FieldType {
    pub fn from_name(s: &str) -> Option<Self> {
        match s {
            "U8" => Some(Self::U8),
            "U32" => Some(Self::U32),
            "U64" => Some(Self::U64),
            _ => None,
        }
    }

    pub const fn size_bytes(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U32 => 4,
            Self::U64 => 8,
        }
    }

    pub const fn align_bytes(self) -> usize {
        self.size_bytes()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructField {
    pub line: usize,
    pub name: String,
    pub ty: FieldType,
    pub offset: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StructDef {
    pub line: usize,
    pub name: String,
    pub fields: Vec<StructField>,
    pub size: usize,
    pub align: usize,
}

impl StructDef {
    pub fn find_field(&self, name: &str) -> Option<&StructField> {
        self.fields.iter().find(|f| f.name == name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumVariant {
    pub line: usize,
    pub name: String,
    pub tag: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EnumDef {
    pub line: usize,
    pub name: String,
    pub variants: Vec<EnumVariant>,
}

impl EnumDef {
    pub fn find_variant(&self, name: &str) -> Option<&EnumVariant> {
        self.variants.iter().find(|v| v.name == name)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UseDecl {
    pub line: usize,
    pub path: String,
    pub is_std: bool,
    pub is_pkg: bool,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MatchArm {
    pub line: usize,
    pub enum_name: Option<String>,
    pub variant: String,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TestDef {
    pub line: usize,
    pub name: String,
    pub decls: Vec<Decl>,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Expr {
    Int(u64),
    Float(u64), // IEEE-754 f64 bit pattern (`to_bits()`)
    Str(Vec<u8>),
    Ident(String),
    Field {
        base: String,
        field: String,
    },
    BinOp {
        op: BinOp,
        lhs: Box<Expr>,
        rhs: Box<Expr>,
    },
    Call {
        verb: String,
        args: Vec<RoleArg>,
        line: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RoleArg {
    pub case: Case,
    pub expr: Expr,
    pub line: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct CaseSlots {
    pub nominative: Option<String>,
    pub accusative: Option<String>,
    pub accusative2: Option<String>,
    pub accusative_field: Option<String>,
    pub genitive: Option<Expr>,
    pub extra_genitives: Vec<Expr>,
    pub from: Option<Expr>,
    pub against: Option<Expr>,
    pub dative: Option<String>,
    pub dative2: Option<String>,
    pub instrumental: Option<String>,
    pub extra_instrumentals: Vec<String>,
    pub locative: Option<String>,
    pub vocative: Option<String>,
    pub invariant: Option<Expr>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Decl {
    pub line: usize,
    pub class: ResourceClass,
    pub name: String,
    pub ty: ValueType,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FnParams {
    /// First read-only `U64` input (`of` or `from`) -> x64 `rdi`
    pub in_param: Option<(String, usize)>,
    /// Second read-only `U64` input (`against` or second `of`) -> x64 `r8`
    pub in2_param: Option<(String, usize)>,
    /// Mutable `U64` in-out (`!x`) -> x64 `rsi`, returned in `rdx`
    pub mut_param: Option<(String, usize)>,
    /// Return slot (`to y`) -> x64 `rax`
    pub out_param: Option<(String, usize)>,
    /// Capability parameter (`via cap: Stdout | Process | Logger | ...`)
    pub via_cap: Option<(String, ValueType, usize)>,
    /// Additional capability parameters (`via s : Stdout via p : Process ...`)
    pub extra_via_caps: Vec<(String, ValueType, usize)>,
    /// Arena capability (`in arena: Arena | PingPongArena`)
    pub arena_cap: Option<(String, ValueType, usize)>,
    /// Fuel capability (`fuel: Fuel`)
    pub fuel_cap: Option<(String, usize)>,
}

#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct FnContracts {
    pub no_trap: bool,
    pub associative: bool,
    pub identity: Option<u64>,
    pub requires: Vec<Expr>,
    pub ensures: Vec<Expr>,
}

impl FnContracts {
    pub fn has_any(&self) -> bool {
        self.no_trap
            || self.associative
            || self.identity.is_some()
            || !self.requires.is_empty()
            || !self.ensures.is_empty()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FnDef {
    pub line: usize,
    pub name: String,
    pub ring: Option<u8>,
    pub params: FnParams,
    pub contracts: FnContracts,
    pub local_decls: Vec<Decl>,
    pub body: Vec<Stmt>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Stmt {
    VerbCall {
        line: usize,
        verb: String,
        cases: Box<CaseSlots>,
        body: Option<Vec<Stmt>>,
    },
    If {
        line: usize,
        cond: Expr,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    IfNo {
        line: usize,
        target: String,
        then_body: Vec<Stmt>,
        else_body: Vec<Stmt>,
    },
    Match {
        line: usize,
        subject: Expr,
        arms: Vec<MatchArm>,
    },
    Assert {
        line: usize,
        expr: Expr,
    },
    Abort {
        line: usize,
    },
    Break {
        line: usize,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Program {
    pub arena_size: Option<u64>,
    pub uses: Vec<UseDecl>,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub decls: Vec<Decl>,
    pub fns: Vec<FnDef>,
    pub tests: Vec<TestDef>,
    pub stmts: Vec<Stmt>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CompileError {
    Lex { line: usize, msg: String },
    Parse { line: usize, msg: String },
    DuplicateCase { line: usize, case: Case },
    MultipleVerbs { line: usize, first: String, second: String },
    MissingVerb { line: usize },
    UnknownVerb { line: usize, verb: String },
    UnknownType { line: usize, ty: String },
    UnknownStruct { line: usize, name: String },
    UnknownField { line: usize, struct_name: String, field: String },
    DuplicateStruct { line: usize, name: String },
    DuplicateField { line: usize, struct_name: String, field: String },
    UndefinedIdent { line: usize, name: String },
    DuplicateBinding { line: usize, name: String },
    ReservedVerb { line: usize, name: String },
    CapDeclInFn { line: usize, name: String },
    MissingCase { line: usize, verb: String, case: Case },
    UnexpectedCase { line: usize, verb: String, case: Case },
    TypeMismatch { line: usize, case: Case, expected: &'static str, found: String },
    DoubleNegation { line: usize },
    WriteToNegatedAbsence { line: usize, name: String },
    NonOptionalIfNo { line: usize, name: String, found: ValueType },
    AliasedArgs { line: usize, name: String },
    InvalidArenaState { line: usize, verb: String, name: String, expected: &'static str },
    UseAfterConsume { line: usize, name: String },
    ResourceLocked { line: usize, name: String },
    ConditionalLiveConsume { line: usize, name: String },
    OrphanedLiveResource { line: usize, name: String },
    SlotTableFull { line: usize },
    RecursionCycle { line: usize, cycle: Vec<String> },
    RingViolation {
        line: usize,
        fn_name: String,
        allowed_ring: u8,
        required_ring: u8,
    },
    StackBudgetExceeded { max_depth: usize, max_stack_bytes: usize },
    UnsupportedInBackend { line: usize, backend: &'static str, feature: String },
    BreakOutsideLoop { line: usize },
    ImportCycle { line: usize, cycle: Vec<String> },
    ImportNotFound { line: usize, path: String },
    DuplicateEnum { line: usize, name: String },
    DuplicateVariant { line: usize, enum_name: String, variant: String },
    UnknownEnum { line: usize, name: String },
    UnknownVariant { line: usize, enum_name: String, variant: String },
    NonExhaustiveMatch { line: usize, enum_name: String, missing: Vec<String> },
    DuplicateMatchArm { line: usize, enum_name: String, variant: String },
}

impl fmt::Display for CompileError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

impl std::error::Error for CompileError {}
