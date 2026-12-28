#![forbid(unsafe_code)]

use crate::ast::{BinOp, Decl, EnumDef, FnParams, ResourceClass, StructDef, ValueType};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ArenaState {
    Idle,
    StandbyFlushing,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CallGraphStats {
    pub fn_count: usize,
    pub max_call_depth: usize,
    pub max_stack_bytes: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrExpr {
    Int(u64),
    Float(u64), // IEEE-754 f64 bit pattern (`to_bits()`)
    Str(Vec<u8>),
    Var {
        name: String,
        ty: ValueType,
    },
    BinOp {
        op: BinOp,
        lhs: Box<IrExpr>,
        rhs: Box<IrExpr>,
        ty: ValueType,
    },
    UserCallExpr {
        verb: String,
        in_arg: Option<Box<IrExpr>>,
        in2_arg: Option<Box<IrExpr>>,
        mut_arg: Option<String>,
        via_cap: Option<String>,
        arena_cap: Option<String>,
        fuel_cap: Option<String>,
    },
    BuiltinDiff {
        lhs: Box<IrExpr>,
        rhs: Box<IrExpr>,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum IrStmt {
    // ---- Rust / Kres Runtime Verbs ----
    BootWal {
        fuel: String,
        key: IrExpr,
        storage: String,
        out: String,
    },
    AddAppend {
        fuel: String,
        wal: String,
        payload: IrExpr,
        storage: String,
        out: Option<String>,
    },
    SealCommit {
        fuel: String,
        wal: String,
        storage: String,
        out: Option<String>,
    },
    SealClose {
        target: String,
    },
    WipeSecret {
        target: String,
    },
    AllocBytes {
        arena: String,
        len: IrExpr,
        out: String,
    },
    SwapArena {
        arena: String,
    },
    WipeStandby {
        arena: String,
    },
    AllocSlot {
        pool: String,
        item: String,
        out: String,
    },
    FreeSlot {
        pool: String,
        handle: String,
        out: String,
    },
    StepCtrl {
        ctrl: String,
        telemetry: IrExpr,
        out: Option<String>,
    },
    SendSignal {
        peer: String,
        frame: IrExpr,
        net: String,
    },
    OutLog {
        val: IrExpr,
        logger: String,
    },
    Replaying {
        fuel: String,
        wal: String,
        storage: String,
        rec: String,
        body: Vec<IrStmt>,
    },

    // ---- Shared Arithmetic / Control / Memory / x64 Verbs ----
    SetFuel {
        fuel: String,
        amount: IrExpr,
    },
    FuelLeft {
        fuel: String,
        out: String,
    },
    SetVal {
        val: IrExpr,
        out: String,
        is_new: bool,
    },
    SetSome {
        val: IrExpr,
        out: String,
        is_new: bool,
    },
    SetNone {
        out: String,
        is_new: bool,
    },
    AssignBinOp {
        op: BinOp,
        target: String,
        rhs: IrExpr,
    },
    RolU32 {
        target: String,
        shift: IrExpr,
    },
    AddU32 {
        target: String,
        rhs: IrExpr,
    },
    Diff {
        lhs: IrExpr,
        rhs: IrExpr,
        out: String,
        is_new: bool,
    },
    XorState {
        target: String,
        mask: IrExpr,
    },
    CuoFlip {
        target: String,
    },
    ZongSwap {
        target: String,
    },
    KingWenStep {
        target: String,
    },
    AllocSlab {
        arena: String,
        size: IrExpr,
        out: Option<String>,
    },
    TryAllocSlab {
        arena: String,
        size: IrExpr,
        out: String,
    },
    AllocStruct {
        arena: String,
        struct_name: String,
        size: usize,
        out: String,
    },
    GetField {
        arena: String,
        ptr: String,
        field: String,
        offset: usize,
        width: MemWidth,
        out: String,
    },
    SetField {
        arena: String,
        ptr: String,
        field: String,
        offset: usize,
        width: MemWidth,
        val: IrExpr,
    },
    ArenaUsed {
        arena: String,
        out: String,
    },
    WipeArena {
        arena: String,
    },
    LoadMem {
        width: MemWidth,
        arena: String,
        addr: IrExpr,
        out: String,
    },
    StoreMem {
        width: MemWidth,
        arena: String,
        addr: IrExpr,
        val: IrExpr,
    },
    MemCopy {
        arena: String,
        dst: String,
        src: IrExpr,
        len: IrExpr,
    },
    StrCopy {
        arena: String,
        bytes: Vec<u8>,
        out: String,
    },
    ArgCount {
        args: String,
        out: String,
    },
    ArgLen {
        args: String,
        idx: IrExpr,
        out: String,
    },
    ArgCopy {
        args: String,
        arena: String,
        idx: IrExpr,
        out: String,
    },
    EnvCopy {
        args: String,
        arena: String,
        key: IrExpr,
        out: String,
    },
    OpenRead {
        fs: String,
        path: IrExpr,
        out: String,
    },
    OpenCreate {
        fs: String,
        path: IrExpr,
        out: String,
    },
    TryOpenRead {
        fs: String,
        path: IrExpr,
        out: String,
    },
    TryOpenCreate {
        fs: String,
        path: IrExpr,
        out: String,
    },
    UnwrapFd {
        opt_fd: String,
        out: String,
    },
    ReadFd {
        fs: String,
        fd: String,
        arena: String,
        ptr: IrExpr,
        max_len: IrExpr,
        out: String,
    },
    WriteFd {
        fs: String,
        fd: String,
        arena: String,
        ptr: IrExpr,
        len: IrExpr,
        out: Option<String>,
    },
    ChmodFd {
        fs: String,
        fd: String,
        mode: IrExpr,
    },
    CloseFd {
        fs: String,
        fd: String,
    },
    MemfdCreate {
        fs: String,
        name: IrExpr,
        out: String,
    },
    FtruncateFd {
        fs: String,
        fd: String,
        size: IrExpr,
    },
    MmapFd {
        fs: String,
        fd: String,
        size: IrExpr,
        out: String,
    },
    MunmapMem {
        fs: String,
        ptr: IrExpr,
        size: IrExpr,
    },
    FbStoreU32 {
        ptr: IrExpr,
        val: IrExpr,
    },
    SockPair {
        net: String,
        out_a: String,
        out_b: String,
    },
    SockTcp {
        net: String,
        out: String,
    },
    SockListenTcp {
        net: String,
        port: IrExpr,
        out: String,
    },
    SockListenUnix {
        net: String,
        path: IrExpr,
        out: String,
    },
    SockUnixConnect {
        net: String,
        path: IrExpr,
        out: String,
    },
    TrySockAccept {
        net: String,
        srv: String,
        out: String,
    },
    UnwrapSock {
        opt_sock: String,
        out: String,
    },
    SockSend {
        net: String,
        sock: String,
        arena: String,
        ptr: IrExpr,
        len: IrExpr,
        out: Option<String>,
    },
    SockSendFd {
        net: String,
        sock: String,
        fd: String,
        arena: String,
        ptr: IrExpr,
        len: IrExpr,
    },
    SockRecv {
        net: String,
        sock: String,
        arena: String,
        ptr: IrExpr,
        max_len: IrExpr,
        out: String,
    },
    CloseSock {
        net: String,
        sock: String,
    },
    ClockNs {
        clock: String,
        out: String,
    },
    SliceNew {
        arena: Option<String>,
        ptr: IrExpr,
        len: IrExpr,
        out: String,
    },
    SliceLen {
        slice: String,
        out: String,
    },
    SliceGet {
        width: MemWidth,
        arena: Option<String>,
        slice: String,
        idx: IrExpr,
        out: String,
    },
    SliceSet {
        width: MemWidth,
        arena: Option<String>,
        slice: String,
        idx: IrExpr,
        val: IrExpr,
    },
    RandBytes {
        arena: String,
        rng: String,
        ptr: IrExpr,
        len: IrExpr,
    },
    EpollCreate {
        cap: String,
        out: String,
    },
    EpollAdd {
        cap: String,
        ep: String,
        fd: String,
        events: IrExpr,
    },
    EpollWait {
        cap: String,
        ep: String,
        timeout_ms: IrExpr,
        out: String,
    },
    CloseEpoll {
        cap: String,
        ep: String,
    },
    TryFfiOpen {
        ffi: String,
        path: IrExpr,
        out: String,
    },
    UnwrapLib {
        opt_lib: String,
        out: String,
    },
    FfiSym {
        ffi: String,
        lib: String,
        name: IrExpr,
        out: String,
    },
    FfiClose {
        ffi: String,
        lib: String,
    },
    FfiCall {
        ffi: String,
        func: IrExpr,
        args: Vec<IrExpr>,
        out: Option<String>,
    },
    WipeLive {
        target: String,
    },
    OutWrite {
        bytes: Vec<u8>,
        stdout: String,
    },
    OutNum {
        val: IrExpr,
        stdout: String,
    },
    SetF64 {
        val: IrExpr,
        out: String,
        is_new: bool,
    },
    AssignF64BinOp {
        op: BinOp,
        target: String,
        rhs: IrExpr,
    },
    SqrtF64 {
        src: IrExpr,
        out: String,
    },
    NegF64 {
        target: String,
    },
    U64ToF64 {
        src: IrExpr,
        out: String,
    },
    F64ToU64 {
        src: IrExpr,
        out: String,
    },
    LoadF64 {
        arena: String,
        addr: IrExpr,
        out: String,
    },
    StoreF64 {
        arena: String,
        addr: IrExpr,
        val: IrExpr,
    },
    OutF64 {
        val: IrExpr,
        stdout: String,
    },
    SealExit {
        code: IrExpr,
        process: String,
    },
    Looping {
        fuel: String,
        count: IrExpr,
        body: Vec<IrStmt>,
    },
    UserCall {
        verb: String,
        in_arg: Option<IrExpr>,
        in2_arg: Option<IrExpr>,
        mut_arg: Option<String>,
        out_arg: Option<String>,
        via_cap: Option<String>,
        arena_cap: Option<String>,
        fuel_cap: Option<String>,
    },
    ParCall {
        op: crate::par_ir::ParOp,
        lane: crate::par_ir::LaneWidth,
        kernel: String,
        src: String,
        against: Option<IrExpr>,
        dst: Option<String>,
        out: Option<String>,
        arena: String,
        fuel: String,
    },
    If {
        cond: IrExpr,
        then_body: Vec<IrStmt>,
        else_body: Vec<IrStmt>,
    },
    IfNo {
        target: String,
        then_body: Vec<IrStmt>,
        else_body: Vec<IrStmt>,
    },
    Match {
        subject: IrExpr,
        arms: Vec<(u64, Vec<IrStmt>)>,
    },
    Assert {
        line: usize,
        label: String,
        expr: IrExpr,
    },
    Abort,
    Break,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MemWidth {
    U8,
    U32,
    U64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrFn {
    pub name: String,
    pub params: FnParams,
    pub local_decls: Vec<Decl>,
    pub body: Vec<IrStmt>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct IrProgram {
    pub arena_size: u64,
    pub structs: Vec<StructDef>,
    pub enums: Vec<EnumDef>,
    pub decls: Vec<Decl>,
    pub fns: Vec<IrFn>,
    pub stmts: Vec<IrStmt>,
    pub stats: CallGraphStats,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FnSig {
    pub has_in: bool,
    pub has_in2: bool,
    pub has_mut: bool,
    pub has_out: bool,
    pub via_cap: Option<ValueType>,
    pub arena_cap: Option<ValueType>,
    pub needs_fuel: bool,
    pub ring: u8,
}

impl Decl {
    pub fn is_live(&self) -> bool {
        self.class == ResourceClass::Live
    }
}
