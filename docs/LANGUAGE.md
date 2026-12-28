# Kres Language Reference

*Kres* (Polish for *boundary / limit / edge*) is a bare-metal, bounded systems language with zero external dependencies, no LLVM, and no `libc`. Programs compile in ~1–3 ms to standalone W^X native executables with hardware-enforced fail-stop traps, explicit capability passing, linear resource tracking, an acyclic call graph, and pre-execution `--manifest` capability proofs.

> **Reference scope (bootstrapper vs. self-hosted compiler):** This reference documents the canonical Stage-0/bootstrapper implementation in `crates/kres-lang/src/` (Rust, installed as `kres`/`kresc`), which provides the full language, all five codegen targets (`x64`, `arm64`, `win64`, `macos-arm64`, `rust`), `--manifest`, `--json`, `test`, `fmt`, `pkg`, and `lsp`. The repository also includes `selfhost/kresc.kres`, a self-hosted Kres compiler written in Kres itself that compiles a focused Linux x86-64 ELF64 subset (core integer/ARX arithmetic, `arena`/`fuel`, `def-fn`, `ring` checks, `if`/`if no`/`looping`, basic `Fs`/`Args`/`Process`/`Stdout`/`Clock`, and Unix-socket/`memfd`/`mmap`/`SCM_RIGHTS` primitives) to a byte-identical fixed point (`stage2_kresc == stage3_kresc`). It does not implement the non-`x64` targets, `struct`/`enum`/`match`, `Slice`, `F64`, `Rng`, TCP/`epoll`, `Ffi`, or the Rust frontend's CLI subcommands and proof flags.

---

## Table of Contents

1. [Overview & Philosophy](#1-overview--philosophy)
2. [Lexical Structure & Identifiers](#2-lexical-structure--identifiers)
3. [Polish-Case Role Markers](#3-polish-case-role-markers)
4. [Trust Rings (`ring 0..3`) & Capabilities (`cap`)](#4-trust-rings-ring-03--capabilities-cap)
5. [Functions (`def-fn`) & DAG Non-Recursion](#5-functions-def-fn--dag-non-recursion)
6. [Arithmetic, Bitwise, Floating-Point & Checked/Wrapping Ops](#6-arithmetic-bitwise-floating-point--checkedwrapping-ops)
7. [Control Flow, Scoping & Fuel-Metered Loops](#7-control-flow-scoping--fuel-metered-loops)
8. [Safe Absence (`if no`, `set-none`, `set-some`)](#8-safe-absence-if-no-set-none-set-some)
9. [Structs, Enums & Exhaustive `match`](#9-structs-enums--exhaustive-match)
10. [Bounded Arena Memory (`ring 1`)](#10-bounded-arena-memory-ring-1)
11. [OS, I/O & Networking (`ring 2` & `ring 3`)](#11-os-io--networking-ring-2--ring-3)
12. [Fail-Stop Trap Codes & Invariants](#12-fail-stop-trap-codes--invariants)
13. [Testing, Modules & CLI Reference](#13-testing-modules--cli-reference)
14. [Complete Worked Examples](#14-complete-worked-examples)

---

## 1. Overview & Philosophy

Kres is built around a strict contract: **hard outer boundaries, unconstrained logic within**.

- **Polish-case role markers:** Instead of positional arguments, every call labels each operand's semantic role (`of`, `from`, `against`, `!<var>`, `to`, `via`, `in`, bare fuel, `@<peer>`). Argument order is unambiguous and order-independent.
- **Zero ambient I/O:** There are no global `stdout`, filesystem, clock, RNG, network, or FFI handles. Every side effect requires an explicit `cap` passed with `via` (or `in` for arenas).
- **DAG non-recursion:** Direct and mutual recursion are rejected at compile time via 3-color cycle detection. Worst-case call depth (`<= 64`) and static stack usage (`<= 4096` bytes) are proven before emission.
- **Bounded memory & step fuel:** No `malloc` after boot. Memory lives in a fixed boot-time `.bss` bump arena (`64 KiB`–`4096 MiB`, default `4 MiB`), and every loop consumes explicit step fuel (`r12` on x86-64, `x20` on AArch64).
- **Fail-stop traps:** Arithmetic overflow/underflow/div-by-zero/non-finite `F64`, fuel exhaustion, arena exhaustion, out-of-bounds memory access, and I/O errors trap immediately with deterministic exit codes (`101`–`106`).
- **Fast native W^X compilation:** Backends emit standalone W^X binaries for Linux x86-64 (`x64`), Linux AArch64 (`arm64`), Windows x86-64 PE32+ (`win64`), macOS Apple Silicon Mach-O (`macos-arm64`), plus Rust source (`rust`). On Linux x86-64 and AArch64, the ELF64 layout has separate `PT_LOAD` segments (`R E` `.text`, `R` `.rodata`, `RW` `.bss` with zero disk bloat) and non-executable `PT_GNU_STACK`. Native parity differs by ring: Ring 0–1 and core Ring 2 primitives are portable across native targets, while `env-copy`, `memfd-create`/`mmap-fd`/`fb-store-u32`, and all Ring 3 primitives (`Net`, `SCM_RIGHTS`, `Epoll`, `Ffi`) are Linux x86-64 (`x64`) only — see the [Target Support Matrix](#target-support-matrix) in Section 11.

---

## 2. Lexical Structure & Identifiers

### Comments & Whitespace

- Line comments start with `//` and run to the end of the line. There are no block comments.
- Spaces, tabs, and `\r` are ignored.
- Statements are separated by newlines (`\n`) or semicolons (`;`).

### Identifiers & Keywords

- Identifiers start with `[a-zA-Z_]` and continue with `[a-zA-Z0-9_]`.
- **Kebab-case** is supported: a `-` is part of an identifier **only when immediately followed by an ASCII letter** (`[a-zA-Z]`). Thus `def-fn`, `alloc-slab`, and `scratch-buf` are single identifiers, while `a-1` and `a - b` remain unambiguous subtraction.
- Top-level declaration keywords: `arena`, `use`, `struct`, `enum`, `def-fn`, `test`, `cap`, `live`, `raw`, `pack`.
- Statement/control keywords: `if`, `else`, `no`, `match`, `assert`, `abort`, `break`.
- Logical expression keywords: `and`, `or`.
- Role keywords: `of`, `from`, `against`, `to`, `via`, `in`, `ring`.
- Built-in verbs are a fixed table in `parser.rs` (`BUILTIN_VERBS`). Redefining a built-in verb or `def-fn` with `def-fn` raises `ReservedVerb`.

### Literals

| Kind | Syntax | Notes |
| --- | --- | --- |
| Decimal integer | `0`, `42`, `1_000_000` | Unsigned 64-bit (`U64`); `_` separators ignored |
| Binary / Octal / Hex | `0b1010`, `0o755`, `0x464C_457F` | Unsigned 64-bit (`U64`) |
| Float | `3.14`, `-0.5`, `1_000.25` | IEEE-754 `F64`; dot must be followed by a digit so `ptr.field` and `Enum.Variant` stay unambiguous. Non-finite literals are rejected at lex time. Unary `-` applies only to float literals |
| String | `"hello\n"`, `"a\tb\"\\"` | Single-line byte string; supported escapes: `\n`, `\t`, `\r`, `\\`, `\"`. Unknown escapes or embedded newlines fail lexing |
| Arena size unit | `arena 64K`, `arena 16M` | Integer followed immediately (or with whitespace) by `K`/`k` (1024) or `M`/`m` (1048576). Must be page-aligned (`4096` bytes) in `[64 KiB, 4096 MiB]` |

---

## 3. Polish-Case Role Markers

Kres models grammatical cases from Polish to label how each argument participates in an operation. Every call contains exactly one verb (built-in or `def-fn`) and its labeled role slots:

| Role / Case | Syntax | Meaning | Typical Usage |
| --- | --- | --- | --- |
| **Nominative** | `<fuel>` (bare identifier) | Actor / step fuel driving execution | `looping fuel of n { ... }`, `fn fuel` |
| **Accusative** | `!<var>` (or `!<ptr.field>`) | Direct mutable target or linear consumer | `add-val !i of 1`, `close-fd !fd via fs`, `set-field in arena !p.x of 3` |
| **Genitive** | `of <expr>` | Read-only view, literal, value, or negated absence | `set-val of 42 to x`, `load-u32 in arena of ptr to v` |
| **Ablative (source)** | `from <expr>` | Primary read-only source (disambiguates dual-input calls) | `store-u32 in arena from addr of val`, `fn from a against b to out` |
| **Ablative (comparison)** | `against <expr>` | Secondary read-only input, length, index, or bound | `read-fd !fd in arena of buf against 4096 via fs to n` |
| **Dative** | `to <ident>` (or `to a, b` for `sock-pair`) | Output sink / binding destination | `alloc-slab in arena of 64 to buf` |
| **Instrumental** | `via <cap>` | Explicit hardware / OS capability | `out-write of "ok\n" via stdout`, `open-read of p via fs to fd` |
| **Locative** | `in <arena>` | Memory container capability | `load-u8 in arena of ptr to b` |
| **Vocative** | `@<peer>` | Direct peer signal target (runtime `send-signal`) | `send-signal @peer of frame via net` |

### Single-Use-Per-Statement & `of` + `from` Rules

1. **No duplicate role markers:** Each role slot (`<fuel>`, `!`, `of`, `from`, `against`, `to`, `via`, `in`, `@`) may appear at most **once** per statement; repeating one produces `DuplicateCase`.
   - **Explicit exceptions in the parser:**
     - `via` may repeat for `def-fn`s that declare multiple `via` capability parameters.
     - `!` may appear twice only for verbs that consume two linear/mutable operands (`accusative2`).
     - `to a, b` is accepted only by `sock-pair`.
     - Parenthesized `def-fn(of a, of b)` / `diff(of a, of b)` promotes the first `of` to `from` and the second `of` to `against`.
     - Parenthesized `ffi-call(of fn_ptr, of a0, ...)` accepts variadic `of` arguments (up to 1 function pointer + 6 arguments).
2. **`of` + `from` rule:**
   - In a **`def-fn` header**, `of` and `from` both bind the single primary input slot (`in_param`), so combining `of` and `from` in the same header is rejected with `DuplicateCase`. Use either `of x` (single input) or `from a against b` (dual input).
   - At a **call site**, verbs that take distinct `from` and `of` roles (e.g. `store-u32 in arena from addr of val`, `slice-set-u32 in arena !s against i of v`) accept both cleanly. Verbs with a single primary input (`load-u32`, `read-fd`, `write-fd`, user `def-fn` calls) accept either `of` or `from` for that slot.
3. **No `!x` / `to x` aliasing:** On checked operations that forbid aliasing, passing the same variable as both `!x` and `to x` raises `AliasedArgs`.
4. **One verb per statement:** Placing two verbs in one statement raises `MultipleVerbs`; zero verbs raises `MissingVerb`.

---

## 4. Trust Rings (`ring 0..3`) & Capabilities (`cap`)

Kres stratifies capabilities and functions into 4 compile-time trust rings with **0 ns runtime overhead**:

| Ring | Domain | Capabilities (`cap <name> : <Type>`) |
| ---: | --- | --- |
| **0** | Pure compute & fuel | `Fuel` (plus pure `U64`, `F64`, `OptRaw`, `Slice`, `Ptr`, `Key16`, `Bytes`, `BytesMut`, `Telemetry`, `Decision`, `Ticket`, `Handle`) |
| **1** | Bounded memory | `Arena`, `PingPongArena`, `FixedPool` |
| **2** | Local OS & runtime | `Fs`, `Args`, `Stdout`, `Process`, `Clock`, `Rng`, `BlockStore`, `Logger`, `Controller` |
| **3** | External network & opt-in FFI | `Net`, `Transport`, `Epoll`, `Ffi` *(opt-in dynamic escape hatch)* |

### Resource Declaration Classes

Top-level and local declarations use one of four classes (`<class> <name> : <Type>`):

- `cap` — Hardware/runtime capability. **Allowed only at module scope or inside `test` blocks** (declaring `cap` inside `def-fn` fails with `CapDeclInFn`; capabilities must be passed into functions as parameters).
- `live` — Linear resource handle that **must** be consumed exactly once before scope exit (`Fd`, `Sock`, `EpollFd`, `DynLib`, `Wal`, `Key`). Forgetting to consume it raises `OrphanedLiveResource`; double-close or use after close raises `UseAfterConsume`; consuming in only one branch of `if`/`if no`/`match` raises `ConditionalLiveConsume`.
- `raw` — Unprivileged value (`U64`, `F64`, `OptRaw`, `Ptr`, `Slice`, etc.).
- `pack` — Packed composite value.

All types recognized by `ValueType::from_name`:

- **Bare-metal / native capabilities:** `Fuel`, `Arena`, `Stdout`, `Process`, `Args`, `Fs`, `Clock`, `Rng`, `Net`, `Epoll`, `Ffi`
- **Bare-metal / native values & linear handles:** `U64`, `F64`, `OptRaw`, `Ptr`, `Slice`, `Fd` *(linear)*, `Sock` *(linear)*, `EpollFd` *(linear)*, `DynLib` *(linear)*, `Key` *(linear)*
- **Rust runtime backend (`--target rust`) types:** `BlockStore`, `Transport`, `Logger`, `PingPongArena`, `FixedPool`, `Controller`, `Wal`, `Key16`, `Bytes`, `BytesMut`, `PeerId`, `Telemetry`, `Decision`, `Ticket`, `Handle`

### Ring Enforcement & `--manifest` Capability Proofs

- A `def-fn` may declare an explicit ring ceiling (`def-fn name ring N ...`, where `N` is `0..=3`). If the function takes a capability from a higher ring or calls any function whose effective ring exceeds `N`, compilation fails with `RingViolation`.
- Unannotated functions automatically inherit the maximum ring of their capability parameters and transitive callees.
- `kres --manifest <file.kres>` runs lex → parse → check → IR without emitting or executing code, printing a deterministic JSON proof certificate:

```json
{
  "max_ring": 2,
  "capabilities": ["Arena", "Args", "Fs", "Process", "Stdout"],
  "syscalls_emitted": ["close", "exit_group", "fchmod", "openat", "read", "write"],
  "fn_count": 0,
  "max_call_depth": 0,
  "max_stack_bytes": 0,
  "max_ram_bytes": 4231168,
  "recursion_free": true,
  "linear_leaks": 0,
  "dynamic_ffi": false
}
```

Whenever `cap ffi : Ffi` is declared, `"dynamic_ffi": true` is explicitly surfaced in the manifest, and the Linux x86-64 binary switches from static ELF64 to dynamic ELF64 (`PT_INTERP` `/lib64/ld-linux-x86-64.so.2`).

---

## 5. Functions (`def-fn`) & DAG Non-Recursion

### Signature Syntax

Parameters are declared with case role markers, optionally wrapped in parentheses `(...)` with comma separators:

```kres
// 1-arg pure function (ring 0)
def-fn square ring 0 of x to out {
    set-val of (x * x) to out
}

// 2-arg pure function (ring 0)
def-fn min-u64 ring 0 from a against b to out {
    if a <= b {
        set-val of a to out
    } else {
        set-val of b to out
    }
}

// 3-arg function with in-out `!mut` parameter, arena, and fuel (ring 1)
def-fn ct-eq-bytes ring 1 from a_ptr against b_ptr !len_io in arena : Arena fuel : Fuel to eq {
    // reads `a_ptr`, `b_ptr`, updates `!len_io` if modified, writes `eq`
    set-val of 0 to eq
}

// Passing capabilities via `via` (multiple `via` caps allowed)
def-fn log-num ring 2 of n via out : Stdout {
    out-num of n via out
}
```

- **Local declarations:** `live`, `raw`, and `pack` declarations may appear inside `def-fn` bodies; `cap` declarations are forbidden inside `def-fn`.
- **Single-parameter slots:** A `def-fn` has at most one `in_param` (`of`/`from`), one `in2_param` (`against`, or second `of` inside parentheses), one `mut_param` (`!x`), one `out_param` (`to y`), one `arena_cap` (`in a : Arena`), one `fuel_cap` (`f : Fuel`), one primary `via_cap` (`via c : Cap`), and zero or more `extra_via_caps`.
- **Forward calls:** The parser pre-scans all `def-fn` names across the file before parsing statements, so functions may call each other regardless of declaration order (as long as the call graph stays acyclic).
- **Expression-position calls:** Functions with `to out` can also be invoked inside expressions as `fn(of a, against b, in arena, fuel)` when no `to` or `@` role is supplied.

### Calling Convention (Linux x86-64)

| Role | Direction | x86-64 Register |
| --- | --- | --- |
| `of` / `from` (`in_param`) | caller → callee | `rdi` |
| `against` (`in2_param`) | caller → callee | `r8` |
| `!x` (`mut_param`) | caller ↔ callee | `rsi` in, `rdx` out |
| `to y` (`out_param`) | callee → caller | `rax` |
| `fuel : Fuel` | global register | `r12` (`x20` on AArch64) |
| Arena bump pointer / ceiling | global registers | `r13` / `r14` (`x21` / `x22` on AArch64) |

### DAG Non-Recursion & Stack Budget

The checker runs an iterative 3-color DFS over the entire call graph rooted at `__entry`:

- Any back-edge (direct self-recursion or mutual cycle `a -> b -> a`) fails with `RecursionCycle`.
- Maximum call depth is **`64`**.
- Maximum proven worst-case stack frame budget is **`4096` bytes** (`StackBudgetExceeded` if exceeded).

---

## 6. Arithmetic, Bitwise, Floating-Point & Checked/Wrapping Ops

### Expression Operator Precedence (lowest to highest)

| Precedence | Operators | Semantics / Typing |
| ---: | --- | --- |
| 1 | `or` | Logical OR on `U64` (returns `0` or `1`) |
| 2 | `and` | Logical AND on `U64` (returns `0` or `1`) |
| 3 | `==`, `!=`, `<`, `<=`, `>`, `>=` | Unsigned `U64` or `F64` comparisons (returns `U64` `0` or `1`) |
| 4 | `|` | Bitwise OR (`U64`) |
| 5 | `^` | Bitwise XOR (`U64`) |
| 6 | `&` | Bitwise AND (`U64`) |
| 7 | `<<`, `>>` | Logical shift left / right (`U64`); **traps 101** if shift amount `>= 64` |
| 8 | `+`, `-` | Checked `U64` add/sub (unsigned wrap/borrow **traps 101**), or fail-closed `F64` add/sub |
| 9 | `*`, `/`, `%` | Checked `U64` mul/div/rem (overflow or div-by-zero **traps 101**), or fail-closed `F64` mul/div |
| 10 | literals, `ident`, `Enum.Variant`, `(expr)`, `call(...)`, `-float` | Primary expressions |

### Assignment & Checked/Wrapping Arithmetic Verbs

| Verb | Signature | Semantics |
| --- | --- | --- |
| `set-val` | `set-val of <expr> to <var>` | Binds or assigns `U64` or `F64` (also accepts a `proven_some` `OptRaw` inside `if no`'s `else` branch) |
| `add-val` | `add-val !<var> of <u64>` | In-place checked `U64` add (traps **101** on overflow) |
| `sub-val` | `sub-val !<var> of <u64>` | In-place checked `U64` sub (traps **101** on underflow) |
| `mul-val` | `mul-val !<var> of <u64>` | In-place checked `U64` mul (traps **101** on overflow) |
| `div-val` | `div-val !<var> of <u64>` | In-place checked `U64` div (traps **101** on div-by-zero) |
| `rol-u32` | `rol-u32 !<var> of <u64>` | **Wrapping 32-bit left rotation** (single `rol r32, imm8/cl`, zero-extended to 64 bits; never traps) |
| `add-u32` | `add-u32 !<var> of <u64>` | **Wrapping 32-bit addition** mod 2³² (single `add r32, r32/imm32`, zero-extended to 64 bits; never traps) |
| `diff` | `diff from <a> against <b> to <out>` | Absolute difference `|a - b|` (also usable in expressions as `diff(of a, of b)`) |

### Fail-Closed IEEE-754 `F64` Verbs

Every `F64` arithmetic operation traps with exit **101** (`__trap_math`) if the result exponent is `0x7FF` (`NaN` or `±Inf`).

| Verb | Signature | Semantics |
| --- | --- | --- |
| `set-f64` | `set-f64 of <f64> to <var>` | Bind or assign `F64` |
| `add-f64` / `sub-f64` / `mul-f64` / `div-f64` | `<verb> !<var> of <f64>` | In-place fail-closed `F64` arithmetic |
| `sqrt-f64` | `sqrt-f64 of <f64> to <var>` | Square root (negative input produces NaN → traps **101**) |
| `neg-f64` | `neg-f64 !<var>` | Flip sign bit of `F64` |
| `u64-to-f64` | `u64-to-f64 of <u64> to <f64>` | Convert integer to `F64` |
| `f64-to-u64` | `f64-to-u64 of <f64> to <u64>` | Truncate `F64` to `U64` |
| `load-f64` | `load-f64 in <arena> of <addr> to <f64>` | Bounds-checked 8-byte `F64` load (traps **104** OOB, **101** non-finite) |
| `store-f64` | `store-f64 in <arena> from <addr> of <f64>` | Bounds-checked 8-byte `F64` store |
| `out-f64` | `out-f64 of <f64> via <stdout>` | Write decimal `F64` to stdout |

### 6-Bit Sensor / State Verbs

| Verb | Signature | Semantics |
| --- | --- | --- |
| `xor-state` | `xor-state !<var> of <mask>` | XOR 6-bit state |
| `cuo-flip` | `cuo-flip !<var>` | Bitwise complement (6-bit *cuò* flip) |
| `zong-swap` | `zong-swap !<var>` | Bit reversal (6-bit *zòng* swap) |
| `kingwen-step` | `kingwen-step !<var>` | Next King Wen sequence state |

---

## 7. Control Flow, Scoping & Fuel-Metered Loops

### Conditionals (`if` / `else`) & Block Scoping

Conditions must evaluate to `U64` (`0` is false, non-zero is true).

```kres
set-val of 0 to out       // MUST pre-declare before branching
if a <= b {
    set-val of a to out
} else {
    set-val of b to out
}
```

**Critical scoping rule:** `if`, `else`, `if no`, and `match` arms execute in **cloned child scopes**. New bindings created inside a branch do **not** leak into the enclosing scope. To keep a value produced inside a branch, initialize the binding before the branch with `set-val` (or `set-none` for `OptRaw`) and reassign it inside each arm.

Additionally, any `live` resource created inside a branch must be consumed inside that same branch (`OrphanedLiveResource`), and a `live` resource from an outer scope cannot be consumed inside only a branch (`ConditionalLiveConsume`).

### Fuel-Metered Loops (`looping`) & `break`

Kres has no unbounded `while` or `for`. Every loop is bounded by an explicit `U64` iteration count and consumes 1 unit of step fuel per step:

```kres
cap fuel : Fuel
set-fuel !fuel of 100
set-val of 0 to i
looping fuel of 50 {
    if i == 10 {
        break
    }
    add-val !i of 1
}
fuel-left of fuel to remaining
```

| Verb / Keyword | Syntax | Semantics |
| --- | --- | --- |
| `set-fuel` | `set-fuel !<fuel> of <u64>` | Initialize conserved step fuel budget (`r12` / `x20`) |
| `fuel-left` | `fuel-left of <fuel> to <var>` | Read remaining step fuel |
| `looping` | `looping <fuel> of <count> { ... }` | Run body up to `<count>` times, decrementing `<fuel>` per iteration; traps **102** if `<fuel>` hits 0 before finishing |
| `break` | `break` | Exit the innermost `looping` block immediately (`BreakOutsideLoop` if used outside a loop) |

*(Kres has no `continue` keyword.)*

### Early Exit / Failure

- `abort` immediately exits with status **`1`** (`exit_group(1)`).
- `seal-exit of <code> via <proc>` exits with the given `U64` exit code (requires `cap proc : Process`, ring 2).

---

## 8. Safe Absence (`if no`, `set-none`, `set-some`)

Optional raw values have type `OptRaw` (internally represented with a separate presence flag slot alongside the `U64` payload slot).

| Verb | Signature | Semantics |
| --- | --- | --- |
| `set-none` | `set-none to <opt>` | Create or assign an absent `OptRaw` |
| `set-some` | `set-some of <u64> to <opt>` | Create or assign a present `OptRaw` |
| `try-alloc-slab` | `try-alloc-slab in <arena> of <size> to <opt>` | Non-fatal arena allocation (`None` if full instead of trapping **103**) |
| `try-open-read` | `try-open-read of <path> via <fs> to <opt>` | Non-fatal open for reading (`None` on error instead of trapping **105**) |
| `try-open-create` | `try-open-create of <path> via <fs> to <opt>` | Non-fatal open/create/trunc (`None` on error) |
| `env-copy` | `env-copy of <key> in <arena> via <args> to <opt>` | Copy environment variable into arena (`None` if unset) |
| `try-sock-accept` | `try-sock-accept !<srv> via <net> to <opt>` | Non-fatal socket accept (`None` on error) |
| `try-ffi-open` | `try-ffi-open of <path> via <ffi> to <opt>` | Non-fatal `dlopen` (`None` on failure) |
| `ffi-sym` | `ffi-sym !<lib> of <name> via <ffi> to <opt>` | Non-fatal `dlsym` (`None` if symbol missing) |

### Spreading Negation (`if no`)

```kres
try-open-read of path via fs to opt_fd
if no opt_fd {
    // `opt_fd` is downgraded to read-only Genitive (`NegatedAbsence`):
    // - Reading `of opt_fd` is allowed.
    // - `!opt_fd`, `to opt_fd`, or `unwrap-fd !opt_fd` -> WriteToNegatedAbsence.
    // - Nesting `if no opt_fd` or writing `if no no` -> DoubleNegation.
    out-write of "missing\n" via stdout
    seal-exit of 1 via proc
} else {
    // `opt_fd` is marked `proven_some = true` here; usable directly as U64 in
    // `set-val`, `set-some`, `out-num`, and `ffi-call` function pointer.
}
```

- `if no x` requires `x` to have type `OptRaw` (`NonOptionalIfNo` otherwise).
- Linear unwrapping verbs (`unwrap-fd !opt to fd`, `unwrap-sock !opt to sock`, `unwrap-lib !opt to lib`) consume the `OptRaw` and bind a linear `live` handle (`Fd`, `Sock`, `DynLib`) that must later be closed.

---

## 9. Structs, Enums & Exhaustive `match`

### Structs (Arena-Allocated, C-Aligned)

Struct field types are `U8` (1 B), `U32` (4 B), and `U64` (8 B), automatically aligned to their natural alignment and padded to the struct's max alignment.

```kres
struct Header {
    magic : U32   // offset 0
    flags : U8    // offset 4
    len   : U64   // offset 8 (3 bytes padding)
}
// total size: 16 bytes, align: 8
```

| Verb | Signature | Semantics |
| --- | --- | --- |
| `alloc-struct` | `alloc-struct in <arena> of <StructName> to <ptr>` | Bump-allocates aligned struct slab in arena and binds typed `Ptr` |
| `get-field` | `get-field in <arena> of <ptr>.<field> to <u64>` | Bounds-checked field read |
| `set-field` | `set-field in <arena> !<ptr>.<field> of <u64>` | Bounds-checked field write |

*(Accessing `ptr.field` outside `get-field` / `set-field` is a `TypeMismatch`; dot syntax in general expressions is reserved for `Enum.Variant`.)*

### Enums & Exhaustive `match`

Enums assign sequential `U64` discriminant tags starting at `0`.

```kres
enum Mode {
    Idle,     // tag 0
    Run,      // tag 1
    Halt,     // tag 2
}
```

`match` requires every declared variant to appear **exactly once** (missing variants raise `NonExhaustiveMatch`; duplicates raise `DuplicateMatchArm`; unknown variants raise `UnknownVariant`). The `=>` arrow between the variant name and `{` is optional in the parser.

```kres
match mode {
    Mode.Idle => { set-val of 0 to code }
    Mode.Run  => { set-val of 1 to code }
    Mode.Halt => { set-val of 2 to code }
}
```

When matching an expression whose enum type cannot be inferred from the binding itself (such as a `def-fn` `U64` parameter), qualify at least one arm as `EnumName.Variant` so the checker resolves the enum type.

---

## 10. Bounded Arena Memory (`ring 1`)

Every native binary reserves a zero-initialized `.bss` arena (`filesz = 0` on disk, zero binary bloat) configured with `arena <N>K` / `arena <N>M` or `--arena-mb <N>` (minimum `64 KiB`, maximum `4096 MiB`, default `4 MiB`, page-aligned).

### Arena & Raw Memory Verbs

| Verb | Signature | Traps |
| --- | --- | --- |
| `alloc-slab` | `alloc-slab in <arena> of <size> [to <ptr>]` | **103** if full |
| `try-alloc-slab` | `try-alloc-slab in <arena> of <size> to <opt>` | Never traps (returns `None` if full) |
| `arena-used` | `arena-used in <arena> to <u64>` | — |
| `wipe-arena` | `wipe-arena !<arena>` | Resets bump pointer / clears arena |
| `load-u8` / `load-u32` / `load-u64` | `<verb> in <arena> of <addr> to <u64>` | **104** on OOB |
| `store-u8` / `store-u32` / `store-u64` | `<verb> in <arena> from <addr> of <u64>` | **104** on OOB |
| `mem-copy` | `mem-copy in <arena> !<dst> from <src> against <len>` | **104** on OOB |
| `str-copy` | `str-copy in <arena> of "<lit>" to <ptr>` | **103** if arena full (copies bytes + NUL terminator) |

### Bounds-Checked Slices (`Slice`)

| Verb | Signature | Semantics |
| --- | --- | --- |
| `slice-new` | `slice-new [in <arena>] from <ptr> against <byte_len> to <slice>` | Wrap `(ptr, byte_len)` as a typed `Slice` (`byte_len` is length in **bytes**) |
| `slice-len` | `slice-len of <slice> to <u64>` | Return slice length in bytes |
| `slice-get-u8` / `-u32` / `-u64` | `<verb> [in <arena>] from <slice> against <idx> to <u64>` | Bounds-checked element read at `idx * width` (traps **104** if out of `byte_len` or arena) |
| `slice-set-u8` / `-u32` / `-u64` | `<verb> [in <arena>] !<slice> against <idx> of <u64>` | Bounds-checked element write at `idx * width` (traps **104** if out of `byte_len` or arena) |

*(The Rust backend `--target rust` also provides `alloc-bytes`, `swap-arena`, `wipe-standby`, `alloc-slot`, and `free-slot` for `PingPongArena` and `FixedPool`.)*

---

## 11. OS, I/O & Networking (`ring 2` & `ring 3`)

### Target Support Matrix

Implemented support in `crates/kres-lang/src/` (`emit_x64.rs`, `emit_arm64.rs`, `emit_win64.rs`, `emit_macos_arm64.rs`, `emit_rust.rs`). Unsupported verbs fail at compile time with `UnsupportedInBackend`.

| Ring | Capability / Feature Group | `x64` *(Linux ELF64)* | `arm64` *(Linux ELF64)* | `win64` *(PE64)* | `macos-arm64` *(Mach-O)* | `rust` *(`--target rust`)* |
| ---: | --- | :---: | :---: | :---: | :---: | :---: |
| **0** | Core `U64`, ARX (`rol-u32`/`add-u32`), `diff`, `F64` math, `OptRaw`, `if`/`if no`/`match`, `def-fn`, `assert`/`abort`/`break` | Yes | Yes | Yes | Yes | Yes |
| **0** | `Fuel` (`set-fuel`, `fuel-left`, `looping`) & 6-bit state (`xor-state`, `cuo-flip`, `zong-swap`, `kingwen-step`) | Yes | Yes | Yes | Yes | No |
| **1** | `Arena` (`alloc-slab`, `try-alloc-slab`, `arena-used`, `wipe-arena`, `load`/`store` incl. `F64`, `mem-copy`, `str-copy`), `struct`, `Slice` | Yes | Yes | Yes | Yes | No |
| **1** | Runtime memory (`PingPongArena`, `FixedPool`, `alloc-bytes`, `swap-arena`, `wipe-standby`, `alloc-slot`, `free-slot`) | No | No | No | No | Yes |
| **2** | `Stdout` (`out-write`, `out-num`, `out-f64`) | Yes | Yes | Yes | Yes | `out-f64` only* |
| **2** | `Process` (`seal-exit`) & `Clock` (`clock-ns`) | Yes | Yes | Yes | Yes | No |
| **2** | `Args` core (`arg-count`, `arg-len`, `arg-copy`) | Yes | Yes | Yes | Yes | No |
| **2** | `Args` (`env-copy`) | **Yes** | No | No | No | No |
| **2** | `Fs` core (`open-read`/`create`, `try-open-*`, `unwrap-fd`, `read-fd`, `write-fd`, `close-fd`, `wipe-live`) | Yes | Yes | Yes | Yes | No |
| **2** | `Fs` (`chmod-fd`) & `Rng` (`rand-bytes`) | Yes | Yes | No | Yes | No |
| **2** | `Fs` (`memfd-create`, `ftruncate-fd`, `mmap-fd`, `munmap-mem`, `fb-store-u32`) | **Yes** | No | No | No | No |
| **2** | Runtime (`BlockStore`, `Logger`, `Controller`, `Wal`, `Key`: `boot-wal`, `add-append`, `seal-commit`/`close`, `wipe-secret`, `replaying`, `step-ctrl`, `out-log`) | No | No | No | No | Yes |
| **3** | `Net` (TCP/Unix sockets, `sock-pair`, `try-sock-accept`, `sock-send`/`recv`, `sock-send-fd` / `SCM_RIGHTS`, `close-sock`) | **Yes** | No | No | No | No |
| **3** | `Epoll` (`epoll-create`, `epoll-add`, `epoll-wait`, `close-epoll`) | **Yes** | No | No | No | No |
| **3** | `Ffi` (`try-ffi-open`, `unwrap-lib`, `ffi-sym`, `ffi-call`, `ffi-close`) *(dynamic ELF64)* | **Yes** | No | No | No | No |
| **3** | Runtime `Transport` (`send-signal`) | No | No | No | No | Yes |

\* In `--target rust`, `out-f64` lowers directly to `println!("{:.6}", ...)` without emitting `out-write` or `out-num`.

### Ring 2 — Local OS & Runtime Capabilities

**CLI Arguments & Environment (`via args : Args`)**

| Verb | Signature |
| --- | --- |
| `arg-count` | `arg-count via <args> to <u64>` |
| `arg-len` | `arg-len of <idx> via <args> to <u64>` |
| `arg-copy` | `arg-copy of <idx> in <arena> via <args> to <ptr>` *(NUL-terminated)* |
| `env-copy` | `env-copy of <key> in <arena> via <args> to <opt>` |

**Filesystem, Memfd & Framebuffer Mapping (`via fs : Fs`)**

| Verb | Signature | Linear / Notes |
| --- | --- | --- |
| `open-read` / `open-create` | `<verb> of <path> via <fs> to <fd>` | Produces linear `Fd`; traps **105** on error |
| `try-open-read` / `try-open-create` | `<verb> of <path> via <fs> to <opt>` | Returns `OptRaw` |
| `unwrap-fd` | `unwrap-fd !<opt> to <fd>` | Consumes `OptRaw`, produces linear `Fd` |
| `read-fd` | `read-fd !<fd> in <arena> of <buf> against <max_len> via <fs> to <nbytes>` | Traps **104** OOB / **105** I/O |
| `write-fd` | `write-fd !<fd> in <arena> of <buf> against <len> via <fs> [to <nbytes>]` | Traps **104** OOB / **105** I/O |
| `chmod-fd` | `chmod-fd !<fd> of <mode> via <fs>` | `fchmod` (e.g. `0o755`) |
| `close-fd` | `close-fd !<fd> via <fs>` | Consumes linear `Fd` |
| `memfd-create` | `memfd-create of <name> via <fs> to <fd>` | Produces linear `Fd` |
| `ftruncate-fd` | `ftruncate-fd !<fd> of <size> via <fs>` | Sizes file / memfd |
| `mmap-fd` | `mmap-fd !<fd> of <size> via <fs> to <ptr>` | `PROT_READ|PROT_WRITE`, `MAP_SHARED` |
| `munmap-mem` | `munmap-mem from <ptr> against <size> via <fs>` | Unmaps region |
| `fb-store-u32` | `fb-store-u32 from <ptr> against <val>` | Writes 32-bit pixel to mapped framebuffer |

**Stdout, Process, Clock & CSPRNG**

| Verb | Signature | Capability |
| --- | --- | --- |
| `out-write` | `out-write of "<lit>" via <stdout>` | `Stdout` (ring 2) |
| `out-num` | `out-num of <u64> via <stdout>` | `Stdout` (ring 2) |
| `out-f64` | `out-f64 of <f64> via <stdout>` | `Stdout` (ring 2) |
| `seal-exit` | `seal-exit of <code> via <proc>` | `Process` (ring 2) |
| `clock-ns` | `clock-ns via <clock> to <u64>` | `Clock` (ring 2, `CLOCK_MONOTONIC`) |
| `rand-bytes` | `rand-bytes in <arena> of <ptr> against <len> via <rng>` | `Rng` (ring 2, `getrandom`) |
| `wipe-live` | `wipe-live !<live>` | Zeroes and consumes a linear resource |

### Parallel Data-Plane Verbs (`par-map`, `par-zip`, `par-fold`, `par-scan`)

Parallel verbs dispatch pure `ring 0` scalar kernels across contiguous arena slices (`u32` or `u64` lanes). All 8 names are reserved in `BUILTIN_VERBS` and require `ring 1` or higher at the call site.

| Verb | `of` (kernel) | `from` | `against` | `!` (mut slice) | `to` | `in` | `<fuel>` | Min Ring |
| --- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `par-map-u32` | req | req (`src`) | — | req (`dst`) | — | req (`Arena`) | req (`Fuel`) | `1` |
| `par-map-u64` | req | req (`src`) | — | req (`dst`) | — | req (`Arena`) | req (`Fuel`) | `1` |
| `par-zip-u32` | req | req (`src_a`) | req (`src_b`) | req (`dst`) | — | req (`Arena`) | req (`Fuel`) | `1` |
| `par-zip-u64` | req | req (`src_a`) | req (`src_b`) | req (`dst`) | — | req (`Arena`) | req (`Fuel`) | `1` |
| `par-fold-u32` | req | req (`src`) | req (`init`) | — | req (`acc`) | req (`Arena`) | req (`Fuel`) | `1` |
| `par-fold-u64` | req | req (`src`) | req (`init`) | — | req (`acc`) | req (`Arena`) | req (`Fuel`) | `1` |
| `par-scan-u32` | req | req (`src`) | req (`init`) | req (`dst`) | opt (`total`) | req (`Arena`) | req (`Fuel`) | `1` |
| `par-scan-u64` | req | req (`src`) | req (`init`) | req (`dst`) | opt (`total`) | req (`Arena`) | req (`Fuel`) | `1` |

- **Kernel eligibility & static fuel bound (`I-1`, `I-2`, `I-8`):** The `of <fn>` target must be a `ring 0` `def-fn` with no `!mut` parameters, no `Arena` or `via` capabilities, unary (`of x to out`) arity for `par-map`, and binary (`from a against b to out`) arity for `par-zip`/`par-fold`/`par-scan`. Any `looping` block inside the kernel (or transitive callees) must have a compile-time constant trip count `<= 16` with no `break`, and the total static per-element fuel bound `W_k = 1 + loop_fuel(kernel)` must satisfy `1 <= W_k <= 64`.
- **Alignment, overlap & fuel deduction:** Slice byte lengths must be multiples of the lane stride (`4` bytes for `-u32`, `8` bytes for `-u64`), with exact in-place `src == dst` allowed on `par-map`/`par-zip`/`par-scan` and partial overlap trapping `104`. Upfront fuel deduction charges `N * W_k` (`par-map`/`par-zip`/`par-fold`) or `2 * N * W_k` (`par-scan`), trapping `101` on cost overflow or `102` on insufficient fuel before touching memory.
- **Hardware dispatch:** Native x86-64 binaries probe `CPUID` + `XGETBV` once at `_start` (caching `avx2_flag` in `.bss`) and fall back to a sequential pure-GPR loop without AVX2/OSXSAVE. AArch64 uses mandatory ARMv8-A NEON.

### `ring 0` Contracts & Proof-Carrying Code (`I-9`)

Contextual clauses may appear in a `ring 0` `def-fn` header before `{` (leaving those words usable as ordinary variable names inside function bodies):

- `no-trap` — proves all arithmetic, shift, division, fuel, and enum-tag traps inside the function are unreachable.
- `requires <expr>` — entry precondition assumed by VC-Gen and checked at call sites (`CalleeRequires`).
- `ensures <expr>` — exit postcondition verified on all reachable exits (`Ensures`).
- `associative` — binary `ring 0` kernels only; emits `ObligKind::Associative` (`op(op(a, b), c) == op(a, op(b, c))`) over the kernel's lane domain.
- `identity <u64_lit>` — paired with `associative`; emits `ObligKind::Identity` (`op(e, a) == a && op(a, e) == a`). The literal must fit in the kernel's lane width (`<= u32::MAX` for `-u32`).
- `invariant <expr>` — optional contextual clause on `looping <fuel> of <count> invariant <expr> { ... }` headers for Floyd-Hoare loop induction (`LoopInvInit` / `LoopInvPreserve`).

**Promotion & `U32` lane semantics:**
- For `LaneWidth::U32` kernels, VC-Gen enforces 32-bit overflow bounds (`<= u32::MAX`) on intermediate checked `+`/`*`, enforces `s < 32` on shifts, truncates left shifts to 32 bits, and emits `ObligKind::LaneRange` on the output so verified proofs match AVX2, NEON, and WGSL 32-bit lanes identically.
- A kernel enters `verified_no_trap` only after every `Trap*` (and `LaneRange` for `U32`) obligation passes TCB verification, and enters `verified_assoc` only when `verified_no_trap`, `Associative`, and `Identity` all pass.
- Without `--verify`, builds skip verification (recording `"proof_mode": "unverified"` and `"unverified_contracts": N` in `--manifest`), native `par-fold`/`par-scan` stay sequential left-to-right, and `--target wgsl` rejects unverified `par-fold`/`par-scan`.

**Rust Runtime Backend Verbs (`--target rust`)**

- `boot-wal`, `add-append`, `seal-commit`, `seal-close`, `wipe-secret`, `replaying`, `step-ctrl`, `send-signal`, `out-log`.

### Ring 3 — Networking, `epoll`, & Opt-In Dynamic FFI

**Sockets (`via net : Net`)**

| Verb | Signature | Linear / Notes |
| --- | --- | --- |
| `sock-pair` | `sock-pair via <net> to <a>, <b>` | Produces 2 linear `Sock`s |
| `sock-tcp` | `sock-tcp via <net> to <sock>` | Produces linear `Sock` |
| `sock-listen-tcp` | `sock-listen-tcp of <port> via <net> to <srv>` | `socket` + `setsockopt` + `bind` + `listen` |
| `sock-listen-unix` | `sock-listen-unix of <path> via <net> to <srv>` | Unix domain listener (`len < 108`) |
| `sock-unix-connect` | `sock-unix-connect of <path> via <net> to <sock>` | Unix domain client (`len < 108`) |
| `try-sock-accept` | `try-sock-accept !<srv> via <net> to <opt>` | Non-fatal `accept` |
| `unwrap-sock` | `unwrap-sock !<opt> to <sock>` | Consumes `OptRaw`, produces linear `Sock` |
| `sock-send` | `sock-send !<sock> in <arena> of <buf> against <len> via <net> [to <n>]` | Sends bytes |
| `sock-send-fd` | `sock-send-fd !<sock> ... via <net>` | `SCM_RIGHTS` FD passing via `sendmsg` |
| `sock-recv` | `sock-recv !<sock> in <arena> of <buf> against <max_len> via <net> to <n>` | Receives bytes |
| `close-sock` | `close-sock !<sock> via <net>` | Consumes linear `Sock` |

**Event Loop (`via ep : Epoll` or `via net : Net`)**

| Verb | Signature |
| --- | --- |
| `epoll-create` | `epoll-create via <cap> to <ep>` *(produces linear `EpollFd`)* |
| `epoll-add` | `epoll-add !<ep> of <sock_or_fd> against <events> via <cap>` |
| `epoll-wait` | `epoll-wait !<ep> of <timeout_ms> via <cap> to <ready>` |
| `close-epoll` | `close-epoll !<ep> via <cap>` *(consumes linear `EpollFd`)* |

**Opt-In Dynamic FFI (`via ffi : Ffi`)**

| Verb | Signature | Notes |
| --- | --- | --- |
| `try-ffi-open` | `try-ffi-open of <path> via <ffi> to <opt>` | Calls `dlopen(..., RTLD_LAZY \| RTLD_LOCAL)` |
| `unwrap-lib` | `unwrap-lib !<opt> to <lib>` | Produces linear `DynLib` |
| `ffi-sym` | `ffi-sym !<lib> of <name> via <ffi> to <opt>` | Calls `dlsym` |
| `ffi-call` | `ffi-call(of <fn_ptr>, of <a0>, ...) via <ffi> [to <ret>]` | Supports 0..=6 `U64`/`Ptr`/`F64` arguments |
| `ffi-close` | `ffi-close !<lib> via <ffi>` | Consumes linear `DynLib` via `dlclose` |

---

## 12. Fail-Stop Trap Codes & Invariants

### Runtime Exit / Trap Codes (Linux x86-64 & AArch64)

| Exit Code | Internal Label | Stderr Diagnostic | Invariant | Trigger |
| ---: | --- | --- | --- | --- |
| `0` | — | *(none)* | — | Normal completion |
| `1` | `IrStmt::Abort` | *(none)* | — | Explicit `abort` statement |
| **`101`** | `__trap_math` | `[FAIL-STOP I-5] Arithmetic overflow/underflow/div0` | **I-5** | Checked `U64` `+`/`-`/`*`/`/`/`%` overflow/underflow/div0, shift `>= 64`, or non-finite `F64` (`NaN` / `±Inf`) |
| **`102`** | `__trap_fuel` | `[FAIL-STOP I-8] Step fuel exhausted` | **I-8** | `looping` exhausts step fuel (`r12` / `x20`) |
| **`103`** | `__trap_arena` | `[FAIL-STOP I-6] Fixed arena full` | **I-6** | `alloc-slab`, `alloc-struct`, or `str-copy` exceeds arena ceiling (`r14` / `x22`) |
| **`104`** | `__trap_oob` | `[FAIL-STOP I-2] Arena bounds violation` | **I-2** | `load-*`, `store-*`, `mem-copy`, `slice-get/set-*`, or I/O buffer outside `[ARENA_BASE, r13)` |
| **`105`** | `__trap_io` | `[FAIL-STOP I-4] File I/O error` | **I-4** | Negative syscall return on `open-read`, `open-create`, `read-fd`, `write-fd`, etc. |
| **`106`** | `IrStmt::Assert` | `[TEST FAIL] <label> (line <n>)` | — | Failed `assert <expr>` |

### Core Invariants (I-1 – I-8)

- **I-1 (Type, Exhaustiveness & Spreading Negation):** Strong static typing, exhaustive `match`, and `if no` Genitive downgrade (`no no` banned).
- **I-2 (Bounds Safety):** Every arena and slice access is hardware bounds-checked (trap **104**).
- **I-3 (Linear Resource Conservation):** `Fd`, `Sock`, `EpollFd`, `DynLib`, `Wal`, and `Key` cannot leak, double-close, or be consumed conditionally.
- **I-4 (Zero Ambient I/O):** All external effects require explicit `via` capabilities; failing OS calls trap **105** unless using `try-*`.
- **I-5 (Fail-Closed Math):** Checked `U64` arithmetic and fail-closed IEEE-754 `F64` (trap **101**); wrapping ARX is opt-in via `rol-u32` and `add-u32`.
- **I-6 (Bounded Memory):** Zero `malloc` after boot; fixed `.bss` arena (`64 KiB`–`4096 MiB`) with static 4096-slot variable table (trap **103**).
- **I-7 (Acyclic Call Graph):** 3-color DAG check bans direct/mutual recursion and proves call depth `<= 64`, stack `<= 4096` bytes.
- **I-8 (Conserved Step Fuel):** Every `looping` block is fuel-metered in `r12` / `x20` (trap **102**).

---

## 13. Testing, Modules & CLI Reference

### Inline Tests (`test` & `assert`)

`test "name" { ... }` blocks compile standalone against the file's structs, enums, `def-fn`s, and module-level `cap` declarations. Tests may declare additional local `cap`, `live`, `raw`, or `pack` bindings.

```kres
test "arithmetic check" {
    set-val of (20 + 22) to answer
    assert answer == 42
}
```

### Module Imports (`use`)

- `use std.math` / `use std.hash` / `use std.crypto` — resolves from `$KRES_STD_DIR`, executable-relative `std/`, or workspace `std/`.
- `use "relative/path.kres"` — relative file import.
- `use pkg_name.mod_name` — resolves dependencies declared in `kres.toml`.
- Import cycles are rejected with `ImportCycle`.

### CLI Reference

Installed as both `kres` and `kresc`. Note that compilation takes `<input.kres> <output>` directly (there are no `kres build` or `kres run` subcommands — execute the emitted binary directly).

```bash
# Compile to native binary or shader (default --target x64)
kres [--json] [--verify] [--proof <file.kproof>] [--arena-mb <N>] [--target x64|arm64|win64|macos-arm64|rust|wgsl] <input.kres> <output>

# Emit canonical .kvc verification condition bundle (defaults to <input>.kvc; `-` streams to stdout)
kres --emit-vc [output.kvc|-] [--json] <input.kres>

# Emit pre-execution capability/syscall/proof manifest JSON (no binary emitted)
kres --manifest [--verify] [--proof <file.kproof>] [--arena-mb <N>] <input.kres>

# Run all inline `test "..." { ... }` blocks natively
kres test <file.kres>

# Canonical formatter
kres fmt [--check] <file.kres>...

# Serverless package manager (kres.toml + SHA-256 kres.lock)
kres pkg init <name>
kres pkg add <name> --path <dir>
kres pkg add <name> --git <url> [--rev <rev>]
kres pkg lock [--verify]
kres pkg list

# Zero-dep JSON-RPC 2.0 Language Server over stdio
kres lsp
```

When `--verify` is passed without `--proof <path>`, `kres` defaults to `<input>.with_extension("kproof")`; `--proof <path>` implies `--verify`. Conflicting combinations (`--emit-vc` with `--verify`, `--proof`, or `--manifest`, or `--emit-vc -` with `--json`) exit with code `2`. On proof failure with `--json`, `kres` emits structured `I-9` errors (`ProofFileMissing`, `ProofHashMismatch`, `ProofVerificationFailed`).

**`--manifest` Proof Attestation Fields (`I-9`):**

`kres --manifest` (and `--manifest --verify`) appends deterministic proof attestation fields (wall-clock `verify_us` is reported only by `--verify --json`, never in `--manifest`):

```json
  "proof_mode": "verified",
  "unverified_contracts": 0,
  "verified_fns": [
    {"name": "add-wrap-u32", "vc_hash": "...", "obligations": 3, "no_trap": true, "associative": true, "identity": 0}
  ],
  "verified_assoc": ["add-wrap-u32"]
```

**`--target wgsl` Compute Shader Backend:**

`--target wgsl` lowers eligible `ring 0` parallel dispatches into standalone WGSL (`@workgroup_size(256)`) plus a deterministic `<output>.json` binding/dispatch manifest with zero GPU driver dependencies inside `kres`:

- `-u32` lanes use native `u32` (4-byte stride); `-u64` lanes use packed little-endian `vec2<u32>` (8-byte stride, 8-byte alignment).
- Unverified `par-map`/`par-zip` shaders track traps via workgroup `wg_trap: atomic<u32>` and report exit code `101` to `ctrl.trap_code`; `verified_no_trap` elides checked-math branches and atomics.
- `par-fold` and `par-scan` on `--target wgsl` require both `verified_no_trap` and `verified_assoc` (`--verify` with a valid `.kproof`), baking `const KRES_IDENTITY` into the shader for out-of-bounds lanes and Blelloch roots.
- The 4-entry-point hierarchical Blelloch scan supports up to `256^3 = 16,777,216` elements (`max_scan_elems`).

**Static `.bss` Layout & Win64 PE32+ `< 2 GiB` Limit:**

Native x86-64 binaries reserve a `4 KiB` (`0x1000`) boot metadata page holding `avx2_flag`/`bmi2_flag` strictly below `ARENA_BASE` (`0x9000`) so `wipe-arena` never clears boot-probed flags. On `--target win64`, PE32+ caps `SizeOfImage` strictly below `2 GiB` (`0x8000_0000`); any `--arena-mb` pushing `bss_rva + bss_vsize >= 2 GiB` is rejected at compile time.

When `--json` is passed, success emits `{"ok": true, "output": "...", "bytes": ..., "manifest": {...}}` and failure emits `{"ok": false, "errors": [{"line": ..., "invariant": "...", "kind": "...", "message": "...", "symbol": "...", "suggested_fix": "..."}]}`.

---

## 14. Complete Worked Examples

Every complete example below is standalone and verified against the `kres` compiler (`--manifest`, native execution, and `kres test`).

### Example 1: Pure `ring 0` Math, Wrapping ARX & Inline Tests

<!-- example:1 -->
```kres
cap stdout : Stdout

def-fn mix-hash ring 0 from a against b to out {
    set-val of a to h
    add-u32 !h of b
    rol-u32 !h of 13
    set-val of (h ^ b) to out
}

def-fn clamp-range ring 0 from x against hi to out {
    if x > hi {
        set-val of hi to out
    } else {
        set-val of x to out
    }
}

mix-hash from 0x12345678 against 0x9ABCDEF0 to h
clamp-range from 42 against 10 to c
out-write of "hash=" via stdout
out-num of h via stdout
out-write of "clamp=" via stdout
out-num of c via stdout

test "ring 0 mix-hash and clamp-range" {
    mix-hash from 1 against 2 to r1
    mix-hash from 1 against 2 to r2
    assert r1 == r2
    clamp-range from 25 against 10 to hi
    clamp-range from 4 against 10 to lo
    assert hi == 10
    assert lo == 4
}
```
<!-- /example:1 -->

### Example 2: `looping fuel` Euclidean GCD with Early `break`

<!-- example:2 -->
```kres
cap fuel   : Fuel
cap stdout : Stdout

def-fn gcd ring 0 from a against b fuel : Fuel to out {
    set-val of a to x
    set-val of b to y
    looping fuel of 128 {
        if y == 0 {
            break
        }
        set-val of (x % y) to r
        set-val of y to x
        set-val of r to y
    }
    set-val of x to out
}

set-fuel !fuel of 128
gcd from 1071 against 462 fuel to g
fuel-left of fuel to remaining
out-write of "gcd=" via stdout
out-num of g via stdout
out-write of "fuel_left=" via stdout
out-num of remaining via stdout

test "gcd terminates with fuel" {
    cap f : Fuel
    set-fuel !f of 64
    gcd from 48 against 18 fuel to g1
    assert g1 == 6
    gcd from 1071 against 462 fuel to g2
    assert g2 == 21
    gcd from 17 against 13 fuel to g3
    assert g3 == 1
}
```
<!-- /example:2 -->

### Example 3: `ring 1` Arena Buffer, Struct Layout & Typed Slice

<!-- example:3 -->
```kres
arena 64K
cap arena  : Arena
cap fuel   : Fuel
cap stdout : Stdout

struct Packet {
    seq : U32
    tag : U8
    len : U64
}

def-fn fill-seq ring 1 from ptr against count in arena : Arena fuel : Fuel {
    set-val of 0 to i
    looping fuel of count {
        store-u32 in arena from (ptr + (i * 4)) of (i * 10)
        add-val !i of 1
    }
}

set-fuel !fuel of 64
alloc-slab in arena of 16 to buf
fill-seq from buf against 4 in arena fuel

slice-new in arena from buf against 16 to words
slice-get-u32 in arena from words against 2 to w2
slice-set-u32 in arena !words against 2 of 999
slice-get-u32 in arena from words against 2 to w2_after

alloc-struct in arena of Packet to pkt
set-field in arena !pkt.seq of w2_after
set-field in arena !pkt.tag of 7
set-field in arena !pkt.len of 16
get-field in arena of pkt.seq to seq_val
arena-used in arena to used

out-write of "before=" via stdout
out-num of w2 via stdout
out-write of "after=" via stdout
out-num of seq_val via stdout
out-write of "used=" via stdout
out-num of used via stdout

test "arena slab, slice, and struct" {
    cap a : Arena
    cap f : Fuel
    set-fuel !f of 32
    alloc-slab in a of 16 to b
    fill-seq from b against 4 in a f
    load-u32 in a of (b + 12) to last
    assert last == 30
    alloc-struct in a of Packet to p
    set-field in a !p.tag of 42
    get-field in a of p.tag to t
    assert t == 42
}
```
<!-- /example:3 -->

### Example 4: Safe Absence (`if no`) & Non-Fatal `try-alloc-slab`

<!-- example:4 -->
```kres
arena 64K
cap arena  : Arena
cap stdout : Stdout

set-none to missing
set-val of 0 to fallback
if no missing {
    // `missing` is read-only Genitive here; mutation/unwrap is a compile error.
    set-val of 404 to fallback
}

// Non-fatal allocation backpressure (returns OptRaw instead of trapping 103)
try-alloc-slab in arena of 128 to maybe_buf
set-val of 0 to ok_flag
if no maybe_buf {
    set-val of 0 to ok_flag
} else {
    // `maybe_buf` is proven present and usable directly as a U64 pointer.
    set-val of maybe_buf to ptr
    store-u64 in arena from ptr of 0xCAFEBABE
    load-u64 in arena of ptr to v
    if v == 0xCAFEBABE {
        set-val of 1 to ok_flag
    }
}

// Requesting 1 MiB from a 64 KiB arena returns None cleanly instead of trapping 103.
try-alloc-slab in arena of 1048576 to too_big
set-val of 0 to denied_flag
if no too_big {
    set-val of 1 to denied_flag
}

out-write of "fallback=" via stdout
out-num of fallback via stdout
out-write of "ok=" via stdout
out-num of ok_flag via stdout
out-write of "denied=" via stdout
out-num of denied_flag via stdout

test "safe absence and try-alloc-slab" {
    cap a : Arena
    set-some of 55 to present
    set-val of 0 to got
    if no present {
        set-val of 1 to got
    } else {
        set-val of present to got
    }
    assert got == 55

    try-alloc-slab in a of 1048576 to big
    set-val of 0 to was_none
    if no big {
        set-val of 1 to was_none
    }
    assert was_none == 1
}
```
<!-- /example:4 -->

### Example 5: Enums & Exhaustive `match`

<!-- example:5 -->
```kres
cap stdout : Stdout

enum Posture {
    Hold,
    Advance,
    Retreat,
    Alert,
}

def-fn posture-code ring 0 of p to code {
    set-val of 0 to out
    match p {
        Posture.Hold => {
            set-val of 10 to out
        }
        Posture.Advance => {
            set-val of 20 to out
        }
        Posture.Retreat => {
            set-val of 30 to out
        }
        Posture.Alert => {
            set-val of 99 to out
        }
    }
    set-val of out to code
}

set-val of Posture.Advance to state
posture-code of state to c
out-write of "posture_code=" via stdout
out-num of c via stdout

test "exhaustive enum match" {
    posture-code of Posture.Hold to c0
    posture-code of Posture.Advance to c1
    posture-code of Posture.Retreat to c2
    posture-code of Posture.Alert to c3
    assert c0 == 10
    assert c1 == 20
    assert c2 == 30
    assert c3 == 99
}
```
<!-- /example:5 -->
