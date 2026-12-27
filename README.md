<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kres-redline-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/kres-redline-light.svg">
    <img alt="Kres" src="assets/kres-redline-dark.svg" width="220">
  </picture>
</p>

<h1 align="center">KRES</h1>

<p align="center">
  <strong>Self-hosted, bare-metal, bounded systems language & deterministic runtime.</strong><br>
  Zero external dependencies · No LLVM · No libc · Fixed-point x86-64 ELF64 compiler.
</p>

---

*Kres* (Polish for *boundary / limit / edge*) is built on negative-space invariants: define the smallest set of non-negotiable hardware laws that keep reality from breaking, enforce them statically and in silicon, and leave everything inside the boundary free.

## Core Invariants (I-1 – I-8)

- **Zero ambient I/O (`via`):** Code cannot touch stdout, disk, CLI args, sockets, or exit unless the capability is explicitly passed in.
- **Linear resource conservation (`live`):** File descriptors, sockets, and secret keys cannot be silently dropped or used after close.
- **Bounded memory (`in`):** Zero `malloc` after boot. Fixed 4 MiB zero-file-bloat `.bss` bump arena (`r13`/`r14`) with hardware bounds traps (**103** full / **104** OOB).
- **Acyclic call graph:** Compile-time 3-color DAG check mathematically bans direct and mutual recursion and proves exact worst-case stack bytes.
- **Conserved step fuel (`r12`):** Every loop iteration decrements hardware fuel (trap **102** on exhaustion).
- **Fail-closed math & absence:** Checked arithmetic (trap **101** on overflow/underflow/div-by-zero) and spreading negation (`if no x` downgrades `x` to read-only Genitive; `no no` banned).
- **Strict W^X ELF64:** 3 separate `PT_LOAD` segments (`R E` `.text`, `R` `.rodata`, `RW` `.bss`) + non-executable `PT_GNU_STACK (RW)`.

## Fixed-Point Self-Hosting Bootstrap

`selfhost/kresc.kres` (2,353 lines, 55 `def-fn`s, proven max stack **72 bytes**) compiles itself to a byte-identical fixed point:

```bash
# Stage 1 (Rust bootstrap compiler -> stage1_kresc)
cargo run --release -p kres-lang --bin kresc -- selfhost/kresc.kres /tmp/stage1_kresc

# Stage 2 & Stage 3 (Kres compiling itself)
/tmp/stage1_kresc selfhost/kresc.kres /tmp/stage2_kresc
/tmp/stage2_kresc selfhost/kresc.kres /tmp/stage3_kresc

# Fixed-point proof: stage2_kresc == stage3_kresc (144,150 bytes, identical SHA-256)
sha256sum /tmp/stage2_kresc /tmp/stage3_kresc
```

## Head-to-Head Benchmark (`bench/scan.*`)

Identical CLI file scanner/hasher (2 MiB input, checked arithmetic, rolling hash + line/byte count, bit-for-bit identical output across all binaries):

| Metric | Kres (`stage3_kresc`) | Rust (`rustc -O`) | C (`gcc -O3`) | C (`clang -O3`) |
| --- | ---: | ---: | ---: | ---: |
| **Compile time** (median) | **1.12 ms** | 105.59 ms | 59.35 ms | 53.48 ms |
| **Binary size** (stripped) | **4,340 B** | 342,576 B | 14,512 B | 14,528 B |
| **Dynamic libs (`ldd`)** | **0 (static)** | 4 | 3 | 3 |
| **Cold-start CLI**, 64 B | **0.285 ms** | 0.750 ms | 0.569 ms | 0.601 ms |
| **2 MiB scan runtime** | 17.49 ms | **9.84 ms** | 10.21 ms | 11.18 ms |

Self-compile speed: `stage3_kresc` compiles its own 2,353-line compiler in **20.16 ms** (**116,719 lines/sec**).

## Workspace Crates (`#![forbid(unsafe_code)]`, 0 external deps)

- `crates/kres-arena` — Non-`Copy` `Fuel`, cooperative `StepOutcome<T, C>`, `FixedPool<T>`, `PingPongArena`
- `crates/kres-env` — Capability traits (`Clock`, `Rng`, `BlockStore`, `Transport`) + deterministic `buggify!`
- `crates/kres-iching` — 6-bit Sensor State ($V_4$ 20-orbit classifier) split from Actuator Posture with physical veto gate
- `crates/kres-wal` — Pure-Rust SHA-256 hash-chained WAL, ping-pong superblocks, 4+1 XOR parity, fail-closed recovery
- `crates/kres-sim` — Deterministic `HostileDisk` chaos simulator (power cuts, torn writes, bit rot, misdirected writes)
- `crates/kres-lang` — Unified frontend + `emit-rust` / `emit-x64` backends (`kresc` CLI)
- `selfhost/kresc.kres` — Self-hosting Kres compiler written in Kres

## Verify Everything

```bash
cargo test --workspace
cargo test -p kres-sim --release
cargo clippy --workspace --all-targets -- -D warnings
```

## Identity (Redline)

| Token | Hex | Role |
| --- | --- | --- |
| **Redline** | `#F12743` | Yang signal / primary mark |
| **Pitch** | `#050505` | Dark canvas / light-mode Yin ink |
| **Chalk** | `#F4F1E9` | Light canvas / dark-mode Yin ink |
| **Concrete** | `#686D73` | Structural secondary |
| **Hot Orange** | `#F07835` | Warning / alert accent |
