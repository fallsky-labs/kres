<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kres-cold-signal-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/kres-cold-signal-light.svg">
    <img alt="Kres" src="assets/kres-cold-signal-dark.svg" width="220">
  </picture>
</p>

<h1 align="center">KRES</h1>

<p align="center">
  <strong>Self-hosted, bare-metal, bounded systems language & deterministic runtime.</strong><br>
  Zero external dependencies · No LLVM · No libc · Fixed-point x86-64 & bare-metal AArch64 ELF64 compiler.
</p>

---

*Kres* (Polish for *boundary / limit / edge*) is built on negative-space invariants: define the smallest set of non-negotiable hardware laws that keep reality from breaking, enforce them statically and in silicon, and leave everything inside the boundary free.

## Core Invariants (I-1 – I-8)

- **Zero ambient I/O (`via`):** Code cannot touch stdout, disk, CLI args, sockets, or exit unless the capability is explicitly passed in.
- **Linear resource conservation (`live`):** File descriptors, sockets, and secret keys cannot be silently dropped or used after close.
- **Bounded memory (`in`):** Zero `malloc` after boot. Fixed 4 MiB zero-file-bloat `.bss` bump arena (`r13`/`r14`) with hardware bounds traps (**103** full / **104** OOB).
- **Acyclic call graph:** Compile-time 3-color DAG check mathematically bans direct and mutual recursion and proves exact worst-case stack bytes.
- **Conserved step fuel (`r12`):** Every loop iteration decrements hardware fuel (trap **102** on exhaustion).
- **Fail-closed math & absence:** Checked integer arithmetic (trap **101** on overflow/underflow/div-by-zero), fail-closed IEEE-754 `F64` (SSE2 on x86-64 / NEON scalar FP on AArch64 — traps **101** on NaN/±Inf and out-of-range `f64-to-u64`), and spreading negation (`if no x` downgrades `x` to read-only Genitive; `no no` banned).
- **Strict W^X ELF64:** 3 separate `PT_LOAD` segments (`R E` `.text`, `R` `.rodata`, `RW` `.bss`) + non-executable `PT_GNU_STACK (RW)` on both `--target x64` and `--target arm64`.

## Fixed-Point Self-Hosting Bootstrap

`selfhost/kresc.kres` (4,109 lines, 78 `def-fn`s, proven max stack **80 bytes**) compiles itself to a byte-identical fixed point:

```bash
# Stage 1 (Rust bootstrap compiler -> stage1_kresc)
cargo run --release -p kres-lang --bin kresc -- selfhost/kresc.kres /tmp/stage1_kresc

# Stage 2 & Stage 3 (Kres compiling itself)
/tmp/stage1_kresc selfhost/kresc.kres /tmp/stage2_kresc
/tmp/stage2_kresc selfhost/kresc.kres /tmp/stage3_kresc

# Fixed-point proof: stage2_kresc == stage3_kresc (193,615 bytes, identical SHA-256)
sha256sum /tmp/stage2_kresc /tmp/stage3_kresc
```

## Head-to-Head Benchmark (`bench/scan.*`)

Identical CLI file scanner/hasher (2 MiB input, checked arithmetic, rolling hash + line/byte count, bit-for-bit identical output across all binaries; interleaved 50-run measurement):

| Metric | Kres (`stage3_kresc`) | Blood `0.0.22` (`--release`, prior) | Rust (`rustc -O`) | C (`gcc -O3`) | C (`clang -O3`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| **Cold compile time** (median) | **0.45 ms** | 874.95 ms *(391.99 ms obj-cached; 39.75 ms warm edit)* | 104.66 ms | 52.20 ms | 56.75 ms |
| **Binary size** (stripped) | **4,340 B** | 150,816 B *(129,568 B LTO)* | 342,568 B | 14,512 B | 14,528 B |
| **Dynamic libs (`ldd`)** | **0 (static)** | 3 | 4 | 3 | 3 |
| **Cold-start CLI**, 64 B | **0.341 ms** | 0.660 ms | 0.755 ms | 0.549 ms | 0.531 ms |
| **2 MiB scan runtime** (median / min) | **8.77 / 7.02 ms** | 9.78 / 7.96 ms *(8.39 ms LTO; 14.81 ms `--dev`)* | 9.57 / 7.48 ms | 9.39 / 7.47 ms | 9.67 / 7.58 ms |

Self-compile speed: `stage3_kresc` compiles its own compiler in **22.94 ms** (**179,155 lines/sec**).

## Workspace Crates (`#![forbid(unsafe_code)]`, 0 external deps)

- `crates/kres-arena` — Non-`Copy` `Fuel`, cooperative `StepOutcome<T, C>`, `FixedPool<T>`, `PingPongArena`
- `crates/kres-env` — Capability traits (`Clock`, `Rng`, `BlockStore`, `Transport`) + deterministic `buggify!`
- `crates/kres-iching` — 6-bit Sensor State ($V_4$ 20-orbit classifier) split from Actuator Posture with physical veto gate
- `crates/kres-wal` — Pure-Rust SHA-256 hash-chained WAL, ping-pong superblocks, 4+1 XOR parity, fail-closed recovery
- `crates/kres-sim` — Deterministic `HostileDisk` chaos simulator (power cuts, torn writes, bit rot, misdirected writes)
- `crates/kres-lang` — Unified frontend + `emit-rust` / `emit-x64` / `emit-arm64` backends (`kresc` CLI: `--target x64|arm64|rust`, `--json`, `--manifest`, `test`, `fmt`)
- `selfhost/kresc.kres` — Self-hosting Kres compiler written in Kres (`ring 0..3`, `try-alloc-slab`, peephole pass)
- `std/` — Standard Kres modules (`std.math`, `std.hash`, `std.crypto`)
- `tools/kres_vault.kres` — Self-hosted RFC 8439 ChaCha20 + 256-bit Encrypt-then-MAC CLI vault (`seal` / `verify` / `open`, 41.8 KB static W^X)
- `tools/kres_raycaster.kres` — Zero-libc bare-metal Wayland 3D raycaster

## v0.7.0 Highlights

- **Fail-closed IEEE-754 `F64`:** Decimal literals (`3.14159`, `0.5`, `-1.0`), `set-f64`/`add-f64`/`sub-f64`/`mul-f64`/`div-f64`/`sqrt-f64`/`neg-f64`/`u64-to-f64`/`f64-to-u64`/`load-f64`/`store-f64`/`out-f64`, and `F64` comparisons in `if`. Every arithmetic result checks `(bits >> 52) & 0x7FF == 0x7FF` and traps **101** (`__trap_math`) on NaN or `±Inf`.
- **Bare-Metal AArch64 Backend (`--target arm64`):** `crates/kres-lang/src/emit_arm64.rs` emits static W^X Linux `EM_AARCH64` (183) ELF64 binaries using `x19` (`VAR_BASE`), `x20` (`Fuel`), `x21` (`ARENA_PTR`), `x22` (`ARENA_END`), Linux ARM64 syscalls (`svc #0`), and embedded `__rt_print_u64`/`__rt_print_f64`/`__rt_zong` + traps **101**–**105**.
- **Built-in tooling:** `kresc test <file.kres>`, `kresc fmt [--check] <file.kres>...`, `kresc --json`, and `kresc --manifest <file.kres>`.

## Verify Everything

```bash
cargo test --workspace
cargo test -p kres-sim --release
cargo clippy --workspace --all-targets -- -D warnings
```

## Identity (Cold Signal)

| Token | Hex | Role |
| --- | --- | --- |
| **Signal Red** | `#E11D3E` | Yang signal / primary mark |
| **Deep Ink** | `#080D13` | Dark canvas / light-mode Yin ink |
| **Ice** | `#E8F0F4` | Light canvas / dark-mode Yin ink |
| **Slate** | `#526371` | Structural secondary |
| **Electric Ice** | `#75BBD0` | Secondary cold signal accent |
