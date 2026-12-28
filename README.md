<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/kres-readme-hero.svg">
    <source media="(prefers-color-scheme: light)" srcset="assets/kres-readme-hero-light.svg">
    <img alt="KRES — Hard outer boundaries. Unconstrained logic within." src="assets/kres-readme-hero.svg" width="100%">
  </picture>
</p>

*Kres* (Polish for *boundary / limit / edge*) is a self-hosted, bare-metal, bounded systems programming language and deterministic runtime **designed with AI agents in mind**—combining sub-millisecond compile loops, hardware-enforced safety boundaries, structured `--json` diagnostics, and pre-execution `--manifest` capability proofs with zero external dependencies, no LLVM, and no `libc`.

> **Status & Platform:** Kres is a fun experimental side project—conceived from first principles for AI-agent workflows and built collaboratively with Google's Gemini models (Neon & Helium). Native backends emit W^X binaries for **Linux x86-64** (`x64`), **Linux AArch64** (`arm64`), **Windows x86-64 PE32+** (`win64`, importing `kernel32.dll`), and **macOS Apple Silicon Mach-O** (`macos-arm64`, linking `libSystem.B.dylib` with embedded SHA-256 ad-hoc `LC_CODE_SIGNATURE`), plus `--target rust`. *(Linux x86-64 & AArch64 are live-verified on silicon/QEMU; Windows PE32+ and macOS Mach-O headers/imports/signatures are unit-tested on Linux.)* `cap ffi` is an opt-in Ring 3 escape hatch explicitly flagged in `kresc --manifest`.

## What Kres Looks Like

```kres
cap args   : Args       // explicit front-door capabilities (no ambient I/O)
cap fs     : Fs
cap arena  : Arena
cap stdout : Stdout
cap proc   : Process

arg-copy of 1 in arena via args to path
alloc-slab in arena of 4096 to buf

try-open-read of path via fs to opt_fd
if no opt_fd {          // spreading fail-closed negation: `opt_fd` is read-only here
    out-write of "error: file not found\n" via stdout
    seal-exit of 1 via proc
}
unwrap-fd !opt_fd to fd
read-fd !fd in arena of buf against 4096 via fs to nbytes
close-fd !fd via fs     // linear I-3: forgetting this is a compile error
out-num of nbytes via stdout
```

## Core Invariants (I-1 – I-8)

- **Zero ambient I/O (`via`):** Code cannot touch stdout, disk, CLI args, sockets, RNG, clock, or FFI unless the capability is explicitly passed in.
- **Linear resource conservation (`live`):** File descriptors, sockets, epoll handles, dynamic libraries, and secret keys cannot be silently dropped or used after close.
- **Bounded memory (`in`):** Zero `malloc` after boot. Configurable boot-time `.bss` arena (`arena 4M`..`4096M` or `--arena-mb N`, zero disk bloat) with hardware bounds traps (**103** full / **104** OOB) and non-fatal `try-alloc-slab` backpressure.
- **Acyclic call graph:** Compile-time 3-color DAG check mathematically bans direct and mutual recursion and proves exact worst-case stack bytes.
- **Conserved step fuel (`r12` / `x20`):** Every loop is fuel-metered (trap **102** on exhaustion).
- **Fail-closed math & absence:** Checked integer arithmetic (trap **101**), fail-closed IEEE-754 `F64` (SSE2 / AArch64 scalar FP trapping **101** on NaN/±Inf), and spreading negation (`if no x` downgrades `x` to read-only Genitive; `no no` banned).
- **4-Ring trust stratification (`ring 0..3`):** Pure compute (`0`) → Arena (`1`) → Local OS (`2`) → External Net / opt-in Dynamic FFI (`3`), verified at compile time with 0 ns runtime cost.
- **Strict W^X ELF64:** 3 separate `PT_LOAD` segments (`R E` `.text`, `R` `.rodata`, `RW` `.bss`) + non-executable `PT_GNU_STACK (RW)` on both `--target x64` and `--target arm64`.

## Fixed-Point Self-Hosting Bootstrap

`selfhost/kresc.kres` compiles itself to a byte-identical fixed point (`stage2_kresc == stage3_kresc`):

```bash
# Stage 1 (Rust bootstrap compiler -> stage1_kresc)
cargo run --release -p kres-lang --bin kresc -- selfhost/kresc.kres /tmp/stage1_kresc

# Stage 2 & Stage 3 (Kres compiling itself)
/tmp/stage1_kresc selfhost/kresc.kres /tmp/stage2_kresc
/tmp/stage2_kresc selfhost/kresc.kres /tmp/stage3_kresc

# Fixed-point proof: byte-for-byte identical SHA-256
sha256sum /tmp/stage2_kresc /tmp/stage3_kresc
```

## 4-Workload Benchmark Suite (`bench/` & `bench/suite/`)

12 interleaved, shuffled runs per workload (median runtime); bit-for-bit identical stdout verified across every compiler (`kresc`, `stage3_kresc`, `gcc 16.2 -O3`, `clang 23.1 -O3`, `rustc 1.100 -O`, `blood 0.0.22 --release`):

| Workload | Kres (`kresc` / `stage3`) | `gcc -O3` | `clang -O3` | `rustc -O` | `blood --release` | Kres Cold Compile (`kresc` / `stage3`) | Kres Size (static) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`scan`** (2 MiB I/O + hash) | 9.62 ms / **8.99 ms** | 10.03 ms | 9.64 ms | 10.07 ms | 11.16 ms | 1.88 ms / **1.05 ms** | **4,333 B** / 4,340 B |
| **`sieve`** (Primes to 2M) | 13.95 ms / 14.30 ms | 6.52 ms | **6.36 ms** | 7.48 ms | 7.47 ms | 1.79 ms / **1.02 ms** | **4,286 B** / 4,291 B |
| **`chacha`** (4 MiB ChaCha20) | 12.33 ms / 14.29 ms | 8.51 ms | 8.92 ms | 8.67 ms | **7.68 ms** | **1.94 ms** / 2.18 ms | **4,286 B** / 8,387 B |
| **`mandel`** (`F64` 512×512) | 19.13 ms *(host)* | 14.24 ms | 13.65 ms | 13.56 ms | **13.49 ms** | **2.94 ms** | **4,286 B** |

- **Compile speed:** Kres (`kresc` / `stage3`) compiles **15×–55× faster** than `gcc -O3`, **16×–63× faster** than `clang -O3`, **30×–84× faster** than `rustc -O`, and **220×–560× faster** than `blood --release`.
- **Binary size:** **4.3–8.4 KB** static zero-libc vs. stripped C (`14.5 KB`), Blood (`120–151 KB`), and stripped Rust (`338–343 KB`).
- **Compute trade-off:** With native `<<`/`>>`, 1-cycle `rol-u32`/`add-u32` (`chacha`: **26.04 → 12.33 ms**, **2.11× faster**, half the binary size), and `F64` XMM register caching (`xmm4..xmm11` + constant hoisting `xmm12..xmm15`, `mandel`: **58.34 → 19.13 ms**, **3.05× faster** with 100% fail-closed I-5 `NaN`/`±Inf` trap **101**), Kres beats all four on serial I/O + hash (`scan`) and sits within **1.34×–2.14×** of GCC/LLVM `-O3` on heavy register-bound loops without full graph-coloring register allocation or SIMD auto-vectorization.

## Tooling & Ecosystem

```bash
kres [--target x64|arm64|win64|macos-arm64|rust] [--arena-mb N] [--json] <in.kres> <out>
kres --manifest [--arena-mb N] <in.kres>     # pre-execution capability/syscall proof
kres test <file.kres>                        # native inline test runner
kres fmt [--check] <file.kres>...            # canonical formatter
kres pkg init|add|lock [--verify]|list       # serverless kres.toml + SHA-256 kres.lock
kres lsp                                     # zero-dep JSON-RPC 2.0 Language Server
```

*(Also installed as `kresc`.)*

## Workspace Map (`#![forbid(unsafe_code)]`, 0 external deps)

- `crates/kres-arena` — Non-`Copy` `Fuel`, cooperative `StepOutcome<T, C>`, `FixedPool<T>`, `PingPongArena`
- `crates/kres-env` — Capability traits (`Clock`, `Rng`, `BlockStore`, `Transport`) + deterministic `buggify!`
- `crates/kres-iching` — 6-bit Sensor State ($V_4$ 20-orbit classifier) split from Actuator Posture with physical veto gate
- `crates/kres-wal` — Pure-Rust SHA-256 hash-chained WAL, ping-pong superblocks, 4+1 XOR parity, fail-closed recovery
- `crates/kres-sim` — Deterministic `HostileDisk` chaos simulator (power cuts, torn writes, bit rot, misdirected writes)
- `crates/kres-lang` — Unified frontend, `emit-x64`, `emit-arm64`, `emit-win64`, `emit-macos-arm64`, `emit-rust`, `--json`/`--manifest`, `test`/`fmt`, `pkg`, `lsp`
- `selfhost/kresc.kres` — Self-hosting Kres compiler written in Kres
- `std/` — Zero-libc standard library (`std.math`, `std.hash`, `std.crypto`)
- `tools/kres_vault.kres` — Self-hosted RFC 8439 ChaCha20 + 256-bit Encrypt-then-MAC CLI vault (`41.8 KB` static W^X)
- `tools/kres_raycaster.kres` — Zero-libc bare-metal Wayland 640×480 3D raycaster (`33.2 KB` static W^X)
- `tools/kres_vulkan.kres` — Opt-in Ring 3 Vulkan VRAM probe & 16 MiB GPU allocator (`16.5 KB` dynamic W^X)
- `tools/kres_http_mcp.kres` — Zero-libc `epoll` HTTP/1.1 + MCP JSON-RPC 2.0 server (`27.4 KB` static W^X)

## Verify Everything

```bash
cargo test --workspace
cargo test -p kres-sim --release
cargo clippy --workspace --all-targets -- -D warnings
```

See [docs/LANGUAGE.md](docs/LANGUAGE.md) for the full language reference, and [BRAND.md](BRAND.md) for the **Cold Signal** visual identity (`#E11D3E` Signal Red · `#080D13` Deep Ink · `#E8F0F4` Ice · `#75BBD0` Electric Ice · `#526371` Slate).
