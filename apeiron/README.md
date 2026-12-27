# Kres × Phialba / Apeiron — Zero-Prior RSI (`Thinking → Knowing`)

Fast, self-contained zero-prior language acquisition harness for **Kres** (bare-metal bounded systems language, ~1.2 ms native ELF64 compiles, 2.0 MB static compiler binary with `--json` diagnostics and `--manifest` capability proofs).

## Files

- `run_kres_rsi.py` — Standalone runner script (supports `--self-test-only` on CPU with zero PyTorch dependency).
- `../../sandbox/notebooks/04_kres_zero_prior_rsi.ipynb` — Full Jupyter/Colab notebook matching `03_lfm3_blood_zero_prior_rsi.ipynb` (with Kres Trusted Kernel, Cold Signal 2×2 dashboard, and zip artifact export).

## Local Verification (CPU-Only, ~0.1 s)

```bash
cd /home/mrcoffe/.gemini/antigravity/scratch/kres
cargo build --release -p kres-lang --bin kres
KRES_BIN=$PWD/target/release/kres python3 apeiron/run_kres_rsi.py --self-test-only
```

Last verified result:
```text
ALL 8 KRES TRUSTED KERNEL SELF-TESTS PASSED (12 std + 6 ban/trap + 4 defer + 3 AZR modes + --json diag + --manifest RingViolation + LSM red-team) | mean compile=1.2 ms | total=0.11s
```

## Presets & Expected Speed

Default model: **`Qwen/Qwen2.5-Coder-3B-Instruct`** (`use_cache=True`, `allow_tf32=True`, `attn_implementation="sdpa"`, no `<think>` bloat, `max_new_tokens=512/768`, micro-batched LoRA SFT).

| Preset | Gens | `L0 → L1` Compactions | Approx. L4 Time (bf16) | Approx. T4 Time (fp16/4-bit) |
| --- | ---: | ---: | ---: | ---: |
| `fast` (default) | 3 | 1 (at gen 3) | ~5–9 min total (~2–3 min/gen) | ~12–18 min total (~4–6 min/gen) |
| `standard` | 5 | 1 (at gen 5) | ~14–20 min total (~3–4 min/gen) | ~28–38 min total (~5–7 min/gen) |
| `long_horizon` | 15 | 3 (every 5 gens) | ~35–50 min total | ~75–100 min total |

## Exact Colab Launch Commands

```bash
# 1. Start a fast L4 GPU session (bf16, ~2–4 min/gen)
colab new --gpu L4

# 2. Upload the tiny 2.0 MB Kres compiler + runner (takes < 2 s!)
colab upload /home/mrcoffe/.gemini/antigravity/scratch/kres/target/release/kres /content/kres
colab upload /home/mrcoffe/.gemini/antigravity/scratch/kres/apeiron/run_kres_rsi.py /content/run_kres_rsi.py

# 3. Run fast 3-gen RSI loop (or set PRESET=standard / long_horizon)
colab exec "chmod +x /content/kres && KRES_BIN=/content/kres MODEL_ID=Qwen/Qwen2.5-Coder-3B-Instruct LOAD_IN_4BIT=false PRESET=fast python3 /content/run_kres_rsi.py"
```

### T4 Alternative (if L4 is unavailable)

```bash
colab new --gpu T4
colab upload /home/mrcoffe/.gemini/antigravity/scratch/kres/target/release/kres /content/kres
colab upload /home/mrcoffe/.gemini/antigravity/scratch/kres/apeiron/run_kres_rsi.py /content/run_kres_rsi.py
colab exec "chmod +x /content/kres && KRES_BIN=/content/kres MODEL_ID=Qwen/Qwen2.5-Coder-3B-Instruct LOAD_IN_4BIT=true PRESET=fast python3 /content/run_kres_rsi.py"
```

## Outputs

Saved to `./phialba_kres_rsi_run/` and exported as `./phialba_kres_rsi_artifacts.zip`:
- `archive.jsonl` — Adelic LCA lineage archive
- `helpers.kres` — Promoted pure `ring 0` DreamCoder helpers
- `lsm_compaction.json` — `L0 → L1` compaction blocks & Gen-1 retention curve
- `metrics.jsonl` — Per-generation *Thinking → Knowing* metrics
- `seal_audit.jsonl` — SEAL candidate scoring audit
- `sealed_eval.json` — Disjoint Gen-999 final evaluation (Gen-0 vs Best)
- `plots/kres_thinking_to_knowing.png` — Cold Signal 2×2 dashboard
