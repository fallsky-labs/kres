#!/usr/bin/env python3
"""Heuristic Learning 64-City Euclidean TSP Benchmark Harness for Kres.

Generates deterministic 64-city integer-grid Euclidean TSP instances
(coordinates in [0, 1000] x [0, 1000]), evaluates exact float64 tour lengths,
enforces permutation validity and `kres --manifest` capability/safety gates,
and compares compiled native Kres ELF64 solvers against Python baselines:
  - Py-NearestNeighbor : greedy NN from city 0
  - Py-2Opt            : NN(0) + full 2-opt local search
  - Py-OrOpt-2Opt      : 8-start NN + 2-opt + Or-opt (1- and 2-city moves)

Zero external pip dependencies (Python 3 stdlib + compiled `kres` binary).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import statistics
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_KRES_BIN = Path(os.environ.get("KRES_BIN", str(REPO_ROOT / "target" / "release" / "kres")))

NUM_CITIES = 64
COORD_MAX = 1000
FORBIDDEN_CAPS = frozenset({"Fs", "Net", "Epoll", "Ffi"})

Coords = List[Tuple[int, int]]
DistMatrix = List[List[float]]
Tour = List[int]


# ---------------------------------------------------------------------------
# Instance Generation & Verification
# ---------------------------------------------------------------------------


def generate_instance(seed: int, n: int = NUM_CITIES, coord_max: int = COORD_MAX) -> Coords:
    """Generate a deterministic integer-grid TSP instance in [0, coord_max]^2."""
    rng = random.Random(seed)
    return [(rng.randint(0, coord_max), rng.randint(0, coord_max)) for _ in range(n)]


def generate_instances(count: int, seed_offset: int, n: int = NUM_CITIES) -> List[Coords]:
    return [generate_instance(seed_offset + i, n=n) for i in range(count)]


def build_dist_matrix(coords: Coords) -> DistMatrix:
    n = len(coords)
    dmat = [[0.0] * n for _ in range(n)]
    for i in range(n):
        xi, yi = coords[i]
        row = dmat[i]
        for j in range(i + 1, n):
            xj, yj = coords[j]
            d = math.hypot(xi - xj, yi - yj)
            row[j] = d
            dmat[j][i] = d
    return dmat


def verify_and_score_tour(coords: Coords, tour: Sequence[int]) -> Tuple[bool, float, str]:
    """Verify tour is a permutation of 0..N-1 and compute exact float64 length."""
    n = len(coords)
    if len(tour) != n:
        return False, float("inf"), f"wrong length {len(tour)} != {n}"
    seen = [False] * n
    for c in tour:
        if not isinstance(c, int) or c < 0 or c >= n:
            return False, float("inf"), f"city out of range: {c}"
        if seen[c]:
            return False, float("inf"), f"duplicate city: {c}"
        seen[c] = True
    total = 0.0
    for i in range(n):
        x1, y1 = coords[tour[i]]
        x2, y2 = coords[tour[(i + 1) % n]]
        total += math.hypot(x2 - x1, y2 - y1)
    return True, total, "ok"


def encode_coords_hex(coords: Coords) -> str:
    """Pack 64 (x, y) coords as 384 lowercase hex chars: xxx yyy per city."""
    return "".join(f"{x:03x}{y:03x}" for x, y in coords)


# ---------------------------------------------------------------------------
# Reference Python Baselines
# ---------------------------------------------------------------------------


def nearest_neighbor(dmat: DistMatrix, start: int = 0) -> Tour:
    n = len(dmat)
    visited = [False] * n
    tour = [start]
    visited[start] = True
    cur = start
    for _ in range(n - 1):
        row = dmat[cur]
        best_j = -1
        best_d = float("inf")
        for j in range(n):
            if not visited[j]:
                d = row[j]
                if d < best_d:
                    best_d = d
                    best_j = j
        visited[best_j] = True
        tour.append(best_j)
        cur = best_j
    return tour


def two_opt_in_place(tour: Tour, dmat: DistMatrix, eps: float = 1e-12) -> None:
    n = len(tour)
    improved = True
    while improved:
        improved = False
        for i in range(n - 1):
            a = tour[i]
            b = tour[i + 1]
            row_a = dmat[a]
            row_b = dmat[b]
            dab = row_a[b]
            j_end = n if i > 0 else n - 1
            for j in range(i + 2, j_end):
                c = tour[j]
                d = tour[(j + 1) % n]
                if row_a[c] + row_b[d] + eps < dab + dmat[c][d]:
                    tour[i + 1 : j + 1] = reversed(tour[i + 1 : j + 1])
                    b = tour[i + 1]
                    row_b = dmat[b]
                    dab = row_a[b]
                    improved = True


def or_opt_in_place(tour: Tour, dmat: DistMatrix, seg_len: int, eps: float = 1e-12) -> bool:
    """First-improvement Or-opt relocating contiguous segment of length seg_len."""
    n = len(tour)
    any_improved = False
    improved = True
    while improved:
        improved = False
        i = 0
        while i < n:
            if i + seg_len > n:
                break
            prev_i = tour[(i - 1) % n]
            first = tour[i]
            last = tour[i + seg_len - 1]
            next_i = tour[(i + seg_len) % n]
            remove_gain = dmat[prev_i][first] + dmat[last][next_i] - dmat[prev_i][next_i]

            best_delta = -eps
            best_pos = -1
            for j in range(n):
                if i - 1 <= j < i + seg_len:
                    continue
                if i == 0 and j == n - 1:
                    continue
                u = tour[j]
                v = tour[(j + 1) % n]
                delta = (dmat[u][first] + dmat[last][v] - dmat[u][v]) - remove_gain
                if delta < best_delta:
                    best_delta = delta
                    best_pos = j

            if best_pos != -1:
                seg = tour[i : i + seg_len]
                # Remove seg
                new_tour = tour[:i] + tour[i + seg_len :]
                # Find insertion index right after tour[best_pos]
                ins_after = tour[best_pos]
                ins_idx = new_tour.index(ins_after) + 1
                new_tour[ins_idx:ins_idx] = seg
                tour[:] = new_tour
                improved = True
                any_improved = True
                break
            i += 1
    return any_improved


def py_nn_solver(coords: Coords) -> Tour:
    dmat = build_dist_matrix(coords)
    return nearest_neighbor(dmat, 0)


def py_2opt_solver(coords: Coords) -> Tour:
    dmat = build_dist_matrix(coords)
    tour = nearest_neighbor(dmat, 0)
    two_opt_in_place(tour, dmat)
    return tour


def py_oropt_2opt_solver(coords: Coords, num_starts: int = 8) -> Tour:
    dmat = build_dist_matrix(coords)
    n = len(coords)
    step = max(1, n // num_starts)
    best_tour: Tour = []
    best_len = float("inf")
    for s in range(0, n, step):
        tour = nearest_neighbor(dmat, s)
        changed = True
        while changed:
            two_opt_in_place(tour, dmat)
            c1 = or_opt_in_place(tour, dmat, 1)
            c2 = or_opt_in_place(tour, dmat, 2)
            changed = c1 or c2
        ok, length, _ = verify_and_score_tour(coords, tour)
        if ok and length < best_len:
            best_len = length
            best_tour = tour
    return best_tour


# ---------------------------------------------------------------------------
# Evaluation Result Dataclass
# ---------------------------------------------------------------------------


@dataclass
class EvalSummary:
    name: str
    instances: int
    seed_offset: int
    invalid_tours: int
    mean_length: float
    min_length: float
    max_length: float
    std_length: float
    total_ms: float
    mean_ms: float
    compile_ms: Optional[float] = None
    elf_bytes: Optional[int] = None
    manifest: Optional[Dict] = None
    lengths: List[float] = None  # type: ignore[assignment]


def eval_python_solver(name: str, fn, instances: List[Coords], seed_offset: int) -> EvalSummary:
    lengths: List[float] = []
    invalid = 0
    t0 = time.perf_counter()
    for coords in instances:
        tour = fn(coords)
        ok, length, _ = verify_and_score_tour(coords, tour)
        if ok:
            lengths.append(length)
        else:
            invalid += 1
    total_ms = (time.perf_counter() - t0) * 1000.0
    valid_n = len(lengths)
    return EvalSummary(
        name=name,
        instances=len(instances),
        seed_offset=seed_offset,
        invalid_tours=invalid,
        mean_length=statistics.fmean(lengths) if valid_n else float("inf"),
        min_length=min(lengths) if valid_n else float("inf"),
        max_length=max(lengths) if valid_n else float("inf"),
        std_length=statistics.pstdev(lengths) if valid_n > 1 else 0.0,
        total_ms=total_ms,
        mean_ms=total_ms / len(instances) if instances else 0.0,
        lengths=lengths,
    )


# ---------------------------------------------------------------------------
# Kres Trusted Kernel Gate, Compilation & Evaluation
# ---------------------------------------------------------------------------


def check_manifest(kres_bin: Path, src_path: Path) -> Tuple[bool, Dict, str]:
    proc = subprocess.run(
        [str(kres_bin), "--manifest", str(src_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if proc.returncode != 0:
        return False, {}, f"manifest failed (rc={proc.returncode}): {proc.stderr.strip() or proc.stdout.strip()}"
    try:
        manifest = json.loads(proc.stdout)
    except json.JSONDecodeError as exc:
        return False, {}, f"invalid manifest JSON: {exc}\n{proc.stdout}"

    if manifest.get("recursion_free") is not True:
        return False, manifest, "manifest gate failed: recursion_free != true"
    if manifest.get("linear_leaks", -1) != 0:
        return False, manifest, f"manifest gate failed: linear_leaks={manifest.get('linear_leaks')}"
    if manifest.get("dynamic_ffi") is not False:
        return False, manifest, f"manifest gate failed: dynamic_ffi={manifest.get('dynamic_ffi')}"
    caps = set(manifest.get("capabilities", []))
    bad_caps = sorted(caps & FORBIDDEN_CAPS)
    if bad_caps:
        return False, manifest, f"manifest gate failed: forbidden capabilities {bad_caps}"
    return True, manifest, "ok"


def compile_kres(kres_bin: Path, src_path: Path, out_bin: Path) -> Tuple[bool, float, int, str]:
    t0 = time.perf_counter()
    proc = subprocess.run(
        [str(kres_bin), str(src_path), str(out_bin)],
        capture_output=True,
        text=True,
        timeout=60,
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0
    if proc.returncode != 0:
        return False, compile_ms, 0, proc.stderr.strip() or proc.stdout.strip()
    elf_bytes = out_bin.stat().st_size if out_bin.exists() else 0
    return True, compile_ms, elf_bytes, "ok"


def parse_tour_output(text: str) -> List[int]:
    return [int(tok) for tok in re.findall(r"\d+", text)]


def eval_kres_file(
    kres_bin: Path,
    src_path: Path,
    instances: List[Coords],
    seed_offset: int,
    per_instance_timeout_s: float = 5.0,
) -> Tuple[bool, EvalSummary, str]:
    ok_m, manifest, msg_m = check_manifest(kres_bin, src_path)
    if not ok_m:
        dummy = EvalSummary(src_path.name, len(instances), seed_offset, len(instances),
                            float("inf"), float("inf"), float("inf"), 0.0, 0.0, 0.0,
                            manifest=manifest, lengths=[])
        return False, dummy, msg_m

    with tempfile.TemporaryDirectory(prefix="kres_tsp_") as tmpdir:
        out_bin = Path(tmpdir) / "solver_elf64"
        ok_c, compile_ms, elf_bytes, msg_c = compile_kres(kres_bin, src_path, out_bin)
        if not ok_c:
            dummy = EvalSummary(src_path.name, len(instances), seed_offset, len(instances),
                                float("inf"), float("inf"), float("inf"), 0.0, 0.0, 0.0,
                                compile_ms=compile_ms, elf_bytes=0, manifest=manifest, lengths=[])
            return False, dummy, f"compile failed: {msg_c}"

        lengths: List[float] = []
        invalid = 0
        fail_reasons: List[str] = []
        total_ms = 0.0

        for idx, coords in enumerate(instances):
            arg_hex = encode_coords_hex(coords)
            t0 = time.perf_counter()
            try:
                proc = subprocess.run(
                    [str(out_bin), arg_hex],
                    capture_output=True,
                    text=True,
                    timeout=per_instance_timeout_s,
                )
            except subprocess.TimeoutExpired:
                total_ms += (time.perf_counter() - t0) * 1000.0
                invalid += 1
                fail_reasons.append(f"inst {idx}: timeout")
                continue
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            total_ms += elapsed_ms

            if proc.returncode != 0:
                invalid += 1
                err_txt = (proc.stderr or "").strip()
                fail_reasons.append(f"inst {idx}: rc={proc.returncode} {err_txt}")
                continue

            tour = parse_tour_output(proc.stdout)
            ok_t, length, msg_t = verify_and_score_tour(coords, tour)
            if not ok_t:
                invalid += 1
                fail_reasons.append(f"inst {idx}: {msg_t}")
                continue
            lengths.append(length)

        valid_n = len(lengths)
        summary = EvalSummary(
            name=f"Kres({src_path.name})",
            instances=len(instances),
            seed_offset=seed_offset,
            invalid_tours=invalid,
            mean_length=statistics.fmean(lengths) if valid_n else float("inf"),
            min_length=min(lengths) if valid_n else float("inf"),
            max_length=max(lengths) if valid_n else float("inf"),
            std_length=statistics.pstdev(lengths) if valid_n > 1 else 0.0,
            total_ms=total_ms,
            mean_ms=total_ms / len(instances) if instances else 0.0,
            compile_ms=compile_ms,
            elf_bytes=elf_bytes,
            manifest=manifest,
            lengths=lengths,
        )
        detail = "ok" if not fail_reasons else "; ".join(fail_reasons[:5])
        return (invalid == 0), summary, detail


# ---------------------------------------------------------------------------
# Reporting & CLI
# ---------------------------------------------------------------------------


def print_table(results: List[EvalSummary], ref_names: Tuple[str, ...] = ("Py-NearestNeighbor", "Py-2Opt", "Py-OrOpt-2Opt")) -> None:
    by_name = {r.name: r for r in results}
    hdr = f"{'Solver':<28} {'Valid':>7} {'Mean Len':>10} {'Std':>8} {'Min':>9} {'Max':>9} {'ms/inst':>9}"
    print(hdr)
    print("-" * len(hdr))
    for r in results:
        valid_str = f"{r.instances - r.invalid_tours}/{r.instances}"
        print(
            f"{r.name:<28} {valid_str:>7} {r.mean_length:>10.2f} {r.std_length:>8.2f} "
            f"{r.min_length:>9.2f} {r.max_length:>9.2f} {r.mean_ms:>9.3f}"
        )
    print()
    kres_res = [r for r in results if r.compile_ms is not None]
    for kr in kres_res:
        print(f"Kres artifact: {kr.name} | compile={kr.compile_ms:.2f} ms | ELF64={kr.elf_bytes} bytes")
        if kr.manifest:
            caps = kr.manifest.get("capabilities", [])
            print(
                f"Manifest gate: PASS | max_ring={kr.manifest.get('max_ring')} | "
                f"recursion_free={kr.manifest.get('recursion_free')} | "
                f"linear_leaks={kr.manifest.get('linear_leaks')} | "
                f"dynamic_ffi={kr.manifest.get('dynamic_ffi')} | "
                f"max_ram_bytes={kr.manifest.get('max_ram_bytes')} | caps={caps}"
            )
        for rn in ref_names:
            ref = by_name.get(rn)
            if ref and math.isfinite(ref.mean_length) and math.isfinite(kr.mean_length):
                delta_pct = ((kr.mean_length - ref.mean_length) / ref.mean_length) * 100.0
                speedup = (ref.mean_ms / kr.mean_ms) if kr.mean_ms > 0 else float("inf")
                print(
                    f"  vs {rn:<18}: {delta_pct:+6.2f}% tour length | "
                    f"{speedup:6.2f}x faster wall-clock ({ref.mean_ms:.3f} ms vs {kr.mean_ms:.3f} ms)"
                )


def main() -> int:
    parser = argparse.ArgumentParser(description="64-City Euclidean TSP HL Benchmark for Kres")
    parser.add_argument("--eval-file", type=Path, default=None, help="Path to .kres TSP solver file")
    parser.add_argument("--instances", type=int, default=20, help="Number of TSP instances")
    parser.add_argument("--seed-offset", type=int, default=12345, help="Deterministic seed offset")
    parser.add_argument("--kres-bin", type=Path, default=DEFAULT_KRES_BIN, help="Path to kres compiler binary")
    parser.add_argument("--timeout", type=float, default=5.0, help="Per-instance timeout in seconds")
    parser.add_argument("--skip-baselines", action="store_true", help="Skip Python baseline runs")
    parser.add_argument("--json", action="store_true", help="Emit JSON summary")
    args = parser.parse_args()

    instances = generate_instances(args.instances, args.seed_offset, n=NUM_CITIES)
    results: List[EvalSummary] = []

    if not args.skip_baselines:
        results.append(eval_python_solver("Py-NearestNeighbor", py_nn_solver, instances, args.seed_offset))
        results.append(eval_python_solver("Py-2Opt", py_2opt_solver, instances, args.seed_offset))
        results.append(eval_python_solver("Py-OrOpt-2Opt", py_oropt_2opt_solver, instances, args.seed_offset))

    exit_code = 0
    detail = "ok"
    if args.eval_file is not None:
        if not args.kres_bin.exists():
            print(f"ERROR: kres binary not found at {args.kres_bin}")
            return 2
        if not args.eval_file.exists():
            print(f"ERROR: solver file not found at {args.eval_file}")
            return 2
        ok, ksum, detail = eval_kres_file(
            args.kres_bin,
            args.eval_file,
            instances,
            args.seed_offset,
            per_instance_timeout_s=args.timeout,
        )
        results.append(ksum)
        if not ok:
            exit_code = 1

    if args.json:
        payload = {
            "seed_offset": args.seed_offset,
            "instances": args.instances,
            "num_cities": NUM_CITIES,
            "detail": detail,
            "results": [
                {
                    "name": r.name,
                    "valid": r.instances - r.invalid_tours,
                    "instances": r.instances,
                    "invalid_tours": r.invalid_tours,
                    "mean_length": r.mean_length,
                    "std_length": r.std_length,
                    "min_length": r.min_length,
                    "max_length": r.max_length,
                    "total_ms": r.total_ms,
                    "mean_ms": r.mean_ms,
                    "compile_ms": r.compile_ms,
                    "elf_bytes": r.elf_bytes,
                    "manifest": r.manifest,
                }
                for r in results
            ],
        }
        print(json.dumps(payload, indent=2))
    else:
        print(f"=== 64-City Euclidean TSP Benchmark | seed_offset={args.seed_offset} | instances={args.instances} ===")
        print_table(results)
        if args.eval_file is not None and detail != "ok":
            print(f"\nFAILURES: {detail}")

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
