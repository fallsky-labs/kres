#!/usr/bin/env python3
"""Apeiron x Kres: Evolving Native ELF64 Othello Bots with Zero Neural Nets.

Evolves standalone, capability-gated native x86-64 ELF64 Othello (Reversi)
engines written in Kres (~4-10 KB each, ~1-3 ms compile time, zero libc,
zero LLVM, zero forbidden capabilities) using a 3-objective Pareto stepping-stone
archive against deterministic reference opponents:
  - Ref-Random
  - Ref-Greedy
  - Ref-Positional
  - Ref-AlphaBeta2

Zero external pip dependencies (Python 3 stdlib + compiled `kres` binary).
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import random
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parent
DEFAULT_KRES_BIN = Path(os.environ.get("KRES_BIN", str(REPO_ROOT / "target" / "release" / "kres")))
BEST_KRES_OUT = SCRIPT_DIR / "best_othello_bot.kres"

# ---------------------------------------------------------------------------
# 64-bit Bitboard Constants (bit index = row * 8 + col, A1 = 0, H8 = 63)
# ---------------------------------------------------------------------------

FULL_MASK = 0xFFFFFFFFFFFFFFFF
NOT_A_FILE = 0xFEFEFEFEFEFEFEFE
NOT_H_FILE = 0x7F7F7F7F7F7F7F7F

DIRECTIONS: Tuple[Tuple[int, int, int], ...] = (
    (1, 1, NOT_A_FILE),   # E:  << 1
    (-1, 1, NOT_H_FILE),  # W:  >> 1
    (1, 8, FULL_MASK),    # S:  << 8
    (-1, 8, FULL_MASK),   # N:  >> 8
    (1, 9, NOT_A_FILE),   # SE: << 9
    (1, 7, NOT_H_FILE),   # SW: << 7
    (-1, 7, NOT_A_FILE),  # NE: >> 7
    (-1, 9, NOT_H_FILE),  # NW: >> 9
)


def _mask_from_coords(coords: Sequence[Tuple[int, int]]) -> int:
    m = 0
    for r, c in coords:
        m |= 1 << (r * 8 + c)
    return m


CORNER_MASK = _mask_from_coords([(0, 0), (0, 7), (7, 0), (7, 7)])
X_MASK = _mask_from_coords([(1, 1), (1, 6), (6, 1), (6, 6)])
C_MASK = _mask_from_coords([(0, 1), (1, 0), (0, 6), (1, 7), (6, 0), (7, 1), (6, 7), (7, 6)])
EDGE_B_MASK = _mask_from_coords([(0, 2), (0, 5), (7, 2), (7, 5), (2, 0), (5, 0), (2, 7), (5, 7)])
EDGE_MID_MASK = _mask_from_coords([(0, 3), (0, 4), (7, 3), (7, 4), (3, 0), (4, 0), (3, 7), (4, 7)])
INNER_DIAG_MASK = _mask_from_coords([(2, 2), (2, 5), (5, 2), (5, 5)])
INNER_EDGE_MASK = _mask_from_coords(
    [(1, 2), (1, 3), (1, 4), (1, 5), (6, 2), (6, 3), (6, 4), (6, 5),
     (2, 1), (3, 1), (4, 1), (5, 1), (2, 6), (3, 6), (4, 6), (5, 6)]
)
SWEET16_MASK = _mask_from_coords(
    [(2, 3), (2, 4), (5, 3), (5, 4), (3, 2), (4, 2), (3, 5), (4, 5)]
)
CENTER_MASK = _mask_from_coords([(3, 3), (3, 4), (4, 3), (4, 4)])

CORNER_ADJ: Tuple[Tuple[int, int, int], ...] = (
    (1 << 0, 1 << 9, (1 << 1) | (1 << 8)),
    (1 << 7, 1 << 14, (1 << 6) | (1 << 15)),
    (1 << 56, 1 << 49, (1 << 48) | (1 << 57)),
    (1 << 63, 1 << 54, (1 << 55) | (1 << 62)),
)

# Classic 8x8 positional matrix for reference opponents
POS_MATRIX: Tuple[int, ...] = (
    100, -20,  10,   5,   5,  10, -20, 100,
    -20, -50,  -2,  -2,  -2,  -2, -50, -20,
     10,  -2,   5,   1,   1,   5,  -2,  10,
      5,  -2,   1,   0,   0,   1,  -2,   5,
      5,  -2,   1,   0,   0,   1,  -2,   5,
     10,  -2,   5,   1,   1,   5,  -2,  10,
    -20, -50,  -2,  -2,  -2,  -2, -50, -20,
    100, -20,  10,   5,   5,  10, -20, 100,
)

INIT_BLACK = (1 << 28) | (1 << 35)  # D4=27(W), E4=28(B), D5=35(B), E5=36(W)
INIT_WHITE = (1 << 27) | (1 << 36)

# ---------------------------------------------------------------------------
# Fast Bitboard Othello Engine
# ---------------------------------------------------------------------------


def _shift(bb: int, sign: int, amt: int, mask: int) -> int:
    if sign > 0:
        return ((bb << amt) & FULL_MASK) & mask
    return (bb >> amt) & mask


def legal_moves(my: int, opp: int) -> int:
    empty = FULL_MASK ^ (my | opp)
    moves = 0
    for sign, amt, mask in DIRECTIONS:
        t = _shift(my, sign, amt, mask) & opp
        t |= _shift(t, sign, amt, mask) & opp
        t |= _shift(t, sign, amt, mask) & opp
        t |= _shift(t, sign, amt, mask) & opp
        t |= _shift(t, sign, amt, mask) & opp
        t |= _shift(t, sign, amt, mask) & opp
        moves |= _shift(t, sign, amt, mask) & empty
    return moves


def compute_flips(my: int, opp: int, sq: int) -> int:
    mv = 1 << sq
    flips = 0
    for sign, amt, mask in DIRECTIONS:
        cand = _shift(mv, sign, amt, mask) & opp
        cand |= _shift(cand, sign, amt, mask) & opp
        cand |= _shift(cand, sign, amt, mask) & opp
        cand |= _shift(cand, sign, amt, mask) & opp
        cand |= _shift(cand, sign, amt, mask) & opp
        cand |= _shift(cand, sign, amt, mask) & opp
        if _shift(cand, sign, amt, mask) & my:
            flips |= cand
    return flips


def apply_move(my: int, opp: int, sq: int) -> Tuple[int, int]:
    mv = 1 << sq
    flips = compute_flips(my, opp, sq)
    return (my | mv | flips, opp ^ flips)


def popcount(x: int) -> int:
    return x.bit_count()


def iter_squares(mask: int) -> List[int]:
    out: List[int] = []
    while mask:
        lsb = mask & -mask
        out.append(lsb.bit_length() - 1)
        mask ^= lsb
    return out


# ---------------------------------------------------------------------------
# Deterministic Reference Opponents
# ---------------------------------------------------------------------------


def ref_random_move(my: int, opp: int, rng: random.Random) -> int:
    moves = iter_squares(legal_moves(my, opp))
    return rng.choice(moves)


def ref_greedy_move(my: int, opp: int) -> int:
    best_sq = -1
    best_flips = -1
    for sq in iter_squares(legal_moves(my, opp)):
        fl = popcount(compute_flips(my, opp, sq))
        if fl > best_flips:
            best_flips = fl
            best_sq = sq
    return best_sq


def _matrix_score(my: int, opp: int, dynamic_xc: bool = False) -> int:
    score = 0
    empty = FULL_MASK ^ (my | opp)
    x_empty = 0
    c_empty = 0
    if dynamic_xc:
        for cm, xm, c_m in CORNER_ADJ:
            if empty & cm:
                x_empty |= xm
                c_empty |= c_m
    bb = my
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        if dynamic_xc and (lsb & x_empty):
            score -= 50
        elif dynamic_xc and (lsb & c_empty):
            score -= 20
        elif dynamic_xc and (lsb & (X_MASK | C_MASK)):
            score += 4
        else:
            score += POS_MATRIX[sq]
        bb ^= lsb
    bb = opp
    while bb:
        lsb = bb & -bb
        sq = lsb.bit_length() - 1
        if dynamic_xc and (lsb & x_empty):
            score += 50
        elif dynamic_xc and (lsb & c_empty):
            score += 20
        elif dynamic_xc and (lsb & (X_MASK | C_MASK)):
            score -= 4
        else:
            score -= POS_MATRIX[sq]
        bb ^= lsb
    return score


def ref_positional_move(my: int, opp: int) -> int:
    best_sq = -1
    best_val = -10**9
    for sq in iter_squares(legal_moves(my, opp)):
        nmy, nopp = apply_move(my, opp, sq)
        my_mob = popcount(legal_moves(nmy, nopp))
        opp_mob = popcount(legal_moves(nopp, nmy))
        val = _matrix_score(nmy, nopp, dynamic_xc=False) + 2 * (my_mob - opp_mob)
        if val > best_val:
            best_val = val
            best_sq = sq
    return best_sq


def _ab2_eval(my: int, opp: int) -> int:
    my_m = legal_moves(my, opp)
    opp_m = legal_moves(opp, my)
    if my_m == 0 and opp_m == 0:
        diff = popcount(my) - popcount(opp)
        if diff > 0:
            return 100000 + diff
        if diff < 0:
            return -100000 + diff
        return 0
    return _matrix_score(my, opp, dynamic_xc=True) + 8 * (popcount(my_m) - popcount(opp_m))


def ref_alphabeta2_move(my: int, opp: int) -> int:
    moves = iter_squares(legal_moves(my, opp))
    best_sq = moves[0]
    alpha = -10**9
    beta = 10**9
    for sq in moves:
        nmy, nopp = apply_move(my, opp, sq)
        opp_moves = iter_squares(legal_moves(nopp, nmy))
        if not opp_moves:
            val = _ab2_eval(nmy, nopp)
        else:
            worst = 10**9
            for osq in opp_moves:
                anopp, anmy = apply_move(nopp, nmy, osq)
                v = _ab2_eval(anmy, anopp)
                if v < worst:
                    worst = v
                    if worst <= alpha:
                        break
            val = worst
        if val > alpha:
            alpha = val
            best_sq = sq
        if alpha >= beta:
            break
    return best_sq


# ---------------------------------------------------------------------------
# Evolvable Kres Bot Genome & Code Synthesizer
# ---------------------------------------------------------------------------

ALLOWED_CAPS = {"Arena", "Fuel", "Args", "Stdout", "Process"}
FORBIDDEN_CAPS = {"Fs", "Net", "Epoll", "Ffi", "Clock", "Rng"}


@dataclass
class OthelloGenome:
    genome_id: int
    generation: int
    parent_ids: List[int] = field(default_factory=list)
    mutation_tag: str = "seed"

    # Positional weights (symmetric bitboard masks)
    w_corner: int = 0
    w_x_empty: int = 0
    w_x_occ: int = 0
    w_c_empty: int = 0
    w_c_occ: int = 0
    w_edge_b: int = 0
    w_edge_mid: int = 0
    w_inner_diag: int = 0
    w_inner_edge: int = 0
    w_sweet16: int = 0
    w_center: int = 0

    # Flip-count weights & phase switch
    use_phase_switch: bool = False
    endgame_ply: int = 44  # disc count threshold for late-game phase
    w_flip_early: int = 1
    w_flip_late: int = 1
    w_disc_late: int = 0

    # Structural algorithmic modules (compiled directly into native Kres)
    use_mobility: bool = False
    w_opp_mob: int = 0
    w_my_mob: int = 0

    use_corner_guard: bool = False
    w_give_corner: int = 0

    use_frontier: bool = False
    w_frontier: int = 0

    use_stability: bool = False
    w_stable_edge: int = 0

    use_parity: bool = False
    w_parity: int = 0

    use_2ply: bool = False
    w_2ply_pass_bonus: int = 0

    def active_features(self) -> List[str]:
        feats: List[str] = []
        if any(
            getattr(self, k) != 0
            for k in (
                "w_corner", "w_x_empty", "w_x_occ", "w_c_empty", "w_c_occ",
                "w_edge_b", "w_edge_mid", "w_inner_diag", "w_inner_edge",
                "w_sweet16", "w_center",
            )
        ):
            feats.append("pos")
        if self.use_phase_switch:
            feats.append(f"phase@{self.endgame_ply}")
        if self.use_mobility:
            feats.append("mob")
        if self.use_corner_guard:
            feats.append("cguard")
        if self.use_frontier:
            feats.append("front")
        if self.use_stability:
            feats.append("stab")
        if self.use_parity:
            feats.append("par")
        if self.use_2ply:
            feats.append("2ply")
        return feats

    def summary(self) -> str:
        feats = ",".join(self.active_features()) or "greedy"
        return (
            f"id={self.genome_id:02d} g={self.generation} [{feats}] "
            f"cor={self.w_corner} x={self.w_x_empty} c={self.w_c_empty} "
            f"eb={self.w_edge_b} em={self.w_edge_mid} "
            f"fe={self.w_flip_early} fl={self.w_flip_late} dl={self.w_disc_late} "
            f"om={self.w_opp_mob} mm={self.w_my_mob} gc={self.w_give_corner} "
            f"fr={self.w_frontier} st={self.w_stable_edge} pa={self.w_parity}"
        )


def _emit_signed_term(lines: List[str], var: str, coeff: int, count_var: str, indent: str = "    ") -> None:
    if coeff == 0:
        return
    if coeff > 0:
        lines.append(f"{indent}add-val !{var} of ({count_var} * {coeff})")
    else:
        lines.append(f"{indent}sub-val !{var} of ({count_var} * {-coeff})")


def _emit_dir_legal(lines: List[str], sign: int, amt: int, mask: int) -> None:
    op = "<<" if sign > 0 else ">>"
    mh = f"0x{mask:016X}"
    lines.append(f"    set-val of (((my {op} {amt}) & {mh}) & opp) to t")
    for _ in range(5):
        lines.append(f"    set-val of (t | (((t {op} {amt}) & {mh}) & opp)) to t")
    lines.append(f"    set-val of (moves | (((t {op} {amt}) & {mh}) & empty)) to moves")


def _emit_dir_flips(lines: List[str], sign: int, amt: int, mask: int) -> None:
    op = "<<" if sign > 0 else ">>"
    mh = f"0x{mask:016X}"
    lines.append(f"    set-val of (((mv {op} {amt}) & {mh}) & opp) to cand")
    for _ in range(5):
        lines.append(f"    set-val of (cand | (((cand {op} {amt}) & {mh}) & opp)) to cand")
    lines.append(f"    if (((cand {op} {amt}) & {mh}) & my) != 0 {{")
    lines.append("        set-val of (acc | cand) to acc")
    lines.append("    }")


def _emit_stable_edge_fn(lines: List[str]) -> None:
    lines.append("def-fn stable-edges ring 0 of bb to out {")
    lines.append("    set-val of 0 to s")
    rays = [
        (1 << 0, "<<", 1, NOT_A_FILE),
        (1 << 0, "<<", 8, FULL_MASK),
        (1 << 7, ">>", 1, NOT_H_FILE),
        (1 << 7, "<<", 8, FULL_MASK),
        (1 << 56, "<<", 1, NOT_A_FILE),
        (1 << 56, ">>", 8, FULL_MASK),
        (1 << 63, ">>", 1, NOT_H_FILE),
        (1 << 63, ">>", 8, FULL_MASK),
    ]
    for corner_bit, op, amt, mask in rays:
        ch = f"0x{corner_bit:016X}"
        mh = f"0x{mask:016X}"
        lines.append(f"    if (bb & {ch}) != 0 {{")
        lines.append(f"        set-val of {ch} to r")
        for _ in range(6):
            lines.append(f"        set-val of (r | (((r {op} {amt}) & {mh}) & bb)) to r")
        lines.append("        set-val of (s | r) to s")
        lines.append("    }")
    lines.append("    popcount of s to out")
    lines.append("}")
    lines.append("")


def synthesize_kres_source(g: OthelloGenome) -> str:
    """Synthesize a standalone, readable, verified .kres Othello bot from a genome."""
    lines: List[str] = [
        f"// Evolved Kres Othello Bot (genome id={g.genome_id}, gen={g.generation})",
        f"// Features: {', '.join(g.active_features()) or 'greedy-baseline'}",
        "// Capabilities: Arena, Fuel, Args, Stdout, Process (zero Fs/Net/Epoll/Ffi)",
        "",
        "arena 64K",
        "cap arena  : Arena",
        "cap fuel   : Fuel",
        "cap args   : Args",
        "cap stdout : Stdout",
        "cap proc   : Process",
        "",
        "def-fn popcount ring 0 of x to out {",
        "    set-val of x to c",
        "    set-val of (c - ((c >> 1) & 0x5555555555555555)) to c",
        "    set-val of ((c & 0x3333333333333333) + ((c >> 2) & 0x3333333333333333)) to c",
        "    set-val of ((c + (c >> 4)) & 0x0F0F0F0F0F0F0F0F) to c",
        "    set-val of (c + (c >> 8)) to c",
        "    set-val of (c + (c >> 16)) to c",
        "    set-val of ((c + (c >> 32)) & 0x7F) to out",
        "}",
        "",
        "def-fn parse-hex ring 1 of ptr in arena : Arena fuel : Fuel to out {",
        "    set-val of 0 to acc",
        "    set-val of 0 to i",
        "    looping fuel of 16 {",
        "        load-u8 in arena of (ptr + i) to ch",
        "        set-val of 0 to nib",
        "        if ch >= 48 and ch <= 57 {",
        "            set-val of (ch - 48) to nib",
        "        } else {",
        "            if ch >= 97 and ch <= 102 {",
        "                set-val of (ch - 87) to nib",
        "            } else {",
        "                if ch >= 65 and ch <= 70 {",
        "                    set-val of (ch - 55) to nib",
        "                }",
        "            }",
        "        }",
        "        set-val of ((acc << 4) | nib) to acc",
        "        add-val !i of 1",
        "    }",
        "    set-val of acc to out",
        "}",
        "",
        "def-fn legal-moves ring 0 from my against opp to out {",
        "    set-val of (0xFFFFFFFFFFFFFFFF ^ (my | opp)) to empty",
        "    set-val of 0 to moves",
    ]
    for sign, amt, mask in DIRECTIONS:
        _emit_dir_legal(lines, sign, amt, mask)
    lines.extend(["    set-val of moves to out", "}", ""])

    lines.append("def-fn compute-flips ring 0 from my against opp !mv to flips {")
    lines.append("    set-val of 0 to acc")
    for sign, amt, mask in DIRECTIONS:
        _emit_dir_flips(lines, sign, amt, mask)
    lines.extend(["    set-val of acc to flips", "}", ""])

    if g.use_frontier and g.w_frontier != 0:
        lines.extend([
            "def-fn count-frontier ring 0 from bb against empty to out {",
            "    set-val of 0 to adj",
            "    set-val of (adj | ((empty << 1) & 0xFEFEFEFEFEFEFEFE)) to adj",
            "    set-val of (adj | ((empty >> 1) & 0x7F7F7F7F7F7F7F7F)) to adj",
            "    set-val of (adj | (empty << 8)) to adj",
            "    set-val of (adj | (empty >> 8)) to adj",
            "    set-val of (adj | ((empty << 9) & 0xFEFEFEFEFEFEFEFE)) to adj",
            "    set-val of (adj | ((empty << 7) & 0x7F7F7F7F7F7F7F7F)) to adj",
            "    set-val of (adj | ((empty >> 7) & 0xFEFEFEFEFEFEFEFE)) to adj",
            "    set-val of (adj | ((empty >> 9) & 0x7F7F7F7F7F7F7F7F)) to adj",
            "    popcount of (bb & adj) to out",
            "}",
            "",
        ])

    if g.use_stability and g.w_stable_edge != 0:
        _emit_stable_edge_fn(lines)

    # Pure ring-0 position evaluator (always biased by 10_000_000 so U64 never underflows)
    lines.extend([
        "def-fn eval-board ring 0 from my against opp to out {",
        "    set-val of 10000000 to score",
        "    set-val of (0xFFFFFFFFFFFFFFFF ^ (my | opp)) to empty",
        "    popcount of (my | opp) to discs",
    ])

    # Dynamic corner-adjacent masks when needed
    need_xc_empty = (g.w_x_empty != 0) or (g.w_c_empty != 0) or (g.w_x_occ != 0) or (g.w_c_occ != 0)
    if need_xc_empty:
        lines.append("    set-val of 0 to x_emp")
        lines.append("    set-val of 0 to c_emp")
        for cm, xm, c_m in CORNER_ADJ:
            lines.append(f"    if (empty & 0x{cm:016X}) != 0 {{")
            lines.append(f"        set-val of (x_emp | 0x{xm:016X}) to x_emp")
            lines.append(f"        set-val of (c_emp | 0x{c_m:016X}) to c_emp")
            lines.append("    }")
        if g.w_x_occ != 0:
            lines.append(f"    set-val of (0x{X_MASK:016X} ^ x_emp) to x_occ")
        if g.w_c_occ != 0:
            lines.append(f"    set-val of (0x{C_MASK:016X} ^ c_emp) to c_occ")

    def emit_diff_mask(tag: str, mask_expr: str, coeff: int) -> None:
        if coeff == 0:
            return
        lines.append(f"    popcount of (my & {mask_expr}) to my_{tag}")
        lines.append(f"    popcount of (opp & {mask_expr}) to op_{tag}")
        _emit_signed_term(lines, "score", coeff, f"my_{tag}")
        _emit_signed_term(lines, "score", -coeff, f"op_{tag}")

    emit_diff_mask("cor", f"0x{CORNER_MASK:016X}", g.w_corner)
    if g.w_x_empty != 0:
        emit_diff_mask("xe", "x_emp", g.w_x_empty)
    if g.w_x_occ != 0:
        emit_diff_mask("xo", "x_occ", g.w_x_occ)
    if g.w_c_empty != 0:
        emit_diff_mask("ce", "c_emp", g.w_c_empty)
    if g.w_c_occ != 0:
        emit_diff_mask("co", "c_occ", g.w_c_occ)
    emit_diff_mask("eb", f"0x{EDGE_B_MASK:016X}", g.w_edge_b)
    emit_diff_mask("em", f"0x{EDGE_MID_MASK:016X}", g.w_edge_mid)
    emit_diff_mask("id", f"0x{INNER_DIAG_MASK:016X}", g.w_inner_diag)
    emit_diff_mask("ie", f"0x{INNER_EDGE_MASK:016X}", g.w_inner_edge)
    emit_diff_mask("sw", f"0x{SWEET16_MASK:016X}", g.w_sweet16)
    emit_diff_mask("ct", f"0x{CENTER_MASK:016X}", g.w_center)

    # Late-game disc differential
    if g.use_phase_switch and g.w_disc_late != 0:
        lines.append(f"    if discs >= {g.endgame_ply} {{")
        lines.append("        popcount of my to mc")
        lines.append("        popcount of opp to oc")
        _emit_signed_term(lines, "score", g.w_disc_late, "mc", indent="        ")
        _emit_signed_term(lines, "score", -g.w_disc_late, "oc", indent="        ")
        lines.append("    }")

    # Mobility terms
    need_opp_leg = (g.use_mobility and g.w_opp_mob != 0) or (g.use_corner_guard and g.w_give_corner != 0)
    if need_opp_leg:
        lines.append("    legal-moves from opp against my to opp_leg")
    if g.use_mobility and g.w_opp_mob != 0:
        lines.append("    popcount of opp_leg to opp_mob")
        _emit_signed_term(lines, "score", -g.w_opp_mob, "opp_mob")
    if g.use_mobility and g.w_my_mob != 0:
        lines.append("    legal-moves from my against opp to my_leg")
        lines.append("    popcount of my_leg to my_mob")
        _emit_signed_term(lines, "score", g.w_my_mob, "my_mob")

    # Corner-giveaway check (can opponent immediately capture a corner?)
    if g.use_corner_guard and g.w_give_corner != 0:
        lines.append(f"    popcount of (opp_leg & 0x{CORNER_MASK:016X}) to opp_cor_mvs")
        _emit_signed_term(lines, "score", -g.w_give_corner, "opp_cor_mvs")

    # Frontier disc differential (fewer frontier discs is better)
    if g.use_frontier and g.w_frontier != 0:
        lines.append("    count-frontier from my against empty to my_fr")
        lines.append("    count-frontier from opp against empty to op_fr")
        _emit_signed_term(lines, "score", -g.w_frontier, "my_fr")
        _emit_signed_term(lines, "score", g.w_frontier, "op_fr")

    # Corner-anchored stable edges
    if g.use_stability and g.w_stable_edge != 0:
        lines.append("    stable-edges of my to my_st")
        lines.append("    stable-edges of opp to op_st")
        _emit_signed_term(lines, "score", g.w_stable_edge, "my_st")
        _emit_signed_term(lines, "score", -g.w_stable_edge, "op_st")

    # Parity (odd remaining empty squares favors player who moves last in region)
    if g.use_parity and g.w_parity != 0:
        lines.append("    popcount of empty to emp_cnt")
        lines.append("    if (emp_cnt & 1) == 0 {")
        _emit_signed_term(lines, "score", g.w_parity, "1", indent="        ")
        lines.append("    } else {")
        _emit_signed_term(lines, "score", -g.w_parity, "1", indent="        ")
        lines.append("    }")

    lines.extend(["    set-val of score to out", "}", ""])

    # Optional real 2-ply opponent-reply minimax search inside native Kres
    if g.use_2ply:
        lines.extend([
            "def-fn eval-after-opp ring 0 from my against opp fuel : Fuel to out {",
            "    legal-moves from opp against my to oleg",
            "    if oleg == 0 {",
            "        legal-moves from my against opp to mleg",
            "        if mleg == 0 {",
            "            popcount of my to mc",
            "            popcount of opp to oc",
            "            set-val of 10000000 to term_s",
            "            if mc > oc {",
            "                add-val !term_s of (500000 + (mc - oc))",
            "            } else {",
            "                if mc < oc {",
            "                    sub-val !term_s of (500000 + (oc - mc))",
            "                }",
            "            }",
            "            set-val of term_s to out",
            "        } else {",
            "            eval-board from my against opp to pass_s",
        ])
        if g.w_2ply_pass_bonus != 0:
            _emit_signed_term(lines, "pass_s", g.w_2ply_pass_bonus, "1", indent="            ")
        lines.extend([
            "            set-val of pass_s to out",
            "        }",
            "    } else {",
            "        set-val of 1000000000 to worst",
            "        set-val of 0 to osq",
            "        looping fuel of 64 {",
            "            set-val of (1 << osq) to omv",
            "            if (oleg & omv) != 0 {",
            "                compute-flips from opp against my !omv to ofl",
            "                set-val of (opp | omv | ofl) to nopp",
            "                set-val of (my ^ ofl) to nmy",
            "                eval-board from nmy against nopp to rscore",
            "                if rscore < worst {",
            "                    set-val of rscore to worst",
            "                }",
            "            }",
            "            add-val !osq of 1",
            "        }",
            "        set-val of worst to out",
            "    }",
            "}",
            "",
        ])

    # Main entry point: parse argv[1], argv[2], iterate legal moves, emit best_sq
    lines.extend([
        "set-fuel !fuel of 120000",
        "arg-count via args to argc",
        "if argc < 3 {",
        '    out-write of "64\\n" via stdout',
        "    seal-exit of 0 via proc",
        "}",
        "arg-copy of 1 in arena via args to p1",
        "arg-copy of 2 in arena via args to p2",
        "parse-hex of p1 in arena fuel to my_bb",
        "parse-hex of p2 in arena fuel to opp_bb",
        "legal-moves from my_bb against opp_bb to my_leg",
        "if my_leg == 0 {",
        '    out-write of "64\\n" via stdout',
        "    seal-exit of 0 via proc",
        "}",
        "popcount of (my_bb | opp_bb) to total_discs",
        "set-val of 64 to best_sq",
        "set-val of 0 to best_score",
        "set-val of 0 to sq",
        "looping fuel of 64 {",
        "    set-val of (1 << sq) to mv",
        "    if (my_leg & mv) != 0 {",
        "        compute-flips from my_bb against opp_bb !mv to flips",
        "        set-val of (my_bb | mv | flips) to nmy",
        "        set-val of (opp_bb ^ flips) to nopp",
    ])
    if g.use_2ply:
        lines.append("        eval-after-opp from nmy against nopp fuel to sc")
    else:
        lines.append("        eval-board from nmy against nopp to sc")

    # Apply flip-count preference (early vs late phase)
    if g.w_flip_early != 0 or g.w_flip_late != 0:
        lines.append("        popcount of flips to fl_cnt")
        if g.use_phase_switch:
            lines.append(f"        if total_discs >= {g.endgame_ply} {{")
            _emit_signed_term(lines, "sc", g.w_flip_late, "fl_cnt", indent="            ")
            lines.append("        } else {")
            _emit_signed_term(lines, "sc", g.w_flip_early, "fl_cnt", indent="            ")
            lines.append("        }")
        else:
            _emit_signed_term(lines, "sc", g.w_flip_early, "fl_cnt", indent="        ")

    lines.extend([
        "        if sc > best_score {",
        "            set-val of sc to best_score",
        "            set-val of sq to best_sq",
        "        }",
        "    }",
        "    add-val !sq of 1",
        "}",
        "out-num of best_sq via stdout",
        'out-write of "\\n" via stdout',
        "",
    ])
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Trusted Kernel Gate: compile + --manifest proof check
# ---------------------------------------------------------------------------


@dataclass
class CompiledBot:
    genome: OthelloGenome
    kres_path: Path
    bin_path: Path
    compile_ms: float
    elf_bytes: int
    manifest: dict
    passed_gate: bool
    gate_error: str = ""


def compile_and_verify(
    kres_bin: Path,
    genome: OthelloGenome,
    work_dir: Path,
) -> CompiledBot:
    src = synthesize_kres_source(genome)
    kres_path = work_dir / f"bot_g{genome.generation}_id{genome.genome_id:03d}.kres"
    bin_path = work_dir / f"bot_g{genome.generation}_id{genome.genome_id:03d}"
    kres_path.write_text(src, encoding="utf-8")

    # 1. Manifest check
    m_proc = subprocess.run(
        [str(kres_bin), "--manifest", str(kres_path)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    if m_proc.returncode != 0:
        return CompiledBot(
            genome=genome,
            kres_path=kres_path,
            bin_path=bin_path,
            compile_ms=0.0,
            elf_bytes=0,
            manifest={},
            passed_gate=False,
            gate_error=f"manifest rc={m_proc.returncode}: {m_proc.stderr.strip()}",
        )
    manifest = json.loads(m_proc.stdout)
    caps = set(manifest.get("capabilities", []))
    forbidden = caps & FORBIDDEN_CAPS
    unexpected = caps - ALLOWED_CAPS
    if (
        not manifest.get("recursion_free", False)
        or manifest.get("linear_leaks", 1) != 0
        or manifest.get("dynamic_ffi", True)
        or forbidden
        or unexpected
    ):
        return CompiledBot(
            genome=genome,
            kres_path=kres_path,
            bin_path=bin_path,
            compile_ms=0.0,
            elf_bytes=0,
            manifest=manifest,
            passed_gate=False,
            gate_error=f"manifest policy violation: caps={sorted(caps)} manifest={manifest}",
        )

    # 2. Native ELF64 compilation
    t0 = time.perf_counter()
    c_proc = subprocess.run(
        [str(kres_bin), str(kres_path), str(bin_path)],
        capture_output=True,
        text=True,
        timeout=10,
    )
    compile_ms = (time.perf_counter() - t0) * 1000.0
    if c_proc.returncode != 0 or not bin_path.exists():
        return CompiledBot(
            genome=genome,
            kres_path=kres_path,
            bin_path=bin_path,
            compile_ms=compile_ms,
            elf_bytes=0,
            manifest=manifest,
            passed_gate=False,
            gate_error=f"compile rc={c_proc.returncode}: {c_proc.stderr.strip()}",
        )
    elf_bytes = bin_path.stat().st_size
    return CompiledBot(
        genome=genome,
        kres_path=kres_path,
        bin_path=bin_path,
        compile_ms=compile_ms,
        elf_bytes=elf_bytes,
        manifest=manifest,
        passed_gate=True,
    )


def run_kres_move(bot: CompiledBot, my: int, opp: int, timeout_s: float = 0.5) -> Optional[int]:
    try:
        proc = subprocess.run(
            [str(bot.bin_path), f"{my:016x}", f"{opp:016x}"],
            capture_output=True,
            text=True,
            timeout=timeout_s,
        )
    except subprocess.TimeoutExpired:
        return None
    if proc.returncode != 0:
        return None
    out = proc.stdout.strip()
    if not out.isdigit():
        return None
    sq = int(out)
    if sq < 0 or sq >= 64:
        return None
    if ((legal_moves(my, opp) >> sq) & 1) == 0:
        return None
    return sq


# ---------------------------------------------------------------------------
# Match & Tournament Runner (Balanced Black/White + Seeded Opening Plies)
# ---------------------------------------------------------------------------


def make_opening(seed: int, opening_plies: int = 4) -> Tuple[int, int, int]:
    """Return (black_bb, white_bb, side_to_move) after `opening_plies` random plies."""
    rng = random.Random(seed)
    black, white = INIT_BLACK, INIT_WHITE
    side = 0  # 0 = Black, 1 = White
    for _ in range(opening_plies):
        my, opp = (black, white) if side == 0 else (white, black)
        moves = iter_squares(legal_moves(my, opp))
        if not moves:
            side ^= 1
            continue
        sq = rng.choice(moves)
        nmy, nopp = apply_move(my, opp, sq)
        if side == 0:
            black, white = nmy, nopp
        else:
            white, black = nmy, nopp
        side ^= 1
    return black, white, side


def play_game(
    bot: CompiledBot,
    opponent: str,
    bot_is_black: bool,
    opening_seed: int,
    opening_plies: int = 4,
) -> Tuple[str, int, int]:
    """Play one Othello game.

    Returns (outcome, disc_diff, moves_by_bot) where outcome in {"win", "draw", "loss", "forfeit"}.
    """
    black, white, side = make_opening(opening_seed, opening_plies)
    opp_rng = random.Random(opening_seed * 1009 + (1 if bot_is_black else 2))
    bot_moves = 0
    passes = 0
    while passes < 2:
        is_bot_turn = (side == 0) == bot_is_black
        my, opp = (black, white) if side == 0 else (white, black)
        leg = legal_moves(my, opp)
        if leg == 0:
            passes += 1
            side ^= 1
            continue
        passes = 0
        if is_bot_turn:
            sq = run_kres_move(bot, my, opp)
            if sq is None:
                return "forfeit", -64, bot_moves
            bot_moves += 1
        else:
            if opponent == "Ref-Random":
                sq = ref_random_move(my, opp, opp_rng)
            elif opponent == "Ref-Greedy":
                sq = ref_greedy_move(my, opp)
            elif opponent == "Ref-Positional":
                sq = ref_positional_move(my, opp)
            elif opponent == "Ref-AlphaBeta2":
                sq = ref_alphabeta2_move(my, opp)
            else:
                raise ValueError(f"Unknown opponent: {opponent}")
        nmy, nopp = apply_move(my, opp, sq)
        if side == 0:
            black, white = nmy, nopp
        else:
            white, black = nmy, nopp
        side ^= 1

    bot_bb, opp_bb = (black, white) if bot_is_black else (white, black)
    diff = popcount(bot_bb) - popcount(opp_bb)
    if diff > 0:
        return "win", diff, bot_moves
    if diff < 0:
        return "loss", diff, bot_moves
    return "draw", 0, bot_moves


@dataclass
class OppRecord:
    wins: int = 0
    draws: int = 0
    losses: int = 0
    forfeits: int = 0
    disc_diff_sum: int = 0

    @property
    def games(self) -> int:
        return self.wins + self.draws + self.losses + self.forfeits

    @property
    def score(self) -> float:
        g = self.games
        return (self.wins + 0.5 * self.draws) / g if g else 0.0

    @property
    def mean_diff(self) -> float:
        g = self.games
        return self.disc_diff_sum / g if g else 0.0

    def fmt(self) -> str:
        f_txt = f" F={self.forfeits}" if self.forfeits else ""
        return (
            f"{self.wins}W-{self.draws}D-{self.losses}L{f_txt} "
            f"({self.score * 100:5.1f}%, diff={self.mean_diff:+5.1f})"
        )


def evaluate_vs_opponent(
    bot: CompiledBot,
    opponent: str,
    n_games: int,
    seed_base: int,
) -> OppRecord:
    rec = OppRecord()
    for i in range(n_games):
        # Pair Black and White on the exact same opening for fairness
        opening_seed = seed_base + (i // 2)
        bot_is_black = (i % 2 == 0)
        outcome, diff, _ = play_game(bot, opponent, bot_is_black, opening_seed)
        rec.disc_diff_sum += diff
        if outcome == "win":
            rec.wins += 1
        elif outcome == "draw":
            rec.draws += 1
        elif outcome == "forfeit":
            rec.forfeits += 1
        else:
            rec.losses += 1
    return rec


# ---------------------------------------------------------------------------
# Apeiron 3-Objective Pareto Stepping-Stone Archive & Mutation Engine
# ---------------------------------------------------------------------------


@dataclass
class CandidateResult:
    bot: CompiledBot
    vs_greedy: OppRecord
    vs_positional: OppRecord
    vs_ab2: OppRecord

    @property
    def objectives(self) -> Tuple[float, float, float]:
        return (self.vs_ab2.score, self.vs_positional.score, self.vs_greedy.score)

    @property
    def aggregate_score(self) -> float:
        return 0.50 * self.vs_ab2.score + 0.30 * self.vs_positional.score + 0.20 * self.vs_greedy.score

    @property
    def aggregate_diff(self) -> float:
        return (
            0.50 * self.vs_ab2.mean_diff
            + 0.30 * self.vs_positional.mean_diff
            + 0.20 * self.vs_greedy.mean_diff
        )


def dominates(a: CandidateResult, b: CandidateResult) -> bool:
    oa, ob = a.objectives, b.objectives
    if any(x < y for x, y in zip(oa, ob)):
        return False
    if any(x > y for x, y in zip(oa, ob)):
        return True
    return a.aggregate_diff > b.aggregate_diff


def update_pareto_archive(archive: List[CandidateResult], cand: CandidateResult, max_size: int = 12) -> bool:
    if any(dominates(existing, cand) for existing in archive):
        return False
    new_archive = [e for e in archive if not dominates(cand, e)]
    # Keep distinct objective or feature profiles so archive preserves stepping stones
    dup = any(
        e.objectives == cand.objectives
        and e.bot.genome.active_features() == cand.bot.genome.active_features()
        and e.aggregate_diff >= cand.aggregate_diff
        for e in new_archive
    )
    if not dup:
        new_archive.append(cand)
    new_archive.sort(key=lambda c: (c.aggregate_score, c.aggregate_diff), reverse=True)
    archive[:] = new_archive[:max_size]
    return not dup


def _clamp(v: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, v))


def make_gen0_baseline(gid: int) -> OthelloGenome:
    """Pure minimal greedy Kres baseline: 0 positional weights, 0 mobility, 0 lookahead."""
    return OthelloGenome(
        genome_id=gid,
        generation=0,
        mutation_tag="gen0-baseline-greedy",
        w_flip_early=1,
        w_flip_late=1,
    )


def mutate_genome(
    parent: OthelloGenome,
    gid: int,
    gen: int,
    rng: random.Random,
    temp: float,
    mate: Optional[OthelloGenome] = None,
) -> OthelloGenome:
    g = copy.deepcopy(parent)
    g.genome_id = gid
    g.generation = gen
    g.parent_ids = [parent.genome_id] + ([mate.genome_id] if mate else [])
    tags: List[str] = []

    # Optional uniform crossover with a second Pareto parent
    if mate is not None:
        tags.append(f"xover({parent.genome_id},{mate.genome_id})")
        for f in dataclasses.fields(OthelloGenome):
            if f.name in {"genome_id", "generation", "parent_ids", "mutation_tag"}:
                continue
            if rng.random() < 0.45:
                setattr(g, f.name, getattr(mate, f.name))

    # Structural mutations: turn algorithmic modules on/off in Kres code
    structural_specs = [
        ("use_phase_switch", "w_disc_late", (5, 35), "phase"),
        ("use_mobility", "w_opp_mob", (10, 70), "mob"),
        ("use_corner_guard", "w_give_corner", (150, 700), "cguard"),
        ("use_frontier", "w_frontier", (4, 30), "front"),
        ("use_stability", "w_stable_edge", (15, 90), "stab"),
        ("use_parity", "w_parity", (5, 45), "par"),
    ]
    for flag_name, w_name, init_range, tag in structural_specs:
        if rng.random() < 0.28 * temp:
            cur = getattr(g, flag_name)
            if not cur:
                setattr(g, flag_name, True)
                if getattr(g, w_name) == 0:
                    sign = 1 if rng.random() < 0.8 else -1
                    setattr(g, w_name, sign * rng.randint(*init_range))
                if flag_name == "use_mobility" and g.w_my_mob == 0 and rng.random() < 0.65:
                    g.w_my_mob = rng.randint(5, 45)
                tags.append(f"+{tag}")
            elif rng.random() < 0.18:
                setattr(g, flag_name, False)
                tags.append(f"-{tag}")

    # Real 2-ply minimax lookahead toggle (biggest structural leap!)
    if not g.use_2ply and rng.random() < 0.26 * temp:
        g.use_2ply = True
        g.w_2ply_pass_bonus = rng.randint(0, 80)
        tags.append("+2ply")
    elif g.use_2ply and rng.random() < 0.08:
        g.use_2ply = False
        tags.append("-2ply")

    # Integer weight mutations (symmetric Othello heuristics)
    weight_specs: List[Tuple[str, int, int, int]] = [
        ("w_corner", -200, 1200, 220),
        ("w_x_empty", -600, 200, 120),
        ("w_x_occ", -100, 150, 35),
        ("w_c_empty", -400, 150, 85),
        ("w_c_occ", -80, 120, 25),
        ("w_edge_b", -60, 160, 35),
        ("w_edge_mid", -60, 120, 25),
        ("w_inner_diag", -60, 100, 22),
        ("w_inner_edge", -60, 60, 18),
        ("w_sweet16", -60, 80, 20),
        ("w_center", -60, 80, 20),
        ("w_flip_early", -40, 20, 10),
        ("w_flip_late", -20, 50, 12),
        ("w_disc_late", -20, 80, 16),
        ("w_opp_mob", -20, 160, 28),
        ("w_my_mob", -20, 120, 22),
        ("w_give_corner", -100, 1200, 180),
        ("w_frontier", -20, 60, 12),
        ("w_stable_edge", -20, 220, 40),
        ("w_parity", -30, 120, 22),
        ("w_2ply_pass_bonus", 0, 200, 30),
    ]
    n_muts = rng.randint(2, 6)
    chosen = rng.sample(weight_specs, k=n_muts)
    for name, lo, hi, sigma in chosen:
        cur = getattr(g, name)
        delta = int(round(rng.gauss(0.0, sigma * temp)))
        if delta == 0:
            delta = rng.choice([-max(1, sigma // 4), max(1, sigma // 4)])
        setattr(g, name, _clamp(cur + delta, lo, hi))
        tags.append(name.replace("w_", ""))

    if g.use_phase_switch and rng.random() < 0.4:
        g.endgame_ply = _clamp(g.endgame_ply + rng.randint(-6, 6), 28, 58)

    g.mutation_tag = "+".join(tags[:5]) or "tweak"
    return g


# ---------------------------------------------------------------------------
# Self-Test Mode (< 1s verification)
# ---------------------------------------------------------------------------


def run_self_test(kres_bin: Path) -> int:
    t0 = time.perf_counter()
    if not kres_bin.exists():
        print(f"ERROR: kres binary not found at {kres_bin}")
        return 1

    # Verify Othello engine invariants (initial board, legal moves, flips)
    assert popcount(legal_moves(INIT_BLACK, INIT_WHITE)) == 4
    assert legal_moves(INIT_BLACK, INIT_WHITE) == _mask_from_coords([(2, 3), (3, 2), (4, 5), (5, 4)])
    nb, nw = apply_move(INIT_BLACK, INIT_WHITE, 2 * 8 + 3)
    assert popcount(nb) == 4 and popcount(nw) == 1

    with tempfile.TemporaryDirectory(prefix="kres_othello_st_") as td:
        wd = Path(td)
        g = make_gen0_baseline(0)
        bot = compile_and_verify(kres_bin, g, wd)
        assert bot.passed_gate, f"Gate failed: {bot.gate_error}"
        outcome, diff, moves = play_game(bot, "Ref-Random", True, opening_seed=7, opening_plies=2)
        assert outcome != "forfeit", "Self-test bot forfeited!"
        # Also verify 2-ply + all structural modules compile & pass manifest gate
        g_full = OthelloGenome(
            genome_id=1,
            generation=0,
            w_corner=500, w_x_empty=-200, w_x_occ=20, w_c_empty=-100, w_c_occ=10,
            w_edge_b=40, w_edge_mid=20, w_inner_diag=10, w_inner_edge=-5,
            w_sweet16=5, w_center=0,
            use_phase_switch=True, endgame_ply=48, w_flip_early=-3, w_flip_late=4, w_disc_late=12,
            use_mobility=True, w_opp_mob=35, w_my_mob=20,
            use_corner_guard=True, w_give_corner=300,
            use_frontier=True, w_frontier=12,
            use_stability=True, w_stable_edge=50,
            use_parity=True, w_parity=15,
            use_2ply=True, w_2ply_pass_bonus=25,
        )
        bot_full = compile_and_verify(kres_bin, g_full, wd)
        assert bot_full.passed_gate, f"Full 2-ply gate failed: {bot_full.gate_error}"
        sq = run_kres_move(bot_full, INIT_BLACK, INIT_WHITE)
        assert sq is not None and ((legal_moves(INIT_BLACK, INIT_WHITE) >> sq) & 1) == 1
        elapsed = time.perf_counter() - t0
        print(
            f"SELF-TEST PASSED | gen0={bot.elf_bytes}B ({bot.compile_ms:.1f}ms, caps={bot.manifest['capabilities']}) "
            f"| full2ply={bot_full.elf_bytes}B ({bot_full.compile_ms:.1f}ms, depth={bot_full.manifest['max_call_depth']}) "
            f"| 1 game vs Ref-Random: {outcome} (diff={diff:+d}, moves={moves}) | {elapsed:.2f}s"
        )
    return 0


# ---------------------------------------------------------------------------
# Full Evolutionary Run & Held-Out Benchmark
# ---------------------------------------------------------------------------


def run_evolution(
    kres_bin: Path,
    generations: int,
    pop_size: int,
    eval_games_per_opp: int,
    heldout_games: int,
    seed: int,
) -> int:
    t_start = time.perf_counter()
    if not kres_bin.exists():
        print(f"ERROR: kres binary not found at {kres_bin}")
        return 1

    rng = random.Random(seed)
    archive: List[CandidateResult] = []
    all_compiled: List[CompiledBot] = []
    total_matches = 0
    gate_failures = 0
    gen0_res: Optional[CandidateResult] = None
    best_overall: Optional[CandidateResult] = None
    gid_counter = 0
    stagnation = 0
    prev_best_score = -1.0
    temp = 1.0

    print("=" * 78)
    print("APEIRON x KRES — EVOLVING NATIVE ELF64 OTHELLO BOTS (ZERO NEURAL NETS)")
    print(f"Config: {generations} gens x {pop_size} cands = {generations * pop_size} ELF64 bots | "
          f"train={eval_games_per_opp}g/opp | held-out={heldout_games}g/opp | seed={seed}")
    print("Trusted Kernel Gate: recursion_free=true, linear_leaks=0, dynamic_ffi=false, "
          "caps subset of {Arena,Fuel,Args,Stdout,Process}")
    print("=" * 78)

    with tempfile.TemporaryDirectory(prefix="kres_weng_othello_") as td:
        wd = Path(td)
        for gen in range(generations):
            t_gen = time.perf_counter()
            genomes: List[OthelloGenome] = []
            if gen == 0:
                base = make_gen0_baseline(gid_counter)
                gid_counter += 1
                genomes.append(base)
                while len(genomes) < pop_size:
                    g = mutate_genome(base, gid_counter, gen, rng, temp=1.15)
                    gid_counter += 1
                    genomes.append(g)
            else:
                for i in range(pop_size):
                    parent = rng.choice(archive).bot.genome
                    mate = None
                    if len(archive) >= 2 and rng.random() < 0.45:
                        others = [a.bot.genome for a in archive if a.bot.genome.genome_id != parent.genome_id]
                        if others:
                            mate = rng.choice(others)
                    g = mutate_genome(parent, gid_counter, gen, rng, temp=temp, mate=mate)
                    gid_counter += 1
                    genomes.append(g)

            gen_best: Optional[CandidateResult] = None
            gen_seed_base = 1000 + gen * 31  # fresh opening seeds per generation
            for g in genomes:
                bot = compile_and_verify(kres_bin, g, wd)
                if not bot.passed_gate:
                    gate_failures += 1
                    print(f"  [GATE REJECT] id={g.genome_id:02d}: {bot.gate_error}")
                    continue
                all_compiled.append(bot)

                rec_g = evaluate_vs_opponent(bot, "Ref-Greedy", eval_games_per_opp, gen_seed_base + 0)
                rec_p = evaluate_vs_opponent(bot, "Ref-Positional", eval_games_per_opp, gen_seed_base + 100)
                rec_a = evaluate_vs_opponent(bot, "Ref-AlphaBeta2", eval_games_per_opp, gen_seed_base + 200)
                total_matches += rec_g.games + rec_p.games + rec_a.games

                res = CandidateResult(bot=bot, vs_greedy=rec_g, vs_positional=rec_p, vs_ab2=rec_a)
                if gen == 0 and g.genome_id == 0:
                    gen0_res = res

                update_pareto_archive(archive, res)
                if gen_best is None or (res.aggregate_score, res.aggregate_diff) > (
                    gen_best.aggregate_score, gen_best.aggregate_diff
                ):
                    gen_best = res
                if best_overall is None or (res.aggregate_score, res.aggregate_diff) > (
                    best_overall.aggregate_score, best_overall.aggregate_diff
                ):
                    best_overall = res

            assert gen_best is not None and best_overall is not None
            if best_overall.aggregate_score > prev_best_score + 1e-6:
                prev_best_score = best_overall.aggregate_score
                stagnation = 0
                temp = max(0.75, temp * 0.90)
            else:
                stagnation += 1
                temp = min(1.60, temp * 1.18)

            dt_gen = time.perf_counter() - t_gen
            feats = ",".join(gen_best.bot.genome.active_features()) or "greedy"
            print(
                f"Gen {gen:2d} ({dt_gen:4.2f}s, T={temp:.2f}, pareto={len(archive):2d}) | "
                f"best id={gen_best.bot.genome.genome_id:02d} [{feats}] "
                f"ELF={gen_best.bot.elf_bytes:5d}B ({gen_best.bot.compile_ms:4.1f}ms) | "
                f"G={gen_best.vs_greedy.score*100:5.1f}% "
                f"P={gen_best.vs_positional.score*100:5.1f}% "
                f"AB2={gen_best.vs_ab2.score*100:5.1f}% "
                f"agg={gen_best.aggregate_score*100:5.1f}%"
            )

        assert gen0_res is not None and best_overall is not None

        # Save winning standalone .kres source
        shutil.copyfile(best_overall.bot.kres_path, BEST_KRES_OUT)

        # Held-out fresh-seed 20-game tournament: Gen 0 Baseline vs Evolved Best
        opponents = ["Ref-Random", "Ref-Greedy", "Ref-Positional", "Ref-AlphaBeta2"]
        heldout_seed_base = 99000
        heldout_results: Dict[str, Tuple[OppRecord, OppRecord]] = {}
        for idx, opp in enumerate(opponents):
            r0 = evaluate_vs_opponent(gen0_res.bot, opp, heldout_games, heldout_seed_base + idx * 500)
            rb = evaluate_vs_opponent(best_overall.bot, opp, heldout_games, heldout_seed_base + idx * 500)
            heldout_results[opp] = (r0, rb)
            total_matches += r0.games + rb.games

        total_wall_s = time.perf_counter() - t_start
        compile_times = [b.compile_ms for b in all_compiled]
        elf_sizes = [b.elf_bytes for b in all_compiled]
        mean_compile_ms = sum(compile_times) / len(compile_times)
        mean_elf_bytes = sum(elf_sizes) / len(elf_sizes)
        min_elf_bytes = min(elf_sizes)
        max_elf_bytes = max(elf_sizes)

        print("\n" + "=" * 78)
        print("EVOLUTION SUMMARY (RAW MEASURED NUMBERS)")
        print("=" * 78)
        print(f"Candidates compiled & gated : {len(all_compiled)}/{generations * pop_size} "
              f"(gate rejections: {gate_failures})")
        print(f"Mean kres compile time      : {mean_compile_ms:.2f} ms "
              f"(min={min(compile_times):.2f} ms, max={max(compile_times):.2f} ms)")
        print(f"Compiled ELF64 binary size  : mean={mean_elf_bytes:.0f} B "
              f"(min={min_elf_bytes} B, max={max_elf_bytes} B)")
        print(f"Total Othello games played  : {total_matches}")
        print(f"Total wall time             : {total_wall_s:.2f} s")
        print(f"Winning genome              : {best_overall.bot.genome.summary()}")
        print(f"Winning manifest            : {json.dumps(best_overall.bot.manifest)}")
        print(f"Winning ELF64 size          : {best_overall.bot.elf_bytes} bytes")
        print(f"Saved winning Kres source   : {BEST_KRES_OUT.name}")

        print("\n" + "-" * 78)
        print(f"HELD-OUT TOURNAMENT ({heldout_games} games/opp, balanced Black/White, fresh seeds)")
        print("-" * 78)
        print(f"{'Opponent':<16} | {'Gen 0 Baseline (Greedy)':<28} | {'Evolved Best Kres ELF64':<28}")
        print("-" * 78)
        for opp in opponents:
            r0, rb = heldout_results[opp]
            print(f"{opp:<16} | {r0.fmt():<28} | {rb.fmt():<28}")
        print("-" * 78)

    return 0


def eval_kres_file(
    kres_bin: Path,
    kres_path: Path,
    games_per_opp: int,
    seed_offset: int,
) -> int:
    if not kres_path.exists():
        print(f"ERROR: Kres source file not found: {kres_path}")
        return 1
    with tempfile.TemporaryDirectory(prefix="kres_eval_") as tmp:
        work_dir = Path(tmp)
        bin_path = work_dir / "candidate_bot"
        m_proc = subprocess.run(
            [str(kres_bin), "--manifest", str(kres_path)],
            capture_output=True,
            text=True,
            timeout=10,
        )
        if m_proc.returncode != 0:
            print(f"[GATE FAIL] manifest rc={m_proc.returncode}: {m_proc.stderr.strip()}")
            return 2
        manifest = json.loads(m_proc.stdout)
        caps = set(manifest.get("capabilities", []))
        forbidden = caps & FORBIDDEN_CAPS
        unexpected = caps - ALLOWED_CAPS
        if (
            not manifest.get("recursion_free", False)
            or manifest.get("linear_leaks", 1) != 0
            or manifest.get("dynamic_ffi", True)
            or forbidden
            or unexpected
        ):
            print(f"[GATE FAIL] manifest violation: forbidden={sorted(forbidden)} unexpected={sorted(unexpected)} manifest={manifest}")
            return 2
        t0 = time.perf_counter()
        c_proc = subprocess.run(
            [str(kres_bin), str(kres_path), str(bin_path)],
            capture_output=True,
            text=True,
            timeout=15,
        )
        compile_ms = (time.perf_counter() - t0) * 1000.0
        if c_proc.returncode != 0 or not bin_path.exists():
            print(f"[COMPILE FAIL] rc={c_proc.returncode}: {c_proc.stderr.strip()}")
            return 3
        elf_bytes = bin_path.stat().st_size
        bot = CompiledBot(
            genome=OthelloGenome(genome_id=0, generation=0),
            kres_path=kres_path,
            bin_path=bin_path,
            compile_ms=compile_ms,
            elf_bytes=elf_bytes,
            manifest=manifest,
            passed_gate=True,
        )
        print(f"[COMPILED] {kres_path.name} | ELF={elf_bytes} B | compile={compile_ms:.2f} ms | manifest={json.dumps(manifest)}")
        opponents = ["Ref-Random", "Ref-Greedy", "Ref-Positional", "Ref-AlphaBeta2"]
        t_eval = time.perf_counter()
        for idx, opp in enumerate(opponents):
            rec = evaluate_vs_opponent(bot, opp, games_per_opp, seed_offset + idx * 500)
            print(f"  vs {opp:<16}: {rec.fmt()} | forfeits={rec.forfeits}")
        print(f"[EVAL DONE] {games_per_opp * len(opponents)} games in {time.perf_counter() - t_eval:.2f}s (seed_offset={seed_offset})")
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description="Evolve native Kres ELF64 Othello bots via Apeiron")
    parser.add_argument("--kres-bin", type=Path, default=DEFAULT_KRES_BIN)
    parser.add_argument("--self-test-only", action="store_true")
    parser.add_argument("--eval-file", type=Path, default=None, help="Compile, gate, and evaluate a standalone .kres bot")
    parser.add_argument("--seed-offset", type=int, default=99000, help="Opening seed offset for --eval-file")
    parser.add_argument("--generations", type=int, default=8)
    parser.add_argument("--pop-size", type=int, default=6)
    parser.add_argument("--eval-games", type=int, default=4, help="Games per opponent during evolution")
    parser.add_argument("--heldout-games", type=int, default=20, help="Games per opponent in held-out eval")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    if args.self_test_only:
        return run_self_test(args.kres_bin)
    if args.eval_file is not None:
        return eval_kres_file(args.kres_bin, args.eval_file, args.heldout_games, args.seed_offset)
    return run_evolution(
        kres_bin=args.kres_bin,
        generations=args.generations,
        pop_size=args.pop_size,
        eval_games_per_opp=args.eval_games,
        heldout_games=args.heldout_games,
        seed=args.seed,
    )


if __name__ == "__main__":
    raise SystemExit(main())
