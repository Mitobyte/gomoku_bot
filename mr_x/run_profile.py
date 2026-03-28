#!/usr/bin/env python3
"""Run the instrumented C engine and print detailed profiling stats."""

import ctypes
import os
import time

_dir = os.path.dirname(os.path.abspath(__file__))
_lib = ctypes.cdll.LoadLibrary(os.path.join(_dir, "engine_c_profile.so"))

class EngineResult(ctypes.Structure):
    _fields_ = [
        ("row", ctypes.c_int), ("col", ctypes.c_int), ("score", ctypes.c_int64),
        ("depth", ctypes.c_int), ("nodes", ctypes.c_int64), ("forced_win_in", ctypes.c_int),
        ("elapsed_ms", ctypes.c_double), ("tt_hits", ctypes.c_int64), ("beta_cutoffs", ctypes.c_int64),
    ]

class ProfileStats(ctypes.Structure):
    _fields_ = [
        ("score_move_calls", ctypes.c_int64),
        ("score_line_calls", ctypes.c_int64),
        ("memcmp_calls", ctypes.c_int64),
        ("ordered_cands_calls", ctypes.c_int64),
        ("ordered_light_calls", ctypes.c_int64),
        ("evaluate_board_calls", ctypes.c_int64),
        ("vcf_calls", ctypes.c_int64),
        ("vcf_skipped", ctypes.c_int64),
        ("has_five_calls", ctypes.c_int64),
        ("negamax_calls", ctypes.c_int64),
        ("leaf_nodes", ctypes.c_int64),
        ("find_wins_calls", ctypes.c_int64),
        ("find_forks_calls", ctypes.c_int64),
        ("analyze_move_calls", ctypes.c_int64),
        ("solver_calls", ctypes.c_int64),
        ("ns_score_move", ctypes.c_int64),
        ("ns_ordered_cands", ctypes.c_int64),
        ("ns_evaluate", ctypes.c_int64),
        ("ns_vcf", ctypes.c_int64),
        ("ns_solver", ctypes.c_int64),
    ]

_lib.engine_init.argtypes = []
_lib.engine_init.restype = None
_lib.engine_reset.argtypes = []
_lib.engine_reset.restype = None
_lib.engine_analyze.argtypes = [
    ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int, ctypes.POINTER(EngineResult)]
_lib.engine_analyze.restype = None
_lib.engine_get_profile_stats.argtypes = [ctypes.POINTER(ProfileStats)]
_lib.engine_get_profile_stats.restype = None

_lib.engine_init()
FlatBoard = ctypes.c_int * 361

def make_quiet_board():
    board = [[0]*19 for _ in range(19)]
    stones = [
        (9, 9, 1), (7, 7, 2), (8, 11, 1), (11, 8, 2),
        (6, 10, 1), (12, 7, 2), (10, 12, 1), (7, 12, 2),
        (11, 11, 1), (8, 6, 2),
    ]
    for r, c, p in stones:
        board[r][c] = p
    return board

def run_test(name, board, player, time_ms):
    flat = FlatBoard()
    for r in range(19):
        for c in range(19):
            flat[r*19+c] = board[r][c]

    _lib.engine_reset()
    result = EngineResult()
    t0 = time.perf_counter()
    _lib.engine_analyze(flat, player, time_ms, ctypes.byref(result))
    t1 = time.perf_counter()
    wall_ms = (t1 - t0) * 1000

    stats = ProfileStats()
    _lib.engine_get_profile_stats(ctypes.byref(stats))

    nodes = result.nodes
    nps = nodes / (wall_ms / 1000) if wall_ms > 0 else 0

    print(f"\n{'='*70}")
    print(f"  {name} — player={player}, time={time_ms}ms")
    print(f"{'='*70}")
    print(f"  Best move:     ({result.row}, {result.col})  Score: {result.score}")
    print(f"  Depth:         {result.depth}  Forced win: {result.forced_win_in}")
    print(f"  Wall time:     {wall_ms:.0f}ms")
    print(f"  Nodes:         {nodes:>12,}")
    print(f"  NPS:           {nps:>12,.0f}")
    print(f"  TT hits:       {result.tt_hits:>12,}")
    print(f"  Beta cutoffs:  {result.beta_cutoffs:>12,}")

    print(f"\n  --- CALL COUNTS ---")
    print(f"  negamax calls:       {stats.negamax_calls:>12,}")
    print(f"  leaf nodes:          {stats.leaf_nodes:>12,}")
    print(f"  ordered_cands:       {stats.ordered_cands_calls:>12,}")
    print(f"  ordered_light:       {stats.ordered_light_calls:>12,}")
    print(f"  score_move calls:    {stats.score_move_calls:>12,}")
    print(f"  score_line calls:    {stats.score_line_calls:>12,}")
    print(f"  memcmp calls:        {stats.memcmp_calls:>12,}")
    print(f"  evaluate_board:      {stats.evaluate_board_calls:>12,}")
    print(f"  vcf_search:          {stats.vcf_calls:>12,}")
    print(f"  has_five:            {stats.has_five_calls:>12,}")
    print(f"  find_wins:           {stats.find_wins_calls:>12,}")
    print(f"  find_forks:          {stats.find_forks_calls:>12,}")
    print(f"  analyze_move:        {stats.analyze_move_calls:>12,}")
    print(f"  solver calls:        {stats.solver_calls:>12,}")

    print(f"\n  --- TIMING (measured inside C) ---")
    ns_oc = stats.ns_ordered_cands
    ns_ev = stats.ns_evaluate
    ns_vcf = stats.ns_vcf
    ns_solver = stats.ns_solver
    ns_total = wall_ms * 1e6  # total wall time in ns

    print(f"  ordered_candidates:  {ns_oc/1e6:>10.1f}ms  ({ns_oc/ns_total*100:>5.1f}%)")
    print(f"  evaluate_board:      {ns_ev/1e6:>10.1f}ms  ({ns_ev/ns_total*100:>5.1f}%)")
    print(f"  vcf_search:          {ns_vcf/1e6:>10.1f}ms  ({ns_vcf/ns_total*100:>5.1f}%)")
    print(f"  solver:              {ns_solver/1e6:>10.1f}ms  ({ns_solver/ns_total*100:>5.1f}%)")
    accounted = ns_oc + ns_ev + ns_vcf + ns_solver
    print(f"  accounted total:     {accounted/1e6:>10.1f}ms  ({accounted/ns_total*100:>5.1f}%)")
    print(f"  unaccounted:         {(ns_total-accounted)/1e6:>10.1f}ms  ({(ns_total-accounted)/ns_total*100:>5.1f}%)")

    print(f"\n  --- DERIVED METRICS ---")
    if stats.ordered_cands_calls > 0:
        sm_per_oc = stats.score_move_calls / stats.ordered_cands_calls
        print(f"  score_move per ordered_cands:  {sm_per_oc:.1f}")
    if stats.negamax_calls > 0:
        oc_per_nm = stats.ordered_cands_calls / stats.negamax_calls
        print(f"  ordered_cands per negamax:     {oc_per_nm:.2f}")
    if stats.leaf_nodes > 0:
        vcf_per_leaf = stats.vcf_calls / stats.leaf_nodes
        print(f"  vcf_search per leaf:           {vcf_per_leaf:.2f}")
        eval_per_leaf = stats.evaluate_board_calls / stats.leaf_nodes
        print(f"  evaluate_board per leaf:        {eval_per_leaf:.2f}")
    if stats.score_line_calls > 0:
        mc_per_sl = stats.memcmp_calls / stats.score_line_calls
        print(f"  memcmp per score_line:         {mc_per_sl:.0f}")
    if nodes > 0:
        sm_per_node = stats.score_move_calls / nodes
        print(f"  score_move per search node:    {sm_per_node:.1f}")
    if stats.ordered_cands_calls > 0:
        ns_per_oc = ns_oc / stats.ordered_cands_calls
        print(f"  avg time per ordered_cands:    {ns_per_oc/1000:.0f}us")
    if stats.evaluate_board_calls > 0:
        ns_per_eval = ns_ev / stats.evaluate_board_calls
        print(f"  avg time per evaluate_board:   {ns_per_eval/1000:.0f}us")
    if stats.vcf_calls > 0:
        ns_per_vcf = ns_vcf / stats.vcf_calls
        print(f"  avg time per vcf_search:       {ns_per_vcf/1000:.0f}us")

    return result, stats, wall_ms, nodes, nps


if __name__ == "__main__":
    board = make_quiet_board()
    run_test("Quiet 10 stones", board, 1, 4000)

    # Denser position
    board2 = [[0]*19 for _ in range(19)]
    stones2 = [
        (9, 9, 1), (7, 7, 2), (8, 11, 1), (11, 8, 2),
        (6, 10, 1), (12, 7, 2), (10, 12, 1), (7, 12, 2),
        (11, 11, 1), (8, 6, 2), (5, 8, 1), (13, 10, 2),
        (10, 6, 1), (6, 13, 2), (13, 13, 1), (5, 5, 2),
    ]
    for r, c, p in stones2:
        board2[r][c] = p
    run_test("Quiet 16 stones", board2, 1, 4000)
