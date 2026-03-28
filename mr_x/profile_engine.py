#!/usr/bin/env python3
"""Profile the C gomoku engine to measure performance and identify bottlenecks."""

import time
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_wrapper as engine

def make_quiet_board():
    """Create a 19x19 board with ~10 stones, NO immediate tactical threats.
    Stones are spread out so no player has 3+ in a row anywhere."""
    board = [[0]*19 for _ in range(19)]
    # Spread stones so no tactical fast-path triggers
    stones = [
        (9, 9, 1),   # Black center
        (7, 7, 2),   # White far
        (8, 11, 1),  # Black
        (11, 8, 2),  # White
        (6, 10, 1),  # Black
        (12, 7, 2),  # White
        (10, 12, 1), # Black
        (7, 12, 2),  # White
        (11, 11, 1), # Black
        (8, 6, 2),   # White
    ]
    for r, c, p in stones:
        board[r][c] = p
    return board

def make_quiet_dense():
    """~16 stones, still no immediate threats. Scattered pairs."""
    board = [[0]*19 for _ in range(19)]
    stones = [
        (9, 9, 1),   (7, 7, 2),
        (8, 11, 1),  (11, 8, 2),
        (6, 10, 1),  (12, 7, 2),
        (10, 12, 1), (7, 12, 2),
        (11, 11, 1), (8, 6, 2),
        (5, 8, 1),   (13, 10, 2),
        (10, 6, 1),  (6, 13, 2),
        (13, 13, 1), (5, 5, 2),
    ]
    for r, c, p in stones:
        board[r][c] = p
    return board

def make_quiet_20():
    """~20 stones, no immediate threats. More candidates, deeper search."""
    board = [[0]*19 for _ in range(19)]
    stones = [
        (9, 9, 1),   (7, 7, 2),
        (8, 11, 1),  (11, 8, 2),
        (6, 10, 1),  (12, 7, 2),
        (10, 12, 1), (7, 12, 2),
        (11, 11, 1), (8, 6, 2),
        (5, 8, 1),   (13, 10, 2),
        (10, 6, 1),  (6, 13, 2),
        (13, 13, 1), (5, 5, 2),
        (4, 9, 1),   (14, 9, 2),
        (9, 4, 1),   (9, 14, 2),
    ]
    for r, c, p in stones:
        board[r][c] = p
    return board

def print_board(board):
    for r in range(19):
        for c in range(19):
            v = board[r][c]
            if v == 0: print('.', end='')
            elif v == 1: print('X', end='')
            else: print('O', end='')
        print()

def run_profile(name, board, player=1, time_ms=4000):
    """Run engine.analyze and report timing/performance."""
    print(f"\n{'='*60}")
    print(f"POSITION: {name}")
    print(f"{'='*60}")
    print_board(board)
    print()

    engine.reset()

    print(f"Running engine.analyze(player={player}, time_ms={time_ms})...")
    t0 = time.perf_counter()
    result = engine.analyze(board, player, time_ms)
    t1 = time.perf_counter()

    wall_time_ms = (t1 - t0) * 1000
    nodes = result.nodes
    nps = nodes / (wall_time_ms / 1000) if wall_time_ms > 0 else 0

    print(f"Best move:       ({result.row}, {result.col})")
    print(f"Score:           {result.score}")
    print(f"Depth reached:   {result.depth}")
    print(f"Forced win in:   {result.forced_win_in}")
    print(f"Wall time:       {wall_time_ms:.1f} ms")
    print(f"Engine time:     {result.elapsed_ms:.1f} ms")
    print(f"Nodes searched:  {nodes:,}")
    print(f"Nodes/sec (NPS): {nps:,.0f}")
    print(f"TT hits:         {result.tt_hits:,}")
    print(f"Beta cutoffs:    {result.beta_cutoffs:,}")

    return result, wall_time_ms, nodes, nps

if __name__ == "__main__":
    results = []

    # Test 1: Quiet 10-stone position
    r1 = run_profile("Quiet 10 stones", make_quiet_board(), player=1, time_ms=4000)
    results.append(("Quiet 10", r1))

    # Test 2: Quiet 16-stone position
    r2 = run_profile("Quiet 16 stones", make_quiet_dense(), player=1, time_ms=4000)
    results.append(("Quiet 16", r2))

    # Test 3: Quiet 20-stone position
    r3 = run_profile("Quiet 20 stones", make_quiet_20(), player=1, time_ms=4000)
    results.append(("Quiet 20", r3))

    print(f"\n{'='*60}")
    print(f"SUMMARY")
    print(f"{'='*60}")
    for name, (result, wall_ms, nodes, nps) in results:
        print(f"  {name:20s}  depth={result.depth}  nodes={nodes:>10,}  "
              f"NPS={nps:>10,.0f}  time={wall_ms:>7.0f}ms")
