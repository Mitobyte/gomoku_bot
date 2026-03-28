#!/usr/bin/env python3
"""Final comprehensive benchmark of the optimized engine."""

import time
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_wrapper as engine

def bench(name, board, player, time_ms=4000):
    engine.reset()
    t0 = time.perf_counter()
    result = engine.analyze(board, player, time_ms)
    t1 = time.perf_counter()
    wall_ms = (t1 - t0) * 1000
    nodes = result.nodes
    nps = nodes / (wall_ms / 1000) if wall_ms > 0 else 0
    print(f"  {name:40s}  depth={result.depth:2d}  nodes={nodes:>10,}  "
          f"NPS={nps:>10,.0f}  time={wall_ms:>7.0f}ms  "
          f"move=({result.row},{result.col})")
    return nps, nodes, result.depth

# Only count positions that actually go into the main search
positions = []

# 1. Quiet 10 stones (scattered, no patterns)
b = [[0]*19 for _ in range(19)]
for r,c,p in [(9,9,1),(7,7,2),(8,11,1),(11,8,2),(6,10,1),(12,7,2),(10,12,1),(7,12,2),(11,11,1),(8,6,2)]:
    b[r][c] = p
positions.append(("Quiet 10 stones (scattered)", b, 1))

# 2. Quiet 16 stones
b = [[0]*19 for _ in range(19)]
for r,c,p in [(9,9,1),(7,7,2),(8,11,1),(11,8,2),(6,10,1),(12,7,2),(10,12,1),(7,12,2),
              (11,11,1),(8,6,2),(5,8,1),(13,10,2),(10,6,1),(6,13,2),(13,13,1),(5,5,2)]:
    b[r][c] = p
positions.append(("Quiet 16 stones", b, 1))

# 3. Quiet 20 stones
b = [[0]*19 for _ in range(19)]
for r,c,p in [(9,9,1),(7,7,2),(8,11,1),(11,8,2),(6,10,1),(12,7,2),(10,12,1),(7,12,2),
              (11,11,1),(8,6,2),(5,8,1),(13,10,2),(10,6,1),(6,13,2),(13,13,1),(5,5,2),
              (4,9,1),(14,9,2),(9,4,1),(9,14,2)]:
    b[r][c] = p
positions.append(("Quiet 20 stones", b, 1))

# 4. With 3-in-rows but no immediate wins/blocks
# Black has XX.X pattern (not triggering tactical), White has XX. pattern
b = [[0]*19 for _ in range(19)]
for r,c,p in [(9,7,1),(9,8,1),(9,10,1),   # Black: XX.X (gap at 9,9)
              (7,7,2),(7,8,2),(7,10,2),     # White: XX.X symmetric
              (5,5,1),(5,12,2),             # Scattered far
              (13,5,1),(13,12,2),
              (11,9,1),(3,9,2)]:
    b[r][c] = p
positions.append(("Patterns XX.X both sides (12)", b, 1))

# 5. Dense with adjacencies but no 3-in-rows (pairs everywhere)
b = [[0]*19 for _ in range(19)]
for r,c,p in [(9,9,1),(9,10,2),(8,8,1),(8,7,2),(10,10,1),(10,11,2),
              (7,9,1),(7,10,2),(11,8,1),(11,7,2),(6,6,1),(6,5,2),
              (12,12,1),(12,13,2),(5,11,1),(5,12,2)]:
    b[r][c] = p
positions.append(("Dense pairs no 3-rows (16)", b, 1))

# 6. Realistic game position: both sides developing
b = [[0]*19 for _ in range(19)]
for r,c,p in [(9,9,1),(8,10,2),(10,8,1),(7,11,2),(11,7,1),(6,12,2),  # Black diagonal
              (8,8,1),(10,10,2),(7,9,1),(11,9,2),                      # Near center
              (9,11,1),(9,7,2),(10,12,1),(8,6,2)]:
    b[r][c] = p
positions.append(("Realistic developing game (14)", b, 1))

print("=" * 110)
print("FINAL BENCHMARK RESULTS (4s per position)")
print("=" * 110)

nps_values = []
for name, board, player in positions:
    nps, nodes, depth = bench(name, board, player)
    if nodes > 0:  # Only count positions that went into main search
        nps_values.append(nps)

print("=" * 110)
if nps_values:
    print(f"Average NPS (main search only): {sum(nps_values)/len(nps_values):,.0f}")
    print(f"Min NPS:     {min(nps_values):,.0f}")
    print(f"Max NPS:     {max(nps_values):,.0f}")
