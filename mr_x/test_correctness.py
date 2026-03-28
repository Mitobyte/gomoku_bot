#!/usr/bin/env python3
"""Test that the optimized engine still finds correct tactical moves."""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import engine_wrapper as engine

def test_win_detection():
    """Black has 4 in a row, should find the winning move."""
    board = [[0]*19 for _ in range(19)]
    # Black: (9,7), (9,8), (9,9), (9,10) -- needs (9,6) or (9,11) for 5
    board[9][7] = 1; board[9][8] = 1; board[9][9] = 1; board[9][10] = 1
    board[8][8] = 2; board[8][9] = 2; board[10][8] = 2  # some white stones

    engine.reset()
    result = engine.analyze(board, 1, 1000)
    move = (result.row, result.col)
    assert move in [(9, 6), (9, 11)], f"Expected winning move at (9,6) or (9,11), got {move}"
    print(f"  WIN: Black wins at {move} -- PASS")

def test_block_detection():
    """White has 4 in a row, black must block."""
    board = [[0]*19 for _ in range(19)]
    # White: (9,7), (9,8), (9,9), (9,10) -- black must play (9,6) or (9,11)
    board[9][7] = 2; board[9][8] = 2; board[9][9] = 2; board[9][10] = 2
    board[8][8] = 1; board[8][9] = 1; board[10][8] = 1  # some black stones

    engine.reset()
    result = engine.analyze(board, 1, 1000)
    move = (result.row, result.col)
    assert move in [(9, 6), (9, 11)], f"Expected blocking move at (9,6) or (9,11), got {move}"
    print(f"  BLOCK: Black blocks at {move} -- PASS")

def test_vcf_still_works():
    """Position where VCF should still find a win (4+ consecutive)."""
    board = [[0]*19 for _ in range(19)]
    # Black has XXXX. pattern: 4 in a row with open end
    board[9][7] = 1; board[9][8] = 1; board[9][9] = 1; board[9][10] = 1
    # White scattered, no immediate threats
    board[7][7] = 2; board[7][12] = 2; board[11][7] = 2; board[11][12] = 2

    engine.reset()
    result = engine.analyze(board, 1, 1000)
    move = (result.row, result.col)
    # Should find the 5th stone
    assert move in [(9, 6), (9, 11)], f"Expected VCF win at (9,6) or (9,11), got {move}"
    print(f"  VCF: Black wins via VCF at {move} -- PASS")

def test_quiet_position():
    """Quiet position should not crash or return invalid moves."""
    board = [[0]*19 for _ in range(19)]
    board[9][9] = 1; board[7][7] = 2; board[8][11] = 1; board[11][8] = 2
    board[6][10] = 1; board[12][7] = 2

    engine.reset()
    result = engine.analyze(board, 1, 2000)
    assert 0 <= result.row < 19 and 0 <= result.col < 19, f"Invalid move: ({result.row}, {result.col})"
    assert board[result.row][result.col] == 0, f"Move on occupied cell: ({result.row}, {result.col})"
    print(f"  QUIET: Black plays ({result.row}, {result.col}) depth={result.depth} -- PASS")

if __name__ == "__main__":
    print("Correctness tests:")
    test_win_detection()
    test_block_detection()
    test_vcf_still_works()
    test_quiet_position()
    print("\nAll tests passed!")
