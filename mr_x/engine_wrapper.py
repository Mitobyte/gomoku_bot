"""Thin ctypes wrapper around the C engine (engine_c.so)."""

import ctypes
import os
import sys

_dir = os.path.dirname(os.path.abspath(__file__))

# Try .so first (Linux/macOS), then .dylib (macOS)
for ext in (".so", ".dylib"):
    path = os.path.join(_dir, f"engine_c{ext}")
    if os.path.exists(path):
        _lib = ctypes.cdll.LoadLibrary(path)
        break
else:
    print(f"ERROR: engine_c.so not found in {_dir}", file=sys.stderr)
    print("Compile with: cc -O3 -march=native -shared -o engine_c.so engine_c.c", file=sys.stderr)
    sys.exit(1)


class EngineResult(ctypes.Structure):
    _fields_ = [
        ("row", ctypes.c_int),
        ("col", ctypes.c_int),
        ("score", ctypes.c_int64),
        ("depth", ctypes.c_int),
        ("nodes", ctypes.c_int64),
        ("forced_win_in", ctypes.c_int),
        ("elapsed_ms", ctypes.c_double),
        ("tt_hits", ctypes.c_int64),
        ("beta_cutoffs", ctypes.c_int64),
    ]


# Set up function signatures
_lib.engine_init.argtypes = []
_lib.engine_init.restype = None

_lib.engine_reset.argtypes = []
_lib.engine_reset.restype = None

_lib.engine_analyze.argtypes = [
    ctypes.POINTER(ctypes.c_int),  # board_flat[361]
    ctypes.c_int,                   # player (1=black, 2=white)
    ctypes.c_int,                   # time_limit_ms
    ctypes.POINTER(EngineResult),   # result
]
_lib.engine_analyze.restype = None

# Initialise once on import
_lib.engine_init()

_FlatBoard = ctypes.c_int * 361


def reset():
    """Clear TT, history, and killer tables (call between games)."""
    _lib.engine_reset()


def analyze(board_2d, player, time_limit_ms):
    """Analyze a position and return the best move.

    Args:
        board_2d: 19x19 list-of-lists with 0=empty, 1=black, 2=white
        player: 1 (black) or 2 (white)
        time_limit_ms: time budget in milliseconds

    Returns:
        EngineResult with .row, .col, .score, .depth, .nodes,
        .forced_win_in, .elapsed_ms, .tt_hits, .beta_cutoffs
    """
    flat = _FlatBoard()
    for r in range(19):
        row = board_2d[r]
        base = r * 19
        for c in range(19):
            flat[base + c] = row[c]

    result = EngineResult()
    _lib.engine_analyze(flat, player, time_limit_ms, ctypes.byref(result))
    return result
