from __future__ import annotations

from dataclasses import dataclass

from gomoku_bot.board import Board
from gomoku_bot.eval import OPEN_FOUR_PATTERNS, OPEN_THREE_PATTERNS, SIMPLE_FOUR_PATTERNS, count_patterns_through_move


@dataclass(slots=True)
class MoveThreats:
    wins_now: bool
    open_fours: int
    simple_fours: int
    open_threes: int
    winning_replies: int
    opponent_immediate_wins: int


def winning_moves(board: Board, player: int, *, candidates: list[int] | None = None) -> list[int]:
    moves = candidates if candidates is not None else board.candidate_indices()
    winners: list[int] = []
    for move in moves:
        if not board.is_empty(move):
            continue
        board.place(move, player)
        try:
            if board.has_five_from(move, player):
                winners.append(move)
        finally:
            board.undo()
    return winners


def analyze_move(board: Board, move: int, player: int) -> MoveThreats:
    board.place(move, player)
    try:
        wins_now = board.has_five_from(move, player)
        if wins_now:
            return MoveThreats(
                wins_now=True,
                open_fours=0,
                simple_fours=0,
                open_threes=0,
                winning_replies=0,
                opponent_immediate_wins=0,
            )

        open_fours = count_patterns_through_move(board, move, player, OPEN_FOUR_PATTERNS)
        simple_fours = count_patterns_through_move(board, move, player, SIMPLE_FOUR_PATTERNS)
        open_threes = count_patterns_through_move(board, move, player, OPEN_THREE_PATTERNS)
        our_replies = len(winning_moves(board, player))
        opponent_replies = len(winning_moves(board, -player))
        return MoveThreats(
            wins_now=False,
            open_fours=open_fours,
            simple_fours=simple_fours,
            open_threes=open_threes,
            winning_replies=our_replies,
            opponent_immediate_wins=opponent_replies,
        )
    finally:
        board.undo()


def fork_moves(board: Board, player: int, *, candidates: list[int] | None = None) -> list[int]:
    moves = candidates if candidates is not None else board.candidate_indices()
    forks: list[int] = []
    for move in moves:
        if not board.is_empty(move):
            continue
        threats = analyze_move(board, move, player)
        if threats.wins_now:
            continue
        if threats.opponent_immediate_wins > 0:
            continue
        if threats.winning_replies >= 2 or threats.open_fours >= 2 or threats.open_threes >= 2:
            forks.append(move)
    return forks


def forcing_moves(board: Board, player: int, *, candidates: list[int] | None = None) -> list[int]:
    moves = candidates if candidates is not None else board.candidate_indices()
    forcing: list[int] = []
    for move in moves:
        if not board.is_empty(move):
            continue
        threats = analyze_move(board, move, player)
        if threats.wins_now:
            forcing.append(move)
            continue
        if threats.opponent_immediate_wins > 0:
            continue
        if (
            threats.open_fours > 0
            or threats.simple_fours > 0
            or threats.open_threes > 0
            or threats.winning_replies >= 2
        ):
            forcing.append(move)
    return forcing


def move_is_forcing(board: Board, move: int, player: int) -> bool:
    if board.cells[move] != player:
        return False
    if board.has_five_from(move, player):
        return True
    if count_patterns_through_move(board, move, player, OPEN_FOUR_PATTERNS) > 0:
        return True
    if count_patterns_through_move(board, move, player, SIMPLE_FOUR_PATTERNS) > 0:
        return True
    if count_patterns_through_move(board, move, player, OPEN_THREE_PATTERNS) > 0:
        return True
    if len(winning_moves(board, player)) >= 2:
        return True
    return False
