from __future__ import annotations

from dataclasses import asdict, dataclass

from gomoku_bot.board import Board, DIRECTIONS

WIN_SCORE = 10_000_000_000
LOSS_SCORE = -WIN_SCORE

OPEN_FOUR_PATTERNS = (".XXXX.",)
SIMPLE_FOUR_PATTERNS = ("OXXXX.", ".XXXXO", "XX.XX", "X.XXX", "XXX.X")
OPEN_THREE_PATTERNS = (".XXX.", ".XX.X.", ".X.XX.")
OPEN_TWO_PATTERNS = (".XX.", ".X.X.")

BASE_OPENING_SHAPE_BONUS = {
    (0, 0): 120_000,
    (0, 1): 90_000,
    (1, 1): 82_000,
    (0, 2): 70_000,
    (1, 2): 64_000,
    (2, 2): 50_000,
    (0, 3): 26_000,
    (1, 3): 20_000,
    (2, 3): 14_000,
    (3, 3): 8_000,
}


@dataclass(frozen=True, slots=True)
class EvalParams:
    open_four_score: int = 250_000_000
    simple_four_score: int = 8_000_000
    open_three_score: int = 600_000
    open_two_score: int = 20_000
    center_bonus: int = 100
    opening_stone_bonus: int = 18_000
    opening_shape_scale: float = 1.0
    opponent_scale: float = 1.05

    @classmethod
    def from_value(cls, value: "EvalParams | dict[str, int | float] | None") -> "EvalParams":
        if value is None:
            return DEFAULT_EVAL_PARAMS
        if isinstance(value, cls):
            return value
        return cls(**value)

    def as_dict(self) -> dict[str, int | float]:
        return dict(asdict(self))


DEFAULT_EVAL_PARAMS = EvalParams()


def count_overlapping(text: str, token: str) -> int:
    count = 0
    start = 0
    while True:
        position = text.find(token, start)
        if position == -1:
            return count
        count += 1
        start = position + 1


def count_patterns(text: str, patterns: tuple[str, ...]) -> int:
    return sum(count_overlapping(text, token) for token in patterns)


def pattern_groups(params: EvalParams) -> tuple[tuple[tuple[str, ...], int], ...]:
    return (
        (("XXXXX",), WIN_SCORE),
        (OPEN_FOUR_PATTERNS, params.open_four_score),
        (SIMPLE_FOUR_PATTERNS, params.simple_four_score),
        (OPEN_THREE_PATTERNS, params.open_three_score),
        (OPEN_TWO_PATTERNS, params.open_two_score),
    )


def score_line(text: str, params: EvalParams = DEFAULT_EVAL_PARAMS) -> int:
    total = 0
    for tokens, weight in pattern_groups(params):
        total += count_patterns(text, tokens) * weight
    return total


def evaluate_board(board: Board, player: int, params: EvalParams = DEFAULT_EVAL_PARAMS) -> int:
    if board.occupied == 0:
        return 0
    player_score = sum(score_line(line, params) for line in board.iter_line_strings(player))
    opponent_score = sum(score_line(line, params) for line in board.iter_line_strings(-player))
    return player_score - int(opponent_score * params.opponent_scale)


def count_patterns_through_move(board: Board, index: int, player: int, patterns: tuple[str, ...]) -> int:
    total = 0
    for d_row, d_col in DIRECTIONS:
        line, _ = board.line_string_through(index, d_row, d_col, player)
        total += count_patterns(line, patterns)
    return total


def opening_move_bonus(board: Board, index: int, player: int, params: EvalParams = DEFAULT_EVAL_PARAMS) -> int:
    if board.occupied > 8:
        return 0

    row, col = board.rc(index)
    center = board.size // 2
    dr = abs(row - center)
    dc = abs(col - center)
    shape = tuple(sorted((dr, dc)))
    bonus = int(BASE_OPENING_SHAPE_BONUS.get(shape, 0) * params.opening_shape_scale)
    for d_row in (-1, 0, 1):
        for d_col in (-1, 0, 1):
            if d_row == 0 and d_col == 0:
                continue
            next_row = row + d_row
            next_col = col + d_col
            if not board.in_bounds(next_row, next_col):
                continue
            stone = board.cells[board.index(next_row, next_col)]
            if stone == player:
                bonus += params.opening_stone_bonus
            elif stone == -player:
                bonus += params.opening_stone_bonus // 2
    return bonus


def score_move(board: Board, index: int, player: int, params: EvalParams = DEFAULT_EVAL_PARAMS) -> int:
    if not board.is_empty(index):
        return LOSS_SCORE

    board.place(index, player)
    try:
        if board.has_five_from(index, player):
            return WIN_SCORE

        score = 0
        for d_row, d_col in DIRECTIONS:
            line, _ = board.line_string_through(index, d_row, d_col, player)
            score += score_line(line, params)

        row, col = board.rc(index)
        center = board.size // 2
        center_distance = abs(row - center) + abs(col - center)
        score += max(0, (board.size - center_distance)) * params.center_bonus
        score += opening_move_bonus(board, index, player, params)
        return score
    finally:
        board.undo()
