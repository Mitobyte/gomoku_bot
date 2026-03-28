from __future__ import annotations

from functools import lru_cache
from random import Random
from typing import Iterable, Sequence

Move = tuple[int, int]
Direction = tuple[int, int]

DIRECTIONS: tuple[Direction, ...] = ((1, 0), (0, 1), (1, 1), (1, -1))
DEFAULT_SIZE = 19
DEFAULT_RADIUS = 2
_RNG = Random(20260306)
_ZOBRIST = tuple(
    tuple((_RNG.getrandbits(64), _RNG.getrandbits(64)) for _ in range(DEFAULT_SIZE * DEFAULT_SIZE))
)


def normalize_cell(value: object) -> int:
    if value in (0, None, ".", "_", " "):
        return 0
    if value in (1, "1", "X", "x", "B", "b", "black", "BLACK"):
        return 1
    if value in (-1, 2, "2", "O", "o", "W", "w", "white", "WHITE"):
        return -1
    raise ValueError(f"Unsupported cell value: {value!r}")


def normalize_player(value: object) -> int:
    cell = normalize_cell(value)
    if cell == 0:
        raise ValueError("Player token cannot be empty.")
    return cell


@lru_cache(maxsize=None)
def neighbor_map(size: int, radius: int) -> tuple[tuple[int, ...], ...]:
    mapping: list[tuple[int, ...]] = []
    for index in range(size * size):
        row, col = divmod(index, size)
        neighbors: list[int] = []
        for d_row in range(-radius, radius + 1):
            for d_col in range(-radius, radius + 1):
                if d_row == 0 and d_col == 0:
                    continue
                next_row = row + d_row
                next_col = col + d_col
                if 0 <= next_row < size and 0 <= next_col < size:
                    neighbors.append(next_row * size + next_col)
        mapping.append(tuple(neighbors))
    return tuple(mapping)


@lru_cache(maxsize=None)
def line_indices(size: int) -> tuple[tuple[int, ...], ...]:
    lines: list[tuple[int, ...]] = []

    for row in range(size):
        lines.append(tuple(row * size + col for col in range(size)))

    for col in range(size):
        lines.append(tuple(row * size + col for row in range(size)))

    for start_col in range(size):
        diag: list[int] = []
        row = 0
        col = start_col
        while row < size and col < size:
            diag.append(row * size + col)
            row += 1
            col += 1
        if len(diag) >= 5:
            lines.append(tuple(diag))

    for start_row in range(1, size):
        diag = []
        row = start_row
        col = 0
        while row < size and col < size:
            diag.append(row * size + col)
            row += 1
            col += 1
        if len(diag) >= 5:
            lines.append(tuple(diag))

    for start_col in range(size):
        diag = []
        row = 0
        col = start_col
        while row < size and col >= 0:
            diag.append(row * size + col)
            row += 1
            col -= 1
        if len(diag) >= 5:
            lines.append(tuple(diag))

    for start_row in range(1, size):
        diag = []
        row = start_row
        col = size - 1
        while row < size and col >= 0:
            diag.append(row * size + col)
            row += 1
            col -= 1
        if len(diag) >= 5:
            lines.append(tuple(diag))

    return tuple(lines)


class Board:
    __slots__ = ("size", "cells", "history", "neighbor_counts", "occupied", "hash")

    def __init__(self, size: int = DEFAULT_SIZE) -> None:
        if size != DEFAULT_SIZE:
            raise ValueError(f"This scaffold currently assumes a {DEFAULT_SIZE}x{DEFAULT_SIZE} board.")
        self.size = size
        self.cells = [0] * (size * size)
        self.history: list[int] = []
        self.neighbor_counts = [0] * (size * size)
        self.occupied = 0
        self.hash = 0

    @classmethod
    def from_rows(cls, rows: Sequence[Sequence[object]]) -> "Board":
        size = len(rows)
        if size == 0:
            raise ValueError("Board rows cannot be empty.")
        if any(len(row) != size for row in rows):
            raise ValueError("Board must be square.")
        board = cls(size=size)
        neighbors = neighbor_map(size, DEFAULT_RADIUS)
        for row_index, row in enumerate(rows):
            for col_index, raw_value in enumerate(row):
                value = normalize_cell(raw_value)
                if value == 0:
                    continue
                index = row_index * size + col_index
                board.cells[index] = value
                board.occupied += 1
                zobrist_col = 0 if value == 1 else 1
                board.hash ^= _ZOBRIST[index][zobrist_col]
                for neighbor in neighbors[index]:
                    board.neighbor_counts[neighbor] += 1
        return board

    def index(self, row: int, col: int) -> int:
        return row * self.size + col

    def rc(self, index: int) -> Move:
        return divmod(index, self.size)

    def in_bounds(self, row: int, col: int) -> bool:
        return 0 <= row < self.size and 0 <= col < self.size

    def is_empty(self, index: int) -> bool:
        return self.cells[index] == 0

    def is_full(self) -> bool:
        return self.occupied == self.size * self.size

    @property
    def last_move(self) -> int | None:
        return self.history[-1] if self.history else None

    def place(self, index: int, player: int) -> None:
        if not self.is_empty(index):
            raise ValueError(f"Cell {self.rc(index)} is already occupied.")
        self.cells[index] = player
        self.history.append(index)
        self.occupied += 1
        zobrist_col = 0 if player == 1 else 1
        self.hash ^= _ZOBRIST[index][zobrist_col]
        for neighbor in neighbor_map(self.size, DEFAULT_RADIUS)[index]:
            self.neighbor_counts[neighbor] += 1

    def undo(self) -> None:
        if not self.history:
            raise ValueError("Cannot undo with empty history.")
        index = self.history.pop()
        player = self.cells[index]
        self.cells[index] = 0
        self.occupied -= 1
        zobrist_col = 0 if player == 1 else 1
        self.hash ^= _ZOBRIST[index][zobrist_col]
        for neighbor in neighbor_map(self.size, DEFAULT_RADIUS)[index]:
            self.neighbor_counts[neighbor] -= 1

    def candidate_indices(self, radius: int = DEFAULT_RADIUS) -> list[int]:
        if self.occupied == 0:
            center = self.size // 2
            return [self.index(center, center)]
        if radius != DEFAULT_RADIUS:
            neighbors = neighbor_map(self.size, radius)
            counts = [0] * (self.size * self.size)
            for index, value in enumerate(self.cells):
                if value == 0:
                    continue
                for neighbor in neighbors[index]:
                    counts[neighbor] += 1
            return [index for index, value in enumerate(self.cells) if value == 0 and counts[index] > 0]
        return [index for index, value in enumerate(self.cells) if value == 0 and self.neighbor_counts[index] > 0]

    def has_five_from(self, index: int, player: int) -> bool:
        row, col = self.rc(index)
        for d_row, d_col in DIRECTIONS:
            total = 1
            total += self._count_direction(row, col, d_row, d_col, player)
            total += self._count_direction(row, col, -d_row, -d_col, player)
            if total >= 5:
                return True
        return False

    def iter_line_strings(self, perspective: int) -> Iterable[str]:
        for line in line_indices(self.size):
            chars = ["O"]
            for index in line:
                chars.append(self._perspective_char(self.cells[index], perspective))
            chars.append("O")
            yield "".join(chars)

    def line_string_through(self, index: int, d_row: int, d_col: int, perspective: int) -> tuple[str, int]:
        row, col = self.rc(index)

        start_row = row
        start_col = col
        while self.in_bounds(start_row - d_row, start_col - d_col):
            start_row -= d_row
            start_col -= d_col

        chars = ["O"]
        center_position = 0
        current_row = start_row
        current_col = start_col
        while self.in_bounds(current_row, current_col):
            if current_row == row and current_col == col:
                center_position = len(chars)
            chars.append(self._perspective_char(self.cells[self.index(current_row, current_col)], perspective))
            current_row += d_row
            current_col += d_col
        chars.append("O")
        return "".join(chars), center_position

    def as_rows(self) -> list[list[int]]:
        return [self.cells[row * self.size : (row + 1) * self.size] for row in range(self.size)]

    def _count_direction(self, row: int, col: int, d_row: int, d_col: int, player: int) -> int:
        count = 0
        next_row = row + d_row
        next_col = col + d_col
        while self.in_bounds(next_row, next_col):
            if self.cells[self.index(next_row, next_col)] != player:
                break
            count += 1
            next_row += d_row
            next_col += d_col
        return count

    @staticmethod
    def _perspective_char(value: int, perspective: int) -> str:
        if value == 0:
            return "."
        if value == perspective:
            return "X"
        return "O"

