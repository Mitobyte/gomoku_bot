from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Sequence

from gomoku_bot.board import Board, Move, normalize_player
from gomoku_bot.eval import DEFAULT_EVAL_PARAMS, EvalParams, LOSS_SCORE, WIN_SCORE, evaluate_board, score_move
from gomoku_bot.tactics import analyze_move, forcing_moves, fork_moves, move_is_forcing, winning_moves

NEG_INF = -10**18
POS_INF = 10**18


class SearchTimeout(RuntimeError):
    pass


@dataclass(slots=True)
class TTEntry:
    depth: int
    score: int
    bound: str
    best_move: int | None


@dataclass(slots=True)
class SearchStats:
    nodes: int = 0
    tt_hits: int = 0
    beta_cutoffs: int = 0
    threat_extensions: int = 0
    threat_solver_nodes: int = 0
    completed_depth: int = 0
    elapsed_ms: float = 0.0


@dataclass(slots=True)
class SearchResult:
    move: Move
    score: int
    completed_depth: int
    principal_variation: tuple[Move, ...]
    forced_win_line: tuple[Move, ...] | None
    stats: SearchStats


class GomokuEngine:
    def __init__(
        self,
        *,
        max_depth: int = 6,
        move_radius: int = 2,
        max_candidates: int = 18,
        default_time_limit_ms: int = 1500,
        threat_extensions: int = 1,
        threat_search_depth: int = 4,
        threat_search_attack_limit: int = 10,
        threat_search_defense_limit: int = 24,
        defense_mix: float = 0.94,
        preferred_move_bonus: int = 3_000_000_000,
        killer_move_bonus: int = 40_000_000,
        history_bonus_scale: int = 2_000,
        eval_params: EvalParams | dict[str, int | float] | None = None,
    ) -> None:
        self.max_depth = max_depth
        self.move_radius = move_radius
        self.max_candidates = max_candidates
        self.default_time_limit_ms = default_time_limit_ms
        self.threat_extensions = threat_extensions
        self.threat_search_depth = threat_search_depth
        self.threat_search_attack_limit = threat_search_attack_limit
        self.threat_search_defense_limit = threat_search_defense_limit
        self.defense_mix = defense_mix
        self.preferred_move_bonus = preferred_move_bonus
        self.killer_move_bonus = killer_move_bonus
        self.history_bonus_scale = history_bonus_scale
        self.eval_params = EvalParams.from_value(eval_params)
        self.tt: dict[tuple[int, int, int], TTEntry] = {}
        self.history_scores: dict[tuple[int, int], int] = {}
        self.killer_moves: dict[int, list[int]] = {}

    def reset_search_state(self) -> None:
        self.tt.clear()
        self.history_scores.clear()
        self.killer_moves.clear()

    def choose_move(
        self,
        rows: Board | Sequence[Sequence[object]],
        *,
        player: object,
        time_limit_ms: int | None = None,
    ) -> Move:
        return self.analyze(rows, player=player, time_limit_ms=time_limit_ms).move

    def analyze(
        self,
        rows: Board | Sequence[Sequence[object]],
        *,
        player: object,
        time_limit_ms: int | None = None,
    ) -> SearchResult:
        board = rows if isinstance(rows, Board) else Board.from_rows(rows)
        side = normalize_player(player)
        limit_ms = time_limit_ms or self.default_time_limit_ms
        deadline = time.monotonic() + max(0.01, limit_ms / 1000.0)
        started_at = time.monotonic()
        stats = SearchStats()

        try:
            tactical_move = self._pick_tactical_move(board, side, deadline)
        except SearchTimeout:
            tactical_move = None
        if tactical_move is not None:
            move = board.rc(tactical_move)
            tactical_score = score_move(board, tactical_move, side, self.eval_params)
            threats = analyze_move(board, tactical_move, side)
            proven_line: tuple[Move, ...] | None = None
            if tactical_score >= WIN_SCORE or threats.winning_replies >= 2 or threats.open_fours > 0 or threats.open_threes >= 2:
                try:
                    indices = self._forced_line_from_first_move(
                        board,
                        side,
                        tactical_move,
                        self._deadline_slice(deadline, fraction=0.35, max_ms=250),
                        stats,
                    )
                except SearchTimeout:
                    indices = None
                if indices is not None:
                    proven_line = tuple(board.rc(index) for index in indices)
            stats.elapsed_ms = (time.monotonic() - started_at) * 1000.0
            return SearchResult(
                move=move,
                score=tactical_score,
                completed_depth=0,
                principal_variation=proven_line or (move,),
                forced_win_line=proven_line or ((move,) if tactical_score >= WIN_SCORE else None),
                stats=stats,
            )

        solver_deadline = self._deadline_slice(deadline, fraction=0.45, max_ms=450)
        try:
            forced_line = self._find_forced_win(board, side, solver_deadline, stats)
        except SearchTimeout:
            forced_line = None
        if forced_line:
            move = board.rc(forced_line[0])
            line = tuple(board.rc(index) for index in forced_line)
            stats.elapsed_ms = (time.monotonic() - started_at) * 1000.0
            return SearchResult(
                move=move,
                score=WIN_SCORE - len(forced_line),
                completed_depth=0,
                principal_variation=line,
                forced_win_line=line,
                stats=stats,
            )

        score, best_move, completed_depth = self._iterative_deepening(board, side, deadline, stats)
        pv = tuple(self._principal_variation(board, side, limit=max(2, completed_depth + 2)))
        move = board.rc(best_move)
        stats.completed_depth = completed_depth
        stats.elapsed_ms = (time.monotonic() - started_at) * 1000.0
        return SearchResult(
            move=move,
            score=score,
            completed_depth=completed_depth,
            principal_variation=pv or (move,),
            forced_win_line=None,
            stats=stats,
        )

    def find_forced_win(
        self,
        rows: Board | Sequence[Sequence[object]],
        *,
        player: object,
        time_limit_ms: int | None = None,
    ) -> tuple[Move, ...] | None:
        board = rows if isinstance(rows, Board) else Board.from_rows(rows)
        side = normalize_player(player)
        limit_ms = time_limit_ms or self.default_time_limit_ms
        deadline = time.monotonic() + max(0.01, limit_ms / 1000.0)
        stats = SearchStats()
        try:
            line = self._find_forced_win(board, side, deadline, stats)
        except SearchTimeout:
            return None
        if not line:
            return None
        return tuple(board.rc(index) for index in line)

    def proof_winning_moves(
        self,
        rows: Board | Sequence[Sequence[object]],
        *,
        player: object,
        time_limit_ms: int | None = None,
        max_moves: int | None = None,
    ) -> list[tuple[Move, tuple[Move, ...]]]:
        board = rows if isinstance(rows, Board) else Board.from_rows(rows)
        side = normalize_player(player)
        limit_ms = time_limit_ms or self.default_time_limit_ms
        deadline = time.monotonic() + max(0.01, limit_ms / 1000.0)
        stats = SearchStats()
        candidates = self._forcing_attack_candidates(board, side)
        if max_moves is not None:
            candidates = candidates[:max_moves]

        winning: list[tuple[Move, tuple[Move, ...]]] = []
        for index, move in enumerate(candidates):
            move_deadline = self._candidate_deadline(deadline, len(candidates) - index)
            try:
                line = self._forced_line_from_first_move(board, side, move, move_deadline, stats)
            except SearchTimeout:
                continue
            if line is None:
                continue
            winning.append((board.rc(move), tuple(board.rc(current) for current in line)))
        winning.sort(key=lambda item: (len(item[1]), item[0]))
        return winning

    def proof_safe_moves(
        self,
        rows: Board | Sequence[Sequence[object]],
        *,
        player: object,
        time_limit_ms: int | None = None,
        max_moves: int | None = None,
    ) -> list[Move]:
        board = rows if isinstance(rows, Board) else Board.from_rows(rows)
        side = normalize_player(player)
        limit_ms = time_limit_ms or self.default_time_limit_ms
        deadline = time.monotonic() + max(0.01, limit_ms / 1000.0)
        stats = SearchStats()
        candidate_limit = max_moves if max_moves is not None else max(self.max_candidates, self.threat_search_defense_limit)
        candidates = self._ordered_candidates(board, side, limit=candidate_limit, ply=0)

        safe_moves: list[Move] = []
        for index, move in enumerate(candidates):
            move_deadline = self._candidate_deadline(deadline, len(candidates) - index)
            board.place(move, side)
            try:
                if board.has_five_from(move, side):
                    safe_moves.append(board.rc(move))
                    continue
                try:
                    line = self._find_forced_win(board, -side, move_deadline, stats)
                except SearchTimeout:
                    continue
                if line is None:
                    safe_moves.append(board.rc(move))
            finally:
                board.undo()

        return safe_moves

    def _iterative_deepening(
        self,
        board: Board,
        player: int,
        deadline: float,
        stats: SearchStats,
    ) -> tuple[int, int, int]:
        ordered = self._ordered_candidates(board, player, limit=max(self.max_candidates, 1), ply=0)
        if not ordered:
            center = board.size // 2
            return 0, board.index(center, center), 0

        best_move = ordered[0]
        best_score = score_move(board, best_move, player, self.eval_params)
        completed_depth = 0
        aspiration_window = 100_000
        for depth in range(1, self.max_depth + 1):
            try:
                if depth <= 1 or best_score <= LOSS_SCORE or best_score >= WIN_SCORE:
                    # Full window for depth 1 or terminal scores
                    score, move = self._search_root(board, player, depth, deadline, stats)
                else:
                    # Aspiration window search
                    asp_alpha = best_score - aspiration_window
                    asp_beta = best_score + aspiration_window
                    score, move = self._search_root(
                        board, player, depth, deadline, stats,
                        alpha=asp_alpha, beta=asp_beta,
                    )
                    if score <= asp_alpha or score >= asp_beta:
                        # Aspiration failed, re-search with full window
                        score, move = self._search_root(board, player, depth, deadline, stats)
            except SearchTimeout:
                break
            if move is not None:
                best_move = move
                best_score = score
                completed_depth = depth
            if score >= WIN_SCORE:
                break
        return best_score, best_move, completed_depth

    def _search_root(
        self,
        board: Board,
        player: int,
        depth: int,
        deadline: float,
        stats: SearchStats,
        alpha: int = NEG_INF,
        beta: int = POS_INF,
    ) -> tuple[int, int | None]:
        self._check_time(deadline)
        best_score = NEG_INF
        best_move: int | None = None

        tt_entry = self.tt.get((board.hash, player, -1 if board.last_move is None else board.last_move))
        tt_move = tt_entry.best_move if tt_entry else None
        moves = self._ordered_candidates(
            board,
            player,
            limit=self._candidate_limit(depth, board.occupied),
            ply=0,
            preferred_move=tt_move,
        )
        for i, move in enumerate(moves):
            self._check_time(deadline)
            board.place(move, player)
            try:
                if i == 0:
                    score = -self._negamax(
                        board, depth - 1, -beta, -alpha, -player,
                        deadline, self.threat_extensions, 1, stats,
                    )
                else:
                    # LMR for late moves at sufficient depth
                    if i >= 4 and depth >= 3:
                        score = -self._negamax(
                            board, depth - 2, -alpha - 1, -alpha, -player,
                            deadline, self.threat_extensions, 1, stats,
                        )
                    else:
                        score = -self._negamax(
                            board, depth - 1, -alpha - 1, -alpha, -player,
                            deadline, self.threat_extensions, 1, stats,
                        )
                    # Re-search if null window / reduced depth fails high
                    if score > alpha and (i >= 4 and depth >= 3 or alpha < score < beta):
                        score = -self._negamax(
                            board, depth - 1, -beta, -alpha, -player,
                            deadline, self.threat_extensions, 1, stats,
                        )
            finally:
                board.undo()

            if score > best_score:
                best_score = score
                best_move = move
            alpha = max(alpha, score)
            if alpha >= beta:
                break

        return best_score, best_move

    def _negamax(
        self,
        board: Board,
        depth: int,
        alpha: int,
        beta: int,
        player: int,
        deadline: float,
        extensions_left: int,
        ply: int,
        stats: SearchStats,
    ) -> int:
        self._check_time(deadline)
        stats.nodes += 1

        last_move = board.last_move
        if last_move is not None and board.has_five_from(last_move, -player):
            return LOSS_SCORE - depth

        if depth == 0 and extensions_left > 0 and last_move is not None and move_is_forcing(board, last_move, -player):
            depth = 1
            extensions_left -= 1
            stats.threat_extensions += 1

        if depth == 0 or board.is_full():
            return evaluate_board(board, player, self.eval_params)

        key = (board.hash, player, -1 if last_move is None else last_move)
        entry = self.tt.get(key)
        original_alpha = alpha
        original_beta = beta
        if entry is not None and entry.depth >= depth:
            stats.tt_hits += 1
            if entry.bound == "exact":
                return entry.score
            if entry.bound == "lower":
                alpha = max(alpha, entry.score)
            if entry.bound == "upper":
                beta = min(beta, entry.score)
            if alpha >= beta:
                return entry.score

        best_score = NEG_INF
        best_move: int | None = None
        moves = self._ordered_candidates(
            board,
            player,
            limit=self._candidate_limit(depth, board.occupied),
            ply=ply,
            preferred_move=entry.best_move if entry else None,
        )

        if not moves:
            return 0

        for i, move in enumerate(moves):
            self._check_time(deadline)
            board.place(move, player)
            try:
                if i == 0:
                    score = -self._negamax(
                        board, depth - 1, -beta, -alpha, -player,
                        deadline, extensions_left, ply + 1, stats,
                    )
                else:
                    # LMR for late moves at sufficient depth
                    if i >= 4 and depth >= 3:
                        score = -self._negamax(
                            board, depth - 2, -alpha - 1, -alpha, -player,
                            deadline, extensions_left, ply + 1, stats,
                        )
                    else:
                        score = -self._negamax(
                            board, depth - 1, -alpha - 1, -alpha, -player,
                            deadline, extensions_left, ply + 1, stats,
                        )
                    # Re-search if null window / reduced depth fails high
                    if score > alpha and (i >= 4 and depth >= 3 or alpha < score < beta):
                        score = -self._negamax(
                            board, depth - 1, -beta, -alpha, -player,
                            deadline, extensions_left, ply + 1, stats,
                        )
            finally:
                board.undo()

            if score > best_score:
                best_score = score
                best_move = move
            alpha = max(alpha, score)
            if alpha >= beta:
                stats.beta_cutoffs += 1
                self._record_cutoff(player, move, depth, ply)
                break

        bound = "exact"
        if best_score <= original_alpha:
            bound = "upper"
        elif best_score >= original_beta:
            bound = "lower"
        self.tt[key] = TTEntry(depth=depth, score=best_score, bound=bound, best_move=best_move)
        return best_score

    def _pick_tactical_move(self, board: Board, player: int, deadline: float) -> int | None:
        self._check_time(deadline)
        candidates = board.candidate_indices(radius=self.move_radius)
        if len(candidates) == 1:
            return candidates[0]

        instant_wins = winning_moves(board, player, candidates=candidates)
        if instant_wins:
            return self._best_tactical_choice(board, player, instant_wins)

        forced_blocks = winning_moves(board, -player, candidates=candidates)
        if forced_blocks:
            return self._best_tactical_choice(board, player, forced_blocks)

        winning_forks = fork_moves(board, player, candidates=candidates)
        if winning_forks:
            return self._best_tactical_choice(board, player, winning_forks)

        # Anti-fork heuristic removed: let the main search handle anti-forks
        # instead of returning low-quality moves with depth=0.

        return None

    def _ordered_candidates(
        self,
        board: Board,
        player: int,
        *,
        limit: int,
        ply: int,
        preferred_move: int | None = None,
        candidates: list[int] | None = None,
    ) -> list[int]:
        candidates = list(candidates) if candidates is not None else board.candidate_indices(radius=self.move_radius)
        if not candidates:
            return []

        killer_set = set(self.killer_moves.get(ply, ()))
        scored: list[tuple[int, int]] = []
        for move in candidates:
            attack = score_move(board, move, player, self.eval_params)
            defense = score_move(board, move, -player, self.eval_params)
            total = max(attack, int(defense * self.defense_mix))
            total += self.history_scores.get((player, move), 0)
            if move == preferred_move:
                total += self.preferred_move_bonus
            if move in killer_set:
                total += self.killer_move_bonus
            scored.append((total, move))

        scored.sort(reverse=True)
        return [move for _, move in scored[:limit]]

    def _candidate_limit(self, depth: int, occupied: int) -> int:
        if occupied < 8:
            return 18
        if depth >= 4:
            return 12
        if depth >= 3:
            return 14
        if depth >= 2:
            return 16
        if depth == 1:
            return 10
        return self.max_candidates

    @staticmethod
    def _check_time(deadline: float) -> None:
        if time.monotonic() >= deadline:
            raise SearchTimeout

    @staticmethod
    def _deadline_slice(deadline: float, *, fraction: float, max_ms: int) -> float:
        now = time.monotonic()
        remaining = max(0.0, deadline - now)
        if remaining == 0:
            return now
        window = min(max_ms / 1000.0, remaining * fraction)
        return min(deadline, now + max(0.001, window))

    @staticmethod
    def _candidate_deadline(deadline: float, remaining_candidates: int, *, max_ms: int = 300) -> float:
        now = time.monotonic()
        remaining = max(0.0, deadline - now)
        if remaining == 0:
            return now
        per_candidate = remaining / max(1, remaining_candidates)
        return min(deadline, now + max(0.001, min(per_candidate, max_ms / 1000.0)))

    def _record_cutoff(self, player: int, move: int, depth: int, ply: int) -> None:
        self.history_scores[(player, move)] = (
            self.history_scores.get((player, move), 0) + depth * depth * self.history_bonus_scale
        )
        killers = self.killer_moves.setdefault(ply, [])
        if move in killers:
            return
        killers.insert(0, move)
        del killers[2:]

    def _best_tactical_choice(self, board: Board, player: int, moves: list[int]) -> int:
        return max(moves, key=lambda move: self._tactical_priority(board, player, move))

    def _best_anti_fork_move(
        self,
        board: Board,
        player: int,
        candidates: list[int],
        deadline: float,
    ) -> int | None:
        opponent_forks = fork_moves(board, -player, candidates=candidates)
        if not opponent_forks:
            return None

        best_move: int | None = None
        best_rank: tuple[int, int, int, int, int] | None = None
        baseline = len(opponent_forks)

        for move in candidates:
            self._check_time(deadline)
            if not board.is_empty(move):
                continue
            board.place(move, player)
            try:
                remaining_wins = len(winning_moves(board, -player))
                remaining_forks = len(fork_moves(board, -player))
                our_wins = len(winning_moves(board, player))
                rank = (
                    1 if remaining_wins > 0 else 0,
                    remaining_forks,
                    remaining_wins,
                    -our_wins,
                    -evaluate_board(board, player, self.eval_params),
                )
            finally:
                board.undo()

            if best_rank is None or rank < best_rank:
                best_rank = rank
                best_move = move

        if best_rank is None:
            return None
        if best_rank[0] == 0 and best_rank[1] < baseline:
            return best_move
        return None

    def _tactical_priority(self, board: Board, player: int, move: int) -> tuple[int, int, int, int, int]:
        threats = analyze_move(board, move, player)
        return (
            1 if threats.wins_now else 0,
            threats.winning_replies,
            threats.open_fours,
            threats.open_threes,
            -threats.opponent_immediate_wins,
            score_move(board, move, player, self.eval_params),
        )

    def _find_forced_win(
        self,
        board: Board,
        player: int,
        deadline: float,
        stats: SearchStats,
    ) -> list[int] | None:
        if self.threat_search_depth <= 0 or board.occupied < 4:
            return None
        cache: dict[tuple[int, int, int], tuple[int, ...] | None] = {}
        line = self._prove_forced_win(board, player, self.threat_search_depth, deadline, cache, stats)
        return list(line) if line is not None else None

    def _forced_line_from_first_move(
        self,
        board: Board,
        attacker: int,
        move: int,
        deadline: float,
        stats: SearchStats,
    ) -> tuple[int, ...] | None:
        self._check_time(deadline)
        cache: dict[tuple[int, int, int], tuple[int, ...] | None] = {}
        board.place(move, attacker)
        try:
            if board.has_five_from(move, attacker):
                return (move,)

            defenses = self._defense_candidates(board, attacker, move)
            if not defenses:
                return None

            representative: tuple[int, ...] | None = None
            for defense in defenses:
                self._check_time(deadline)
                board.place(defense, -attacker)
                try:
                    if board.has_five_from(defense, -attacker):
                        return None
                    continuation = self._prove_forced_win(
                        board,
                        attacker,
                        max(0, self.threat_search_depth - 1),
                        deadline,
                        cache,
                        stats,
                    )
                    if continuation is None:
                        return None
                    if representative is None or len(continuation) < len(representative):
                        representative = continuation
                finally:
                    board.undo()

            return (move,) + (representative or ())
        finally:
            board.undo()

    def _prove_forced_win(
        self,
        board: Board,
        attacker: int,
        attacks_left: int,
        deadline: float,
        cache: dict[tuple[int, int, int], tuple[int, ...] | None],
        stats: SearchStats,
    ) -> tuple[int, ...] | None:
        self._check_time(deadline)
        stats.threat_solver_nodes += 1

        key = (board.hash, attacker, attacks_left)
        if key in cache:
            return cache[key]

        immediate = winning_moves(board, attacker)
        if immediate:
            move = self._best_tactical_choice(board, attacker, immediate)
            line = (move,)
            cache[key] = line
            return line

        if attacks_left == 0 or board.is_full():
            cache[key] = None
            return None

        attack_moves = self._forcing_attack_candidates(board, attacker)
        if not attack_moves:
            cache[key] = None
            return None

        for move in attack_moves:
            board.place(move, attacker)
            try:
                if board.has_five_from(move, attacker):
                    line = (move,)
                    cache[key] = line
                    return line

                defenses = self._defense_candidates(board, attacker, move)
                if not defenses:
                    continue

                representative: tuple[int, ...] | None = None
                all_defenses_fail = True
                for defense in defenses:
                    board.place(defense, -attacker)
                    try:
                        if board.has_five_from(defense, -attacker):
                            all_defenses_fail = False
                            break
                        continuation = self._prove_forced_win(
                            board,
                            attacker,
                            attacks_left - 1,
                            deadline,
                            cache,
                            stats,
                        )
                        if continuation is None:
                            all_defenses_fail = False
                            break
                        if representative is None or len(continuation) < len(representative):
                            representative = continuation
                    finally:
                        board.undo()

                if all_defenses_fail:
                    line = (move,) + (representative or ())
                    cache[key] = line
                    return line
            finally:
                board.undo()

        cache[key] = None
        return None

    def _forcing_attack_candidates(self, board: Board, attacker: int) -> list[int]:
        candidates = board.candidate_indices(radius=self.move_radius)
        seen: set[int] = set()
        ordered: list[int] = []

        for group in (
            winning_moves(board, attacker, candidates=candidates),
            fork_moves(board, attacker, candidates=candidates),
            forcing_moves(board, attacker, candidates=candidates),
        ):
            for move in sorted(group, key=lambda current: self._tactical_priority(board, attacker, current), reverse=True):
                if move in seen:
                    continue
                seen.add(move)
                ordered.append(move)
                if len(ordered) >= self.threat_search_attack_limit:
                    return ordered

        fallback = self._ordered_candidates(
            board,
            attacker,
            limit=self.threat_search_attack_limit,
            ply=0,
            candidates=candidates,
        )
        for move in fallback:
            if move not in seen:
                ordered.append(move)
                if len(ordered) >= self.threat_search_attack_limit:
                    break
        return ordered

    def _defense_candidates(self, board: Board, attacker: int, attack_move: int) -> list[int]:
        defender = -attacker
        candidates = board.candidate_indices(radius=self.move_radius)

        counter_wins = winning_moves(board, defender, candidates=candidates)
        if counter_wins:
            return self._ordered_candidates(
                board,
                defender,
                limit=len(counter_wins),
                ply=0,
                candidates=counter_wins,
            )

        urgent: set[int] = set()
        urgent.update(winning_moves(board, attacker, candidates=candidates))
        urgent.update(fork_moves(board, attacker, candidates=candidates))
        urgent.update(forcing_moves(board, attacker, candidates=candidates))
        urgent.update(self._local_candidates(board, attack_move, radius=1))
        urgent.update(self._local_candidates(board, attack_move, radius=2))

        if urgent:
            urgent_moves = self._ordered_candidates(
                board,
                defender,
                limit=len(urgent),
                ply=0,
                candidates=list(urgent),
            )
        else:
            urgent_moves = []

        ordered = self._ordered_candidates(
            board,
            defender,
            limit=min(len(candidates), self.threat_search_defense_limit),
            ply=0,
            candidates=candidates,
        )

        combined: list[int] = []
        seen: set[int] = set()
        for move in urgent_moves + ordered:
            if move in seen:
                continue
            seen.add(move)
            combined.append(move)
            if len(combined) >= self.threat_search_defense_limit:
                break
        return combined

    def _local_candidates(self, board: Board, center_move: int, radius: int) -> list[int]:
        row, col = board.rc(center_move)
        local: list[int] = []
        for d_row in range(-radius, radius + 1):
            for d_col in range(-radius, radius + 1):
                next_row = row + d_row
                next_col = col + d_col
                if not board.in_bounds(next_row, next_col):
                    continue
                index = board.index(next_row, next_col)
                if board.is_empty(index):
                    local.append(index)
        return local

    def _principal_variation(self, board: Board, player: int, *, limit: int) -> list[Move]:
        sequence: list[int] = []
        pv: list[Move] = []
        seen: set[tuple[int, int, int]] = set()
        try:
            for _ in range(limit):
                key = (board.hash, player, -1 if board.last_move is None else board.last_move)
                if key in seen:
                    break
                seen.add(key)
                entry = self.tt.get(key)
                if entry is None or entry.best_move is None or not board.is_empty(entry.best_move):
                    break
                sequence.append(entry.best_move)
                pv.append(board.rc(entry.best_move))
                board.place(entry.best_move, player)
                if board.has_five_from(entry.best_move, player):
                    break
                player *= -1
        finally:
            while sequence:
                board.undo()
                sequence.pop()

        return pv


def choose_move(
    rows: Board | Sequence[Sequence[object]],
    *,
    player: object,
    time_limit_ms: int | None = None,
    engine: GomokuEngine | None = None,
) -> Move:
    bot = engine or GomokuEngine()
    return bot.choose_move(rows, player=player, time_limit_ms=time_limit_ms)
