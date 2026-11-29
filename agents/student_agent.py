"""Student agent: iterative-deepening negamax with alpha-beta pruning."""

import time

import constants
from agents.agent import Agent
from helpers import LINES, Move, check_move_validity, get_valid_moves
from store import register_agent

# Board geometry & game entities
BOARD_SIZE = 4
NUM_CELLS = BOARD_SIZE * BOARD_SIZE
NUM_SIZES = 3
NUM_SLOTS = NUM_CELLS * NUM_SIZES
PIECE_SIZES = (0, 1, 2)
LARGE_SIZE = 2
NO_SIZE = -1
PLACEMENT_SRC = -1

EMPTY = 0
PLAYER_1 = 1
PLAYER_2 = 2
OBSTACLE = 3
DEFAULT_MAX_PLIES = 100

# Bit-packing layout for state signature (48 board slots + 6 reserve counts + 1 turn bit)
BITS_PER_ENTRY = 2
ENTRY_MASK = (1 << BITS_PER_ENTRY) - 1
RES_BIT_OFFSET = NUM_SLOTS * BITS_PER_ENTRY
PLAYER_BIT_OFFSET = RES_BIT_OFFSET + 2 * NUM_SIZES * BITS_PER_ENTRY
PLAYER_BIT = 1 << PLAYER_BIT_OFFSET

# Time & search limits
TIME_MARGIN = 0.25
SOFT_TIME_RATIO = 0.45
MIN_SEARCH_BUDGET = 0.05
MAX_SEARCH_DEPTH = 32
MAX_TT_ENTRIES = 250_000
MAX_KILLER_PLY = 48
TIME_CHECK_MASK = 63
ENDGAME_TT_PLY_THRESHOLD = 14
IMMEDIATE_WIN_DEPTH = 64

# Search bounds & Transposition Table flags
MATE = 100_000
MATE_TH = 90_000
INF = 1_000_000
EXACT, LOWER, UPPER = 0, 1, 2

# Move ordering weights (tiered so higher-priority classes strictly dominate)
ORDER_TT_MOVE = 50_000_000
ORDER_WIN_THREAT = 20_000_000
ORDER_KILLER = 5_000_000
ORDER_BLOCK_THREAT = 3_000_000
MAX_HISTORY_SCORE = 1_000_000

ORDER_CAPTURE_BASE = 4000
ORDER_CAPTURE_TARGET_SIZE = 500
ORDER_CAPTURE_SELF_SIZE_PENALTY = 40
ORDER_EMPTY_BASE = 300
ORDER_EMPTY_SIZE_BONUS = 20
ORDER_SELF_STACK = 40
ORDER_DEST_HEAT_BONUS = 35
ORDER_SRC_HEAT_PENALTY = 20
ORDER_PLACEMENT_BONUS = 80

# Static evaluation weights
TOP_PIECE_VALUES = (15, 35, 60)
BURIED_PIECE_VALUES = (2, 5, 10)
RESERVE_PIECE_VALUES = (5, 15, 40)
OPEN_LINE_SCORES = {1: 5000, 2: 180, 3: 25}

DOUBLE_THREAT_MIN = 2
EVAL_HEAT_BASE = 4
EVAL_MULTI_THREAT_PENALTY = 22_000
EVAL_DOUBLE_THREAT_BONUS = 2800
EVAL_SCORE_CLAMP = 80_000

LINE_OPEN_SIZE_WEIGHT = 3
LINE_BLOCKED_THREAT_BASE = 900
LINE_BLOCKED_THREAT_SIZE_WEIGHT = 2
LINE_BLOCKED_SETUP_BASE = 60
LINE_CAPPED_WEIGHT = 5
LINE_CONTESTED_WEIGHT = 4

COORDS = tuple((r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE))
COORD_TO_INDEX = {coord: i for i, coord in enumerate(COORDS)}


class _TimeUp(Exception):
    """Raised when the search reaches its time deadline."""


def _open_points(count, win_length):
    return OPEN_LINE_SCORES.get(win_length - count, 0)


def _evaluate(state, player):
    my_targets = state.threats(player)
    if state.can_win(player, my_targets):
        return MATE - 1
    opponent = 3 - player
    opponent_targets = state.threats(opponent)
    score = _material(state, player) - _material(state, opponent)
    score += _lines(state, player) - _lines(state, opponent)
    if len(opponent_targets) >= DOUBLE_THREAT_MIN:
        score -= EVAL_MULTI_THREAT_PENALTY
    return max(-EVAL_SCORE_CLAMP, min(EVAL_SCORE_CLAMP, score))


def _material(state, player):
    score = 0
    for index in state.playable:
        top_size, owner, heat = state.sz[index], state.own[index], state.heat[index]
        if owner != player:
            continue
        base = index * NUM_SIZES
        for size in PIECE_SIZES:
            if state.cells[base + size] == player:
                if size == top_size:
                    score += TOP_PIECE_VALUES[size] + heat * (EVAL_HEAT_BASE + size)
                else:
                    score += BURIED_PIECE_VALUES[size]
    reserves = state.res[player]
    return score + sum(reserves[size] * RESERVE_PIECE_VALUES[size] for size in PIECE_SIZES)


def _lines(state, player):
    opponent = 3 - player
    total = threats = 0
    for line_cells in state.line_cells:
        own_count = opponent_count = size_sum = 0
        opponent_size = NO_SIZE
        for index in line_cells:
            owner = state.own[index]
            if owner == player:
                own_count += 1
                size_sum += state.sz[index] + 1
            elif owner == opponent:
                opponent_count += 1
                opponent_size = state.sz[index]
        if own_count == 0:
            continue
        if opponent_count == 0:
            total += _open_points(own_count, state.W) + size_sum * LINE_OPEN_SIZE_WEIGHT
            if own_count == state.W - 1:
                threats += 1
        elif opponent_count == 1 and opponent_size < LARGE_SIZE and own_count == state.W - 1:
            total += LINE_BLOCKED_THREAT_BASE + size_sum * LINE_BLOCKED_THREAT_SIZE_WEIGHT
            threats += 1
        elif opponent_count == 1 and opponent_size < LARGE_SIZE and own_count == state.W - 2:
            total += LINE_BLOCKED_SETUP_BASE + size_sum
        elif opponent_count == 1 and opponent_size >= LARGE_SIZE:
            total += LINE_CAPPED_WEIGHT * own_count
        elif own_count > opponent_count:
            total += LINE_CONTESTED_WEIGHT * own_count
    if threats >= DOUBLE_THREAT_MIN:
        total += EVAL_DOUBLE_THREAT_BONUS
    return total


class _GameState:
    """Compact board state using flat lists, bitboards, and incremental hashing."""

    def __init__(self, board, reserves, player):
        self.allow_moves = bool(constants.ALLOW_MOVES)
        self.W = int(constants.WIN_LENGTH)
        self.cells = [int(value) for value in board.reshape(-1)]
        self.res = reserves.astype(int).tolist()
        self.own = [EMPTY] * NUM_CELLS
        self.sz = [NO_SIZE] * NUM_CELLS
        self.bb = [0] * (OBSTACLE + 1)
        self.playable = []
        self.z = 0

        obstacle = NO_SIZE
        for index in range(NUM_CELLS):
            base = index * NUM_SIZES
            s0, s1, s2 = self.cells[base:base + NUM_SIZES]
            if s0 == OBSTACLE:
                self.own[index] = OBSTACLE
                self.bb[OBSTACLE] |= 1 << index
                obstacle = index
            else:
                self.playable.append(index)
                if s2:
                    owner, size = s2, 2
                elif s1:
                    owner, size = s1, 1
                elif s0:
                    owner, size = s0, 0
                else:
                    owner, size = EMPTY, NO_SIZE
                self.own[index], self.sz[index] = owner, size
                self.bb[owner] |= 1 << index

        for index, value in enumerate(self.cells):
            self.z |= value << (index * BITS_PER_ENTRY)
        for p in (PLAYER_1, PLAYER_2):
            for size in PIECE_SIZES:
                self._write_reserve_hash(p, size)
        if player == PLAYER_2:
            self.z |= PLAYER_BIT

        self._setup_lines(obstacle)

    def _setup_lines(self, obstacle):
        self.masks = []
        self.line_cells = []
        self.heat = [0] * NUM_CELLS
        for line in LINES[self.W]:
            indices = tuple(r * BOARD_SIZE + c for r, c in line)
            if obstacle in indices:
                continue
            mask = sum(1 << i for i in indices)
            self.masks.append(mask)
            self.line_cells.append(indices)
            for i in indices:
                self.heat[i] += 1

    def _write_slot_hash(self, idx, value):
        shift = idx * BITS_PER_ENTRY
        self.z = (self.z & ~(ENTRY_MASK << shift)) | (value << shift)

    def _write_reserve_hash(self, player, size):
        shift = RES_BIT_OFFSET + ((player - 1) * NUM_SIZES + size) * BITS_PER_ENTRY
        self.z = (self.z & ~(ENTRY_MASK << shift)) | (self.res[player][size] << shift)

    def _set_top(self, index, owner, size):
        old_owner = self.own[index]
        if old_owner != owner:
            bit = 1 << index
            self.bb[old_owner] &= ~bit
            self.bb[owner] |= bit
            self.own[index] = owner
        self.sz[index] = size

    def get_valid_moves(self, player):
        moves = [
            Move(None, COORDS[dest], size)
            for size in PIECE_SIZES
            if self.res[player][size] > 0
            for dest in self.playable
            if self.sz[dest] < size
        ]
        if self.allow_moves:
            for source in self.playable:
                if self.own[source] != player:
                    continue
                size = self.sz[source]
                moves.extend(
                    Move(COORDS[source], COORDS[dest], size)
                    for dest in self.playable
                    if dest != source and self.sz[dest] < size
                )
        return moves

    def apply(self, player, move):
        src = PLACEMENT_SRC if move.src is None else COORD_TO_INDEX[move.src]
        dest = COORD_TO_INDEX[move.dest]
        size = move.size
        old_dest = (self.own[dest], self.sz[dest])
        old_source = (EMPTY, NO_SIZE)

        if src == PLACEMENT_SRC:
            self.res[player][size] -= 1
            self._write_reserve_hash(player, size)
        else:
            old_source = (self.own[src], self.sz[src])
            source_slot = src * NUM_SIZES + size
            self.cells[source_slot] = EMPTY
            self._write_slot_hash(source_slot, EMPTY)
            owner, top_size = EMPTY, NO_SIZE
            for lower_size in range(size - 1, -1, -1):
                value = self.cells[src * NUM_SIZES + lower_size]
                if value:
                    owner, top_size = value, lower_size
                    break
            self._set_top(src, owner, top_size)

        dest_slot = dest * NUM_SIZES + size
        self.cells[dest_slot] = player
        self._write_slot_hash(dest_slot, player)
        self._set_top(dest, player, size)
        self.z ^= PLAYER_BIT
        return src, dest, size, player, old_dest, old_source

    def undo(self, token):
        src, dest, size, player, old_dest, old_source = token
        dest_slot = dest * NUM_SIZES + size
        self.cells[dest_slot] = EMPTY
        self._write_slot_hash(dest_slot, EMPTY)
        self._set_top(dest, *old_dest)

        if src == PLACEMENT_SRC:
            self.res[player][size] += 1
            self._write_reserve_hash(player, size)
        else:
            source_slot = src * NUM_SIZES + size
            self.cells[source_slot] = player
            self._write_slot_hash(source_slot, player)
            self._set_top(src, *old_source)
        self.z ^= PLAYER_BIT

    def terminal(self, mover):
        for player in (3 - mover, mover):
            bits = self.bb[player]
            if any((bits & mask) == mask for mask in self.masks):
                return player
        return EMPTY

    def threats(self, player):
        targets = []
        seen = 0
        needed = self.W - 1
        player_bits = self.bb[player]
        opponent = 3 - player
        for mask in self.masks:
            if (player_bits & mask).bit_count() != needed:
                continue
            index = (mask & ~player_bits).bit_length() - 1
            bit = 1 << index
            if seen & bit:
                continue
            if self.own[index] == opponent and self.sz[index] >= LARGE_SIZE:
                continue
            seen |= bit
            targets.append(index)
        return targets

    def can_win(self, player, targets=None):
        if targets is None:
            targets = self.threats(player)
        if not targets:
            return False

        for target in targets:
            target_size = self.sz[target]
            if any(self.res[player][size] > 0 and target_size < size for size in PIECE_SIZES):
                return True

        if not self.allow_moves:
            return False

        for source in self.playable:
            if self.own[source] != player:
                continue
            size = self.sz[source]
            for target in targets:
                if target == source or self.sz[target] >= size:
                    continue
                move = Move(COORDS[source], COORDS[target], size)
                token = self.apply(player, move)
                try:
                    if self.terminal(player) == player:
                        return True
                finally:
                    self.undo(token)
        return False


class _MoveOrdering:
    """Orders candidate moves using TT hints, threats, killers, and history."""

    def __init__(self):
        self.killers = [[None, None] for _ in range(MAX_KILLER_PLY)]
        self.history = [
            [[[0] * NUM_SIZES for _ in range(NUM_CELLS)] for _ in range(NUM_CELLS + 1)]
            for _ in range(PLAYER_2 + 1)
        ]

    def order(self, state, player, moves, tt_move, ply, my_targets=None):
        opponent = 3 - player
        my_targets = set(state.threats(player) if my_targets is None else my_targets)
        opponent_targets = set(state.threats(opponent))
        killer = self.killers[ply] if ply < len(self.killers) else (None, None)
        scored = []

        for move in moves:
            src = PLACEMENT_SRC if move.src is None else COORD_TO_INDEX[move.src]
            dest = COORD_TO_INDEX[move.dest]
            size = move.size
            score = 0
            if move == tt_move:
                score += ORDER_TT_MOVE
            if dest in my_targets:
                score += ORDER_WIN_THREAT
            if move == killer[0] or move == killer[1]:
                score += ORDER_KILLER
            if dest in opponent_targets:
                score += ORDER_BLOCK_THREAT

            dest_owner = state.own[dest]
            if dest_owner == opponent:
                score += (
                    ORDER_CAPTURE_BASE
                    + state.sz[dest] * ORDER_CAPTURE_TARGET_SIZE
                    - size * ORDER_CAPTURE_SELF_SIZE_PENALTY
                )
            elif dest_owner == EMPTY:
                score += ORDER_EMPTY_BASE + size * ORDER_EMPTY_SIZE_BONUS
            else:
                score += ORDER_SELF_STACK

            score += state.heat[dest] * ORDER_DEST_HEAT_BONUS
            score += (
                -state.heat[src] * ORDER_SRC_HEAT_PENALTY
                if src != PLACEMENT_SRC
                else ORDER_PLACEMENT_BONUS
            )
            score += min(self.history[player][src + 1][dest][size], MAX_HISTORY_SCORE)
            scored.append((score, move))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [move for _, move in scored]

    def record_killer(self, ply, move):
        if ply < len(self.killers) and self.killers[ply][0] != move:
            self.killers[ply][1] = self.killers[ply][0]
            self.killers[ply][0] = move

    def record_history(self, player, move, depth):
        src = PLACEMENT_SRC if move.src is None else COORD_TO_INDEX[move.src]
        dest = COORD_TO_INDEX[move.dest]
        row = self.history[player][src + 1][dest]
        row[move.size] = min(row[move.size] + depth * depth, MAX_HISTORY_SCORE)


@register_agent("student_agent")  # do not change this string
class StudentAgent(Agent):
    """Iterative-deepening negamax alpha-beta agent."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.ordering = _MoveOrdering()
        self.last_depth = 0
        self.last_score = 0
        self.last_nodes = 0
        self.turn_count = 0
        self.tt = {}
        self._tt_sig = None

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        current_ply = 2 * self.turn_count + (int(player) - 1)
        self.turn_count += 1
        max_plies = int(getattr(constants, "MAX_PLIES", DEFAULT_MAX_PLIES))
        move = self._choose(board, reserves, player, start, max(0, max_plies - current_ply))

        if move is not None and check_move_validity(board, reserves, player, move):
            return move
        legal_moves = get_valid_moves(board, reserves, player)
        if not legal_moves:
            raise RuntimeError("step() was called when the player has no legal moves")
        return legal_moves[0]

    def _choose(self, board, reserves, player, start, plies_left=DEFAULT_MAX_PLIES):
        self.state = _GameState(board, reserves, player)
        signature = (int(constants.WIN_LENGTH), bool(constants.ALLOW_MOVES))
        if self._tt_sig != signature or len(self.tt) > MAX_TT_ENTRIES:
            self.tt.clear()
            self._tt_sig = signature

        self.nodes = 0
        self.plies_left = max(0, int(plies_left))
        budget = max(MIN_SEARCH_BUDGET, constants.STEP_TIME_LIMIT - TIME_MARGIN)
        self.deadline = start + budget
        soft_deadline = start + budget * SOFT_TIME_RATIO
        moves = self.state.get_valid_moves(player)
        if not moves:
            raise RuntimeError("no legal moves")

        ordered = self.ordering.order(self.state, player, moves, None, 0)
        best = ordered[0]
        self.last_depth = 0

        for depth in range(1, min(MAX_SEARCH_DEPTH, self.plies_left + 1)):
            now = time.perf_counter()
            if now >= self.deadline or (depth > 1 and now >= soft_deadline):
                break
            self._root_partial = None
            try:
                score, move = self._search_root(depth, player, ordered)
            except _TimeUp:
                if self._root_partial is not None:
                    score, move = self._root_partial
                    if move is not None:
                        best = move
                        self.last_score = score
                break
            if move is not None:
                best = move
                self.last_depth = depth
                self.last_score = score
            if score is not None and abs(score) > MATE_TH:
                break
            ordered = self.ordering.order(self.state, player, moves, best, 0)

        self.last_nodes = self.nodes
        return best

    @staticmethod
    def _adjust(value):
        if value > MATE_TH:
            return value - 1
        if value < -MATE_TH:
            return value + 1
        return value

    def _tt_key(self, plies_left):
        return self.state.z if plies_left > ENDGAME_TT_PLY_THRESHOLD else (self.state.z, plies_left)

    def _search_root(self, depth, player, moves):
        alpha, beta = -INF, INF
        alpha0 = alpha
        best, best_move = -INF, None
        opponent = 3 - player
        key = self._tt_key(self.plies_left)

        for move in moves:
            if time.perf_counter() >= self.deadline:
                raise _TimeUp
            token = self.state.apply(player, move)
            won = revealed = False
            value = 0
            try:
                winner = self.state.terminal(player)
                if winner == player:
                    won = True
                elif winner == opponent:
                    revealed = True
                elif self.plies_left <= 1:
                    value = 0
                else:
                    value = self._adjust(
                        -self._negamax(depth - 1, -beta, -alpha, opponent, 1, self.plies_left - 1)
                    )
            finally:
                self.state.undo(token)

            if won:
                self.tt[key] = (depth, MATE - 1, EXACT, move)
                return MATE - 1, move
            if revealed:
                continue
            if value > best:
                best, best_move = value, move
            if value > alpha:
                alpha = value
            self._root_partial = (best, best_move)

        if best_move is None:
            self.tt[key] = (depth, -(MATE - 1), EXACT, moves[0])
            return -(MATE - 1), moves[0]
        flag = UPPER if best <= alpha0 else (LOWER if best >= beta else EXACT)
        self.tt[key] = (depth, best, flag, best_move)
        return best, best_move

    def _negamax(self, depth, alpha, beta, player, ply, plies_left):
        self.nodes += 1
        if (self.nodes & TIME_CHECK_MASK) == 0 and time.perf_counter() >= self.deadline:
            raise _TimeUp
        if plies_left <= 0:
            return 0

        alpha0 = alpha
        key = self._tt_key(plies_left)
        entry = self.tt.get(key)
        tt_move = None
        if entry is not None:
            tt_depth, tt_score, tt_flag, tt_move = entry
            if tt_depth >= depth:
                if (
                    tt_flag == EXACT
                    or (tt_flag == LOWER and tt_score >= beta)
                    or (tt_flag == UPPER and tt_score <= alpha)
                ):
                    return tt_score

        if depth <= 0:
            return _evaluate(self.state, player)

        my_targets = self.state.threats(player)
        if self.state.can_win(player, my_targets):
            self.tt[key] = (IMMEDIATE_WIN_DEPTH, MATE - 1, EXACT, tt_move)
            return MATE - 1

        moves = self.state.get_valid_moves(player)
        if not moves:
            return -(MATE - 1)
        moves = self.ordering.order(self.state, player, moves, tt_move, ply, my_targets)

        best, best_move = -INF, None
        opponent = 3 - player
        for move in moves:
            token = self.state.apply(player, move)
            won = revealed = False
            value = 0
            try:
                winner = self.state.terminal(player)
                if winner == player:
                    won = True
                elif winner == opponent:
                    revealed = True
                elif plies_left <= 1:
                    value = 0
                else:
                    value = self._adjust(
                        -self._negamax(depth - 1, -beta, -alpha, opponent, ply + 1, plies_left - 1)
                    )
            finally:
                self.state.undo(token)

            if won:
                self.ordering.record_killer(ply, move)
                self.tt[key] = (depth, MATE - 1, EXACT, move)
                return MATE - 1
            if revealed:
                continue
            if value > best:
                best, best_move = value, move
            if value > alpha:
                alpha = value
            if alpha >= beta:
                self.ordering.record_killer(ply, move)
                self.ordering.record_history(player, move, depth)
                break

        if best_move is None:
            score = -(MATE - 1)
            self.tt[key] = (depth, score, EXACT, moves[0])
            return score
        flag = UPPER if best <= alpha0 else (LOWER if best >= beta else EXACT)
        self.tt[key] = (depth, best, flag, best_move)
        return best