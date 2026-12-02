"""Student agent"""

import time

import constants
from agents.agent import Agent
from helpers import LINES, Move, check_move_validity, get_valid_moves
from store import register_agent

BOARD_SIZE = 4
NUM_CELLS = 16
NUM_SIZES = 3
NUM_SLOTS = 48

EMPTY = 0
PLAYER_1 = 1
PLAYER_2 = 2
OBSTACLE = 3

# bit-packing layout for state hash (109 bits total):
# bits 0..95 are the 48 board slots * 2 bits
# bits 96..107 are the 6 reserve counts (2 players * 3 sizes) * 2 bits
# bit 108 is for which player to move
RES_BIT_OFFSET = 96
PLAYER_BIT = 1 << 108

INF = 1_000_000
MATE = 100_000
MATE_TH = 90_000
EXACT, LOWER, UPPER = 0, 1, 2

TIME_MARGIN = 0.25
SOFT_TIME_RATIO = 0.45
MAX_DEPTH = 30
MAX_TT_ENTRIES = 250_000

TOP_VALS = (-178.8, 128.3, 43.8)
BURIED_VALS = (-341.4, -12.9, 10.0)
RESERVE_VALS = (-154.4, 146.1, 54.2)
OPEN_LINE_SCORES = {1: 123.1, 2: -47.6, 3: -34.3}

COORDS = tuple((r, c) for r in range(BOARD_SIZE) for c in range(BOARD_SIZE))
COORD_TO_IDX = {coord: i for i, coord in enumerate(COORDS)}


class _TimeUp(Exception):
    pass


def evaluate(state, player):
    my_threats = state.threats(player)
    if state.can_win(player, my_threats):
        return MATE - 1

    opp = 3 - player
    opp_threats = state.threats(opp)

    score = eval_material(state, player) - eval_material(state, opp)
    score += eval_lines(state, player) - eval_lines(state, opp)
    if len(opp_threats) >= 2:
        score -= 9993.2

    return max(-80_000, min(80_000, score))


def eval_material(state, player):
    score = 0
    for idx in state.playable:
        if state.own[idx] != player:
            continue
        top_sz = state.sz[idx]
        heat = state.heat[idx]
        base = idx * 3
        for sz in range(3):
            if state.cells[base + sz] == player:
                if sz == top_sz:
                    score += TOP_VALS[sz] + heat * (79.5 + sz)
                else:
                    score += BURIED_VALS[sz]

    res = state.res[player]
    return score + res[0] * RESERVE_VALS[0] + res[1] * RESERVE_VALS[1] + res[2] * RESERVE_VALS[2]


def eval_lines(state, player):
    opp = 3 - player
    total = 0
    threats = 0
    win_len = state.W

    for line in state.line_cells:
        own_cnt = 0
        opp_cnt = 0
        size_sum = 0
        opp_sz = -1

        for idx in line:
            owner = state.own[idx]
            if owner == player:
                own_cnt += 1
                size_sum += state.sz[idx] + 1
            elif owner == opp:
                opp_cnt += 1
                opp_sz = state.sz[idx]

        if own_cnt == 0:
            continue

        if opp_cnt == 0:
            total += OPEN_LINE_SCORES.get(win_len - own_cnt, 0) + 3.0 * size_sum
            if own_cnt == win_len - 1:
                threats += 1
        elif opp_cnt == 1 and opp_sz < 2 and own_cnt == win_len - 1:
            # opponent is blocking with a small/medium piece that we can still gobble
            total += 463.0 - 34.5 * size_sum
            threats += 1
        elif opp_cnt == 1 and opp_sz < 2 and own_cnt == win_len - 2:
            total += 11.9 + size_sum
        elif opp_cnt == 1 and opp_sz == 2:
            total += 5.6 * own_cnt
        elif own_cnt > opp_cnt:
            total += 4.0 * own_cnt

    if threats >= 2:
        total -= 9206.8
    return total


class GameState:
    def __init__(self, board, reserves, player):
        self.allow_moves = bool(constants.ALLOW_MOVES)
        self.W = int(constants.WIN_LENGTH)
        self.cells = [int(v) for v in board.reshape(-1)]
        self.res = reserves.astype(int).tolist()
        self.own = [EMPTY] * NUM_CELLS
        self.sz = [-1] * NUM_CELLS
        self.bb = [0, 0, 0, 0]
        self.playable = []
        self.z = 0

        obstacle = -1
        for idx in range(NUM_CELLS):
            base = idx * 3
            s0, s1, s2 = self.cells[base:base + 3]
            if s0 == OBSTACLE:
                self.own[idx] = OBSTACLE
                self.bb[OBSTACLE] |= 1 << idx
                obstacle = idx
            else:
                self.playable.append(idx)
                if s2:
                    owner, sz = s2, 2
                elif s1:
                    owner, sz = s1, 1
                elif s0:
                    owner, sz = s0, 0
                else:
                    owner, sz = EMPTY, -1
                self.own[idx] = owner
                self.sz[idx] = sz
                self.bb[owner] |= 1 << idx

        for idx, val in enumerate(self.cells):
            self.z |= val << (idx * 2)
        for p in (PLAYER_1, PLAYER_2):
            for sz in range(3):
                self._update_res_hash(p, sz)
        if player == PLAYER_2:
            self.z |= PLAYER_BIT

        self.masks = []
        self.line_cells = []
        self.heat = [0] * NUM_CELLS
        for line in LINES[self.W]:
            indices = tuple(r * BOARD_SIZE + c for r, c in line)
            if obstacle in indices:
                continue
            self.masks.append(sum(1 << i for i in indices))
            self.line_cells.append(indices)
            for i in indices:
                self.heat[i] += 1

    def _update_slot_hash(self, slot, val):
        shift = slot * 2
        self.z = (self.z & ~(3 << shift)) | (val << shift)

    def _update_res_hash(self, player, sz):
        shift = RES_BIT_OFFSET + ((player - 1) * 3 + sz) * 2
        self.z = (self.z & ~(3 << shift)) | (self.res[player][sz] << shift)

    def _set_top(self, idx, owner, sz):
        old_owner = self.own[idx]
        if old_owner != owner:
            bit = 1 << idx
            self.bb[old_owner] &= ~bit
            self.bb[owner] |= bit
            self.own[idx] = owner
        self.sz[idx] = sz

    def get_valid_moves(self, player):
        moves = []
        for sz in range(3):
            if self.res[player][sz] > 0:
                for dest in self.playable:
                    if self.sz[dest] < sz:
                        moves.append(Move(None, COORDS[dest], sz))

        if self.allow_moves:
            for src in self.playable:
                if self.own[src] != player:
                    continue
                sz = self.sz[src]
                src_coord = COORDS[src]
                for dest in self.playable:
                    if dest != src and self.sz[dest] < sz:
                        moves.append(Move(src_coord, COORDS[dest], sz))
        return moves

    def apply(self, player, move):
        src = -1 if move.src is None else COORD_TO_IDX[move.src]
        dest = COORD_TO_IDX[move.dest]
        sz = move.size
        old_dest = (self.own[dest], self.sz[dest])
        old_src = (EMPTY, -1)

        if src == -1:
            self.res[player][sz] -= 1
            self._update_res_hash(player, sz)
        else:
            old_src = (self.own[src], self.sz[src])
            src_slot = src * 3 + sz
            self.cells[src_slot] = EMPTY
            self._update_slot_hash(src_slot, EMPTY)

            # expose whatever piece was underneath the moved piece
            owner, top_sz = EMPTY, -1
            for lower in range(sz - 1, -1, -1):
                val = self.cells[src * 3 + lower]
                if val:
                    owner, top_sz = val, lower
                    break
            self._set_top(src, owner, top_sz)

        dest_slot = dest * 3 + sz
        self.cells[dest_slot] = player
        self._update_slot_hash(dest_slot, player)
        self._set_top(dest, player, sz)
        self.z ^= PLAYER_BIT
        return (src, dest, sz, player, old_dest, old_src)

    def undo(self, token):
        src, dest, sz, player, old_dest, old_src = token
        dest_slot = dest * 3 + sz
        self.cells[dest_slot] = EMPTY
        self._update_slot_hash(dest_slot, EMPTY)
        self._set_top(dest, *old_dest)

        if src == -1:
            self.res[player][sz] += 1
            self._update_res_hash(player, sz)
        else:
            src_slot = src * 3 + sz
            self.cells[src_slot] = player
            self._update_slot_hash(src_slot, player)
            self._set_top(src, *old_src)
        self.z ^= PLAYER_BIT

    def terminal(self, mover):
        # check if lifting a piece can uncover a winning line for opponent
        for p in (3 - mover, mover):
            bits = self.bb[p]
            if any((bits & mask) == mask for mask in self.masks):
                return p
        return EMPTY

    def threats(self, player):
        targets = []
        seen = 0
        needed = self.W - 1
        p_bits = self.bb[player]
        opp = 3 - player

        for mask in self.masks:
            if (p_bits & mask).bit_count() != needed:
                continue
            # single remaining bit in mask is the missing cell index
            idx = (mask & ~p_bits).bit_length() - 1
            bit = 1 << idx
            if seen & bit:
                continue
            if self.own[idx] == opp and self.sz[idx] == 2:
                continue
            seen |= bit
            targets.append(idx)
        return targets

    def can_win(self, player, targets=None):
        if targets is None:
            targets = self.threats(player)
        if not targets:
            return False

        for target in targets:
            t_sz = self.sz[target]
            if any(self.res[player][sz] > 0 and t_sz < sz for sz in range(3)):
                return True

        if not self.allow_moves:
            return False

        for src in self.playable:
            if self.own[src] != player:
                continue
            sz = self.sz[src]
            for target in targets:
                if target == src or self.sz[target] >= sz:
                    continue
                token = self.apply(player, Move(COORDS[src], COORDS[target], sz))
                won = self.terminal(player) == player
                self.undo(token)
                if won:
                    return True
        return False


@register_agent("student_agent")  # do not change this string
class StudentAgent(Agent):
    """Iterative-deepening negamax alpha-beta agent."""

    def __init__(self):
        super().__init__()
        self.name = "StudentAgent"
        self.killers = [[None, None] for _ in range(50)]
        self.history = {}
        self.tt = {}
        self._tt_sig = None
        self.turn_count = 0
        self.last_depth = 0
        self.last_score = 0
        self.last_nodes = 0

    def step(self, board, reserves, player, opponent):
        start = time.perf_counter()
        current_ply = 2 * self.turn_count + (int(player) - 1)
        self.turn_count += 1
        max_plies = int(getattr(constants, "MAX_PLIES", 100))
        move = self._choose(board, reserves, player, start, max(0, max_plies - current_ply))

        if move is not None and check_move_validity(board, reserves, player, move):
            return move
        legal_moves = get_valid_moves(board, reserves, player)
        if not legal_moves:
            raise RuntimeError("step() was called when the player has no legal moves")
        return legal_moves[0]

    def _order_moves(self, state, player, moves, tt_move, ply, my_threats=None):
        opp = 3 - player
        my_set = set(state.threats(player) if my_threats is None else my_threats)
        opp_set = set(state.threats(opp))
        k0, k1 = self.killers[ply] if ply < len(self.killers) else (None, None)

        scored = []
        for move in moves:
            src = -1 if move.src is None else COORD_TO_IDX[move.src]
            dest = COORD_TO_IDX[move.dest]
            sz = move.size
            s = 0

            if move == tt_move:
                s += 50_000_000
            if dest in my_set:
                s += 20_000_000
            if move == k0 or move == k1:
                s += 5_000_000
            if dest in opp_set:
                s += 3_000_000

            dest_owner = state.own[dest]
            if dest_owner == opp:
                s += 4000 + state.sz[dest] * 500 - sz * 40
            elif dest_owner == EMPTY:
                s += 300 + sz * 20
            else:
                s += 40

            s += state.heat[dest] * 35
            s += -state.heat[src] * 20 if src != -1 else 80
            s += self.history.get((player, src, dest, sz), 0)
            scored.append((s, move))

        scored.sort(key=lambda item: item[0], reverse=True)
        return [m for _, m in scored]

    def _record_killer(self, ply, move):
        if ply < len(self.killers) and self.killers[ply][0] != move:
            self.killers[ply][1] = self.killers[ply][0]
            self.killers[ply][0] = move

    def _record_history(self, player, move, depth):
        src = -1 if move.src is None else COORD_TO_IDX[move.src]
        dest = COORD_TO_IDX[move.dest]
        key = (player, src, dest, move.size)
        self.history[key] = min(self.history.get(key, 0) + depth * depth, 1_000_000)

    def _choose(self, board, reserves, player, start, plies_left=100):
        self.state = GameState(board, reserves, player)
        sig = (int(constants.WIN_LENGTH), bool(constants.ALLOW_MOVES))
        if self._tt_sig != sig or len(self.tt) > MAX_TT_ENTRIES:
            self.tt.clear()
            self._tt_sig = sig

        self.nodes = 0
        self.plies_left = max(0, int(plies_left))
        budget = max(0.05, constants.STEP_TIME_LIMIT - TIME_MARGIN)
        self.deadline = start + budget
        soft_deadline = start + budget * SOFT_TIME_RATIO

        moves = self.state.get_valid_moves(player)
        if not moves:
            raise RuntimeError("no legal moves")

        ordered = self._order_moves(self.state, player, moves, None, 0)
        best = ordered[0]
        self.last_depth = 0

        for depth in range(1, min(MAX_DEPTH, self.plies_left + 1)):
            now = time.perf_counter()
            if now >= self.deadline or (depth > 1 and now >= soft_deadline):
                break
            self._root_partial = None
            try:
                score, move = self._search_root(depth, player, ordered)
            except _TimeUp:
                if self._root_partial is not None and self._root_partial[1] is not None:
                    self.last_score, best = self._root_partial
                break

            if move is not None:
                best = move
                self.last_depth = depth
                self.last_score = score
            if score is not None and abs(score) > MATE_TH:
                break
            ordered = self._order_moves(self.state, player, moves, best, 0)

        self.last_nodes = self.nodes
        return best

    @staticmethod
    def _adjust_mate(val):
        if val > MATE_TH:
            return val - 1
        if val < -MATE_TH:
            return val + 1
        return val

    def _tt_key(self, plies_left):
        return self.state.z if plies_left > 15 else (self.state.z, plies_left)

    def _search_root(self, depth, player, moves):
        alpha, beta = -INF, INF
        best, best_move = -INF, None
        opp = 3 - player
        key = self._tt_key(self.plies_left)

        for move in moves:
            if time.perf_counter() >= self.deadline:
                raise _TimeUp
            token = self.state.apply(player, move)
            winner = self.state.terminal(player)
            if winner == player:
                self.state.undo(token)
                self.tt[key] = (depth, MATE - 1, EXACT, move)
                return MATE - 1, move
            if winner == opp:
                self.state.undo(token)
                continue

            if self.plies_left <= 1:
                val = 0
            else:
                val = self._adjust_mate(
                    -self._negamax(depth - 1, -beta, -alpha, opp, 1, self.plies_left - 1)
                )
            self.state.undo(token)

            if val > best:
                best, best_move = val, move
            if val > alpha:
                alpha = val
            self._root_partial = (best, best_move)

        if best_move is None:
            self.tt[key] = (depth, -(MATE - 1), EXACT, moves[0])
            return -(MATE - 1), moves[0]
        self.tt[key] = (depth, best, EXACT, best_move)
        return best, best_move

    def _negamax(self, depth, alpha, beta, player, ply, plies_left):
        self.nodes += 1
        if (self.nodes & 63) == 0 and time.perf_counter() >= self.deadline:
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
            return evaluate(self.state, player)

        my_threats = self.state.threats(player)
        if self.state.can_win(player, my_threats):
            self.tt[key] = (60, MATE - 1, EXACT, tt_move)
            return MATE - 1

        moves = self.state.get_valid_moves(player)
        if not moves:
            return -(MATE - 1)
        moves = self._order_moves(self.state, player, moves, tt_move, ply, my_threats)

        best, best_move = -INF, None
        opp = 3 - player
        for move in moves:
            token = self.state.apply(player, move)
            winner = self.state.terminal(player)
            if winner == player:
                self.state.undo(token)
                self._record_killer(ply, move)
                self.tt[key] = (depth, MATE - 1, EXACT, move)
                return MATE - 1
            if winner == opp:
                self.state.undo(token)
                continue

            if plies_left <= 1:
                val = 0
            else:
                val = self._adjust_mate(
                    -self._negamax(depth - 1, -beta, -alpha, opp, ply + 1, plies_left - 1)
                )
            self.state.undo(token)

            if val > best:
                best, best_move = val, move
            if val > alpha:
                alpha = val
            if alpha >= beta:
                self._record_killer(ply, move)
                self._record_history(player, move, depth)
                break

        if best_move is None:
            score = -(MATE - 1)
            self.tt[key] = (depth, score, EXACT, moves[0])
            return score

        flag = UPPER if best <= alpha0 else (LOWER if best >= beta else EXACT)
        self.tt[key] = (depth, best, flag, best_move)
        return best