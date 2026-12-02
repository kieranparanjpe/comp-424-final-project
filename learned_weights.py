"""
python3 learned_weights.py --games 200 --rounds 3
python3 learned_weights.py --games 200 --rounds 3 --anchor ling
python3 learned_weights.py --load iter_round0.npz --rounds 2
"""

import argparse
import contextlib
import io

import numpy as np

import constants
from helpers import check_endgame, execute_move, new_game, random_move
from agents import evaluation as E
from agents.game_state import CustomBackend, NO_SIZE
from agents.student_agent import StudentAgent

ORIG_EVALUATE = E.evaluate
K = 1000.0
LARGE = E.LARGE_SIZE
TIME_LIMIT = 0.5
RAND_PLIES = 4
EPS = 0.05
LR = 0.1
EPOCHS = 2000
L2_GRID = (0.0, 0.001, 0.01, 0.1, 1.0, 10.0)
MATCH_GAMES = 40
SEED = 0

FEATURE_NAMES = (
    "top_s0", "top_s1", "top_s2",  # my visible pieces by size
    "buried_s0", "buried_s1", "buried_s2",  # my covered pieces (only in stacks I own the top of)
    "reserve_s0", "reserve_s1", "reserve_s2",  # pieces still in hand
    "heat_top", "heat_x_size",  # sum of line-heat of my visible pieces (and x size)
    "open_need1", "open_need2", "open_need3",  # open lines needing 1/2/3 more of mine
    "open_size_sum",  # sum of (size+1) of my pieces on open lines
    "blocked_threat_cnt", "blocked_threat_size_sum",  # W-1 of mine + one coverable enemy piece
    "blocked_setup_cnt", "blocked_setup_size_sum",  # W-2 of mine + one coverable enemy piece
    "capped_own_pieces",  # my pieces in lines capped by an enemy LARGE
    "contested_own_pieces",  # my pieces in lines where I outnumber the enemy
    "double_threat",  # I have >= 2 line threats
    "opp_multi_threat",  # opponent has >= 2 completion targets (one-sided)
)

W_INIT = np.array([
    *E.TOP_PIECE_VALUES, *E.BURIED_PIECE_VALUES, *E.RESERVE_PIECE_VALUES,
    E.EVAL_HEAT_BASE, 1,
    E.OPEN_LINE_SCORES[1], E.OPEN_LINE_SCORES[2], E.OPEN_LINE_SCORES[3],
    E.LINE_OPEN_SIZE_WEIGHT,
    E.LINE_BLOCKED_THREAT_BASE, E.LINE_BLOCKED_THREAT_SIZE_WEIGHT,
    E.LINE_BLOCKED_SETUP_BASE, 1,
    E.LINE_CAPPED_WEIGHT, E.LINE_CONTESTED_WEIGHT,
    E.EVAL_DOUBLE_THREAT_BONUS,
    -E.EVAL_MULTI_THREAT_PENALTY,
], dtype=float)
W0 = W_INIT / K
FREE = np.ones(len(W_INIT), bool)
FREE[[FEATURE_NAMES.index("heat_x_size"), FEATURE_NAMES.index("blocked_setup_size_sum")]] = False


def side_features(state, p):
    opp = 3 - p
    W = state.W
    own, sz, cells, heat, res = state.own, state.sz, state.cells, state.heat, state.res

    top, buried = [0, 0, 0], [0, 0, 0]
    heat_top = heat_size = 0
    for index in state.playable:
        if own[index] != p:
            continue
        top_size, h, base = sz[index], heat[index], index * 3
        for size in (0, 1, 2):
            if cells[base + size] == p:
                if size == top_size:
                    top[size] += 1
                    heat_top += h
                    heat_size += h * size
                else:
                    buried[size] += 1
    reserve = [res[p][0], res[p][1], res[p][2]]

    open_need = [0, 0, 0, 0]
    open_size = 0
    bt_cnt = bt_size = bs_cnt = bs_size = capped = contested = threats = 0
    for line_cells in state.line_cells:
        own_count = opp_count = size_sum = 0
        opp_size = NO_SIZE
        for index in line_cells:
            owner = own[index]
            if owner == p:
                own_count += 1
                size_sum += sz[index] + 1
            elif owner == opp:
                opp_count += 1
                opp_size = sz[index]
        if own_count == 0:
            continue
        if opp_count == 0:
            need = W - own_count
            if 1 <= need <= 3:
                open_need[need] += 1
            open_size += size_sum
            if own_count == W - 1:
                threats += 1
        elif opp_count == 1 and opp_size < LARGE and own_count == W - 1:
            bt_cnt += 1
            bt_size += size_sum
            threats += 1
        elif opp_count == 1 and opp_size < LARGE and own_count == W - 2:
            bs_cnt += 1
            bs_size += size_sum
        elif opp_count == 1 and opp_size >= LARGE:
            capped += own_count
        elif own_count > opp_count:
            contested += own_count

    double = 1 if threats >= E.DOUBLE_THREAT_MIN else 0
    return [*top, *buried, *reserve, heat_top, heat_size,
            open_need[1], open_need[2], open_need[3], open_size,
            bt_cnt, bt_size, bs_cnt, bs_size, capped, contested, double]


def features(state, mover):
    mine = side_features(state, mover)
    theirs = side_features(state, 3 - mover)
    x = [a - b for a, b in zip(mine, theirs)]
    x.append(1 if len(state.threats(3 - mover)) >= E.DOUBLE_THREAT_MIN else 0)
    return x


def make_eval(w_search):
    w = [float(v) for v in w_search]
    clamp = E.EVAL_SCORE_CLAMP

    def evaluate(state, player):
        if state.can_win(player, state.threats(player)):
            return E.MATE - 1
        x = features(state, player)
        s = 0.0
        for wi, xi in zip(w, x):
            s += wi * xi
        return max(-clamp, min(clamp, s))
    return evaluate


def pick_move(evals, agents, board, reserves, player, ply, rng, rand_plies, eps):
    if ply < rand_plies or rng.random() < eps:
        return random_move(board, reserves, player, rng)
    agent = agents[player]
    agent.turn_count = ply // 2
    E.evaluate = evals[player]
    with contextlib.redirect_stdout(io.StringIO()):
        return agent.step(board.copy(), reserves.copy(), player, 3 - player)


def play_game(seed, rng, rand_plies, eps, evals, record):
    board, reserves, _, _ = new_game(seed)
    agents = {1: StudentAgent(), 2: StudentAgent()}
    player, ply, rows = 1, 0, []
    try:
        while True:
            over, winner, _ = check_endgame(board, reserves, player, ply)
            if over:
                break
            if record:
                state = CustomBackend(board, reserves, player)
                if not state.can_win(player, state.threats(player)):
                    rows.append((features(state, player), player, ply))
            execute_move(board, reserves, player,
                         pick_move(evals, agents, board, reserves, player, ply, rng, rand_plies, eps))
            player, ply = 3 - player, ply + 1
    finally:
        E.evaluate = ORIG_EVALUATE
    return rows, winner


def collect(n_games, w, seed):
    ev = make_eval(w * K)
    evals = {1: ev, 2: ev}
    rng = np.random.default_rng(seed)
    X, y, gid, ply = [], [], [], []
    for g in range(n_games):
        rows, winner = play_game(seed * 1_000_003 + g, rng, RAND_PLIES, EPS, evals, True)
        for x, mover, p in rows:
            X.append(x)
            y.append(0.5 if winner == 0 else (1.0 if winner == mover else 0.0))
            gid.append(g)
            ply.append(p)
        if (g + 1) % 10 == 0:
            print(f"    {g + 1}/{n_games} games")
    gid = np.array(gid)
    return dict(X=np.array(X, float), y=np.array(y), gid=gid, ply=np.array(ply),
                val=gid >= int(n_games * 0.8))


def save_round(rnd, data, w_gen):
    np.savez(f"iter_round{rnd}.npz", X=data["X"], y=data["y"], gid=data["gid"],
             ply=data["ply"], w_generating=w_gen)


def load_round(path):
    d = np.load(path)
    gid = d["gid"]
    n_games = int(gid.max()) + 1
    return dict(X=d["X"], y=d["y"], gid=gid, ply=d["ply"], val=gid >= int(n_games * 0.8))


def play_match(w_a, w_b, n_games, seed):
    fa, fb = make_eval(w_a * K), make_eval(w_b * K)
    rng = np.random.default_rng(seed)
    score = 0.0
    for g in range(n_games):
        a_seat = 1 if g % 2 == 0 else 2
        evals = {a_seat: fa, 3 - a_seat: fb}
        _, winner = play_game(seed * 1_000_003 + g // 2, rng, 0, 0.0, evals, False)
        score += 0.5 if winner == 0 else (1.0 if winner == a_seat else 0.0)
    return score / n_games


def group_by_state(X, y):
    uniq, inv, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    return uniq, np.bincount(inv, weights=y) / counts


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def cross_entropy(p, y):
    e = 1e-12
    return float(-np.mean(y * np.log(p + e) + (1 - y) * np.log(1 - p + e)))


def accuracy(score, y):
    m = y != 0.5
    s, t = score[m], y[m]
    return float(np.mean(np.where(s == 0, 0.5, (s > 0) == (t > 0.5))))


def fit(X, r, w_anchor, l2):
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0
    Xs = X / scale
    wa = w_anchor * scale
    ws = wa.copy()
    for _ in range(EPOCHS):
        p = sigmoid(Xs @ ws)
        grad = Xs.T @ (p - r) / len(r) + l2 * (ws - wa)
        grad[~FREE] = 0.0
        ws = ws - LR * grad
    return ws / scale


def train(pool, w_anchor, refs):
    X = np.concatenate([d["X"] for d in pool])
    y = np.concatenate([d["y"] for d in pool])
    val = np.concatenate([d["val"] for d in pool])
    Xu, r = group_by_state(X[~val], y[~val])
    Xv, yv = X[val], y[val]
    print(f"  training on {len(pool)} round(s): {(~val).sum()} positions -> {len(r)} distinct states; "
          f"{val.sum()} held-out positions")
    ce = lambda wt: cross_entropy(sigmoid(Xv @ wt), yv)
    print("  held-out CE: all-0.5 %.4f | " % np.log(2) +
          " | ".join(f"{name} {ce(wt):.4f} (acc {accuracy(Xv @ wt, yv):.3f})" for name, wt in refs.items()))
    print(f"  {'l2':>8s}{'train CE':>10s}{'held-out CE':>13s}{'held-out acc':>14s}")
    best = None
    for l2 in L2_GRID:
        wt = fit(Xu, r, w_anchor, l2)
        va = ce(wt)
        print(f"  {l2:8g}{cross_entropy(sigmoid(Xu @ wt), r):10.4f}{va:13.4f}{accuracy(Xv @ wt, yv):14.3f}")
        if best is None or va < best[0]:
            best = (va, l2, wt)
    print(f"  best l2 = {best[1]:g}   (picked on the same held-out games, so slightly optimistic)")
    return best[2]


def show_weights(w_new, w_prev):
    print(f"  {'feature':26s}{'Ling':>10s}{'previous':>10s}{'new':>10s}   (search units = logit x K)")
    for name, free, a, b, c in zip(FEATURE_NAMES, FREE, W_INIT, w_prev * K, w_new * K):
        print(f"  {name:26s}{a:10.1f}{b:10.1f}{c:10.1f}" + ("" if free else "   (fixed)"))
    v = [round(float(x), 1) for x in w_new * K]
    print("  Paste into evaluation.py (same constant names; the two hard-coded 1s stay as they are):")
    print(f"    TOP_PIECE_VALUES = {tuple(v[0:3])}")
    print(f"    BURIED_PIECE_VALUES = {tuple(v[3:6])}")
    print(f"    RESERVE_PIECE_VALUES = {tuple(v[6:9])}")
    print(f"    EVAL_HEAT_BASE = {v[9]}")
    print(f"    OPEN_LINE_SCORES = {{1: {v[11]}, 2: {v[12]}, 3: {v[13]}}}")
    print(f"    LINE_OPEN_SIZE_WEIGHT = {v[14]}")
    print(f"    LINE_BLOCKED_THREAT_BASE = {v[15]}")
    print(f"    LINE_BLOCKED_THREAT_SIZE_WEIGHT = {v[16]}")
    print(f"    LINE_BLOCKED_SETUP_BASE = {v[17]}")
    print(f"    LINE_CAPPED_WEIGHT = {v[19]}")
    print(f"    LINE_CONTESTED_WEIGHT = {v[20]}")
    print(f"    EVAL_DOUBLE_THREAT_BONUS = {v[21]}")
    print(f"    EVAL_MULTI_THREAT_PENALTY = {-v[22]}      # stored as a positive penalty")


def anchor_for(kind, w_gen):
    a = {"ling": W0, "prev": w_gen, "zero": np.zeros_like(W0)}[kind].copy()
    a[~FREE] = W0[~FREE]
    return a


def match_line(label, w_new, w_ref, seed):
    s = play_match(w_new, w_ref, MATCH_GAMES, seed)
    se = (0.25 / MATCH_GAMES) ** 0.5
    print(f"  match vs {label}: new weights score {s:.3f} over {MATCH_GAMES} games  (+-{se:.3f} std. error)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=100)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--anchor", choices=["ling", "prev", "zero"], default="prev")
    ap.add_argument("--load", nargs="+")
    a = ap.parse_args()
    constants.STEP_TIME_LIMIT = TIME_LIMIT

    pool = []
    if a.load:
        for path in a.load:
            pool.append(load_round(path))
            print(f"loaded {path}: {len(pool[-1]['y'])} positions")
    else:
        print(f"== round 0: {a.games} games, both seats use Ling's constants")
        pool.append(collect(a.games, W0, SEED))
        save_round(0, pool[-1], W0)

    w_gen = W0
    for step in range(a.rounds + 1):
        if step > 0:
            print(f"\n== round {step}: {a.games} games, both seats use the weights trained last step")
            pool.append(collect(a.games, w_gen, SEED + step))
            save_round(step, pool[-1], w_gen)
        print(f"\n-- training step {step + 1} (anchor = {a.anchor})")
        refs = {"Ling": W0}
        if step > 0:
            refs["generating weights"] = w_gen
        w_new = train(pool, anchor_for(a.anchor, w_gen), refs)
        match_line("Ling's constants", w_new, W0, SEED + 100 + step)
        if step > 0:
            match_line("the weights that generated the data", w_new, w_gen, SEED + 200 + step)
        show_weights(w_new, w_gen)
        w_gen = w_new