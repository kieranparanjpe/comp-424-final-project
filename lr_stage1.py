"""STAGE 1 - the smallest possible logistic-regression evaluation.  DEV ONLY (never submitted).

Put this next to simulator.py and run:
    python lr_stage1.py --games 1000

What it does, in order:
  1. play games with a deliberately simple policy and record, before every move,
     a feature vector x and who is moving
  2. label every recorded position with the final result from the mover's view
     (1 = mover won, 0.5 = draw, 0 = mover lost)
  3. fit  P(mover wins) = sigmoid(w . x)  by gradient descent on cross-entropy
  4. print the learned weights and compare against the hand-made 2.3.1 formula

Features (3 of them), each a DIFFERENCE  (mover) - (opponent):
  lines_2_of_4   winning lines with no enemy piece/obstacle holding exactly 2 of my pieces
  lines_3_of_4   same, with exactly 3
  visible_size   sum of (size+1) over my visible top pieces
No bias term: a position and its mirror image (other player to move) then get
exactly opposite logits, which is what negamax needs.
"""

import argparse

import numpy as np

import constants
from helpers import (LINES, check_endgame, check_winner, copy_state,
                     execute_move, get_valid_moves, new_game, random_move, top_view)

W = int(constants.WIN_LENGTH)
FEATURE_NAMES = [f"lines_{k}_of_{W}" for k in range(2, W)] + ["visible_size"]


# ---------------------------------------------------------------- features
def side_features(owners, sizes, player):
    """Features of ONE side, computed from the top_view arrays."""
    opp = 3 - player
    line_counts = [0] * (W - 2)                 # index k-2  <->  k of my pieces
    for line in LINES[W]:
        mine, dead = 0, False
        for r, c in line:
            o = owners[r, c]
            if o == opp or o == 3:              # enemy piece or obstacle: line is out
                dead = True
                break
            if o == player:
                mine += 1
        if not dead and 2 <= mine < W:
            line_counts[mine - 2] += 1
    visible = int(((owners == player) * (sizes + 1)).sum())
    return line_counts + [visible]


def features(board, mover):
    owners, sizes = top_view(board)
    me = side_features(owners, sizes, mover)
    them = side_features(owners, sizes, 3 - mover)
    return np.array(me, float) - np.array(them, float)


# ---------------------------------------------------------------- data
def pick_move(policy, board, reserves, player, rng):
    if policy == "win1":                        # take an immediate win if one exists
        for mv in get_valid_moves(board, reserves, player):
            b, r = copy_state(board, reserves)
            execute_move(b, r, player, mv)
            if check_winner(b, player) == player:
                return mv
    return random_move(board, reserves, player, rng)


def play_game(seed, policy, rng):
    board, reserves, _, _ = new_game(seed)
    player, ply, rows = 1, 0, []
    while True:
        over, winner, _ = check_endgame(board, reserves, player, ply)
        if over:
            break
        rows.append((features(board, player), player, ply))
        execute_move(board, reserves, player, pick_move(policy, board, reserves, player, rng))
        player, ply = 3 - player, ply + 1
    return rows, winner


def make_dataset(n_games, policy, seed):
    rng = np.random.default_rng(seed)
    X, y, gid, ply = [], [], [], []
    for g in range(n_games):
        rows, winner = play_game(seed * 1_000_003 + g, policy, rng)
        for x, mover, p in rows:
            X.append(x)
            y.append(0.5 if winner == 0 else (1.0 if winner == mover else 0.0))
            gid.append(g)
            ply.append(p)
    return np.array(X), np.array(y), np.array(gid), np.array(ply)


# ---------------------------------------------------------------- model
def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))


def cross_entropy(p, y):
    e = 1e-12
    return float(-np.mean(y * np.log(p + e) + (1 - y) * np.log(1 - p + e)))


def fit(X, y, lr=0.5, epochs=800, log_every=100):
    """Plain full-batch gradient descent.  Returns weights for the ORIGINAL feature units."""
    scale = X.std(axis=0)
    scale[scale == 0] = 1.0                     # divide by std only: no centering (keeps antisymmetry)
    Xs = X / scale
    w = np.zeros(X.shape[1])
    for epoch in range(epochs + 1):
        p = sigmoid(Xs @ w)
        if epoch % log_every == 0:
            print(f"  epoch {epoch:4d}   train loss {cross_entropy(p, y):.4f}")
        w -= lr * (Xs.T @ (p - y) / len(y))     # note the MINUS: we walk downhill
    return w / scale


def handmade_score(X):
    """Section 2.3.1 idea: weight a line holding k of my pieces by (k-1). Same sign as its formula."""
    weights = np.array(list(range(1, W - 1)) + [0.0])      # [1, 2, 0] for W=4: ignores material
    return X @ weights


def accuracy(score, y):
    """Fraction of decided positions where sign(score) predicts the winner (ties count half)."""
    m = y != 0.5
    s, t = score[m], y[m]
    return float(np.mean(np.where(s == 0, 0.5, (s > 0) == (t > 0.5))))


# ---------------------------------------------------------------- main
if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", type=int, default=1000)
    ap.add_argument("--policy", choices=["random", "win1"], default="win1")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    print(f"playing {a.games} games (policy={a.policy}) ...")
    X, y, gid, ply = make_dataset(a.games, a.policy, a.seed)
    print(f"{len(y)} positions, {a.games} games; "
          f"mover wins {np.mean(y == 1):.1%}, draws {np.mean(y == 0.5):.1%}")

    val = gid >= int(a.games * 0.8)             # split by GAME so no game leaks across the split
    w = fit(X[~val], y[~val])

    p_val = sigmoid(X[val] @ w)
    print("\nlearned weights (original units):")
    for name, wi in zip(FEATURE_NAMES, w):
        print(f"  {name:14s} {wi:+.4f}")
    print(f"\nheld-out cross-entropy : {cross_entropy(p_val, y[val]):.4f}   (always saying 0.5 gives {np.log(2):.4f})")
    print(f"held-out accuracy      : LR {accuracy(X[val] @ w, y[val]):.3f}   hand-made {accuracy(handmade_score(X[val]), y[val]):.3f}")

    print("\naccuracy by game phase (LR):")
    pv, yv, sv = ply[val], y[val], X[val] @ w
    for lo, hi in ((0, 10), (10, 25), (25, 1000)):
        m = (pv >= lo) & (pv < hi)
        if m.any():
            print(f"  plies {lo:3d}-{min(hi, 99):3d}: {accuracy(sv[m], yv[m]):.3f}   ({m.sum()} positions)")