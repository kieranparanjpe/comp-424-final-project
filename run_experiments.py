"""Controlled round-robin experiment runner.

Examples:
  python run_experiments.py                                 # all matchups, 6 games/matchup in parallel
  python run_experiments.py --only ab_fast_eval2            # only matchups involving one agent
  python run_experiments.py --agents random greedy          # subset of agents
  python run_experiments.py --summary-only                  # print analysis from existing JSONL
"""
from __future__ import annotations

import argparse
import contextlib
import io
import itertools
import json
import os
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor

import constants
from helpers import get_valid_moves
from runners import InProcessRunner
from world import World

# Full 3x3 (center/edge/corner) x (S/M/L) grid
SEEDS = [12, 19, 5, 2, 0, 4, 3, 7, 10]

AGENTS: dict[str, dict] = {
    "random":        {"spec": "random_agent",        "kwargs": {}},
    "greedy":        {"spec": "greedy_agent",        "kwargs": {}},
    "mcts_d4_eval2": {"spec": "agents/mcts.py",      "kwargs": {"depth_limit": 4,    "eval_fn": 0, "c": 0.4, "select_by": "value"}},
    "mcts_d4_eval1": {"spec": "agents/mcts.py",      "kwargs": {"depth_limit": 4,    "eval_fn": 1, "c": 0.4, "select_by": "value"}},
    "mcts_d8_eval2": {"spec": "agents/mcts.py",      "kwargs": {"depth_limit": 8,    "eval_fn": 0, "c": 0.4, "select_by": "value"}},
    "mcts_d8_eval1": {"spec": "agents/mcts.py",      "kwargs": {"depth_limit": 8,    "eval_fn": 1, "c": 0.4, "select_by": "value"}},
    "mcts_inf":      {"spec": "agents/mcts.py",      "kwargs": {"depth_limit": None, "eval_fn": 0, "c": 0.4, "select_by": "value"}},
    "ab_fast_eval2":      {"spec": "agents/alpha_beta.py","kwargs": {"custH": True,  "evalF": 0}},
    "ab_fast_learned":    {"spec": "agents/alpha_beta.py","kwargs": {"custH": True,  "evalF": 2}},
    "ab_orig_eval2":      {"spec": "agents/alpha_beta.py","kwargs": {"custH": False, "evalF": 0}},
    "ab_orig_eval1":      {"spec": "agents/alpha_beta.py","kwargs": {"custH": False, "evalF": 1}},
    "ab_fast_eval2_rand": {"spec": "agents/alpha_beta.py","kwargs": {"custH": True,  "evalF": 0, "random_order": True}},
    "ab_orig_eval2_rand": {"spec": "agents/alpha_beta.py","kwargs": {"custH": False, "evalF": 0, "random_order": True}},
    "ab_orig_eval1_rand": {"spec": "agents/alpha_beta.py","kwargs": {"custH": False, "evalF": 1, "random_order": True}},
}

SIZE_LABEL = {0: "S", 1: "M", 2: "L"}
CORNERS = {(0, 0), (0, 3), (3, 0), (3, 3)}
CENTERS = {(1, 1), (1, 2), (2, 1), (2, 2)}


def obstacle_type(obs) -> str:
    pos = tuple(obs)
    if pos in CORNERS:
        return "corner"
    if pos in CENTERS:
        return "center"
    return "edge"


def game_phase(ply: int) -> str:
    if ply < 8:
        return "opening"
    if ply < 20:
        return "midgame"
    return "endgame"


class LoggingRunner(InProcessRunner):
    def __init__(self, agent_spec: str, agent_kwargs: dict | None = None, verbose: bool = False):
        super().__init__(agent_spec, agent_kwargs=agent_kwargs)
        self.verbose = verbose
        self.step_logs: list[dict] = []

    def start(self, seat: int, rules: dict) -> None:
        if self.verbose:
            super().start(seat, rules)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                super().start(seat, rules)

    def step(self, snapshot, player, opponent, hard_limit):
        board, reserves = snapshot
        legal_moves = len(get_valid_moves(board, reserves, player))
        reserves_left = reserves[player].astype(int).tolist()
        if self.verbose:
            result = super().step(snapshot, player, opponent, hard_limit)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                result = super().step(snapshot, player, opponent, hard_limit)
        agent_stats = dict(getattr(self.agent, "last_stats", {}) or {})
        self.step_logs.append({"legal_moves": legal_moves, "reserves_left": reserves_left, **agent_stats})
        return result


def _run_game(job: tuple[str, str, int, dict, dict, bool]) -> dict:
    p1_id, p2_id, seed, p1_cfg, p2_cfg, verbose = job
    for var in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        os.environ.setdefault(var, "1")
    constants.configure_rules(allow_moves=constants.ALLOW_MOVES, win_length=constants.WIN_LENGTH)
    import agents  # noqa: F401

    r1 = LoggingRunner(p1_cfg["spec"], p1_cfg["kwargs"], verbose=verbose)
    r2 = LoggingRunner(p2_cfg["spec"], p2_cfg["kwargs"], verbose=verbose)
    record = World(seed, r1, r2).play()

    data = record.to_dict()
    idx = {1: 0, 2: 0}
    logs = {1: r1.step_logs, 2: r2.step_logs}
    for m in data["moves"]:
        if m.get("pass"):
            continue
        p = m["player"]
        if idx[p] < len(logs[p]):
            m["stats"] = logs[p][idx[p]]
            idx[p] += 1

    data["p1_id"] = p1_id
    data["p2_id"] = p2_id
    data["p1_kwargs"] = p1_cfg["kwargs"]
    data["p2_kwargs"] = p2_cfg["kwargs"]
    data["obstacle_type"] = obstacle_type(record.obstacle)
    return data


def load_records(path: str) -> list[dict]:
    if not os.path.isfile(path):
        return []
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def print_summary(records: list[dict]) -> None:
    if not records:
        print("No records found.")
        return

    stats = defaultdict(lambda: {
        "W": 0, "D": 0, "L": 0, "p1_pts": 0.0, "p1_g": 0, "p2_pts": 0.0, "p2_g": 0,
        "times": [], "strikes": 0, "forfeits": 0, "depths": [], "nodes": [],
        "pruned_ratio": [], "first_cut_rate": [], "tt_hit_rate": [],
        "sims": [], "max_td": [], "mean_td": [], "visit_share": [],
    })
    h2h = defaultdict(lambda: [0.0, 0])
    by_obs = defaultdict(lambda: {"g": 0, "p1_w": 0, "d": 0, "plies": [], "legal": []})
    by_rem = defaultdict(lambda: {"g": 0, "p1_w": 0, "d": 0, "plies": [], "legal": []})
    by_phase = defaultdict(lambda: {"legal": [], "ab_depth": [], "ab_nodes": [], "mcts_sims": []})

    for rec in records:
        p1, p2, w = rec["p1_id"], rec["p2_id"], rec["winner"]
        s1 = 1.0 if w == 1 else (0.5 if w == 0 else 0.0)
        s2 = 1.0 - s1
        h2h[(p1, p2)][0] += s1
        h2h[(p1, p2)][1] += 1
        h2h[(p2, p1)][0] += s2
        h2h[(p2, p1)][1] += 1

        for seat, aid, sc in ((1, p1, s1), (2, p2, s2)):
            t = stats[aid]
            if sc == 1.0:
                t["W"] += 1
            elif sc == 0.5:
                t["D"] += 1
            else:
                t["L"] += 1
                if rec["reason"] in ("hard_timeout", "crash", "too_many_strikes", "init_failed", "init_timeout"):
                    t["forfeits"] += 1
            if seat == 1:
                t["p1_pts"] += sc; t["p1_g"] += 1
            else:
                t["p2_pts"] += sc; t["p2_g"] += 1
            t["strikes"] += rec["strikes"].get(str(seat), 0)

        obs_t = rec.get("obstacle_type") or obstacle_type(rec["obstacle"])
        rem_l = SIZE_LABEL.get(rec["removed_size"], str(rec["removed_size"]))
        for bucket in (by_obs[obs_t], by_rem[rem_l]):
            bucket["g"] += 1
            bucket["p1_w"] += int(w == 1)
            bucket["d"] += int(w == 0)
            bucket["plies"].append(rec["plies"])

        for m in rec["moves"]:
            if m.get("pass"):
                continue
            seat = m["player"]
            aid = p1 if seat == 1 else p2
            t = stats[aid]
            t["times"].append(m["agent_time"])
            st = m.get("stats") or {}
            ph = game_phase(m["ply"])
            if "legal_moves" in st:
                by_obs[obs_t]["legal"].append(st["legal_moves"])
                by_rem[rem_l]["legal"].append(st["legal_moves"])
                by_phase[ph]["legal"].append(st["legal_moves"])
            if "depth" in st:
                t["depths"].append(st["depth"])
                t["nodes"].append(st["nodes"])
                by_phase[ph]["ab_depth"].append(st["depth"])
                by_phase[ph]["ab_nodes"].append(st["nodes"])
                if st.get("moves_generated"):
                    t["pruned_ratio"].append(st["moves_pruned"] / st["moves_generated"])
                if st.get("beta_cutoffs"):
                    t["first_cut_rate"].append(st["first_move_cutoffs"] / st["beta_cutoffs"])
                if st.get("tt_lookups"):
                    t["tt_hit_rate"].append(st["tt_hits"] / st["tt_lookups"])
            if "simulations" in st:
                t["sims"].append(st["simulations"])
                by_phase[ph]["mcts_sims"].append(st["simulations"])
                if "max_tree_depth" in st:
                    t["max_td"].append(st["max_tree_depth"])
                    t["mean_td"].append(st["mean_tree_depth"])
                    t["visit_share"].append(st["best_move_visit_share"])

    def avg(xs):
        return sum(xs) / len(xs) if xs else 0.0

    ordered = sorted(
        stats.keys(),
        key=lambda a: (stats[a]["W"] + 0.5 * stats[a]["D"]) / max(1, stats[a]["W"] + stats[a]["D"] + stats[a]["L"]),
        reverse=True,
    )

    print(f"\n=== Overall Standings ({len(records)} games) ===")
    header = (
        f"{'Agent':<16} {'G':>3} {'W':>3} {'D':>3} {'L':>3} {'Score%':>7} "
        f"{'P1%':>6} {'P2%':>6} {'MeanT':>6} {'MaxT':>6} {'Strk':>4}  Search Metrics"
    )
    print(header)
    print("-" * len(header))
    for aid in ordered:
        t = stats[aid]
        g = t["W"] + t["D"] + t["L"]
        pct = 100.0 * (t["W"] + 0.5 * t["D"]) / max(1, g)
        p1p = 100.0 * t["p1_pts"] / max(1, t["p1_g"])
        p2p = 100.0 * t["p2_pts"] / max(1, t["p2_g"])
        extra = ""
        if t["depths"]:
            extra = (
                f"d={avg(t['depths']):.1f} nodes={avg(t['nodes']):.0f} "
                f"prune={100*avg(t['pruned_ratio']):.0f}% 1stCut={100*avg(t['first_cut_rate']):.0f}% "
                f"tt={100*avg(t['tt_hit_rate']):.0f}%"
            )
        elif t["sims"]:
            extra = (
                f"sims={avg(t['sims']):.0f} maxD={avg(t['max_td']):.1f} "
                f"meanD={avg(t['mean_td']):.1f} topShare={100*avg(t['visit_share']):.0f}%"
            )
        print(
            f"{aid:<16} {g:3d} {t['W']:3d} {t['D']:3d} {t['L']:3d} {pct:6.1f}% "
            f"{p1p:5.1f}% {p2p:5.1f}% {avg(t['times']):5.2f}s {max(t['times'] or [0]):5.2f}s "
            f"{t['strikes']:4d}  {extra}"
        )

    print("\n=== Head-to-Head Score% (row vs col) ===")
    col_w = 7
    print(f"{'':<16}" + "".join(f"{a[:col_w-1]:>{col_w}}" for a in ordered))
    for r in ordered:
        cells = []
        for c in ordered:
            if r == c:
                cells.append(f"{'-':>{col_w}}")
            else:
                pts, g = h2h[(r, c)]
                cells.append(f"{100*pts/g:6.0f}%" if g else f"{'':>{col_w}}")
        print(f"{r:<16}" + "".join(cells))

    print("\n=== By Obstacle / Removed Size ===")
    for label, group in (("Obstacle", by_obs), ("Removed", by_rem)):
        for k in sorted(group):
            b = group[k]
            print(
                f"  {label} {k:<6}: games={b['g']:3d}  P1_win={100*b['p1_w']/b['g']:5.1f}%  "
                f"draw={100*b['d']/b['g']:5.1f}%  avg_plies={avg(b['plies']):4.1f}  "
                f"avg_legal={avg(b['legal']):4.1f}"
            )

    print("\n=== By Game Phase ===")
    for ph in ("opening", "midgame", "endgame"):
        b = by_phase[ph]
        print(
            f"  {ph:<8}: avg_legal={avg(b['legal']):4.1f}  "
            f"AB(d={avg(b['ab_depth']):.2f}, nodes={avg(b['ab_nodes']):.0f})  "
            f"MCTS(sims={avg(b['mcts_sims']):.0f})"
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Run controlled round-robin experiments")
    parser.add_argument("--out", type=str, default="results/experiments.jsonl")
    parser.add_argument("--only", action="append", default=None, help="only run matchups involving this agent ID (repeatable)")
    parser.add_argument("--agents", nargs="+", default=None, help="subset of agent IDs from AGENTS")
    parser.add_argument("--seeds", nargs="+", type=int, default=None, help="override SEEDS")
    parser.add_argument("--workers", type=int, default=None, help="parallel workers per matchup (default: 2 * len(seeds))")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--summary-only", action="store_true", default=False)
    parser.add_argument("--verbose", action="store_true", default=False)
    args = parser.parse_args(argv)

    if args.summary_only:
        print_summary(load_records(args.out))
        return

    roster = args.agents or list(AGENTS.keys())
    unknown = [a for a in roster if a not in AGENTS]
    if unknown:
        parser.error(f"unknown agent(s): {unknown}; available: {list(AGENTS.keys())}")
    if args.only:
        unknown_only = [a for a in args.only if a not in AGENTS]
        if unknown_only:
            parser.error(f"unknown --only agent(s): {unknown_only}; available: {list(AGENTS.keys())}")

    seeds = args.seeds if args.seeds is not None else list(SEEDS)
    workers = args.workers if args.workers is not None else max(1, 2 * len(seeds))

    matchups = list(itertools.combinations(roster, 2))
    if args.only:
        only_set = set(args.only)
        matchups = [(a, b) for a, b in matchups if a in only_set or b in only_set]

    existing_records = load_records(args.out) if args.skip_existing else []
    done_keys = {(r["p1_id"], r["p2_id"], r["seed"]) for r in existing_records}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    mode = "a" if args.skip_existing else "w"

    total_games = len(matchups) * len(seeds) * 2
    print(f"Matchups: {len(matchups)}  Seeds: {seeds}  Games: {total_games}  Workers/matchup: {workers}  Out: {args.out}")

    t_all = time.perf_counter()
    with open(args.out, mode, encoding="utf-8") as out_f:
        for i, (a, b) in enumerate(matchups, 1):
            jobs = []
            for seed in seeds:
                for p1_id, p2_id in ((a, b), (b, a)):
                    if (p1_id, p2_id, seed) not in done_keys:
                        jobs.append((p1_id, p2_id, seed, AGENTS[p1_id], AGENTS[p2_id], args.verbose))

            if not jobs:
                print(f"[{i:2d}/{len(matchups)}] {a} vs {b} : skipped (already in {args.out})")
                continue

            t0 = time.perf_counter()
            if workers == 1 or len(jobs) == 1:
                results = [_run_game(j) for j in jobs]
            else:
                with ProcessPoolExecutor(max_workers=min(workers, len(jobs))) as pool:
                    results = list(pool.map(_run_game, jobs))

            a_pts = b_pts = draws = 0.0
            for rec in results:
                out_f.write(json.dumps(rec) + "\n")
                done_keys.add((rec["p1_id"], rec["p2_id"], rec["seed"]))
                w = rec["winner"]
                if w == 0:
                    a_pts += 0.5; b_pts += 0.5; draws += 1
                elif (w == 1 and rec["p1_id"] == a) or (w == 2 and rec["p2_id"] == a):
                    a_pts += 1.0
                else:
                    b_pts += 1.0
            out_f.flush()
            dt = time.perf_counter() - t0
            print(f"[{i:2d}/{len(matchups)}] {a:<14} vs {b:<14} : {a_pts:3.1f} - {b_pts:3.1f} (D={int(draws)})  {dt:5.1f}s")

    print(f"\nCompleted in {time.perf_counter() - t_all:.1f}s")
    print_summary(load_records(args.out))


if __name__ == "__main__":
    main()
