#!/usr/bin/env python3
"""
Run feature ablation experiments for ApproximateQAgent SimpleExtractor.

Usage example:
  python run_ablation.py --train 500 --test 100 --layout mediumClassic --ghosts 4
"""
import argparse
import os
import re
import subprocess
import time


FEATURES = [
    "closest-food",
    "eats-food",
    "#-of-ghosts-1-step-away",
    "dangerous-ghost-nearness",
    "#-of-scared-ghosts-1-step-away",
    "eats-scared-ghost",
    "closest-scared-ghost",
    "scared-ghost-catchable-margin",
    "capsule-distance-under-danger",
    "has-capsule-path-under-danger",
]


def run_eval(disabled_features, train_eps, test_eps, layout, ghosts, tag):
    env = os.environ.copy()
    env["PACMAN_DISABLE_FEATURES"] = ",".join(disabled_features)
    weights = f"ablation_{tag}.json"

    total = train_eps + test_eps
    cmd = [
        "python",
        "pacman.py",
        "-p",
        "ApproximateQAgent",
        "-a",
        f"extractor=SimpleExtractor,weightsFile={weights}",
        "-l",
        layout,
        "-k",
        str(ghosts),
        "-x",
        str(train_eps),
        "-n",
        str(total),
        "-q",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, env=env)
    elapsed = time.time() - t0
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")

    m_score = re.search(r"Average Score:\s*([-\d.]+)", out)
    m_win = re.search(r"Win Rate:\s*(\d+)/(\d+)\s*\(([\d.]+)\)", out)
    return {
        "tag": tag,
        "disabled": ",".join(disabled_features) if disabled_features else "none",
        "returncode": proc.returncode,
        "elapsed_sec": round(elapsed, 2),
        "avg_score": float(m_score.group(1)) if m_score else None,
        "wins": int(m_win.group(1)) if m_win else None,
        "eval_games": int(m_win.group(2)) if m_win else None,
        "win_rate": float(m_win.group(3)) if m_win else None,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--train", type=int, default=500)
    parser.add_argument("--test", type=int, default=100)
    parser.add_argument("--layout", type=str, default="mediumClassic")
    parser.add_argument("--ghosts", type=int, default=4)
    args = parser.parse_args()

    rows = []
    rows.append(run_eval([], args.train, args.test, args.layout, args.ghosts, "all_features"))
    for feat in FEATURES:
        rows.append(
            run_eval([feat], args.train, args.test, args.layout, args.ghosts, f"drop_{feat}")
        )

    print("tag,disabled,avg_score,win_rate,wins,eval_games,elapsed_sec,returncode")
    for r in rows:
        print(
            f"{r['tag']},{r['disabled']},{r['avg_score']},{r['win_rate']},"
            f"{r['wins']},{r['eval_games']},{r['elapsed_sec']},{r['returncode']}"
        )


if __name__ == "__main__":
    main()

