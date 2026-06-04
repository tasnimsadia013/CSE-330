#!/usr/bin/env python3
"""
Train + test ApproximateQAgent per layout and project folder.
Reports: win rate, avg score (test phase), avg wall time per test game.
"""
from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
VENV_PY = ROOT / ".venv" / "bin" / "python"


def parse_pacman_summary(text: str) -> tuple[float | None, float | None, int | None, int | None]:
    """Returns (avg_score, win_rate_fraction, wins, eval_games)."""
    m_avg = re.search(r"Average Score:\s*([-\d.]+)", text)
    m_win = re.search(r"Win Rate:\s*(\d+)/(\d+)\s*\(([\d.]+)\)", text)
    avg = float(m_avg.group(1)) if m_avg else None
    if m_win:
        return avg, float(m_win.group(3)), int(m_win.group(1)), int(m_win.group(2))
    return avg, None, None, None


def run_phase(
    cwd: Path,
    weight_file: str,
    layout: str,
    ghosts: int,
    train_eps: int,
    test_eps: int,
    train_only: bool,
) -> tuple[str, float]:
    """
    Returns (captured_output, elapsed_seconds).
    If train_only: -x train -n train
    Else: -x 0 -n test
    """
    if train_only:
        args = [
            str(VENV_PY),
            "pacman.py",
            "-p",
            "ApproximateQAgent",
            "-a",
            f"extractor=SimpleExtractor,weightsFile={weight_file}",
            "-l",
            layout,
            "-k",
            str(ghosts),
            "-x",
            str(train_eps),
            "-n",
            str(train_eps),
            "-q",
        ]
    else:
        args = [
            str(VENV_PY),
            "pacman.py",
            "-p",
            "ApproximateQAgent",
            "-a",
            f"extractor=SimpleExtractor,weightsFile={weight_file}",
            "-l",
            layout,
            "-k",
            str(ghosts),
            "-x",
            "0",
            "-n",
            str(test_eps),
            "-q",
        ]
    t0 = time.perf_counter()
    proc = subprocess.run(
        args,
        cwd=str(cwd),
        capture_output=True,
        text=True,
    )
    elapsed = time.perf_counter() - t0
    out = (proc.stdout or "") + "\n" + (proc.stderr or "")
    if proc.returncode != 0:
        print(f"ERROR {cwd.name} {layout} rc={proc.returncode}\n{out[-2000:]}", file=sys.stderr)
    return out, elapsed


def slug(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", s).strip("_")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", type=int, default=500)
    ap.add_argument("--test", type=int, default=100)
    ap.add_argument("--ghosts", type=int, default=4)
    ap.add_argument(
        "--layouts",
        nargs="+",
        default=["smallClassic", "trickyClassic"],
    )
    ap.add_argument(
        "--projects",
        nargs="+",
        default=["Pacman", "Pacman-Ghost-Aware", "Pacman-Rework"],
    )
    ap.add_argument("--out-csv", type=str, default=str(ROOT / "benchmark_results.csv"))
    args = ap.parse_args()

    if not VENV_PY.is_file():
        print(f"Missing venv python: {VENV_PY}", file=sys.stderr)
        sys.exit(1)

    rows: list[dict] = []

    for proj in args.projects:
        cwd = ROOT / proj
        if not (cwd / "pacman.py").is_file():
            print(f"Skip missing project: {cwd}", file=sys.stderr)
            continue
        for layout in args.layouts:
            wf = f"bench_{slug(proj)}_{slug(layout)}.json"
            print(f"\n=== {proj} | {layout} | weights={wf} ===", flush=True)
            _, train_t = run_phase(cwd, wf, layout, args.ghosts, args.train, args.test, True)
            out, test_t = run_phase(cwd, wf, layout, args.ghosts, args.train, args.test, False)
            avg, wr_frac, wins, neval = parse_pacman_summary(out)
            avg_time = (test_t / args.test) if args.test > 0 else None
            wr_pct = (wr_frac * 100.0) if wr_frac is not None else None
            rows.append(
                {
                    "Layout Name": layout,
                    "Approach": proj,
                    "Win Rate (%)": round(wr_pct, 2) if wr_pct is not None else "",
                    "Avg. Completion Time (s)": round(avg_time, 4) if avg_time is not None else "",
                    "Avg. Score": round(avg, 3) if avg is not None else "",
                    "_train_s": round(train_t, 2),
                    "_test_s": round(test_t, 2),
                }
            )
            print(
                f"  train {train_t:.1f}s | test {test_t:.1f}s | "
                f"avgScore={avg} | winRate={wr_frac} | avgTime/game={avg_time}",
                flush=True,
            )

    # Write CSV (drop internal columns)
    out_path = Path(args.out_csv)
    fieldnames = [
        "Layout Name",
        "Approach",
        "Win Rate (%)",
        "Avg. Completion Time (s)",
        "Avg. Score",
    ]
    with out_path.open("w", encoding="utf-8", newline="") as f:
        import csv

        w = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in fieldnames})

    print(f"\nWrote {out_path} ({len(rows)} rows).")


if __name__ == "__main__":
    main()
