"""Compare the training logs of the three agents.

Usage (from the repository root):

    python -m pisnv.train.compare

Reads experiments/logs/{internal,image,dqn}.csv, prints a summary table and
writes experiments/plots/comparison.png (mean score per episode, moving
average).
"""

import csv
import os

from pisnv.train.plots import plot_comparison

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOGS_DIR = os.path.join(ROOT, "experiments", "logs")
PLOTS_DIR = os.path.join(ROOT, "experiments", "plots")

AGENTS = ("internal", "image", "dqn")
LABELS = {
    "internal": "Q-table (internal state)",
    "image": "Q-table (image state)",
    "dqn": "DQN (image frames)",
}


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _read(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def summarize(rows):
    scores = [float(r["score"]) for r in rows]
    steps = [int(r["steps"]) for r in rows]
    returns = [float(r["return"]) for r in rows]
    tail = max(1, min(50, len(scores) // 10 or 1))
    return {
        "episodes": len(rows),
        "score_first": _mean(scores[:tail]),
        "score_last": _mean(scores[-tail:]),
        "score_best": max(scores) if scores else 0.0,
        "steps_mean": _mean(steps),
        "return_last": _mean(returns[-tail:]),
        "table_size": rows[-1].get("table_size", "") if rows else "",
    }


def main():
    logs = {}
    for name in AGENTS:
        path = os.path.join(LOGS_DIR, f"{name}.csv")
        if os.path.exists(path):
            logs[name] = path

    if not logs:
        print("No logs found in", LOGS_DIR)
        return

    print(f"{'agent':28} {'eps':>6} {'score_first':>12} {'score_last':>11} "
          f"{'best':>8} {'steps/ep':>9} {'return_last':>12} {'Q-table':>8}")
    for name, path in logs.items():
        stats = summarize(_read(path))
        print(f"{LABELS[name]:28} {stats['episodes']:>6} "
              f"{stats['score_first']:>12.1f} {stats['score_last']:>11.1f} "
              f"{stats['score_best']:>8.0f} {stats['steps_mean']:>9.1f} "
              f"{stats['return_last']:>12.2f} {str(stats['table_size']):>8}")

    if len(logs) >= 2:
        os.makedirs(PLOTS_DIR, exist_ok=True)
        out = os.path.join(PLOTS_DIR, "comparison.png")
        baseline = os.path.join(LOGS_DIR, "baseline.csv")
        plot_comparison(logs, out, window=50, baseline_path=baseline)
        print("\nComparison plot ->", out)


if __name__ == "__main__":
    main()
