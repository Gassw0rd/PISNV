"""Random-policy baseline for the comparison charts.

Usage (from the repository root):

    python -m pisnv.train.baseline --episodes 30

Writes experiments/logs/baseline.csv (one row per episode) so the baseline
can be drawn on the same axes as the trained agents.
"""

import argparse
import csv
import os
import random

from pisnv.train.cli import build_env

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOGS_DIR = os.path.join(ROOT, "experiments", "logs")

MAX_STEPS = 5000


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=30)
    parser.add_argument("--seed", type=int, default=500_000)
    args = parser.parse_args()

    os.makedirs(LOGS_DIR, exist_ok=True)
    out_path = os.path.join(LOGS_DIR, "baseline.csv")

    env = build_env("internal")
    rng = random.Random(args.seed)

    rows = []
    scores = []
    for episode in range(args.episodes):
        env.reset(seed=args.seed + episode)
        steps = 0
        while steps < MAX_STEPS:
            action = rng.randrange(3)
            _, _, done, info = env.step(action)
            steps += 1
            if done:
                break
        scores.append(info["max_score"])
        rows.append({
            "episode": episode,
            "score": int(info["max_score"]),
            "steps": steps,
        })
    env.close()

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["episode", "score", "steps"])
        writer.writeheader()
        writer.writerows(rows)

    mean = sum(scores) / len(scores)
    print(f"Random baseline: {args.episodes} episodes, mean score {mean:.0f}, "
          f"best {max(scores):.0f}")
    print("Saved ->", out_path)


if __name__ == "__main__":
    main()
