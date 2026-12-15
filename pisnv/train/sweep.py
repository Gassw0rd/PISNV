"""Hyperparameter sweep helper (used during development).

Usage:
    python -m pisnv.train.sweep internal 0.999 0.2
    python -m pisnv.train.sweep image 0.999 0.2

Arguments: agent, gamma, alpha, [episodes]
"""

import sys

from pisnv.agents import TabularQAgent
from pisnv.train.cli import build_env
from pisnv.train.runner import train_agent


def main():
    kind = sys.argv[1]
    gamma = float(sys.argv[2])
    alpha = float(sys.argv[3])
    episodes = int(sys.argv[4]) if len(sys.argv) > 4 else 600

    env = build_env(kind)
    agent = TabularQAgent(
        alpha=alpha,
        gamma=gamma,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay=0.999995,
        seed=0,
    )
    rows = train_agent(agent, env, episodes, seed=0, max_steps_per_episode=5000)
    scores = [float(r["score"]) for r in rows]
    block = max(1, len(scores) // 6)
    blocks = [round(sum(scores[i * block:(i + 1) * block]) / block) for i in range(6)]
    print(f"{kind} gamma={gamma} alpha={alpha}: {blocks} "
          f"best={int(max(scores))} table={agent.table_size}", flush=True)


if __name__ == "__main__":
    main()
