"""Greedy evaluation of the three trained agents on identical seeds.

Usage (from the repository root):

    python -m pisnv.train.evaluate

Writes experiments/logs/evaluation.csv and prints a summary table.
"""

import csv
import os

from pisnv.agents import DQNAgent, TabularQAgent
from pisnv.train.cli import build_env

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
MODELS_DIR = os.path.join(ROOT, "experiments", "models")
LOGS_DIR = os.path.join(ROOT, "experiments", "logs")

AGENTS = ("internal", "image", "dqn")
EPISODES = 20
MAX_STEPS = 5000
EVAL_SEED = 500_000


def load_agent(name):
    if name == "dqn":
        return DQNAgent.load(os.path.join(MODELS_DIR, "dqn.pt"))
    return TabularQAgent.load(os.path.join(MODELS_DIR, f"{name}.pkl"))


def greedy_rollout(agent, env, seed):
    obs = env.reset(seed=seed)
    total = 0.0
    steps = 0
    while steps < MAX_STEPS:
        action = agent.act(obs, greedy=True)
        obs, reward, done, info = env.step(action)
        total += reward
        steps += 1
        if done:
            break
    return info["max_score"], total, steps


def main():
    os.makedirs(LOGS_DIR, exist_ok=True)
    out_path = os.path.join(LOGS_DIR, "evaluation.csv")

    rows = []
    print(f"{'agent':10} {'mean_score':>11} {'median':>8} {'best':>7} "
          f"{'worst':>7} {'mean_steps':>11} {'mean_return':>12}")
    for name in AGENTS:
        agent = load_agent(name)
        env = build_env(name)
        scores, returns, steps_list = [], [], []
        for episode in range(EPISODES):
            score, ret, steps = greedy_rollout(agent, env, EVAL_SEED + episode)
            scores.append(score)
            returns.append(ret)
            steps_list.append(steps)
            rows.append({
                "agent": name,
                "episode": episode,
                "seed": EVAL_SEED + episode,
                "score": int(score),
                "return": round(ret, 4),
                "steps": steps,
            })
        env.close()

        scores_sorted = sorted(scores)
        median = scores_sorted[len(scores_sorted) // 2]
        print(f"{name:10} {sum(scores)/len(scores):>11.0f} {median:>8.0f} "
              f"{max(scores):>7.0f} {min(scores):>7.0f} "
              f"{sum(steps_list)/len(steps_list):>11.0f} "
              f"{sum(returns)/len(returns):>12.2f}", flush=True)

    with open(out_path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=["agent", "episode", "seed", "score", "return", "steps"])
        writer.writeheader()
        writer.writerows(rows)
    print("\nSaved ->", out_path)


if __name__ == "__main__":
    main()
