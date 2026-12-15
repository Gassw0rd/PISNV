"""Command-line training script for the three agents.

Usage (from the repository root):

    python -m pisnv.train.cli --agent internal --episodes 2000
    python -m pisnv.train.cli --agent image    --episodes 2000
    python -m pisnv.train.cli --agent dqn      --episodes 1000

Each run writes:
    experiments/logs/<agent>.csv        - per-episode log
    experiments/models/<agent>.pkl|.pt  - trained agent
    experiments/plots/<agent>.png       - reward curves
"""

import argparse
import os

from pisnv.agents import DQNAgent, TabularQAgent
from pisnv.env import DoodleEnv
from pisnv.train.plots import plot_log
from pisnv.train.runner import train_agent

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOGS_DIR = os.path.join(ROOT, "experiments", "logs")
MODELS_DIR = os.path.join(ROOT, "experiments", "models")
PLOTS_DIR = os.path.join(ROOT, "experiments", "plots")


def build_agent(name, seed):
    if name == "internal":
        # epsilon reaches 0.05 after ~500k steps (about 500 episodes),
        # i.e. a quarter of the 2000-episode budget is exploratory.
        return TabularQAgent(
            alpha=0.2,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_decay=0.999994,
            seed=seed,
        )
    if name == "image":
        # ~500k steps of exploration (roughly 700 episodes out of 1000).
        return TabularQAgent(
            alpha=0.2,
            gamma=0.99,
            epsilon_start=1.0,
            epsilon_end=0.05,
            epsilon_decay=0.999995,
            seed=seed,
        )
    return DQNAgent(
        frame_stack=4,
        lr=3e-4,
        gamma=0.99,
        batch_size=64,
        buffer_size=30000,
        min_buffer=2000,
        train_every=4,
        target_update=1000,
        epsilon_start=1.0,
        epsilon_end=0.05,
        epsilon_decay_steps=120000,
        seed=seed,
    )


def build_env(name, headless=True):
    common = dict(
        headless=headless,
        reward_delta_height=True,
        reward_height_scale=0.02,
        reward_step_penalty=0.0,
        reward_death_penalty=1.0,
    )
    if name == "internal":
        return DoodleEnv(obs_type="internal", **common)
    if name == "image":
        # frame_skip=2: the tabular image agent needs a full frame render per
        # decision, so skipping one frame roughly doubles the throughput.
        return DoodleEnv(
            obs_type="image", frame_size=(84, 84), frame_skip=2, **common
        )
    return DoodleEnv(
        obs_type="image",
        frame_size=(64, 64),
        frame_skip=4,
        frame_stack=4,
        **common,
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--agent", choices=("internal", "image", "dqn"), required=True)
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-steps", type=int, default=5000)
    args = parser.parse_args()

    os.makedirs(LOGS_DIR, exist_ok=True)
    os.makedirs(MODELS_DIR, exist_ok=True)
    os.makedirs(PLOTS_DIR, exist_ok=True)

    log_path = os.path.join(LOGS_DIR, f"{args.agent}.csv")
    if os.path.exists(log_path):
        os.remove(log_path)

    env = build_env(args.agent)
    agent = build_agent(args.agent, args.seed)

    ext = ".pt" if args.agent == "dqn" else ".pkl"
    model_path = os.path.join(MODELS_DIR, args.agent + ext)

    def on_episode(episode, row):
        """Checkpoint every 100 episodes + progress line for monitoring."""
        if (episode + 1) % 100 == 0:
            agent.save(model_path)
        if (episode + 1) % 20 == 0:
            print(
                f"[{args.agent}] episode {episode + 1}/{args.episodes} "
                f"score={row['score']} return={row['return']} "
                f"eps={row['epsilon']}",
                flush=True,
            )

    rows = train_agent(
        agent,
        env,
        episodes=args.episodes,
        seed=args.seed,
        max_steps_per_episode=args.max_steps,
        log_path=log_path,
        log_every=1,
        callback=on_episode,
    )
    env.close()

    agent.save(model_path)

    plot_path = os.path.join(PLOTS_DIR, f"{args.agent}.png")
    plot_log(log_path, plot_path, window=50, title=f"Agent: {args.agent}")

    tail = rows[-5:]
    print(f"Done: {args.episodes} episodes, model -> {model_path}")
    print("Last episodes:", [(r["episode"], r["score"]) for r in tail])


if __name__ == "__main__":
    main()
