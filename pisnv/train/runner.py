"""
Unified training loop for all agents.

Every agent is trained by exactly the same function with the same seed
schedule (reset(seed=seed + episode)), so the three agents are compared on
identical initial environments - this is the fairness requirement of the
comparative analysis.

The loop only relies on the common agent interface:
    act(obs) -> action
    observe(state, action, reward, next_state, done)
    on_episode_end()
"""

import csv
import os


def _write_row(path, header, row):
    new_file = not os.path.exists(path)
    with open(path, "a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=header)
        if new_file:
            writer.writeheader()
        writer.writerow(row)


def train_agent(
    agent,
    env,
    episodes,
    seed=0,
    max_steps_per_episode=None,
    log_path=None,
    log_every=1,
    greedy_eval_every=0,
    greedy_eval_episodes=10,
    callback=None,
):
    """Run the training loop and return a list of per-episode dicts."""
    rows = []
    header = [
        "episode",
        "steps",
        "score",
        "return",
        "epsilon",
        "table_size",
        "eval_score",
        "eval_return",
    ]

    for episode in range(episodes):
        obs = env.reset(seed=seed + episode)
        ep_return = 0.0
        steps = 0
        while True:
            if max_steps_per_episode is not None and steps >= max_steps_per_episode:
                break
            action = agent.act(obs)
            next_obs, reward, done, info = env.step(action)
            agent.observe(obs, action, reward, next_obs, done)
            ep_return += reward
            steps += 1
            obs = next_obs
            if done:
                break
        agent.on_episode_end()

        row = {
            "episode": episode,
            "steps": steps,
            "score": int(info["max_score"]) if info else 0,
            "return": round(ep_return, 4),
            "epsilon": round(getattr(agent, "epsilon", 0.0), 5),
            "table_size": getattr(agent, "table_size", None),
            "eval_score": "",
            "eval_return": "",
        }

        if greedy_eval_every and (episode + 1) % greedy_eval_every == 0:
            eval_stats = evaluate_agent(
                agent, env, greedy_eval_episodes, seed=seed + 1_000_000 + episode
            )
            row["eval_score"] = int(eval_stats["mean_score"])
            row["eval_return"] = round(eval_stats["mean_return"], 4)

        rows.append(row)
        if log_path and (episode + 1) % log_every == 0:
            _write_row(log_path, header, row)
        if callback is not None:
            callback(episode, row)

    return rows


def evaluate_agent(agent, env, episodes=10, seed=0):
    """Average score / return over `episodes` greedy rollouts."""
    scores, returns = [], []
    for episode in range(episodes):
        obs = env.reset(seed=seed + episode)
        ep_return = 0.0
        steps = 0
        while True:
            if steps >= 5000:
                break
            action = agent.act(obs, greedy=True)
            next_obs, reward, done, info = env.step(action)
            ep_return += reward
            steps += 1
            obs = next_obs
            if done:
                break
        scores.append(int(info["max_score"]))
        returns.append(ep_return)
    return {
        "mean_score": sum(scores) / len(scores),
        "mean_return": sum(returns) / len(returns),
        "scores": scores,
        "returns": returns,
    }
