"""Plotting utilities for the training logs (CSV -> PNG)."""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt


def _read_log(path):
    with open(path, newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    episodes = [int(r["episode"]) for r in rows]
    scores = [float(r["score"]) for r in rows]
    returns = [float(r["return"]) for r in rows]
    return episodes, scores, returns


def _moving_average(values, window):
    if window <= 1:
        return list(values)
    result = []
    running = 0.0
    for i, v in enumerate(values):
        running += v
        if i >= window:
            running -= values[i - window]
        result.append(running / min(i + 1, window))
    return result


def plot_log(path, out_path, window=50, title=None):
    """Reward curves (per-episode score and return) from a CSV log."""
    episodes, scores, returns = _read_log(path)

    fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)

    axes[0].plot(episodes, scores, alpha=0.35, label="score (episode)")
    axes[0].plot(episodes, _moving_average(scores, window), linewidth=2,
                 label=f"score (MA-{window})")
    axes[0].set_ylabel("score")
    axes[0].legend(loc="upper left")
    axes[0].grid(alpha=0.3)

    axes[1].plot(episodes, returns, alpha=0.35, label="return (episode)")
    axes[1].plot(episodes, _moving_average(returns, window), linewidth=2,
                 label=f"return (MA-{window})")
    axes[1].set_xlabel("episode")
    axes[1].set_ylabel("return")
    axes[1].legend(loc="upper left")
    axes[1].grid(alpha=0.3)

    if title:
        fig.suptitle(title)
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path


def _read_scores(path):
    """Read only the 'score' column (works for baseline logs too)."""
    with open(path, newline="", encoding="utf-8") as fh:
        return [float(r["score"]) for r in csv.DictReader(fh)]


def plot_comparison(logs, out_path, window=50, baseline_path=None):
    """
    logs: dict {name: path_to_csv}. One curve per agent, mean score (MA).
    baseline_path: optional CSV with a random-policy baseline (drawn as a
    horizontal dashed line at its mean score).
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    for name, path in logs.items():
        episodes, scores, _ = _read_log(path)
        ax.plot(episodes, _moving_average(scores, window), linewidth=2, label=name)

    if baseline_path and os.path.exists(baseline_path):
        base_scores = _read_scores(baseline_path)
        if base_scores:
            mean_base = sum(base_scores) / len(base_scores)
            ax.axhline(mean_base, linestyle="--", color="grey", linewidth=1.5,
                       label=f"random policy (mean {mean_base:.0f})")

    ax.set_xlabel("episode")
    ax.set_ylabel("score (mean, MA-%d)" % window)
    ax.grid(alpha=0.3)
    ax.legend(loc="upper left")
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    fig.savefig(out_path, dpi=120)
    plt.close(fig)
    return out_path
