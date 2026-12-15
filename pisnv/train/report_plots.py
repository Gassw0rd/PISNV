"""Build all result figures: per-agent curves, comparison, evaluation bars.

Usage (from the repository root):

    python -m pisnv.train.report_plots
"""

import csv
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from pisnv.train.plots import plot_comparison, plot_log

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LOGS_DIR = os.path.join(ROOT, "experiments", "logs")
PLOTS_DIR = os.path.join(ROOT, "experiments", "plots")

AGENTS = ("internal", "image", "dqn")
LABELS = {
    "internal": "Q-таблица (внутреннее состояние)",
    "image": "Q-таблица (состояние по изображению)",
    "dqn": "DQN (кадры изображения)",
}


def read_scores(path):
    with open(path, newline="", encoding="utf-8") as fh:
        return [float(r["score"]) for r in csv.DictReader(fh)]


def evaluation_bars():
    path = os.path.join(LOGS_DIR, "evaluation.csv")
    if not os.path.exists(path):
        return None
    data = {name: [] for name in AGENTS}
    with open(path, newline="", encoding="utf-8") as fh:
        for row in csv.DictReader(fh):
            data[row["agent"]].append(float(row["score"]))

    base_path = os.path.join(LOGS_DIR, "baseline.csv")
    baseline_mean = None
    if os.path.exists(base_path):
        base = read_scores(base_path)
        baseline_mean = sum(base) / len(base)

    fig, ax = plt.subplots(figsize=(9, 5))
    positions = range(len(AGENTS))
    means = [sum(data[a]) / len(data[a]) for a in AGENTS]
    medians = [sorted(data[a])[len(data[a]) // 2] for a in AGENTS]
    ax.bar([p - 0.18 for p in positions], means, width=0.36, label="средний счёт")
    ax.bar([p + 0.18 for p in positions], medians, width=0.36, label="медианный счёт")
    if baseline_mean is not None:
        ax.axhline(baseline_mean, linestyle="--", color="grey",
                   label=f"случайная политика ({baseline_mean:.0f})")
    ax.set_xticks(list(positions))
    ax.set_xticklabels([LABELS[a] for a in AGENTS], fontsize=8)
    ax.set_ylabel("счёт (высота подъёма)")
    ax.grid(axis="y", alpha=0.3)
    ax.legend()
    fig.tight_layout()
    out = os.path.join(PLOTS_DIR, "evaluation.png")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    return out


def main():
    os.makedirs(PLOTS_DIR, exist_ok=True)
    logs = {}
    for name in AGENTS:
        path = os.path.join(LOGS_DIR, f"{name}.csv")
        if not os.path.exists(path):
            continue
        logs[name] = path
        plot_log(path, os.path.join(PLOTS_DIR, f"{name}.png"), window=50,
                 title=LABELS[name])

    if len(logs) >= 2:
        plot_comparison(
            logs,
            os.path.join(PLOTS_DIR, "comparison.png"),
            window=50,
            baseline_path=os.path.join(LOGS_DIR, "baseline.csv"),
        )
    bars = evaluation_bars()
    print("Plots written to", PLOTS_DIR)
    if bars:
        print("Evaluation bars ->", bars)


if __name__ == "__main__":
    main()
