# -*- coding: utf-8 -*-
"""
Training log + score plot (new module, see CHANGES.md).

TrainingLogger  - appends one CSV row per generation to logs/run_<timestamp>.csv
                  (written + flushed immediately, so nothing is lost if the game crashes).
plot_log        - turns such a CSV into a learning-curve PNG (needs matplotlib).

"score" = number of checkpoints a car passed in that generation.
"""
import csv
import os
import time

FIELDS = ["generation", "best_score", "avg_score", "min_score", "all_time_best", "track_id"]


class TrainingLogger:
    def __init__(self, folder="logs", name=None):
        self.folder = folder  # folder + file are created on the first log() call
        self.name = name or time.strftime("run_%Y%m%d_%H%M%S")
        self.csv_path = os.path.join(folder, self.name + ".csv")
        self.png_path = os.path.join(folder, self.name + ".png")
        self.generation = 0

    def log(self, scores, all_time_best, track_id=0):
        """Log one finished generation. `scores` = list with one score per car."""
        if self.generation == 0:
            os.makedirs(self.folder, exist_ok=True)
            with open(self.csv_path, "w", newline="") as f:
                csv.writer(f).writerow(FIELDS)
        self.generation += 1
        row = [
            self.generation,
            max(scores),
            round(sum(scores) / len(scores), 3),
            min(scores),
            all_time_best,
            track_id,
        ]
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow(row)
        return row

    def save_plot(self):
        """Write the learning-curve PNG for this run. Returns the path, or None on failure."""
        if self.generation == 0:
            return None
        return plot_log(self.csv_path, self.png_path)


def read_log(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    cols = {k: [float(r[k]) for r in rows] for k in FIELDS}
    return cols


def plot_log(csv_path, out_png=None, show=False):
    """Plot best / average / all-time-best score per generation. Returns the PNG path."""
    import matplotlib
    if not show:
        matplotlib.use("Agg")  # no window needed - safe to call from inside the game
    import matplotlib.pyplot as plt

    d = read_log(csv_path)
    if not d["generation"]:
        raise ValueError("Log file is empty: " + csv_path)
    gen = d["generation"]

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.fill_between(gen, d["avg_score"], d["best_score"], color="tab:blue", alpha=0.12, label="_nolegend_")
    ax.plot(gen, d["best_score"], color="tab:blue", linewidth=1.8, label="Best car in generation")
    ax.plot(gen, d["avg_score"], color="tab:orange", linewidth=1.8, label="Average of population")
    ax.plot(gen, d["all_time_best"], color="tab:green", linewidth=1.4, linestyle="--", label="All-time best")

    # mark the generations where the track was changed ([T] key) - scores are not comparable across them
    for i in range(1, len(gen)):
        if d["track_id"][i] != d["track_id"][i - 1]:
            ax.axvline(gen[i], color="gray", linestyle=":", linewidth=1)
            ax.text(gen[i], ax.get_ylim()[1], " new track", color="gray", fontsize=8, va="top")

    ax.set_xlabel("Generation")
    ax.set_ylabel("Score (checkpoints passed)")
    ax.set_title("Learning curve - " + os.path.splitext(os.path.basename(csv_path))[0])
    ax.set_xlim(gen[0], max(gen[-1], gen[0] + 1))
    ax.set_ylim(bottom=0)
    ax.grid(alpha=0.3)
    ax.legend(loc="best")
    fig.tight_layout()

    out_png = out_png or os.path.splitext(csv_path)[0] + ".png"
    fig.savefig(out_png, dpi=150)
    if show:
        plt.show()
    plt.close(fig)
    return out_png
