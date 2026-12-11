import csv
import math
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

RUNS = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs")
SIZES = ["small", "medium", "large"]
COLORS = {"small": "#257de0", "medium": "#f47230", "large": "#00b894"}
NAMES = {"small": "Small (30K)", "medium": "Medium (158K)", "large": "Large (612K)"}
PAPER, INK, INK2, RULE = "#F4F1EA", "#1F2328", "#565B63", "#CFC8BA"
RANDOM = math.log(65)

plt.rcParams.update({
    "font.size": 18,
    "axes.titlesize": 22,
    "axes.labelsize": 18,
    "legend.fontsize": 16,
    "text.color": INK,
    "axes.labelcolor": INK2,
    "xtick.color": INK2,
    "ytick.color": INK2,
})


def load(path):
    steps, train, vsteps, val = [], [], [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            s = int(row["step"])
            steps.append(s)
            train.append(float(row.get("train_loss") or row["loss"]))
            if row.get("val_loss"):
                vsteps.append(s)
                val.append(float(row["val_loss"]))
    return steps, train, vsteps, val


def final_from_log(size):
    path = RUNS / size / "log.txt"
    if not path.exists():
        return None
    found = None
    with open(path) as f:
        for line in f:
            if line.startswith("final val loss"):
                found = float(line.rsplit(":", 1)[1])
    return found


def smooth(xs, k):
    out, total = [], 0.0
    for i, x in enumerate(xs):
        total += x
        if i >= k:
            total -= xs[i - k]
        out.append(total / min(i + 1, k))
    return out


def new_axes():
    fig, ax = plt.subplots(figsize=(12, 7.5), dpi=200)
    fig.patch.set_facecolor(PAPER)
    ax.set_facecolor(PAPER)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(RULE)
    ax.grid(axis="y", color=RULE, linewidth=0.8, alpha=0.7)
    ax.set_axisbelow(True)
    ax.set_xlabel("Training step")
    ax.set_ylabel("Loss (lower is better)")
    ax.axhline(RANDOM, color=INK2, linewidth=1, linestyle=(0, (4, 4)))
    return fig, ax


def label_random(ax, x):
    ax.text(x, RANDOM + 0.04, f"random guessing ({RANDOM:.2f})", color=INK2, fontsize=15, ha="right", va="bottom")


def per_run(size, steps, train, vsteps, val):
    fig, ax = new_axes()
    c = COLORS[size]
    ax.plot(steps, smooth(train, 200), color=c, linewidth=2, alpha=0.45, label="Training loss (smoothed)")
    if val:
        ax.plot(vsteps, val, color=c, linewidth=2.5, label="Test loss")
        end = smooth(val, 5)[-1]
        final = final_from_log(size)
        ax.annotate(f"{final if final is not None else end:.2f}", (vsteps[-1], end), xytext=(10, 0), textcoords="offset points",
                    va="center", color=INK, fontsize=16)
    label_random(ax, steps[-1])
    ax.set_title(f"{NAMES[size]} model", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.92))
    fig.tight_layout()
    out = RUNS / size / "loss_curve.png"
    fig.savefig(out, facecolor=PAPER)
    plt.close(fig)
    print(f"saved {out}")


def compare(runs):
    fig, ax = new_axes()
    last_x = 0
    ends = []
    for size, (steps, train, vsteps, val) in runs.items():
        if not val:
            continue
        sv = smooth(val, 5)
        final = final_from_log(size)
        ax.plot(vsteps, sv, color=COLORS[size], linewidth=2.5, label=f"{NAMES[size]}: {final if final is not None else sv[-1]:.2f}")
        ends.append([sv[-1], NAMES[size].split(" ")[0]])
        last_x = max(last_x, vsteps[-1])
    lo, hi = ax.get_ylim()
    gap = (hi - lo) * 0.05
    ends.sort()
    for i in range(1, len(ends)):
        ends[i][0] = max(ends[i][0], ends[i - 1][0] + gap)
    for y, name in ends:
        ax.annotate(name, (last_x, y), xytext=(10, 0), textcoords="offset points", va="center", color=INK, fontsize=16)
    label_random(ax, last_x)
    ax.set_title("Test loss by model size", loc="left", color=INK)
    ax.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 0.92), title="Final test loss", title_fontsize=16)
    fig.tight_layout()
    out = RUNS / "compare_test_loss.png"
    fig.savefig(out, facecolor=PAPER)
    plt.close(fig)
    print(f"saved {out}")


runs = {}
for size in SIZES:
    path = RUNS / size / "loss.csv"
    if path.exists():
        runs[size] = load(path)
        per_run(size, *runs[size])

if len(runs) > 1:
    compare(runs)
elif not runs:
    print(f"no runs/<size>/loss.csv found under {RUNS}")