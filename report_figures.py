import os
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

import dataset as ds

BLUE = "#257de0"
ORANGE = "#f47230"
INK = "#1a1a1a"
MUTED = "#6b6b6b"
GRID = "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED})
NAMES = {"hihat": "Hi-hat", "snare": "Snare", "mid_tom": "Mid tom", "low_tom": "Low tom", "crash": "Crash", "ride": "Ride"}


def tidy(ax):
    ax.yaxis.grid(True, color=GRID, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def per_instrument_figure(res, path):
    """F1 per instrument: side camera video only vs with the audio check."""
    video = res["side_only"]["video_80"]["per_instrument"]
    fused = res["side_only"]["fused"]["per_instrument"]
    counts = {k: sum(1 for n in ds.track_names("test") for _, g in ds.load_true_hits(n) if g == k) for k in ds.INSTRUMENTS}
    order = sorted(ds.INSTRUMENTS, key=lambda k: -counts[k])
    x = np.arange(len(order))
    w = 0.36
    fig, ax = plt.subplots(figsize=(6.2, 2.8))
    for dx, vals, color, label in [(-w / 2 - 0.01, video, BLUE, "Video only"), (w / 2 + 0.01, fused, ORANGE, "Video + audio check")]:
        bars = ax.bar(x + dx, [vals[k][2] for k in order], w, color=color, label=label, zorder=2)
        for b in bars:
            ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 0.012, f"{b.get_height():.2f}",
                    ha="center", va="bottom", fontsize=7.5, color=INK)
    ax.set_xticks(x, [f"{NAMES[k]}\n({counts[k]})" for k in order])
    ax.set_ylabel("F1 score")
    ax.set_ylim(0, 0.6)
    ax.legend(frameon=False, loc="upper right", ncol=2)
    tidy(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def fusion_window_figure(res, path):
    sweep = {int(w): v for w, v in res["side_only"]["window_sweep"].items()}
    wins = sorted(sweep)
    fig, ax = plt.subplots(figsize=(4.6, 2.6))
    ax.plot(wins, [sweep[w][0] for w in wins], color=BLUE, lw=2, marker="o", ms=4, label="Precision")
    ax.plot(wins, [sweep[w][1] for w in wins], color=ORANGE, lw=2, marker="o", ms=4, label="Recall")
    ax.axvline(80, color=MUTED, lw=1, ls="--")
    ax.text(81, 0.12, "chosen\n(±80 ms)", color=MUTED, fontsize=7.5)
    ax.set_xlabel("Fusion window (± ms)")
    ax.set_ylabel("Score")
    ax.set_ylim(0, 0.6)
    ax.set_xticks(wins)
    ax.legend(frameon=False, loc="lower right")
    tidy(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


if __name__ == "__main__":
    res = json.load(open(os.path.join(ds.RESULTS_DIR, "results.json")))
    per_instrument_figure(res, os.path.join(ds.RESULTS_DIR, "per_instrument.pdf"))
    fusion_window_figure(res, os.path.join(ds.RESULTS_DIR, "fusion_window.pdf"))
    print("saved figures")
