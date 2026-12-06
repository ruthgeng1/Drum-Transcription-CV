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


def tip_tracks_figure(path, name="040_phrase_disco_complex_medium_sticks", t0=4.0, t1=7.0):
    """Side-camera tip tracks over a few seconds, with visual hits and true hits."""
    from kit_regions import load_regions
    from stick_tracking import get_tips, link_tracks
    from hit_detection import bounce_hits
    tips = get_tips(name, "side")
    tracks = link_tracks(tips["tips"])
    hits = bounce_hits(tracks, "side", load_regions("side"), tips["shift"], 8)
    fig, ax = plt.subplots(figsize=(7.5, 2.8))
    for tr in tracks:
        pts = [(t / ds.FPS, y) for t, x, y in tr if t0 <= t / ds.FPS <= t1]
        if len(pts) > 3:
            ax.plot(*zip(*pts), lw=1)
    for u, k in ds.load_true_hits(name):
        if t0 <= u <= t1:
            ax.axvline(u, color="0.75", lw=1, zorder=0)
    for h in hits:
        if t0 <= h["t"] <= t1:
            ax.plot(h["t"], h["y"], "kv", ms=6)
    ax.invert_yaxis()   # image y grows downwards
    ax.set_xlabel("time (s)")
    ax.set_ylabel("tip y (px)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def sticks_figure(path, name="040_phrase_disco_complex_medium_sticks", hit_index=6):
    """Stick pixels (cyan) and tips (red) at the same labelled hit in both cameras."""
    import cv2
    from background import track_background, load_reference, camera_shift
    from kit_regions import load_regions, kit_area
    from stick_tracking import stick_mask, find_tips
    t_hit = ds.load_true_hits(name)[hit_index][0]
    panels = []
    for cam in ds.CAMERAS:
        frame = ds.read_frames(name, cam)[int(round(t_hit * ds.FPS))]
        bg = track_background(name, cam)
        shift = camera_shift(bg, load_reference(cam)) if cam == "side" else (0.0, 0.0)
        kit = kit_area(cam, load_regions(cam), bg.shape[:2], shift)
        mask = stick_mask(frame, bg)
        vis = frame.copy()
        vis[mask & kit] = (255, 255, 0)
        for x, y in find_tips(mask, kit, cam):
            cv2.circle(vis, (int(x), int(y)), 9, (0, 0, 255), 2)
        panels.append(vis)
    cv2.imwrite(path, np.hstack(panels))


def demo_frame_figure(path, video, t=5.0):
    """One frame of a demo video."""
    import cv2
    cap = cv2.VideoCapture(video)
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, frame = cap.read()
    if ok:
        cv2.imwrite(path, frame)
    return ok


if __name__ == "__main__":
    res = json.load(open(os.path.join(ds.JSON_DIR, "results.json")))
    per_instrument_figure(res, os.path.join(ds.FIGURES_DIR, "per_instrument.pdf"))
    fusion_window_figure(res, os.path.join(ds.FIGURES_DIR, "fusion_window.pdf"))
    tip_tracks_figure(os.path.join(ds.FIGURES_DIR, "tip_tracks.pdf"))
    sticks_figure(os.path.join(ds.FIGURES_DIR, "sticks.png"))
    demo = os.path.join(ds.DEMO_DIR, "demo_041_phrase_disco_complex_fast_sticks.mp4")
    if os.path.exists(demo):
        demo_frame_figure(os.path.join(ds.FIGURES_DIR, "demo_frame.png"), demo)
    print("saved figures")
