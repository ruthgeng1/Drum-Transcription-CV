import os
import sys
import json
import subprocess
import cv2
import numpy as np

import dataset as ds
from kit_regions import load_regions, scaled
from stick_tracking import load_tips_cache, link_tracks
from hit_detection import bounce_hits, merge_same_stroke
from audio_fusion import load_onsets, nearest_onset, vote_hits

W, H = 480, 384          # size of each camera panel
SCALE = W / 720
STRIP_H = 150
GREEN = (60, 200, 60)
RED = (50, 50, 230)
ORANGE = (0, 150, 255)
GREY = (170, 170, 170)
WHITE = (255, 255, 255)
CYAN = (255, 255, 0)
FLASH = 0.24             # seconds a hit stays highlighted


def final_hits(name, settings):
    """Final system (last stage of run_experiments.py) on one recording."""
    onsets = load_onsets([name])[name]
    visual = {}
    for c in ds.CAMERAS:
        tips = load_tips_cache(c)[name]
        tracks = link_tracks(tips["tips"])
        hits = bounce_hits(tracks, c, load_regions(c), tips["shift"], settings["drop"][c], 10, True)
        visual[c] = merge_same_stroke(hits)
    final = vote_hits(visual["side"] + visual["front"], onsets, settings["window"],
                      settings["weights"], settings["ratio"], settings["offset"])
    kept = {(round(t, 4), k) for t, k in final}
    for c in ds.CAMERAS:
        for h in visual[c]:
            j = nearest_onset(onsets, h["t"] - settings["offset"][c], settings["window"])
            h["ok"] = j is not None and (round(float(onsets[j]), 4), h["k"]) in kept
    return visual, final


def panel_ellipse(e):
    (cx, cy), (w, h), a = e
    return (int(cx * SCALE), int(cy * SCALE)), (int(w * SCALE / 2), int(h * SCALE / 2)), a


def put_label(img, text, x, y, color, size=0.45, thick=2):
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, size, thick)
    cv2.rectangle(img, (x - 2, y - th - 3), (x + tw + 2, y + 3), (0, 0, 0), -1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, size, color, thick, cv2.LINE_AA)
    return tw, th


def draw_camera(frame, camera, t_now, regions, trails, hits):
    img = cv2.resize(frame, (W, H))
    active = {}
    for h in hits:
        if 0 <= t_now - h["t"] < FLASH:
            # one label per instrument; a confirmed hit wins over a rejected one
            active[h["k"]] = active.get(h["k"], False) or h["ok"]

    overlay = img.copy()
    for k, ok in active.items():
        c, ax, a = panel_ellipse(regions[k])
        cv2.ellipse(overlay, c, ax, a, 0, 360, GREEN if ok else RED, -1)
    img = cv2.addWeighted(overlay, 0.45, img, 0.55, 0)

    for k, e in regions.items():
        c, ax, a = panel_ellipse(e)
        cv2.ellipse(img, c, ax, a, 0, 360, WHITE, 1, cv2.LINE_AA)
        name = k.replace("_", " ")
        (tw, _), _ = cv2.getTextSize(name, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
        cv2.putText(img, name, (c[0] - tw // 2, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, name, (c[0] - tw // 2, c[1] + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.36, WHITE, 1, cv2.LINE_AA)

    for trail in trails.get(int(round(t_now * ds.FPS)), []):
        pts = [(int(x * SCALE), int(y * SCALE)) for x, y in trail]
        for p, q in zip(pts, pts[1:]):
            cv2.line(img, p, q, CYAN, 1, cv2.LINE_AA)
        cv2.circle(img, pts[-1], 4, CYAN, -1, cv2.LINE_AA)

    placed = []
    for k, ok in active.items():
        c, ax, a = panel_ellipse(regions[k])
        text = ("HIT " if ok else "no sound: ") + k.replace("_", " ")
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 2)
        x = max(2, min(W - tw - 2, c[0] - tw // 2))
        y = max(th + 26, c[1] - ax[1] - 6)
        # push the label down until it does not overlap one already drawn
        while any(x < px + pw and px < x + tw and y - th - 3 < py and py - ph - 3 < y for px, py, pw, ph in placed):
            y += th + 6
        put_label(img, text, x, y, GREEN if ok else RED)
        placed.append((x, y, tw, th))

    put_label(img, f"{camera} camera", 6, 16, WHITE, 0.5, 1)
    return img


def draw_timeline(t_now, truth, final, span=2.0):
    strip = np.full((STRIP_H, 2 * W, 3), 25, np.uint8)
    x0 = 90

    def X(t):
        return int(x0 + (t - (t_now - span)) / (2 * span) * (2 * W - x0 - 10))

    def row(k):
        return 18 + ds.INSTRUMENTS.index(k) * 21

    for k in ds.INSTRUMENTS:
        cv2.putText(strip, k.replace("_", " "), (6, row(k) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1, cv2.LINE_AA)
        cv2.line(strip, (x0, row(k)), (2 * W - 10, row(k)), (60, 60, 60), 1)
    for u, k in truth:
        if abs(u - t_now) <= span:
            cv2.line(strip, (X(u), row(k) - 8), (X(u), row(k) + 8), GREY, 2)
    for t, k in final:
        if abs(t - t_now) <= span:
            correct = any(g == k and abs(u - t) <= 0.05 for u, g in truth)
            cv2.circle(strip, (X(t), row(k)), 5, GREEN if correct else ORANGE, -1, cv2.LINE_AA)
    cv2.line(strip, (X(t_now), 5), (X(t_now), STRIP_H - 20), WHITE, 1)
    cv2.putText(strip, "grey = true hit    green = detected correctly    orange = wrong instrument/extra",
                (x0, STRIP_H - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.4, WHITE, 1, cv2.LINE_AA)
    return strip


def make_demo(name, out_path):
    settings = json.load(open(os.path.join(ds.RESULTS_DIR, "results.json")))["stages"][-1]
    visual, final = final_hits(name, settings)
    truth = ds.load_true_hits(name)

    regions, trails = {}, {}
    for c in ds.CAMERAS:
        shift = load_tips_cache(c)[name]["shift"]
        regions[c] = {r["instrument"]: scaled(r["ellipse"], 1.0, shift=shift) for r in load_regions(c)}
        trails[c] = {}
        for tr in link_tracks(load_tips_cache(c)[name]["tips"]):
            for i, (t, x, y) in enumerate(tr):
                trails[c].setdefault(t, []).append([(xx, yy) for _, xx, yy in tr[max(0, i - 4): i + 1]])

    silent = out_path + ".silent.mp4"
    writer = cv2.VideoWriter(silent, cv2.VideoWriter_fourcc(*"mp4v"), ds.FPS, (2 * W, H + STRIP_H))
    for f, (a, b) in enumerate(zip(ds.iter_frames(name, "side"), ds.iter_frames(name, "front"))):
        t_now = f / ds.FPS
        top = np.hstack([draw_camera(a, "side", t_now, regions["side"], trails["side"], visual["side"]),
                         draw_camera(b, "front", t_now, regions["front"], trails["front"], visual["front"])])
        writer.write(np.vstack([top, draw_timeline(t_now, truth, final)]))
    writer.release()

    # the ENST videos are silent: add the drum audio back
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", silent, "-i", ds.audio_path(name),
                    "-c:v", "libx264", "-preset", "veryfast", "-crf", "20", "-pix_fmt", "yuv420p",
                    "-c:a", "aac", "-shortest", out_path], check=True)
    os.remove(silent)
    n_ok = sum(any(g == k and abs(u - t) <= 0.05 for u, g in truth) for t, k in final)
    print(f"wrote {out_path}: {len(final)} detections, {n_ok} correct, {len(truth)} true hits")


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "040_phrase_disco_complex_medium_sticks"
    make_demo(name, os.path.join(ds.RESULTS_DIR, f"demo_{name}.mp4"))
