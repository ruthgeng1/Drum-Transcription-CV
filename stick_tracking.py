import os
import sys
import json
import cv2
import numpy as np

import dataset as ds
from background import track_background, load_reference, camera_shift
from kit_regions import load_regions, kit_area

MIN_AREA = {"side": 25, "front": 20}   # smallest stick blob (px)
MAX_JUMP = 70                          # largest tip move between frames (px)
CHEST = (350.0, 80.0)                  # front camera: a point on the drummer's chest


def stick_mask(frame, bg):
    """Pixels that changed from the background AND have the light-wood colour of a stick."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(frame, (3, 3), 0), cv2.COLOR_BGR2HSV).astype(int)
    H = hsv[..., 0]
    S = hsv[..., 1]
    V = hsv[..., 2]
    changed = np.abs(frame.astype(np.int16) - bg.astype(np.int16)).sum(axis=2) > 60
    wood = (H >= 8) & (H <= 28) & (S >= 40) & (S <= 170) & (V >= 110)
    mask = (changed & wood).astype(np.uint8)
    return cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0


def remove_hands(mask):
    # front view: hands are thick blobs joined to the thin sticks; whatever survives a 7x7 opening is thick
    m = mask.astype(np.uint8)
    thick = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    thick = cv2.dilate(thick, np.ones((5, 5), np.uint8))
    return (m > 0) & (thick == 0)


def find_tips(mask, kit, camera):
    """One tip per stick blob."""
    if camera == "front":
        mask = remove_hands(mask)
    n, labels, stats, _ = cv2.connectedComponentsWithStats((mask & kit).astype(np.uint8))
    tips = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < MIN_AREA[camera]:
            continue
        ys, xs = np.nonzero(labels == i)
        if camera == "side":
            # the drummer sits on the right: hand end = right-most pixel, tip = farthest pixel from it
            hx = xs.max()
            hy = ys[xs.argmax()]
            j = np.argmax((xs - hx) ** 2 + (ys - hy) ** 2)
        else:
            # the drummer faces the camera: tip = pixel farthest from his chest
            j = np.argmax((xs - CHEST[0]) ** 2 + (ys - CHEST[1]) ** 2)
        tips.append((float(xs[j]), float(ys[j])))
    return tips


def link_tracks(tips_per_frame, max_jump=MAX_JUMP):
    """Greedy nearest-neighbour linking. A track is a list of (frame, x, y)."""
    tracks = []
    for t, tips in enumerate(tips_per_frame):
        open_tracks = [tr for tr in tracks if tr[-1][0] == t - 1]
        for (x, y) in tips:
            best = None
            best_d = max_jump
            for tr in open_tracks:
                d = np.hypot(tr[-1][1] - x, tr[-1][2] - y)
                if d < best_d:
                    best = tr
                    best_d = d
            if best is not None:
                best.append((t, x, y))
                open_tracks.remove(best)
            else:
                tracks.append([(t, x, y)])
    return tracks


def find_tips_in_video(name, camera):
    """Tips in every frame, plus the camera shift used to move the regions."""
    bg = track_background(name, camera)
    regions = load_regions(camera)
    shift = camera_shift(bg, load_reference(camera)) if camera == "side" else (0.0, 0.0)
    kit = kit_area(camera, regions, bg.shape[:2], shift)
    tips = [find_tips(stick_mask(f, bg), kit, camera) for f in ds.iter_frames(name, camera)]
    return tips, shift


def tips_cache_path(camera):
    return os.path.join(ds.RESULTS_DIR, f"tips_{camera}.json")


def build_tips_cache(camera):
    cache = {}
    for name in ds.track_names():
        tips, shift = find_tips_in_video(name, camera)
        cache[name] = {"shift": list(shift), "tips": tips}
        print(camera, name, flush=True)
    json.dump(cache, open(tips_cache_path(camera), "w"))


def load_tips_cache(camera):
    return json.load(open(tips_cache_path(camera)))


def get_tips(name, camera):
    cache = load_tips_cache(camera)
    if name in cache:
        return cache[name]
    tips, shift = find_tips_in_video(name, camera)
    return {"shift": list(shift), "tips": tips}


if __name__ == "__main__":
    # slow (about 10 minutes per camera): finds the tips in every frame once and saves them
    for cam in (sys.argv[1:] or ds.CAMERAS):
        build_tips_cache(cam)