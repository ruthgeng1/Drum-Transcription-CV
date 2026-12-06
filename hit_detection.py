import numpy as np

import dataset as ds
from kit_regions import instrument_at


def bounce_hits(tracks, camera, regions, shift, min_drop, vanish_drop=None, raised_low_tom=False, fps=ds.FPS):
    """Visual hits from tip tracks.

    Bounce rule: the tip moved down >= min_drop px over two frames, then stopped or went back up
    (image y grows downwards). Vanish rule (optional): the tip moved down >= vanish_drop px and the
    track ends in the next frame, i.e. the tip went behind a drum rim.
    """
    hits = []
    for tr in tracks:
        for i in range(2, len(tr) - 1):
            t0, _, y0 = tr[i - 2]
            t2, x2, y2 = tr[i]
            t3, _, y3 = tr[i + 1]
            if t2 - t0 != 2 or t3 - t2 != 1:
                continue
            if y2 - y0 >= min_drop and y3 <= y2 + 1:
                k = instrument_at(x2, y2, regions, shift, raised_low_tom)
                if k:
                    hits.append({"t": t2 / fps, "k": k, "x": x2, "y": y2, "drop": y2 - y0, "camera": camera})
        if vanish_drop and len(tr) >= 2:
            ta, _, ya = tr[-2]
            tb, xb, yb = tr[-1]
            if tb - ta == 1 and yb - ya >= vanish_drop:
                k = instrument_at(xb, yb, regions, shift, raised_low_tom)
                if k:
                    # impact is somewhere between the last frame seen and the next one
                    hits.append({"t": (tb + 0.5) / fps, "k": k, "x": xb, "y": yb, "drop": yb - ya, "camera": camera})
    return hits


def merge_same_stroke(hits):
    """Within one camera: hits within 1 frame and 50 px are one stroke; keep the strongest."""
    kept = []
    for h in sorted(hits, key=lambda h: -h["drop"]):
        same = [g for g in kept
                if abs(h["t"] - g["t"]) <= 1.01 / ds.FPS and np.hypot(h["x"] - g["x"], h["y"] - g["y"]) <= 50]
        if not same:
            kept.append(h)
    return kept
