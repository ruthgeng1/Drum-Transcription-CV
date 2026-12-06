import os
import cv2
import numpy as np

import dataset as ds


def median_background(frames):
    """Per-pixel median: the kit stays, the moving sticks disappear."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)


def reference_background(camera):
    """One frame per second from every recording; used to find the kit regions."""
    frames = []
    for name in ds.track_names():
        frames += ds.read_frames(name, camera, step=ds.FPS)
    return median_background(frames)


def track_background(name, camera, max_frames=200):
    # lighting changes between recordings, so every recording gets its own background
    step = max(3, ds.frame_count(name, camera) // max_frames)
    return median_background(ds.read_frames(name, camera, step=step))


def load_reference(camera):
    return cv2.imread(os.path.join(ds.DATA_DIR, f"background_{camera}.png"))


def ncc(a, b):
    """Normalised cross-correlation of two same-size images (1 = identical up to brightness/contrast)."""
    a = a - a.mean()
    b = b - b.mean()
    return (a * b).sum() / (np.sqrt((a * a).sum() * (b * b).sum()) + 1e-9)


def best_shift(a, b, candidates):
    """Shift (dx, dy) of b relative to a with the highest NCC over the overlapping part."""
    h, w = a.shape
    scores = {}
    for dx, dy in candidates:
        x0, x1 = max(0, -dx), min(w, w - dx)
        y0, y1 = max(0, -dy), min(h, h - dy)
        scores[(dx, dy)] = ncc(a[y0:y1, x0:x1], b[y0 + dy:y1 + dy, x0 + dx:x1 + dx])
    return max(scores, key=scores.get), scores


def camera_shift(bg, ref, max_shift=20):
    """How far the camera moved between this recording and the reference (cross-correlation).

    Coarse to fine: search +-max_shift px on half-size images, refine +-2 px at full size,
    then a parabola through the best score and its neighbours gives a sub-pixel shift.
    """
    a = cv2.GaussianBlur(cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    b = cv2.GaussianBlur(cv2.cvtColor(bg, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)

    a2 = cv2.pyrDown(a)
    b2 = cv2.pyrDown(b)
    r = max_shift // 2
    (cx, cy), _ = best_shift(a2, b2, [(dx, dy) for dx in range(-r, r + 1) for dy in range(-r, r + 1)])

    near = [(2 * cx + dx, 2 * cy + dy) for dx in range(-3, 4) for dy in range(-3, 4)]
    (fx, fy), s = best_shift(a, b, near)

    def refine(minus, centre, plus):
        # vertex of the parabola through three neighbouring scores
        denom = minus - 2 * centre + plus
        return 0.0 if denom == 0 else 0.5 * (minus - plus) / denom

    dx = fx + refine(s[(fx - 1, fy)], s[(fx, fy)], s[(fx + 1, fy)])
    dy = fy + refine(s[(fx, fy - 1)], s[(fx, fy)], s[(fx, fy + 1)])
    return float(dx), float(dy)


if __name__ == "__main__":
    for cam in ds.CAMERAS:
        bg = reference_background(cam)
        cv2.imwrite(os.path.join(ds.DATA_DIR, f"background_{cam}.png"), bg)
        print("saved", cam)