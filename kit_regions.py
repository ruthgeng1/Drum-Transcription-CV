import os
import json
import cv2
import numpy as np

import dataset as ds
from background import load_reference

rng = np.random.default_rng(0)


def load_regions(camera):
    """Named instrument regions: [{'instrument', 'kind', 'ellipse': [(cx, cy), (w, h), angle]}]."""
    return json.load(open(os.path.join(ds.DATA_DIR, f"regions_{camera}.json")))


def ellipse_distance(pts, e):
    """Approximate distance (px) from each point to the ellipse outline."""
    (cx, cy), (w, h), ang = e
    a = w / 2
    b = h / 2
    t = np.deg2rad(ang)
    x = pts[:, 0] - cx
    y = pts[:, 1] - cy
    # rotate into the ellipse's own axes, then r = 1 on the outline
    u = x * np.cos(t) + y * np.sin(t)
    v = -x * np.sin(t) + y * np.cos(t)
    r = np.sqrt((u / a) ** 2 + (v / b) ** 2)
    return np.abs(r - 1) * (a + b) / 2


def ransac_ellipse(pts, iters=500, tol=3.0):
    """RANSAC: fit 6 random outline points, keep the fit most points agree with, refit on its inliers."""
    best = None
    best_inliers = None
    for _ in range(iters):
        sample = pts[rng.choice(len(pts), 6, replace=False)].astype(np.float32)
        try:
            e = cv2.fitEllipse(sample)
        except cv2.error:
            continue
        if min(e[1]) < 20 or max(e[1]) > 500:
            continue
        inliers = ellipse_distance(pts, e) < tol
        if best_inliers is None or inliers.sum() > best_inliers.sum():
            best = e
            best_inliers = inliers
    if best is None:
        return None, 0.0
    refit = cv2.fitEllipse(pts[best_inliers].astype(np.float32))
    return refit, float(best_inliers.mean())


def fill_ratio(mask, e):
    """Share of the ellipse interior covered by the mask."""
    inside = np.zeros_like(mask)
    cv2.ellipse(inside, e, 255, -1)
    return (mask[inside > 0] > 0).mean()


def clean_mask(mask):
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))


def fit_blobs(mask, min_inliers, min_fill, min_size=0):
    found = []
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    for c in contours:
        if cv2.contourArea(c) < 2000:
            continue
        e, inl = ransac_ellipse(c[:, 0, :])
        if e is None:
            continue
        ratio = min(e[1]) / max(e[1])
        fill = fill_ratio(mask, e)
        # reject fits to junk (wood, stands): too few agreeing points, hollow, or implausible shape
        if inl >= min_inliers and fill >= min_fill and 0.2 <= ratio <= 0.95 and max(e[1]) >= min_size:
            found.append(e)
    return found


def detect_side_regions(bg):
    """Drum heads (over-exposed, pale) and cymbals (gold) as ellipses in the side camera."""
    hsv = cv2.cvtColor(cv2.GaussianBlur(bg, (5, 5), 0), cv2.COLOR_BGR2HSV)
    H, S, V = [c.astype(int) for c in cv2.split(hsv)]

    head_mask = clean_mask((((V >= 245) & (S < 135)) * 255).astype(np.uint8))
    heads = fit_blobs(head_mask, min_inliers=0.6, min_fill=0.75)

    cym_mask = (((H >= 10) & (H <= 25) & (S >= 100) & (S <= 200) & (V >= 150)) * 255).astype(np.uint8)
    for (c, (w, h), a) in heads:
        # cut out the heads so a cymbal touching a drum becomes its own blob
        cv2.ellipse(cym_mask, (c, (w + 16, h + 16), a), 0, -1)
    cymbals = fit_blobs(clean_mask(cym_mask), min_inliers=0.4, min_fill=0.75, min_size=110)
    return heads, cymbals


def scaled(e, grow_w, grow_h=None, extra_h=0.0, shift=(0.0, 0.0)):
    (cx, cy), (w, h), a = e
    grow_h = grow_w if grow_h is None else grow_h
    return ((cx + shift[0], cy + shift[1]), (w * grow_w, h * grow_h + extra_h), a)


def kit_area(camera, regions, shape, shift=(0.0, 0.0)):
    """Where sticks are searched for: the regions, enlarged."""
    area = np.zeros(shape, np.uint8)
    for r in regions:
        if camera == "side":
            g = 1.25 if r["kind"] == "head" else 1.15
            e = scaled(r["ellipse"], g, shift=shift)
        else:
            # front view: sticks come down from above, so add height
            e = scaled(r["ellipse"], 1.3, 1.3, extra_h=40)
        cv2.ellipse(area, e, 1, -1)
    return area.astype(bool)


def normalised_distance(x, y, e):
    """< 1 inside the ellipse, 1 on its outline."""
    (cx, cy), (w, h), a = e
    t = np.deg2rad(a)
    u = (x - cx) * np.cos(t) + (y - cy) * np.sin(t)
    v = -(x - cx) * np.sin(t) + (y - cy) * np.cos(t)
    return np.sqrt((u / (w / 2)) ** 2 + (v / (h / 2)) ** 2)


def instrument_at(x, y, regions, shift=(0.0, 0.0), raised_low_tom=False):
    """Instrument whose (enlarged) region contains the point; overlaps go to the nearest centre."""
    best = None
    best_d = 1.0
    for r in regions:
        d = normalised_distance(x, y, scaled(r["ellipse"], 1.2, shift=shift))
        if d < best_d:
            best = r["instrument"]
            best_d = d
    if best is None and raised_low_tom:
        # the air just above the low tom's rim, where the tip is last seen before it goes behind the drum
        low = [r for r in regions if r["instrument"] == "low_tom"][0]
        (cx, cy), (w, h), a = scaled(low["ellipse"], 1.0, shift=shift)
        if normalised_distance(x, y, ((cx, cy - 0.5 * h), (w * 1.2, h * 1.2), a)) <= 1:
            best = "low_tom"
    return best


def draw_regions(img, regions, shift=(0.0, 0.0)):
    out = img.copy()
    for r in regions:
        e = scaled(r["ellipse"], 1.0, shift=shift)
        color = (0, 255, 0) if r["kind"] == "head" else (255, 0, 255)
        cv2.ellipse(out, e, color, 2)
        cx, cy = int(e[0][0]), int(e[0][1])
        cv2.putText(out, r["instrument"], (cx - 40, cy + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
    return out


if __name__ == "__main__":
    bg = load_reference("side")
    heads, cymbals = detect_side_regions(bg)
    print(len(heads), "heads,", len(cymbals), "cymbals found")
    for e in heads + cymbals:
        print("  centre", tuple(round(v) for v in e[0]), "axes", tuple(round(v) for v in e[1]))
    # names were assigned once by hand (dropped_experiments/region_contact_sheet.py) and saved in data/
    for cam in ds.CAMERAS:
        img = draw_regions(load_reference(cam), load_regions(cam))
        cv2.imwrite(os.path.join(ds.RESULTS_DIR, f"regions_{cam}.png"), img)
