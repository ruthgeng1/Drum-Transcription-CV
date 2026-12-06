import bisect
import numpy as np

import dataset as ds


def match_pairs(detections, truth, tol):
    """One-to-one matching: each detection takes the nearest unused true hit of the same instrument within tol.

    Returns (index into detections, index into truth) pairs.
    """
    order = sorted(range(len(truth)), key=lambda i: truth[i])
    times = {}
    for i in order:
        t, k = truth[i]
        times.setdefault(k, []).append((t, i))
    used = set()
    pairs = []
    for d in sorted(range(len(detections)), key=lambda d: detections[d]):
        t, k = detections[d]
        ts = times.get(k)
        if not ts:
            continue
        j = bisect.bisect_left(ts, (t - tol, -1))
        best = None
        best_d = tol + 1e-9
        while j < len(ts) and ts[j][0] <= t + tol:
            u, i = ts[j]
            if i not in used and abs(u - t) <= best_d:
                best = i
                best_d = abs(u - t)
            j += 1
        if best is not None:
            used.add(best)
            pairs.append((d, best))
    return pairs


def count_matches(detections, truth, tol):
    return len(match_pairs(detections, truth, tol))


def prf(tp, n_detected, n_true):
    p = tp / n_detected if n_detected else 0.0
    r = tp / n_true if n_true else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def score(detections, truth, names, tol=0.05):
    """detections and truth: {track name: [(time, instrument)]}. Returns overall and per-instrument P, R, F1."""
    tp = nd = nt = 0
    per = {k: [0, 0, 0] for k in ds.INSTRUMENTS}
    for n in names:
        tp += count_matches(detections[n], truth[n], tol)
        nd += len(detections[n])
        nt += len(truth[n])
        for k in ds.INSTRUMENTS:
            d = [x for x in detections[n] if x[1] == k]
            g = [x for x in truth[n] if x[1] == k]
            per[k][0] += count_matches(d, g, tol)
            per[k][1] += len(d)
            per[k][2] += len(g)
    return {"prf": prf(tp, nd, nt), "detections": nd,
            "per_instrument": {k: prf(*v) for k, v in per.items()}}


def onset_scores(onsets, names, tol=0.05):
    """Audio-only baseline: onsets scored on timing alone against ALL labelled hits (incl. kick, cowbell)."""
    tp = nd = nt = 0
    for n in names:
        merged = []
        for t, _ in ds.load_labels(n):
            # hits closer than 30 ms (e.g. hi-hat + kick) are one audible onset
            if not merged or t - merged[-1] > 0.03:
                merged.append(t)
        truth = [(t, "x") for t in merged]
        det = [(t, "x") for t in onsets[n]]
        tp += count_matches(det, truth, tol)
        nd += len(det)
        nt += len(truth)
    return prf(tp, nd, nt)


def timing_errors(hits_by_track, truth, names):
    """Visual time minus the nearest true hit of the same instrument (within 150 ms)."""
    errors = []
    for n in names:
        for h in hits_by_track[n]:
            d = [h["t"] - u for u, k in truth[n] if k == h["k"] and abs(u - h["t"]) < 0.15]
            if d:
                errors.append(min(d, key=abs))
    return np.array(errors)
