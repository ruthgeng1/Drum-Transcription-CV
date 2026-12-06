import os
import json
import bisect
import numpy as np
import librosa

import dataset as ds


def detect_onsets(name):
    """Times (s) where a new sound starts (librosa's spectral-flux onset detector)."""
    y, sr = librosa.load(ds.audio_path(name), sr=44100, mono=True)
    return librosa.onset.onset_detect(y=y, sr=sr, hop_length=256, units="time")


def load_onsets(names):
    path = os.path.join(ds.RESULTS_DIR, "onsets.json")
    cache = json.load(open(path)) if os.path.exists(path) else {}
    missing = [n for n in names if n not in cache]
    for n in missing:
        cache[n] = [float(t) for t in detect_onsets(n)]
    if missing:
        json.dump(cache, open(path, "w"))
    return {n: np.array(cache[n]) for n in names}


def nearest_onset(onsets, t, window):
    """Index of the onset nearest to t, or None if none is within the window."""
    j = bisect.bisect_left(onsets, t)
    best = None
    for jj in (j - 1, j):
        if 0 <= jj < len(onsets) and abs(onsets[jj] - t) <= window:
            if best is None or abs(onsets[jj] - t) < abs(onsets[best] - t):
                best = jj
    return best


def confirm_hits(hits, onsets, window, offset=None):
    """Audio check: keep a visual hit only if a sound starts within the window; use the sound's time."""
    offset = offset or {}
    out = set()
    for h in hits:
        j = nearest_onset(onsets, h["t"] - offset.get(h["camera"], 0.0), window)
        if j is not None:
            out.add((round(float(onsets[j]), 4), h["k"]))
    return sorted(out)


def vote_hits(hits, onsets, window, weights, ratio, offset=None):
    """Audio check with voting: hits snapped to the same sound vote for their instrument.

    Each vote is weighted by how reliable that camera is for that instrument (from the tuning set).
    The winner is kept, and a second instrument if its score is >= ratio x the winner's (two hands).
    """
    offset = offset or {}
    groups = {}
    for h in hits:
        j = nearest_onset(onsets, h["t"] - offset.get(h["camera"], 0.0), window)
        if j is not None:
            groups.setdefault(j, []).append(h)
    out = []
    for j, group in groups.items():
        score = {}
        for h in group:
            score[h["k"]] = score.get(h["k"], 0.0) + weights[h["camera"]][h["k"]]
        ranked = sorted(score.items(), key=lambda kv: -kv[1])
        out.append((float(onsets[j]), ranked[0][0]))
        if len(ranked) > 1 and ranked[1][1] >= ratio * ranked[0][1]:
            out.append((float(onsets[j]), ranked[1][0]))
    return sorted(out)
