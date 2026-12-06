import os
import json
import itertools
import numpy as np

import dataset as ds
from kit_regions import load_regions
from stick_tracking import load_tips_cache, link_tracks
from hit_detection import bounce_hits, merge_same_stroke
from audio_fusion import load_onsets, confirm_hits, vote_hits
from evaluation import score, onset_scores, timing_errors, prf

DROPS = [4, 6, 8, 12]
WINDOWS = [0.06, 0.08, 0.10, 0.12, 0.14]
RATIOS = [0.0, 0.5, 0.8, 99.0]
VANISH_DROP = 10

TEST = ds.track_names("test")
TUNE = ds.track_names("tune")
ALL = TEST + TUNE
TRUTH = {n: ds.load_true_hits(n) for n in ALL}
ONSETS = load_onsets(ALL)
REGIONS = {c: load_regions(c) for c in ds.CAMERAS}
TIPS = {c: load_tips_cache(c) for c in ds.CAMERAS}
TRACKS = {c: {n: link_tracks(TIPS[c][n]["tips"]) for n in ALL} for c in ds.CAMERAS}

_hits = {}


def camera_hits(camera, n, drop, vanish=False, raised=False):
    key = (camera, n, drop, vanish, raised)
    if key not in _hits:
        _hits[key] = bounce_hits(TRACKS[camera][n], camera, REGIONS[camera], TIPS[camera][n]["shift"],
                                 drop, VANISH_DROP if vanish else None, raised)
    return _hits[key]


def unique(hits):
    return sorted({(round(h["t"], 4), h["k"]) for h in hits})


def fmt(p):
    return "P {:.2f}  R {:.2f}  F1 {:.2f}".format(*p)


# ---------------------------------------------------------------- side camera, report settings
def side_only(results):
    drop, window = 8, 0.08
    hits = {n: camera_hits("side", n, drop) for n in ALL}
    video = {n: unique(hits[n]) for n in ALL}
    fused = {n: confirm_hits(hits[n], ONSETS[n], window) for n in ALL}
    r = {
        "video_50": score(video, TRUTH, TEST, 0.05),
        "video_80": score(video, TRUTH, TEST, 0.08),
        "fused": score(fused, TRUTH, TEST, 0.05),
        "audio_onsets": onset_scores(ONSETS, TEST),
        "window_sweep": {},
    }
    for w in [0.02, 0.04, 0.06, 0.08, 0.10, 0.12]:
        f = {n: confirm_hits(hits[n], ONSETS[n], w) for n in TEST}
        r["window_sweep"][int(w * 1000)] = score(f, TRUTH, TEST)["prf"]
    results["side_only"] = r
    print("SIDE CAMERA, report settings (8 px, ±80 ms), test set")
    print("  video only, 50 ms :", fmt(r["video_50"]["prf"]), f"({r['video_50']['detections']} detections)")
    print("  video only, 80 ms :", fmt(r["video_80"]["prf"]))
    print("  with audio check  :", fmt(r["fused"]["prf"]), f"({r['fused']['detections']} detections)")
    print("  audio onsets only :", fmt(r["audio_onsets"]), "(timing only)")
    print("  per instrument (with audio):", ", ".join(f"{k} F1 {v[2]:.2f}" for k, v in r["fused"]["per_instrument"].items()))
    print("  fusion window:", ", ".join(f"±{w} ms {fmt(p)}" for w, p in r["window_sweep"].items()))


# ---------------------------------------------------------------- frame rate
def frame_rate(results):
    drop = 8
    out = {}
    for label, step, window in [("25 fps", 1, 0.08), ("12.5 fps", 2, 0.12)]:
        video, fused = {}, {}
        for n in TEST:
            tracks = link_tracks(TIPS["side"][n]["tips"][::step])
            hits = bounce_hits(tracks, "side", REGIONS["side"], TIPS["side"][n]["shift"], drop, fps=ds.FPS / step)
            video[n] = unique(hits)
            fused[n] = confirm_hits(hits, ONSETS[n], window)
        out[label] = {"video_80": score(video, TRUTH, TEST, 0.08)["prf"], "fused": score(fused, TRUTH, TEST)["prf"]}
        print(f"  {label:8s}: video only (80 ms) {fmt(out[label]['video_80'])} | with audio {fmt(out[label]['fused'])}")
    results["frame_rate"] = out


# ---------------------------------------------------------------- tuning helpers
def timing_offsets(drop, vanish, raised):
    return {c: float(np.median(timing_errors({n: camera_hits(c, n, drop[c], vanish, raised) for n in TUNE}, TRUTH, TUNE)))
            for c in ds.CAMERAS}


def camera_weights(drop, window, offset, vanish, raised):
    """Precision of each camera's instrument labels on the TUNING set (smoothed)."""
    w = {}
    for c in ds.CAMERAS:
        w[c] = {}
        det = {n: confirm_hits(merge_same_stroke(camera_hits(c, n, drop[c], vanish, raised)), ONSETS[n], window, offset)
               for n in TUNE}
        for k in ds.INSTRUMENTS:
            dk = {n: [x for x in det[n] if x[1] == k] for n in TUNE}
            tk = {n: [x for x in TRUTH[n] if x[1] == k] for n in TUNE}
            s = score(dk, tk, TUNE)
            tp = round(s["prf"][0] * s["detections"])
            w[c][k] = (tp + 1) / (s["detections"] + 2)
    return w


def detect(stage, names, drop, window, ratio=None, weights=None, offset=None):
    """Final detections for a stage (see STAGES)."""
    vanish = raised = stage >= 4
    out = {}
    for n in names:
        hits = []
        for c in ds.CAMERAS:
            h = camera_hits(c, n, drop[c], vanish, raised)
            hits += merge_same_stroke(h) if stage >= 1 else h
        if stage >= 2:
            out[n] = vote_hits(hits, ONSETS[n], window, weights, ratio, offset if stage >= 3 else None)
        else:
            out[n] = confirm_hits(hits, ONSETS[n], window)
    return out


STAGES = ["S0 both cameras", "S1 + merge same stroke", "S2 + vote per sound",
          "S3 + timing offset", "S4 + vanishing tip, raised low tom"]


# ---------------------------------------------------------------- single cameras, tuned
def single_cameras(results):
    out = {}
    for c in ds.CAMERAS:
        best = None
        for d, w in itertools.product(DROPS, WINDOWS):
            f = {n: confirm_hits(camera_hits(c, n, d), ONSETS[n], w) for n in TUNE}
            s = score(f, TRUTH, TUNE)["prf"][2]
            if best is None or s > best[0]:
                best = (s, d, w)
        _, d, w = best
        video = {n: unique(camera_hits(c, n, d)) for n in TEST}
        fused = {n: confirm_hits(camera_hits(c, n, d), ONSETS[n], w) for n in TEST}
        out[c] = {"drop": d, "window": w, "video_80": score(video, TRUTH, TEST, 0.08)["prf"],
                  "fused": score(fused, TRUTH, TEST)}
        print(f"  {c:5s} alone ({d} px, ±{int(w * 1000)} ms): video only (80 ms) {fmt(out[c]['video_80'])} | with audio {fmt(out[c]['fused']['prf'])}")
    results["single_cameras"] = out


# ---------------------------------------------------------------- both cameras, improvement stages
def stages(results):
    out = []
    for stage, label in enumerate(STAGES):
        best = None
        for ds_, df_, w in itertools.product(DROPS, DROPS, WINDOWS):
            drop = {"side": ds_, "front": df_}
            vanish = raised = stage >= 4
            if stage >= 2:
                off = timing_offsets(drop, vanish, raised) if stage >= 3 else None
                wts = camera_weights(drop, w, off, vanish, raised)
                for ratio in RATIOS:
                    s = score(detect(stage, TUNE, drop, w, ratio, wts, off), TRUTH, TUNE)["prf"][2]
                    if best is None or s > best[0]:
                        best = (s, drop, w, ratio, wts, off)
            else:
                s = score(detect(stage, TUNE, drop, w), TRUTH, TUNE)["prf"][2]
                if best is None or s > best[0]:
                    best = (s, drop, w, None, None, None)
        tune_f1, drop, w, ratio, wts, off = best
        test = score(detect(stage, TEST, drop, w, ratio, wts, off), TRUTH, TEST)
        out.append({"stage": label, "drop": drop, "window": w, "ratio": ratio, "weights": wts, "offset": off,
                    "tune_f1": tune_f1, "test": test})
        extra = f", ratio {ratio}" if ratio is not None else ""
        extra += f", offsets side {off['side'] * 1000:+.0f} / front {off['front'] * 1000:+.0f} ms" if off else ""
        print(f"  {label:36s} side {drop['side']} px, front {drop['front']} px, ±{int(w * 1000)} ms{extra}")
        print(f"  {'':36s} tuning F1 {tune_f1:.3f} | TEST {fmt(test['prf'])} ({test['detections']} detections)")
        print(f"  {'':36s} recall: " + ", ".join(f"{k} {v[1]:.2f}" for k, v in test["per_instrument"].items()))
    results["stages"] = out


if __name__ == "__main__":
    results = {}
    side_only(results)
    print("\nFRAME RATE (side, 8 px)")
    frame_rate(results)
    print("\nSINGLE CAMERAS, tuned on the tuning set")
    single_cameras(results)
    print("\nBOTH CAMERAS, improvements added one at a time (each tuned on the tuning set)")
    stages(results)
    errs = {c: timing_errors({n: camera_hits(c, n, 6 if c == "side" else 4) for n in TUNE}, TRUTH, TUNE) for c in ds.CAMERAS}
    results["timing_error_ms"] = {c: [float(np.percentile(e, q) * 1000) for q in (25, 50, 75)] for c, e in errs.items()}
    print("\nTIMING ERROR on the tuning set (visual minus true, ms; 25th / 50th / 75th percentile):",
          {c: [round(v) for v in x] for c, x in results["timing_error_ms"].items()})
    json.dump(results, open(os.path.join(ds.RESULTS_DIR, "results.json"), "w"), indent=1)
