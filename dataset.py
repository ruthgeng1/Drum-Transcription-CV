import os
import cv2
import numpy as np

SIDE_VIDEO_DIR = "data/front"
FRONT_VIDEO_DIR = "data/side"
AUDIO_DIR = "data/audio"


ROOT = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(ROOT, "data")
RESULTS_DIR = os.path.join(ROOT, "results")
os.makedirs(RESULTS_DIR, exist_ok=True)
JSON_DIR = DEMO_DIR = FIGURES_DIR = SHEETS_DIR = RESULTS_DIR

FPS = 25
CAMERAS = ("side", "front")
INSTRUMENTS = ["hihat", "snare", "mid_tom", "low_tom", "crash", "ride"]

# ENST labels grouped into our six instruments (kick "bd" and cowbell "cb" are left out)
LABEL_TO_INSTRUMENT = {
    "chh": "hihat", "ohh": "hihat",
    "sd": "snare", "sd-": "snare", "rs": "snare", "cs": "snare",
    "mt": "mid_tom", "mtr": "mid_tom",
    "lt": "low_tom", "ltr": "low_tom",
    "c1": "crash",
    "rc2": "ride",
}


def video_path(name, camera):
    folder = SIDE_VIDEO_DIR if camera == "side" else FRONT_VIDEO_DIR
    return os.path.join(folder, name + ".mp4")


def audio_path(name):
    return os.path.join(AUDIO_DIR, "audio", "wet_mix", name + ".wav")


def track_names(subset="all"):
    """Stick recordings filmed by both cameras. subset: 'all', 'test' (phrases) or 'tune' (the rest)."""
    side = {f[:-4] for f in os.listdir(SIDE_VIDEO_DIR) if f.endswith("_sticks.mp4")}
    front = {f[:-4] for f in os.listdir(FRONT_VIDEO_DIR) if f.endswith("_sticks.mp4")}
    names = sorted(side & front)
    if subset == "test":
        return [n for n in names if "_phrase_" in n]
    if subset == "tune":
        return [n for n in names if "_phrase_" not in n]
    return names


def frame_count(name, camera):
    cap = cv2.VideoCapture(video_path(name, camera))
    return int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


def iter_frames(name, camera):
    cap = cv2.VideoCapture(video_path(name, camera))
    while True:
        ok, frame = cap.read()
        if not ok:
            return
        yield frame


def read_frames(name, camera, step=1, gray=False):
    frames = []
    for i, f in enumerate(iter_frames(name, camera)):
        if i % step == 0:
            frames.append(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) if gray else f)
    return frames


def load_labels(name):
    """All labelled hits as (time in s, ENST label)."""
    labels = []
    for line in open(os.path.join(AUDIO_DIR, "annotation", name + ".txt")):
        t, lab = line.split()[:2]
        labels.append((float(t), lab))
    return labels


def load_true_hits(name):
    """Labelled hits on our six instruments as (time, instrument)."""
    return [(t, LABEL_TO_INSTRUMENT[lab]) for t, lab in load_labels(name) if lab in LABEL_TO_INSTRUMENT]
