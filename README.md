# Vision-Based Drum Hit Detection with Audio Verification
 
CSCI 3240U Computer Vision, Ontario Tech University
 
Classical computer vision detects drum hits in ENST-Drums video and names the instrument that was struck.
The audio is used only to confirm each visual hit and correct its time. On 17 test recordings (966 hits, 6 instruments), 
the final two-camera system reaches precision 0.48, recall 0.64 and F1 0.55.
 
## Setup
 
Requires Python 3 and `ffmpeg` (for the demo video).
 
```
pip install opencv-python numpy scipy librosa soundfile matplotlib verovio resvg-py
```
 
Place the ENST-Drums data (drummer 1) as follows:
 
```
Drum-Transcription/
├── data/
│   ├── side/                 side-camera videos
│   ├── front/                front-camera videos
│   ├── audio/
│   │   ├── annotation/       hit labels
│   │   └── audio/wet_mix/    audio recordings
│   ├── regions_side.json     instrument regions, side camera
│   └── regions_front.json    instrument regions, front camera (marked by hand)
├── results/                  everything the code writes
└── *.py, overview.ipynb
```
 
The folder paths are set at the top of `dataset.py`.
 
## Quick look
 
`overview.ipynb` walks through the whole pipeline, with every figure and result shown inline. It uses the saved files in `results/`, so it runs in a few minutes.
 
## Rebuilding everything
 
| Step | Command | Output (in `results/`) |
| --- | --- | --- |
| 1 | `python background.py` | median backgrounds |
| 2 | `python kit_regions.py` | `regions_*.png` |
| 3 | `python stick_tracking.py` (about 10 min per camera) | `tips_side.json`, `tips_front.json` |
| 4 | `python run_experiments.py` (about 15 min) | `results.json`, all scores |
| 5 | `python figure_reports.py` | report figures (`.pdf`, `.png`) |
| 6 | `python errors.py` | error breakdown of the final system |
| 7 | `python demo_video.py <recording>` | `demo_<recording>.mp4` |
| 8 | `python drum_sheet.py <recording>` | `sheet_<recording>.png`, `.svg`, `.musicxml` (opens in MuseScore) |
 
`<recording>` is a name such as `041_phrase_disco_complex_fast_sticks`.
 
## Files
 
| File | Contents |
| --- | --- |
| `dataset.py` | folder paths, recording lists, labels, frame reading |
| `background.py` | median backgrounds; camera shift by normalised cross-correlation |
| `kit_regions.py` | HSV segmentation, RANSAC ellipse fitting, instrument regions |
| `stick_tracking.py` | stick pixels, tip finding, frame-to-frame tracking |
| `hit_detection.py` | bounce and vanishing-tip hit rules |
| `audio_fusion.py` | onset detection, audio check, voting between cameras |
| `evaluation.py` | one-to-one matching, precision, recall, F1 |
| `run_experiments.py` | tuning and all experiments in the report |
| `figure_reports.py` | figures for the report |
| `errors.py` | splits final detections into correct, wrong instrument and extra |
| `demo_video.py` | demo video of both cameras with detected hits |
| `drum_sheet.py` | sheet music: true notes in black, detections in green, orange or red |
| `overview.ipynb` | notebook with the full pipeline and results |
| `dropped_experiments/` | approaches that did not work, kept for the report |
 
## Evaluation
 
The test set is the 17 phrase recordings (recording 036 is missing). The tuning set is two solos and four accompanied songs, used for every threshold choice and never for reporting results. A detection is correct if it names the right instrument within 50 ms of a labelled hit; each labelled hit is matched at most once.
 
## Data
 
ENST-Drums: O. Gillet and G. Richard, "ENST-Drums: An extensive audio-visual database for drum signals processing," Proc. ISMIR, 2006. The dataset is not included in this repository.
