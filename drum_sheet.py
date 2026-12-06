import os
import sys
import json
import numpy as np
import librosa

import dataset as ds
from evaluation import match_pairs
from demo_video import final_hits

# position on the drum staff (display step, octave) and notehead, standard drum-kit notation
STAFF = {
    "crash": ("A", 5, "x"),
    "hihat": ("G", 5, "x"),
    "ride": ("F", 5, "x"),
    "mid_tom": ("E", 5, "normal"),
    "snare": ("C", 5, "normal"),
    "low_tom": ("A", 4, "normal"),
}
COLORS = {"true": "#000000", "correct": "#1E9E3A", "wrong_instrument": "#F08C00", "extra": "#D62728"}
TOL = 0.05
TYPES = {1: ("16th", False), 2: ("eighth", False), 3: ("eighth", True), 4: ("quarter", False)}


def sixteenth_grid(name, true_hits):
    """Times of every 16th note: beats from librosa's beat tracker, each split into four.

    The bar start is the beat offset that puts the most labelled snare hits on beats 2 and 4.
    """
    y, sr = librosa.load(ds.audio_path(name), sr=22050, mono=True)
    _, beats = librosa.beat.beat_track(y=y, sr=sr, units="time")
    step = np.median(np.diff(beats))
    # extend the beats to cover the whole clip
    before = np.arange(beats[0] - step, -step, -step)[::-1]
    after = np.arange(beats[-1] + step, len(y) / sr + step, step)
    beats = np.concatenate([before, beats, after])

    snares = [t for t, k in true_hits if k == "snare"]
    best_offset, best_score = 0, -1
    for offset in range(4):
        on_backbeat = 0
        for t in snares:
            b = int(np.argmin(np.abs(beats - t)))
            on_backbeat += (b - offset) % 4 in (1, 3)
        if on_backbeat > best_score:
            best_offset, best_score = offset, on_backbeat
    beats = beats[best_offset:]
    beats = beats[: len(beats) // 4 * 4 + 1]           # whole bars only (plus the closing beat)

    grid = []
    for a, b in zip(beats[:-1], beats[1:]):
        grid += list(a + (b - a) * np.arange(4) / 4)
    return np.array(grid), 60.0 / step


def label_detections(detected, truth):
    """Green = right instrument and time; orange = a real hit then, but another instrument; red = no real hit."""
    pairs = match_pairs(detected, truth, TOL)
    matched_det = {d for d, _ in pairs}
    matched_true = {i for _, i in pairs}
    events = []
    for d, (t, k) in enumerate(detected):
        if d in matched_det:
            events.append((t, k, "correct"))
        elif any(abs(u - t) <= TOL for u, _ in truth):
            events.append((t, k, "wrong_instrument"))
        else:
            events.append((t, k, "extra"))
    events += [(u, g, "true") for i, (u, g) in enumerate(truth) if i not in matched_true]
    return events


def notes_per_slot(events, grid):
    """{slot index: {instrument: colour}}; a detected note drawn on top replaces the black true note."""
    slots = {}
    for t, k, kind in events:
        s = int(np.argmin(np.abs(grid - t)))
        if abs(grid[s] - t) > (grid[1] - grid[0]):
            continue                                    # outside the bars shown
        cell = slots.setdefault(s, {})
        if k not in cell or cell[k] == "true":
            cell[k] = kind
    return slots


def beat_groups(slots, beat):
    """Split one beat (4 sixteenths) into rests and notes with their durations in sixteenths."""
    onsets = [i for i in range(4) if 4 * beat + i in slots]
    items = []
    if not onsets:
        return [("rest", 4, None)]
    if onsets[0] > 0:
        items.append(("rest", onsets[0], None))
    for j, i in enumerate(onsets):
        end = onsets[j + 1] if j + 1 < len(onsets) else 4
        items.append(("note", end - i, slots[4 * beat + i]))
    return items


def note_xml(kind, dur, chord, inst=None, color=None, beams=()):
    name, dot = TYPES[dur]
    x = [f'<note color="{color}">' if color else "<note>"]
    if chord:
        x.append("<chord/>")
    if kind == "rest":
        x.append("<rest/>")
    else:
        step, octave, _ = STAFF[inst]
        x.append(f"<unpitched><display-step>{step}</display-step><display-octave>{octave}</display-octave></unpitched>")
    x.append(f"<duration>{dur}</duration><voice>1</voice><type>{name}</type>")
    if dot:
        x.append("<dot/>")
    if kind == "note":
        x.append("<stem>up</stem>")
        x.append(f'<notehead color="{color}">{STAFF[inst][2]}</notehead>')
        for number, value in beams:
            x.append(f'<beam number="{number}">{value}</beam>')
    x.append("</note>")
    return "".join(x)


def beams_for(items):
    """Beam the notes of one beat together (second beam for sixteenths)."""
    notes = [i for i, it in enumerate(items) if it[0] == "note"]
    beams = {i: [] for i in range(len(items))}
    if len(notes) < 2 or items[notes[0]][1] == 4:
        return beams
    for n, i in enumerate(notes):
        beams[i].append((1, "begin" if n == 0 else "end" if n == len(notes) - 1 else "continue"))
        if items[i][1] == 1:
            prev16 = n > 0 and items[notes[n - 1]][1] == 1
            next16 = n + 1 < len(notes) and items[notes[n + 1]][1] == 1
            if prev16 and next16:
                beams[i].append((2, "continue"))
            elif next16:
                beams[i].append((2, "begin"))
            elif prev16:
                beams[i].append((2, "end"))
            else:
                beams[i].append((2, "forward hook" if n == 0 else "backward hook"))
    return beams


def musicxml(slots, n_bars, bpm, title):
    measures = []
    for m in range(n_bars):
        parts = [f'<measure number="{m + 1}">']
        if m == 0:
            parts.append("<attributes><divisions>4</divisions><time><beats>4</beats><beat-type>4</beat-type></time>"
                         "<clef><sign>percussion</sign></clef><staff-details><staff-lines>5</staff-lines></staff-details></attributes>")
        for b in range(4):
            items = beat_groups(slots, 4 * m + b)
            beams = beams_for(items)
            for i, (kind, dur, cell) in enumerate(items):
                if kind == "rest":
                    parts.append(note_xml("rest", dur, False))
                    continue
                for j, inst in enumerate(sorted(cell)):
                    parts.append(note_xml("note", dur, j > 0, inst, COLORS[cell[inst]], beams[i] if j == 0 else ()))
        parts.append("</measure>")
        measures.append("".join(parts))
    return ('<?xml version="1.0" encoding="UTF-8"?>'
            '<score-partwise version="3.1">'
            '<part-list><score-part id="P1"><part-name>Drums</part-name></score-part></part-list>'
            '<part id="P1">' + "".join(measures) + "</part></score-partwise>")


def render(xml, svg_path, png_path):
    import verovio
    import resvg_py
    tk = verovio.toolkit()
    tk.setOptions({"font": "Bravura", "pageWidth": 2100, "pageHeight": 2970, "scale": 45, "adjustPageHeight": True,
                   "breaks": "auto", "footer": "none", "header": "auto"})
    tk.loadData(xml)
    svg = tk.renderToSVG(1)
    open(svg_path, "w").write(svg)
    png = resvg_py.svg_to_bytes(svg_string=svg, width=1600, background="white")
    open(png_path, "wb").write(bytes(png))


def add_legend(png_path, counts, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch
    img = plt.imread(png_path)
    h, w = img.shape[:2]
    fig = plt.figure(figsize=(w / 100, h / 100 + 0.6), dpi=100)
    ax = fig.add_axes([0, 0.6 / (h / 100 + 0.6), 1, 1 - 0.6 / (h / 100 + 0.6)])
    ax.imshow(img)
    ax.axis("off")
    labels = [("true", "missed (true note, not detected)"), ("correct", "detected correctly"),
              ("wrong_instrument", "real hit, wrong instrument"), ("extra", "extra (no real hit)")]
    handles = [Patch(color=COLORS[k], label=f"{text}: {counts.get(k, 0)}") for k, text in labels]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=11)
    fig.suptitle(title, fontsize=14, y=0.98)
    fig.savefig(png_path, dpi=100)
    plt.close(fig)


def make_sheet(name):
    settings = json.load(open(os.path.join(ds.RESULTS_DIR, "results.json")))["stages"][-1]
    _, final = final_hits(name, settings)
    truth = ds.load_true_hits(name)
    grid, bpm = sixteenth_grid(name, truth)
    events = label_detections(final, truth)
    last = max(t for t, _, _ in events)
    n_bars = min(len(grid) // 16, int(np.argmin(np.abs(grid - last))) // 16 + 1)
    slots = notes_per_slot(events, grid[: n_bars * 16])

    counts = {}
    for _, _, kind in events:
        counts[kind] = counts.get(kind, 0) + 1
    title = name.replace("_sticks", "").replace("_", " ") + f"  (about {bpm:.0f} BPM)"
    xml = musicxml(slots, n_bars, bpm, title)

    base = os.path.join(ds.RESULTS_DIR, f"sheet_{name}")
    open(base + ".musicxml", "w").write(xml)
    render(xml, base + ".svg", base + ".png")
    add_legend(base + ".png", counts, title)
    print(f"wrote {base}.png / .svg / .musicxml: {n_bars} bars at {bpm:.0f} BPM;", counts)


if __name__ == "__main__":
    make_sheet(sys.argv[1] if len(sys.argv) > 1 else "040_phrase_disco_complex_medium_sticks")
