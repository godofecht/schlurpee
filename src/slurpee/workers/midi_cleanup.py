"""Clean up transcribed notes against the audio. Flow supplies the attack and note decisions.

`db` is a per-semitone level grid in dB (rows = MIDI pitch `lo` upward, columns = frames at `fps`),
e.g. a 12-bins-per-octave CQT. A note is real if its pitch gets louder at its onset.
"""
from dataclasses import dataclass, replace

import numpy as np

from slurpee.native import lib


@dataclass(frozen=True)
class Note:
    start: float
    end: float
    pitch: int
    velocity: int


def _grid(db):
    data = np.ascontiguousarray(db, dtype=float)
    if data.ndim != 2 or not data.size or data.size >= 2**30:
        raise ValueError("invalid pitch grid")
    return data


def attack_gain(db, fps, lo, t, pitch):
    data = _grid(db)
    row = pitch-lo
    if not 0 <= row < len(data):
        return np.inf
    return lib.attackGain(data, row, data.shape[1], fps, t)


def clean_notes(notes, db, fps, lo, min_attack_db=6.0, ring_gap=0.35, same_onset=0.06):
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    if not notes:
        return [], []
    grid = _grid(db)
    x = np.array([(n.start, n.end, n.pitch, n.velocity) for n in notes], dtype=float)
    if x.size >= 2**30 or not np.isfinite(x).all() or not np.isfinite(fps) or not 0 < fps < 1e9:
        raise ValueError("invalid notes or frame rate")
    if not 0 <= lo <= 127 or np.any((x[:, 2] < 0) | (x[:, 2] > 127)):
        raise ValueError("invalid pitch")
    reasons, refs, ends = np.zeros((3, len(notes)))
    lib.cleanNotes(x, grid, reasons, refs, ends, len(notes), *grid.shape, lo,
                   fps, min_attack_db, ring_gap, same_onset)
    kept, dropped = [], []
    for note, code, ref, end in zip(notes, reasons, refs, ends):
        if code == 0:
            kept.append(replace(note, end=float(end)))
            continue
        parent = notes[int(ref)]
        why = {1: "duplicate onset", 2: "no attack",
               3: f"re-trigger of {parent.start:.2f}",
               4: f"overtone of {parent.pitch} at {parent.start:.2f}"}
        dropped.append((note, why[int(code)]))
    return kept, dropped
