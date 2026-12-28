"""Clean up transcribed notes against the audio. numpy only, so midi_worker can import it inside its env.

`db` is a per-semitone level grid in dB (rows = MIDI pitch `lo` upward, columns = frames at `fps`),
e.g. a 12-bins-per-octave CQT. A note is real if its pitch gets louder at its onset.
"""
from dataclasses import dataclass, replace

import numpy as np

OVERTONE_INTERVALS = (12, 19, 24, 28)  # 2nd to 5th partial


@dataclass(frozen=True)
class Note:
    start: float
    end: float
    pitch: int
    velocity: int


def attack_gain(db, fps, lo, t, pitch):
    """dB rise at `pitch` from just before `t` to just after it."""
    row = pitch - lo
    if not 0 <= row < db.shape[0]:
        return np.inf  # outside the grid: no evidence either way, keep the note
    f = lambda s: min(db.shape[1] - 1, max(0, int(round(s * fps))))  # noqa: E731
    pre = db[row, f(t - 0.08):max(f(t - 0.01), f(t - 0.08) + 1)].mean()
    post = db[row, f(t + 0.02):max(f(t + 0.10), f(t + 0.02) + 1)].max()
    return post - pre


def clean_notes(notes, db, fps, lo, min_attack_db=6.0, ring_gap=0.35, same_onset=0.06):
    """Returns (kept, dropped). dropped is a list of (Note, reason).

    1. duplicate onset: the same pitch twice within `same_onset` s is one note
    2. re-trigger: no attack while the same string is still ringing, merged into the earlier note
    3. no attack: the pitch never gets louder at the onset (ring-over, sympathetic string, speech)
    4. overtone: 1 or 2 octaves (or a 12th / 17th) above a note struck at the same moment,
       quieter and shorter than it
    Same-pitch notes are then trimmed so they do not overlap.
    """
    notes = sorted(notes, key=lambda n: (n.start, n.pitch))
    gain = {i: attack_gain(db, fps, lo, n.start, n.pitch) for i, n in enumerate(notes)}
    alive = dict(enumerate(notes))
    dropped = []

    def drop(i, why):
        dropped.append((notes[i], why))
        del alive[i]

    def extend(i, end):
        alive[i] = replace(alive[i], end=max(alive[i].end, end))

    for i, n in enumerate(notes):
        if i not in alive:
            continue
        for j in range(i + 1, len(notes)):
            m = notes[j]
            if m.start - n.start > same_onset:
                break
            if j in alive and m.pitch == n.pitch:
                extend(i, m.end)
                drop(j, "duplicate onset")

    for i, n in enumerate(notes):
        if i not in alive or gain[i] >= min_attack_db:
            continue
        ringing = [k for k, m in alive.items()
                   if k < i and m.pitch == n.pitch and m.start < n.start - 0.03 and m.end > n.start - ring_gap]
        if ringing:
            k = max(ringing, key=lambda k: alive[k].start)
            extend(k, n.end)
            drop(i, f"re-trigger of {alive[k].start:.2f}")
        else:
            drop(i, "no attack")

    for i, n in list(alive.items()):
        under = [m for k, m in alive.items()
                 if k != i and abs(m.start - n.start) <= same_onset and n.pitch - m.pitch in OVERTONE_INTERVALS
                 and m.velocity > n.velocity and (m.end - m.start) > (n.end - n.start)]
        if under:
            drop(i, f"overtone of {under[0].pitch} at {under[0].start:.2f}")

    kept = sorted(alive.values(), key=lambda n: (n.start, n.pitch))
    for i, n in enumerate(kept):
        nxt = next((m for m in kept[i + 1:] if m.pitch == n.pitch), None)
        if nxt and n.end > nxt.start:
            kept[i] = replace(n, end=nxt.start)
    return kept, sorted(dropped, key=lambda d: d[0].start)
