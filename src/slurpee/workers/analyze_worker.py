"""Runs in the 'music' env. usage: analyze_worker.py in.wav out.json [notes.csv]"""
import json
import sys

import librosa
import os
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slurpee.music import classify, cqt, fast
import numpy as np

NAMES = ["C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B"]
MODES = ["Ionian (major)", "Dorian", "Phrygian", "Lydian", "Mixolydian", "Aeolian (minor)", "Locrian"]
from slurpee.music import note_profile


def mode_guess(pc, bass):
    tonic, idx, parent, outside = classify(pc, bass)
    mode = MODES[idx]
    return {"tonic": NAMES[tonic], "mode": mode, "parent_major": NAMES[parent], "out_of_scale_weight": round(outside, 3)}


src, out = sys.argv[1], sys.argv[2]
y, sr = librosa.load(src, sr=22050, mono=True)
hop = 2048
if os.getenv("SCHLURPEE_FAST") == "1":
    tuning, chroma, low, tempo = fast(y, sr, hop)
else:
    tuning = float(librosa.estimate_tuning(y=y, sr=sr))
    chroma = cqt(y, sr, hop, tuning, 7)
    low = cqt(y, sr, hop, tuning, 3)
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=sr)[0])[0])
pc, bass = chroma.mean(1), low.mean(1)
pc_n, bass_n = pc / max(pc.max(), 1e-20), bass / max(bass.max(), 1e-20)

if len(sys.argv) > 3:
    notes = np.genfromtxt(sys.argv[3], delimiter=",", names=True)
    pc_midi, bass_midi = note_profile(np.atleast_1d(notes))
    if pc_midi.sum() > 0:
        pc_n = pc_midi / pc_midi.max()
        bass_n = bass_midi / max(bass_midi.max(), 1e-9)

step = 30
sections = []
for s in range(0, int(len(y) / sr), step):
    p = chroma[:, int(s * sr / hop) : int((s + step) * sr / hop)].mean(1)
    sections.append({"start": s, "top": [NAMES[i] for i in np.argsort(-p)[:7]]})

result = {
    "duration_s": round(len(y) / sr, 2),
    "tuning_cents": round(100 * tuning, 1),
    "a4_hz": round(440 * 2 ** (tuning / 12), 2),
    "tempo_bpm": round(tempo, 1),
    "pitch_classes": {NAMES[i]: round(float(pc_n[i]), 3) for i in np.argsort(-pc_n)},
    "bass": {NAMES[i]: round(float(bass_n[i]), 3) for i in np.argsort(-bass_n)[:5]},
    "key": mode_guess(pc_n, bass_n),
    "sections_30s": sections,
}
json.dump(result, open(out, "w"), indent=1)
print(json.dumps(result["key"]), file=sys.stderr)
