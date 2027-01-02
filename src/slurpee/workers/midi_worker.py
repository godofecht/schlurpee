"""Runs in the 'music' env. usage: midi_worker.py in.wav out_dir min_velocity min_dur"""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slurpee.music import constant_q, load_audio
import numpy as np
import pretty_midi
from basic_pitch.inference import predict as predict_pitch

sys.path.insert(0, str(Path(__file__).parent))
from midi_cleanup import Note, clean_notes  # noqa: E402

src, out_dir, min_vel, min_dur = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
out_dir.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _flow import execute
from _audio import filter_notes


def predict():
    global pm, predictions
    with contextlib.redirect_stdout(io.StringIO()):
        _, pm, predictions = predict_pitch(src)


def raw(filename):
    pm.write(str(out_dir / filename))


def events(filename):
    with open(out_dir / filename, "w") as f:
        f.write("start,end,pitch,velocity\n")
        for start, end, pitch, amp, _ in predictions:
            f.write(f"{start:.3f},{end:.3f},{pitch},{int(round(127 * amp))}\n")


def spectrum(sr, hop):
    global db, fps
    y = load_audio(src, sr)
    db = 20 * np.log10(constant_q(y, sr, hop, 0.0, 7, bands=12) + 1e-6)
    fps = sr / hop


def clean(lo):
    global notes, kept, rejected
    notes = [Note(n.start, n.end, n.pitch, n.velocity) for n in filter_notes(pm.instruments, min_vel, min_dur)]
    kept, rejected = clean_notes(notes, db, fps, lo)


def write(filename):
    clean = pretty_midi.PrettyMIDI()
    inst = pretty_midi.Instrument(program=0, name="basic-pitch clean")
    inst.notes = [pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end) for n in kept]
    clean.instruments.append(inst)
    clean.write(str(out_dir / filename))


def dropped(filename):
    with open(out_dir / filename, "w") as f:
        f.write("start,pitch,velocity,reason\n")
        for n, why in rejected:
            f.write(f"{n.start:.3f},{n.pitch},{n.velocity},{why}\n")
    raw = sum(len(i.notes) for i in pm.instruments)
    print(f"midi: {raw} raw notes, {len(notes)} after velocity/length filter, {len(kept)} after attack check",
          file=sys.stderr)


execute("midiWorker", {
    "predict": predict,
    "raw": raw,
    "events": events,
    "spectrum": spectrum,
    "clean": clean,
    "write": write,
    "dropped": dropped,
})
