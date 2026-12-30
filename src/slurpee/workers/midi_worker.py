"""Runs in the 'music' env. usage: midi_worker.py in.wav out_dir min_velocity min_dur"""
import contextlib
import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from slurpee.music import constant_q, load_audio
import numpy as np
import pretty_midi
from basic_pitch.inference import predict

sys.path.insert(0, str(Path(__file__).parent))
from midi_cleanup import Note, clean_notes  # noqa: E402

LO, N_PITCHES, SR, HOP = 24, 84, 16000, 64  # C1 to B7, 4 ms frames

src, out_dir, min_vel, min_dur = sys.argv[1], Path(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4])
out_dir.mkdir(parents=True, exist_ok=True)
with contextlib.redirect_stdout(io.StringIO()):
    _, pm, events = predict(src)
pm.write(str(out_dir / "raw.mid"))
with open(out_dir / "notes.csv", "w") as f:
    f.write("start,end,pitch,velocity\n")
    for start, end, pitch, amp, _ in events:
        f.write(f"{start:.3f},{end:.3f},{pitch},{int(round(127 * amp))}\n")

notes = [Note(n.start, n.end, n.pitch, n.velocity) for i in pm.instruments for n in i.notes
         if n.velocity >= min_vel and n.end - n.start >= min_dur]
y = load_audio(src, SR)
db = 20 * np.log10(constant_q(y, SR, HOP, 0.0, 7, bands=12) + 1e-6)
kept, dropped = clean_notes(notes, db, SR / HOP, LO)

clean = pretty_midi.PrettyMIDI()
inst = pretty_midi.Instrument(program=0, name="basic-pitch clean")
inst.notes = [pretty_midi.Note(velocity=n.velocity, pitch=n.pitch, start=n.start, end=n.end) for n in kept]
clean.instruments.append(inst)
clean.write(str(out_dir / "clean.mid"))
with open(out_dir / "clean_dropped.csv", "w") as f:
    f.write("start,pitch,velocity,reason\n")
    for n, why in dropped:
        f.write(f"{n.start:.3f},{n.pitch},{n.velocity},{why}\n")
raw = sum(len(i.notes) for i in pm.instruments)
print(f"midi: {raw} raw notes, {len(notes)} after velocity/length filter, {len(kept)} after attack check",
      file=sys.stderr)
