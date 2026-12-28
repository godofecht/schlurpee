import numpy as np

from slurpee.workers.midi_cleanup import Note, clean_notes

FPS = 100.0
LO = 36


def level_grid(seconds=6.0, n_pitches=60, floor=-80.0):
    return np.full((n_pitches, int(seconds * FPS)), floor)


def pluck(db, t, pitch, peak=-10.0, decay_db_per_s=6.0, until=None):
    """Write a plucked-string envelope for `pitch` starting at t (s): jump to `peak`, then decay."""
    f0 = int(t * FPS)
    f1 = db.shape[1] if until is None else int(until * FPS)
    tt = np.arange(f1 - f0) / FPS
    db[pitch - LO, f0:f1] = np.maximum(db[pitch - LO, f0:f1], peak - decay_db_per_s * tt)


def run(notes, db):
    return clean_notes(notes, db, FPS, LO)


def test_keeps_real_attacks():
    db = level_grid()
    pluck(db, 0.5, 55)
    pluck(db, 1.0, 59)
    notes = [Note(0.5, 2.0, 55, 80), Note(1.0, 1.5, 59, 70)]
    kept, dropped = run(notes, db)
    assert [(n.pitch, n.start) for n in kept] == [(55, 0.5), (59, 1.0)]
    assert dropped == []


def test_merges_retrigger_of_ringing_string():
    db = level_grid()
    pluck(db, 0.5, 55)
    notes = [Note(0.5, 1.4, 55, 80), Note(1.5, 2.5, 55, 60)]
    kept, dropped = run(notes, db)
    assert len(kept) == 1
    assert kept[0].start == 0.5 and kept[0].end == 2.5
    assert dropped[0][1].startswith("re-trigger")


def test_keeps_real_repluck_of_same_string():
    db = level_grid()
    pluck(db, 0.5, 55, until=1.5)
    db[55 - LO, int(1.45 * FPS):int(1.5 * FPS)] = -40.0  # damped, then struck again
    pluck(db, 1.5, 55)
    notes = [Note(0.5, 1.45, 55, 80), Note(1.5, 2.5, 55, 80)]
    kept, _ = run(notes, db)
    assert len(kept) == 2


def test_drops_note_with_no_attack():
    db = level_grid()
    db[57 - LO, :] = -30.0  # steady sympathetic ring, never struck
    kept, dropped = run([Note(2.0, 2.5, 57, 50)], db)
    assert kept == []
    assert dropped[0][1] == "no attack"


def test_drops_octave_overtone_of_note_struck_with_it():
    db = level_grid()
    pluck(db, 1.0, 55)
    pluck(db, 1.0, 67, peak=-14.0, decay_db_per_s=20.0)  # G3's 2nd partial
    notes = [Note(1.0, 3.0, 55, 81), Note(1.0, 1.25, 67, 66)]
    kept, dropped = run(notes, db)
    assert [n.pitch for n in kept] == [55]
    assert dropped[0][1].startswith("overtone")


def test_keeps_octave_that_outlasts_the_lower_note():
    db = level_grid()
    pluck(db, 1.0, 55)
    pluck(db, 1.0, 67)
    notes = [Note(1.0, 1.6, 55, 81), Note(1.0, 2.5, 67, 66)]
    kept, _ = run(notes, db)
    assert len(kept) == 2


def test_merges_duplicate_onset():
    db = level_grid()
    pluck(db, 1.0, 62)
    notes = [Note(1.0, 1.3, 62, 70), Note(1.03, 1.8, 62, 60)]
    kept, dropped = run(notes, db)
    assert len(kept) == 1 and kept[0].end == 1.8
    assert dropped[0][1] == "duplicate onset"


def test_same_pitch_notes_do_not_overlap():
    db = level_grid()
    pluck(db, 0.5, 55, until=1.5)
    db[55 - LO, int(1.45 * FPS):int(1.5 * FPS)] = -40.0
    pluck(db, 1.5, 55)
    notes = [Note(0.5, 2.0, 55, 80), Note(1.5, 2.5, 55, 80)]
    kept, _ = run(notes, db)
    assert kept[0].end <= kept[1].start
