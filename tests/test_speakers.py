import numpy as np

from slurpee.speakers import hybrid_stems

SR, SEP_SR = 48000, 16000


def tone(f, seconds, sr, amp=0.3):
    return amp * np.sin(2 * np.pi * f * np.arange(int(seconds * sr)) / sr)


def scene():
    """A talks 0-4 s, B talks 3-7 s (overlap 3-4 s), 8 s total. Original is stereo at 48 kHz."""
    a, b = np.zeros(8 * SR), np.zeros(8 * SR)
    a[: 4 * SR] = tone(200, 4, SR)
    b[3 * SR : 7 * SR] = tone(330, 4, SR)
    original = np.stack([a + b, 0.5 * (a + b)], 1)
    turns = [{"start": 0.0, "end": 4.0, "speaker": "speaker1"}, {"start": 3.0, "end": 7.0, "speaker": "speaker2"}]
    # separated tracks: 16 kHz mono, polarity-flipped and scaled, as pyannote can return them
    sep = {"speaker1": -0.4 * a[::3], "speaker2": 2.0 * b[::3]}
    return a, b, original, turns, sep


def test_solo_parts_are_the_original_audio():
    a, b, original, turns, sep = scene()
    stems = hybrid_stems(original, SR, sep, SEP_SR, turns)
    s1, s2 = stems["speaker1"], stems["speaker2"]
    assert s1.shape == original.shape
    solo_a, solo_b = slice(int(0.2 * SR), int(2.8 * SR)), slice(int(4.2 * SR), int(6.8 * SR))
    assert np.allclose(s1[solo_a], original[solo_a])
    assert np.allclose(s2[solo_b], original[solo_b])
    assert np.abs(s1[solo_b]).max() == 0 and np.abs(s2[solo_a]).max() == 0


def test_overlap_uses_separated_audio_matched_to_original_level_and_polarity():
    a, b, original, turns, sep = scene()
    stems = hybrid_stems(original, SR, sep, SEP_SR, turns)
    ov = slice(int(3.2 * SR), int(3.8 * SR))
    err = stems["speaker1"][ov, 0] - a[ov]
    assert 10 * np.log10(np.mean(err**2) / np.mean(a[ov] ** 2)) < -30
    assert np.allclose(stems["speaker1"][ov, 1], 0.5 * stems["speaker1"][ov, 0], atol=1e-3)


def test_switches_are_crossfaded_not_stepped():
    a, b, original, turns, sep = scene()
    s1 = hybrid_stems(original, SR, sep, SEP_SR, turns)["speaker1"][:, 0]
    assert np.abs(np.diff(s1)).max() < 0.05


def test_drop_short_turns_removes_blips():
    from slurpee.speakers import drop_short_turns

    turns = [
        {"start": 0.0, "end": 7.96, "speaker": "speaker1"},
        {"start": 9.68, "end": 9.688, "speaker": "speaker1"},
        {"start": 4.07, "end": 11.8, "speaker": "speaker2"},
    ]
    assert [t["start"] for t in drop_short_turns(turns, 0.1)] == [0.0, 4.07]


def test_overlap_above_the_separator_band_follows_the_top_band_not_the_low_band():
    """A has a 12 kHz component (above the 16 kHz separator's band) that rides with its 6 kHz one;
    B is a low tone as loud as A's. In the overlap, the 12 kHz must go to A only."""
    a, b = np.zeros(8 * SR), np.zeros(8 * SR)
    a[: 4 * SR] = tone(200, 4, SR) + tone(6000, 4, SR, 0.1) + tone(12000, 4, SR, 0.1)
    b[3 * SR : 7 * SR] = tone(330, 4, SR)
    original = (a + b)[:, None]
    turns = [{"start": 0.0, "end": 4.0, "speaker": "speaker1"}, {"start": 3.0, "end": 7.0, "speaker": "speaker2"}]
    lowpass = lambda x: np.fft.irfft(np.fft.rfft(x) * (np.fft.rfftfreq(len(x), 1 / SR) < 7900), len(x))  # noqa: E731
    sep = {"speaker1": lowpass(a)[::3], "speaker2": b[::3]}
    stems = hybrid_stems(original, SR, sep, SEP_SR, turns)
    ov = slice(int(3.2 * SR), int(3.8 * SR))

    def level_12k(x):
        spec = np.abs(np.fft.rfft(x[ov, 0] * np.hanning(len(x[ov]))))
        f = np.fft.rfftfreq(len(x[ov]), 1 / SR)
        return 20 * np.log10(spec[(f > 11900) & (f < 12100)].max() + 1e-12)

    assert level_12k(stems["speaker1"]) - level_12k(original) > -1
    assert level_12k(stems["speaker2"]) - level_12k(original) < -20


def test_entry_pad_extends_a_turn_start_only_over_another_speakers_turn():
    from slurpee.speakers import activities

    sr = 100
    turns = [
        {"start": 0.0, "end": 4.0, "speaker": "speaker1"},
        {"start": 3.0, "end": 5.0, "speaker": "speaker2"},  # enters while speaker1 talks
        {"start": 7.0, "end": 8.0, "speaker": "speaker2"},  # enters after silence
    ]
    act = activities(turns, ["speaker1", "speaker2"], 9 * sr, sr, pad=0.1, entry_pad=1.0)
    s2 = act["speaker2"]
    assert s2[int(2.0 * sr)] == 1 and s2[int(1.8 * sr)] == 0
    assert s2[int(6.95 * sr)] == 1 and s2[int(6.5 * sr)] == 0
    assert act["speaker1"][int(4.5 * sr)] == 0


def test_entry_pad_is_skipped_where_the_separated_track_just_copies_the_other_voice():
    a, b, original, turns, sep = scene()
    turns = [{"start": 0.0, "end": 4.0, "speaker": "speaker1"}, {"start": 3.0, "end": 7.0, "speaker": "speaker2"}]
    pre = slice(int(2.3 * SR), int(2.8 * SR))  # inside the entry pad, before speaker2's turn
    copy = dict(sep, speaker2=sep["speaker2"] + 0.5 * sep["speaker1"] * (np.arange(len(sep["speaker1"])) < 3 * SEP_SR))
    s2 = hybrid_stems(original, SR, copy, SEP_SR, turns, entry_pad=1.0)["speaker2"]
    assert np.abs(s2[pre]).max() == 0
    real = dict(sep, speaker2=sep["speaker2"] + np.concatenate([np.zeros(2 * SEP_SR), 0.3 * np.sin(2 * np.pi * 330 * np.arange(SEP_SR) / SEP_SR), np.zeros(len(sep["speaker1"]) - 3 * SEP_SR)]))
    s2 = hybrid_stems(original, SR, real, SEP_SR, turns, entry_pad=1.0)["speaker2"]
    assert np.abs(s2[pre]).max() > 0
