import numpy as np
import pytest
from slurpee import music, speakers, dereverb


@pytest.mark.parametrize("w", [1, 2, 5, 16, 33])
def test_fade(w):
    x = np.arange(13, dtype=float)
    padded = np.pad(x, (w//2, w-w//2))
    expected = np.convolve(padded, np.ones(w)/w, "valid")[:len(x)]
    np.testing.assert_allclose(speakers._ramp(x, 1, w), expected)


def test_notes():
    notes = np.array([(48,0,2,80,0),(60,0,1,90,0),(37,0,1,90,1)],
                     dtype=[(k,float) for k in ("pitch","start","end","velocity","is_drum")])
    pc, bass = music.note_profile(notes)
    assert pc.sum() == pc[0] == 250
    assert bass.sum() == bass[0] == 2
    notes["pitch"][0] = -1
    with pytest.raises(ValueError):
        music.note_profile(notes)


def test_silent_wpe():
    x = np.zeros((3,2,20), dtype=complex)
    np.testing.assert_array_equal(dereverb.wpe(x, 3, 2, 2), x)


def test_fast_tone():
    y = np.sin(440*2*np.pi*np.arange(44100)/22050)
    tuning, pc, _, _ = music.fast(y, 22050, 2048)
    assert abs(tuning) <= .02
    assert pc.mean(1).argmax() == 9


def test_cqt():
    librosa = pytest.importorskip("librosa")
    y = np.random.default_rng(4).normal(size=44100)
    expected = librosa.feature.chroma_cqt(y=y, sr=22050, hop_length=2048, tuning=.15)
    np.testing.assert_allclose(music.cqt(y, 22050, 2048, .15, 7), expected, atol=1e-10)
