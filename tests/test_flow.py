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


@pytest.mark.parametrize("n", [1, 257, 10000, 131072])
def test_cepstrum_reuse(n):
    from slurpee.echo import real_cepstrum
    x = np.random.default_rng(n).normal(size=n)
    size = 1 << (n-1).bit_length()
    expected = np.fft.irfft(np.log(abs(np.fft.rfft(x, size))+1e-12), size)
    actual = real_cepstrum(x)
    real_cepstrum(np.zeros(n))
    np.testing.assert_allclose(actual, expected, atol=1e-11)


@pytest.mark.parametrize("order", [2, 3, 4, 6])
def test_biquads(order):
    from scipy.signal import butter, sosfiltfilt
    from slurpee.filters import highpass
    x = np.random.default_rng(order).normal(size=(32001, 2))
    expected = sosfiltfilt(butter(order, 60, "high", fs=16000, output="sos"), x, axis=0)
    np.testing.assert_allclose(highpass(x, 16000, 60, order), expected, atol=1e-11)


@pytest.mark.parametrize("n", [1024, 4097, 16019])
def test_overlap_normalization(n):
    x = np.random.default_rng(n).normal(size=(n, 2))
    outputs = speakers._masked(x, [x[:, 0], x[:, 1]], 16000, 8000)
    np.testing.assert_allclose(sum(outputs), x, atol=1e-11)


def test_shared_spectrum():
    librosa = pytest.importorskip("librosa")
    y = np.random.default_rng(3).normal(size=100001).astype("f")
    expected = (librosa.estimate_tuning(y=y, sr=22050),
                float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=22050)[0])[0]))
    assert music.tuning_tempo(y, 22050) == expected


@pytest.mark.parametrize("n", [1, 17, 1024])
def test_sisdr_tail(n):
    from slurpee.calibrate import _sisdr
    x, y = np.random.default_rng(n).normal(size=(2, n))
    g = (x@y)/(y@y)
    expected = 10*np.log10(np.sum((g*y)**2)/(np.sum((x-g*y)**2)+1e-20)+1e-20)
    np.testing.assert_allclose(_sisdr(x, y), expected, atol=1e-10)
