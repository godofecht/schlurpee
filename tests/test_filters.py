import numpy as np

from slurpee.filters import highpass

SR = 16000


def rms_db(x):
    return 10 * np.log10(np.mean(x**2))


def test_highpass_removes_dc_and_rumble_keeps_voice():
    t = np.arange(4 * SR) / SR
    voice = 0.3 * np.sin(2 * np.pi * 150 * t)
    rumble = 0.3 + 0.3 * np.sin(2 * np.pi * 15 * t)
    y = highpass(voice + rumble, SR, 60)
    mid = slice(SR, 3 * SR)
    assert abs(rms_db(y[mid]) - rms_db(voice[mid])) < 0.5
    assert abs(y[mid].mean()) < 1e-3
    assert rms_db(y[mid] - voice[mid]) < rms_db(voice[mid]) - 30
