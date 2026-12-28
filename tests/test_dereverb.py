import numpy as np
from scipy.signal import lfilter

from slurpee.dereverb import dereverb

SR = 16000


def comb(x, d, g):
    a = np.zeros(d + 1)
    a[0], a[d] = 1, -g
    return lfilter([1], a, x)


def window_db(x, a, b):
    return 10 * np.log10(np.sum(np.concatenate([x[k * SR + a : k * SR + b] for k in range(1, 5)]) ** 2))


def test_dereverb_cuts_late_tail_and_keeps_direct_sound():
    rng = np.random.default_rng(0)
    dry = np.zeros(SR * 6)
    for k in range(6):
        dry[k * SR : k * SR + 1600] = rng.standard_normal(1600)
    wet = np.stack([sum(comb(dry, d, 0.8) for d in ds) for ds in ((487, 613, 701), (523, 659, 743))], 1)
    out = dereverb(wet, SR)
    assert window_db(out, 3200, 8000) < window_db(wet, 3200, 8000) - 5
    assert abs(window_db(out, 0, 1600) - window_db(wet, 0, 1600)) < 1.5
