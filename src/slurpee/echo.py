"""Discrete echo (slapback / delay) detection via real cepstrum, removal via inverse comb."""

import numpy as np


import threading
import pyfftw
from .native import lib, vector

_local = threading.local()


def _plans(n):
    # One workspace per thread. Replace on size changes, never cache audio results.
    if getattr(_local, "size", None) != n:
        x = pyfftw.empty_aligned(n, dtype="float64")
        z = pyfftw.empty_aligned(n//2+1, dtype="complex128")
        forward = pyfftw.FFTW(x, z, flags=("FFTW_ESTIMATE",))
        inverse = pyfftw.FFTW(z, x, direction="FFTW_BACKWARD", flags=("FFTW_ESTIMATE",))
        _local.plans = x, z, np.empty(z.size), forward, inverse
        _local.size = n
    return _local.plans


def real_cepstrum(x):
    x = vector(x)
    if not x.size:
        raise ValueError("empty signal")
    n = 1 << (len(x)-1).bit_length()
    buf, z, power, forward, inverse = _plans(n)
    buf[:x.size] = x
    buf[x.size:] = 0
    forward.execute()
    lib.logPower(z.view(float), power, power.size)
    z.real = power
    z.imag = 0
    inverse.execute()
    return buf / n


def detect_echo(x, sr, min_delay=0.02, max_delay=1.0, threshold=10.0, min_gain=0.1):
    """Return (delay_samples, gain) of the strongest discrete echo, or None.

    An echo x = s + a*s[n-d] adds a peak of height a/2 at quefrency d in the real cepstrum.
    """
    c = real_cepstrum(np.asarray(x, dtype=np.float64))
    lo, hi = int(min_delay * sr), min(int(max_delay * sr), len(x) // 2)
    region = c[lo:hi]
    k = int(np.argmax(region))
    floor = np.median(np.abs(region - np.median(region))) * 1.4826
    gain = float(2.0 * region[k])
    at_edge = k < 2 or k > len(region) - 3
    if at_edge or gain < min_gain or region[k] < threshold * floor:
        return None
    return lo + k, gain


def remove_echo(x, delay, gain):
    """Invert x = s + gain*s[n-delay] with y[n] = x[n] - gain*y[n-delay], in O(N) blocks."""
    x = vector(x)
    if not 0 < delay < 2**31:
        raise ValueError("invalid delay")
    y = np.empty_like(x)
    lib.inverseComb(x, y, len(x), delay, gain)
    return y
