import numpy as np
from .native import lib


def highpass(x, sr, hz, order=4):
    return zero_phase(x, sr, hz, order, True)


def zero_phase(x, sr, hz, order, high):
    if not 0 < hz < sr/2 or not 1 <= order <= 128:
        raise ValueError("invalid Butterworth parameters")
    sos = np.empty(((order+1)//2, 6))
    zi = np.empty((len(sos), 2))
    lib.butterDesign(sos, zi, order, hz/sr, int(high))
    edge = 3 * (order + 1)
    x = np.asarray(x, dtype=np.float64)
    if len(x) <= edge or len(x)+2*edge >= 2**31:
        raise ValueError("invalid signal length for zero-phase filter")
    out = np.empty_like(x)
    for index in np.ndindex(x.shape[1:]):
        col = (slice(None), *index)
        v = x[col]
        a = np.concatenate((2*v[0]-v[edge:0:-1], v, 2*v[-1]-v[-2:-edge-2:-1]))
        for reverse in range(2):
            if len(sos) == 2:
                lib.pairedPass(a, sos, zi, len(a), reverse)
            else:
                lib.filterPass(a, sos, zi, len(a), len(sos), reverse)
        out[col] = a[edge:-edge]
    return out
