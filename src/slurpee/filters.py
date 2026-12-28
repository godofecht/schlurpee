import numpy as np
from scipy.signal import butter, sosfilt_zi
from .native import lib


def highpass(x, sr, hz, order=4):
    sos = np.ascontiguousarray(butter(order, hz, "high", fs=sr, output="sos"))
    zi = np.ascontiguousarray(sosfilt_zi(sos))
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
