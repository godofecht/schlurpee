"""Weighted prediction error (WPE) dereverberation, processed in overlapping blocks to bound memory."""

import numpy as np
from scipy.fft import rfft, irfft
from .native import lib, frames, window


def wpe(y, taps, delay, iterations, statistics_mode="full"):
    if min(taps, delay) < 1 or taps+delay >= 2**30 or statistics_mode != "full":
        raise ValueError("expected positive taps and delay, full statistics")
    y = np.ascontiguousarray(y, dtype=np.complex128)
    if y.size >= 2**30:
        raise ValueError("block too large")
    if y.size*taps >= 2**30 or not y.size:
        raise ValueError("invalid WPE history")
    rows = taps*y.shape[1]
    width = max(1, 2**17 // (rows*y.shape[2]))
    # Reuse the delayed history when it fits in 64 MiB.
    history = None
    if y.size*taps <= 2**22:
        history = np.zeros((len(y), rows, y.shape[2]), dtype=complex)
        lib.historyMatrix(y.view(float), history.view(float), *y.shape, taps, delay)
    x = y
    power = np.empty((y.shape[0], y.shape[2]))
    for _ in range(iterations):
        lib.inversePower(x.view(float), power, *x.shape)
        # Bound temporary weighted/conjugate spectra by processing adjacent bins.
        r = np.empty((len(y), rows, rows), complex)
        p = np.empty((len(y), rows, y.shape[1]), complex)
        for start in range(0, len(y), width):
            sl = slice(start, start+width)
            if history is None:
                h = np.zeros((len(y[sl]), rows, y.shape[2]), dtype=complex)
                lib.historyMatrix(y[sl].view(float), h.view(float), *y[sl].shape, taps, delay)
            else:
                h = history[sl]
            weighted, adjoint = np.empty_like(h), np.empty_like(h)
            lib.weightHistory(h.view(float), power[sl], weighted.view(float), adjoint.view(float), *h.shape)
            np.matmul(weighted, adjoint.swapaxes(-1,-2), out=r[sl])
            np.matmul(weighted, y[sl].conj().swapaxes(-1,-2), out=p[sl])
        try:
            g = np.linalg.solve(r, p)
        except np.linalg.LinAlgError:
            g = np.empty_like(p)
            for f in range(len(r)):
                try:
                    g[f] = np.linalg.solve(r[f], p[f])
                except np.linalg.LinAlgError:
                    g[f] = np.linalg.lstsq(r[f], p[f], rcond=None)[0]
        g = np.ascontiguousarray(g)
        x = y.copy()
        for src, dst, coeff in zip(y, x, g):
            lib.predict(src.view(float), dst.view(float), coeff.view(float), *src.shape, taps, delay)
    return x


def _params(sr):
    scale = max(1, round(sr / 16000))
    return 512 * scale, 128 * scale


def _wpe_block(x, size, shift, taps, delay, iterations):
    pad = size-shift
    count = 1+(len(x)+2*pad-size+shift-1)//shift
    w = window(size, True)
    synthesis = np.empty_like(w)
    lib.synthWindow(w, synthesis, size, shift)
    y = np.stack([rfft(frames(channel, w, shift, pad, count)).T for channel in x.T], axis=1)
    z = wpe(y, taps, delay, iterations)
    output = np.empty_like(x)
    for c in range(x.shape[1]):
        data = irfft(np.ascontiguousarray(z[:,c,:].T), overwrite_x=True)
        dst = np.zeros((count-1)*shift+size)
        lib.overlapAdd(data, synthesis, dst, count, size, shift)
        output[:,c] = dst[pad:pad+len(x)]
    return output


def dereverb(x, sr, taps=10, delay=3, iterations=3, block_s=20.0, overlap_s=1.0):
    """x: (samples, channels). Returns same shape with late reverb suppressed."""
    x = np.asarray(x, dtype=np.float64)
    size, shift = _params(sr)
    n, block, overlap = len(x), int(block_s * sr), int(overlap_s * sr)
    if not 0 <= overlap < block or x.ndim != 2 or block*x.shape[1] >= 2**30:
        raise ValueError("invalid block or overlap")
    out, weight = np.zeros(x.shape), np.zeros(n)
    start = 0
    while start < n:
        end = min(start + block, n)
        y = _wpe_block(x[start:end], size, shift, taps, delay, iterations)
        lib.crossBlock(np.ascontiguousarray(y), out[start:end], weight[start:end],
                       *y.shape, overlap, int(start == 0), int(end == n))
        if end == n:
            break
        start = end - overlap
    return out / np.maximum(weight, 1e-9)[:, None]
