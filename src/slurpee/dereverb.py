"""Weighted prediction error (WPE) dereverberation, processed in overlapping blocks to bound memory."""

import numpy as np
from nara_wpe.utils import istft, stft
from nara_wpe.wpe import build_y_tilde
from .native import lib


def wpe(y, taps, delay, iterations, statistics_mode="full"):
    if min(taps, delay) < 1 or taps+delay >= 2**30 or statistics_mode != "full":
        raise ValueError("expected positive taps and delay, full statistics")
    y = np.ascontiguousarray(y, dtype=np.complex128)
    if y.size >= 2**30:
        raise ValueError("block too large")
    history = build_y_tilde(y, taps, delay)
    x = y
    power = np.empty((y.shape[0], y.shape[2]))
    for _ in range(iterations):
        lib.inversePower(x.view(float), power, *x.shape)
        # Bound temporary weighted/conjugate spectra by processing adjacent bins.
        width = max(1, 2**18 // (history.shape[1]*history.shape[2]))
        r = np.empty((len(y), history.shape[1], history.shape[1]), complex)
        p = np.empty((len(y), history.shape[1], y.shape[1]), complex)
        for start in range(0, len(y), width):
            sl = slice(start, start+width)
            h = history[sl]
            weighted = h * power[sl, None, :]
            np.matmul(weighted, h.conj().swapaxes(-1,-2), out=r[sl])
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
    Y = stft(x.T, size=size, shift=shift).transpose(2, 0, 1)
    Z = wpe(Y, taps=taps, delay=delay, iterations=iterations, statistics_mode="full")
    return istft(Z.transpose(1, 2, 0), size=size, shift=shift).T[: len(x)]


def dereverb(x, sr, taps=10, delay=3, iterations=3, block_s=20.0, overlap_s=1.0):
    """x: (samples, channels). Returns same shape with late reverb suppressed."""
    x = np.asarray(x, dtype=np.float64)
    size, shift = _params(sr)
    n, block, overlap = len(x), int(block_s * sr), int(overlap_s * sr)
    out, weight = np.zeros_like(x), np.zeros(n)
    ramp = np.linspace(0, 1, overlap)
    start = 0
    while start < n:
        end = min(start + block, n)
        y = _wpe_block(x[start:end], size, shift, taps, delay, iterations)
        y = np.pad(y, ((0, end - start - len(y)), (0, 0)))
        w = np.ones(end - start)
        if start > 0:
            w[:overlap] = ramp[: len(w)]
        if end < n:
            w[-overlap:] = np.minimum(w[-overlap:], ramp[::-1])
        out[start:end] += y * w[:, None]
        weight[start:end] += w
        if end == n:
            break
        start = end - overlap
    return out / np.maximum(weight, 1e-9)[:, None]
