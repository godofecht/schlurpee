"""Build speaker stems: the original audio wherever one person talks; where voices overlap, the original
audio filtered by soft time-frequency masks taken from the separated tracks."""
from math import gcd

import numpy as np
from scipy.signal import resample_poly, windows
from scipy.fft import rfft, irfft

from slurpee.filters import highpass


def drop_short_turns(turns, min_dur):
    return [t for t in turns if t["end"] - t["start"] >= min_dur]


def _activity(turns, name, n, sr, pad):
    mask = np.zeros(n)
    for t in turns:
        if t["speaker"] == name:
            mask[max(0, int((t["start"] - pad) * sr)) : int((t["end"] + pad) * sr)] = 1.0
    return mask


def activities(turns, names, n, sr, pad, entry_pad=0.0):
    """0/1 activity per speaker. With entry_pad, a turn's start also reaches back up to entry_pad seconds,
    but only over samples where another speaker is active: diarization tends to mark a speaker who enters
    over someone else late, and there the extension turns the missed stretch into a (masked) overlap."""
    base = {k: _activity(turns, k, n, sr, pad) for k in names}
    act = {k: v.copy() for k, v in base.items()}
    if entry_pad > pad:
        for t in turns:
            k = t["speaker"]
            if k not in act:
                continue
            a, b = max(0, int((t["start"] - entry_pad) * sr)), max(0, int((t["start"] - pad) * sr))
            others = sum(v[a:b] for j, v in base.items() if j != k)
            act[k][a:b] = np.maximum(act[k][a:b], others > 0)
    return act


def _ramp(mask, sr, fade):
    """Moving average over `fade` seconds: turns each on/off step into a linear crossfade."""
    w = max(1, int(fade * sr))
    from .native import lib, vector
    x = vector(mask)
    if w >= 2**30:
        raise ValueError("invalid fade length")
    y = np.empty_like(x)
    lib.fadeMask(x, y, len(x), w)
    return y


def _to_rate(x, sr_in, sr_out, n):
    g = gcd(sr_in, sr_out)
    y = resample_poly(x, sr_out // g, sr_in // g)
    return np.pad(y, (0, max(0, n - len(y))))[:n]


def _regions(mask):
    edges = np.flatnonzero(np.diff(np.concatenate([[0], (mask > 0).astype(int), [0]])))
    return list(zip(edges[::2], edges[1::2]))


def _masked(original, estimates, sr, sep_sr):
    """Split `original` (n, ch) among `estimates` (list of (n,) at sr) with masks |S_k|^2 / sum |S_j|^2.
    Above the separator's band the mask is each frame's energy ratio in its top band (0.5-0.95 x Nyquist)."""
    nper = 2 ** int(round(np.log2(0.064 * sr)))
    from .native import lib
    n, channels = original.shape
    hop = nper // 4
    pad = nper // 2
    window = windows.hann(nper, sym=False)
    scale = window.sum()
    frames = 1 + (n+hop-1)//hop
    bins = pad+1
    if frames*nper >= 2**31 or len(estimates)*frames*bins >= 2**31:
        raise ValueError("mask too large")

    def spectrum(x):
        if x.shape != (n,):
            raise ValueError("expected aligned mono estimate")
        padded = np.pad(x, (pad, pad+(-n)%hop))
        return rfft(np.lib.stride_tricks.sliding_window_view(padded, nper)[::hop]*window)

    power = np.empty((len(estimates), bins, frames))
    for k, e in enumerate(estimates):
        z = spectrum(e)
        power[k] = ((z.real*z.real + z.imag*z.imag)/(scale*scale)).T
    f = np.fft.rfftfreq(nper, 1/sr)
    lo, hi = np.searchsorted(f, [0.25*sep_sr, 0.475*sep_sr])
    lib.masks(power, *power.shape, lo, hi)
    length = (frames-1)*hop+nper
    norm = np.zeros(length)
    for j in range(4):
        start = j*hop
        stop = start+frames*hop
        norm[start:stop].reshape(frames, hop)[:] += window[start:start+hop]**2
    out = [np.empty_like(original, dtype=float) for _ in estimates]
    for c in range(channels):
        z = spectrum(original[:, c])
        for dst, mask in zip(out, power):
            audio = irfft(z*mask.T, overwrite_x=True)
            acc = np.zeros(length)
            lib.overlapAdd(audio, window, acc, frames, nper, hop)
            dst[:, c] = acc[pad:pad+n]/norm[pad:pad+n]
    return out


def _guard_entries(active, base, est, sr, block=0.1, max_corr=0.95):
    """Drop entry-pad blocks where the entering speaker's separated track is silent (-30 dB against another
    active speaker's) or a copy of it: with one voice present the separator splits that voice across its outputs."""
    w = int(block * sr)
    for k in active:
        ext = (active[k] > 0) & (base[k] == 0)
        for i in range(0, len(ext), w):
            if not ext[i : i + w].any():
                continue
            for j in base:
                if j == k or not base[j][i : i + w].any():
                    continue
                x, y = est[k][i : i + w], est[j][i : i + w]
                silent = x @ x < 1e-3 * (y @ y)
                if silent or abs(x @ y) > max_corr * np.linalg.norm(x) * np.linalg.norm(y):
                    active[k][i : i + w][ext[i : i + w]] = 0
                    break
    return active


def plan_stems(original, sr, separated, sep_sr, turns, pad=0.1, entry_pad=1.0):
    """Activity per speaker (with guarded entry padding), gain-fitted separated estimates at sr, and the
    overlap regions (sample ranges where 2+ speakers are active)."""
    n = len(original)
    names = list(separated)
    base = activities(turns, names, n, sr, pad)
    count = sum(base.values())
    mono = original.mean(1)
    est = {}
    for k, sep in separated.items():
        s = highpass(_to_rate(sep, sep_sr, sr, n), sr, 60)
        solo = (base[k] > 0) & (count == 1)
        fit = solo if solo.any() else base[k] > 0
        est[k] = s * abs(mono[fit] @ s[fit]) / max(s[fit] @ s[fit], 1e-12)
    active = _guard_entries(activities(turns, names, n, sr, pad, entry_pad), base, est, sr)
    count = sum(active.values())
    return {"names": names, "active": active, "count": count, "est": est, "sep_sr": sep_sr,
            "regions": _regions(count > 1)}


def build_stems(original, sr, plan, fade=0.02, margin=0.25, overlap_est=None):
    """Stems from a plan. overlap_est: optional {region index: ({speaker: estimate at sr}, sep_sr)} to use
    instead of the plan's own estimates in those overlap regions."""
    n = len(original)
    names, active, count = plan["names"], plan["active"], plan["count"]
    overlap_audio = {k: np.zeros_like(original) for k in names}
    m = int(margin * sr)
    for i, (s0, e0) in enumerate(plan["regions"]):
        a, b = max(0, s0 - m), min(n, e0 + m)
        est, sep_sr = (overlap_est or {}).get(i, (plan["est"], plan["sep_sr"]))
        who = [k for k in names if active[k][s0:e0].any() and k in est]
        for k, y in zip(who, _masked(original[a:b], [est[k][a:b] for k in who], sr, sep_sr)):
            overlap_audio[k][a:b] = y
    return {k: original * _ramp(active[k] * (count == 1), sr, fade)[:, None]
            + overlap_audio[k] * _ramp(active[k] * (count > 1), sr, fade)[:, None] for k in names}


def hybrid_stems(original, sr, separated, sep_sr, turns, pad=0.1, fade=0.02, margin=0.25, entry_pad=1.0):
    """original: (n, channels) at sr. separated: {speaker: mono array at sep_sr}. Returns {speaker: (n, channels)}."""
    plan = plan_stems(original, sr, separated, sep_sr, turns, pad, entry_pad)
    return build_stems(original, sr, plan, fade, margin)
