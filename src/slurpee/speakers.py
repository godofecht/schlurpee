"""Build speaker stems: the original audio wherever one person talks; where voices overlap, the original
audio filtered by soft time-frequency masks taken from the separated tracks."""
from math import gcd

import numpy as np
from .native import lib, vector, window as make_window, frames as frame_signal
from scipy.fft import rfft, irfft

from slurpee.filters import highpass


def drop_short_turns(turns, min_dur):
    return [t for t in turns if t["end"] - t["start"] >= min_dur]


def activities(turns, names, n, sr, pad, entry_pad=0.0):
    """Expand entry padding only where another speaker is present."""
    if n < 0 or n*len(names) >= 2**30 or len(turns) >= 2**28:
        raise ValueError("invalid activity grid")
    indexes = {name: i for i, name in enumerate(names)}
    def sample(t):
        return min(n, max(0, int(t*sr)))
    events = np.array([(indexes[t["speaker"]], sample(t["start"]-pad),
                        sample(t["end"]+pad), sample(t["start"]-entry_pad))
                       for t in turns if t["speaker"] in indexes], dtype=float)
    active = np.zeros((len(names), n))
    lib.activityGrid(events, np.zeros_like(active), active, np.zeros(n), n, len(events))
    return dict(zip(names, active))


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
    x = vector(x)
    if min(sr_in, sr_out) <= 0 or not 0 <= n < 2**30:
        raise ValueError("invalid sample rate or target length")
    g = gcd(sr_in, sr_out)
    up, down = sr_out//g, sr_in//g
    rate = max(up, down)
    if rate > 1000000:
        raise ValueError("resampling ratio too large")
    out = np.zeros(n)
    m = min(n, (len(x)*up+down-1)//down)
    if rate == 1:
        out[:m] = x[:m]
    else:
        lib.changeRate(x, out, np.empty(20*rate+1), len(x), m, up, down, rate)
    return out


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
    window = make_window(nper)
    scale = window.sum()
    frames = 1 + (n+hop-1)//hop
    bins = pad+1
    if frames*nper >= 2**31 or len(estimates)*frames*bins >= 2**31:
        raise ValueError("mask too large")

    def spectrum(x):
        if x.shape != (n,):
            raise ValueError("expected aligned mono estimate")
        return rfft(frame_signal(x, window, hop, pad, frames))

    power = np.empty((len(estimates), bins, frames))
    for k, e in enumerate(estimates):
        z = spectrum(e)
        lib.powerBins(z.view(float), power[k], frames, bins, 1/(scale*scale))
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
                if len(x) != len(y):
                    raise ValueError("unaligned estimates")
                if lib.similarity(vector(x), vector(y), len(x), 1) > max_corr:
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
        lib.fitStem(s, vector(mono), vector(fit), n)
        est[k] = s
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
    result = {}
    src = np.ascontiguousarray(original, dtype=float)
    if src.size >= 2**30:
        raise ValueError("stem too large")
    for k in names:
        a = _ramp(active[k]*(count == 1), sr, fade)
        b = _ramp(active[k]*(count > 1), sr, fade)
        dst = np.empty_like(src)
        lib.mixStem(src, np.ascontiguousarray(overlap_audio[k], dtype=float), a, b, dst, *src.shape)
        result[k] = dst
    return result


def hybrid_stems(original, sr, separated, sep_sr, turns, pad=0.1, fade=0.02, margin=0.25, entry_pad=1.0):
    """original: (n, channels) at sr. separated: {speaker: mono array at sep_sr}. Returns {speaker: (n, channels)}."""
    plan = plan_stems(original, sr, separated, sep_sr, turns, pad, entry_pad)
    return build_stems(original, sr, plan, fade, margin)
