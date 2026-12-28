"""Pick the overlap separator per recording. A calibration clip is cut from the recording itself (speaker A
alone, A and B together, B alone, from their solo stretches), both separators run on it, and the one that
separates it better is used for the real overlaps."""
import numpy as np
from .filters import zero_phase
from .native import lib, vector

from slurpee.speakers import _regions, activities

MARGIN_DB = 3.0  # SepFormer must win by this much: when it fails it leaks whole sentences into the other track
FLOOR_DB = 6.0  # ... and separate the clip at least this well (dry speech: 17-24 dB, reverberant: under 3 dB)


def calibration_clip(mono, sr, turns, max_s=6.0, min_s=2.0, pad=0.3):
    """{"clip", "truths": [a, b], "overlap": (start, end) s, "speakers": [k0, k1]}, or None if two speakers
    don't each have min_s seconds of solo speech."""
    names = sorted({t["speaker"] for t in turns})
    act = activities(turns, names, len(mono), sr, pad)
    count = sum(act.values())
    solo = {}
    for k in names:
        regs = _regions((act[k] > 0) & (count == 1))
        if regs:
            solo[k] = max(regs, key=lambda r: r[1] - r[0])
    pair = sorted(solo, key=lambda k: solo[k][1] - solo[k][0], reverse=True)[:2]
    if len(pair) < 2:
        return None
    L = min(int(max_s * sr), *(solo[k][1] - solo[k][0] for k in pair))
    if L < min_s * sr:
        return None
    h = L // 2
    a, b = (mono[solo[k][0] : solo[k][0] + L] for k in sorted(pair))
    ta, tb = np.concatenate([a, np.zeros(L - h)]), np.concatenate([np.zeros(h), b])
    return {"clip": ta + tb, "truths": [ta, tb], "overlap": (h / sr, L / sr), "speakers": sorted(pair)}


def _sisdr(est, ref):
    x, y = vector(est), vector(ref)
    if x.shape != y.shape:
        raise ValueError("length mismatch")
    return lib.siSdr(x, y, x.size)


def score(estimates, truths, mix, sr, overlap, band_hz=3800):
    """Best-permutation mean SI-SDR improvement over the mix, below band_hz (SepFormer's band), in the overlap."""
    def lowpass(x):
        return zero_phase(x, sr, band_hz, 8, False)
    sl = slice(int(overlap[0] * sr), int(overlap[1] * sr))
    e = [lowpass(x[: len(mix)])[sl] for x in estimates]
    t = [lowpass(x)[sl] for x in truths]
    m = lowpass(mix)[sl]
    signals = [vector(v) for v in (e[0], e[1], t[0], t[1], m)]
    if any(len(v) != len(m) for v in signals):
        raise ValueError("calibration lengths differ")
    return lib.permutationScore(*signals, len(m))


def choose(pyannote_db, sepformer_db, margin=MARGIN_DB, floor=FLOOR_DB):
    if pyannote_db is None or sepformer_db is None:
        return "pyannote"
    return "sepformer" if sepformer_db >= max(pyannote_db + margin, floor) else "pyannote"


def sepformer_excerpts(plan, n, sr, context=1.5):
    """[(start, end, [region indices])]: overlap regions plus context, neighbours merged so that one
    separator call covers them (its output order is only consistent within a call)."""
    c = int(context * sr)
    out = []
    for i, (s, e) in enumerate(plan["regions"]):
        a, b = max(0, s - c), min(n, e + c)
        if out and a <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], b), out[-1][2] + [i])
        else:
            out.append((a, b, [i]))
    return out


def assign_excerpt(plan, span, regions, outputs, mono):
    """Match a 2-output separation of mono[span] to the plan's two speakers (by correlation with the plan's
    estimates inside the regions) and scale both so they add up to the original (least squares).
    Returns {speaker: estimate over span}, or None when the regions don't hold exactly two speakers."""
    a, b = span
    who = sorted({k for i in regions for k in plan["names"] if plan["active"][k][slice(*plan["regions"][i])].any()})
    if len(who) != 2 or len(outputs) != 2:
        return None
    sel = np.zeros(b - a, bool)
    for i in regions:
        s, e = plan["regions"][i]
        sel[max(s, a) - a : min(e, b) - a] = True

    def corr(x, y):
        u, v = vector(x[sel]), vector(y[sel])
        return lib.similarity(u, v, len(u), 0)

    ref = [plan["est"][k][a:b] for k in who]
    straight = corr(outputs[0], ref[0]) + corr(outputs[1], ref[1])
    swapped = corr(outputs[1], ref[0]) + corr(outputs[0], ref[1])
    o = outputs if straight >= swapped else outputs[::-1]
    g = np.empty(2)
    if any(len(v) != b-a for v in (*o, mono[a:b])):
        raise ValueError("excerpt lengths differ")
    if not lib.pairGains(vector(o[0]), vector(o[1]), vector(mono[a:b]), g, b-a):
        g, *_ = np.linalg.lstsq(np.stack(o, 1), mono[a:b], rcond=None)
    return {who[0]: g[0] * o[0], who[1]: g[1] * o[1]}
