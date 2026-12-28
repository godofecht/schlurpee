import numpy as np
from scipy.fft import rfft
from .native import lib, vector, frames, window


def classify(pc, bass):
    p, b = vector(pc), vector(bass)
    if p.size != 12 or b.size != 12:
        raise ValueError("expected 12 pitch classes")
    result = np.zeros(4)
    lib.modeIndex(p, b, vector([0, 2, 4, 5, 7, 9, 11]), result)
    return *map(int, result[:3]), float(result[3])


def resampled(y, src, dst):
    import soxr
    if src == dst:
        return y
    count = int(np.ceil(len(y)*dst/src))
    audio = soxr.resample(y, src, dst, quality="HQ")
    if len(audio) < count:
        return np.pad(audio, (0, count-len(audio)))
    return audio[:count]


def load_audio(path, rate):
    import soundfile as sf
    y, sr = sf.read(path, always_2d=True, dtype="float32")
    return resampled(y.mean(axis=1), sr, rate)


def constant_q(y, sr, hop, tuning, octaves, bands=36):
    from scipy.fft import fft
    if not (1 <= octaves <= 10 and bands in (12, 36) and 0 < hop < 2**20
            and 2000 <= sr <= 384000 and abs(tuning) <= 1 and len(y)):
        raise ValueError("invalid CQT configuration")
    q = 1/np.tanh(np.log(2)/bands)
    top = 440*2**(-45/12+(octaves-1)+tuning/bands)
    cutoff = top*2**(1-1/bands)*(1+.75/q)
    if cutoff >= sr/2:
        raise ValueError("CQT above Nyquist")
    halvings = min(max(0, int(np.ceil(np.log2(sr/2/cutoff)))-2),
                   max(0, int(hop & -hop).bit_length()-octaves))
    factor = 2**halvings
    if factor > 1:
        y = resampled(y, factor, 1)
        y /= np.sqrt(1/factor)
        sr /= factor
        hop //= factor
    responses = []
    cache = {}
    for level in range(octaves):
        base = top/(2**level*sr)
        if base not in cache:
            n = 2**int(np.ceil(np.log2(q/base)))
            wavelets = np.zeros((bands, n), complex)
            lengths = np.empty(bands)
            lib.octaveBank(wavelets.view(float), lengths, n, bands, base, q)
            basis = wavelets.astype("complex64")
            basis *= lengths[:, None]/n
            bank = fft(basis)[:, :n//2+1]
            ordered = np.sort(abs(bank), axis=1)
            mass = np.cumsum(ordered, axis=1)
            indices = (mass >= .01*mass[:, -1:]).argmax(axis=1)
            threshold = ordered[np.arange(bands), indices].astype(float)**2*(1-1e-6)
            cache[base] = n, np.ascontiguousarray(bank, dtype=complex), lengths, threshold
        n, bank, lengths, threshold = cache[base]
        count = 1+len(y)//hop
        result = np.empty((bands, count))
        for start in range(0, count, 2048):
            length = min(count-start, 2048)
            offset = start*hop
            left = max(0, offset-n//2)
            block = frames(y[left:offset+length*hop+n], np.ones(n), hop, left+n//2-offset, length)
            z = np.ascontiguousarray(rfft(block).T)
            out = np.zeros((bands, length), complex)
            lib.projectOctave(z.view(float), bank.view(float), threshold, out.view(float), bands, length, len(z))
            result[:, start:start+length] = abs(out)/np.sqrt(lengths[:, None])
        responses.append(result)
        if level+1 < octaves and hop%2 == 0 and base*2**(-1/bands) <= .2:
            y = resampled(y, 2, 1)
            y /= np.sqrt(.5)
            hop //= 2
            sr /= 2
    width = min(v.shape[1] for v in responses)
    return np.concatenate([v[:, :width] for v in responses[::-1]])


def cqt(y, sr, hop, tuning, octaves):
    data = constant_q(y, sr, hop, tuning, octaves)
    if data.size >= 2**31:
        raise ValueError("CQT too large")
    out = np.zeros((12, data.shape[1]))
    lib.foldCqt(data, out, *data.shape)
    return out


def profile(chroma, start=0, end=None):
    x = np.ascontiguousarray(chroma, dtype=float)
    if x.ndim != 2 or x.shape[0] != 12 or x.size >= 2**31:
        raise ValueError("invalid chroma")
    lo, hi, _ = slice(start, end).indices(x.shape[1])
    out = np.zeros(12)
    if hi > lo:
        lib.profile(x, out, x.shape[1], lo, hi)
    return out


def fast(y, sr, hop):
    size = 8192
    window = np.hanning(size)
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(y, size//2), size)[::hop]
    hist = np.zeros(100)
    full, low = np.zeros((2, 12, len(frames)))
    tuning = 0.0
    for stage in range(2):
        for start in range(0, len(frames), 256):
            mag = abs(rfft(frames[start:start+256]*window))
            a, b = np.zeros((2, 12, len(mag)))
            lib.peaks(mag, hist, a, b, *mag.shape, sr/size, tuning)
            if stage:
                full[:, start:start+len(mag)] = a
                low[:, start:start+len(mag)] = b
        if not stage and hist.sum():
            tuning = (hist.argmax()-50)/100
    # Positive energy increments at 512-sample intervals.
    count = (len(y)+511)//512
    onset = np.zeros(count-1)
    lib.onsetEnergy(vector(y), onset, len(y), count)
    return tuning, full, low, lib.beatLag(onset, len(onset), sr/512)


def note_profile(notes):
    drum = notes["is_drum"] if "is_drum" in notes.dtype.names else np.zeros(len(notes))
    data = np.ascontiguousarray(np.column_stack((notes["pitch"], notes["end"]-notes["start"],
                                                 notes["velocity"], drum)), dtype=float)
    if data.shape != (len(notes), 4) or data.size >= 2**31 or not np.all(np.isfinite(data)):
        raise ValueError("invalid note data")
    if np.any((data[:, 0] < 0) | (data[:, 0] > 127)):
        raise ValueError("invalid MIDI pitch")
    pc, bass = np.zeros((2, 12))
    lib.noteProfile(data, pc, bass, len(notes))
    return pc, bass


def tuning_tempo(y, sr):
    from scipy.fft import irfft, next_fast_len
    if not 2000 <= sr <= 384000 or not len(y):
        raise ValueError("invalid audio")
    count = 1+len(y)//512
    # Retain only peaks between batches. Three prior frames cover onset differencing.
    levels = []
    onset = np.zeros(count)
    width = 2048
    w = window(width)
    for start in range(0, count, 2048):
        stop = min(start+2048, count)
        first = max(0, start-3)
        offset = first*512
        left = max(0, offset-1024)
        data = frames(y[left:stop*512+1024], w, 512, left+1024-offset, stop-first)
        mag = abs(rfft(data))
        local = np.zeros(len(data))
        lib.melOnset(mag, np.empty((len(data),128)), np.empty(128), local, *mag.shape, sr)
        onset[start:stop] = local[start-first:]
        current = mag[start-first:]
        peaks = np.empty((2, current.size//2+1))
        found = lib.pitchCandidates(current, *peaks, *current.shape, sr/2048)
        levels.append(peaks[:, :found].copy())
    level, freq = np.concatenate(levels, axis=1)
    if level.size >= 2**30:
        raise ValueError("too many spectral peaks")
    tuning = lib.pitchHistogram(level, freq, np.empty_like(level), np.zeros(100), len(level))
    if not onset.any():
        return tuning, 0.0
    size = int(8*sr/512)
    padded = np.pad(onset, size//2, mode="linear_ramp")
    fft_size = next_fast_len(2*size-1, real=True)
    sums = np.zeros(size)
    w = window(size)
    chunk = min(2048, 2**20//size)
    for start in range(0, count, chunk):
        length = min(count-start, chunk)
        data = frames(padded[start:start+length+size], w, 1, 0, length)
        spec = rfft(data, fft_size)
        ac = np.ascontiguousarray(irfft(abs(spec)**2, fft_size)[:, :size])
        lib.accumulateLags(ac, sums, length, size)
    return tuning, lib.tempoScore(sums, count, size, sr/512)
