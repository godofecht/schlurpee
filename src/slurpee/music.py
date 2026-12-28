import numpy as np
from scipy.fft import rfft
from .native import lib, vector


def classify(pc, bass):
    p, b = vector(pc), vector(bass)
    if p.size != 12 or b.size != 12:
        raise ValueError("expected 12 pitch classes")
    result = np.zeros(4)
    lib.modeIndex(p, b, vector([0, 2, 4, 5, 7, 9, 11]), result)
    return *map(int, result[:3]), float(result[3])


def cqt(y, sr, hop, tuning, octaves):
    import librosa
    data = np.ascontiguousarray(abs(librosa.cqt(y, sr=sr, hop_length=hop,
        n_bins=36*octaves, bins_per_octave=36, tuning=tuning)), dtype=float)
    if data.size >= 2**31:
        raise ValueError("CQT too large")
    out = np.zeros((12, data.shape[1]))
    lib.foldCqt(data, out, *data.shape)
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
    energy = np.sqrt(np.add.reduceat(np.square(y, dtype=float), np.arange(0, len(y), 512)))
    onset = vector(np.maximum(0, np.diff(energy)))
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
    """Share the 2048-point Hann analysis used by piptrack and mel onset strength."""
    import librosa
    magnitude = np.abs(librosa.stft(y, n_fft=2048, hop_length=512))
    tuning = float(librosa.estimate_tuning(S=magnitude, sr=sr))
    np.square(magnitude, out=magnitude)
    mel = librosa.feature.melspectrogram(S=magnitude, sr=sr)
    envelope = librosa.onset.onset_strength(S=librosa.power_to_db(mel), sr=sr, aggregate=np.median)
    tempo = librosa.beat.beat_track(onset_envelope=envelope, sr=sr)[0]
    return tuning, float(np.atleast_1d(tempo)[0])
