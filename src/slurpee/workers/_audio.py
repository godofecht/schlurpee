import ctypes as ct
import numpy as np
from _flow import lib

def vector(dtype):
    return np.ctypeslib.ndpointer(dtype, ndim=1, flags="C_CONTIGUOUS,ALIGNED")


f32 = vector(np.float32)
i32 = ct.c_int32
lib.workerMono.argtypes = [f32, f32, i32, i32]
lib.speakerStem.argtypes = [f32, f32, i32, i32]
lib.midiFilter.argtypes = [vector(np.float64), vector(np.int32), i32, i32, ct.c_double]
lib.workerMono.restype = lib.speakerStem.restype = lib.midiFilter.restype = None


def mono(data):
    frames, channels = data.shape
    if not 0 < channels < 2**31 or data.size >= 2**31:
        raise ValueError("invalid input dimensions")
    result = np.empty(frames, np.float32)
    lib.workerMono(data.ravel(), result, frames, channels)
    return result


def normalized(source, n):
    if not 0 <= n < 2**31:
        raise ValueError("invalid stem length")
    source = np.ascontiguousarray(source[:n], dtype=np.float32)
    result = np.empty(n, np.float32)
    lib.speakerStem(source, result, len(source), n)
    return result


def filter_notes(instruments, velocity, duration):
    notes = [note for instrument in instruments for note in instrument.notes]
    if len(notes) >= 2**31 // 3:
        raise ValueError("too many notes")
    data = np.array([(n.start, n.end, n.velocity) for n in notes], np.float64)
    keep = np.empty(len(notes), np.int32)
    lib.midiFilter(data.ravel(), keep, len(notes), min(128, max(0, velocity)), duration)
    return [n for n, ok in zip(notes, keep) if ok]


lib.segmentStarts.argtypes = [vector(np.float64), i32, i32, i32]
lib.speakerRanks.argtypes = [vector(np.float64), vector(np.int32), i32]
lib.segmentStarts.restype = lib.speakerRanks.restype = None


def segment_starts(count, frames, rate):
    if not (0 <= count < 2**31 and 0 < frames < 2**31 and 0 < rate < 2**31):
        raise ValueError("invalid segment dimensions")
    starts = np.empty(count, np.float64)
    lib.segmentStarts(starts, count, frames, rate)
    return starts.tolist()


def speaker_names(diarization):
    labels = diarization.labels()
    starts = np.array([diarization.label_timeline(lab)[0].start for lab in labels], np.float64)
    ranks = np.empty(len(labels), np.int32)
    lib.speakerRanks(starts, ranks, len(labels))
    return {lab: f"speaker{rank}" for lab, rank in zip(labels, ranks)}
