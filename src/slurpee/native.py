import ctypes as ct
from pathlib import Path
import numpy as np

lib = ct.CDLL(str(Path(__file__).with_name("libdsp.so")))
types = {"p": np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS,ALIGNED"),
         "i": ct.c_int32, "d": ct.c_double}
for name, signature in {
    "activityGrid": "ppppii", "permutationScore": "pppppi", "pairGains": "ppppi", "weightHistory": "ppppiii",
    "attackGain": "piidd", "cleanNotes": "pppppiiiidddd",
    "octaveBank": "ppiidd", "projectOctave": "ppppiii", "onsetEnergy": "ppii",
    "pitchCandidates": "pppiid", "pitchHistogram": "ppppi", "accumulateLags": "ppii", "melOnset": "ppppiid", "tempoScore": "piid", "profile": "ppiii",
    "changeRate": "pppiiiii", "fitStem": "pppi", "similarity": "ppii",
    "mixStem": "pppppii", "powerBins": "ppiid",
    "echoPeak": "ppidd", "butterDesign": "ppidi", "makeWindow": "pii",
    "frameSignal": "pppiiiii", "synthWindow": "ppii", "historyMatrix": "ppiiiii", "crossBlock": "pppiiiii",
    "pairedPass": "pppii", "overlapAdd": "pppiii",
    "inverseComb": "ppiid", "logPower": "ppi", "siSdr": "ppi", "fadeMask": "ppii",
    "masks": "piiiii", "filterPass": "pppiii", "inversePower": "ppiii", "noteProfile": "pppi", "predict": "pppiiii",
    "modeIndex": "pppp", "foldCqt": "ppii", "peaks": "ppppiidd", "beatLag": "pid"
}.items():
    fn = getattr(lib, name)
    fn.argtypes = [types[c] for c in signature]
    fn.restype = ct.c_double if name in ("siSdr", "beatLag", "similarity", "pitchHistogram", "tempoScore", "attackGain", "permutationScore") else None


for name in ("echoPeak", "pairGains", "pitchCandidates"):
    getattr(lib, name).restype = ct.c_int32


def vector(x):
    x = np.require(x, np.float64, ["C", "A"])
    if x.ndim != 1 or x.size >= 2**30:
        raise ValueError("expected a one-dimensional signal shorter than 2^30 samples")
    return x



def window(size, blackman=False):
    if not 0 < size < 2**30:
        raise ValueError("invalid window length")
    w = np.empty(size)
    lib.makeWindow(w, size, int(blackman))
    return w


def frames(x, w, hop, pad, count):
    x, w = vector(x), vector(w)
    if not (0 < count*len(w) < 2**30 and 0 < hop*count < 2**30 and 0 <= pad < 2**30):
        raise ValueError("invalid frame dimensions")
    out = np.zeros((count, len(w)))
    lib.frameSignal(x, w, out, len(x), len(w), hop, pad, count)
    return out
