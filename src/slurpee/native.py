import ctypes as ct
from pathlib import Path
import numpy as np

lib = ct.CDLL(str(Path(__file__).with_name("libdsp.so")))
types = {"p": np.ctypeslib.ndpointer(np.float64, flags="C_CONTIGUOUS,ALIGNED"),
         "i": ct.c_int32, "d": ct.c_double}
for name, signature in {
    "pairedPass": "pppii", "overlapAdd": "pppiii",
    "inverseComb": "ppiid", "logPower": "ppi", "siSdr": "ppi", "fadeMask": "ppii",
    "masks": "piiiii", "filterPass": "pppiii", "inversePower": "ppiii", "noteProfile": "pppi", "predict": "pppiiii",
    "modeIndex": "pppp", "foldCqt": "ppii", "peaks": "ppppiidd", "beatLag": "pid"
}.items():
    fn = getattr(lib, name)
    fn.argtypes = [types[c] for c in signature]
    fn.restype = ct.c_double if name in ("siSdr", "beatLag") else None


def vector(x):
    x = np.require(x, np.float64, ["C", "A"])
    if x.ndim != 1 or x.size >= 2**30:
        raise ValueError("expected a one-dimensional signal shorter than 2^30 samples")
    return x
