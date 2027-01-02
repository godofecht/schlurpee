"""Runs in the 'sam' env (Meta SAM-Audio, text-prompted separation).
usage: sam_worker.py in.wav "description" target.wav residual.wav [model_id]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from hf_access import require  # noqa: E402

src, description, target_path, residual_path = sys.argv[1:5]
model_id = sys.argv[5] if len(sys.argv) > 5 else "facebook/sam-audio-large"
require([model_id])

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from sam_audio import SAMAudio, SAMAudioProcessor  # noqa: E402
import ctypes as ct
import numpy as np
from _flow import execute, lib
from _audio import mono

buffer = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS,ALIGNED")
lib.samMix.argtypes = [buffer] * 5 + [ct.c_int32] * 4
lib.samMix.restype = None
lib.samNormalize.argtypes = [buffer] * 3 + [ct.c_int32]
lib.samNormalize.restype = None


def available(name):
    return (torch.cuda if name == "cuda" else torch.backends.mps).is_available()


def load(index):
    global model, processor, device
    device = ("cpu", "cuda", "mps")[index]
    model = SAMAudio.from_pretrained(model_id).eval().to(device)
    processor = SAMAudioProcessor.from_pretrained(model_id)
    rate = processor.audio_sampling_rate
    if not 0 < rate <= 1000000:
        raise ValueError("invalid SAM sample rate")
    return rate


def read(rate):
    global sr, wav, target, residual, weight
    sr = rate
    data, in_sr = sf.read(src, always_2d=True, dtype="float32")
    wav = torch.from_numpy(mono(data))[None]
    if in_sr != sr:
        wav = torchaudio.functional.resample(wav, in_sr, sr)
    n = wav.size(-1)
    target, residual, weight = np.zeros((3, n), dtype=np.float32)
    return n


def infer(start, end):
    global t, r, more
    batch = processor(audios=[wav[:, start:end]], descriptions=[description]).to(device)
    with torch.inference_mode():
        res = model.separate(batch, predict_spans=False, reranking_candidates=1)
    t, r = [x[0].float().cpu().reshape(-1)[:end-start].contiguous().numpy()
            for x in (res.target, res.residual)]
    more = end < len(weight)
    print(f"sam: {end / sr:6.1f}s / {len(weight) / sr:.1f}s", file=sys.stderr, flush=True)


def mix(start, overlap):
    if len(t) != len(r) or start + len(t) > len(weight):
        raise ValueError("inconsistent SAM output lengths")
    lib.samMix(target, residual, weight, t, r, start, len(t), overlap, more)


def write():
    lib.samNormalize(target, residual, weight, len(weight))
    sf.write(target_path, target, sr)
    sf.write(residual_path, residual, sr)


execute("samWorker", {
    "available": available, "load": load, "read": read, "infer": infer,
    "mix": mix, "clear": lambda: torch.mps.empty_cache(), "write": write,
})
