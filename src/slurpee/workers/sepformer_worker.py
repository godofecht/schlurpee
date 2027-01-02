"""Runs in the 'speakers' env. SepFormer (speechbrain, Libri2Mix, 8 kHz): two-speaker separation.
usage: sepformer_worker.py model_dir out_dir in.wav [in.wav ...]  -> out_dir/<name>.wav, 2 channels at 8 kHz"""
import sys
from pathlib import Path

import soundfile as sf
import torch
import torchaudio
from speechbrain.inference.separation import SepformerSeparation

model_dir, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _flow import execute
from _audio import mono

files = list(map(Path, sys.argv[3:]))


def load(source):
    global model
    model = SepformerSeparation.from_hparams(source=source, savedir=str(model_dir))


def count():
    return len(files)


def read(i, rate):
    global wav
    data, sr = sf.read(files[i], always_2d=True, dtype="float32")
    wav = torchaudio.functional.resample(torch.from_numpy(mono(data))[None], sr, rate)


def infer():
    global y
    with torch.no_grad():
        y = model.separate_batch(wav)[0].cpu().numpy()


def write(i, rate):
    f = files[i]
    sf.write(out / f.name, y, rate, subtype="FLOAT")
    print(f"sepformer: {f.name} {len(y) / rate:.1f} s", file=sys.stderr, flush=True)


execute("sepformerWorker", {
    "load": load,
    "count": count,
    "read": read,
    "infer": infer,
    "write": write,
})
