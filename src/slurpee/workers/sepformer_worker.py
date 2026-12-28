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
model = SepformerSeparation.from_hparams(source="speechbrain/sepformer-libri2mix", savedir=str(model_dir))
for f in map(Path, sys.argv[3:]):
    data, sr = sf.read(f, always_2d=True, dtype="float32")
    wav = torchaudio.functional.resample(torch.from_numpy(data.mean(1))[None], sr, 8000)
    with torch.no_grad():
        y = model.separate_batch(wav)[0].cpu().numpy()
    sf.write(out / f.name, y, 8000, subtype="FLOAT")
    print(f"sepformer: {f.name} {len(y) / 8000:.1f} s", file=sys.stderr, flush=True)
