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
device = "cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu"
model = SAMAudio.from_pretrained(model_id).eval().to(device)
processor = SAMAudioProcessor.from_pretrained(model_id)
sr = processor.audio_sampling_rate

data, in_sr = sf.read(src, always_2d=True, dtype="float32")
wav = torch.from_numpy(data.T).mean(0, keepdim=True)
if in_sr != sr:
    wav = torchaudio.functional.resample(wav, in_sr, sr)
n = wav.size(-1)
chunk, overlap = int(30 * sr), int(2 * sr)
fade = torch.linspace(0, 1, overlap)
target, residual, weight = torch.zeros(n), torch.zeros(n), torch.zeros(n)
start = 0
while start < n:
    end = min(start + chunk, n)
    batch = processor(audios=[wav[:, start:end]], descriptions=[description]).to(device)
    with torch.inference_mode():
        res = model.separate(batch, predict_spans=False, reranking_candidates=1)
    t = res.target[0].float().cpu().reshape(-1)[: end - start]
    r = res.residual[0].float().cpu().reshape(-1)[: end - start]
    w = torch.ones(len(t))
    if start > 0:
        w[:overlap] = fade[: len(w)]
    if end < n:
        w[-overlap:] = torch.minimum(w[-overlap:], fade.flip(0))
    target[start : start + len(t)] += t * w
    residual[start : start + len(t)] += r * w
    weight[start : start + len(t)] += w
    print(f"sam: {end / sr:6.1f}s / {n / sr:.1f}s", file=sys.stderr, flush=True)
    if device == "mps":
        torch.mps.empty_cache()
    if end == n:
        break
    start = end - overlap
weight = weight.clamp_min(1e-6)
sf.write(target_path, (target / weight).numpy(), sr)
sf.write(residual_path, (residual / weight).numpy(), sr)
