"""Runs in the 'speakers' env. pyannote speech separation: one stem per voice plus who-spoke-when.
usage: speakers_worker.py in.wav stems_dir turns.json num_speakers(0 = detect)"""
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from hf_access import require  # noqa: E402

require(["pyannote/speech-separation-ami-1.0", "pyannote/separation-ami-1.0"])

import soundfile as sf  # noqa: E402
import torch  # noqa: E402
import torchaudio  # noqa: E402
from pyannote.audio import Pipeline  # noqa: E402
from pyannote.audio.core.inference import Inference  # noqa: E402
from speechbrain.inference.speaker import EncoderClassifier  # noqa: E402

# pyannote 4.2 calls speechbrain 1.1 with kwargs it rejects (token, huggingface_cache_dir, revision)
# and a torch.device where it wants a string.
_from_hparams = EncoderClassifier.from_hparams.__func__


def _compat_from_hparams(cls, *a, run_opts=None, token=None, huggingface_cache_dir=None, revision=None, **k):
    run_opts = {key: str(v) if isinstance(v, torch.device) else v for key, v in (run_opts or {}).items()}
    return _from_hparams(cls, *a, run_opts=run_opts, **k)


EncoderClassifier.from_hparams = classmethod(_compat_from_hparams)

# The separation pipeline overlap-adds 5 s chunks with a Hamming window but skips dividing by the
# summed window (skip_average=True), so each source fades in over ~3 s at the file start (-35 dB at 0 s),
# fades out at the end, and dips wherever few chunks are assigned to a speaker. Average instead.
_aggregate = Inference.aggregate


def _averaged(scores, *a, hamming=False, skip_average=False, **k):
    return _aggregate(scores, *a, hamming=hamming, skip_average=skip_average and not hamming, **k)


Inference.aggregate = staticmethod(_averaged)

src, stems, turns_path, count = sys.argv[1], Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4])

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _flow import execute
from _audio import mono, normalized, speaker_names


def read(rate):
    global SR, wav, n
    SR = rate
    data, in_sr = sf.read(src, always_2d=True, dtype="float32")
    wav = torch.from_numpy(mono(data))[None]
    if in_sr != SR:
        wav = torchaudio.functional.resample(wav, in_sr, SR)
    n = wav.size(-1)


def load(model_id):
    global pipeline
    from huggingface_hub.constants import HF_HUB_CACHE  # noqa: E402

    # Without cache_dir, pyannote saves the speechbrain embedding model to "None/speechbrain" in the current directory.
    pipeline = Pipeline.from_pretrained(model_id, token=True, cache_dir=HF_HUB_CACHE)
    # slurpee uses the separated sources only where speakers overlap (and just before a late-detected entry),
    # so keep them unzeroed outside the diarized turns.


def disable(key):
    params = pipeline.parameters(instantiated=True)
    params["separation"][key] = False
    pipeline.instantiate(params)


def cuda():
    return torch.cuda.is_available()


def move(device):
    pipeline.to(torch.device(device))


def infer():
    global diarization, sources, names
    diarization, sources = pipeline({"waveform": wav, "sample_rate": SR}, num_speakers=count or None)

    names = speaker_names(diarization)
    stems.mkdir(parents=True, exist_ok=True)
    return len(names)


def stem(k):
    lab = diarization.labels()[k]
    y = normalized(sources.data[:, k], n)
    sf.write(stems / f"{names[lab]}.wav", y, SR)


def turns(collar_ms):
    turns = [{"start": round(t.start, 3), "end": round(t.end, 3), "speaker": names[lab]}
             for t, _, lab in diarization.support(collar=collar_ms / 1000).itertracks(yield_label=True)]
    turns_path.write_text(json.dumps({"sample_rate": SR, "turns": turns}, indent=1))


execute("speakersWorker", {
    "read": read,
    "load": load,
    "disable": disable,
    "cuda": cuda,
    "move": move,
    "infer": infer,
    "stem": stem,
    "turns": turns,
})
