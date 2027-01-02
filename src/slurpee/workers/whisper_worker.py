from pathlib import Path
"""Runs in the 'whisper' env. usage: whisper_worker.py in.wav out.json model language"""
import json
import sys

from faster_whisper import WhisperModel

src, out, model_name, lang = sys.argv[1:5]

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _flow import execute

segs = []


def load(compute):
    global model
    model = WhisperModel(model_name, device="auto", compute_type=compute)


def transcribe(beam):
    global segments, info
    segments, info = model.transcribe(
        src,
        language=None if lang == "auto" else lang,
        vad_filter=True,
        condition_on_previous_text=False,
        beam_size=beam,
    )
    segments = iter(segments)


def segment():
    s = next(segments, None)
    if s is None:
        return 0
    segs.append({"start": s.start, "end": s.end, "text": s.text.strip()})
    print(f"[{s.start:7.1f}s] {s.text.strip()}", file=sys.stderr, flush=True)
    return 1


def write():
    Path(out).write_text(json.dumps({"language": info.language, "segments": segs}, indent=1))


execute("whisperWorker", {
    "load": load,
    "transcribe": transcribe,
    "segment": segment,
    "write": write,
})
