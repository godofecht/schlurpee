"""Runs in the 'whisper' env. usage: whisper_worker.py in.wav out.json model language"""
import json
import sys

from faster_whisper import WhisperModel

src, out, model_name, lang = sys.argv[1:5]
model = WhisperModel(model_name, device="auto", compute_type="int8")
segments, info = model.transcribe(
    src,
    language=None if lang == "auto" else lang,
    vad_filter=True,
    condition_on_previous_text=False,
    beam_size=5,
)
segs = []
for s in segments:
    segs.append({"start": s.start, "end": s.end, "text": s.text.strip()})
    print(f"[{s.start:7.1f}s] {s.text.strip()}", file=sys.stderr, flush=True)
json.dump({"language": info.language, "segments": segs}, open(out, "w"), indent=1)
