"""Runs in the 'separator' env (audio-separator: UVR / Roformer models).
usage: separator_worker.py in.wav model_filename out_dir   -> prints output paths, one per line"""
import sys
from pathlib import Path

from audio_separator.separator import Separator

src, model, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)
sep = Separator(output_dir=str(out_dir), output_format="WAV", model_file_dir=str(Path(sys.argv[4]) if len(sys.argv) > 4 else out_dir))
sep.load_model(model_filename=model)
for f in sep.separate(src):
    print(out_dir / Path(f).name)
