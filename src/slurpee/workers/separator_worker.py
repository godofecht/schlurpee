"""Runs in the 'separator' env (audio-separator: UVR / Roformer models).
usage: separator_worker.py in.wav model_filename out_dir   -> prints output paths, one per line"""
import sys
from pathlib import Path

from audio_separator.separator import Separator

src, model, out_dir = sys.argv[1], sys.argv[2], Path(sys.argv[3])
out_dir.mkdir(parents=True, exist_ok=True)

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _flow import execute


def create(fmt):
    global sep
    sep = Separator(output_dir=str(out_dir), output_format=fmt, model_file_dir=str(Path(sys.argv[4]) if len(sys.argv) > 4 else out_dir))


def load():
    sep.load_model(model_filename=model)


def separate():
    global files
    files = list(sep.separate(src))
    return len(files)


def emit(i):
    print(out_dir / Path(files[i]).name)


execute("separatorWorker", {
    "create": create,
    "load": load,
    "separate": separate,
    "emit": emit,
})
