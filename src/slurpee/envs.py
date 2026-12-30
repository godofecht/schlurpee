"""Isolated uv venvs for heavy backends, created on first use under $SLURPEE_HOME/envs."""

import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ENVS = {
    "whisper": {"python": "3.11", "packages": ["faster-whisper>=1.1"]},
    "music": {
        "python": "3.11",
        "packages": ["basic-pitch[onnx]==0.4.0", "setuptools<70", "librosa", "pretty_midi", "soundfile"],
    },
    "sam": {
        "python": "3.11",
        "packages": ["sam_audio @ git+https://github.com/facebookresearch/sam-audio", "soundfile"],
    },
    "speakers": {"python": "3.11", "packages": ["pyannote.audio[separation]>=4,<5", "speechbrain", "soundfile"]},
    "separator": {"python": "3.11", "packages": ["audio-separator[cpu]"]},
    "yourmt3": {
        "python": "3.11",
        "packages": [
            "torch",
            "torchaudio",
            "lightning>=2.2.1",
            "transformers==4.45.1",
            "numpy==1.26.4",
            "einops",
            "deprecated",
            "librosa",
            "mido",
            "mir_eval",
            "wandb",
            "soundfile",
            "huggingface_hub",
        ],
    },
}

WORKERS = Path(__file__).parent / "workers"


def home():
    return Path(os.environ.get("SLURPEE_HOME", Path.home() / ".cache" / "slurpee"))


def env_dir(name):
    return home() / "envs" / name


def _python(name):
    return env_dir(name) / "bin" / "python"


def _spec_hash(spec):
    return hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def uv():
    exe = shutil.which("uv")
    if not exe:
        sys.exit("slurpee: `uv` not found. Install: curl -LsSf https://astral.sh/uv/install.sh | sh")
    return exe


def ensure_env(name):
    spec = ENVS[name]
    marker = env_dir(name) / ".slurpee-spec"
    want = _spec_hash(spec)
    if marker.exists() and marker.read_text() == want:
        return _python(name)
    print(f"slurpee: setting up '{name}' backend in {env_dir(name)} (first run only)", file=sys.stderr)
    if not _python(name).exists():
        subprocess.run([uv(), "venv", "-q", "--python", spec["python"], str(env_dir(name))], check=True)
    subprocess.run([uv(), "pip", "install", "-q", "--python", str(_python(name)), *spec["packages"]], check=True)
    marker.parent.mkdir(parents=True, exist_ok=True)
    marker.write_text(want)
    return _python(name)


def run_worker(env, worker, *args, capture=False):
    """Run workers/<worker>.py inside backend env `env` in isolated mode. capture=True returns stdout lines."""
    py = sys.executable if worker == "analyze_worker" else ensure_env(env)
    cmd = [str(py), *([] if worker == "analyze_worker" else ["-I"]), str(WORKERS / f"{worker}.py"), *map(str, args)]
    done = subprocess.run(cmd, stdout=subprocess.PIPE if capture else None, text=True)
    if done.returncode:
        sys.exit(f"slurpee: {worker} stopped (exit {done.returncode}), see the messages above")
    return done.stdout.splitlines() if capture else None
