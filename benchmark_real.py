"""Run after README build and installation, with the pinned upstream checkout.

python benchmark_real.py ../orig /path/to/recordings > real.json
python benchmark_real.py ../orig /path/to/recordings --verify real.json > repeat.json

Use WAVs you have permission to analyse. Suggested subdirectories are polyphony,
percussion, alternate-tuning and room (true stereo reverberant takes). Replay
checks relative paths and file hashes. The first 30 seconds go through both
music workers and high-pass. Stereo also gets four seconds of WPE. Timings
exclude preparation and process startup. Music includes WAV reading and JSON
writing. Exact report parity is intentionally stricter than perceptual agreement.
Differences from upstream are not accuracy against annotated ground truth.
"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import contextlib
import hashlib
import io
import json
import multiprocessing as mp
from pathlib import Path
import platform
import runpy
from statistics import median
import subprocess
import sys
import tempfile
import time

import numpy as np
from scipy.io import wavfile
from scipy.signal import resample_poly

UPSTREAM = "b95194ab8d472f46e80bb8099f4c935722cb8a1d"
ROOT = Path(__file__).resolve().parent


def fixtures(folder):
    files = {}
    for path in sorted(folder.rglob("*")):
        if path.is_file() and path.suffix.lower() == ".wav":
            with path.open("rb") as stream:
                files[path.relative_to(folder).as_posix()] = hashlib.file_digest(stream, "sha256").hexdigest()
    if not files:
        raise ValueError("No WAV recordings found")
    return files


def prepare(path, wav):
    rate, x = wavfile.read(path)
    x = x[:30 * rate]
    if len(x) < 4 * rate or x.ndim > 2 or (x.ndim == 2 and x.shape[1] != 2):
        raise ValueError(f"{path}: expected at least four seconds of mono or stereo")
    if x.dtype.kind == "f":
        x = x.astype(float)
    elif x.dtype.kind == "u":
        x = (x.astype(float) - 128) / 128
    elif x.dtype.kind == "i":
        x = x.astype(float) / -float(np.iinfo(x.dtype).min)
    if not np.isfinite(x).all() or not x.any():
        raise ValueError(f"{path}: silent or nonfinite")
    stereo = resample_poly(x[:4 * rate], 16000, rate, axis=0) if x.ndim == 2 else None
    mono = x.mean(axis=1) if x.ndim == 2 else x
    mono = resample_poly(mono, 22050, rate)
    if not mono.any():
        raise ValueError(f"{path}: silent downmix")
    wavfile.write(wav, 22050, np.rint(np.clip(mono, -1, 1) * 32767).astype(np.int16))
    return mono, stereo


def serve(conn, repo, wav, out, mono, stereo):
    sys.path.insert(0, str(repo / "src"))
    from slurpee import filters, dereverb
    for module in (filters, dereverb):
        if not Path(module.__file__).resolve().is_relative_to(repo / "src"):
            raise RuntimeError("Wrong checkout imported")
    script = repo / "src/slurpee/workers/analyze_worker.py"
    while (stage := conn.recv()) is not None:
        music = stage in ("cqt", "peak")
        if music:
            out.unlink(missing_ok=True)
            os.environ["SCHLURPEE_FAST"] = str(int(stage == "peak"))
            sys.argv = [str(script), str(wav), str(out)]
            paths = sys.path[:]
            with contextlib.redirect_stderr(io.StringIO()):
                start = time.perf_counter_ns()
                runpy.run_path(str(script))
                elapsed = time.perf_counter_ns() - start
            sys.path[:] = paths
            result = json.loads(out.read_text())
            json.dumps(result, allow_nan=False)
        else:
            fn, args = ((filters.highpass, (mono.copy(), 22050, 60)) if stage == "highpass"
                        else (dereverb.dereverb, (stereo.copy(), 16000)))
            start = time.perf_counter_ns()
            result = fn(*args)
            elapsed = time.perf_counter_ns() - start
        conn.send((elapsed / 1e6, result))


@contextlib.contextmanager
def worker(repo, wav, out, mono, stereo):
    ctx = mp.get_context("spawn")
    parent, child = ctx.Pipe()
    proc = ctx.Process(target=serve, args=(child, repo, wav, out, mono, stereo))
    proc.start()
    child.close()
    try:
        yield parent
    finally:
        if proc.is_alive():
            with contextlib.suppress(OSError):
                parent.send(None)
        parent.close()
        proc.join(5)
        if proc.is_alive():
            proc.terminate()
            proc.join()


def difference(a, b):
    if isinstance(a, dict):
        return dict(equal=a == b, key_match=all(a["key"][k] == b["key"][k] for k in ("tonic", "mode")),
                    bpm_delta=b["tempo_bpm"] - a["tempo_bpm"],
                    cents_delta=b["tuning_cents"] - a["tuning_cents"],
                    pitch_max_abs=max(abs(v - b["pitch_classes"][k]) for k, v in a["pitch_classes"].items()),
                    upstream=a, schlurpee=b)
    if a.shape != b.shape or not (np.isfinite(a).all() and np.isfinite(b).all()):
        raise ValueError("Shape mismatch or nonfinite DSP output")
    return dict(equal=bool(np.allclose(b, a, rtol=1e-6, atol=1e-8)),
                max_abs=float(np.max(np.abs(a - b))))


def measure(clients, stage, reps):
    times = [[], []]
    values = [None, None]
    for i in range(-1, reps):
        for j in (i % 2, 1 - i % 2):
            clients[j].send("cqt" if stage == "peak" and j == 0 else stage)
            ms, value = clients[j].recv()
            if i < 0:
                values[j] = value
            else:
                if not difference(values[j], value)["equal"]:
                    raise ValueError(f"Unstable {stage} output from worker {j}")
                times[j].append(ms)
    check = difference(*values)
    a, b = map(median, times)
    return dict(upstream_ms=times[0], schlurpee_ms=times[1], upstream_median_ms=a,
                schlurpee_median_ms=b, speedup=a/b if check["equal"] else None, **check)


def revision(repo):
    return subprocess.check_output(["git", "-C", repo, "rev-parse", "HEAD"], text=True).strip()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("upstream", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--verify", type=Path)
    parser.add_argument("--reps", type=int, default=10)
    args = parser.parse_args()
    orig = args.upstream.resolve()
    if args.reps < 2 or args.reps % 2:
        parser.error("Use an even number of repetitions >= 2")
    if revision(orig) != UPSTREAM or subprocess.run(["git", "-C", orig, "diff", "--quiet", "HEAD", "--", "src"]).returncode:
        parser.error(f"Use clean upstream sources at {UPSTREAM}")
    files = fixtures(args.folder)
    if args.verify and files != json.loads(args.verify.read_text())["files"]:
        parser.error("Fixture manifest changed")
    rows = {}
    for name in files:
        print(name, file=sys.stderr)
        with tempfile.TemporaryDirectory() as tmp, contextlib.ExitStack() as stack:
            wav = Path(tmp) / "input.wav"
            mono, stereo = prepare(args.folder / name, wav)
            clients = [stack.enter_context(worker(repo, wav, Path(tmp)/f"{i}.json", mono, stereo))
                       for i, repo in enumerate((orig, ROOT))]
            stages = ["highpass", "cqt", "peak"]
            if stereo is not None:
                stages.append("wpe")
            rows[name] = {stage: measure(clients, stage, args.reps) for stage in stages}
    print(json.dumps(dict(files=files, upstream=UPSTREAM, schlurpee=revision(ROOT),
                          platform=platform.platform(), python=sys.version, results=rows),
                     indent=2, allow_nan=False))
    return int(any(not row["equal"] for stages in rows.values()
                   for stage, row in stages.items() if stage != "peak"))


if __name__ == "__main__":
    sys.exit(main())
