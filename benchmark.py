"""Run with python benchmark.py /path/to/upstream"""
import os
for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMBA_NUM_THREADS"):
    os.environ[key] = "1"
import contextlib
import io
import json
from pathlib import Path
import runpy
import statistics
import sys
import tempfile
import time
import numpy as np
import soundfile as sf

root = Path(__file__).resolve().parent
orig = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(orig/"src"))
from slurpee import echo as oe, filters as of, speakers as ospeak, calibrate as oc, dereverb as od
for name in list(sys.modules):
    if name == "slurpee" or name.startswith("slurpee."):
        del sys.modules[name]
sys.path[0] = str(root/"src")
from slurpee import echo, filters, speakers, calibrate, dereverb


samples = {}

def compare(label, old, new, reps=21, check=True):
    a, b = old(), new()
    diff = "-"
    if check:
        if isinstance(a, dict):
            assert a == b, (a,b)
            diff = "equal JSON"
        else:
            np.testing.assert_allclose(a,b,rtol=1e-6,atol=1e-8)
            diff = f"{np.max(np.abs(np.asarray(a)-b)):.2g}"
    times = [[], []]
    for i in range(reps):
        for j in (i%2, 1-i%2):
            start = time.perf_counter_ns()
            (old,new)[j]()
            times[j].append((time.perf_counter_ns()-start)/1e6)
    samples[label] = {"upstream_ms": times[0], "schlurpee_ms": times[1]}
    u,v = map(statistics.median,times)
    print(f"| {label} | {u:.3f} | {v:.3f} | {u/v:.2f}× | {diff} |", flush=True)
    return a,b


print("| Stage | Original ms | Flow build ms | Ratio | Max abs error |")
print("|---|---:|---:|---:|---:|")
rng = np.random.default_rng(42)
sr = 16000
x,y = rng.standard_normal((2,30*sr))
mix = np.column_stack((x+y, x-y))
compare("Inverse comb", lambda: oe.remove_echo(x,800,.4),lambda: echo.remove_echo(x,800,.4))
compare("Cepstrum",lambda: oe.real_cepstrum(x),lambda: echo.real_cepstrum(x))
compare("High-pass",lambda: of.highpass(x,sr,60),lambda: filters.highpass(x,sr,60))
compare("SI-SDR",lambda: oc._sisdr(x,y), lambda: calibrate._sisdr(x,y))
mask = (x>0).astype(float)
compare("Crossfade",lambda: ospeak._ramp(mask,sr,.02),lambda: speakers._ramp(mask,sr,.02))
compare("Stereo separation masks + STFT",lambda: ospeak._masked(mix,[x,y],sr,8000),
        lambda: speakers._masked(mix,[x,y],sr,8000))
compare("WPE stereo 4s",lambda: od.dereverb(mix[:64000],sr),lambda: dereverb.dereverb(mix[:64000],sr),9)

with tempfile.TemporaryDirectory() as folder:
    wav, out = Path(folder)/'fixture.wav', Path(folder)/'report.json'
    t = np.arange(30*22050)/22050
    z = sum(np.sin(2*np.pi*f*t) for f in (130.8128,261.6256,329.6276,391.9954))
    sf.write(wav, .15*z*(.2+.8*np.exp(-8*(t%.5))),22050)

    def worker(repo, fast=False):
        os.environ["SCHLURPEE_FAST"] = str(int(fast))
        path = repo/'src/slurpee/workers/analyze_worker.py'
        sys.argv = [str(path), str(wav), str(out)]
        with contextlib.redirect_stderr(io.StringIO()):
            runpy.run_path(str(path))
        return json.loads(out.read_text())

    compare("Music CQT",lambda: worker(orig),lambda: worker(root),15)
    a,b = compare("Music peak estimator",lambda: worker(orig),lambda: worker(root,True),15,False)
    for name,r in zip(("Original","Peak estimator"),(a,b)):
        print(f"\n{name} returned {r['key']['tonic']} {r['key']['mode']}, {r['tempo_bpm']} BPM, A4 {r['a4_hz']} Hz.")

if os.environ.get("BENCH_JSON"):
    Path(os.environ["BENCH_JSON"]).write_text(json.dumps(samples, indent=2)+"\n")
