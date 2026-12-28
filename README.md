# Schlurpee

A hybrid Flow port of [Slurpee](https://github.com/dfl/slurpee/tree/b95194ab8d472f46e80bb8099f4c935722cb8a1d). The original Python CLI and neural workers remain. The Flow compiler emits C for a shared library loaded through ctypes. Build from the checkout before running. Use an editable install so the workers can find the native library. Tested on Linux x86-64.

## Reproduce

From the project root, using Python 3.12, a C compiler and uv for the optional isolated model workers, run

```sh
git clone https://github.com/flooooooooooow/flow.git ../flow
git -C ../flow checkout bb7a8473a2c3387998ecae1a092ff216d6ac7a16
git clone https://github.com/dfl/slurpee.git ../orig
git -C ../orig checkout b95194ab8d472f46e80bb8099f4c935722cb8a1d
python -m venv .venv
. .venv/bin/activate
FLOW_ROOT=../flow sh build.sh
python -m pip install -e . pytest librosa==1.0.1 numpy==2.3.5 scipy==1.17.0 nara-wpe==0.0.11
python -m pytest -q
python benchmark.py ../orig
```

To analyse a local file without installing any model workers, run

```sh
python src/slurpee/workers/analyze_worker.py input.wav report.json
SCHLURPEE_FAST=1 python src/slurpee/workers/analyze_worker.py input.wav fast.json
```

The compatibility path uses librosa for tuning, CQT and beat tracking. Flow folds CQT magnitudes into normalized chroma, scores modes and aggregates note weights. The optional fast path uses FFT peak interpolation, tuning histograms and onset autocorrelation. It can differ on pitch classes, key, bass, tempo and tuning. Silence yields a zero profile and the tie-breaking key is musically meaningless.

Flow also runs the inverse comb, log spectrum, SOS filter passes, speaker mask normalization and upper-band extrapolation, fades, SI-SDR, WPE inverse power and complex prediction. Python coordinates the iterations, block overlap and echo thresholding. NumPy and SciPy supply FFTs, filter design, resampling, STFT and linear algebra. nara-wpe supplies framing and delayed history. See [dsp.flow](dsp.flow).

## Measured results

AMD EPYC 9V74 virtual CPU, GCC 14.2 -O3, one numerical library thread. Median wall time after one warm-up per implementation, alternating order. Seven trials for 30 seconds of seeded 16 kHz noise, three for a four-second stereo WPE excerpt and five for each music comparison. Music runs the full analysis worker in-process on a generated 30-second 120 BPM C-major pulse train including WAV and JSON I/O. The two music rows time the baseline independently. Ratios above one favour Schlurpee. No model inference, environment setup or process startup is timed.

| Stage | Original ms | Flow build ms | Ratio | Max abs error |
|---|---:|---:|---:|---:|
| Inverse comb | 1.522 | 0.196 | 7.77× | 0 |
| Cepstrum | 18.022 | 23.832 | 0.76× | 2.8e-17 |
| High-pass | 7.967 | 9.215 | 0.86× | 0 |
| SI-SDR | 1.039 | 0.895 | 1.16× | 2.3e-13 |
| Crossfade | 2.394 | 0.904 | 2.65× | 0 |
| Stereo separation masks + STFT | 170.691 | 196.919 | 0.87× | 8.9e-16 |
| WPE stereo 4s | 166.177 | 190.071 | 0.87× | 1.5e-10 |
| Music CQT | 159.902 | 153.273 | 1.04× | equal JSON |
| Music peak estimator | 169.246 | 72.548 | 2.33× | - |

Original returned C Ionian (major), 117.5 BPM, A4 438.98 Hz.

Peak estimator returned C Ionian (major), 117.5 BPM, A4 440.0 Hz.

The benchmark checks numerical agreement at absolute tolerance 1e-8 and relative tolerance 1e-6, plus identical default JSON on the fixture. The fast path is a different estimator. This synthetic comparison does not measure accuracy on recordings or predict a full pipeline speedup. The slower stages remain visible for profiling.
