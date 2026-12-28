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
python -m pip install -e . pytest librosa==1.0.1 numpy==2.3.5 scipy==1.17.0 nara-wpe==0.0.11 pyfftw==0.15.1
python -m pytest -q
BENCH_JSON=local-results.json python benchmark.py ../orig
```

To analyse a local file without installing any model workers, run

```sh
python src/slurpee/workers/analyze_worker.py input.wav report.json
SCHLURPEE_FAST=1 python src/slurpee/workers/analyze_worker.py input.wav fast.json
```

The compatibility path uses librosa for tuning, CQT and beat tracking. Flow folds CQT magnitudes into normalized chroma, scores modes and aggregates note weights. The optional fast path uses FFT peak interpolation, tuning histograms and onset autocorrelation. It can differ on pitch classes, key, bass, tempo and tuning. Silence yields a zero profile and the tie-breaking key is musically meaningless.

Flow also runs the inverse comb, log spectrum, SOS filter passes, speaker mask normalization and upper-band extrapolation, fades, SI-SDR, WPE inverse power and complex prediction. Python coordinates the iterations, block overlap and echo thresholding. NumPy and SciPy supply FFTs, filter design, resampling and linear algebra. pyFFTW supplies the cepstrum transforms. nara-wpe supplies framing and delayed history. See [dsp.flow](dsp.flow).

## Measured results

AMD EPYC 9V74 virtual CPU, GCC 14.2 -O3, one numerical library thread. Median wall time after one warm-up per implementation, alternating order. 21 trials for 30 seconds of seeded 16 kHz noise, nine for a four-second stereo WPE excerpt and 15 for each music comparison. Music runs the full analysis worker in-process on a generated 30-second 120 BPM C-major pulse train including WAV and JSON I/O. The two music rows time the baseline independently. Ratios above one favour Schlurpee. No model inference, environment setup or process startup is timed.

| Stage | Original ms | Flow build ms | Ratio | Max abs error |
|---|---:|---:|---:|---:|
| Inverse comb | 1.619 | 0.188 | 8.61× | 0 |
| Cepstrum | 19.096 | 11.133 | 1.72× | 1.6e-16 |
| High-pass | 8.524 | 5.134 | 1.66× | 0 |
| SI-SDR | 1.381 | 0.660 | 2.09× | 2e-12 |
| Crossfade | 2.611 | 0.919 | 2.84× | 0 |
| Stereo separation masks + STFT | 170.479 | 111.487 | 1.53× | 1.8e-15 |
| WPE stereo 4s | 179.794 | 140.109 | 1.28× | 1.5e-10 |
| Music CQT | 141.041 | 136.954 | 1.03× | equal JSON |
| Music peak estimator | 139.872 | 73.525 | 1.90× | - |

Original returned C Ionian (major), 117.5 BPM, A4 438.98 Hz.

Peak estimator returned C Ionian (major), 117.5 BPM, A4 440.0 Hz.


[Individual measurements](timings.json) are in milliseconds. The benchmark checks numerical agreement at absolute tolerance 1e-8 and relative tolerance 1e-6, plus identical default JSON on the fixture. The peak estimator uses a different algorithm and has no parity assertion. Small margins can change with machine load. These synthetic results do not establish accuracy on recordings or end-to-end throughput.

## What changed after the first port

The fourth-order high-pass runs both biquads in one Flow loop per direction. Speaker reconstruction uses batched real FFTs, Flow overlap-add and a shared Hann normalization vector. WPE builds weighted normal equations in frequency batches to limit temporary allocations. The cepstrum reuses one aligned FFTW workspace per thread and transform length, replacing it on size changes. Returned arrays are independent. The warm benchmark excludes initial FFT planning. Tuning and tempo share one magnitude spectrum. The SI-SDR reduction uses two independent accumulators.

These timings cover the hybrid implementation, including changes to the libraries and Python orchestration. They cannot isolate the contribution of the compiler.
