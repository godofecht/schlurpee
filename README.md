# Schlurpee

See the [Python-free native target](native/README.md) for Basic Pitch MIDI, note CSV and whisper.cpp transcription. The full pipeline below still requires Python.

A hybrid Flow port of [Slurpee](https://github.com/dfl/slurpee/tree/b95194ab8d472f46e80bb8099f4c935722cb8a1d). Flow defines the CLI options, dispatches commands and controls seven neural workers. Python still hosts argparse, model APIs and file I/O. The Flow compiler emits C for a shared library loaded through ctypes. Build from the checkout before running. Use an editable install so the workers can find the native library. Tested on Linux x86-64.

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

## Command and worker runtime

[commands.flow](commands.flow) defines the argument schema, pipeline order, engine selection and per-speaker transcription passes. [workers.flow](workers.flow) schedules Whisper, Basic Pitch, YourMT3, SAM Audio, audio-separator, pyannote and SepFormer. It also implements mono conversion, stem normalization and ordering, MIDI filtering, segment timing and SAM overlap-add. Rebuild before running any command, including setup and doctor.

The console entry point and the isolated worker scripts bind Python libraries through [runtime.py](src/slurpee/runtime.py). Each Flow invocation receives its own synchronous callback. The first exception disables subsequent operations and is re-raised on return. The shared object has no link-time dependency on a particular Python version. Model weights and inference still use the upstream packages.

~~~sh
slurpee doctor
slurpee input.wav --no-transcribe --no-midi
slurpee input.wav --no-transcribe --midi-engine basic-pitch
~~~

## Implementation

Classical analysis runs in the main environment. No model installation is needed for the following command.

```sh
slurpee input.wav --no-midi --no-transcribe --deecho --dereverb
```

| Source | Processing in Flow |
|---|---|
| [Shared kernels](dsp.flow) | Inverse comb, log spectrum, SI-SDR, cascaded biquads, masks, fades, chroma, mode scoring, peak estimation, beat lag and complex prediction |
| [Restoration](kernels/restoration.flow) | Median absolute deviation echo detection, Butterworth pole design, windows, frame extraction, synthesis normalization, WPE history, weighting and block crossfades |
| [Speakers](kernels/speakers.flow) | Kaiser polyphase resampling, activity and entry padding, spectral power, correlation guards, gain fitting, stem mixing and permutation scoring |
| [Music](kernels/music.flow) | Constant-Q wavelets, spectral projection, parabolic pitch interpolation, tuning histogram, mel flux, tempo scoring and section profiles |
| [Notes](kernels/notes.flow) | Attack measurements, duplicate and re-trigger merging, overtone rejection and duration trimming |

Python coordinates buffers, octave scheduling, speaker labels, file I/O, reporting, model calls and numerical library operations. SciPy FFT and pyFFTW perform transforms. NumPy provides storage, reductions, matrix products and linear solves, including least-squares fallback for singular bins. SoXR converts the analysis input and decimates octaves. The classical workers no longer call librosa, scipy.signal or nara-wpe. The comparison suite uses those packages as references. Neural workers have separate dependencies.

The default analysis uses 36 bins per octave and a second three-octave bass profile. The MIDI cleanup worker uses 12 bins per octave. The optional peak estimator may return different pitch classes, tuning and tempo. For silence the profiles are zero and the tie-breaking key has no musical significance.

## Measured results

AMD EPYC 9V74 virtual CPU, GCC 14.2 -O3, one numerical library thread. Median wall time after one warm-up per implementation, alternating order. 21 trials for 30 seconds of seeded 16 kHz noise, nine for a four-second stereo WPE excerpt and 15 for each music comparison. Music runs the full analysis worker in-process on a generated 30-second 120 BPM C-major pulse train including WAV and JSON I/O. The two music rows time the baseline independently. Ratios above one favour Schlurpee. No model inference, environment setup or process startup is timed.

| Stage | Original ms | Flow build ms | Ratio | Max abs error |
|---|---:|---:|---:|---:|
| Inverse comb | 1.431 | 0.215 | 6.64× | 0 |
| Cepstrum | 18.146 | 10.701 | 1.70× | 1.6e-16 |
| High-pass | 8.348 | 4.323 | 1.93× | 2.5e-13 |
| SI-SDR | 0.978 | 0.530 | 1.84× | 2e-12 |
| Crossfade | 2.536 | 0.956 | 2.65× | 0 |
| Stereo separation masks + STFT | 164.612 | 98.523 | 1.67× | 1.8e-15 |
| WPE stereo 4s | 165.129 | 101.005 | 1.63× | 1.7e-10 |
| Music CQT | 148.443 | 72.258 | 2.05× | equal JSON |
| Music peak estimator | 137.640 | 63.781 | 2.16× | - |

Original returned C Ionian (major), 117.5 BPM, A4 438.98 Hz.

Peak estimator returned C Ionian (major), 117.5 BPM, A4 440.0 Hz.


[Raw timings](timings.json) record individual measurements in milliseconds. The harness checks numerical agreement at absolute tolerance 1e-8 and relative tolerance 1e-6. It requires identical JSON on the default music fixture. The optional peak estimator uses a different algorithm and has no equality assertion. The warm run excludes FFT planning. These results apply to the hybrid application on synthetic inputs, including the FFT implementations and Python orchestration.

## Validation

The tests include mono and stereo WPE comparisons at 16, 44.1 and 48 kHz, float32 and float64 constant-Q reference checks, polyphase conversion including fractional ratios, a 50-second tempo test across batch boundaries, and a worker run with MIDI note weights. The tests use synthetic signals. They do not run pretrained transcription or separation models.

The build concatenates the Flow modules, type-checks with the pinned bootstrap and compiles the generated C at -O3. Rebuild after changing a Flow source. The binary is local to the checkout.
