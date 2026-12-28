import json
import sys
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy.signal import resample_poly

from slurpee import speakers, music, echo, dereverb


@pytest.mark.parametrize("up,down", [(1,1), (2,1), (1,3), (160,147), (441,160)])
def test_polyphase_padding(up, down):
    x = np.random.default_rng(2).normal(size=2111)
    ref = resample_poly(x, up, down)
    actual = speakers._to_rate(x, down, up, len(ref)+9)
    np.testing.assert_allclose(actual, np.pad(ref,(0,9)), atol=1e-12)


@pytest.mark.parametrize("rate,hop,bands,octaves", [(16000,64,12,7), (22050,2048,36,3), (22050,2048,36,7)])
@pytest.mark.parametrize("dtype", [np.float32, np.float64])
def test_octaves(rate, hop, bands, octaves, dtype):
    librosa = pytest.importorskip("librosa")
    y = np.random.default_rng(19).normal(size=rate*5+17).astype(dtype)
    ref = abs(librosa.cqt(y, sr=rate, hop_length=hop, tuning=.13,
                          bins_per_octave=bands, n_bins=bands*octaves))
    actual = music.constant_q(y,rate,hop,.13,octaves,bands)
    np.testing.assert_allclose(actual, ref, rtol=1e-6, atol=2e-6 if dtype == np.float32 else 1e-10)


@pytest.mark.parametrize("rate,channels", [(16000,2),(44100,1),(48000,2)])
def test_wpe_frame_edges(rate, channels):
    wpe = pytest.importorskip("nara_wpe.wpe").wpe
    utils = pytest.importorskip("nara_wpe.utils")
    x = np.random.default_rng(17).normal(size=(rate+117,channels))
    size, hop = dereverb._params(rate)
    y = utils.stft(x.T,size=size,shift=hop).transpose(2,0,1)
    z = wpe(y,taps=3,delay=2,iterations=2,statistics_mode="full")
    ref = utils.istft(z.transpose(1,2,0),size=size,shift=hop).T[:len(x)]
    np.testing.assert_allclose(dereverb.dereverb(x,rate,3,2,2),ref,atol=1e-8,rtol=1e-6)


def test_echo_small_region():
    assert echo.detect_echo(np.ones(8), 16000) is None


def test_worker_no_music_backend(tmp_path):
    sr = 22050
    t = np.arange(sr*4)/sr
    wav, out, csv = (tmp_path/n for n in ("sample.wav","report.json","notes.csv"))
    sf.write(wav, np.sin(2*np.pi*440*t)*np.exp(-6*(t%.5)), sr)
    csv.write_text("pitch,start,end,velocity,is_drum\n48,0,2,90,0\n41,0,3,127,1\n")
    worker = Path(music.__file__).parent/"workers"/"analyze_worker.py"
    subprocess.run([sys.executable, str(worker), str(wav), str(out), str(csv)],check=True)
    report = json.loads(out.read_text())
    assert report["pitch_classes"]["C"] == 1
    assert report["pitch_classes"]["F"] == 0
    assert report["sections_30s"][0]["top"][0] == "A"


def test_tempo_across_batches():
    librosa = pytest.importorskip("librosa")
    t = np.arange(22050*50)/22050
    y = (np.sin(440*2*np.pi*t)*np.exp(-8*(t%.5))).astype("f")
    estimate = music.tuning_tempo(y,22050)
    expected = (librosa.estimate_tuning(y=y, sr=22050),
                float(np.atleast_1d(librosa.beat.beat_track(y=y, sr=22050)[0])[0]))
    np.testing.assert_allclose(estimate,expected,atol=1e-8)
