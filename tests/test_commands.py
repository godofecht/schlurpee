import ctypes as ct
import json
import runpy
import sys
from types import SimpleNamespace as Obj

import numpy as np
import pytest

from slurpee import cli, envs
from slurpee.runtime import execute, lib


def test_setup(monkeypatch):
    installed = []
    monkeypatch.setattr(envs, "ensure_env", installed.append)
    cli.main(["setup"])
    assert installed == list(envs.ENVS)
    with pytest.raises(SystemExit):
        cli.main(["setup", "invalid"])


def test_pipeline(tmp_path, monkeypatch):
    from slurpee import fetch
    calls = []
    monkeypatch.setattr(fetch, "fetch", lambda *args: (tmp_path, tmp_path / "source.wav"))
    monkeypatch.setattr(envs, "run_worker", lambda env, name, *args: calls.append((name, args)))
    cli.main(["song.wav", "--no-transcribe", "--separate", "Bass Drum", "--midi-engine", "yourmt3"])
    assert [name for name, args in calls] == ["sam_worker", "yourmt3_worker", "analyze_worker"]
    assert calls[1][1][0] == calls[2][1][0] == tmp_path / "stems/bass-drum.wav"
    assert calls[2][1][-1] == tmp_path / "midi/notes.csv"
    assert "yourmt3.mid" in (tmp_path / "REPORT.md").read_text()


def test_whisper_binding(tmp_path, monkeypatch):
    class Model:
        def __init__(self, model, **kwargs):
            assert model == "tiny" and kwargs["compute_type"] == "int8"

        def transcribe(self, src, **kwargs):
            assert kwargs["language"] is None and kwargs["beam_size"] == 5
            return iter([Obj(start=0, end=1, text=" Hi ")]), Obj(language="en")

    path = tmp_path / "out.json"
    monkeypatch.setitem(sys.modules, "faster_whisper", Obj(WhisperModel=Model))
    monkeypatch.setattr(sys, "argv", ["worker", "input.wav", str(path), "tiny", "auto"])
    monkeypatch.setattr(sys, "path", sys.path.copy())
    runpy.run_path(str(envs.WORKERS / "whisper_worker.py"))
    assert json.loads(path.read_text()) == {
        "language": "en", "segments": [{"start": 0, "end": 1, "text": "Hi"}]}


def test_failure_stops_callbacks():
    calls = []
    def fail():
        raise SystemExit(9)
    with pytest.raises(SystemExit) as exc:
        execute("midiWorker", {"predict": fail, "raw": calls.append})
    assert exc.value.code == 9 and calls == []


def test_sam():
    chunks = []
    execute("samWorker", {
        "available": lambda name: False, "load": lambda index: 10, "read": lambda rate: 581,
        "infer": lambda start, end: chunks.append((start, end)),
        "mix": lambda start, overlap: None, "write": lambda: None,
    })
    assert chunks == [(0, 300), (280, 580), (560, 581)]
    buf = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
    lib.samMix.argtypes = [buf] * 5 + [ct.c_int32] * 4
    lib.samMix.restype = None
    target, residual, weight = np.zeros((3, 581), np.float32)
    for i, (start, end) in enumerate(chunks):
        x = np.full(end-start, i, np.float32)
        lib.samMix(target, residual, weight, x, -x, start, len(x), 20, end < 581)
    np.testing.assert_allclose(weight, 1, atol=1e-7)
    np.testing.assert_allclose(target[280:300], np.linspace(0, 1, 20), atol=1e-7)
    np.testing.assert_array_equal(target, -residual)


def test_audio_bindings(monkeypatch):
    monkeypatch.syspath_prepend(str(envs.WORKERS))
    from _audio import mono, normalized, filter_notes
    np.testing.assert_array_equal(mono(np.array([[1, 3], [4, -4]], np.float32)), [2, 0])
    np.testing.assert_array_equal(normalized(np.array([-4, 2]), 3), [-1, .5, 0])
    notes = [Obj(start=0, end=end, velocity=v) for end, v in [(.08, 40), (.07, 50), (1, 39)]]
    assert filter_notes([Obj(notes=notes)], 40, .08) == notes[:1]


@pytest.mark.parametrize("entry,results,expected", [
    ("separatorWorker", {"separate": 2}, "create load separate emit emit"),
    ("sepformerWorker", {"count": 2}, "load count read infer write read infer write"),
    ("speakersWorker", {"infer": 2, "cuda": 1}, "read load disable cuda move infer stem stem turns"),
    ("yourmt3Worker", {"infer": 2}, "cached download load prepare infer decode decode mix write events"),
    ("midiWorker", {}, "predict raw events spectrum clean write dropped"),
])
def test_model_sequence(entry, results, expected):
    calls = []
    def bind(name):
        def call(*args):
            calls.append(name)
            return results.get(name, 0)
        return call
    execute(entry, {name: bind(name) for name in expected.split()})
    assert calls == expected.split()


def test_timing_and_speaker_order(monkeypatch):
    monkeypatch.syspath_prepend(str(envs.WORKERS))
    from _audio import segment_starts, speaker_names
    assert segment_starts(3, 4000, 16000) == [0, .25, .5]
    diarization = Obj(labels=lambda: ["a", "b", "c"], label_timeline=lambda lab: [Obj(start=int(lab == "a"))])
    assert speaker_names(diarization) == {"a": "speaker3", "b": "speaker1", "c": "speaker2"}


def test_sam_normalization():
    buf = np.ctypeslib.ndpointer(np.float32, ndim=1, flags="C_CONTIGUOUS")
    lib.samNormalize.argtypes = [buf] * 3 + [ct.c_int32]
    lib.samNormalize.restype = None
    target, residual, weight = np.array([[0, 2], [0, -4], [0, 2]], np.float32)
    lib.samNormalize(target, residual, weight, len(weight))
    np.testing.assert_array_equal(target, [0, 1])
    np.testing.assert_array_equal(residual, [0, -2])
