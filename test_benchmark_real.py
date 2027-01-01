import tempfile
import unittest
from pathlib import Path
import numpy as np
from scipy.io import wavfile
import benchmark_real as bench


class RealAudioTests(unittest.TestCase):
    def test_stereo_and_manifest(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            src = folder / "take.WAV"
            data = np.random.default_rng(42).standard_normal((32000, 2)) * .1
            wavfile.write(src, 8000, data.astype(np.float32))
            before = bench.fixtures(folder)
            mono, stereo = bench.prepare(src, folder / "converted.wav")
            self.assertEqual(mono.shape, (88200,))
            self.assertEqual(stereo.shape, (64000, 2))
            wavfile.write(src, 8000, -data)
            self.assertNotEqual(before[src.name], bench.fixtures(folder)[src.name])

    def test_workers(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            pkg = root / "src/slurpee"
            (pkg / "workers").mkdir(parents=True)
            (pkg / "__init__.py").touch()
            (pkg / "filters.py").write_text("def highpass(x, sr, hz): return x")
            (pkg / "dereverb.py").write_text("def dereverb(x, sr): return x")
            (pkg / "workers/analyze_worker.py").write_text("""
import json, os, sys
from pathlib import Path
Path(sys.argv[2]).write_text(json.dumps(dict(key=dict(tonic='A', mode='minor'),
    tempo_bpm=120, tuning_cents=int(os.environ['SCHLURPEE_FAST']), pitch_classes={'A':1})))
""")
            def worker(i):
                return bench.worker(root, root/'in.wav', root/f'{i}.json', np.ones(4), np.ones((4, 2)))
            with worker(0) as left, worker(1) as right:
                for stage in ("peak", "cqt", "highpass", "wpe"):
                    row = bench.measure([left, right], stage, 2)
                    self.assertEqual(len(row["upstream_ms"]), 2)
                    self.assertEqual(row["speedup"] is None, stage == "peak")
                    if stage == "peak":
                        self.assertEqual(row["cents_delta"], 1)

    def test_dsp_mismatch(self):
        self.assertFalse(bench.difference(np.zeros(3), np.ones(3))["equal"])
        with self.assertRaises(ValueError):
            bench.difference(np.ones(3), np.array([1, np.nan, 1]))
