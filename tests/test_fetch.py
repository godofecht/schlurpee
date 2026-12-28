import numpy as np
import soundfile as sf

from slurpee.fetch import fetch, is_url


def test_is_url():
    assert is_url("https://www.youtube.com/watch?v=lXJaRmZCmi4")
    assert not is_url("song.mp3")


def test_fetch_local_file_converts_to_wav(tmp_path):
    src = tmp_path / "My Song [lXJaRmZCmi4].flac"
    sf.write(src, np.zeros((8000, 2)), 8000)
    workdir, wav = fetch(str(src), tmp_path / "out")
    assert workdir == tmp_path / "out" / "my-song"
    data, sr = sf.read(wav)
    assert sr == 8000 and data.shape == (8000, 2)


def test_fetch_local_file_trims_to_range(tmp_path):
    src = tmp_path / "talk.wav"
    sf.write(src, np.arange(3 * 8000) / (3 * 8000), 8000)
    workdir, wav = fetch(str(src), tmp_path / "out", start=1.0, end=2.0)
    assert workdir == tmp_path / "out" / "talk-0m01s-0m02s"
    data, sr = sf.read(wav)
    assert len(data) == 8000
    assert abs(data[0] - 1 / 3) < 0.01


def test_download_opts_request_only_the_range(tmp_path):
    from slurpee.fetch import ydl_opts

    assert "download_ranges" not in ydl_opts(tmp_path)
    opts = ydl_opts(tmp_path, start=83, end=165)
    assert list(opts["download_ranges"]({"duration": 600}, None)) == [{"start_time": 83, "end_time": 165}]
    opts = ydl_opts(tmp_path, start=83)
    assert list(opts["download_ranges"]({"duration": 600}, None)) == [{"start_time": 83, "end_time": float("inf")}]
