import shutil
import subprocess
import sys
from pathlib import Path

from slurpee.text import range_suffix, slugify


def ffmpeg():
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    import imageio_ffmpeg

    return imageio_ffmpeg.get_ffmpeg_exe()


def is_url(src):
    return src.startswith(("http://", "https://"))


def to_wav(src, dst, start=None, end=None):
    trim = (["-ss", str(start)] if start else []) + (["-to", str(end)] if end is not None else [])
    cmd = [ffmpeg(), "-loglevel", "error", "-y", "-i", str(src), *trim, "-vn", "-c:a", "pcm_s16le", str(dst)]
    subprocess.run(cmd, check=True)
    return dst


def js_runtimes():
    """yt-dlp needs a JS runtime for YouTube challenges; the bundled deno lives next to our python."""
    bundled = Path(sys.executable).parent / "deno"
    if bundled.exists():
        return {"deno": {"path": str(bundled)}}
    for name in ("deno", "node", "bun"):
        if shutil.which(name):
            return {name: {"path": shutil.which(name)}}
    return {}


def ydl_opts(tmp, start=None, end=None):
    opts = {
        "js_runtimes": js_runtimes(),
        "format": "bestaudio/best",
        "outtmpl": str(tmp / "%(title)s [%(id)s].%(ext)s"),
        "ffmpeg_location": ffmpeg(),
        "quiet": True,
        "noprogress": True,
        "noplaylist": True,
    }
    if start is not None or end is not None:
        from yt_dlp.utils import download_range_func

        opts["download_ranges"] = download_range_func(None, [(start or 0, float("inf") if end is None else end)])
        opts["force_keyframes_at_cuts"] = True
    return opts


def _download(url, tmp, start=None, end=None):
    import yt_dlp

    with yt_dlp.YoutubeDL(ydl_opts(tmp, start, end)) as ydl:
        info = ydl.extract_info(url, download=True)
        return Path(ydl.prepare_filename(info)), info


def fetch(src, out_root, start=None, end=None):
    """Get `src` (URL or file), cut to [start, end] seconds, into <out_root>/<slug>/source.wav. Returns (workdir, wav)."""
    out_root = Path(out_root)
    suffix = range_suffix(start, end)
    if is_url(src):
        tmp = out_root / ".download"
        tmp.mkdir(parents=True, exist_ok=True)
        path, info = _download(src, tmp, start, end)
        name = info.get("title") or path.stem
        trim = (None, None)
    else:
        path, info = Path(src), None
        name = path.stem
        trim = (start, end)
    workdir = out_root / "-".join(filter(None, [slugify(name), suffix]))
    workdir.mkdir(parents=True, exist_ok=True)
    wav = to_wav(path, workdir / "source.wav", *trim)
    if info:
        lines = [info.get("webpage_url", src), info.get("title", ""), *filter(None, [suffix])]
        (workdir / "source.url").write_text("\n".join(lines) + "\n")
        shutil.rmtree(tmp, ignore_errors=True)
    return workdir, wav
