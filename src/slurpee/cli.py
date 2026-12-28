import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import soundfile as sf

from slurpee import envs
from slurpee.text import collapse_repeats, merge_speaker_transcripts, parse_time, to_srt, to_txt

COMMANDS = {"run", "setup", "doctor"}


def parse(argv):
    if argv and argv[0] not in COMMANDS and not argv[0].startswith("-"):
        argv = ["run", *argv]
    p = argparse.ArgumentParser(prog="slurpee", description="Slurp audio from a URL or file and analyze it.")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="fetch + process (default when given a URL or file)")
    r.add_argument("src", help="YouTube (any yt-dlp) URL or local audio/video file")
    r.add_argument("--start", type=parse_time, metavar="TIME", help="start of the clip: seconds, M:SS or H:MM:SS")
    r.add_argument("--end", type=parse_time, metavar="TIME", help="end of the clip: seconds, M:SS or H:MM:SS")
    r.add_argument("-o", "--out", default="slurped", help="output root (default: ./slurped)")
    r.add_argument("--transcribe", action=argparse.BooleanOptionalAction, default=True, help="whisper transcript")
    r.add_argument("--midi", action=argparse.BooleanOptionalAction, default=True, help="basic-pitch MIDI")
    r.add_argument("--analyze", action=argparse.BooleanOptionalAction, default=True, help="tuning/key/mode/tempo")
    r.add_argument("--midi-engine", choices=["basic-pitch", "yourmt3"], default="basic-pitch",
                   help="basic-pitch (fast, one instrument) or yourmt3 (multi-instrument + drums, slower)")
    r.add_argument("--deecho", nargs="?", const="cepstrum", metavar="ENGINE",
                   help="cepstrum (default, single discrete echo), uvr, uvr-aggressive, or an audio-separator model file")
    r.add_argument("--dereverb", nargs="?", const="wpe", metavar="ENGINE",
                   help="wpe (default), roformer, roformer-gentle, roformer-echo, uvr, or an audio-separator model file")
    r.add_argument("--separate", metavar="PROMPT", help='SAM-Audio text-prompted separation, e.g. "harp"')
    r.add_argument("--speakers", nargs="?", const=0, type=int, metavar="N",
                   help="split voices into stems/speaker1.wav ... (pyannote); N = speaker count, omit to detect")
    r.add_argument("--overlaps", choices=["auto", "pyannote", "sepformer"], default="auto",
                   help="with --speakers, how to split overlapping speech: auto (test both separators on the "
                        "recording's own speech and pick one), pyannote (skip the test and SepFormer), sepformer")
    r.add_argument("--whisper-model", default="large-v3-turbo")
    r.add_argument("--lang", default="auto", help="language code or auto")
    r.add_argument("--min-velocity", type=int, default=40, help="clean.mid velocity floor")
    r.add_argument("--min-dur", type=float, default=0.08, help="clean.mid min note length (s)")

    s = sub.add_parser("setup", help="pre-install backend envs")
    s.add_argument("envs", nargs="*", default=list(envs.ENVS), choices=list(envs.ENVS))

    sub.add_parser("doctor", help="show tool and backend status")
    return p.parse_args(argv)


def log(msg):
    print(f"slurpee: {msg}", file=sys.stderr, flush=True)


def whisper(wav, raw, model, lang):
    envs.run_worker("whisper", "whisper_worker", wav, raw, model, lang)
    data = json.loads(raw.read_text())
    raw.unlink()
    return data, collapse_repeats(data["segments"])


def transcribe(wav, workdir, model, lang, turns=None, stems=None):
    """Transcribe `wav`, or with `stems` ({speaker: wav}) each speaker's stem, merged by time."""
    raw = workdir / "transcript.raw.json"
    if stems:
        per_speaker = {}
        for name, stem in stems.items():
            data, per_speaker[name] = whisper(stem, raw, model, lang)
            log(f"transcript: {name}: {len(per_speaker[name])} segments")
        segs = merge_speaker_transcripts(per_speaker, turns)
        dropped = sum(map(len, per_speaker.values())) - len(segs)
        log(f"transcript: {len(segs)} segments from {len(stems)} speakers ({dropped} outside their speaker's turns dropped)")
    else:
        data, segs = whisper(wav, raw, model, lang)
        log(f"transcript: {len(segs)} segments ({len(data['segments']) - len(segs)} repeated dropped)")
    (workdir / "transcript.json").write_text(json.dumps({**data, "segments": segs}, indent=1))
    (workdir / "transcript.srt").write_text(to_srt(segs))
    (workdir / "transcript.txt").write_text(to_txt(segs))


def separator(wav, workdir, engine, kind):
    from slurpee.separator import pick_dry, resolve_model

    model = resolve_model(engine, kind)
    log(f"{kind}: audio-separator {model}")
    files = envs.run_worker("separator", "separator_worker", wav, model, workdir / kind, envs.home() / "models", capture=True)
    out = workdir / f"{kind}.wav"
    Path(pick_dry(files)).replace(out)
    return out


def deecho(wav, workdir):
    from slurpee.echo import detect_echo, remove_echo

    x, sr = sf.read(wav, always_2d=True)
    found = detect_echo(x.mean(1), sr)
    if not found:
        log("deecho: no discrete echo found, skipping")
        return wav, None
    delay, gain = found
    log(f"deecho: echo at {1000 * delay / sr:.1f} ms, gain {gain:.2f} ({20 * np.log10(gain):.1f} dB)")
    y = np.stack([remove_echo(x[:, c], delay, gain) for c in range(x.shape[1])], 1)
    out = workdir / "deecho.wav"
    sf.write(out, y / max(1.0, np.abs(y).max()), sr, subtype="PCM_24")
    return out, {"delay_ms": round(1000 * delay / sr, 2), "gain": round(gain, 3)}


def dereverb(wav, workdir):
    from slurpee.dereverb import dereverb as wpe

    x, sr = sf.read(wav, always_2d=True)
    log(f"dereverb: WPE on {x.shape[1]} ch, {len(x) / sr:.0f} s")
    y = wpe(x, sr)
    out = workdir / "dereverb.wav"
    sf.write(out, y / max(1.0, np.abs(y).max()), sr, subtype="PCM_24")
    return out


def separate(wav, workdir, prompt):
    stems = workdir / "stems"
    stems.mkdir(exist_ok=True)
    slug = "".join(c if c.isalnum() else "-" for c in prompt.lower()).strip("-")
    target, residual = stems / f"{slug}.wav", stems / f"not-{slug}.wav"
    log(f'separate: SAM-Audio "{prompt}" (needs Hugging Face access to facebook/sam-audio-large)')
    envs.run_worker("sam", "sam_worker", wav, prompt, target, residual)
    return target


def sepformer_overlaps(workdir, plan, original, sr, turns, mode):
    """SepFormer estimates for the plan's overlap regions, if `mode` is "sepformer", or if "auto" and it
    separates a calibration clip cut from this recording clearly better than pyannote.
    Returns (overlap_est for build_stems or None, summary)."""
    import shutil

    from slurpee import calibrate as cal
    from slurpee.speakers import _to_rate

    tmp = workdir / "stems" / ".sepformer"
    tmp.mkdir(parents=True, exist_ok=True)
    mono = original.mean(1)
    excerpts = cal.sepformer_excerpts(plan, len(mono), sr)
    files = []
    for j, (a, b, _) in enumerate(excerpts):
        sf.write(tmp / f"excerpt{j}.wav", mono[a:b], sr, subtype="FLOAT")
        files.append(tmp / f"excerpt{j}.wav")
    calib = None
    if mode == "auto":
        calib = cal.calibration_clip(_to_rate(mono, sr, 16000, int(len(mono) * 16000 / sr)), 16000, turns)
        if calib is None:
            shutil.rmtree(tmp)
            return None, "pyannote (too little solo speech to calibrate)"
        sf.write(tmp / "calib.wav", calib["clip"], 16000, subtype="FLOAT")
        files.append(tmp / "calib.wav")
        log("speakers: calibrating overlap separation on a clip of this recording")
        envs.run_worker("speakers", "speakers_worker", tmp / "calib.wav", tmp / "calib_pyannote", tmp / "calib.json", 2)
    envs.run_worker("speakers", "sepformer_worker", envs.home() / "models" / "sepformer-libri2mix", tmp / "out", *files)
    summary = "sepformer (forced)"
    if calib:
        cp = [sf.read(f)[0] for f in sorted((tmp / "calib_pyannote").glob("*.wav"))]
        cp = (cp + [np.zeros(len(calib["clip"]))] * 2)[:2]
        cs = sf.read(tmp / "out" / "calib.wav")[0]
        cs = [_to_rate(cs[:, c], 8000, 16000, len(calib["clip"])) for c in range(2)]
        sp = cal.score(cp, calib["truths"], calib["clip"], 16000, calib["overlap"])
        ss = cal.score(cs, calib["truths"], calib["clip"], 16000, calib["overlap"])
        pick = cal.choose(sp, ss)
        summary = f"{pick} (calibration: sepformer {ss:.1f} dB, pyannote {sp:.1f} dB)"
        if pick == "pyannote":
            shutil.rmtree(tmp)
            return None, summary
    est = {k: np.zeros(len(mono)) for k in plan["names"]}
    overlap_est = {}
    for j, (a, b, idx) in enumerate(excerpts):
        y = sf.read(tmp / "out" / f"excerpt{j}.wav")[0]
        res = cal.assign_excerpt(plan, (a, b), idx, [_to_rate(y[:, c], 8000, sr, b - a) for c in range(2)], mono)
        if res:
            for k, v in res.items():
                est[k][a:b] = v
            overlap_est.update({i: (est, 8000) for i in idx})
    shutil.rmtree(tmp)
    return overlap_est, summary


def speakers(wav, workdir, count, overlaps="auto"):
    import shutil

    from slurpee.speakers import build_stems, drop_short_turns, plan_stems

    log(f"speakers: pyannote separation, {count or 'auto'} speakers")
    sep_dir = workdir / "stems" / ".separated"
    envs.run_worker("speakers", "speakers_worker", wav, sep_dir, workdir / "speakers.json", count)
    data = json.loads((workdir / "speakers.json").read_text())
    turns = drop_short_turns(data["turns"], 0.1)
    names = sorted({t["speaker"] for t in turns})
    original, sr = sf.read(wav, always_2d=True)
    separated = {}
    for n in names:
        separated[n], sep_sr = sf.read(sep_dir / f"{n}.wav")
    plan = plan_stems(original, sr, separated, sep_sr, turns)
    overlap_est, method = None, "pyannote"
    if plan["regions"] and overlaps != "pyannote":
        overlap_est, method = sepformer_overlaps(workdir, plan, original, sr, turns, overlaps)
    log(f"speakers: overlaps split with {method}")
    for n, y in build_stems(original, sr, plan, overlap_est=overlap_est).items():
        sf.write(workdir / "stems" / f"{n}.wav", y / max(1.0, np.abs(y).max()), sr, subtype="PCM_24")
    shutil.rmtree(sep_dir)
    (workdir / "speakers.json").write_text(json.dumps({**data, "turns": turns, "overlaps": method}, indent=1))
    log(f"speakers: {len(names)} found, {len(turns)} turns, {len(plan['regions'])} overlaps")
    return turns, names, method


def report(workdir, info):
    lines = [f"# {workdir.name}", ""]
    if (workdir / "source.url").exists():
        lines += [f"Source: {(workdir / 'source.url').read_text().splitlines()[0]}", ""]
    lines += ["## Steps", ""] + [f"- {k}: {v}" for k, v in info.items()] + [""]
    a = workdir / "analysis.json"
    if a.exists():
        d = json.loads(a.read_text())
        k = d["key"]
        lines += [
            "## Analysis",
            "",
            f"- Key/mode: **{k['tonic']} {k['mode']}** (notes of {k['parent_major']} major; out-of-scale weight {k['out_of_scale_weight']})",
            f"- Tuning: A4 = {d['a4_hz']} Hz ({d['tuning_cents']:+} cents)",
            f"- Tempo estimate: {d['tempo_bpm']} BPM",
            "- Pitch classes: " + ", ".join(f"{n} {w}" for n, w in d["pitch_classes"].items()),
            "- Bass: " + ", ".join(f"{n} {w}" for n, w in d["bass"].items()),
            "",
        ]
    (workdir / "REPORT.md").write_text("\n".join(lines))


def run(a):
    from slurpee.fetch import fetch

    workdir, src_wav = fetch(a.src, a.out, a.start, a.end)
    log(f"fetched -> {src_wav}")
    info = {"source": src_wav.name}
    turns = stems = None
    if a.speakers is not None:
        turns, names, method = speakers(src_wav, workdir, a.speakers, a.overlaps)
        stems = {n: workdir / "stems" / f"{n}.wav" for n in names}
        info["speakers"] = ", ".join(f"stems/{n}.wav" for n in names) + f"; turns in speakers.json; overlaps: {method}"
    if a.transcribe:
        transcribe(src_wav, workdir, a.whisper_model, a.lang, turns, stems)
        info["transcript"] = "transcript.txt / .srt / .json" + (", one pass per speaker stem" if stems else "")
    music = src_wav
    if a.deecho == "cepstrum":
        music, echo = deecho(music, workdir)
        info["deecho"] = echo or "no echo found"
    elif a.deecho:
        music = separator(music, workdir, a.deecho, "deecho")
        info["deecho"] = f"{music.name} ({a.deecho})"
    if a.dereverb == "wpe":
        music = dereverb(music, workdir)
        info["dereverb"] = f"{music.name} (wpe)"
    elif a.dereverb:
        music = separator(music, workdir, a.dereverb, "dereverb")
        info["dereverb"] = f"{music.name} ({a.dereverb})"
    if a.separate:
        music = separate(music, workdir, a.separate)
        info["separate"] = f"stems/{music.name}"
    if a.midi and a.midi_engine == "yourmt3":
        repo = Path(os.environ.get("SLURPEE_YOURMT3_DIR", envs.home() / "src" / "YourMT3"))
        envs.run_worker("yourmt3", "yourmt3_worker", music, workdir / "midi", repo)
        info["midi"] = f"midi/yourmt3.mid (from {music.name})"
    elif a.midi:
        envs.run_worker("music", "midi_worker", music, workdir / "midi", a.min_velocity, a.min_dur)
        info["midi"] = f"midi/raw.mid, midi/clean.mid (from {music.name})"
    if a.analyze:
        extra = [workdir / "midi" / "notes.csv"] if a.midi else []
        envs.run_worker("music", "analyze_worker", music, workdir / "analysis.json", *extra)
        info["analysis"] = f"analysis.json (from {music.name})"
    report(workdir, info)
    log(f"done -> {workdir}/REPORT.md")


def doctor():
    import shutil

    from slurpee.fetch import ffmpeg

    print(f"uv:     {shutil.which('uv') or 'MISSING (needed for backends)'}")
    print(f"ffmpeg: {ffmpeg()}")
    print(f"home:   {envs.home()}")
    for name in envs.ENVS:
        marker = envs.env_dir(name) / ".slurpee-spec"
        print(f"env {name:8s} {'installed' if marker.exists() else 'not installed (auto on first use)'}")


def main(argv=None):
    a = parse(sys.argv[1:] if argv is None else argv)
    if a.cmd == "run":
        run(a)
    elif a.cmd == "setup":
        for name in a.envs:
            envs.ensure_env(name)
    elif a.cmd == "doctor":
        doctor()
