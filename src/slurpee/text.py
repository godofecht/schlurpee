import re


def _norm(text):
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def collapse_repeats(segments, keep=2):
    """Drop whisper hallucination loops: keep at most `keep` consecutive segments with the same text."""
    out, run = [], 0
    for s in segments:
        if out and _norm(s["text"]) == _norm(out[-1]["text"]):
            run += 1
        else:
            run = 1
        if run <= keep:
            out.append(s)
    return out


def slugify(name):
    name = re.sub(r"\s*\[[A-Za-z0-9_-]{11}\]\s*$", "", name)
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def srt_time(t):
    ms = int(round(t * 1000))
    h, ms = divmod(ms, 3600000)
    m, ms = divmod(ms, 60000)
    s, ms = divmod(ms, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def to_srt(segments):
    lines = []
    for i, s in enumerate(segments, 1):
        tag = f"[{s['speaker']}] " if s.get("speaker") else ""
        lines += [str(i), f"{srt_time(s['start'])} --> {srt_time(s['end'])}", tag + s["text"].strip(), ""]
    return "\n".join(lines)


def to_txt(segments):
    return "".join((f"{s['speaker']}: " if s.get("speaker") else "") + s["text"].strip() + "\n" for s in segments)


def _overlap(seg, turns):
    return sum(max(0.0, min(seg["end"], t["end"]) - max(seg["start"], t["start"])) for t in turns)


def merge_speaker_transcripts(per_speaker, turns, min_own=0.5):
    """Combine transcripts of each speaker's stem. A segment is kept only if at least `min_own` of it
    falls inside that speaker's own turns; the rest is the other voices leaking into the stem."""
    out = []
    for name, segs in per_speaker.items():
        own = [t for t in turns if t["speaker"] == name]
        for seg in segs:
            if _overlap(seg, own) >= min_own * max(seg["end"] - seg["start"], 1e-9):
                out.append({**seg, "speaker": name})
    return sorted(out, key=lambda seg: seg["start"])


def parse_time(text):
    """Seconds from "83.5", "1:23" or "1:02:03"."""
    if text is None:
        return None
    total = 0.0
    for part in str(text).split(":"):
        total = total * 60 + float(part)
    return total


def _clock(t):
    h, rest = divmod(int(round(t)), 3600)
    m, s = divmod(rest, 60)
    return f"{h}h{m:02d}m{s:02d}s" if h else f"{m}m{s:02d}s"


def range_suffix(start, end):
    if start is None and end is None:
        return ""
    return f"{_clock(start or 0)}-{'end' if end is None else _clock(end)}"
