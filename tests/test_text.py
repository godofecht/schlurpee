from slurpee.text import collapse_repeats, slugify


def seg(t, s=0.0, e=1.0):
    return {"start": s, "end": e, "text": t}


def test_collapse_repeats_drops_hallucinated_loops():
    segs = [seg("Hello."), seg("And you're using the harmonics.")] + [seg(" and you're using the harmonics") for _ in range(50)] + [seg("Bye.")]
    out = collapse_repeats(segs, keep=2)
    texts = [s["text"] for s in out]
    assert texts[0] == "Hello."
    assert texts[-1] == "Bye."
    assert len(out) == 4


def test_slugify_strips_youtube_id_and_punctuation():
    assert slugify("The Magic Mixolydian Mode [lXJaRmZCmi4]") == "the-magic-mixolydian-mode"


def test_parse_time_accepts_seconds_and_clock_forms():
    from slurpee.text import parse_time

    assert parse_time("83.5") == 83.5
    assert parse_time("1:23") == 83
    assert parse_time("1:02:03") == 3723
    assert parse_time(None) is None


def test_range_suffix_names_the_clip():
    from slurpee.text import range_suffix

    assert range_suffix(83, 165) == "1m23s-2m45s"
    assert range_suffix(None, 90.5) == "0m00s-1m30s"
    assert range_suffix(3723, None) == "1h02m03s-end"
    assert range_suffix(None, None) == ""


def test_transcript_text_and_srt_show_speaker():
    from slurpee.text import to_srt, to_txt

    segs = [{"start": 0, "end": 1, "text": " Hi.", "speaker": "speaker1"}, {"start": 1, "end": 2, "text": " Yo."}]
    assert to_txt(segs) == "speaker1: Hi.\nYo.\n"
    assert "[speaker1] Hi." in to_srt(segs)


def test_merge_speaker_transcripts_tags_sorts_and_drops_leaked_segments():
    from slurpee.text import merge_speaker_transcripts

    turns = [
        {"start": 0.0, "end": 8.0, "speaker": "speaker1"},
        {"start": 4.0, "end": 12.0, "speaker": "speaker2"},
    ]
    per_speaker = {
        "speaker1": [
            {"start": 0.0, "end": 5.0, "text": "harp"},
            {"start": 9.0, "end": 11.0, "text": "leaked from speaker2"},
        ],
        "speaker2": [{"start": 3.5, "end": 12.5, "text": "mixolydian"}],
    }
    out = merge_speaker_transcripts(per_speaker, turns)
    assert [(s["speaker"], s["text"]) for s in out] == [("speaker1", "harp"), ("speaker2", "mixolydian")]
