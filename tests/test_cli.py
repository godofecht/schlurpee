from slurpee.cli import parse


def test_bare_source_means_run_with_default_steps():
    a = parse(["https://youtu.be/lXJaRmZCmi4"])
    assert a.cmd == "run"
    assert a.src == "https://youtu.be/lXJaRmZCmi4"
    assert (a.transcribe, a.midi, a.analyze) == (True, True, True)
    assert (a.dereverb, a.deecho, a.separate) == (None, None, None)


def test_flags_toggle_steps():
    a = parse(["run", "song.mp3", "--no-transcribe", "--separate", "harp", "--dereverb", "--deecho"])
    assert a.transcribe is False
    assert a.separate == "harp"
    assert a.dereverb and a.deecho


def test_setup_lists_envs():
    a = parse(["setup", "music", "whisper"])
    assert a.cmd == "setup" and a.envs == ["music", "whisper"]


def test_engine_defaults_and_choices():
    a = parse(["song.mp3", "--dereverb", "--deecho"])
    assert (a.dereverb, a.deecho, a.midi_engine) == ("wpe", "cepstrum", "basic-pitch")
    a = parse(["song.mp3", "--dereverb", "roformer", "--deecho", "uvr", "--midi-engine", "yourmt3"])
    assert (a.dereverb, a.deecho, a.midi_engine) == ("roformer", "uvr", "yourmt3")


def test_range_flags_parse_clock_times():
    a = parse(["https://youtu.be/lXJaRmZCmi4", "--start", "1:23", "--end", "2:45"])
    assert (a.start, a.end) == (83, 165)
    a = parse(["song.mp3"])
    assert (a.start, a.end) == (None, None)


def test_speakers_flag_takes_optional_count():
    assert parse(["song.mp3"]).speakers is None
    assert parse(["song.mp3", "--speakers"]).speakers == 0
    assert parse(["song.mp3", "--speakers", "3"]).speakers == 3


def test_overlaps_flag_defaults_to_calibration_and_can_skip_it():
    assert parse(["song.mp3", "--speakers"]).overlaps == "auto"
    assert parse(["song.mp3", "--speakers", "--overlaps", "pyannote"]).overlaps == "pyannote"
    assert parse(["song.mp3", "--speakers", "--overlaps", "sepformer"]).overlaps == "sepformer"
