import numpy as np

from slurpee.echo import detect_echo, remove_echo


def make_echo(delay, gain, sr=16000, seconds=4.0, seed=0):
    rng = np.random.default_rng(seed)
    s = rng.standard_normal(int(sr * seconds))
    x = s.copy()
    x[delay:] += gain * s[:-delay]
    return s, x


def test_detect_echo_finds_delay_and_gain():
    _, x = make_echo(delay=4000, gain=0.5)
    delay, gain = detect_echo(x, sr=16000)
    assert abs(delay - 4000) <= 1
    assert 0.4 < gain < 0.6


def test_detect_echo_returns_none_for_dry_signal():
    rng = np.random.default_rng(1)
    assert detect_echo(rng.standard_normal(64000), sr=16000) is None


def test_remove_echo_recovers_source():
    s, x = make_echo(delay=4000, gain=0.5)
    y = remove_echo(x, delay=4000, gain=0.5)
    err = np.sum((y - s) ** 2) / np.sum(s**2)
    assert err < 1e-6


def test_detect_echo_ignores_faint_echo():
    _, x = make_echo(delay=4000, gain=0.02)
    assert detect_echo(x, sr=16000) is None


def test_detect_echo_ignores_peak_at_search_edge():
    _, x = make_echo(delay=320, gain=0.5)
    assert detect_echo(x, sr=16000, min_delay=0.02) is None
