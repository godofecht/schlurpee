import numpy as np

from slurpee.calibrate import assign_excerpt, calibration_clip, choose, score, sepformer_excerpts

SR = 16000


def tone(f, seconds, amp=0.3):
    return amp * np.sin(2 * np.pi * f * np.arange(int(seconds * SR)) / SR)


def test_calibration_clip_is_a_solo_then_both_then_b_solo():
    x = np.concatenate([tone(200, 8), np.zeros(2 * SR), tone(330, 8)])
    turns = [{"start": 0.0, "end": 8.0, "speaker": "speaker1"}, {"start": 10.0, "end": 18.0, "speaker": "speaker2"}]
    c = calibration_clip(x, SR, turns)
    assert c["speakers"] == ["speaker1", "speaker2"]
    assert len(c["clip"]) == 9 * SR and c["overlap"] == (3.0, 6.0)
    t0, t1 = c["truths"]
    assert np.abs(t0[6 * SR :]).max() == 0 and np.abs(t1[: 3 * SR]).max() == 0
    assert np.allclose(c["clip"], t0 + t1)


def test_calibration_clip_needs_enough_solo_speech():
    x = np.concatenate([tone(200, 1.5), tone(330, 8)])
    turns = [{"start": 0.0, "end": 1.5, "speaker": "speaker1"}, {"start": 1.5, "end": 9.5, "speaker": "speaker2"}]
    assert calibration_clip(x, SR, turns) is None


def test_score_rewards_real_separation_in_either_order():
    a, b = np.zeros(9 * SR), np.zeros(9 * SR)
    a[: 6 * SR], b[3 * SR :] = tone(200, 6), tone(330, 6)
    mix = a + b
    perfect = score([a, b], [a, b], mix, SR, (3.0, 6.0))
    assert perfect > 30
    assert abs(score([b, a], [a, b], mix, SR, (3.0, 6.0)) - perfect) < 1e-6
    assert abs(score([mix, mix], [a, b], mix, SR, (3.0, 6.0))) < 1


def test_choose_needs_sepformer_to_win_by_the_margin():
    assert choose(9.7, 19.2) == "sepformer"
    assert choose(-0.6, 1.2) == "pyannote"
    assert choose(None, None) == "pyannote"
    assert choose(-100.0, 2.3) == "pyannote"  # pyannote failed on the clip, but SepFormer is poor too


def test_sepformer_excerpts_add_context_and_merge_neighbours():
    plan = {"regions": [(10 * SR, 12 * SR), (13 * SR, 14 * SR), (40 * SR, 41 * SR)]}
    ex = sepformer_excerpts(plan, 60 * SR, SR, context=1.5)
    assert [(a / SR, b / SR, idx) for a, b, idx in ex] == [(8.5, 15.5, [0, 1]), (38.5, 42.5, [2])]


def test_assign_excerpt_matches_outputs_to_speakers_and_restores_level():
    n = 6 * SR
    a, b = tone(200, 6), tone(330, 6)
    original = a + b
    plan = {"names": ["speaker1", "speaker2"], "regions": [(SR, 5 * SR)],
            "est": {"speaker1": 0.7 * a + 0.1 * b, "speaker2": 0.6 * b + 0.1 * a},
            "active": {"speaker1": np.ones(n), "speaker2": np.ones(n)}}
    outputs = [-3.0 * b, 0.2 * a]  # swapped, scaled, one polarity-flipped
    est = assign_excerpt(plan, (0, n), [0], outputs, original)
    assert np.allclose(est["speaker1"], a, atol=1e-6) and np.allclose(est["speaker2"], b, atol=1e-6)
