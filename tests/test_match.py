"""Tests for match.py and the reference-matching path through beat.py."""

import numpy as np  # array math
import pytest  # approx comparisons

from vocalpilot.analyze import loudness_lufs  # loudness meter
from vocalpilot.beat import mix_over_beat  # full flow with a profile
from vocalpilot.match import apply_eq, describe_moves, eq_moves, match_vocal  # what we test
from vocalpilot.meters import THIRD_OCTAVES, tonal_curve  # tonal-balance meter
from vocalpilot.mixing_rules import MATCH_RULES, VOCAL_RULES  # settings

SR = 44100  # CD sample rate


def noise(seconds: float = 4.0, seed: int = 0) -> np.ndarray:
    """White noise, one channel."""
    return (0.1 * np.random.default_rng(seed).normal(size=(1, int(SR * seconds)))).astype(np.float32)


def test_flat_eq_changes_nothing():
    x = noise()  # any signal
    assert np.allclose(apply_eq(x, SR, np.zeros(THIRD_OCTAVES.size)), x, atol=1e-5)  # 0 dB everywhere = untouched


def test_eq_boost_lands_where_asked():
    x = noise()  # flat test signal
    g = np.where((THIRD_OCTAVES >= 2000) & (THIRD_OCTAVES <= 4000), 4.0, 0.0)  # +4 dB at 2-4 kHz
    d = tonal_curve(apply_eq(x, SR, g), SR) - tonal_curve(x, SR)  # what changed
    boosted = d[(THIRD_OCTAVES >= 2500) & (THIRD_OCTAVES <= 3150)].mean()  # inside the boost
    untouched = d[(THIRD_OCTAVES >= 400) & (THIRD_OCTAVES <= 1000)].mean()  # well outside it
    assert boosted - untouched == pytest.approx(4.0, abs=0.7)  # +4 dB relative to the rest


def test_eq_moves_are_limited_and_skip_the_lows():
    own = np.zeros(THIRD_OCTAVES.size)  # a flat vocal
    target = np.full(THIRD_OCTAVES.size, 20.0)  # an absurd target: 20 dB more everywhere
    g = eq_moves(own, target)  # the EQ toward it
    assert np.all(np.abs(g) <= MATCH_RULES.max_db + 1e-9)  # never more than the limit
    assert np.all(g[THIRD_OCTAVES < MATCH_RULES.low_hz] == 0)  # the high-pass region is left alone


def test_match_moves_tone_toward_target_and_keeps_loudness():
    x = noise()  # flat "vocal"
    target = tonal_curve(apply_eq(x, SR, np.where(THIRD_OCTAVES >= 2000, 3.0, 0.0)), SR)  # a brighter target
    out, step = match_vocal(x, SR, target)  # match toward it
    before = np.nanmean(np.abs(tonal_curve(x, SR) - target)[THIRD_OCTAVES >= 200])  # distance before
    after = np.nanmean(np.abs(tonal_curve(out, SR) - target)[THIRD_OCTAVES >= 200])  # distance after
    assert after < before  # closer to the references
    assert loudness_lufs(out, SR) == pytest.approx(VOCAL_RULES.target_lufs, abs=0.5)  # loudness kept on target
    assert "Tone match" in step  # explained


def test_describe_moves_is_readable():
    g = np.zeros(THIRD_OCTAVES.size)  # no moves...
    assert "no change" in describe_moves(g)  # ...says so
    g[THIRD_OCTAVES == 400] = -2.5  # one cut
    assert "-2.5 dB around 400 Hz" in describe_moves(g)  # in words


def test_beat_mix_uses_reference_balance():
    vocal = noise(6, seed=1)  # stand-in vocal
    beat = np.repeat(noise(6, seed=2), 2, axis=0)  # stand-in stereo beat
    profile = {  # a minimal reference profile
        "target": {"gap_lu": 2.5},  # references: vocal 2.5 LU over the beat
        "curves": {"vocal": tonal_curve(vocal, SR).tolist()},  # same tone as the vocal: no EQ needed
    }
    _, _, steps = mix_over_beat(vocal, beat, SR, profile=profile)  # full flow with references
    assert any("Balance from your references" in s and "+2.5" in s for s in steps)  # the reference level is used
    assert any("Tone match" in s for s in steps)  # and the tone match ran


def test_no_boost_just_above_the_highpass():
    own = np.zeros(THIRD_OCTAVES.size)  # a flat vocal
    target = np.full(THIRD_OCTAVES.size, 3.0)  # target wants more everywhere
    g = eq_moves(own, target, no_boost_below_hz=180.0)  # with a 120 Hz high-pass -> no boosts below 180 Hz
    assert np.all(g[THIRD_OCTAVES < 180] <= 0)  # nothing boosted near the high-pass
    assert np.any(g[THIRD_OCTAVES > 1000] > 0)  # higher up the boost is still allowed
