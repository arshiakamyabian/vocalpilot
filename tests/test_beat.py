"""Tests for beat-aware mixing (beat.py). Run with:  uv run pytest"""

import numpy as np  # build test signals
import pytest  # approx() compares numbers with a tolerance

from vocalpilot.analyze import loudness_lufs, measure  # meters
from vocalpilot.audio_io import to_mono  # fold stereo to one channel for measuring
from vocalpilot.beat import adapt_rules_to_beat, match_channels, match_length, mix_over_beat  # what we test
from vocalpilot.mixing_rules import BEAT_RULES, VOCAL_RULES  # default settings

SR = 44100  # CD sample rate for all test signals


def tone(freq: float, amp: float, seconds: float = 4.0) -> np.ndarray:
    """A pure tone, shape (1, samples)."""
    t = np.arange(int(SR * seconds)) / SR  # sample times
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)[np.newaxis, :]  # one channel


def fake_vocal(seconds: float = 4.0) -> np.ndarray:
    """A rough vocal stand-in: harmonics of 220 Hz plus short bursts of hiss."""
    rng = np.random.default_rng(0)  # same result every run
    t = np.arange(int(SR * seconds)) / SR  # sample times
    voice = sum(0.3 / k * np.sin(2 * np.pi * 220 * k * t) for k in range(1, 12))  # voice-like harmonics
    hiss = rng.normal(0, 0.1, t.size) * ((t % 1.0) > 0.85)  # an "s" at the end of every second
    return (0.5 * voice + hiss).astype(np.float32)[np.newaxis, :]  # one channel


def test_heavy_808_raises_highpass():
    heavy = measure(tone(50, 0.8) + tone(3000, 0.01), SR)  # nearly all energy at 50 Hz = a heavy 808 beat
    rules, reasons = adapt_rules_to_beat(heavy)  # let the beat rules decide
    assert rules.hpf_hz == VOCAL_RULES.hpf_hz + BEAT_RULES.heavy_low_hpf_add_hz  # high-pass went up
    assert rules.mud_gain_db < VOCAL_RULES.mud_gain_db  # more mud cut
    assert any("808" in r for r in reasons)  # and it explains why


def test_busy_presence_beat_adds_presence():
    busy = measure(tone(3000, 0.5) + tone(500, 0.5), SR)  # lots of energy at 3 kHz = busy where words live
    rules, _ = adapt_rules_to_beat(busy)  # let the beat rules decide
    assert rules.presence_gain_db > VOCAL_RULES.presence_gain_db  # vocal gets extra presence


def test_balanced_beat_keeps_defaults():
    balanced = measure(tone(1000, 0.5), SR)  # not heavy, not busy at 2-5 kHz, not dark
    rules, reasons = adapt_rules_to_beat(balanced)  # let the beat rules decide
    assert rules == VOCAL_RULES  # nothing changed
    assert "balanced" in reasons[0]  # and it says so


def test_length_and_channel_matching():
    short = np.ones((2, 100), dtype=np.float32)  # a stereo beat that is too short
    assert match_length(short, 150).shape == (2, 150)  # padded with silence
    assert match_length(short, 50).shape == (2, 50)  # or cut
    mono, stereo = match_channels(np.ones((1, 10)), np.ones((2, 10)))  # mono vocal + stereo beat
    assert mono.shape == stereo.shape == (2, 10)  # both stereo now


def test_vocal_sits_on_top_of_the_beat():
    beat = np.vstack([tone(55, 0.9)[0], tone(55, 0.9)[0]])  # a loud stereo "808" beat
    vocal_out, mix, steps = mix_over_beat(fake_vocal(), beat, SR)  # run the whole flow
    beat_level = loudness_lufs(mix, SR)  # loudness of the full mix (check it is finite and sane)
    assert np.isfinite(beat_level)  # the mix can be measured
    assert mix.shape == (2, fake_vocal().shape[1])  # stereo, same length as the vocal
    assert measure(mix, SR).true_peak_dbtp <= BEAT_RULES.mix_ceiling_dbtp + 0.05  # no clipping
    assert any("Beat fader" in s for s in steps)  # the balance is explained
    assert loudness_lufs(to_mono(vocal_out), SR) == pytest.approx(VOCAL_RULES.target_lufs, abs=1.0)  # vocal at its target (folded to mono, as the chain measured it)
