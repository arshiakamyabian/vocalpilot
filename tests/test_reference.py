"""Tests for reference.py (fast ones: measuring, profile, comparison; the slow Demucs split is checked by hand)."""

import numpy as np  # array math

from vocalpilot.reference import build_profile, compare, measure_pair  # what we test

SR = 44100  # CD sample rate


def noise(level: float, seconds: float = 3.0, channels: int = 2, seed: int = 0) -> np.ndarray:
    """Plain noise at a chosen level, shape (channels, samples)."""
    return (level * np.random.default_rng(seed).normal(size=(channels, int(SR * seconds)))).astype(np.float32)


def test_gap_counts_a_mono_vocal_as_it_plays_in_stereo():
    beat = noise(0.1, seed=1)  # stereo beat
    vocal_stereo = noise(0.1, channels=1, seed=2).repeat(2, axis=0)  # the same vocal in both speakers
    mono = measure_pair(vocal_stereo[:1], beat, SR)["gap_lu"]  # vocal given as a mono file
    stereo = measure_pair(vocal_stereo, beat, SR)["gap_lu"]  # the same vocal given as stereo
    assert abs(mono - stereo) < 0.1  # same answer: no hidden 3 dB error


def test_profile_is_the_median():
    rows = {"a": {"gap_lu": 0.0}, "b": {"gap_lu": 1.0}, "c": {"gap_lu": 10.0}}  # one odd song (10)
    assert build_profile(rows)["gap_lu"] == 1.0  # the middle value, not skewed by the odd one


def test_compare_only_mentions_real_differences():
    target = {"gap_lu": 1.0, "vocal_Air": 2.0}  # reference numbers
    assert "within the tolerance" in compare({"gap_lu": 1.2, "vocal_Air": 2.3}, target)[0]  # tiny differences: quiet
    notes = compare({"gap_lu": 4.0, "vocal_Air": 2.0}, target)  # vocal much louder than references
    assert len(notes) == 1 and "Vocal over beat" in notes[0] and "higher" in notes[0]  # one clear note
