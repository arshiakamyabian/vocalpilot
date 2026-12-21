"""Tests for glue.py: tempo detection, ducked space, and the pocket carved in the beat."""

import numpy as np  # array math

from vocalpilot.glue import add_space, carve_beat, detect_bpm, vocal_activity  # what we test

SR = 44100  # CD sample rate for all test signals


def click_track(bpm: float, seconds: float = 10.0) -> np.ndarray:
    """Short clicks on every beat, like a metronome. Shape (1, samples)."""
    x = np.zeros(int(SR * seconds), dtype=np.float32)  # silence
    step = int(SR * 60 / bpm)  # samples between beats
    for start in range(0, x.size - 200, step):  # one click per beat
        x[start : start + 200] = 0.8  # a 4.5 ms click
    return x[np.newaxis, :]  # one channel


def half_on_half_off(seconds: float = 4.0) -> np.ndarray:
    """A 'vocal' that sings for the first half and is silent for the second half."""
    t = np.arange(int(SR * seconds)) / SR  # sample times
    v = 0.3 * np.sin(2 * np.pi * 300 * t) * (t < seconds / 2)  # a tone, then silence
    return v.astype(np.float32)[np.newaxis, :]  # one channel


def test_detect_bpm_finds_the_tempo():
    bpm = detect_bpm(click_track(140), SR)  # a 140 BPM metronome
    assert min(abs(bpm - 140), abs(bpm - 70)) < 3  # 140, or its half-time 70 (both put the delay on the groove)


def test_vocal_activity_is_high_when_singing_and_low_in_gaps():
    a = vocal_activity(half_on_half_off(), SR)  # 0..1 curve
    assert a[: SR].mean() > 0.8  # singing part: active
    assert a[-SR:].mean() < 0.05  # silent part: not active


def test_space_fills_the_gap_after_the_vocal():
    dry = half_on_half_off()  # vocal stops at 2 s
    wet, steps = add_space(dry, SR, bpm=120)  # add reverb + delay
    assert wet.shape == (2, dry.shape[1])  # stereo, same length
    gap = slice(int(2.05 * SR), int(2.5 * SR))  # just after the vocal stops
    assert np.abs(wet[:, gap]).max() > 1e-4  # the reverb/delay tail is there
    assert np.abs(dry[:, gap]).max() == 0  # (the dry vocal really was silent there)
    assert any("BPM" in s for s in steps) and any("Ducking" in s for s in steps)  # explained


def test_carving_only_while_the_vocal_sings():
    rng = np.random.default_rng(0)  # same noise every run
    beat = rng.normal(0, 0.1, (2, 4 * SR)).astype(np.float32)  # a noisy "beat" with energy everywhere
    carved, step = carve_beat(beat, half_on_half_off(), SR)  # carve with a half-on vocal
    removed = np.abs(beat - carved)  # how much was taken out
    assert removed[:, : SR].mean() > 5 * removed[:, -SR:].mean()  # much more carving while singing than in the gap
    assert "pocket" in step  # explained
