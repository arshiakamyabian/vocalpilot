"""Tests for meters.py: K-weighted loudness, Loudness Range and the tonal-balance curve."""

import numpy as np  # array math
import pyloudnorm as pyln  # the reference loudness meter we compare against
import pytest  # approx comparisons

from vocalpilot.meters import THIRD_OCTAVES, k_weight, loudness_range_lu, tonal_curve  # what we test

SR = 44100  # CD sample rate


def noise(level: float, seconds: float, seed: int = 0) -> np.ndarray:
    """White noise, one channel."""
    return (level * np.random.default_rng(seed).normal(size=(1, int(SR * seconds)))).astype(np.float32)


def test_k_weighting_matches_pyloudnorm():
    x = noise(0.1, 10)  # steady noise: integrated loudness = plain K-weighted energy
    ours = -0.691 + 10 * np.log10((k_weight(x, SR) ** 2).sum(axis=0).mean())  # our meter
    assert ours == pytest.approx(pyln.Meter(SR).integrated_loudness(x.T), abs=0.1)  # same as the standard meter


def test_loudness_range_steady_vs_jumping():
    assert loudness_range_lu(noise(0.1, 20), SR) < 0.5  # steady level: no range
    jumps = np.concatenate([noise(a, 10, seed=i) for i, a in enumerate((0.3, 0.03, 0.3, 0.03))], axis=1)  # 20 dB jumps
    assert loudness_range_lu(jumps, SR) == pytest.approx(20, abs=1.0)  # the meter sees the 20 dB range


def test_loudness_range_ignores_silence():
    with_gaps = np.concatenate([noise(0.1, 10), np.zeros((1, SR * 10), np.float32), noise(0.1, 10, 1)], axis=1)  # gap
    # The silent gap itself is gated out. The 3 s windows that overlap its edges read partly quiet, so a few LU
    # remain - real EBU meters do the same. Without gating, the silence would push the reading to ~20 LU.
    assert loudness_range_lu(with_gaps, SR) < 6.0  # far below what the silence would cause


def test_tonal_curve_is_level_independent_and_sees_tilt():
    x = noise(0.1, 5)  # white noise: more energy per band as bands get wider (rises ~3 dB per octave)
    a, b = tonal_curve(x, SR), tonal_curve(x * 0.1, SR)  # same tone, 20 dB apart
    assert np.allclose(a, b, atol=0.01)  # normalised: loudness doesn't change the curve
    assert a.shape == THIRD_OCTAVES.shape  # one value per 1/3-octave band
    hi = THIRD_OCTAVES == 8000  # 8 kHz band
    lo = THIRD_OCTAVES == 250  # 250 Hz band
    assert (a[hi] - a[lo])[0] == pytest.approx(10 * np.log10(8000 / 250), abs=1.0)  # 5 octaves x 3 dB = 15 dB
