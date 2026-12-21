"""Tests for session.py: track roles, panning and a whole multi-track mix."""

import numpy as np  # array math
import pytest  # approx comparisons

from vocalpilot.analyze import loudness_lufs, measure  # meters
from vocalpilot.mixing_rules import BEAT_RULES  # the mix ceiling
from vocalpilot.session import Track, assign_roles, clean_name, mix_session, pan_stereo  # what we test

SR = 44100  # CD sample rate
SECONDS = 8  # length of the fake session


def voice(start: float, stop: float, freq: float = 220.0, seed: int = 0) -> np.ndarray:
    """A vocal stand-in that only sings between start and stop seconds."""
    t = np.arange(SR * SECONDS) / SR  # sample times
    tone = sum(0.3 / k * np.sin(2 * np.pi * freq * k * t) for k in range(1, 8))  # voice-like harmonics
    hiss = np.random.default_rng(seed).normal(0, 0.02, t.size)  # a little breath noise
    return ((tone + hiss) * ((t >= start) & (t < stop))).astype(np.float32)[np.newaxis, :]  # one channel


def test_clean_name_drops_track_numbers():
    assert clean_name("0002 - lead1") == "lead1"  # DAW numbering removed
    assert clean_name("back 2") == "back 2"  # normal names kept


def test_roles_from_names_and_timing():
    tracks = [
        Track("verse1", voice(0, 3)),  # sings 0-3 s
        Track("verse2", voice(3, 7)),  # sings 3-7 s: the most -> main lead
        Track("dbl", voice(3.2, 6.8, seed=1)),  # sings WITH verse2 -> double
        Track("adlib", voice(1, 2, seed=2)),  # named like a backing track
        Track("back 2", voice(5, 6, seed=3)),  # another backing track
    ]
    assign_roles(tracks, SR)  # decide the roles
    roles = {t.name: t.role for t in tracks}  # name -> role
    assert roles == {"verse1": "section", "verse2": "main", "dbl": "double", "adlib": "back", "back 2": "back"}
    pans = [t.pan for t in tracks if t.role == "back"]  # backing pan positions
    assert pans[0] == -pans[1] and pans[0] != 0  # spread to opposite sides


def test_pan_keeps_power_and_centre_matches_duplicate():
    mono = voice(0, SECONDS)  # any mono signal
    centre = pan_stereo(mono, 0.0)  # centre
    assert np.allclose(centre[0], mono[0]) and np.allclose(centre[1], mono[0])  # same as copying to both sides
    for p in (-1.0, -0.4, 0.45, 1.0):  # anywhere left or right
        side = pan_stereo(mono, p)  # panned
        assert (side**2).sum() == pytest.approx((centre**2).sum(), rel=1e-4)  # same total power
    assert np.abs(pan_stereo(mono, 1.0)[0]).max() < 1e-6  # hard right = nothing on the left


def test_whole_session_mix():
    rng = np.random.default_rng(9)  # a noisy stand-in beat
    beat = (0.2 * rng.normal(size=(2, SR * SECONDS))).astype(np.float32)  # stereo
    tracks = {"lead1": voice(0, 4), "lead2": voice(4, 8, freq=180), "back": voice(2, 3, seed=4)}  # a small session
    vocals, mix, steps = mix_session(tracks, beat, SR)  # mix it
    assert mix.shape == vocals.shape == (2, SR * SECONDS)  # stereo, full length
    assert measure(mix, SR).true_peak_dbtp <= BEAT_RULES.mix_ceiling_dbtp + 0.05  # no clipping
    assert np.isfinite(loudness_lufs(vocals, SR))  # the vocals are there
    assert any("main lead" in s for s in steps) and any("Beat fader" in s for s in steps)  # explained
    assert any("Tone match" in s for s in steps)  # lead sections were matched to each other
