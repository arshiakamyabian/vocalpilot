"""Tests for Phase 1. Run with:  uv run pytest

Each test uses a sound whose correct answer we already know from theory,
so if a number is wrong, the code is wrong (not the vocal).
"""

import numpy as np  # build test signals
import pytest  # the test runner; approx() compares numbers with a tolerance

from vocalpilot.analyze import measure  # what we are testing
from vocalpilot.audio_io import load_audio, save_audio, to_mono  # file helpers
from vocalpilot.mixing_rules import VOCAL_RULES  # the default chain settings
from vocalpilot.preset_chain import compress_to_target, deess, process  # the baseline chain

SR = 44100  # CD sample rate for all test signals


def sine(freq: float, amp: float, seconds: float = 3.0) -> np.ndarray:
    """A pure tone: the simplest sound with known answers."""
    t = np.arange(int(SR * seconds)) / SR  # time of every sample, in seconds
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)[np.newaxis, :]  # shape (1, samples)


def fake_vocal(seconds: float = 4.0) -> np.ndarray:
    """A rough vocal stand-in: a 220 Hz voice with harmonics plus bursts of 'sss' noise."""
    rng = np.random.default_rng(0)  # fixed seed so the test gives the same result every time
    t = np.arange(int(SR * seconds)) / SR  # sample times
    voice = sum(0.3 / k * np.sin(2 * np.pi * 220 * k * t) for k in range(1, 12))  # harmonics fade like a real voice
    hiss = rng.normal(0, 0.15, t.size)  # white noise, will become the "s" sounds
    gate = ((t % 1.0) > 0.8).astype(float)  # the last 0.2 s of every second is an "s"
    return (0.5 * voice + hiss * gate).astype(np.float32)[np.newaxis, :]  # mix and give it one channel


def test_sine_peak_rms_crest():
    m = measure(sine(1000, 0.5), SR)  # a 1 kHz tone at half scale
    assert m.sample_peak_dbfs == pytest.approx(-6.02, abs=0.05)  # 20*log10(0.5) = -6.02 dB
    assert m.rms_dbfs == pytest.approx(-9.03, abs=0.05)  # sine RMS is 3.01 dB under its peak
    assert m.crest_db == pytest.approx(3.01, abs=0.05)  # so the crest factor of a sine is 3.01 dB


def test_sine_loudness():
    m = measure(sine(1000, 1.0), SR)  # full-scale 1 kHz mono tone
    assert m.lufs == pytest.approx(-3.01, abs=0.2)  # BS.1770 defines this as about -3 LUFS


def test_brightness_and_bands():
    m = measure(sine(3000, 0.5), SR)  # a 3 kHz tone
    assert m.brightness_hz == pytest.approx(3000, rel=0.05)  # the centroid of one tone is the tone itself
    assert m.bands_pct["Presence"] > 95  # 3 kHz sits in the 2-5 kHz presence band
    assert sum(m.bands_pct.values()) == pytest.approx(100, abs=1)  # all bands together are ~100%


def test_short_clip_has_no_loudness():
    m = measure(sine(1000, 0.5, seconds=0.2), SR)  # 0.2 s is shorter than one 400 ms block
    assert m.lufs == float("-inf")  # so loudness can't be measured, and we say so honestly


def test_deesser_cuts_highs_only():
    loud_s = sine(8000, 0.5)  # a loud 8 kHz tone = strong sibilance
    low = sine(200, 0.5)  # a 200 Hz tone = body of the voice
    r = VOCAL_RULES  # shorter name
    settings = (r.deess_hz, r.deess_threshold_db, r.deess_ratio, r.deess_max_reduction_db)  # main de-esser
    out_s, red = deess(loud_s, SR, *settings)  # de-ess the sibilance
    out_low, red_low = deess(low, SR, *settings)  # de-ess the low tone
    assert red > 3  # the sibilance was clearly reduced
    assert measure(out_s, SR).rms_dbfs < measure(loud_s, SR).rms_dbfs - 3  # and it really got quieter
    assert red_low < 0.5  # the low tone was left alone
    assert np.allclose(out_low, low, atol=1e-3)  # nearly identical sample by sample


def test_chain_hits_target_and_ceiling():
    out, steps = process(fake_vocal(), SR)  # run the full baseline
    m = measure(out, SR)  # meter the result
    assert np.all(np.isfinite(out))  # no broken numbers (NaN / infinity)
    assert out.shape == fake_vocal().shape  # same length and channel count as the input
    assert m.lufs == pytest.approx(VOCAL_RULES.target_lufs, abs=1.0)  # loudness close to the target
    assert m.true_peak_dbtp <= VOCAL_RULES.ceiling_dbtp + 0.05  # peaks under the ceiling
    assert len(steps) >= 8  # one explanation per step (9 when the pre de-esser runs)


def test_stereo_survives_the_chain():
    stereo = np.vstack([fake_vocal()[0], 0.8 * fake_vocal()[0]])  # two channels, right a bit quieter
    out, _ = process(stereo, SR)  # process in stereo
    assert out.shape == stereo.shape  # still two channels
    assert to_mono(out).shape == (1, stereo.shape[1])  # and mono conversion still works


def test_save_and_load_roundtrip(tmp_path):
    audio = sine(440, 0.25)  # a quiet A note
    path = save_audio(tmp_path / "a.wav", audio, SR)  # write it to a temporary folder
    back, sr = load_audio(path)  # read it back
    assert sr == SR  # sample rate kept
    assert np.allclose(back, audio, atol=1e-4)  # 24-bit WAV keeps the samples almost exactly


def test_compressor_reaches_target_gain_reduction():
    loud_quiet = fake_vocal() * np.repeat([1.0, 0.3, 1.0, 0.3], SR)[np.newaxis, :]  # words at two very different levels
    out, thr, gr = compress_to_target(loud_quiet * 0.5, SR, VOCAL_RULES)  # aim for the rule's ~6 dB
    assert gr == pytest.approx(VOCAL_RULES.comp_target_gr_db, abs=1.0)  # the "GR meter" lands near 6 dB
    assert -60 <= thr <= 0  # the threshold knob stayed in a sane range


def test_pre_deesser_only_for_strong_s():
    _, calm_steps = process(sine(220, 0.3, 4.0), SR)  # a voice-like tone with no S's at all
    assert not any("light de-esser ran first" in s for s in calm_steps)  # pre de-esser stayed off
    hissy = fake_vocal() + np.random.default_rng(1).normal(0, 0.2, fake_vocal().shape).astype(np.float32)  # very sibilant
    _, hissy_steps = process(hissy, SR)  # process the hissy vocal
    assert any("light de-esser ran first" in s for s in hissy_steps)  # pre de-esser switched on
