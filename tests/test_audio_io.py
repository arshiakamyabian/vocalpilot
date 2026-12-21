"""Tests for audio_io.py: formats that need ffmpeg (e.g. .m4a from Apple Music)."""

import shutil  # check whether ffmpeg is installed
import subprocess  # make a small .m4a test file

import numpy as np  # array math
import pytest  # skip when ffmpeg is missing
import soundfile as sf  # write a WAV to convert

from vocalpilot.audio_io import load_audio  # what we test


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg not installed")  # only where ffmpeg exists
def test_m4a_loads_via_ffmpeg(tmp_path):
    sr = 44100  # sample rate
    t = np.arange(sr) / sr  # one second
    sf.write(tmp_path / "tone.wav", 0.5 * np.sin(2 * np.pi * 440 * t), sr)  # a 440 Hz tone as WAV
    m4a = tmp_path / "tone.m4a"  # the converted file
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", str(tmp_path / "tone.wav"), "-c:a", "aac", str(m4a)], check=True)
    audio, rate = load_audio(m4a)  # load it through our loader
    assert rate == sr and audio.shape[0] == 1  # right sample rate, mono
    assert abs(audio.shape[1] - sr) < 4096  # about one second (AAC adds a little padding)
    assert 0.3 < np.abs(audio).max() < 0.7  # the tone survived the round trip


def test_unknown_format_gives_clear_error(tmp_path):
    bad = tmp_path / "notes.txt"  # not audio
    bad.write_text("hello")  # create it
    with pytest.raises(ValueError, match="Unsupported format"):  # a clear message, not a crash
        load_audio(bad)  # try to load it
