"""Audio input/output: load a vocal file, save the processed result.

Inside VocalPilot, audio is ALWAYS a NumPy array shaped (channels, samples),
float32, between -1.0 and +1.0. Mono = 1 channel, stereo = 2 channels.
Keeping one shape everywhere means no function has to guess.
"""

import shutil  # find the ffmpeg program, if it is installed
import subprocess  # run ffmpeg to decode formats soundfile can't read
import tempfile  # a temporary WAV file for the decoded audio
from pathlib import Path  # Path makes file paths work the same on Mac and Windows

import numpy as np  # NumPy holds the audio samples as a fast array of numbers
import soundfile as sf  # soundfile reads and writes WAV / FLAC / OGG files
from scipy.signal import resample_poly  # high-quality sample-rate conversion

# Formats soundfile can read; MP3 also works on recent libsndfile versions.
NATIVE = {".wav", ".flac", ".ogg", ".aif", ".aiff", ".mp3"}  # read directly
# Formats from shops and streaming downloads (Apple Music / iTunes = .m4a): decoded with ffmpeg if it's installed.
VIA_FFMPEG = {".m4a", ".aac", ".mp4", ".opus", ".webm", ".wma"}  # decoded to WAV first
SUPPORTED = NATIVE | VIA_FFMPEG  # every ending VocalPilot accepts


def to_2d(audio: np.ndarray) -> np.ndarray:
    """Make sure audio has the (channels, samples) shape."""
    audio = np.asarray(audio, dtype=np.float32)  # turn any input into a float32 array
    if audio.ndim == 1:  # a flat list of samples is mono...
        audio = audio[np.newaxis, :]  # ...so give it one channel row: (1, samples)
    if audio.ndim != 2:  # anything with 3+ dimensions is not audio we understand
        raise ValueError(f"Audio must be 1D or 2D, got shape {audio.shape}")  # stop with a clear message
    return audio  # always (channels, samples) from here on


def load_audio(path: str | Path, target_sr: int | None = None) -> tuple[np.ndarray, int]:
    """Read an audio file and return (audio, sample_rate).

    If target_sr is given, the audio is converted to that sample rate.
    """
    path = Path(path)  # accept both text paths and Path objects
    if not path.exists():  # check first, so the error is easy to understand
        raise FileNotFoundError(f"No file at {path}")  # tell the user exactly which file is missing
    if path.suffix.lower() not in SUPPORTED:  # check the file ending (".wav", ".mp3", ...)
        raise ValueError(f"Unsupported format {path.suffix}. Use one of: {sorted(SUPPORTED)}")  # list what works
    if path.suffix.lower() in VIA_FFMPEG:  # e.g. an .m4a from Apple Music
        data, sr = _read_with_ffmpeg(path)  # decode with ffmpeg
    else:  # a format soundfile reads itself
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)  # soundfile gives (samples, channels)
    audio = data.T.copy()  # flip to our (channels, samples) shape; copy keeps memory tidy
    if target_sr is not None and target_sr != sr:  # only resample when the rate is different
        audio = resample(audio, sr, target_sr)  # convert e.g. 48 kHz -> 44.1 kHz
        sr = target_sr  # remember the new sample rate
    return audio, sr  # hand back the samples and how many samples per second they use


def _read_with_ffmpeg(path: Path) -> tuple[np.ndarray, int]:
    """Decode a file soundfile can't read (e.g. .m4a) via ffmpeg into a temporary WAV. Returns (samples x channels, sr)."""
    ffmpeg = shutil.which("ffmpeg")  # where ffmpeg is installed (None if it isn't)
    if ffmpeg is None:  # can't decode without it
        raise ValueError(f"{path.suffix} files need ffmpeg (install: brew install ffmpeg), or convert to WAV first.")
    with tempfile.TemporaryDirectory() as tmp:  # a private folder that is deleted afterwards
        wav = Path(tmp) / "decoded.wav"  # where the decoded audio goes
        cmd = [ffmpeg, "-nostdin", "-loglevel", "error", "-i", str(path), "-vn", "-c:a", "pcm_f32le", str(wav)]  # decode
        result = subprocess.run(cmd, capture_output=True, text=True)  # run it and keep its messages
        if result.returncode != 0:  # ffmpeg failed (damaged file, DRM-protected purchase, ...)
            raise ValueError(f"ffmpeg could not decode {path.name}: {result.stderr.strip()[:200]}")  # explain
        return sf.read(str(wav), dtype="float32", always_2d=True)  # read the decoded WAV


def resample(audio: np.ndarray, sr_in: int, sr_out: int) -> np.ndarray:
    """Change the sample rate, e.g. 48000 -> 44100."""
    from math import gcd  # greatest common divisor, to keep the up/down ratio small

    g = gcd(sr_in, sr_out)  # e.g. gcd(48000, 44100) = 300
    up, down = sr_out // g, sr_in // g  # 44100/300 = 147 up, 48000/300 = 160 down
    return resample_poly(to_2d(audio), up, down, axis=-1).astype(np.float32)  # filter + resample along time


def to_mono(audio: np.ndarray) -> np.ndarray:
    """Average all channels into one. Returns shape (1, samples)."""
    audio = to_2d(audio)  # make sure we have the standard shape first
    return audio.mean(axis=0, keepdims=True)  # average left and right, keep the channel axis


def save_audio(path: str | Path, audio: np.ndarray, sr: int) -> Path:
    """Write audio to a 24-bit WAV file (24-bit is the studio standard)."""
    path = Path(path)  # accept text or Path
    path.parent.mkdir(parents=True, exist_ok=True)  # create the folder if it does not exist yet
    audio = np.clip(to_2d(audio), -1.0, 1.0)  # stop any sample above full scale from wrapping around
    sf.write(str(path), audio.T, sr, subtype="PCM_24")  # soundfile wants (samples, channels), so flip back
    return path  # return where the file was saved, handy for the app


def save_mp3(path: str | Path, audio: np.ndarray, sr: int, bitrate: str = "256k") -> Path:
    """Write audio for the browser: MP3 via ffmpeg (small, loads fast); plain WAV if ffmpeg is missing.
    Returns the path actually written (.mp3 or .wav)."""
    import shutil, subprocess, tempfile  # only needed here
    path = Path(path).with_suffix(".mp3")  # MP3 name
    path.parent.mkdir(parents=True, exist_ok=True)  # make the folder
    ffmpeg = shutil.which("ffmpeg")  # is ffmpeg installed?
    if ffmpeg is None:  # no encoder
        return save_audio(path.with_suffix(".wav"), audio, sr)  # plain WAV instead
    with tempfile.TemporaryDirectory() as tmp:  # a private temporary folder
        wav = save_audio(Path(tmp) / "x.wav", audio, sr)  # temporary WAV
        cmd = [ffmpeg, "-y", "-nostdin", "-loglevel", "error", "-i", str(wav), "-b:a", bitrate, str(path)]  # encode
        subprocess.run(cmd, check=True)  # run it (raises if it fails)
    return path  # where it went
