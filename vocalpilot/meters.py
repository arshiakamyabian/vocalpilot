"""Extra meters: a tonal-balance curve, short-term loudness and Loudness Range (LRA).

Why these, on top of analyze.py:
- The band PERCENTAGES in analyze.py are energy shares, so a loud 808 eats ~95% and hides everything else.
  A tonal-balance CURVE (level in dB per 1/3 octave, like iZotope Tonal Balance Control or a spectrum analyser)
  shows every region fairly, and two curves can be subtracted to get an EQ move.
- Crest factor is inflated by silence between phrases. Loudness Range (EBU Tech 3342) measures how much the
  level MOVES over time (quiet verse vs. loud hook), ignoring silence: the standard "macro-dynamics" meter.
- Both only look at the parts where the sound is actually playing (gated), so gaps don't skew them.
"""

import numpy as np  # array math
from scipy.signal import lfilter, stft  # filtering (K-weighting) and short FFTs (spectrum over time)

from .audio_io import to_2d, to_mono  # shape helpers

# Standard 1/3-octave centre frequencies (ISO 266), 31.5 Hz to 16 kHz: how analysers split the spectrum.
THIRD_OCTAVES = np.array(
    [31.5, 40, 50, 63, 80, 100, 125, 160, 200, 250, 315, 400, 500, 630, 800, 1000, 1250, 1600, 2000,
     2500, 3150, 4000, 5000, 6300, 8000, 10000, 12500, 16000]
)  # 28 bands
EPS = 1e-12  # tiny number: never take log10(0)


def frame_levels_db(audio: np.ndarray, sr: int, frame: int = 4096, hop: int = 1024) -> np.ndarray:
    """Level (dB) of each short frame of the mono signal; used to find the parts that are playing."""
    mono = to_mono(audio)[0].astype(np.float64)  # one channel is enough to see where sound is
    if mono.size < frame:  # shorter than one frame
        return np.array([10 * np.log10(np.mean(mono**2) + EPS)])  # one reading for the whole clip
    n = 1 + (mono.size - frame) // hop  # number of frames that fit
    idx = np.arange(frame)[None, :] + hop * np.arange(n)[:, None]  # sample positions of every frame
    return 10 * np.log10(np.mean(mono[idx] ** 2, axis=1) + EPS)  # energy per frame, in dB


def active_frames(levels_db: np.ndarray, window_db: float = 30.0) -> np.ndarray:
    """True for frames within window_db of the loud parts (95th percentile): skips silence and breaths."""
    loud = np.percentile(levels_db, 95)  # what "playing loudly" means for this file
    return (levels_db > loud - window_db) & (levels_db > -80)  # near the loud level, and not digital silence


def tonal_curve(audio: np.ndarray, sr: int) -> np.ndarray:
    """Tonal balance: level in dB per 1/3-octave band (THIRD_OCTAVES), only over the active parts.

    Normalised so the average of the 250 Hz-4 kHz bands is 0 dB: then a quiet and a loud file with the
    same TONE give the same curve, and the difference between two curves is a pure EQ move.
    """
    mono = to_mono(audio)[0].astype(np.float64)  # tone is judged on the mono sum
    nper, hop = 4096, 1024  # 93 ms windows (good bass detail), 75% overlap
    if mono.size < nper:  # too short for a meaningful spectrum
        mono = np.pad(mono, (0, nper - mono.size))  # pad with silence so the maths still works
    freqs, _, spec = stft(mono, fs=sr, nperseg=nper, noverlap=nper - hop, boundary=None, padded=False)  # spectra over time
    power = np.abs(spec) ** 2  # energy per frequency per frame
    levels = 10 * np.log10(power.sum(axis=0) + EPS)  # level of each frame
    keep = active_frames(levels)  # only frames where something is playing
    avg = power[:, keep].mean(axis=1) if keep.any() else power.mean(axis=1)  # average spectrum of the active parts
    edges = 2 ** (1 / 6)  # a 1/3-octave band reaches 1/6 octave below and above its centre
    bands = []  # dB level per band
    for fc in THIRD_OCTAVES:  # walk through the bands
        mask = (freqs >= fc / edges) & (freqs < fc * edges)  # FFT bins inside this band
        if fc * edges > sr / 2 or not mask.any():  # band above the file's top frequency (low sample rates)
            bands.append(np.nan)  # unknown
            continue  # next band
        bands.append(10 * np.log10(avg[mask].sum() + EPS))  # band energy in dB
    curve = np.array(bands)  # as an array
    ref = (THIRD_OCTAVES >= 250) & (THIRD_OCTAVES <= 4000)  # the core of a voice
    return curve - np.nanmean(curve[ref])  # 0 dB = the average level of the core


def k_weight(audio: np.ndarray, sr: int) -> np.ndarray:
    """K-weighting (ITU-R BS.1770): the ear-like filter every LUFS meter uses (high shelf + low cut)."""
    out = to_2d(audio).astype(np.float64)  # standard shape, high precision
    for kind, fc, q, gain_db in (("shelf", 1681.97, 0.70718, 3.99984), ("hp", 38.1355, 0.50033, 0.0)):  # BS.1770 stages
        w0 = 2 * np.pi * fc / sr  # centre frequency as an angle
        alpha = np.sin(w0) / (2 * q)  # bandwidth term (RBJ cookbook)
        cw = np.cos(w0)  # cosine of the angle, used everywhere below
        if kind == "shelf":  # +4 dB above ~1.7 kHz: the head makes highs sound louder
            a = 10 ** (gain_db / 40)  # shelf amplitude
            sa = 2 * np.sqrt(a) * alpha  # shared term
            b = [a * ((a + 1) + (a - 1) * cw + sa), -2 * a * ((a - 1) + (a + 1) * cw), a * ((a + 1) + (a - 1) * cw - sa)]
            den = [(a + 1) - (a - 1) * cw + sa, 2 * ((a - 1) - (a + 1) * cw), (a + 1) - (a - 1) * cw - sa]
        else:  # low cut at ~38 Hz: we barely hear the deepest lows as loudness
            b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]  # high-pass numerator
            den = [1 + alpha, -2 * cw, 1 - alpha]  # high-pass denominator
        out = lfilter(b, den, out, axis=1)  # apply this stage to every channel
    return out  # K-weighted signal


def short_term_lufs(audio: np.ndarray, sr: int, window_s: float = 3.0, hop_s: float = 0.1) -> np.ndarray:
    """Short-term loudness (EBU: 3 s window) every 100 ms. The 'S' reading on a loudness meter."""
    y = k_weight(audio, sr)  # ear-weighted signal
    power = (y**2).sum(axis=0)  # sum the channels' energy (BS.1770: left and right count equally)
    w, h = int(window_s * sr), int(hop_s * sr)  # window and hop in samples
    if power.size < w:  # shorter than one window
        return np.array([-0.691 + 10 * np.log10(power.mean() + EPS)])  # one reading for the whole clip
    c = np.concatenate([[0.0], np.cumsum(power)])  # running total: any window's sum is a subtraction
    starts = np.arange(0, power.size - w + 1, h)  # where each window starts
    ms = (c[starts + w] - c[starts]) / w  # mean energy in each window
    return -0.691 + 10 * np.log10(ms + EPS)  # energy -> LUFS (the -0.691 is from the standard)


def loudness_range_lu(audio: np.ndarray, sr: int) -> float:
    """Loudness Range (EBU Tech 3342): spread between quiet and loud parts, silence ignored.

    Typical: heavily compressed pop/rap 3-6 LU, natural recordings 8-15 LU.
    """
    st = short_term_lufs(audio, sr)  # short-term loudness over time
    st = st[st > -70]  # absolute gate: ignore near-silence
    if st.size < 2:  # nothing (or almost nothing) is playing
        return 0.0  # no range to speak of
    mean_lufs = 10 * np.log10(np.mean(10 ** (st / 10)))  # energy-average of the remaining readings
    st = st[st > mean_lufs - 20]  # relative gate: ignore parts more than 20 LU below the average
    lo, hi = np.percentile(st, [10, 95])  # quiet end and loud end (ignoring the extremes)
    return float(hi - lo)  # the range in LU
