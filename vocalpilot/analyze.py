"""Measure a vocal: loudness, peaks, crest factor, brightness and band energies.

Think of this as the meters in your DAW, in code. The Critic agent (Phase 5)
and the evaluation (Phase 6) will reuse exactly these numbers.

Run it from the terminal:
    uv run python -m vocalpilot.analyze path/to/vocal.wav
"""

import sys  # lets us read the file name typed after the command
from dataclasses import asdict, dataclass  # simple boxes for results + turn them into a dict

import numpy as np  # array math on the samples
import pyloudnorm as pyln  # loudness meter (ITU-R BS.1770, the same standard as streaming services)
from scipy.signal import resample_poly, welch  # oversampling for true peak + averaged spectrum

from .audio_io import load_audio, to_2d, to_mono  # our own loading helpers
from .mixing_rules import ANALYSIS_RULES, AnalysisRules  # thresholds for the plain-language notes

# Frequency bands a mixer thinks in. (name, low edge Hz, high edge Hz)
BANDS: list[tuple[str, float, float]] = [
    ("Rumble", 20, 120),  # mic stand thumps, traffic, AC hum: usually removed
    ("Body / mud", 120, 500),  # warmth when right, boxy and muddy when too much
    ("Mids", 500, 2000),  # the core of the voice; too much sounds nasal
    ("Presence", 2000, 5000),  # clarity and intelligibility of words
    ("Sibilance", 5000, 10000),  # "s" and "t" sounds; too much is harsh
    ("Air", 10000, 20000),  # breath and openness; too little sounds dull
]

EPS = 1e-12  # a tiny number so we never take log10(0) (which is minus infinity)


@dataclass  # holds every measurement for one piece of audio
class Metrics:
    duration_s: float  # length in seconds
    lufs: float  # integrated loudness (how loud it FEELS over the whole file)
    sample_peak_dbfs: float  # the single loudest sample, in dB below full scale
    true_peak_dbtp: float  # the loudest point between samples too (what a converter really outputs)
    rms_dbfs: float  # average energy level
    crest_db: float  # peak minus RMS: big = spiky/dynamic, small = squashed
    brightness_hz: float  # spectral centroid: the "centre of gravity" of the spectrum
    bands_pct: dict[str, float]  # share of total energy in each band, in percent

    def as_dict(self) -> dict:  # handy for printing, saving to JSON, or the app
        return asdict(self)  # dataclass -> plain dictionary


def db(x: float) -> float:
    """Convert a linear amplitude (0..1) to decibels."""
    return float(20 * np.log10(max(x, EPS)))  # 20*log10 is the amplitude-to-dB formula


def loudness_lufs(audio: np.ndarray, sr: int) -> float:
    """Integrated loudness in LUFS. Returns -inf for silence or very short clips."""
    audio = to_2d(audio)  # standard (channels, samples) shape
    if audio.shape[1] < int(0.4 * sr):  # BS.1770 measures in 400 ms blocks, so shorter is impossible
        return float("-inf")  # not enough audio to measure
    meter = pyln.Meter(sr)  # a loudness meter for this sample rate
    return float(meter.integrated_loudness(audio.T))  # pyloudnorm wants (samples, channels)


def true_peak_dbtp(audio: np.ndarray) -> float:
    """Peak after 4x oversampling: catches peaks that hide between samples."""
    up = resample_poly(to_2d(audio), 4, 1, axis=-1)  # rebuild the wave at 4x the sample rate
    return db(float(np.max(np.abs(up))))  # loudest point of the rebuilt wave, in dB


def spectrum(audio: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Average power spectrum of the (mono) vocal: frequencies and power."""
    mono = to_mono(audio)[0]  # one channel is enough for tonal balance
    nper = min(4096, len(mono))  # window size: 4096 samples (~93 ms) gives good bass detail
    freqs, power = welch(mono, fs=sr, nperseg=nper)  # Welch = average many short FFTs (smooth result)
    return freqs, power  # x-axis in Hz, y-axis in power


def band_energies(freqs: np.ndarray, power: np.ndarray) -> dict[str, float]:
    """Percent of energy in each band (all bands add up to ~100%)."""
    total = float(power[(freqs >= 20) & (freqs < 20000)].sum()) + EPS  # energy across the audible range
    out = {}  # we fill this dict band by band
    for name, lo, hi in BANDS:  # walk through each band
        mask = (freqs >= lo) & (freqs < hi)  # True for frequencies inside this band
        out[name] = round(100 * float(power[mask].sum()) / total, 2)  # band energy as % of total
    return out  # e.g. {"Rumble": 1.2, "Body / mud": 30.5, ...}


def brightness_hz(freqs: np.ndarray, power: np.ndarray) -> float:
    """Spectral centroid: higher number = brighter sound."""
    mask = (freqs >= 20) & (freqs < 20000)  # ignore DC and anything we can't hear
    return float((freqs[mask] * power[mask]).sum() / (power[mask].sum() + EPS))  # power-weighted average frequency


def measure(audio: np.ndarray, sr: int) -> Metrics:
    """Run every measurement on one piece of audio."""
    audio = to_2d(audio)  # standard shape
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0  # loudest single sample (0 if empty)
    rms = float(np.sqrt(np.mean(audio**2))) if audio.size else 0.0  # root-mean-square = average energy
    freqs, power = spectrum(audio, sr)  # one spectrum, reused by the next two measurements
    return Metrics(  # pack everything into one result
        duration_s=round(audio.shape[1] / sr, 2),  # samples / samples-per-second = seconds
        lufs=round(loudness_lufs(audio, sr), 2),  # perceived loudness
        sample_peak_dbfs=round(db(peak), 2),  # peak in dBFS
        true_peak_dbtp=round(true_peak_dbtp(audio), 2),  # inter-sample peak in dBTP
        rms_dbfs=round(db(rms), 2),  # average level in dBFS
        crest_db=round(db(peak) - db(rms), 2),  # dynamic range "spikiness"
        brightness_hz=round(brightness_hz(freqs, power), 1),  # centroid in Hz
        bands_pct=band_energies(freqs, power),  # tonal balance
    )


def describe(m: Metrics, rules: AnalysisRules = ANALYSIS_RULES) -> list[str]:
    """Turn the numbers into short notes a singer can understand."""
    notes = []  # list of sentences
    b = m.bands_pct  # shorter name for the band percentages
    if m.lufs < rules.quiet_lufs:  # very low loudness
        notes.append(f"Recorded quite low ({m.lufs:.1f} LUFS). Level needs to come up.")  # explain the problem
    if m.true_peak_dbtp > rules.clip_dbtp:  # peak touching 0 dB
        notes.append(f"Peaks hit {m.true_peak_dbtp:.1f} dBTP: the recording may be clipped.")  # warn about distortion
    if m.crest_db > rules.dynamic_crest_db:  # very spiky
        notes.append(f"Very uneven levels (crest {m.crest_db:.1f} dB): some words jump out, others hide.")  # needs compression
    elif m.crest_db < rules.flat_crest_db:  # very flat
        notes.append(f"Very flat dynamics (crest {m.crest_db:.1f} dB): it may already be over-compressed.")  # careful with more compression
    if b["Rumble"] > rules.rumble_pct:  # too much low end
        notes.append(f"Lots of low rumble ({b['Rumble']:.0f}% of energy below 120 Hz).")  # high-pass needed
    if b["Body / mud"] > rules.mud_pct:  # too much 120-500 Hz
        notes.append(f"Muddy / boxy low-mids ({b['Body / mud']:.0f}% of energy in 120-500 Hz).")  # EQ cut needed
    if b["Sibilance"] > rules.harsh_pct:  # too much 5-10 kHz
        notes.append(f"Harsh or sibilant top ({b['Sibilance']:.0f}% in 5-10 kHz).")  # de-esser needed
    if b["Air"] < rules.dull_pct:  # almost nothing above 10 kHz
        notes.append("Dull top end: very little air above 10 kHz.")  # high shelf needed
    if not notes:  # nothing crossed a threshold
        notes.append("No big problems found. The vocal is in a healthy range.")  # good news
    return notes  # list of plain-language notes


def main() -> None:
    """Terminal entry point: print the measurements of one file."""
    if len(sys.argv) != 2:  # we need exactly one file name
        print("Usage: uv run python -m vocalpilot.analyze path/to/vocal.wav")  # show how to use it
        sys.exit(1)  # exit code 1 = "something was wrong"
    audio, sr = load_audio(sys.argv[1])  # read the file the user gave
    m = measure(audio, sr)  # run all measurements
    for key, value in m.as_dict().items():  # print each measurement on its own line
        print(f"{key:>18}: {value}")  # right-align names so the colons line up
    print()  # empty line before the notes
    for note in describe(m):  # print the plain-language notes
        print(f"- {note}")  # as a bullet list


if __name__ == "__main__":  # only runs when started from the terminal, not when imported
    main()  # start the program
