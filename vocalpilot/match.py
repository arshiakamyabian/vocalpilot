"""Match the vocal's tone to your reference songs (a gentle, smoothed "matching EQ").

How it works (same idea as Matchering / iZotope Tonal Balance Control, written from scratch):
  1. Measure the vocal's tonal-balance curve (meters.tonal_curve: dB per 1/3 octave).
  2. Compare it with the TARGET curve: the median curve of the reference vocals (reference.py -> profile.json).
  3. The difference, smoothed over ~1 octave and limited to +-4 dB, is the EQ move.
     (Smoothing = follow the overall tone, not single notes; limits = a separated reference is never perfect.)
  4. Apply it with a linear-phase filter (no phase smearing), then bring the loudness back to the target.

Run it from the terminal (vocal only):
    uv run python -m vocalpilot.match mixed_vocal.wav samples/references/profile.json out.wav
"""

import json  # read profile.json
import sys  # command-line arguments
from pathlib import Path  # file paths

import numpy as np  # array math
from scipy.signal import firwin2, oaconvolve  # FIR design from a wish-list curve, and fast convolution

from .audio_io import load_audio, save_audio, to_2d  # file helpers
from .meters import THIRD_OCTAVES, tonal_curve  # the tonal-balance meter
from .mixing_rules import MATCH_RULES, VOCAL_RULES, MatchRules, VocalRules  # all the numbers
from .preset_chain import gain_to_target  # loudness back to target with safe peaks


def smooth_curve(curve: np.ndarray, octaves: float) -> np.ndarray:
    """Average each band with its neighbours over about `octaves` octaves (NaN bands are skipped)."""
    half = max(0, int(round(octaves * 3 / 2)))  # how many 1/3-octave neighbours on each side
    out = np.full_like(curve, np.nan, dtype=float)  # result, unknown until filled
    for i in range(curve.size):  # one band at a time
        window = curve[max(0, i - half) : i + half + 1]  # this band and its neighbours
        if np.isfinite(window).any():  # at least one known value
            out[i] = np.nanmean(window)  # their average
    return out  # smoothed curve


def eq_moves(
    own: np.ndarray, target: np.ndarray, rules: MatchRules = MATCH_RULES, no_boost_below_hz: float = 0.0
) -> np.ndarray:
    """The EQ (dB per 1/3-octave band) that moves `own` toward `target`, gently and safely.

    Below no_boost_below_hz only cuts are allowed (the high-pass cleared that area for the 808; never undo it).
    """
    diff = smooth_curve(np.asarray(target, float), rules.smooth_octaves) - smooth_curve(
        np.asarray(own, float), rules.smooth_octaves
    )  # where the target has more (+) or less (-) than the vocal
    diff = np.nan_to_num(diff, nan=0.0)  # unknown bands: no change
    outside = (THIRD_OCTAVES < rules.low_hz) | (THIRD_OCTAVES > rules.high_hz)  # regions we leave alone
    diff[outside] = 0.0  # no matching there
    moves = np.clip(diff * rules.strength, -rules.max_db, rules.max_db)  # go part of the way, never too far
    low = THIRD_OCTAVES < no_boost_below_hz  # the area the high-pass cleaned
    moves[low] = np.minimum(moves[low], 0.0)  # cuts are fine there, boosts are not
    return moves  # the EQ curve


def apply_eq(audio: np.ndarray, sr: int, gains_db: np.ndarray, taps: int = 4097) -> np.ndarray:
    """Apply an EQ curve (dB at THIRD_OCTAVES) with a linear-phase FIR filter; output is time-aligned."""
    taps = taps if taps % 2 == 1 else taps + 1  # odd length = symmetric filter with a whole-sample delay
    nyq = sr / 2  # top frequency
    grid = np.geomspace(20, nyq, 512)  # dense log-spaced frequencies (the ear thinks in octaves)
    g_db = np.interp(np.log2(grid), np.log2(THIRD_OCTAVES), gains_db)  # curve between band centres (flat beyond)
    freq = np.concatenate([[0.0], grid[:-1], [nyq]])  # firwin2 needs 0 Hz ... Nyquist
    gain = 10 ** (np.concatenate([[g_db[0]], g_db[:-1], [g_db[-1]]]) / 20)  # dB -> linear, one per frequency
    h = firwin2(taps, freq, gain, fs=sr)  # the filter: impulse response that has this frequency curve
    x = to_2d(audio).astype(np.float64)  # standard shape, high precision
    y = oaconvolve(x, h[np.newaxis, :], mode="full", axes=1)  # filter every channel
    delay = (taps - 1) // 2  # a linear-phase filter delays everything by half its length
    return y[:, delay : delay + x.shape[1]].astype(np.float32)  # remove the delay: perfectly time-aligned


def describe_moves(gains_db: np.ndarray, top: int = 3) -> str:
    """The biggest EQ moves in words, e.g. '-2.5 dB around 400 Hz, +1.8 dB around 3.2 kHz'."""
    order = np.argsort(-np.abs(gains_db))  # biggest moves first
    parts = []  # pieces of the sentence
    used = []  # centres already mentioned (skip neighbours of the same move)
    for i in order:  # from biggest to smallest
        if abs(gains_db[i]) < 0.5 or len(parts) >= top:  # tiny moves aren't worth saying
            break  # done
        if any(abs(np.log2(THIRD_OCTAVES[i] / u)) <= 1.0 for u in used):  # within an octave of one we said
            continue  # same move, skip
        fc = THIRD_OCTAVES[i]  # this band's centre
        where = f"{fc / 1000:.1f} kHz" if fc >= 1000 else f"{fc:.0f} Hz"  # readable frequency
        parts.append(f"{gains_db[i]:+.1f} dB around {where}")  # e.g. "+1.8 dB around 3.2 kHz"
        used.append(fc)  # remember it
    return ", ".join(parts) if parts else "no change needed (already close)"  # the sentence


def match_vocal(
    vocal: np.ndarray,
    sr: int,
    target_curve: np.ndarray,
    rules: MatchRules = MATCH_RULES,
    vocal_rules: VocalRules = VOCAL_RULES,
) -> tuple[np.ndarray, str]:
    """Nudge a (processed) vocal's tone toward the reference curve; loudness and peaks stay on target."""
    gains = eq_moves(  # the EQ to apply; no boosts within half an octave above the high-pass
        tonal_curve(vocal, sr), np.asarray(target_curve, float), rules, no_boost_below_hz=vocal_rules.hpf_hz * 1.5
    )
    out = apply_eq(vocal, sr, gains, rules.fir_taps)  # apply it
    out, _ = gain_to_target(out, sr, vocal_rules.target_lufs, vocal_rules.ceiling_dbtp)  # loudness back, peaks safe
    step = (
        f"Tone match to your references ({rules.strength:.0%} strength, max {rules.max_db:.0f} dB): "
        f"{describe_moves(gains)}."
    )  # explain what moved
    return out, step  # matched vocal and the explanation


def load_profile(path: str | Path) -> dict:
    """Read profile.json written by reference.py."""
    return json.loads(Path(path).read_text())  # plain dictionary


def main() -> None:
    """Terminal entry point: tone-match one vocal to a reference profile."""
    if len(sys.argv) != 4:  # vocal, profile, output
        print("Usage: uv run python -m vocalpilot.match vocal.wav profile.json out.wav")  # help
        sys.exit(1)  # error code
    vocal, sr = load_audio(sys.argv[1])  # the vocal
    profile = load_profile(sys.argv[2])  # the reference profile
    out, step = match_vocal(vocal, sr, np.array(profile["curves"]["vocal"], float))  # match it
    save_audio(sys.argv[3], out, sr)  # write the result
    print(f"- {step}")  # what was done
    print(f"Saved to {sys.argv[3]}")  # where


if __name__ == "__main__":  # only when run from the terminal
    main()  # start
