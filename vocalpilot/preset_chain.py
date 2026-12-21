"""The baseline: one vocal chain built from the mixing rules (version 2).

Same order as the future AI chain, so the comparison in the thesis is fair:
    gain staging -> high-pass -> corrective EQ (cuts) -> [pre de-esser if S's are strong]
    -> compressor (~6 dB gain reduction) -> de-esser -> tone EQ (boosts) -> saturation
    -> final gain + safety limiter

The settings are the SAME for every voice (only the levels are measured), which is exactly
the weakness VocalPilot's model is meant to fix. With a beat, beat.py shifts the settings first.

Run it from the terminal:
    uv run python -m vocalpilot.preset_chain input.wav output.wav
"""

import sys  # read the input/output file names from the terminal

import numpy as np  # array math
from pedalboard import (  # Spotify's effects: these behave like plugins in a DAW
    Compressor,  # dynamics: evens out levels
    HighpassFilter,  # removes low rumble
    HighShelfFilter,  # boosts/cuts everything above a frequency (air)
    PeakFilter,  # a bell-shaped EQ band
    Pedalboard,  # a chain of effects, like an insert rack
)
from scipy.ndimage import minimum_filter1d, uniform_filter1d  # sliding min / average for the limiter and meters
from scipy.signal import butter, lfilter, sosfiltfilt  # filters for the de-esser

from .analyze import loudness_lufs, measure, true_peak_dbtp  # meters, reused from analyze.py
from .audio_io import load_audio, save_audio, to_2d, to_mono  # file helpers
from .mixing_rules import VOCAL_RULES, VocalRules  # all the numbers


def gain_stage(audio: np.ndarray, sr: int, rules: VocalRules) -> tuple[np.ndarray, float]:
    """Step 0: bring the vocal to the same input level every time (like setting input gain)."""
    lufs = loudness_lufs(audio, sr)  # how loud the raw vocal is
    if not np.isfinite(lufs):  # silence or too short to measure
        return audio, 0.0  # leave it alone
    gain_db = float(np.clip(rules.stage_lufs - lufs, -30, 30))  # fader move to reach the staging level (max 30 dB)
    return (audio * 10 ** (gain_db / 20)).astype(np.float32), gain_db  # apply it, report how much


def cut_eq(rules: VocalRules) -> Pedalboard:
    """Steps 1-2: high-pass + corrective EQ cuts, as one rack (BEFORE the compressor)."""
    return Pedalboard([  # effects run top to bottom, like inserts on a channel
        HighpassFilter(cutoff_frequency_hz=rules.hpf_hz),  # 1. clean the low end
        PeakFilter(cutoff_frequency_hz=rules.mud_hz, gain_db=rules.mud_gain_db, q=rules.mud_q),  # 2a. mud cut
        PeakFilter(cutoff_frequency_hz=rules.nasal_hz, gain_db=rules.nasal_gain_db, q=rules.nasal_q),  # 2b. nasal cut
    ])


def tone_eq(rules: VocalRules) -> Pedalboard:
    """Step 6: tone EQ boosts (AFTER the de-esser, so boosts don't bring harshness back)."""
    return Pedalboard([  # a second EQ, like a second Pro-Q later in the chain
        PeakFilter(cutoff_frequency_hz=rules.presence_hz, gain_db=rules.presence_gain_db, q=rules.presence_q),  # presence
        HighShelfFilter(cutoff_frequency_hz=rules.air_hz, gain_db=rules.air_gain_db),  # air shelf
    ])


def envelope_db(audio: np.ndarray, sr: int, window_ms: float = 10.0) -> np.ndarray:
    """A fast level meter: the loudness (dB) of the mono signal at every sample, 10 ms smoothing."""
    mono = to_mono(audio)[0]  # one channel is enough to read the level
    w = max(1, int(sr * window_ms / 1000))  # window length in samples
    power = uniform_filter1d(mono.astype(np.float64) ** 2, size=w)  # average energy over the window
    return 10 * np.log10(power + 1e-12)  # energy -> dB


def gain_reduction_db(before: np.ndarray, after: np.ndarray, sr: int) -> float:
    """How much the compressor turned the LOUD words down, in dB (what a GR meter shows on peaks)."""
    env_in = envelope_db(before, sr)  # level going in
    env_out = envelope_db(after, sr)  # level coming out
    active = env_in > env_in.max() - 25  # only look where someone is singing/rapping (not silence or breaths)
    if not active.any():  # nothing to measure
        return 0.0  # no reduction
    return float(np.percentile(env_in[active] - env_out[active], 90))  # reduction on the loudest 10% of moments


def compress_to_target(audio: np.ndarray, sr: int, rules: VocalRules) -> tuple[np.ndarray, float, float]:
    """Step 4: compress, moving the threshold until the loud words get ~target dB of gain reduction.

    Like an engineer watching the GR meter and turning the threshold knob until it reads about 6 dB.
    Returns (audio, threshold used, gain reduction reached).
    """
    threshold = rules.comp_threshold_start_db  # first guess
    out, gr = audio, 0.0  # defaults in case the loop never runs
    for _ in range(6):  # a few rounds of "listen, adjust" is enough
        comp = Compressor(  # a fast, 1176-style setting
            threshold_db=threshold,  # where it starts working
            ratio=rules.comp_ratio,  # how strongly
            attack_ms=rules.comp_attack_ms,  # how fast it grabs
            release_ms=rules.comp_release_ms,  # how fast it lets go
        )
        out = comp(audio, sr)  # run the compressor
        gr = gain_reduction_db(audio, out, sr)  # read the "GR meter"
        error = rules.comp_target_gr_db - gr  # positive = not enough compression yet
        if abs(error) < 0.5:  # within half a dB of the target: good
            break  # stop adjusting
        # Above the threshold, each dB of level over it gives (1 - 1/ratio) dB of reduction,
        # so to get `error` dB more reduction we lower the threshold by error / (1 - 1/ratio).
        threshold = float(np.clip(threshold - error / (1 - 1 / rules.comp_ratio), -60, 0))  # turn the knob
    return out.astype(np.float32), threshold, gr  # audio + the settings that were actually used


def deess(
    audio: np.ndarray, sr: int, hz: float, threshold_db: float, ratio: float, max_reduction_db: float
) -> tuple[np.ndarray, float]:
    """Split-band de-esser. Turns down only the highs, only while they are too loud.

    Used twice: as the light pre de-esser and as the main de-esser.
    Returns the processed audio and the maximum reduction applied (dB).
    """
    audio = to_2d(audio)  # standard shape
    sos = butter(2, hz, btype="highpass", fs=sr, output="sos")  # high-pass for the "s" band
    # Zero-phase filtering (forward + backward): the highs stay perfectly time-aligned with the original,
    # so subtracting them really removes them. A normal filter shifts phase and would ADD energy instead.
    highs = sosfiltfilt(sos, audio, axis=-1)  # the sibilance band only (2 passes = 4th-order slope)
    # Envelope: how loud the highs are at each moment (5 ms smoothing, like a fast meter).
    a = 1 - np.exp(-1 / (0.005 * sr))  # one-pole smoothing coefficient for a 5 ms time constant
    power = lfilter([a], [1, -(1 - a)], highs**2, axis=-1)  # smoothed energy of the highs
    level_db = 10 * np.log10(np.max(power, axis=0) + 1e-12)  # link channels: use the louder one (keeps the stereo image)
    over = np.maximum(level_db - threshold_db, 0)  # how many dB above the threshold (0 if below)
    reduction_db = np.minimum(over * (1 - 1 / ratio), max_reduction_db)  # compressor maths, capped
    gain = 10 ** (-reduction_db / 20)  # dB reduction -> linear gain (1.0 = untouched)
    out = audio - highs * (1 - gain)  # remove only the part of the highs we want gone; the rest stays exact
    return out.astype(np.float32), float(reduction_db.max(initial=0.0))  # audio + strongest reduction used


def saturate(audio: np.ndarray, rules: VocalRules) -> np.ndarray:
    """Step 7: gentle tanh soft-clipping, blended in parallel (like a mix knob)."""
    drive = 10 ** (rules.sat_drive_db / 20)  # dB -> linear drive amount
    wet = np.tanh(audio * drive) / np.tanh(drive)  # soft clip, then scale so full scale stays full scale
    return ((1 - rules.sat_mix) * audio + rules.sat_mix * wet).astype(np.float32)  # blend dry and saturated


def safety_limiter(audio: np.ndarray, sr: int, ceiling_db: float, window_ms: float = 10.0) -> np.ndarray:
    """A simple look-ahead peak limiter that ONLY turns peaks down (no make-up gain).

    (pedalboard's Limiter adds make-up gain like a maximizer, which would break our loudness target.)
    """
    ceiling = 10 ** (ceiling_db / 20)  # dB ceiling -> linear amplitude
    peak = np.max(np.abs(audio), axis=0)  # loudest channel at each sample (keeps the stereo image)
    needed = np.minimum(1.0, ceiling / np.maximum(peak, 1e-12))  # gain each sample needs to stay under the ceiling
    w = max(3, int(sr * window_ms / 1000) | 1)  # window length in samples, odd number so it is centred
    gain = minimum_filter1d(needed, size=w)  # look ahead/behind: start turning down BEFORE the peak arrives
    gain = uniform_filter1d(gain, size=w)  # smooth the gain so it doesn't click (still never above "needed")
    return (audio * gain).astype(np.float32)  # apply the same gain to every channel


def gain_to_target(
    audio: np.ndarray, sr: int, target_lufs: float, ceiling_dbtp: float
) -> tuple[np.ndarray, float]:
    """Step 8: set the loudness to the target; a limiter keeps peaks under the ceiling."""
    lufs = loudness_lufs(audio, sr)  # how loud it is now
    if not np.isfinite(lufs):  # silence or too short to measure
        return audio.astype(np.float32), 0.0  # leave it alone
    gain_db = float(np.clip(target_lufs - lufs, -24, 24))  # fader move needed (never more than 24 dB)
    for _ in range(3):  # limiting lowers loudness a bit, so correct and try again (3 rounds is plenty)
        out = safety_limiter(audio * 10 ** (gain_db / 20), sr, ceiling_dbtp - 0.3)  # gain, then catch peaks
        error = target_lufs - loudness_lufs(out, sr)  # how far from the target we still are
        if abs(error) < 0.2:  # close enough (0.2 LU is below what people can hear)
            break  # stop correcting
        gain_db = float(np.clip(gain_db + error, -24, 24))  # push the fader a little more
    tp = true_peak_dbtp(out)  # peaks between samples can still poke out slightly
    if tp > ceiling_dbtp:  # if they do...
        out = out * 10 ** ((ceiling_dbtp - tp) / 20)  # ...trim the whole file just enough
    return out.astype(np.float32), gain_db  # final audio + how much gain we used


def process(audio: np.ndarray, sr: int, rules: VocalRules = VOCAL_RULES) -> tuple[np.ndarray, list[str]]:
    """Run the whole baseline chain. Returns (processed audio, plain-language steps)."""
    audio = to_2d(audio)  # standard shape
    steps = []  # explanations, in the same order the audio is processed

    raw_sibilance = measure(audio, sr).bands_pct["Sibilance"]  # how sibilant the RAW vocal is (decides step 3)

    out, stage_db = gain_stage(audio, sr, rules)  # step 0
    steps.append(f"Input gain {stage_db:+.1f} dB so every vocal enters the chain at {rules.stage_lufs:.0f} LUFS.")  # explain step 0

    out = cut_eq(rules)(out, sr)  # steps 1-2
    steps.append(f"High-pass at {rules.hpf_hz:.0f} Hz to clean the low end and leave room for the 808.")  # explain step 1
    steps.append(  # explain the corrective cuts
        f"Corrective EQ: {rules.mud_gain_db:+.1f} dB at {rules.mud_hz:.0f} Hz (mud), "
        f"{rules.nasal_gain_db:+.1f} dB at {rules.nasal_hz:.0f} Hz (nasal)."
    )

    if raw_sibilance > rules.pre_deess_trigger_pct:  # step 3: only for very sibilant vocals
        out, pre_red = deess(  # light de-esser before the compressor
            out, sr, rules.pre_deess_hz, rules.pre_deess_threshold_db,  # where and when it starts
            rules.pre_deess_ratio, rules.pre_deess_max_reduction_db,  # how hard, and its limit
        )
        steps.append(  # explain why it ran
            f"Strong S's ({raw_sibilance:.0f}% of energy in 5-10 kHz), so a light de-esser ran first "
            f"(up to {pre_red:.1f} dB) to keep them from hitting the compressor."
        )

    out, thr, gr = compress_to_target(out, sr, rules)  # step 4
    steps.append(  # explain the compressor with the values it actually used
        f"Compression {rules.comp_ratio:.0f}:1, {rules.comp_attack_ms:.0f} ms attack, "
        f"{rules.comp_release_ms:.0f} ms release; threshold set to {thr:.1f} dB for about "
        f"{gr:.1f} dB of gain reduction on the loud words."
    )

    out, max_red = deess(  # step 5: main de-esser
        out, sr, rules.deess_hz, rules.deess_threshold_db, rules.deess_ratio, rules.deess_max_reduction_db  # its settings
    )
    steps.append(  # explain with what actually happened
        f"De-esser above {rules.deess_hz / 1000:.1f} kHz: cut harsh 's' sounds by up to {max_red:.1f} dB."
        if max_red > 0.5 else "De-esser: sibilance was already under control, so it barely touched it."
    )

    out = tone_eq(rules)(out, sr)  # step 6
    steps.append(  # explain step 6
        f"Tone EQ: {rules.presence_gain_db:+.1f} dB at {rules.presence_hz / 1000:.1f} kHz (presence), "
        f"{rules.air_gain_db:+.1f} dB shelf above {rules.air_hz / 1000:.0f} kHz (air)."
    )

    out = saturate(out, rules)  # step 7
    steps.append(f"Light saturation ({rules.sat_mix * 100:.0f}% blend) for density and presence.")  # explain step 7

    out, gain_db = gain_to_target(out, sr, rules.target_lufs, rules.ceiling_dbtp)  # step 8
    steps.append(  # explain step 8
        f"Gain {gain_db:+.1f} dB to reach {rules.target_lufs:.0f} LUFS, peaks kept under {rules.ceiling_dbtp:.0f} dBTP."
    )
    return out, steps  # processed vocal + the story of what was done


def main() -> None:
    """Terminal entry point: process one file and save the result."""
    if len(sys.argv) != 3:  # we need an input and an output name
        print("Usage: uv run python -m vocalpilot.preset_chain input.wav output.wav")  # show how to use it
        sys.exit(1)  # exit with an error code
    audio, sr = load_audio(sys.argv[1])  # read the vocal
    out, steps = process(audio, sr)  # run the chain
    save_audio(sys.argv[2], out, sr)  # write the result
    for s in steps:  # print what was done
        print(f"- {s}")  # one bullet per step
    print(f"Saved to {sys.argv[2]}")  # confirm where the file went


if __name__ == "__main__":  # only when run from the terminal
    main()  # start
