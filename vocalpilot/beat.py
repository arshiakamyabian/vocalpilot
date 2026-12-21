"""Beat-aware mixing: measure the BEAT, shift the vocal chain to fit it, then put the vocal on top.

Arshia's rule: don't copy one artist's chain; measure the vocal AND the beat, then decide.
This file does the beat half with clear rules (no AI yet):
  1. measure the beat with the same meters as the vocal (analyze.py)
  2. shift the vocal settings: heavy 808 -> cleaner low end; busy 2-5 kHz -> more presence; dark beat -> less air
  3. glue the vocal INTO the beat (glue.py: ducked reverb + tempo delay, a pocket carved in the beat)
  4. mix the vocal over the beat at the right level

Later, the Critic agent and the AI model reuse these beat measurements.

Run it from the terminal:
    uv run python -m vocalpilot.beat vocal.wav beat.wav mix.wav          (glued, the default)
    uv run python -m vocalpilot.beat vocal.wav beat.wav mix.wav --dry    (old way: dry vocal on top)
    uv run python -m vocalpilot.beat vocal.wav beat.wav mix.wav --reference samples/references/profile.json
                                                                         (tone + balance from your references)
"""

import sys  # read the file names from the terminal
from dataclasses import replace  # copy a frozen settings box with a few values changed

import numpy as np  # array math

from .analyze import Metrics, loudness_lufs, measure, true_peak_dbtp  # the same meters we use on vocals
from .audio_io import load_audio, resample, save_audio, to_2d  # file helpers
from .glue import add_space, carve_beat, detect_bpm  # the "put the vocal inside the beat" tools
from .match import load_profile, match_vocal  # tone-match the vocal to your reference songs
from .mixing_rules import (  # all the numbers
    BEAT_RULES,
    GLUE_RULES,
    MATCH_RULES,
    VOCAL_RULES,
    BeatRules,
    GlueRules,
    MatchRules,
    VocalRules,
)
from .preset_chain import process, safety_limiter  # the vocal chain + a peak-only limiter


def adapt_rules_to_beat(
    beat: Metrics, rules: VocalRules = VOCAL_RULES, beat_rules: BeatRules = BEAT_RULES
) -> tuple[VocalRules, list[str]]:
    """Shift the vocal chain to fit this beat. Returns (new settings, plain-language reasons)."""
    changes = {}  # the settings we will change, e.g. {"hpf_hz": 120.0}
    reasons = []  # one sentence per change, for the explanation
    b = beat.bands_pct  # the beat's tonal balance in percent

    if b["Rumble"] > beat_rules.heavy_low_pct:  # lots of 808 / kick energy below 120 Hz
        changes["hpf_hz"] = rules.hpf_hz + beat_rules.heavy_low_hpf_add_hz  # raise the vocal high-pass
        changes["mud_gain_db"] = rules.mud_gain_db + beat_rules.heavy_low_mud_extra_db  # cut a bit more mud
        reasons.append(  # explain the decision
            f"Heavy low end in the beat ({b['Rumble']:.0f}% below 120 Hz): vocal high-pass raised to "
            f"{changes['hpf_hz']:.0f} Hz and a little more mud cut, so the vocal doesn't fight the 808."
        )

    if b["Presence"] > beat_rules.busy_presence_pct:  # the beat is busy where words live (2-5 kHz)
        changes["presence_gain_db"] = rules.presence_gain_db + beat_rules.busy_presence_extra_db  # more presence
        reasons.append(  # explain the decision
            f"The beat is busy in 2-5 kHz ({b['Presence']:.0f}%): extra presence on the vocal "
            f"({changes['presence_gain_db']:+.1f} dB) so the words cut through."
        )

    if beat.brightness_hz < beat_rules.dark_beat_hz:  # a dark, warm beat
        changes["air_gain_db"] = rules.air_gain_db + beat_rules.dark_beat_air_change_db  # a little less air
        reasons.append(  # explain the decision
            f"Dark beat (centre of gravity {beat.brightness_hz:.0f} Hz): slightly less air on the vocal "
            f"({changes['air_gain_db']:+.1f} dB) so it doesn't sound pasted on top."
        )

    if not reasons:  # nothing extreme about this beat
        reasons.append("The beat is balanced, so the default vocal chain fits it.")  # say so honestly
    return replace(rules, **changes), reasons  # a NEW settings box; the defaults stay untouched


def match_length(beat: np.ndarray, n_samples: int) -> np.ndarray:
    """Cut or pad the beat (with silence) to the vocal's length."""
    if beat.shape[1] >= n_samples:  # the beat is long enough...
        return beat[:, :n_samples]  # ...so cut it to the vocal's length
    pad = np.zeros((beat.shape[0], n_samples - beat.shape[1]), dtype=np.float32)  # silence for the missing part
    return np.concatenate([beat, pad], axis=1)  # beat followed by silence


def match_channels(a: np.ndarray, b: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Give both signals the same number of channels (a mono vocal becomes centred stereo)."""
    if a.shape[0] == b.shape[0]:  # already the same
        return a, b  # nothing to do
    if a.shape[0] == 1:  # a is mono, b is stereo
        return np.repeat(a, b.shape[0], axis=0), b  # copy the mono channel to both sides = centred
    return a, np.repeat(b, a.shape[0], axis=0)  # b is mono, a is stereo


def mix_over_beat(
    vocal: np.ndarray,
    beat: np.ndarray,
    sr: int,
    rules: VocalRules = VOCAL_RULES,
    beat_rules: BeatRules = BEAT_RULES,
    glue: GlueRules | None = GLUE_RULES,
    profile: dict | None = None,
    match_rules: MatchRules = MATCH_RULES,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """The whole beat-aware flow. Returns (processed vocal, vocal + beat mix, plain-language steps).

    glue=None switches the glue off (dry vocal on top), useful for before/after comparisons.
    profile = a reference profile (reference.py -> profile.json): the vocal's tone is matched to the
    reference vocals and the vocal-over-beat level is taken from the references.
    """
    vocal, beat = to_2d(vocal), to_2d(beat)  # standard (channels, samples) shape
    beat = match_length(beat, vocal.shape[1])  # same length as the vocal

    beat_metrics = measure(beat, sr)  # 1. measure the beat with the same meters
    steps = [  # start the story with what we heard in the beat
        f"Beat measured: {beat_metrics.lufs:.1f} LUFS, {beat_metrics.bands_pct['Rumble']:.0f}% low end, "
        f"{beat_metrics.bands_pct['Presence']:.0f}% in 2-5 kHz, centre {beat_metrics.brightness_hz:.0f} Hz."
    ]

    fitted_rules, reasons = adapt_rules_to_beat(beat_metrics, rules, beat_rules)  # 2. shift the vocal chain
    steps += reasons  # add why the chain changed
    vocal_out, vocal_steps = process(vocal, sr, fitted_rules)  # run the vocal chain with the fitted settings
    steps += vocal_steps  # add the vocal chain's own explanations
    if profile is not None:  # match the tone to the reference vocals
        vocal_out, match_step = match_vocal(  # gentle matching EQ, loudness kept on target
            vocal_out, sr, np.array(profile["curves"]["vocal"], float), match_rules, fitted_rules
        )
        steps.append(match_step)  # explain the tone match

    # Make the vocal the same channel layout as the beat BEFORE measuring it. A mono vocal plays from both
    # speakers in the mix, which is ~3 dB louder than the mono file measures (bug found 2026-12-13: the old
    # "+1.5 LU" vocal was really ~+4.5 LU on top, one reason it sounded pasted on).
    vocal_out, beat = match_channels(vocal_out, beat)  # mono vocal -> centred stereo, like in the final mix
    gap_lu = beat_rules.vocal_over_beat_lu  # dry vocal: sit clearly on top
    if glue is not None:  # 3. glue the vocal into the beat
        bpm = detect_bpm(beat, sr, glue)  # the beat's tempo, so the delay lands on the groove
        beat, carve_step = carve_beat(beat, vocal_out, sr, glue)  # pocket in the beat (driven by the DRY vocal)
        vocal_out, space_steps = add_space(vocal_out, sr, bpm, glue)  # reverb + delay around the vocal
        steps += space_steps + [carve_step]  # explain the glue
        gap_lu = glue.vocal_over_beat_lu  # glued vocal: can sit a bit lower and still be heard
    if profile is not None:  # your references decide the balance (kept in a sane range)
        ref_gap = float(profile["target"]["gap_lu"])  # how far the vocal sits over the beat in the references
        gap_lu = float(np.clip(ref_gap, match_rules.gap_min_lu, match_rules.gap_max_lu))  # never extreme
        steps.append(f"Balance from your references: vocal {ref_gap:+.1f} LU over the beat (used {gap_lu:+.1f}).")

    # Measured on the vocal as it will play (stereo, with its space), the same way reference.py measures
    # the separated vocals of your references, so the balance numbers mean the same thing.
    vocal_lufs = loudness_lufs(vocal_out, sr)  # how loud the vocal really is in the mix
    # 4. Level: we keep the vocal at its target and move the BEAT fader, like an engineer would.
    beat_lufs = loudness_lufs(beat, sr)  # how loud the beat is (after carving, if any)
    beat_gain_db = 0.0  # default: leave the beat alone
    if np.isfinite(vocal_lufs) and np.isfinite(beat_lufs):  # both could be measured
        beat_gain_db = float(np.clip(vocal_lufs - gap_lu - beat_lufs, -30, 12))  # beat fader move
    beat_fit = beat * 10 ** (beat_gain_db / 20)  # apply the beat fader

    v, bt = match_channels(vocal_out, beat_fit)  # same channel count for both
    mix = safety_limiter(v + bt, sr, beat_rules.mix_ceiling_dbtp - 0.3)  # sum, then catch any peaks (no make-up gain)
    overshoot = true_peak_dbtp(mix) - beat_rules.mix_ceiling_dbtp  # peaks BETWEEN samples can still poke over
    if overshoot > 0:  # the limiter (which only sees samples) missed some
        mix = mix * 10 ** (-overshoot / 20)  # turn the whole mix down by exactly that much (plain volume, no effect)
    steps.append(  # explain the balance
        f"Beat fader {beat_gain_db:+.1f} dB so the vocal sits {gap_lu:+.1f} LU above the beat; "
        f"mix peaks kept under {beat_rules.mix_ceiling_dbtp:.0f} dBTP."
    )
    return vocal_out, mix.astype(np.float32), steps  # vocal alone, full mix, the story


def main() -> None:
    """Terminal entry point: mix one vocal over one beat and save the mix."""
    args = sys.argv[1:]  # everything typed after the command
    profile = None  # no reference profile unless given
    if "--reference" in args:  # --reference path/to/profile.json
        i = args.index("--reference")  # where the switch is
        profile = load_profile(args[i + 1])  # read the profile
        del args[i : i + 2]  # remove the switch and its file name from the list
    dry = "--dry" in args  # optional switch: skip the glue, for before/after comparisons
    args = [a for a in args if a != "--dry"]  # the file names without the switch
    if len(args) != 3:  # we need a vocal, a beat and an output name
        print("Usage: uv run python -m vocalpilot.beat vocal.wav beat.wav mix.wav [--dry] [--reference profile.json]")
        sys.exit(1)  # exit with an error code
    vocal, sr = load_audio(args[0])  # read the vocal
    beat, beat_sr = load_audio(args[1])  # read the beat
    if beat_sr != sr:  # different sample rates can't be added together
        beat = resample(beat, beat_sr, sr)  # convert the beat to the vocal's rate
    _, mix, steps = mix_over_beat(vocal, beat, sr, glue=None if dry else GLUE_RULES, profile=profile)  # run it all
    save_audio(args[2], mix, sr)  # write the mix
    for s in steps:  # print what was done
        print(f"- {s}")  # one bullet per step
    print(f"Saved to {args[2]}")  # confirm where the file went


if __name__ == "__main__":  # only when run from the terminal
    main()  # start
