"""Mix a whole vocal session over its beat: lead sections, doubles, backing vocals and ad-libs.

A real song is not one vocal file. Like an engineer opening a session, this file:
  1. finds each track's ROLE (main lead, lead section, double, backing) from its name and from when it sings
  2. measures the beat and adapts the vocal chain to it (beat.py)
  3. runs every track through the chain, each with its own measurements (preset_chain.py)
  4. makes the lead sections sound like one record (tone matching, match.py), or matches them to your
     reference songs if a profile is given
  5. sets levels and panning: doubles under the lead, backing vocals lower and spread left/right
  6. glues the vocals into the beat (glue.py) and sets the vocal-over-beat balance

Run it from the terminal (a folder with the vocal stems + a file called beat.* or *maket* / *instrumental*):
    uv run python -m vocalpilot.session samples/songs/away out_folder
    uv run python -m vocalpilot.session samples/songs/away out_folder --dry
    uv run python -m vocalpilot.session samples/songs/away out_folder --reference samples/references/profile.json
"""

import re  # clean up track names like "0002 - lead1"
import sys  # command-line arguments
from dataclasses import dataclass, replace  # small record type; copy settings with a few changes
from pathlib import Path  # file paths

import numpy as np  # array math

from .analyze import loudness_lufs, measure, true_peak_dbtp  # meters
from .audio_io import SUPPORTED, load_audio, resample, save_audio, to_2d  # file helpers
from .beat import adapt_rules_to_beat, match_length  # beat-aware chain settings
from .glue import add_space, carve_beat, detect_bpm, vocal_activity  # space, pocket, tempo
from .match import load_profile, match_vocal  # tone matching
from .meters import tonal_curve  # tonal-balance meter
from .mixing_rules import (  # all the numbers
    BEAT_RULES,
    GLUE_RULES,
    MATCH_RULES,
    SESSION_RULES,
    VOCAL_RULES,
    BeatRules,
    GlueRules,
    MatchRules,
    SessionRules,
    VocalRules,
)
from .preset_chain import gain_to_target, process, safety_limiter  # chain, loudness targeting, peak limiter

BEAT_WORDS = ("beat", "maket", "instrumental", "inst")  # file names that mean "this is the beat"


@dataclass(eq=False)  # compare tracks by identity (comparing their audio arrays would fail)
class Track:
    """One vocal track of the session."""

    name: str  # e.g. "lead1"
    audio: np.ndarray  # samples, (channels, samples)
    role: str = ""  # "main", "section", "double" or "back" (filled in by assign_roles)
    pan: float = 0.0  # -1 = left, 0 = centre, +1 = right


def clean_name(stem: str) -> str:
    """'0002 - lead1' -> 'lead1' (DAW exports put track numbers in front)."""
    return re.sub(r"^\d+\s*-\s*", "", stem).strip() or stem  # drop the number; keep the original if nothing is left


def assign_roles(tracks: list[Track], sr: int, rules: SessionRules = SESSION_RULES) -> list[str]:
    """Give every track a role and a pan position. Returns plain-language reasons."""
    acts = {t.name: vocal_activity(t.audio, sr) > 0.15 for t in tracks}  # where each track is singing
    is_back = [any(w in t.name.lower() for w in rules.back_words) for t in tracks]  # named like a backing track
    leads = [t for t, b in zip(tracks, is_back) if not b]  # lead-type tracks
    if not leads:  # everything is named "back": the busiest one must be the lead
        leads = [max(tracks, key=lambda t: acts[t.name].mean())]  # most active track
    main = max(leads, key=lambda t: acts[t.name].mean())  # the lead that sings the most = main lead
    reasons = []  # what we decided and why
    side = 1.0  # first backing track goes right, the next left, and so on
    for t in tracks:  # decide each track
        sung = acts[t.name].mean() * 100  # % of the song this track sings
        if t is main:  # the main lead
            t.role = "main"  # centre, full level
            reasons.append(f"{t.name}: main lead (sings {sung:.0f}% of the song).")
        elif t in leads:  # another lead-type track
            overlap = 100 * (acts[t.name] & acts[main.name]).sum() / max(1, acts[t.name].sum())  # sings WITH the lead?
            t.role = "double" if overlap > rules.double_overlap_pct else "section"  # with it = double, apart = section
            what = "double under the lead" if t.role == "double" else "another lead section (same level as the lead)"
            reasons.append(f"{t.name}: {what} ({overlap:.0f}% of its singing overlaps {main.name}).")
        else:  # a backing vocal / ad-lib
            t.role = "back"  # lower, panned, more space
            t.pan = side * rules.back_pan  # alternate sides
            side = -side  # next one goes to the other side
            where = "right" if t.pan > 0 else "left"  # for the explanation
            reasons.append(f"{t.name}: backing / ad-lib, {rules.back_db:+.0f} dB, panned {where}.")
    return reasons  # explanation lines


def pan_stereo(mono: np.ndarray, pan: float) -> np.ndarray:
    """Place a mono track in stereo. At pan 0 both sides get the full signal (same as the rest of VocalPilot),
    and the total power stays the same at every position (constant-power pan law)."""
    theta = (np.clip(pan, -1, 1) + 1) * np.pi / 4  # 0 = hard left, pi/4 = centre, pi/2 = hard right
    left, right = np.sqrt(2) * np.cos(theta), np.sqrt(2) * np.sin(theta)  # gains: (1, 1) at the centre
    m = to_2d(mono).mean(axis=0)  # make sure it's one channel
    return np.stack([m * left, m * right]).astype(np.float32)  # (2, samples)


def mix_session(
    tracks: dict[str, np.ndarray],
    beat: np.ndarray | None,
    sr: int,
    rules: VocalRules = VOCAL_RULES,
    beat_rules: BeatRules = BEAT_RULES,
    glue: GlueRules | None = GLUE_RULES,
    session: SessionRules = SESSION_RULES,
    profile: dict | None = None,
    match_rules: MatchRules = MATCH_RULES,
    keep: dict | None = None,
    bpm: float | None = None,
    info: dict | None = None,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Mix all vocal tracks over the beat. Returns (vocal bus, full mix, plain-language steps).

    beat=None mixes the vocals on their own (no beat fitting, no pocket, no balance).
    keep: pass an empty dict to receive every processed track (name -> (role, mono audio)), e.g. to save stems.
    bpm: the song's tempo, if known (otherwise it is detected from the beat; 120 without a beat).
    info: pass an empty dict to receive the numbers the mix used (bpm, gap_lu, beat_gain_db, has_beat).
    """
    n = max(to_2d(a).shape[1] for a in tracks.values())  # length of the longest track
    items = [Track(name, match_length(to_2d(a), n)) for name, a in tracks.items()]  # same length for all
    has_beat = beat is not None and bool(np.any(beat))  # a real beat (not missing, not silent)
    if has_beat:  # bring the beat to the same shape
        beat = match_length(to_2d(beat), n)  # the beat too
        if beat.shape[0] == 1:  # a mono beat...
            beat = np.repeat(beat, 2, axis=0)  # ...becomes centred stereo
        beat_metrics = measure(beat, sr)  # 1. measure the beat
        steps = [
            f"Beat measured: {beat_metrics.lufs:.1f} LUFS, centre {beat_metrics.brightness_hz:.0f} Hz, "
            f"{beat_metrics.bands_pct['Rumble']:.0f}% of its energy below 120 Hz."
        ]
        fitted, reasons = adapt_rules_to_beat(beat_metrics, rules, beat_rules)  # 2. fit the chain to the beat
        steps += reasons  # why the chain changed
    else:  # vocals only
        fitted = rules  # the default chain
        steps = ["No beat: the vocals are mixed on their own (no beat fitting, no pocket, no balance)."]
    steps += assign_roles(items, sr, session)  # 3. who is who

    processed = {}  # name -> processed mono vocal
    for t in items:  # 4. every track through the chain
        if not np.isfinite(loudness_lufs(t.audio, sr)):  # an empty (silent) track
            steps.append(f"{t.name}: silent, skipped.")  # nothing to mix
            continue  # next track
        r = fitted if t.role != "back" else replace(fitted, hpf_hz=max(fitted.hpf_hz, session.back_hpf_hz))  # thinner backs
        out, chain_steps = process(t.audio, sr, r)  # the chain measures THIS track and adapts its gain/comp/de-ess
        processed[t.name] = out  # keep it
        if t.role == "main":  # tell the full story once, for the main lead
            steps += [f"[{t.name}] {s}" for s in chain_steps]
        else:  # the others get one line
            steps.append(f"[{t.name}] same chain, with input gain, compression and de-essing measured on this track.")

    # 5. Make the lead tracks sound like one record (or like your references).
    lead_like = [t for t in items if t.role in ("main", "section", "double") and t.name in processed]  # tracks to match
    target, strength, why = None, session.section_match_strength, ""  # nothing to match yet
    if profile is not None:  # your references decide the tone
        target = np.array(profile["curves"]["vocal"], float)  # median reference vocal curve
        strength, why = match_rules.strength, "your reference songs"  # reference strength
    elif sum(t.role in ("main", "section") for t in lead_like) > 1:  # several lead sections: make them alike
        secs = [t for t in lead_like if t.role in ("main", "section")]  # the sections
        curves = np.array([tonal_curve(processed[t.name], sr) for t in secs])  # each section's tone
        weights = np.array([vocal_activity(processed[t.name], sr).mean() for t in secs]) + 1e-9  # how much each sings
        target = np.nansum(curves * weights[:, None], axis=0) / weights.sum()  # their average tone (busiest counts most)
        why = "the average of the lead sections, so they sound like one record"  # explanation
    if target is not None:  # we have something to match to
        mr = replace(match_rules, strength=strength)  # how strongly
        for t in lead_like:  # each lead-type track
            processed[t.name], step = match_vocal(processed[t.name], sr, target, mr, fitted)  # gentle matching EQ
            steps.append(f"[{t.name}] {step.replace('your references', why)}")  # explain per track

    if keep is not None:  # the caller wants the processed tracks
        keep.update({t.name: (t.role, processed[t.name]) for t in items if t.name in processed})  # name -> (role, audio)

    # 6. Levels and panning into two buses: lead (main, sections, doubles) and backing.
    lead_bus = np.zeros((2, n), np.float32)  # stereo lead bus
    back_bus = np.zeros((2, n), np.float32)  # stereo backing bus
    for t in items:  # place every processed track
        if t.name not in processed:  # skipped (silent)
            continue  # nothing to place
        gain_db = {"double": session.double_db, "back": session.back_db}.get(t.role, 0.0)  # level vs. the lead
        placed = pan_stereo(processed[t.name], t.pan) * 10 ** (gain_db / 20)  # pan, then set the level
        if t.role == "back":  # backing vocals go to their own bus
            back_bus += placed  # add to the backing bus
        else:  # main, sections and doubles
            lead_bus += placed  # add to the lead bus
    if any(t.role == "double" for t in items):  # explain doubles once
        steps.append(f"Doubles sit {session.double_db:+.0f} dB under the lead, in the centre, for thickness.")

    # 7. Glue: one pocket in the beat for the lead, space around both buses (more for the backs).
    gap_lu = beat_rules.vocal_over_beat_lu  # dry default
    if bpm is None:  # tempo not given
        bpm = detect_bpm(beat, sr, glue or GLUE_RULES) if has_beat else 120.0  # from the beat, or a neutral 120
    if glue is not None:  # glue the vocals in
        carve_step = None  # no pocket without a beat
        if has_beat:  # carve only a real beat
            beat, carve_step = carve_beat(beat, lead_bus, sr, glue)  # pocket where the lead sings
        lead_bus, space_steps = add_space(lead_bus, sr, bpm, glue)  # reverb + delay around the lead
        if np.any(back_bus):  # there are backing vocals
            back_glue = replace(glue, reverb_send_db=glue.reverb_send_db + session.back_reverb_extra_db)  # more space
            back_bus, _ = add_space(back_bus, sr, bpm, back_glue)  # backs sit further back
            space_steps.append(f"Backing vocals get {session.back_reverb_extra_db:+.0f} dB more reverb, so they sit behind the lead.")
        steps += space_steps + ([carve_step] if carve_step else [])  # explain the glue
        gap_lu = glue.vocal_over_beat_lu  # glued default balance
    if profile is not None and has_beat:  # your references decide the balance
        ref_gap = float(profile["target"]["gap_lu"])  # vocal over beat in the references
        gap_lu = float(np.clip(ref_gap, match_rules.gap_min_lu, match_rules.gap_max_lu))  # never extreme
        steps.append(f"Balance from your references: lead vocal {ref_gap:+.1f} LU over the beat (used {gap_lu:+.1f}).")

    # 8. Balance: the LEAD sits gap_lu over the beat; we move the beat fader, like an engineer would.
    vocals = lead_bus + back_bus  # the whole vocal bus
    beat_gain_db = 0.0  # default: leave the beat alone
    if has_beat:  # set the balance and add the beat
        lead_lufs, beat_lufs = loudness_lufs(lead_bus, sr), loudness_lufs(beat, sr)  # measured as they will play
        if np.isfinite(lead_lufs) and np.isfinite(beat_lufs):  # both measurable
            beat_gain_db = float(np.clip(lead_lufs - gap_lu - beat_lufs, -30, 12))  # beat fader move
        summed = vocals + beat * 10 ** (beat_gain_db / 20)  # vocals + beat at its new fader position
    else:  # vocals only
        summed = vocals  # nothing to add
    mix = safety_limiter(summed, sr, beat_rules.mix_ceiling_dbtp - 0.3)  # catch peaks (no make-up gain)
    overshoot = true_peak_dbtp(mix) - beat_rules.mix_ceiling_dbtp  # inter-sample peaks the limiter can't see
    if overshoot > 0:  # any left?
        mix = mix * 10 ** (-overshoot / 20)  # trim the whole mix by exactly that much
    if has_beat:  # explain the balance
        steps.append(
            f"Beat fader {beat_gain_db:+.1f} dB so the lead sits {gap_lu:+.1f} LU above the beat; "
            f"mix peaks kept under {beat_rules.mix_ceiling_dbtp:.0f} dBTP."
        )
    else:  # explain the safety step
        steps.append(f"Vocal mix peaks kept under {beat_rules.mix_ceiling_dbtp:.0f} dBTP.")
    if info is not None:  # the caller wants the numbers
        info.update({"bpm": float(bpm), "gap_lu": float(gap_lu), "beat_gain_db": beat_gain_db, "has_beat": has_beat})
    return vocals.astype(np.float32), mix.astype(np.float32), steps  # vocal bus, full mix, the story


def before_mix(
    tracks: dict[str, np.ndarray], beat: np.ndarray | None, sr: int, gap_lu: float, match_lufs: float, ceiling_dbtp: float
) -> np.ndarray:
    """The fair 'before' for A/B tests: the RAW vocals (no processing, recorded levels between tracks), set at the
    same balance over the beat, then the whole thing at the same loudness as the VocalPilot mix.
    Equal loudness matters: in a blind test the louder version almost always sounds 'better'."""
    n = max(to_2d(a).shape[1] for a in tracks.values())  # longest track
    vocals = sum(pan_stereo(match_length(to_2d(a), n), 0.0) for a in tracks.values())  # raw vocals, centred
    mix = vocals  # rough mix, no processing at all
    if beat is not None and np.any(beat):  # add the beat at the same balance as the real mix
        bt = match_length(to_2d(beat), n)  # the beat at the same length
        bt = np.repeat(bt, 2, axis=0) if bt.shape[0] == 1 else bt  # stereo
        v_lufs, b_lufs = loudness_lufs(vocals, sr), loudness_lufs(bt, sr)  # how loud each is
        if np.isfinite(v_lufs) and np.isfinite(b_lufs):  # both measurable
            bt = bt * 10 ** ((v_lufs - gap_lu - b_lufs) / 20)  # same balance rule as the real mix
        mix = vocals + bt  # raw vocals + beat
    if not np.isfinite(match_lufs):  # nothing to match to
        return mix.astype(np.float32)  # just the rough mix
    out, _ = gain_to_target(mix, sr, match_lufs, ceiling_dbtp)  # exactly the mix's loudness, same peak ceiling
    return out  # the 'before' version


def equal_loudness(a: np.ndarray, b: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray]:
    """Bring two versions to the SAME loudness by turning the louder one down (turning down never needs a limiter).
    Used for fair before/after listening."""
    la, lb = loudness_lufs(a, sr), loudness_lufs(b, sr)  # loudness of both
    if not (np.isfinite(la) and np.isfinite(lb)):  # one of them is silent
        return a, b  # nothing sensible to do
    common = min(la, lb)  # the quieter level
    return (a * 10 ** ((common - la) / 20)).astype(np.float32), (b * 10 ** ((common - lb) / 20)).astype(np.float32)


def load_session(folder: Path) -> tuple[dict[str, np.ndarray], np.ndarray, int, str]:
    """Read a session folder: every audio file is a vocal track, except the beat. Returns (tracks, beat, sr, beat name)."""
    files = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED)  # all audio files
    beats = [p for p in files if p.stem.lower() == "beat"] or [
        p for p in files if any(w in p.stem.lower() for w in BEAT_WORDS) and "master" not in p.stem.lower()
    ]  # a file called "beat" wins; otherwise a beat-like name that isn't a mastered copy
    if not beats:  # no beat found
        raise ValueError(f"No beat in {folder}: name it beat.wav / beat.mp3 (or include 'maket' / 'instrumental').")
    vocal_files = [p for p in files if not any(w in p.stem.lower() for w in BEAT_WORDS + ("master",))]  # the vocals
    if not vocal_files:  # nothing to mix
        raise ValueError(f"No vocal tracks in {folder}.")
    sr = load_audio(vocal_files[0])[1]  # the session's sample rate = the first vocal's
    tracks = {clean_name(p.stem): load_audio(p, target_sr=sr)[0] for p in vocal_files}  # every vocal at that rate
    beat, beat_sr = load_audio(beats[0])  # the beat
    if beat_sr != sr:  # different rate
        beat = resample(beat, beat_sr, sr)  # convert it
    return tracks, beat, sr, beats[0].name  # everything the mixer needs


def main() -> None:
    """Terminal entry point: mix one session folder; save mix, vocals, a loudness-matched A/B pair, steps and stems."""
    args = sys.argv[1:]  # what was typed after the command
    profile = None  # no references unless given
    if "--reference" in args:  # --reference path/to/profile.json
        i = args.index("--reference")  # where the switch is
        profile = load_profile(args[i + 1])  # read it
        del args[i : i + 2]  # remove switch and file name
    dry = "--dry" in args  # skip the glue?
    args = [a for a in args if a != "--dry"]  # the folders only
    if len(args) != 2:  # session folder + output folder
        print("Usage: uv run python -m vocalpilot.session <session folder> <output folder> [--dry] [--reference profile.json]")
        sys.exit(1)  # error code
    tracks, beat, sr, beat_name = load_session(Path(args[0]))  # read the session
    print(f"Beat: {beat_name}; vocal tracks: {', '.join(tracks)}")  # what was found
    kept = {}  # will receive the processed tracks
    vocals, mix, steps = mix_session(tracks, beat, sr, glue=None if dry else GLUE_RULES, profile=profile, keep=kept)
    out = Path(args[1])  # output folder
    (out / "stems").mkdir(parents=True, exist_ok=True)  # make it (and a stems folder) if needed
    for name, (role, audio) in kept.items():  # every processed track, dry, centred, at -16 LUFS
        save_audio(out / "stems" / f"{name} ({role}).wav", audio, sr)  # ready to drop into a DAW
    save_audio(out / "mix.wav", mix, sr)  # the full mix
    save_audio(out / "vocals.wav", vocals, sr)  # the vocals alone (to check the vocal sound)
    (out / "steps.txt").write_text("\n".join(f"- {s}" for s in steps) + "\n")  # the explanation
    gap = GLUE_RULES.vocal_over_beat_lu if not dry else BEAT_RULES.vocal_over_beat_lu  # the balance the mix used
    before = before_mix(tracks, beat, sr, gap, loudness_lufs(mix, sr), BEAT_RULES.mix_ceiling_dbtp)  # fair 'before'
    before, after = equal_loudness(before, mix, sr)  # the A/B pair at exactly the same loudness
    save_audio(out / "before.wav", before, sr)  # A/B: raw vocals over the beat, no processing
    save_audio(out / "after.wav", after, sr)  # A/B: VocalPilot, exactly as loud as before.wav
    for s in steps:  # print it too
        print(f"- {s}")  # one bullet per step
    print(f"Saved to {out}/ (mix.wav, vocals.wav, before.wav + after.wav for A/B, steps.txt, stems/)")  # where


if __name__ == "__main__":  # only when run from the terminal
    main()  # start
