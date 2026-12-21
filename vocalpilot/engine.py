"""The VocalPilot engine: ONE function, mix(), that the website, the app and (later) the AI model all call.

    result = mix(tracks={"lead": audio}, sr=44100, beat=beat_audio, addons={"space": 0.3})

Today the "Hands" are the rule-based chain (preset_chain + glue + session: the thesis BASELINE).
In Phase 4 the trained model (Ear + Brain) will predict the settings instead of the rules; the engine's
inputs and outputs stay the same, so the website keeps working without changes.

Add-ons (each from -1 to +1, 0 = VocalPilot's own choice):
    space    - reverb amount and size
    echo     - delay amount and repeats (-1 = no echo)
    presence - presence + air (how forward and bright the voice is)
    width    - how wide the backing vocals and the reverb spread (-1 = narrow)
"""

from dataclasses import dataclass, field, replace  # small records; copy settings with a few changes

import numpy as np  # array math

from .analyze import Metrics, loudness_lufs, measure  # meters
from .audio_io import to_2d  # shape helper
from .meters import THIRD_OCTAVES, loudness_range_lu, tonal_curve  # extra meters
from .mixing_rules import (  # all the numbers
    BEAT_RULES,
    GLUE_RULES,
    SESSION_RULES,
    VOCAL_RULES,
    GlueRules,
    SessionRules,
    VocalRules,
)
from .session import before_mix, equal_loudness, mix_session  # the session mixer and the fair A/B tools


@dataclass
class Addons:
    """The four character controls. 0 everywhere = exactly VocalPilot's own mix."""

    space: float = 0.0  # reverb
    echo: float = 0.0  # delay
    presence: float = 0.0  # forward / bright
    width: float = 0.0  # stereo spread

    @classmethod
    def from_dict(cls, d: dict | None) -> "Addons":
        """Build from a plain dict (e.g. from the website), ignoring unknown keys, clipping to -1..+1."""
        d = d or {}  # None -> empty
        return cls(**{k: float(np.clip(float(d.get(k, 0.0)), -1, 1)) for k in ("space", "echo", "presence", "width")})


def apply_addons(
    a: Addons, rules: VocalRules, glue: GlueRules, session: SessionRules
) -> tuple[VocalRules, GlueRules, SessionRules, list[str]]:
    """Turn the add-on knobs into settings changes. Returns the new settings + one note per knob that moved."""
    rules = replace(  # Presence: the tone EQ's presence and air boosts
        rules,
        presence_gain_db=rules.presence_gain_db + 2.5 * a.presence,  # up to +-2.5 dB at 3.5 kHz
        air_gain_db=rules.air_gain_db + 1.5 * a.presence,  # up to +-1.5 dB air
    )
    glue = replace(  # Space, Echo and Width on the sends
        glue,
        reverb_send_db=glue.reverb_send_db + 6.0 * a.space,  # +-6 dB of reverb
        reverb_room_size=float(np.clip(glue.reverb_room_size + 0.25 * a.space, 0.05, 0.95)),  # smaller / bigger room
        delay_send_db=glue.delay_send_db + 8.0 * a.echo if a.echo > -0.99 else -90.0,  # -1 switches the echo off
        delay_feedback=float(np.clip(glue.delay_feedback + 0.15 * a.echo, 0.0, 0.6)),  # fewer / more repeats
        reverb_width=float(np.clip(glue.reverb_width + 0.6 * min(a.width, 0.0), 0.0, 1.0)),  # narrower tail (max = 1)
    )
    session = replace(session, back_pan=float(np.clip(session.back_pan + 0.4 * a.width, 0.0, 1.0)))  # backs wider
    notes = []  # explain only what moved
    for name, value, what in (
        ("Space", a.space, "reverb"),
        ("Echo", a.echo, "delay"),
        ("Presence", a.presence, "presence and air"),
        ("Width", a.width, "stereo spread"),
    ):
        if abs(value) >= 0.05:  # a real move
            notes.append(f"Add-on {name} {value:+.2f}: {'more' if value > 0 else 'less'} {what} than VocalPilot's choice.")
    return rules, glue, session, notes  # the new settings and the explanation


@dataclass
class MixResult:
    """Everything one mix produces."""

    sr: int  # sample rate
    after: np.ndarray  # the VocalPilot mix, at its own loudness
    before: np.ndarray  # fair 'before': raw vocals (same balance), same loudness as after_ab
    after_ab: np.ndarray  # the mix at exactly the same loudness as `before` (for A/B)
    vocals: np.ndarray  # the processed vocal bus
    steps: list[str]  # plain-language explanation
    tracks: list[dict]  # [{"name", "role"}] per vocal track
    main: str  # the main lead's name
    main_raw: np.ndarray  # the main lead as recorded
    main_processed: np.ndarray  # the main lead after the chain (dry, mono)
    info: dict = field(default_factory=dict)  # bpm, gap_lu, beat_gain_db, has_beat


def mix(
    tracks: dict[str, np.ndarray],
    sr: int,
    beat: np.ndarray | None = None,
    addons: Addons | dict | None = None,
    profile: dict | None = None,
    glue_on: bool = True,
) -> MixResult:
    """Mix one or more vocal tracks (optionally over a beat). The single entry point of VocalPilot."""
    if not tracks:  # nothing to mix
        raise ValueError("Give at least one vocal track.")  # clear message
    tracks = {name: to_2d(a) for name, a in tracks.items()}  # standard shape for every track
    a = addons if isinstance(addons, Addons) else Addons.from_dict(addons)  # knobs
    rules, glue, session, notes = apply_addons(a, VOCAL_RULES, GLUE_RULES, SESSION_RULES)  # knobs -> settings
    kept, info = {}, {}  # will receive the processed tracks and the numbers used
    vocals, after, steps = mix_session(  # the actual mixing
        tracks, beat, sr, rules, BEAT_RULES, glue if glue_on else None, session, profile, keep=kept, info=info
    )
    if not kept:  # every track was silent
        raise ValueError("No singing found: the vocal track(s) are silent.")  # clear message instead of a crash
    steps = notes + steps  # add-on notes first
    before = before_mix(tracks, beat, sr, info["gap_lu"], loudness_lufs(after, sr), BEAT_RULES.mix_ceiling_dbtp)  # A
    before, after_ab = equal_loudness(before, after, sr)  # A and B at exactly the same loudness
    main = next((n for n, (role, _) in kept.items() if role == "main"), next(iter(kept)))  # the main lead's name
    return MixResult(  # pack everything
        sr=sr,
        after=after,
        before=before,
        after_ab=after_ab,
        vocals=vocals,
        steps=steps,
        tracks=[{"name": n, "role": role} for n, (role, _) in kept.items()],
        main=main,
        main_raw=tracks[main],
        main_processed=kept[main][1],
        info=info,
    )


def _metrics_dict(m: Metrics, lra: float) -> dict:
    """The numbers the website shows for one version of the vocal."""
    return {  # rounded for display
        "lufs": round(m.lufs, 1),  # integrated loudness
        "true_peak": round(m.true_peak_dbtp, 1),  # true peak
        "lra": round(lra, 1),  # loudness range
        "brightness": round(m.brightness_hz),  # spectral centroid
        "mud": round(m.bands_pct["Body / mud"], 1),  # % in 120-500 Hz
        "presence": round(m.bands_pct["Presence"], 1),  # % in 2-5 kHz
        "sibilance": round(m.bands_pct["Sibilance"], 1),  # % in 5-10 kHz
        "air": round(m.bands_pct["Air"], 1),  # % above 10 kHz
    }


def _clean(curve: np.ndarray) -> list:
    """A curve as a JSON-friendly list (unknown bands -> None)."""
    return [None if not np.isfinite(v) else round(float(v), 2) for v in curve]  # None instead of NaN


def describe(result: MixResult) -> dict:
    """A JSON-friendly report of a mix: numbers, curves and steps for the website (and later the Critic)."""
    sr = result.sr  # sample rate
    raw, out = result.main_raw, result.main_processed  # the main lead before and after
    report = {
        "main": result.main,  # main lead's name
        "tracks": result.tracks,  # roles
        "info": {k: (round(v, 2) if isinstance(v, float) else v) for k, v in result.info.items()},  # bpm, balance...
        "metrics": {  # main lead before vs. after
            "before": _metrics_dict(measure(raw, sr), loudness_range_lu(raw, sr)),
            "after": _metrics_dict(measure(out, sr), loudness_range_lu(out, sr)),
        },
        "curves": {  # tonal balance of the main lead before vs. after
            "freqs": THIRD_OCTAVES.tolist(),
            "before": _clean(tonal_curve(raw, sr)),
            "after": _clean(tonal_curve(out, sr)),
        },
        "mix_lufs": round(loudness_lufs(result.after, sr), 1),  # how loud the final mix is
        "duration": round(result.after.shape[1] / sr, 2),  # seconds
        "steps": result.steps,  # the full explanation
    }
    return report  # plain dict, ready for json.dumps
