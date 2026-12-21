"""Glue the vocal INTO the beat, instead of pasting it on top.

Arshia's feedback (2026-12-13): "the vocal didn't go inside the beat".
A dry vocal over a beat sounds like two separate recordings. Engineers glue them with:
  1. SPACE   - a short reverb + a delay timed to the beat, so the vocal lives in the same "room" and groove.
  2. DUCKING - that space gets quieter while the vocal sings and fills the gaps between phrases,
               so the words stay clear (like a sidechain on the reverb return).
  3. CARVING - the beat gets a small dip in 1.5-5 kHz only while the vocal sings,
               so the vocal sits in a pocket instead of fighting the synths and hats.
All numbers live in mixing_rules.GlueRules (TUNE BY EAR).
"""

import numpy as np  # array math
from pedalboard import Delay, HighpassFilter, LowpassFilter, Pedalboard, Reverb  # plugin-like effects
from scipy.ndimage import uniform_filter1d  # sliding average, used to smooth level curves
from scipy.signal import butter, sosfiltfilt  # zero-phase filters for the carving

from .analyze import loudness_lufs  # loudness meter, to set the send levels precisely
from .audio_io import to_mono  # fold stereo to mono for measuring
from .mixing_rules import GLUE_RULES, GlueRules  # all the numbers


def detect_bpm(beat: np.ndarray, sr: int, rules: GlueRules = GLUE_RULES) -> float:
    """Guess the beat's tempo from how often its hits repeat (no extra library needed)."""
    mono = to_mono(beat)[0].astype(np.float64)  # one channel is enough to hear the rhythm
    hop = 512  # look at the level every 512 samples (~12 ms at 44.1 kHz)
    n_frames = len(mono) // hop  # how many level readings fit in the file
    if n_frames < 8:  # far too short to find a rhythm
        return 120.0  # a neutral fallback tempo
    frames = mono[: n_frames * hop].reshape(n_frames, hop)  # cut the audio into short frames
    level = np.log10(np.mean(frames**2, axis=1) + 1e-10)  # loudness of each frame (log, like our ears)
    onset = np.maximum(np.diff(level), 0.0)  # only the jumps UP in level = drum hits and note starts
    onset -= onset.mean()  # centre the curve so the repetition stands out
    ac = np.correlate(onset, onset, mode="full")[len(onset) - 1 :]  # how similar the curve is to itself, shifted
    fps = sr / hop  # level readings per second
    lag_min = int(fps * 60 / rules.bpm_max)  # shortest gap between beats we accept
    lag_max = min(int(fps * 60 / rules.bpm_min), len(ac) - 1)  # longest gap between beats we accept
    if lag_max <= lag_min:  # the file is too short for this tempo range
        return 120.0  # fallback
    best_lag = lag_min + int(np.argmax(ac[lag_min : lag_max + 1]))  # the gap that repeats the most = one beat
    return float(60 * fps / best_lag)  # gap in frames -> beats per minute


def vocal_activity(vocal: np.ndarray, sr: int, smooth_ms: float = 120.0) -> np.ndarray:
    """A 0..1 curve: 1 while the vocal sings loudly, 0 in the gaps. Drives the ducking and carving."""
    mono = np.abs(to_mono(vocal)[0].astype(np.float64))  # size of the vocal wave at every sample
    w = max(1, int(sr * smooth_ms / 1000))  # smoothing window in samples
    env = uniform_filter1d(mono, size=w)  # smooth level curve (no fast wiggles = no clicks)
    active = env[env > 1e-6]  # only the parts where something is sounding
    if active.size == 0:  # a silent vocal
        return np.zeros_like(env, dtype=np.float32)  # nothing to duck for
    loud = np.percentile(active, 95)  # what "singing loudly" means for THIS vocal
    return np.clip(env / (loud + 1e-12), 0.0, 1.0).astype(np.float32)  # 0 = gap, 1 = loud words


def set_level(wet: np.ndarray, dry: np.ndarray, sr: int, offset_db: float) -> np.ndarray:
    """Scale an effect return so it sits exactly offset_db below the dry vocal's loudness."""
    wet_lufs, dry_lufs = loudness_lufs(wet, sr), loudness_lufs(dry, sr)  # measure both
    if not (np.isfinite(wet_lufs) and np.isfinite(dry_lufs)):  # one of them is silent
        return wet * 0.0  # no send at all, rather than a random level
    return wet * 10 ** ((dry_lufs + offset_db - wet_lufs) / 20)  # move the return fader to the target


def add_space(
    vocal: np.ndarray, sr: int, bpm: float, rules: GlueRules = GLUE_RULES
) -> tuple[np.ndarray, list[str]]:
    """Add a ducked reverb + tempo-synced delay around the vocal. Returns (vocal with space, steps)."""
    dry = vocal if vocal.shape[0] == 2 else np.repeat(vocal[:1], 2, axis=0)  # stereo, so the space can be wide
    dry = dry.astype(np.float32)  # pedalboard wants 32-bit floats
    filters = Pedalboard([HighpassFilter(rules.return_hpf_hz), LowpassFilter(rules.return_lpf_hz)])  # return EQ

    reverb = Pedalboard(  # reverb on a send: 100% wet, the dry vocal stays separate
        [Reverb(room_size=rules.reverb_room_size, damping=rules.reverb_damping, wet_level=1.0, dry_level=0.0, width=rules.reverb_width)]
    )
    pre = int(sr * rules.reverb_predelay_ms / 1000)  # pre-delay in samples
    feed = np.pad(dry, ((0, 0), (pre, 0)))[:, : dry.shape[1]]  # the reverb hears the vocal a little later
    rev = filters(reverb(feed, sr), sr)  # reverb, then cut its lows and highs
    rev = set_level(rev, dry, sr, rules.reverb_send_db)  # set the send level against the dry vocal

    delay_s = 60.0 / bpm * rules.delay_note  # echo length in seconds, locked to the beat's tempo
    delay = Pedalboard([Delay(delay_seconds=delay_s, feedback=rules.delay_feedback, mix=1.0)])  # wet-only delay
    dly = filters(delay(dry, sr), sr)  # echoes, then cut their lows and highs
    dly = set_level(dly, dry, sr, rules.delay_send_db)  # set the send level against the dry vocal

    duck = 10 ** (-rules.send_duck_db * vocal_activity(dry, sr) / 20)  # quieter space while the vocal sings
    out = dry + (rev + dly) * duck[np.newaxis, :]  # dry vocal + ducked space
    steps = [
        f"Space: short reverb ({rules.reverb_send_db:.0f} dB, {rules.reverb_predelay_ms:.0f} ms pre-delay) + delay of {delay_s * 1000:.0f} ms "
        f"({rules.delay_note:g} beat at {bpm:.0f} BPM, {rules.delay_send_db:.0f} dB), both filtered "
        f"{rules.return_hpf_hz:.0f} Hz-{rules.return_lpf_hz / 1000:.0f} kHz, so the vocal lives in the beat's room and groove.",
        f"Ducking: the reverb and delay drop up to {rules.send_duck_db:.0f} dB while you sing and come back in the gaps, "
        "so the words stay clear.",
    ]
    return out.astype(np.float32), steps  # vocal with space, and the explanation


def carve_beat(
    beat: np.ndarray, vocal: np.ndarray, sr: int, rules: GlueRules = GLUE_RULES
) -> tuple[np.ndarray, str]:
    """Dip the beat's 1.5-5 kHz only while the vocal sings: a pocket for the words."""
    nyq = sr / 2  # highest frequency this sample rate can hold
    high = min(rules.carve_high_hz, nyq * 0.95)  # keep the filter edge legal at low sample rates
    sos = butter(2, [rules.carve_low_hz / nyq, high / nyq], btype="bandpass", output="sos")  # the pocket's band
    band = sosfiltfilt(sos, beat, axis=1)  # the beat's 1.5-5 kHz part (zero-phase, so subtracting is clean)
    depth = 1 - 10 ** (-rules.carve_db * vocal_activity(vocal, sr) / 20)  # 0 in gaps, up to carve_db while singing
    out = beat - band * depth[np.newaxis, :]  # remove that much of the band from the beat
    step = (
        f"Carving: the beat dips up to {rules.carve_db:.0f} dB in "
        f"{rules.carve_low_hz / 1000:.1f}-{rules.carve_high_hz / 1000:.0f} kHz only while you sing, "
        "so the vocal sits in a pocket instead of on top."
    )
    return out.astype(np.float32), step  # carved beat and the explanation
