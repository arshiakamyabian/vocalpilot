"""Arshia's mixing rules: every number the preset baseline uses lives here.

Version 2 (2026-12-11), built from:
  - the research in docs/research/vocal_chain_research.md
    (Ethan Stevens / Metro Boomin chain + common trap mixing guides), and
  - Arshia's decisions: split EQ (cut first, boost later), about 6 dB of compression,
    a second de-esser ONLY when the S's are strong, high-pass at 100 Hz for male voices.

Values marked "TUNE BY EAR" are researched starting points: Arshia listens on real
vocals and changes them. No other file needs changing when you change a number here.

Chain order (the audio flows top to bottom):
    gain staging -> high-pass -> corrective EQ (cuts) -> [pre de-esser, only if S's are strong]
    -> compressor (aims at ~6 dB gain reduction) -> de-esser -> tone EQ (boosts)
    -> saturation -> final gain + safety limiter
"""

from dataclasses import dataclass  # dataclass = a simple box of named settings


@dataclass(frozen=True)  # frozen: settings can't be changed by accident while the code runs
class VocalRules:
    """One vocal chain, in the order the audio flows through it."""

    # --- 0. Gain staging: bring every vocal to the same level BEFORE the chain ---
    # Like setting your input gain in the DAW: the compressor and de-esser then react the same
    # way to a quiet bedroom recording and a hot studio recording.
    stage_lufs: float = -18.0  # loudness every vocal is brought to first (a common "gain staging" level)

    # --- 1. High-pass filter: clean low end, room for the 808 ---
    hpf_hz: float = 100.0  # Arshia's decision: 100 Hz for male voices (more aggressive option later)

    # --- 2. Corrective EQ (CUTS, before the compressor so it doesn't react to mud) ---
    mud_hz: float = 300.0  # TUNE BY EAR: centre of the "muddy / boxy" area
    mud_gain_db: float = -3.0  # TUNE BY EAR: negative = cut
    mud_q: float = 1.5  # TUNE BY EAR: width of the cut (higher Q = narrower)
    nasal_hz: float = 800.0  # TUNE BY EAR: centre of the "nasal / honky" area
    nasal_gain_db: float = -2.0  # TUNE BY EAR: small cut
    nasal_q: float = 1.5  # TUNE BY EAR: fairly narrow

    # --- 3. Pre de-esser: a LIGHT de-esser before the compressor, ONLY for very sibilant vocals ---
    # Arshia's decision: use two de-essers only when the S's are strong.
    pre_deess_trigger_pct: float = 12.0  # switch on if more than this % of the raw vocal's energy is in 5-10 kHz
    pre_deess_hz: float = 6500.0  # where the "s" band starts
    pre_deess_threshold_db: float = -26.0  # only the loudest S's (a higher threshold than the main de-esser)
    pre_deess_ratio: float = 3.0  # gentle
    pre_deess_max_reduction_db: float = 4.0  # never more than 4 dB: the main de-esser does the rest

    # --- 4. Compressor: fast, 1176-style; steady level, "upfront" ---
    comp_target_gr_db: float = 6.0  # Arshia's decision: aim for about 6 dB of gain reduction on the loud words
    comp_ratio: float = 4.0  # TUNE BY EAR: 4:1 = every 4 dB over the threshold becomes 1 dB
    comp_attack_ms: float = 2.0  # fast attack: catches words quickly (research: 1-3 ms)
    comp_release_ms: float = 60.0  # fast release: recovers before the next word (rap is quick)
    comp_threshold_start_db: float = -24.0  # first guess; the code then moves it until ~6 dB GR is reached

    # --- 5. De-esser (main): tames harsh "s", "sh", "t" sounds after compression ---
    deess_hz: float = 6500.0  # TUNE BY EAR: sibilance usually lives around 5-10 kHz
    deess_threshold_db: float = -30.0  # sibilance louder than this is reduced
    deess_ratio: float = 4.0  # how hard it reduces
    deess_max_reduction_db: float = 8.0  # never cut sibilance more than this (too much = lisping)

    # --- 6. Tone EQ (BOOSTS, after the de-esser so the boosts don't bring the harshness back) ---
    presence_hz: float = 3500.0  # TUNE BY EAR: where words become clear and upfront
    presence_gain_db: float = 2.0  # TUNE BY EAR: positive = boost
    presence_q: float = 0.9  # broad, gentle boost
    air_hz: float = 10000.0  # TUNE BY EAR: high shelf for "air" and openness
    air_gain_db: float = 3.0  # TUNE BY EAR: bright and airy is the confirmed trap default

    # --- 7. Saturation: density and presence without more level ---
    sat_drive_db: float = 3.0  # TUNE BY EAR: how hard we push into the soft clipper
    sat_mix: float = 0.3  # TUNE BY EAR: 0 = clean only, 1 = fully saturated (parallel blend)

    # --- 8. Final gain + safety limiter ---
    target_lufs: float = -16.0  # loudness of the finished vocal on its own (before it meets the beat)
    ceiling_dbtp: float = -1.0  # the true peak must stay below this (streaming-safe)


@dataclass(frozen=True)  # rules that change the vocal chain depending on the BEAT
class BeatRules:
    """Arshia's rule: measure the vocal AND the beat, then decide.

    These thresholds say when a beat counts as "heavy 808", "busy in the presence area" or "bright",
    and how much the vocal chain shifts in each case.
    CALIBRATE: run analyze.py on 5-10 real trap beats and set the thresholds between "normal" and "extreme".
    """

    # Heavy 808 / low end -> make the vocal's low end even cleaner so it doesn't fight the bass
    heavy_low_pct: float = 60.0  # CALIBRATE: beat has more than this % of its energy below 120 Hz
    heavy_low_hpf_add_hz: float = 20.0  # raise the vocal high-pass by this much (100 -> 120 Hz)
    heavy_low_mud_extra_db: float = -1.5  # cut a little more mud on the vocal

    # Busy beat in 2-5 kHz (bright synths, hi-hats, melodies) -> words need more presence to cut through
    busy_presence_pct: float = 8.0  # CALIBRATE: beat has more than this % of its energy in 2-5 kHz
    busy_presence_extra_db: float = 1.5  # extra presence boost on the vocal

    # Dark beat (low spectral centroid) -> a little less air on the vocal, so it doesn't sound pasted on
    dark_beat_hz: float = 800.0  # CALIBRATE: beat "centre of gravity" below this = dark beat
    dark_beat_air_change_db: float = -1.0  # slightly less air

    # Level of the vocal against the beat (confirmed default: "clearly on top")
    vocal_over_beat_lu: float = 1.5  # TUNE BY EAR: vocal loudness minus beat loudness, in LU (research: 0 to +3)
    mix_ceiling_dbtp: float = -1.0  # the vocal + beat mix must stay under this true peak


@dataclass(frozen=True)  # settings that glue the vocal INTO the beat instead of pasting it on top
class GlueRules:
    """Arshia (2026-12-13): "the vocal didn't go inside the beat".

    Engineers fix that with three moves, all done here after the vocal chain:
      1. SPACE: a short reverb + a delay timed to the beat's tempo, on sends (wet only).
      2. DUCKING: the reverb/delay get quieter while the vocal sings, louder in the gaps,
         so the words stay clear and the space fills the holes (Ethan Stevens ducks his reverb this way).
      3. CARVING: the beat gets a small dip in 1.5-5 kHz only while the vocal sings,
         so the vocal sits in a pocket instead of on top.
    All values: TUNE BY EAR.
    """

    # Tempo detection range (trap is often 130-160 BPM, or felt half-time at 65-80)
    bpm_min: float = 70.0  # slowest tempo we accept
    bpm_max: float = 180.0  # fastest tempo we accept

    # 1. Reverb send (short and dark, like a plate: adds a room around the voice without washing it out)
    reverb_room_size: float = 0.35  # TUNE BY EAR: 0 = tiny room, 1 = huge hall
    reverb_damping: float = 0.6  # TUNE BY EAR: higher = darker tail (less hiss and sibilance in the reverb)
    reverb_send_db: float = -14.0  # TUNE BY EAR: reverb level compared with the dry vocal
    reverb_predelay_ms: float = 30.0  # TUNE BY EAR: reverb starts a bit after each word, so consonants stay clear
    reverb_width: float = 1.0  # stereo width of the reverb tail (0 = mono, 1 = full); the Width add-on moves it
    # 2. Delay send (timed to the beat, so echoes land on the groove)
    delay_note: float = 0.5  # TUNE BY EAR: echo length in beats (0.5 = 1/8 note, 1.0 = 1/4 note)
    delay_feedback: float = 0.25  # TUNE BY EAR: how many repeats (0 = one echo)
    delay_send_db: float = -18.0  # TUNE BY EAR: delay level compared with the dry vocal
    # Return filters: keep the space out of the 808's lows and away from harsh highs
    return_hpf_hz: float = 300.0  # cut lows from reverb/delay (no muddy space)
    return_lpf_hz: float = 7000.0  # cut highs from reverb/delay (no hissy space)
    # Ducking of the sends while the vocal sings
    send_duck_db: float = 8.0  # TUNE BY EAR: how much quieter the space is under loud words

    # 3. Carving: pocket in the beat for the vocal
    carve_low_hz: float = 1500.0  # bottom of the pocket
    carve_high_hz: float = 5000.0  # top of the pocket (where words are understood)
    carve_db: float = 3.0  # TUNE BY EAR: how deep the pocket is while the vocal sings

    # Vocal vs. beat level once the vocal is glued in (space + carving make it easier to hear)
    # Research: modern pop ~+1 dB lead-vocal-to-accompaniment, rap above pop (Gerdes & Siedenburg 2023);
    # listeners accept ~+-3 dB around the ideal (Knoll & Siedenburg 2022). With a reference profile, the
    # references decide instead (MatchRules).
    vocal_over_beat_lu: float = 1.0  # TUNE BY EAR: a little lower than the "dry" 1.5 LU, so it sits inside


@dataclass(frozen=True)  # settings for matching your vocal to your reference songs
class MatchRules:
    """Reference matching (Arshia, 2026-12-13: "make my mixes near to my references").

    The tone of the vocal is nudged toward the median tonal curve of the reference vocals
    (like Matchering or iZotope Tonal Balance Control, but gentle and only on the vocal),
    and the vocal-over-beat level is taken from the references too.
    """

    strength: float = 0.7  # TUNE BY EAR: 1.0 = match fully, 0.5 = go halfway (safer: references are separated stems)
    max_db: float = 4.0  # TUNE BY EAR: never boost or cut more than this in any region
    smooth_octaves: float = 1.0  # smooth the EQ over ~1 octave: follow the tone, not single notes/harmonics
    low_hz: float = 100.0  # below this the high-pass is in charge, so no matching there
    high_hz: float = 16000.0  # above this the curves get unreliable
    fir_taps: int = 4097  # length of the linear-phase EQ filter (longer = more precise in the lows)
    # Level of the vocal over the beat, taken from the references but kept in a sane range.
    # Research: modern pop music ~+1 dB, rap louder than pop (Gerdes & Siedenburg 2023);
    # listeners accept about +-3 dB around the ideal (Knoll & Siedenburg 2022).
    gap_min_lu: float = -1.0  # never bury the vocal more than this
    gap_max_lu: float = 4.0  # never push it further on top than this


@dataclass(frozen=True)  # settings for mixing a whole vocal session (several vocal tracks) over a beat
class SessionRules:
    """A real song has more than one vocal track: lead sections, doubles, backing vocals and ad-libs.

    Roles are found from the track names and from how much each track sings at the same time as the main lead:
      - name contains back / adlib / bv / harm / choir -> BACKING (lower, panned, more space)
      - the lead-type track that sings the most        -> MAIN LEAD
      - another lead-type track that mostly sings WITH the main lead -> DOUBLE (under the lead)
      - another lead-type track that sings at OTHER times           -> LEAD SECTION (same level as the lead,
        and its tone is matched to the other lead sections, so verse 1 and verse 2 sound like one record)
    All values: TUNE BY EAR.
    """

    back_words: tuple[str, ...] = ("back", "adlib", "ad-lib", "ad lib", "bv", "harm", "choir", "dub")  # backing names
    double_overlap_pct: float = 50.0  # a lead-type track singing with the main lead more than this % = a double
    double_db: float = -6.0  # TUNE BY EAR: doubles sit this far under the lead (thickness, not a second voice)
    back_db: float = -7.0  # TUNE BY EAR: backing vocals / ad-libs this far under the lead
    back_pan: float = 0.45  # TUNE BY EAR: backing tracks alternate left/right by this much (0 = centre, 1 = hard)
    back_hpf_hz: float = 180.0  # thinner low end on backing vocals, so they don't thicken the mud
    back_reverb_extra_db: float = 4.0  # backing vocals get more space, so they sit behind the lead
    section_match_strength: float = 0.7  # TUNE BY EAR: how strongly lead sections are made to sound alike


@dataclass(frozen=True)  # thresholds used to turn measurements into plain-language notes
class AnalysisRules:
    """When does a measurement count as a 'problem'? (Used by analyze.describe)."""

    rumble_pct: float = 8.0  # TUNE BY EAR: more than this % of energy below 120 Hz = rumble
    mud_pct: float = 35.0  # TUNE BY EAR: more than this % in 120-500 Hz = muddy / boxy
    harsh_pct: float = 12.0  # TUNE BY EAR: more than this % in 5-10 kHz = harsh / sibilant
    dull_pct: float = 1.0  # TUNE BY EAR: less than this % above 10 kHz = dull, no air
    dynamic_crest_db: float = 18.0  # crest factor above this = very uneven levels
    flat_crest_db: float = 8.0  # crest factor below this = over-compressed
    quiet_lufs: float = -30.0  # quieter than this = recorded too low
    clip_dbtp: float = -0.1  # true peak above this = probably clipping


VOCAL_RULES = VocalRules()  # the one default vocal chain the baseline uses
BEAT_RULES = BeatRules()  # the one default set of beat-adaptation rules
GLUE_RULES = GlueRules()  # the one default set of "glue the vocal into the beat" settings
MATCH_RULES = MatchRules()  # the one default set of reference-matching settings
SESSION_RULES = SessionRules()  # the one default set of multi-track session settings
ANALYSIS_RULES = AnalysisRules()  # the one default set of thresholds
