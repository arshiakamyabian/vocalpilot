# Research: professional rap / trap vocal chain

*2026-12-11. Collected by Claude for Arshia to review by ear. This becomes the source for `mixing_rules.py` (the preset baseline) and for the ranges the VocalPilot model is allowed to use.*

**How to read this:** section 1 is what a top engineer actually did (strongest source). Section 2 is what common guides agree on (weaker sources, starting points only). Section 3 is the proposed VocalPilot chain built from both. **Arshia: listen, then change anything in section 3.**

---

## 1. Metro Boomin's engineer: Ethan Stevens (*Heroes & Villains*)

Source: Paul Tingen, "Inside Track: Metro Boomin *Heroes & Villains*", Sound On Sound, April 2023. Stevens has been Metro Boomin's engineer and mixer since about 2016–2017.

### 21 Savage lead vocal (on its own aux; Stevens calls this "the most important" treatment)
| # | Plugin | Job |
|---|---|---|
| 1 | UAD 1176 (Spark) | Fast compressor. "Most of my gain" comes from here. |
| 2 | FabFilter Pro-Q 3 | Low-end roll-off "to get out some mud" |
| 3 | FabFilter Pro-MB | Multiband compression to balance lows and highs; dips "only when needed" |
| 4 | FabFilter Pro-Q 3 (2nd) | Removes more midrange (Savage's voice is mid-heavy) |
| 5 | FabFilter Pro-DS | De-esser ("favourite") |
| 6 | Oeksound Soothe 2 | More de-essing / resonance control; both "very transparent" |
| 7 | DMG Audio Limitless | Limiter to bring the level up so the vocal can "compete with the track" |
| Sends | Lexicon 224, LiquidSonics Seventh Heaven, Eventide Blackhole (reverbs); Waves H-Delay, Soundtoys EchoBoy (delays); Waves Doubler | Space, echo, width |

### The Weeknd vocal
Waves Maserati GRP → McDSP MC404 (multiband, "balance within the vocal") → Wavesfactory Spectre (adds body: lows and mids) → Eiosis Air EQ (air on top) → Soothe 2 (de-essing).
The reverb return is filtered to the mids, gets grit from FabFilter Saturn 2, and is **ducked by the dry vocal**: quiet while he sings, ringing out in the gaps.

### Stevens' philosophy (important for us)
- **The beat comes first:** "Metro simply wants to get the beat knocking and hitting right, and then we fit the vocals with that." → this supports our "depends on the beat" idea.
- **"I'm not really into compression for rap and hip-hop."** In practice he uses *one* fast compressor plus multiband *balance* plus a *limiter* for level, rather than heavy, slow, squashing compression.
- **Two de-essers** (Pro-DS + Soothe 2): sibilance and harshness control is taken very seriously in this sound.
- Lead vocal processing stays in the box. Phrases are nudged so they sit "in the pocket" (timing, not our scope).

---

## 2. What common rap / trap mixing guides agree on (starting points only)

Sources are tutorial and plugin-company blogs (Reverb, MusicRadar, Soundfly, Rysup, Antares, Audiofanzine/Matthew Weiss, Sound On Sound general compression articles). They partly disagree; numbers are starting points.

| Stage | Common advice |
|---|---|
| **Order** | Corrective EQ → compression → de-essing → tone (additive) EQ → saturation; time effects on sends |
| **High-pass** | 80–100 Hz for hip-hop. 100–130 Hz more aggressive for trap. Higher for female voices (120–150 Hz). |
| **Compression** | Trap is more controlled than pop. Some guides say 6–10 dB of gain reduction and 4:1–8:1. Fast attack (about 1–3 ms) for control, **fast release so the compressor recovers before the next word**. Alternative: two compressors in series, each doing a few dB. |
| **De-essing** | Sibilance mostly ~5–9 kHz (harshness 2.5–5 kHz). Dynamic EQ is often preferred. **Over-de-essing makes the voice lisp.** Some put a light de-esser before compression and a second one after. |
| **Saturation** | Optional; after EQ. Adds density and presence without more level. |

---

## 3. Proposed VocalPilot chain (v2): for Arshia to review

This joins Stevens' approach and the common advice, translated into **our** chain (which must stay differentiable for training). Compared with the current chain, the EQ is **split into two places**: cut before the compressor, boost after the de-esser, as both sources do.

| # | Stage | Job | Starting point (trap default) | Allowed range for the model |
|---|---|---|---|---|
| 1 | **High-pass** | Clean low end, room for the 808 | 100 Hz (male), 130 Hz (female) | 60–180 Hz |
| 2 | **Corrective EQ** (2 bells) | Mud cut + boxy/nasal cut | −3 dB @ 300 Hz, −2 dB @ 800 Hz, Q 1.5 | each: 150–1200 Hz, −9…+1 dB |
| 3 | **Compressor** (fast, 1176-style) | Steady level, "upfront" | 4:1, attack 2 ms, release 60 ms, about 5–8 dB gain reduction | ratio 2–10, attack 0.5–20 ms, release 30–300 ms |
| 4 | **De-esser** (split-band) | S's and harshness | 6.5 kHz, about 4–6 dB on S's | 4–10 kHz, 0–10 dB |
| 5 | **Tone EQ** (presence bell + air shelf) | Clear, bright, airy | +2 dB @ 3.5 kHz; +3 dB shelf @ 10 kHz | presence 2–6 kHz ±6 dB; air 8–14 kHz 0…+8 dB |
| 6 | **Saturation** | Density, presence without more level | light (drive about 3 dB, mix 30%) | drive 0–12 dB |
| 7 | **Limiter / gain** | Level to "compete with the track", no clipping | vocal sits about 0 to +3 LU above the beat; true peak ≤ −1 dBTP | gain −12…+24 dB |
| Later | **Multiband balance** (like Pro-MB / MC404) | "Dips only when needed" | **stretch:** a dynamic low-mid band | — |
| Add-ons | Reverb (ducked by the dry vocal), delay, doubler | Space, Echo, Width | real plugins, user sliders | — |

**Arshia's decisions (2026-12-11):**
- **No copying one artist's chain.** The 21 Savage chain is a reference for the *kind* of processing, not a preset. VocalPilot **measures the vocal and the beat** and decides the settings from that.
- Split EQ (cut first, boost later): **yes**.
- Compression: about **6 dB** of gain reduction as the default.
- Second de-esser before the compressor: **only when the S's are strong** (switched on by the sibilance measurement), otherwise off.
- High-pass: **100 Hz** default for male voices. Later: a user control for a more aggressive setting.
- Plugins: **no paid plugins**; our own chain plus free plugins for add-ons.

**Original questions:**
1. Does the split EQ (cut first, boost later) match how you work?
2. Stevens uses light compression and lots of control elsewhere; the guides say heavier. Which sounds right on *your* vocals: about 4–5 dB or about 8 dB of gain reduction?
3. Add a second, light de-esser before the compressor (like the two-de-esser approach)?
4. Start the high-pass at 100 Hz for male voices, or more aggressive?

---

## Sources
- Sound On Sound, Inside Track: Metro Boomin *Heroes & Villains*: https://www.soundonsound.com/techniques/inside-track-metro-boomin-heroes-villains
- XXL, Ethan Stevens interview: https://www.xxlmag.com/engineer-ethan-stevens-future-gunna-interview/
- Reverb, How to Mix Rap Vocals: https://reverb.com/news/how-to-mix-rap-vocals-basic-techniques-and-effects
- MusicRadar, Mix vocals in hip-hop production: https://musicradar.com/how-to/mix-vocals-in-hip-hop-production
- Soundfly Flypaper, Basic vocal processing in hip-hop: https://flypaper.soundfly.com/produce/basic-vocal-processing-in-hip-hop-production/
- Rysup Audio, How to mix trap vocals: https://rysupaudio.com/blogs/news/how-to-mix-trap-vocals
- Antares, Vocals in dense hip-hop/trap beats: https://www.antarestech.com/blog/how-to-make-your-vocals-sit-in-dense-hip-hop-trap-beats
- Audiofanzine (Matthew Weiss), Mixing rap vocals: compression: https://en.audiofanzine.com/recording-mixing/editorial/articles/mixing-rap-vocals-part-3-compression.html
- Sound On Sound, Q: How should I set my compressor for vocals: https://www.soundonsound.com/sound-advice/q-how-should-set-my-compressor-recording-vocals
