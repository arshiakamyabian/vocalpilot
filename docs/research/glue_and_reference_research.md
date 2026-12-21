# Research: putting the vocal *inside* the beat, and learning from reference songs

Written 2026-12-13 after Arshia's feedback on the first beat mix: "the vocal didn't go inside the beat".
Companion to `vocal_chain_research.md`. Every design decision below points to the code that implements it.

## 1. How loud should the vocal sit over the beat?

| Finding | Source | What we did |
|---|---|---|
| In popular music the lead vocal sits on average **about +1 dB** over the accompaniment since the mid-1970s; earlier it was about +5 dB. Measured on 700+ songs (Billboard Hot 100 + Grammy nominees, 1946–2020) using source separation. | Gerdes & Siedenburg (2023), *Lead-vocal level in recordings of popular music 1946–2020*, JASA Express Letters 3(4) 043201; University of Oldenburg press release "Singing has become quieter" (2023) | Default vocal-over-beat level with glue = **+1.0 LU** (`GlueRules.vocal_over_beat_lu`) |
| By genre: **country loudest, then rap, then pop**; rock about 0 dB; metal below the instruments. | same | Rap vocals may sit higher than +1; the reference profile decides (`MatchRules.gap_min_lu`..`gap_max_lu` = −1..+4 LU) |
| Listeners generally prefer louder vocals than the original mix, and accept roughly **±3 dB** around their preferred balance; the preference depends on context and presentation order. | Knoll & Siedenburg (2022), *The Optimal Mix? Presentation Order Affects Preference Ratings of Vocal Amplitude Levels in Popular Music*, Music & Science; DAGA 2023 proceedings summary | Sanity range around the reference value; the listening test (E7) must randomise presentation order |

**Bug found by this research:** our first beat mixes measured the mono vocal as mono, but it plays from both speakers (+3 dB). The "+1.5 LU" vocal was really about +4.5 LU on top, well outside the typical +1 dB, which explains the "pasted on top" sound. Fixed in `beat.py` (measure after converting to stereo).

## 2. How engineers glue a rap vocal into a beat

| Practice | Sources | Implementation |
|---|---|---|
| Rap vocals are traditionally fairly **dry**; space comes from a **short, tempo-synced delay** tucked under the vocal (1/16–1/8 note) and a **short reverb** (< ~500 ms). | Reverb.com "How to Mix Rap Vocals"; Produce Like A Pro "Mixing rap vocals"; iZotope "8 Tips for Mixing Rap and Hip-Hop"; Sage Audio "How to Mix Rap Vocals" | `glue.add_space`: Freeverb room 0.35, −14 dB send; delay 1/8 note at the detected BPM, −18 dB, 25 % feedback |
| **Pre-delay**: the reverb starts just after the consonant, so words stay clear. | Reverb.com "Radio-ready reverb and delay on vocals"; MusicRadar "Add reverb to vocals without losing punch" | `GlueRules.reverb_predelay_ms = 30` |
| **Filter the returns** (no lows to fight the 808, no hiss/sibilance in the tail). | common practice in all guides above | Returns filtered 300 Hz–7 kHz |
| **Duck the effects with the dry vocal** (sidechain compressor on the reverb return): space drops while words are sung and blooms in the gaps. Ethan Stevens (Metro Boomin's engineer) ducks the reverb with the dry vocal. | Sound On Sound *Inside Track* (see `vocal_chain_research.md`); Reverb.com rap-mixing guide | `glue.add_space` ducks both returns by up to 8 dB from `vocal_activity` |
| **Duck the beat under the vocal** (sidechain on the instrumental), or carve its presence range. | Reverb.com rap-mixing guide | `glue.carve_beat`: up to −3 dB at 1.5–5 kHz, only while the vocal is active (zero-phase band split) |
| Tempo-synced effects must follow the song's BPM. | Reverb.com; SoundOracle trap reverb guide | `glue.detect_bpm`: onset-strength autocorrelation, 70–180 BPM |

Open: delay "throws" on chosen words (an engineer's artistic choice; later an add-on or the LLM agent), doubles/width (Width add-on).

## 3. Learning the target sound from reference songs

| Idea | Source | Implementation |
|---|---|---|
| Measuring vocal level in finished stereo songs requires **source separation**; the LAR study did exactly this. | Gerdes & Siedenburg (2023) | `reference.separate`: Demucs v4 `htdemucs`; beat = song − vocal |
| **Reference matching** (Matchering 2): average magnitude spectrum of the loud parts of target and reference (4096-point FFT), ratio smoothed on a log-frequency axis (LOWESS), turned into a **linear-phase FIR**, then RMS matched on the loudest pieces. No limit on boosts/cuts. Licensed **GPL v3**, so we do not copy its code. | github.com/sergree/matchering (source read 2026-12-13) | `match.py`, written from scratch: 1/3-octave tonal curve on active frames only, ~1-octave smoothing, **±4 dB limit, 70 % strength** (separated stems are imperfect), `scipy.signal.firwin2` linear-phase FIR (4097 taps), delay-compensated, loudness restored |
| **Tonal-balance targets** built from many professional tracks (iZotope Tonal Balance Control: genre curves incl. Hip-Hop; custom targets from a folder of tracks). Method not published. | iZotope TBC 2/3 documentation | `meters.tonal_curve` + `reference.median_curves`: our own "custom target" from Arshia's reference folder |
| **Loudness Range (LRA)**: spread (10th–95th percentile) of gated 3 s short-term loudness; the standard macro-dynamics meter. | EBU Tech 3342; EBU Tech 3341 | `meters.loudness_range_lu` (abs. gate −70 LUFS, rel. gate −20 LU); K-weighting checked against pyloudnorm (±0.03 dB) |

## 4. Related automatic-mixing research (for the thesis literature chapter)

- **De Man, Reiss & Stables (2017)**, *Ten Years of Automatic Mixing*, 3rd Workshop on Intelligent Music Production: survey; knowledge-based (rule) systems, then machine learning. Our preset chain is the knowledge-based baseline.
- **De Man, Stables & Reiss (2019)**, *Intelligent Music Production* (Routledge): textbook.
- **Martínez-Ramírez et al. (2022)**, *Automatic music mixing with deep learning and out-of-domain data* (FxNorm-automix), ISMIR, arXiv:2208.11428: trains mixers on **wet** stems after normalising their effects (loudness, EQ, compression, reverb features). Directly relevant to our Phase 3 data plan (MUSDB18/MedleyDB vocals are already processed).
- **Vanka, Steinmetz, Rolland, Reiss & Fazekas (2024)**, *Diff-MST: Differentiable Mixing Style Transfer*, ISMIR, arXiv:2407.08889: a transformer predicts differentiable-console parameters (gain, pan, 4-band EQ, compressor, master bus) to match a **reference song**: the learned version of what `match.py` does by rule. Strong comparison point for E9.
- **Steinmetz, Bryan & Reiss (2022)**, style transfer of audio effects with differentiable signal processing (DeepAFx-ST): already in the plan; the closest design to VocalPilot's Ear → Brain → Hands.

## 5. What this changes in the plan

- The Critic agent's "target sound" numbers (PLAN 1b) now have a **source**: `profile.json` from Arshia's references (median over 5–10 songs), instead of hand-picked numbers.
- The thesis can report the **baseline with and without reference matching** as two rule-based baselines.
- The listening test (E7) must randomise presentation order (primacy effect found by Knoll & Siedenburg 2022).

## Sources

- University of Oldenburg (2023), "Singing has become quieter": https://uol.de/en/news/article/singing-has-become-quieter
- Gerdes & Siedenburg (2023), JASA Express Letters 3(4) 043201 (authors from the Oldenburg press release; check the author order on the paper before citing): https://pubs.aip.org/asa/jel/article/3/4/043201/2885300/Lead-vocal-level-in-recordings-of-popular-music
- Phys.org summary: https://phys.org/news/2023-04-analysis-popular-music-vocal-tracks.html
- Knoll & Siedenburg (2022), Music & Science: https://journals.sagepub.com/doi/full/10.1177/20592043221142712
- DAGA 2023, acceptable imbalance of sound-object levels: https://pub.dega-akustik.de/DAGA_2023/data/articles/000322.pdf
- Reverb.com, How to Mix Rap Vocals: https://reverb.com/news/how-to-mix-rap-vocals-basic-techniques-and-effects
- Reverb.com, Radio-ready reverb and delay on vocals: https://reverb.com/news/how-to-use-reverb-and-delay-tastefully-on-vocals
- Produce Like A Pro, Mixing rap vocals: https://producelikeapro.com/blog/mixing-rap-vocals/
- iZotope, 8 Tips for Mixing Rap and Hip-Hop: https://www.izotope.com/en/learn/a-guide-to-mixing-hip-hop.html
- Sage Audio, How to Mix Rap Vocals: https://www.sageaudio.com/articles/how-to-mix-rap-vocals
- MusicRadar, Add reverb to vocals without losing punch: https://musicradar.com/how-to/add-reverb-to-vocals-without-losing-punch
- SoundOracle, Create the perfect trap reverb: https://soundoracle.net/blogs/soundoracle-net-blog/create-the-perfect-trap-reverb-1
- Matchering 2 (GPL v3): https://github.com/sergree/matchering
- iZotope Tonal Balance Control target curves: https://www.izotope.com/en/products/tonal-balance-control-2/features/tonal-balance-curves
- EBU Tech 3342 (Loudness Range): https://tech.ebu.ch/docs/tech/tech3342.pdf
- De Man, Reiss & Stables (2017): https://www.open-access.bcu.ac.uk/4968/1/WIMP2017_DeManEtAl.pdf
- Martínez-Ramírez et al. (2022), FxNorm-automix: https://arxiv.org/abs/2208.11428 , code https://github.com/sony/FxNorm-automix
- Vanka et al. (2024), Diff-MST: https://arxiv.org/abs/2407.08889
