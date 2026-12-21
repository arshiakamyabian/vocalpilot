# Progress report 1 (PDF 1): outline

Working outline for Arshia. The PDF itself is read by Dr. Parlak and the graduation-project committee.
Aim: 6–10 pages. Show that the foundations work and that the plan is realistic. Every number below comes
from the code; regenerate the figures with:
`uv run python -m vocalpilot.figures samples/vocall.wav samples/vocall_mixed.wav docs/figures`

## 1. Introduction (½ page)
- The problem: home recordings sound raw; mixing a vocal needs skill, paid plugins and time.
- The goal: VocalPilot, one button. A raw vocal in, a clean and upfront vocal out, adapted to each voice
  and to the beat, with every change explained in plain language.
- Focus: rap / trap / hip-hop, English and Farsi.

## 2. Background (1 page)
- What a vocal chain does (high-pass, EQ, compression, de-essing, saturation, loudness), in one table.
- Loudness standards: LUFS (ITU-R BS.1770), true peak, Loudness Range (EBU Tech 3342).
- Related work in 4–5 lines each: knowledge-based automatic mixing (De Man, Reiss & Stables 2017);
  differentiable effects and style transfer (Steinmetz, Bryan & Reiss 2022); reference-based mixing
  (Diff-MST, Vanka et al. 2024); training on processed data (FxNorm-automix, Martínez-Ramírez et al. 2022).
  Sources: `docs/research/glue_and_reference_research.md`, `docs/research/vocal_chain_research.md`.

## 3. What was built this semester (2–3 pages, the core)
1. **Measurement module** (`analyze.py`, `meters.py`): loudness, true peak, LRA, crest factor,
   spectral centroid, band energies, a 1/3-octave tonal-balance curve; checked against the standard meter (±0.03 dB).
2. **Rule-based vocal chain** (`preset_chain.py`, `mixing_rules.py`): the baseline the AI model must beat.
   Researched order and values (Sound On Sound *Inside Track*, engineering guides) plus my own decisions:
   gain staging → HPF → corrective EQ → conditional de-esser → compressor that sets its own threshold
   for ~6 dB gain reduction → de-esser → tone EQ → saturation → loudness + limiter.
3. **Beat-aware mixing** (`beat.py`, `glue.py`): measure the beat, adapt the vocal chain, glue the vocal in
   (ducked reverb + tempo-synced delay, a pocket carved in the beat), set the vocal level over the beat.
   Mention the mono/stereo level bug found by listening and measuring: a good example of why the
   measurements matter.
4. **Reference analysis** (`reference.py`, `match.py`): Demucs splits reference songs; the median of their
   measurements becomes the target sound; a gentle matching EQ moves the vocal toward it.
   Validation: on a mix built with the vocal +0.5 LU over the beat, the tool measured +0.5 LU.
5. **Tests:** 34 automated tests (`uv run pytest`).

## 4. First results (1–2 pages)
- Figure 1: `docs/figures/tonal_balance.png`. Raw vs. VocalPilot tonal balance: presence +3 dB around
  2–4 kHz, air up, mud reduced ~2 dB. Honest finding: the raw vocal is ~10–13 dB heavy at 250–400 Hz and
  the fixed chain only removes ~2 dB, which motivates a model that adapts to each voice.
- Figure 2: `docs/figures/loudness_over_time.png`. Level +5.5 LU and steadier (LRA 7.5 → 6.0 LU).
- Figure 3: `docs/figures/waveforms.png`. Before/after on the same scale.
- Table: `docs/figures/metrics_table.md`.
- Optional: a short before/after audio demo (QR code or link) for the committee.

## 5. Plan for next semester (1 page)
- Summary of `docs/PLAN.md`: Ear (pretrained CLAP, then MERT for comparison) → Brain (predicts the effect
  settings) → Hands (differentiable chain) → Critic (measures and corrects); self-supervised training on
  degraded well-mixed vocals.
- Data: MUSDB18-HQ, MedleyDB (access requested), Mixing Secrets; a locked test set of my own vocals,
  including Farsi.
- Compute: Kaggle now, TRUBA (via Dr. Parlak) for the main training.
- Experiments E1–E9; the listening test randomises presentation order.

## 6. Risks (½ page)
- Data style mismatch (open datasets are mostly pop/rock), little compute, separation artifacts in references.
  Fallbacks from PLAN section 8.

## Before submitting
- [ ] Ask the department for the PDF template and page limit.
- [ ] Update `VocalPilot_GenAI_Declaration.docx`: Claude wrote the non-AI code and helped with research and this outline.
- [ ] Check the author order of the 2023 lead-vocal paper (JASA Express Letters 3(4) 043201) before citing it.
- [ ] Listen to every audio example you show.
