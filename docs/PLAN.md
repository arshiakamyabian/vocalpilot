# VocalPilot: Project Plan

*Version 1 (draft for approval), 2026-12-11. Owner: Arshia Kamyabian. Supervisor: Dr. Öğr. Üyesi Cevahir Parlak.*

---

## 1. Goal in one paragraph

VocalPilot is a one-button vocal mixer. You drop in a raw vocal (and optionally a beat), and you get it back clean, clear and upfront. A neural network listens to *this* voice and chooses the settings for a vocal chain (high-pass, EQ, compressor, de-esser, saturation, gain), and every change is explained in plain language.

**Minimum result for the defense (must have):** on a basic raw vocal, VocalPilot reaches the **target sound** defined in section 1b, sits at the right level over the beat, and the professors can *hear* the difference in a before/after demo.

## 1b. Target sound: what "a good vocal mix" means, in measurable terms (DRAFT, to confirm with Arshia)

"Clean and good" is too vague for a computer, so we split it into checks that `analyze.py` can measure. The exact numbers get filled in after Arshia answers the target-sound questions.

**Style focus:** modern **rap / trap / hip-hop** first, in English and Farsi. The exact processing always depends on the vocal *and* the beat (that's the point of the model).
**Reference sound:** Metro Boomin's records and their mix team (English); Atour, Saeed Dehghan, Kagan (Farsi).
**How we get the numbers:** we measure the vocal tone and level of the reference songs (vocals pulled out with a source-separation tool). This is **analysis only, never training data**. Separated vocals have some artifacts, so we only trust the broad picture (tonal balance, loudness, density), not fine details.
**Built (2026-12-13):** `reference.py` splits each reference with Demucs, measures vocal and beat (tonal curve per 1/3 octave, EBU loudness range, vocal-over-beat level, band shares) and saves the median over all references as `profile.json` = the target numbers below. `match.py` nudges a vocal's tone toward that target (gentle matching EQ, max ±4 dB) and `beat.py --reference` takes the vocal-over-beat level from it. Research behind it: `docs/research/glue_and_reference_research.md`.
**Confirmed defaults (2026-12-11):** upfront and dense (steady, no pumping) · bright and airy (harshness and S's controlled) · clearly on top of the beat.
**Possible later (stretch):** user controls for each default (Dense ↔ Natural, Bright ↔ Warm, On top ↔ Blended). Planned the cheap way: each control shifts the **target numbers** that the Critic agent aims for, so no extra training is needed.
**Trap-specific consequence:** heavy 808s and kicks mean the vocal's low end must be very clean, and the vocal must cut through with presence and air instead of with low-mids.

| Quality | What it means | How we measure it | Target (to fill) |
|---|---|---|---|
| **Clean low end** | No rumble, pops or room boom | Energy below ~80–100 Hz vs. the whole vocal | ≤ __ dB |
| **No mud** | Not boxy or muffled | Energy in 200–500 Hz vs. the body (500 Hz–2 kHz) | within __ dB |
| **Clear and present** | Words easy to understand, vocal "in front" | Energy in 2–5 kHz | __ dB above / around the body |
| **Air** | Open, expensive-sounding top | Energy in 10–16 kHz | __ |
| **Not harsh** | No piercing resonances | Narrow peaks in 2–6 kHz above their neighbours | ≤ __ dB |
| **Controlled sibilance** | "S" and "sh" not painful | Short-term peaks in 5–10 kHz vs. average | ≤ __ dB |
| **Steady and upfront** | Every word at a similar level | EBU loudness range (LRA) of the vocal + crest factor | from `profile.json` |
| **Level** | Right loudness, no clipping | Integrated LUFS, true peak | __ LUFS, ≤ −1 dBTP |
| **Over the beat** | Vocal sits on top, not buried or pasted on | Vocal loudness minus beat loudness (vocal measured as it plays: stereo, with its space) | from `profile.json`, kept in −1…+4 LU (research: modern pop ≈ +1 dB, rap above pop; listeners accept ≈ ±3 dB) |
| **Natural** | No pumping, distortion or lisping from over-processing | Listening check + limits on compression/de-ess amount | max __ dB gain reduction |

These checks are used three times: by the **Critic** (fix the mix), in the **evaluation** (objective results), and in the **plain-language explanations**.

**Done early (2026-12-13):** the vocal is glued into the beat (`glue.py`: ducked reverb + tempo-synced delay, a pocket carved in the beat while the vocal sings).
**Stretch goals (only if time is left):** add-ons (Space, Echo, Width, Presence), an LLM agent that turns requests like "more space" into settings, and a Farsi app interface.

---

## 2. System architecture

```
                         ┌───────────────────────────────────────────────┐
   raw vocal ──────────► │  EAR  (pretrained encoder: CLAP, MERT later)  │
   (4 s clips, mono)     │  "what does this voice sound like?"           │
                         └──────────────────────┬────────────────────────┘
                                                │ embedding (a list of numbers
                                                │ that describes the sound)
                         ┌──────────────────────▼────────────────────────┐
   beat (optional) ────► │  BRAIN (small network, built from scratch)    │
   (stretch goal)        │  embedding  →  ~20 effect settings (0..1)     │
                         └──────────────────────┬────────────────────────┘
                                                │ settings
                         ┌──────────────────────▼────────────────────────┐
   raw vocal ──────────► │  HANDS (differentiable vocal chain)           │
                         │  HPF → 4-band EQ → comp → de-ess → sat → gain │
                         └──────────────────────┬────────────────────────┘
                                                │ mixed vocal
                         ┌──────────────────────▼────────────────────────┐
                         │  CRITIC AGENT (measure → adjust → re-measure) │
                         │  checks the target sound (1b); fixes misses   │
                         └──────────────────────┬────────────────────────┘
                                                │
                    vocal over beat (level balance) + plain-language notes
                                                │
                                        Gradio app (one button)
```

**Training, in short:** we take vocals that are already well mixed (the "target"), damage them with random wrong settings, and ask the model to restore them. The error is measured **on the audio itself** (multi-resolution STFT + loudness), and it flows back through the Hands into the Brain. That's why the Hands must be *differentiable*.

```
 good vocal y ──► damage (random wrong EQ/comp/gain/...) ──► x
 x ──► Ear ──► Brain ──► settings ──► Hands(x) ──► ŷ
 loss = how different ŷ sounds from y   →   learn from the error
```

---

## 3. Every AI component: build or fine-tune, and why

| Component | Build from scratch or pretrained? | Why |
|---|---|---|
| **Ear** (CLAP first, MERT as comparison) | **Pretrained, then fine-tuned** (frozen → LoRA / partly unfrozen) | Learning "what a voice sounds like" needs millions of audio clips. We have thousands. A pretrained encoder already knows timbre, brightness and harshness, and we only adapt it. *Like hiring an experienced assistant engineer and teaching them your taste, instead of training someone who has never heard music.* |
| **Brain** (predictor network) | **From scratch** (small MLP) | The task, "voice description → my chain's settings", is unique to VocalPilot, so no pretrained model exists. It's small, so it trains fast even on a Mac. It's also the part where you learn the most. |
| **Hands** (differentiable chain) | **From scratch, from `dasp-pytorch` building blocks** | The chain must let the error flow backwards (differentiable). dasp-pytorch gives EQ, compressor, distortion and gain. We add what's missing (high-pass, de-esser). The settings stay human-readable, which is how we can *explain* every change. |
| **Training loss** | **Standard, well-known recipe** (MR-STFT from `auraloss` + loudness) | Proven in the key paper (Steinmetz et al. 2022). No reason to invent our own. |
| **Critic agent** (core) | **Agent loop, no learning** (uses `analyze.py` + the target sound in 1b) | **This agent makes the result better:** after the model mixes, it measures the vocal against every target check, nudges the settings that missed (for example more de-essing if sibilance is too high), re-renders and measures again, for at most 3 rounds. Like an assistant engineer who A/Bs your mix against a checklist. Cheap, reliable, and easy to show in the thesis (before/after the Critic). |
| **Open-source auto-mix models** (DeepAFx-ST, Diff-MST, FxNorm-automix: candidates to check) | **Downloaded as-is, used only as a comparison** | No pretrained model exists that does *our* job (a full vocal chain with readable settings, adapted to each voice). These research models are close cousins, so they make a strong extra comparison in the thesis (E8), but they replace nothing. |
| **Real plugins (VST3/AU)** | **Used where no learning happens** | Plugins can't be trained through (no gradients), so the model learns with the differentiable chain. Real plugins are used for the preset baseline and the add-ons (reverb, delay), and optionally to render the final mix (stretch, section 3b). |
| **Beat-aware mixing** (core, decided 2026-12-11) | **Core: measure the beat** with `analyze.py` (loudness, low end / 808 weight, brightness, how busy the 2–5 kHz area is) and **shift the target sound** for the vocal accordingly (for example heavy 808 → higher high-pass and leaner low-mids; bright, busy beat → more presence so words cut through; loud beat → vocal level set relative to it). The Critic agent mixes toward these beat-adjusted targets. **Stretch:** the beat also goes into the Brain as an extra input. | Arshia's rule: don't copy one artist's chain, **measure the vocal and the beat, then decide.** Measurement-based targets do this without needing a beat-aware training dataset. Feeding the beat to the Brain needs vocal+beat training pairs, which is more data work. |
| **LLM agent** (stretch) | **Pretrained LLM through an API**, no training | Turns words ("more space") into add-on settings and writes nicer explanations. It does **not** make the mix sound better (it can't hear), so it's a stretch goal and not part of the thesis results. |
| **Add-ons** (reverb, delay, doubler) | **Non-AI effects** (pedalboard) | Creative choices the user controls with sliders. No learning needed. |

## 3a. Words you'll meet (short glossary)

| Word | Meaning | Studio analogy |
|---|---|---|
| **Embedding** | A list of a few hundred numbers that describes a sound. Similar sounds get similar numbers. | The notes an engineer writes after the first listen: "bright, thin, harsh S's, dynamic" |
| **CLAP** (Contrastive Language-Audio Pretraining, by LAION) | A pretrained "Ear" that learned from millions of **audio + text description** pairs. Its embeddings connect sounds with words like "bright vocal" or "muffled voice". Free on Hugging Face. | An engineer who listened to a huge library *with* written descriptions of every sound |
| **MERT** (Music undERstanding model with large-scale self-supervised Training) | A pretrained "Ear" that learned from **music only**, no text. Strong on musical details like timbre and pitch. Free on Hugging Face. | An engineer who listened to a huge library but never read about it |
| **Fine-tuning** | Continuing to train a pretrained model a little on our own data | Teaching an experienced engineer *your* taste |
| **Frozen** | The pretrained model isn't changed at all; we only use it | The engineer only describes; you make the decisions |
| **LoRA** (Low-Rank Adaptation) | Fine-tuning by adding a few small trainable "adapter" pieces, instead of changing the whole model. Cheap in memory. | Clipping a small extra module onto a big console, instead of rewiring the console |
| **Differentiable** | Built so the training error can flow backwards through it | A chain whose knobs the model can "feel" turning |
| **Gradient** | The direction to turn each knob to reduce the error | "A bit less 3 kHz, a bit more compression" |
| **VST3 / AU** | Plugin formats, the same plugins you use in your DAW | — |

## 3b. Real plugins: what's possible

- **Yes, we can load downloaded plugins (VST3 on Mac/Windows/Linux, AU on Mac) from Python** with `pedalboard`, the library the preset chain already uses.
- **But the model can't *learn* through them.** A plugin is a black box: the training error can't flow back through it. So training uses the differentiable chain.
- **Where plugins fit:**
  1. **Preset baseline:** it can use free plugins you like. *(possible now)*
  2. **Add-ons** (Space = reverb, Echo = delay, Width = doubler): real free plugins. *(Phase 5)*
  3. **Final render with real plugins (stretch):** the model predicts settings → the same settings drive real plugins (EQ, compressor, de-esser) for a "studio" sound. This needs a careful mapping between our chain and each plugin, so it's a stretch goal. Research has done this (Steinmetz et al. 2022 used real plugins in training with a trick called SPSA), but it's slow, so not for the core.
- Only plugins you **own a license for** (or free ones), and on TRUBA (Linux) only Linux builds work. In practice, plugins run on your Mac, and TRUBA does the training.

**Decision (2026-12-11): no paid plugins.** Arshia owns none, and using them without a license is not an option. VocalPilot uses its own chain, plus **free** plugins only where useful (for example Valhalla Supermassive for the Space/Echo add-ons, TDR Nova as a free dynamic EQ). The "studio mode" idea below is kept only as a note for the future.

*(Archived idea) "Studio mode": the engineers' own plugins*
The goal: the model mixes with the *exact* plugins pro engineers use (for example FabFilter Pro-Q 3 / Pro-DS / Pro-MB, Soothe 2, an 1176, a limiter), not generic effects.
1. The model predicts settings with our differentiable chain, as in the core plan.
2. A **translator** maps each setting to the real plugin's knob (our "−3 dB at 300 Hz" → Pro-Q 3 band 1). pedalboard lists every plugin's parameters by name, so this is a table, not AI.
3. The **Critic agent renders with the real plugins**, measures the result against the target sound, and nudges the real knobs until it matches (trial and measure, no gradients needed).
- **Why not train directly with the real plugins?** They're black boxes (no gradients), Mac/Windows only (not on TRUBA), and slow. Research has worked around this (Steinmetz et al. 2022), but it would eat the thesis time.
- **Limits:** needs licensed copies on your Mac. Some copy-protected plugins (for example UAD Spark, iLok) may refuse to load outside a DAW, so we test each one first. Free fallbacks: TDR Nova (dynamic EQ), free de-essers and saturators.
- **Thesis value:** a nice extra experiment (same predicted mix rendered with our chain vs. with pro plugins).

---

## 4. Thesis experiments (the main results)

| # | Experiment | Compares |
|---|---|---|
| E1 | **Baseline** | Raw vs. your preset chain vs. VocalPilot |
| E2 | **Fine-tuning depth** | Frozen encoder vs. LoRA vs. partly unfrozen |
| E3 | **Encoder choice** | CLAP vs. MERT |
| E4 | **Loss type** | Audio loss vs. parameter loss (where an exact "undo" setting exists: EQ, gain) |
| E5 | **Brain size** | Small vs. medium vs. large MLP |
| E6 | **Languages** | English vs. Farsi vocals in the locked test set |
| E7 | **Listening test** | Raw / preset / VocalPilot / your own mix, blind, about 10–15 listeners |
| E8 | **Critic agent** | VocalPilot with vs. without the Critic loop |
| E9 | **Open-source comparison** (optional) | VocalPilot vs. an existing research auto-mix model (for example DeepAFx-ST) |

If time is short, **E1, E2, E7 and E8 are enough for a solid thesis.** The others add depth.

---

## 5. Resources

| What | Where | Status |
|---|---|---|
| Coding, tests, app, small training on saved embeddings | MacBook Air M1 (8 GB) | ✅ |
| Quick GPU tests, learning notebooks | Kaggle (free, about 30 h/week) | ☐ make an account |
| Heavy training and ablations | TRUBA (Dr. Parlak's project) | ⏳ waiting for the project |
| Emergency GPU | Azure for Students credit | ☐ optional |
| Datasets | 1 TB external SSD | ☐ buy; free 20–30 GB on the Mac now |
| Code | Private GitHub repo (code only, never audio) | ☐ |
| Backups (your vocals, best models, thesis) | OneDrive (university account) | ✅ available |

**Data**

| Role | Source | Status |
|---|---|---|
| "Good" target vocals | MUSDB18-HQ vocal stems (open, 22.7 GB) | ☐ after the SSD |
| More targets + raw/processed pairs | MedleyDB | ⏳ requested 2026-12-10 |
| Real raw vocals for testing | Mixing Secrets library (10–20 songs) | ☐ |
| Locked test set (20–30 vocals) | Your 2–3 Farsi raw vocals + new recordings (English and Farsi, male and female, rap and singing, from friends with written consent) + Mixing Secrets raw vocals, **mixed by you** for the "human engineer" comparison | ☐ (you have no finished mixes yet; you mix them during Phases 2–3) |
| Extra voice types | VocalSet | optional |

---

## 6. Folder structure (grows into a real product)

The rule: **one folder per job.** Audio and results never go into git.

```
vocalpilot/
├── CLAUDE.md                 project memory
├── pyproject.toml            dependencies (uv)
├── docs/
│   ├── PLAN.md               this file
│   └── reports/              progress PDFs, thesis figures
├── configs/                  one small YAML file per experiment (settings, not code)
├── vocalpilot/               the Python package
│   ├── audio/                audio_io.py, analyze.py             (non-AI, Claude)
│   ├── dsp/                  preset_chain.py, mixing_rules.py    (non-AI, Claude)
│   │                         diff_chain.py                       (AI, YOUR TURN)
│   ├── data/                 sources.py, clips.py, splits.py     (plumbing, Claude)
│   │                         degrade.py, dataset.py              (AI, YOUR TURN, with templates)
│   ├── models/               encoder.py, brain.py, vocalpilot.py (AI, YOUR TURN)
│   ├── training/             losses.py, train.py, evaluate.py    (AI, YOUR TURN)
│   ├── engine/               mix.py, critic.py, beat.py, addons.py (wiring, Claude)
│   └── app/                  app.py (Gradio)                     (Claude)
├── scripts/                  command-line tools: prepare data, cache embeddings, TRUBA job files
├── notebooks/                learning notebooks (Phase 2) and Kaggle runs
├── tests/                    one test file per module
├── data/      (gitignored)   link to the SSD: raw/, clips/, embeddings/, test_locked/
└── runs/      (gitignored)   training outputs: checkpoints, logs, audio examples
```

The current Phase 1 files move into `audio/`, `dsp/` and `app/` at the start of Phase 2, with all tests still passing.

---

## 7. Phases

Time budget: **12–15 h/week** in semester weeks, **25+ h/week** in breaks, **2–4 h/week** in exam weeks.

### Phase 0/1 wrap-up: progress PDFs (now → ~3 weeks, during finals)
**Steps**
1. **Mixing rules:** Claude researches the established international vocal-chain practice (order of processors, typical ranges, published approaches of well-known engineers), with sources. Arshia reviews it by ear on real vocals and adjusts it → `mixing_rules.py`. Arshia also fills in the numbers of the target sound (1b).
2. Run the Phase 1 demo on your 2–3 raw vocals and save before/after charts.
3. **PDF 1:** Phase 1 results: analysis tool, preset baseline, before/after examples.
4. **PDF 2:** this plan, data sources, compute setup (TRUBA, MedleyDB, Kaggle), and the timeline.
5. Accounts: Kaggle, GitHub Student Pack, SSD ordered, Mac space freed.
6. Optional: 5-minute demo of the Phase 1 app at the Agentic AI course (no new code).

**Done when:** both PDFs are submitted, `mixing_rules.py` holds *your* rules, and the tests pass.

### Phase 2: learn to train and fine-tune (after finals, ~3 weeks)
Each step follows the teaching method: concept → where it fits → small example → build it together → block-by-block review → 2–3 check questions.

1. **Tensors and training loops:** a tiny network learns "how much gain was added to this clip?"
2. **CNN from scratch** on the same task, using spectrograms.
3. **Frozen CLAP + small head** on the same task. Compare it with the CNN.
4. **LoRA fine-tuning** of CLAP on the same task.
5. **Differentiable effects:** learn *one* EQ gain by gradient descent with dasp-pytorch.
6. Move the Phase 1 files into the new folder structure.

**Done when:** every notebook runs, and you can explain in your own words what a loss, a gradient, freezing and LoRA are.

### Phase 3: the vocal dataset (~3–4 weeks, mostly the semester break)
1. Download MUSDB18-HQ to the SSD. Add MedleyDB when it's approved.
2. Cut vocals into 4-second mono clips and skip silent parts.
3. **Split by song** (train / validation / test), so no song appears in two splits.
4. **Degradation pipeline:** random wrong EQ, gain, compression and harshness. Listen to 20 random examples to check they sound realistic.
5. **Locked test set:** 20–30 vocals including 3–5 Farsi ones, mixed by you, saved with a checksum and never used for training.
6. Run the Ear once over all clips and **save the embeddings** (the "bounce" trick).

**Done when:** `dataset.py` gives (damaged, target) pairs, the test set is locked, and the embeddings are cached.

### Phase 4: build and fine-tune the VocalPilot model (~8–10 weeks, core)
1. **v0:** frozen CLAP + small Brain + differentiable chain, trained on the Mac or Kaggle on cached embeddings. The first audio you can hear.
2. **v1:** the same on TRUBA with all the data. Tune the training settings.
3. **v2:** LoRA / partly unfrozen encoder (experiment E2).
4. Experiments E3–E6, as time allows.
5. Every run saves its config, checkpoints, numbers and 5 audio examples to `runs/`.

**Done when:** VocalPilot beats your preset baseline on the held-out set by the objective metrics, *and* sounds better to you on the locked test set. The E2 results table is filled in.

### Phase 5: engine and app (~3 weeks)
1. `mix(vocal, beat=None, addons={})`: the one engine function.
2. **Beat:** vocal level balanced against the beat (minimum). Beat-aware EQ (stretch).
3. **Critic agent:** measure against the target sound → fix → measure again (at most 3 rounds). A simple version arrives earlier, in Phase 4, because it improves the results.
4. Plain-language explanations of every change.
5. Web app in the browser (Gradio, running on your Mac): drop or record, one button, before/after, sliders for add-ons. Until then, everything runs from notebooks and scripts.
6. Stretch: LLM agent for requests like "more space"; Farsi interface.

**Done when:** a fresh vocal and beat go in, and a clean mix comes out in one click on your Mac, with explanations.

### Phase 6: evaluation, thesis, defense (~6 weeks)
1. Objective metrics on the locked test set (E1–E6 tables and charts).
2. **Blind listening test (E7)**, with ethics approval if the university requires it.
3. Write chapters 5–6. Update the GenAI declaration.
4. Defense demo: live before/after with a beat.

**Done when:** the thesis is submitted and the demo works offline on your Mac.

---

## 8. Risks and fallbacks

| Risk | Likelihood | Fallback |
|---|---|---|
| TRUBA access is slow or has no GPU | Medium | Kaggle (30 h/week) + cached embeddings. Lab PC (RTX 3070) as an extra. Azure credit near deadlines. |
| MedleyDB not approved | Low–medium | MUSDB18-HQ alone is enough for training. |
| **Damaged "good" vocals don't sound like real raw vocals** (the model works on the training data but not on real raw vocals) | **Medium–high** | Make the damage more realistic (room sound, noise, uneven dynamics). Test early on Mixing Secrets raw vocals. Add a few real raw/mixed pairs. |
| The model doesn't beat the preset baseline | Medium | The thesis is still valid: report *why*, show where it wins (some voices), and combine model + critic. The minimum demo can use the best of model and preset. |
| 8 GB Mac runs out of memory | High for big runs | Short clips, small batches, cached embeddings. Heavy work on TRUBA or Kaggle. |
| Time: exams, other courses | Medium | Must-haves are E1, E2 and E7 plus the app. Everything else is stretch. |
| Farsi vocals mixed worse | Low–medium | Add a few Farsi recordings to training. Report it honestly as E6. |
| **Style mismatch:** the open datasets (MUSDB18-HQ, MedleyDB) are mostly pop/rock vocals, not trap | Medium–high | Prefer the rap/hip-hop songs in each dataset when choosing training targets. Use Mixing Secrets hip-hop songs. The trap target numbers (1b) and the Critic push the result toward the trap sound. |
| No space for datasets | High until the SSD arrives | Colab trick: extract vocal stems only (~3 GB). |

---

## 9. Open items
- **Target sound numbers (1b):** Arshia answers the target-sound questions.
- Progress PDF template or required contents: ask the department.
- Ethics approval for the listening test: ask Dr. Parlak.
- TRUBA GPU access: email trubadestek@tubitak.gov.tr after you're added to the project.
