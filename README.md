# VocalPilot

**A one-button vocal mixer that adapts to every voice and every beat.**
Drop in a raw vocal (and, if you have it, the beat) and get it back clean, clear and on top of the mix, with a
plain-language explanation of every change.

Graduation project, Computer Engineering, Fenerbahçe University (2026–2027).
Student: Arshia Kamyabian · Supervisor: Dr. Öğr. Üyesi Cevahir Parlak

**Live showcase:** https://arshiakamyabian.github.io/vocalpilot/ (demo, system and research pages; the Studio runs in the local version)

## How it works

```
raw vocal (+ beat)
   → EAR    pretrained audio encoder (CLAP; MERT for comparison), fine-tuned
   → BRAIN  network built from scratch, predicts every effect setting for THIS voice and THIS beat
   → HANDS  vocal chain: high-pass → EQ → compressor → de-esser → saturation → level (differentiable for training)
   → CRITIC measures the result against the target sound and corrects it
mixed vocal + explanation
```

Training is self-supervised: well-mixed vocal stems are damaged on purpose (wrong EQ, level, dynamics,
sibilance) and the model learns to restore them. The loss is computed on the audio itself (multi-resolution STFT +
loudness), so the error flows back through the differentiable effects (Steinmetz, Bryan & Reiss, 2022).

## Status

| Part | State |
|---|---|
| Rule-based chain (the thesis baseline), beat-aware mixing, multi-track sessions | working |
| Measurements (LUFS, true peak, loudness range, tonal balance), reference matching | working |
| Local website: demo, studio (upload/record → mix), system, research | working |
| Data pipeline: download, damage generator, split by song, PyTorch dataset | working (tested on the 7-second sample) |
| Ear / Brain / differentiable Hands, training | in progress: needs GPU training (TRUBA) |
| Critic agent | planned |

## Run it

Needs Python 3.12, [uv](https://docs.astral.sh/uv/) and ffmpeg.

```bash
uv sync                                          # install everything
uv run pytest -q                                 # tests
uv run python -m vocalpilot.web.server           # website on http://localhost:8000
uv run python -m vocalpilot.data.download musdb18-7 && uv run python -m vocalpilot.data.build musdb18-7   # sample data
```

Mix a session folder (vocal stems + `beat.*`) from the command line:
`uv run python -m vocalpilot.session path/to/song path/to/output`

## Project layout

| Path | What |
|---|---|
| `vocalpilot/` | engine: audio I/O, measurements, chain, beat fitting, glue, sessions (`engine.py` = the single entry point) |
| `vocalpilot/data/` | dataset pipeline (download, degrade, build, PyTorch pairs) |
| `vocalpilot/models/`, `vocalpilot/training/` | the model and training code |
| `vocalpilot/web/` | local website (FastAPI + plain HTML/CSS/JS) and the static showcase builder |
| `scripts/truba/` | Slurm jobs and container recipe for the TRUBA cluster ([docs/TRUBA.md](docs/TRUBA.md)) |
| `docs/` | plan, research notes, figures |

## Data and credits

* No audio is stored in the main branch. Training data is downloaded by the scripts. The `gh-pages` branch holds only the built showcase (CC BY 4.0 excerpts).
* MUSDB18 / MUSDB18-HQ: Rafii, Liutkus, Stöter, Mimilakis & Bittner, SigSep (Zenodo 1117372, 3338373, 3270814).
  The online demos use the 7-second excerpts, licensed CC BY 4.0.
* MedleyDB: Bittner et al. (2014), used under its research licence.
* Training is planned on TÜBİTAK ULAKBİM's TRUBA cluster (High Performance and Grid Computing Center).
