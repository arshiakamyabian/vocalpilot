"""Before/after figures and a numbers table for the progress reports (PDF 1).

Makes, for one raw vocal and its VocalPilot version:
  1. tonal_balance.png       - tone per 1/3 octave (where the mud went, where presence/air came in)
  2. loudness_over_time.png  - short-term loudness over the song (how much steadier the level is)
  3. waveforms.png           - the wave before and after, on the same scale
  4. metrics_table.md        - every number side by side (the text version of the charts)

Run it from the terminal:
    uv run python -m vocalpilot.figures samples/vocall.wav samples/vocall_mixed.wav docs/figures
"""

import sys  # command-line arguments
from pathlib import Path  # file paths

import matplotlib  # plotting library

matplotlib.use("Agg")  # draw straight to image files (no window needed)
import matplotlib.pyplot as plt  # noqa: E402  the plotting functions (must come after choosing Agg)
import numpy as np  # noqa: E402  array math

from .analyze import measure  # noqa: E402  the standard meters
from .audio_io import load_audio, to_mono  # noqa: E402  file helpers
from .meters import THIRD_OCTAVES, loudness_range_lu, short_term_lufs, tonal_curve  # noqa: E402  extra meters

# Colours: the first two slots of a colour-blind-safe validated palette; text in neutral inks.
RAW, MIXED = "#257de0", "#f47230"  # blue = raw recording, orange = VocalPilot
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"  # main text, secondary text, recessive grid

plt.rcParams.update(  # one quiet house style for every figure
    {
        "font.size": 10,  # readable in a printed A4 report
        "axes.edgecolor": INK2,  # thin grey frame
        "axes.labelcolor": INK,  # axis titles in text ink
        "xtick.color": INK2,  # tick labels in secondary ink
        "ytick.color": INK2,  # tick labels in secondary ink
        "axes.spines.top": False,  # no box on top...
        "axes.spines.right": False,  # ...or on the right: less clutter
        "axes.grid": True,  # light grid to read values
        "axes.axisbelow": True,  # grid behind the data, never on top of it
        "grid.color": GRID,  # very light
        "grid.linewidth": 0.8,  # thin
        "savefig.dpi": 200,  # sharp in print
        "savefig.bbox": "tight",  # no wasted margins
    }
)


def end_label(ax, x, y, text: str, color: str) -> None:
    """Name a line at its right end (so identity isn't colour alone)."""
    ax.annotate(text, (x, y), xytext=(6, 0), textcoords="offset points", va="center", color=INK, fontsize=9)  # label
    ax.plot([x], [y], "o", color=color, markersize=4)  # small dot tying the label to its line


def tonal_figure(raw: np.ndarray, mixed: np.ndarray, sr: int, out: Path) -> None:
    """Figure 1: tonal balance before/after."""
    a, b = tonal_curve(raw, sr), tonal_curve(mixed, sr)  # the two curves
    fig, ax = plt.subplots(figsize=(7, 3.6))  # wide, short figure
    ax.axvspan(200, 500, color="#f3f3f3", zorder=0)  # recessive shading: the "mud" region
    ax.text(316, 0.03, "mud region", transform=ax.get_xaxis_transform(), ha="center", va="bottom", color=INK2, fontsize=8)
    ax.plot(THIRD_OCTAVES, a, color=RAW, linewidth=2, label="Raw recording")  # before
    ax.plot(THIRD_OCTAVES, b, color=MIXED, linewidth=2, label="VocalPilot")  # after
    ax.set_xscale("log")  # the ear hears in octaves
    ticks = [50, 100, 200, 500, 1000, 2000, 5000, 10000]  # readable frequency ticks
    ax.set_xticks(ticks, ["50", "100", "200", "500", "1k", "2k", "5k", "10k"])  # labels in Hz / kHz
    ax.set_xlim(40, 20000)  # leave room on the right for the end labels
    ax.set_xlabel("Frequency (Hz)")  # x title
    ax.set_ylabel("Level vs. voice core (dB)")  # y title: 0 dB = average of 250 Hz-4 kHz
    end_label(ax, THIRD_OCTAVES[-1], a[-1], "Raw", RAW)  # name the lines at their ends
    end_label(ax, THIRD_OCTAVES[-1], b[-1], "VocalPilot", MIXED)  # (labels sit apart enough here)
    ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(0.88, 0.0), labelcolor=INK)  # legend, clear of the lines
    ax.set_title("Tonal balance (1/3 octave, sung parts only)", color=INK, loc="left")  # title
    fig.savefig(out)  # write the image
    plt.close(fig)  # free memory


def loudness_figure(raw: np.ndarray, mixed: np.ndarray, sr: int, out: Path) -> None:
    """Figure 2: short-term loudness over time, before/after."""
    fig, ax = plt.subplots(figsize=(7, 3.4))  # wide, short figure
    for audio, color, name in ((raw, RAW, "Raw"), (mixed, MIXED, "VocalPilot")):  # both versions
        st = short_term_lufs(audio, sr)  # loudness every 100 ms (3 s window)
        t = np.arange(st.size) * 0.1 + 1.5  # time of each reading (window centre)
        st = np.where(st > -60, st, np.nan)  # hide near-silence (gaps would draw cliffs)
        lra = loudness_range_lu(audio, sr)  # how much the level moves
        ax.plot(t, st, color=color, linewidth=1.5, label=f"{name} (loudness range {lra:.1f} LU)")  # the curve
    ax.set_xlabel("Time (s)")  # x title
    ax.set_ylabel("Short-term loudness (LUFS)")  # y title
    ax.legend(frameon=False, loc="lower right", labelcolor=INK)  # which line is which (+ the LRA numbers)
    ax.set_title("Loudness over time (3 s window)", color=INK, loc="left")  # title
    fig.savefig(out)  # write the image
    plt.close(fig)  # free memory


def waveform_figure(raw: np.ndarray, mixed: np.ndarray, sr: int, out: Path) -> None:
    """Figure 3: the waveform before and after, same vertical scale (small multiples)."""
    fig, axes = plt.subplots(2, 1, figsize=(7, 3.6), sharex=True, sharey=True)  # two rows, same scales
    for ax, audio, color, name in ((axes[0], raw, RAW, "Raw recording"), (axes[1], mixed, MIXED, "VocalPilot")):
        mono = to_mono(audio)[0]  # one channel
        step = max(1, mono.size // 4000)  # draw ~4000 points: enough detail, small file
        n = mono.size // step * step  # trim so it divides evenly
        blocks = mono[:n].reshape(-1, step)  # groups of samples
        t = np.arange(blocks.shape[0]) * step / sr  # time of each group
        ax.fill_between(t, blocks.min(axis=1), blocks.max(axis=1), color=color, linewidth=0)  # min-max envelope
        ax.set_ylim(-1, 1)  # full digital scale, so both are comparable
        ax.set_ylabel("Amplitude")  # y title
        ax.set_title(name, color=INK, loc="left", fontsize=9)  # which version (the row title is the label)
    axes[1].set_xlabel("Time (s)")  # x title on the bottom row only
    fig.savefig(out)  # write the image
    plt.close(fig)  # free memory


def metrics_table(raw: np.ndarray, mixed: np.ndarray, sr: int, out: Path) -> str:
    """The numbers behind the figures, as a Markdown table (also the accessible text version)."""
    a, b = measure(raw, sr), measure(mixed, sr)  # standard meters on both
    rows = [  # (name, raw value, processed value, unit)
        ("Integrated loudness", a.lufs, b.lufs, "LUFS"),
        ("True peak", a.true_peak_dbtp, b.true_peak_dbtp, "dBTP"),
        ("Loudness range (EBU)", loudness_range_lu(raw, sr), loudness_range_lu(mixed, sr), "LU"),
        ("Crest factor", a.crest_db, b.crest_db, "dB"),
        ("Brightness (spectral centroid)", a.brightness_hz, b.brightness_hz, "Hz"),
    ] + [(f"Energy: {k}", a.bands_pct[k], b.bands_pct[k], "%") for k in a.bands_pct]  # band shares
    lines = ["| Measure | Raw | VocalPilot | Change |", "|---|---:|---:|---:|"]  # table header
    for name, x, y, unit in rows:  # one row per measure
        lines.append(f"| {name} ({unit}) | {x:.1f} | {y:.1f} | {y - x:+.1f} |")  # values and the change
    text = "\n".join(lines) + "\n"  # one string
    out.write_text(text)  # save it
    return text  # also return it for printing


def main() -> None:
    """Terminal entry point: make every figure for one raw/processed pair."""
    if len(sys.argv) != 4:  # raw, processed, output folder
        print("Usage: uv run python -m vocalpilot.figures raw.wav processed.wav out_folder")  # help
        sys.exit(1)  # error code
    raw, sr = load_audio(sys.argv[1])  # the raw recording
    mixed, _ = load_audio(sys.argv[2], target_sr=sr)  # the VocalPilot version, same sample rate
    n = min(raw.shape[1], mixed.shape[1])  # same length
    raw, mixed = raw[:, :n], mixed[:, :n]  # trim both
    folder = Path(sys.argv[3])  # where the figures go
    folder.mkdir(parents=True, exist_ok=True)  # make it if needed
    tonal_figure(raw, mixed, sr, folder / "tonal_balance.png")  # figure 1
    loudness_figure(raw, mixed, sr, folder / "loudness_over_time.png")  # figure 2
    waveform_figure(raw, mixed, sr, folder / "waveforms.png")  # figure 3
    print(metrics_table(raw, mixed, sr, folder / "metrics_table.md"))  # the table
    print(f"Figures saved in {folder}")  # where


if __name__ == "__main__":  # only when run from the terminal
    main()  # start
