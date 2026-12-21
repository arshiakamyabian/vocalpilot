"""Phase 1 app: drop or record a vocal, press one button, hear the preset baseline.

Start it with:
    uv run python -m vocalpilot.app
then open the link it prints (http://127.0.0.1:7860).

In Phase 5, the same layout will call the real VocalPilot model instead of the preset chain.
"""

import tempfile  # a safe temporary folder for the processed files
from html import escape  # makes text safe to put inside HTML
from pathlib import Path  # file paths

import gradio as gr  # builds the web page
import matplotlib  # charts

matplotlib.use("Agg")  # draw charts in memory (no pop-up windows); must be set before pyplot
import matplotlib.pyplot as plt  # the charting interface

from .analyze import BANDS, Metrics, describe, measure  # meters + plain-language notes
from .audio_io import load_audio, save_audio  # file helpers
from .preset_chain import process  # the baseline chain

OUT_DIR = Path(tempfile.mkdtemp(prefix="vocalpilot_"))  # processed vocals go here while the app runs

# Colours. "Before" and "After" were checked with a colour-blindness validator on the dark surface.
SURFACE = "#14161c"  # card / chart background
PAGE = "#0d0e12"  # page background
INK = "#e8e9ee"  # main text
INK_SOFT = "#9a9fad"  # secondary text, axis labels
GRID = "#2a2d36"  # faint chart grid lines
BEFORE = "#338ced"  # blue = the raw vocal
AFTER = "#e76624"  # orange = the processed vocal (also the brand accent)


# ---------- small HTML builders ----------

def header_html() -> str:
    """Top banner: logo, name, one-line promise, phase badge."""
    return """
    <div class="vp-header">
      <div class="vp-logo" aria-hidden="true">
        <svg viewBox="0 0 40 40" width="40" height="40">
          <rect width="40" height="40" rx="11" fill="#e76624"/>
          <g stroke="#fff" stroke-width="3" stroke-linecap="round">
            <line x1="11" y1="17" x2="11" y2="23"/><line x1="16" y1="12" x2="16" y2="28"/>
            <line x1="21" y1="9" x2="21" y2="31"/><line x1="26" y1="14" x2="26" y2="26"/>
            <line x1="31" y1="18" x2="31" y2="22"/>
          </g>
        </svg>
      </div>
      <div>
        <h1>VocalPilot</h1>
        <p>Drop a vocal. Get it back clean, clear and upfront.</p>
      </div>
      <span class="vp-badge">Phase 1 · Preset baseline</span>
    </div>
    """  # the logo is an inline SVG waveform, so no image files are needed


def empty_html(text: str) -> str:
    """Grey placeholder shown before the first mix."""
    return f'<div class="vp-empty">{escape(text)}</div>'  # escape() protects against odd characters


def fmt(value: float, unit: str, digits: int = 1) -> str:
    """Format a number for a meter card; -inf becomes a dash."""
    if value == float("-inf"):  # too short or silent
        return "–"  # show a dash instead of "-inf"
    return f"{value:.{digits}f}<small>{unit}</small>"  # e.g. "-16.0 LUFS"


def meters_html(before: Metrics, after: Metrics) -> str:
    """Four meter cards: before -> after for the numbers that matter most."""
    cards = [  # (title, before value, after value, unit, digits, hint)
        ("Loudness", before.lufs, after.lufs, "LUFS", 1, "how loud it feels"),
        ("True peak", before.true_peak_dbtp, after.true_peak_dbtp, "dBTP", 1, "loudest point"),
        ("Crest factor", before.crest_db, after.crest_db, "dB", 1, "spiky vs. even"),
        ("Brightness", before.brightness_hz / 1000, after.brightness_hz / 1000, "kHz", 2, "spectral centre"),
    ]
    out = []  # one HTML snippet per card
    for title, b, a, unit, d, hint in cards:  # build each card
        out.append(f"""
        <div class="vp-meter">
          <div class="vp-meter-title">{title}<span>{hint}</span></div>
          <div class="vp-meter-row">
            <div><i class="dot before"></i><b>{fmt(b, unit, d)}</b><em>before</em></div>
            <div class="arrow" aria-hidden="true">→</div>
            <div><i class="dot after"></i><b>{fmt(a, unit, d)}</b><em>after</em></div>
          </div>
        </div>""")  # dots + words carry the meaning, so it never depends on colour alone
    return f'<div class="vp-meters">{"".join(out)}</div>'  # all cards in one grid


def list_html(title: str, items: list[str], numbered: bool = False) -> str:
    """A titled list (used for 'What I heard' and 'What I changed')."""
    tag = "ol" if numbered else "ul"  # numbered list for chain steps, bullets for notes
    lis = "".join(f"<li>{escape(i)}</li>" for i in items)  # each item, made HTML-safe
    return f'<div class="vp-list"><h3>{title}</h3><{tag}>{lis}</{tag}></div>'  # the full block


# ---------- the chart ----------

def band_chart(before: Metrics, after: Metrics):
    """Horizontal grouped bars: share of energy per band, before vs. after."""
    names = [b[0] for b in BANDS]  # band names, low to high
    ranges = [f"{lo / 1000:g}–{hi / 1000:g} kHz" if lo >= 1000 else f"{lo:g}–{hi:g} Hz" for _, lo, hi in BANDS]  # labels
    b_vals = [before.bands_pct[n] for n in names]  # raw percentages
    a_vals = [after.bands_pct[n] for n in names]  # processed percentages

    fig, ax = plt.subplots(figsize=(7.2, 3.8), dpi=150)  # chart size in inches, sharp on retina screens
    fig.patch.set_facecolor(SURFACE)  # outer background
    ax.set_facecolor(SURFACE)  # plot background
    y = list(range(len(names)))[::-1]  # lowest band at the top, reading down like an EQ list
    h = 0.36  # bar thickness (thin marks)
    ax.barh([v + h / 2 + 0.02 for v in y], b_vals, height=h, color=BEFORE, label="Before")  # blue bars
    ax.barh([v - h / 2 - 0.02 for v in y], a_vals, height=h, color=AFTER, label="After")  # orange bars, small gap between
    top = max(b_vals + a_vals + [1])  # largest value, to place labels and set the axis
    for v, val in zip(y, a_vals):  # label only the "after" bars: selective labels, not every number
        ax.text(val + top * 0.015, v - h / 2 - 0.02, f"{val:.0f}%", va="center", fontsize=8, color=INK)  # text in text colour
    ax.set_yticks(y)  # one tick per band
    ax.set_yticklabels([f"{n}\n{r}" for n, r in zip(names, ranges)], fontsize=8, color=INK)  # name + range
    ax.set_xlim(0, top * 1.15)  # leave room for the labels
    ax.set_xlabel("Share of vocal energy (%)", fontsize=8, color=INK_SOFT)  # axis title
    ax.tick_params(axis="x", colors=INK_SOFT, labelsize=8)  # quiet x-axis numbers
    ax.tick_params(axis="y", length=0)  # no tick marks next to the band names
    ax.grid(axis="x", color=GRID, linewidth=0.6)  # faint vertical guides
    ax.set_axisbelow(True)  # grid behind the bars
    for side in ("top", "right", "left"):  # remove the box around the chart
        ax.spines[side].set_visible(False)  # hide that edge
    ax.spines["bottom"].set_color(GRID)  # baseline in the grid colour
    leg = ax.legend(loc="lower right", frameon=False, fontsize=8)  # legend: identity never by colour alone
    for t in leg.get_texts():  # legend text in the text colour, not the bar colour
        t.set_color(INK)  # readable on dark
    fig.tight_layout()  # no clipped labels
    plt.close(fig)  # free memory; Gradio still has the figure object
    return fig  # Gradio draws it


def band_table(before: Metrics, after: Metrics) -> list[list]:
    """The same numbers as the chart, as a table (for screen readers and exact values)."""
    return [[n, before.bands_pct[n], after.bands_pct[n]] for n, _, _ in BANDS]  # one row per band


# ---------- the button ----------

def mix(vocal_path: str | None):
    """Called when the user presses 'Mix my vocal'."""
    if not vocal_path:  # nothing uploaded or recorded
        raise gr.Error("Drop a vocal file or record one first.")  # friendly red pop-up
    audio, sr = load_audio(vocal_path)  # read the vocal
    if audio.shape[1] < sr:  # under one second
        raise gr.Error("That clip is under 1 second. Use at least a full sung phrase.")  # explain why
    before = measure(audio, sr)  # meter the raw vocal
    out, steps = process(audio, sr)  # run the preset chain
    after = measure(out, sr)  # meter the result
    out_path = save_audio(OUT_DIR / f"{Path(vocal_path).stem}_vocalpilot.wav", out, sr)  # save next to the others
    return (  # one value for each output component, in order
        str(out_path),  # processed audio player (with download)
        meters_html(before, after),  # meter cards
        band_chart(before, after),  # chart
        band_table(before, after),  # table
        list_html("What I heard", describe(before)),  # diagnosis of the raw vocal
        list_html("What I changed", steps, numbered=True),  # the chain, explained
    )


# ---------- look and feel ----------

THEME = gr.themes.Base(  # start from the plainest theme and set everything ourselves
    primary_hue=gr.themes.colors.orange,  # accent colour family
    neutral_hue=gr.themes.colors.zinc,  # cool greys
    font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"],  # clean UI font
    font_mono=[gr.themes.GoogleFont("JetBrains Mono"), "ui-monospace", "monospace"],  # numbers line up
    radius_size=gr.themes.sizes.radius_lg,  # soft rounded corners
).set(  # the same values for light and dark mode, so the studio look is always dark
    body_background_fill=PAGE, body_background_fill_dark=PAGE,  # page
    body_text_color=INK, body_text_color_dark=INK,  # text
    body_text_color_subdued=INK_SOFT, body_text_color_subdued_dark=INK_SOFT,  # small text
    block_background_fill=SURFACE, block_background_fill_dark=SURFACE,  # cards
    block_border_color="#23262f", block_border_color_dark="#23262f",  # card edges
    block_label_text_color=INK_SOFT, block_label_text_color_dark=INK_SOFT,  # component labels
    block_title_text_color=INK, block_title_text_color_dark=INK,  # component titles
    background_fill_primary=SURFACE, background_fill_primary_dark=SURFACE,  # inner surfaces
    background_fill_secondary="#191b22", background_fill_secondary_dark="#191b22",  # table stripes etc.
    border_color_primary="#23262f", border_color_primary_dark="#23262f",  # borders
    button_primary_background_fill=AFTER, button_primary_background_fill_dark=AFTER,  # the big button
    button_primary_background_fill_hover="#f07a3c", button_primary_background_fill_hover_dark="#f07a3c",  # hover
    button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",  # button text
    color_accent=AFTER, color_accent_soft="#3a2418", color_accent_soft_dark="#3a2418",  # waveform / focus accents
)

CSS = f"""
.gradio-container {{ max-width: 1180px !important; margin: 0 auto; }}
.vp-header {{ display:flex; align-items:center; gap:14px; padding: 8px 2px 18px; }}
.vp-header h1 {{ margin:0; font-size: 26px; letter-spacing:-0.02em; color:{INK}; }}
.vp-header p {{ margin:2px 0 0; color:{INK_SOFT}; font-size: 14px; }}
.vp-badge {{ margin-left:auto; font-size:12px; color:{INK_SOFT}; border:1px solid #2c2f39;
             padding:6px 10px; border-radius:999px; white-space:nowrap; }}
.vp-step {{ font-size:12px; font-weight:600; letter-spacing:0.08em; text-transform:uppercase;
            color:{INK_SOFT}; margin: 2px 0 6px; }}
#mix-btn {{ font-size:16px; font-weight:600; padding:14px; }}
.vp-note {{ color:{INK_SOFT}; font-size:12.5px; line-height:1.5; }}
.vp-meters {{ display:grid; grid-template-columns: repeat(4, 1fr); gap:10px; }}
@media (max-width: 900px) {{ .vp-meters {{ grid-template-columns: repeat(2, 1fr); }} }}
.vp-meter {{ background:{SURFACE}; border:1px solid #23262f; border-radius:14px; padding:12px 14px; }}
.vp-meter-title {{ font-size:12px; color:{INK}; font-weight:600; display:flex; flex-direction:column; }}
.vp-meter-title span {{ color:{INK_SOFT}; font-weight:400; font-size:11px; margin-top:1px; }}
.vp-meter-row {{ display:flex; align-items:flex-end; gap:8px; margin-top:10px; }}
.vp-meter-row b {{ font-family:'JetBrains Mono', ui-monospace, monospace; font-size:17px; color:{INK};
                   display:block; font-weight:600; }}
.vp-meter-row small {{ font-size:10.5px; color:{INK_SOFT}; margin-left:3px; font-weight:400; }}
.vp-meter-row em {{ font-style:normal; font-size:10.5px; color:{INK_SOFT}; }}
.vp-meter-row .arrow {{ color:{INK_SOFT}; padding-bottom:16px; }}
.dot {{ display:inline-block; width:8px; height:8px; border-radius:50%; margin-right:5px; }}
.dot.before {{ background:{BEFORE}; }} .dot.after {{ background:{AFTER}; }}
.vp-list h3 {{ font-size:14px; margin:0 0 8px; color:{INK}; }}
.vp-list li {{ color:{INK}; font-size:13.5px; line-height:1.55; margin-bottom:4px; }}
.vp-list li::marker {{ color:{AFTER}; }}
.vp-empty {{ color:{INK_SOFT}; font-size:13px; border:1px dashed #2c2f39; border-radius:14px;
             padding:22px; text-align:center; }}
footer {{ display:none !important; }}
"""  # double braces {{ }} are needed because this is an f-string


def build() -> gr.Blocks:
    """Lay out the page."""
    with gr.Blocks(title="VocalPilot") as demo:  # browser tab title
        gr.HTML(header_html())  # top banner
        with gr.Row(equal_height=False):  # two columns side by side
            with gr.Column(scale=5):  # left: input
                gr.HTML('<div class="vp-step">1 · Your vocal</div>')  # step label
                vocal = gr.Audio(  # upload or record
                    sources=["upload", "microphone"],  # both options, like the final app
                    type="filepath",  # give our function a file path
                    label="Drop or record a dry vocal",  # instruction on the component
                )
                mix_btn = gr.Button("Mix my vocal", variant="primary", elem_id="mix-btn")  # the one button
                gr.HTML(  # honest note about what this version does
                    '<p class="vp-note">This version runs the fixed preset chain from my own mixing rules: '
                    "high-pass → EQ → compressor → de-esser → saturation → gain. "
                    "The AI model that adapts to each voice replaces it in a later phase.</p>"
                )
                heard = gr.HTML(empty_html("Your diagnosis appears here."))  # "What I heard"
            with gr.Column(scale=7):  # right: results
                gr.HTML('<div class="vp-step">2 · Result</div>')  # step label
                result = gr.Audio(label="Mixed vocal", type="filepath", interactive=False)  # play + download
                meters = gr.HTML(empty_html("Press “Mix my vocal” to see before → after meters."))  # meter cards
                chart = gr.Plot(label="Tonal balance: before vs. after", show_label=True)  # band chart
                with gr.Accordion("Show the numbers", open=False):  # table view of the chart
                    table = gr.Dataframe(  # exact values
                        headers=["Band", "Before %", "After %"],  # column names
                        interactive=False,  # read-only
                    )
                changed = gr.HTML(empty_html("Every change will be explained here."))  # "What I changed"
        mix_btn.click(  # wire the button to the function
            mix,  # function to run
            inputs=vocal,  # what it receives
            outputs=[result, meters, chart, table, heard, changed],  # where the results go, same order as mix() returns
        )
    return demo  # the finished page


def main() -> None:
    """Start the local web app."""
    build().launch(theme=THEME, css=CSS, inbrowser=True)  # Gradio 6 takes theme/css in launch()


if __name__ == "__main__":  # only when run from the terminal
    main()  # start
