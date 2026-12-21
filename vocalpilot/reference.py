"""Learn the "target sound" from reference songs: split them, measure them, compare your mix to them.

Like A/B-ing against a reference track in your DAW, but with numbers:
  1. SPLIT   each finished song into vocal + beat with Demucs (a free, pretrained separator).
  2. MEASURE the vocal and the beat with the same meters we use on your vocals (analyze.py),
             plus how loud the vocal sits over the beat.
  3. PROFILE take the median over all references = the target sound (saved to profile.json).
  4. COMPARE measure your mix the same way and say, in plain words, where it differs.

References are only MEASURED (never trained on, never copied into a mix).

Run it from the terminal:
    uv run python -m vocalpilot.reference samples/references
    uv run python -m vocalpilot.reference samples/references --compare my_vocal.wav my_beat.wav
The first run downloads the Demucs model (~80 MB). Splitting takes ~1 minute per song on the M1 GPU;
the stems are saved in <folder>/stems/, so the next run is fast.
"""

import json  # save the profile so the Critic agent can read it later
import sys  # read the command-line arguments
from pathlib import Path  # file paths that work on every system

import numpy as np  # array math

from .analyze import Metrics, loudness_lufs, measure  # the same meters as everywhere else
from .audio_io import SUPPORTED, load_audio, save_audio, to_2d  # file helpers
from .beat import match_channels  # mono vocal -> centred stereo, so it's measured as it plays in a mix
from .meters import THIRD_OCTAVES, loudness_range_lu, tonal_curve  # tonal-balance curve and Loudness Range

SEP_SR = 44100  # Demucs works at 44.1 kHz, so every song is converted to this rate

# The numbers we compare, with a plain name and how big a difference must be before we mention it.
# (key, label, unit, tolerance) - TUNE: tolerances are first guesses.
CHECKS = [
    ("gap_lu", "Vocal over beat", "LU", 1.0),  # how far the vocal sits above (+) or inside (-) the beat
    ("vocal_lra_lu", "Vocal loudness range", "LU", 2.0),  # how much the level moves (EBU LRA): small = steady
    ("vocal_brightness_hz", "Vocal brightness", "Hz", 250.0),  # spectral centre of gravity
    ("vocal_Body / mud", "Vocal body / mud (120-500 Hz)", "%", 8.0),  # low-mid weight
    ("vocal_Mids", "Vocal mids (500 Hz-2 kHz)", "%", 6.0),  # nasal / honky area
    ("vocal_Presence", "Vocal presence (2-5 kHz)", "%", 3.0),  # where words are understood
    ("vocal_Sibilance", "Vocal sibilance (5-10 kHz)", "%", 3.0),  # "s" and "t" sounds
    ("vocal_Air", "Vocal air (10 kHz+)", "%", 1.0),  # sparkle
    ("beat_Rumble", "Beat low end (below 120 Hz)", "%", 10.0),  # how 808-heavy the beat is
    ("beat_brightness_hz", "Beat brightness", "Hz", 300.0),  # dark vs. bright beat
]


def separate(song: np.ndarray, model=None) -> tuple[np.ndarray, np.ndarray]:
    """Split a finished song (at 44.1 kHz) into (vocal, beat). The beat = everything that isn't vocal."""
    import torch  # imported here, so the rest of VocalPilot still works without the big torch import
    from demucs.apply import apply_model  # runs the separator over the song in chunks
    from demucs.pretrained import get_model  # downloads/loads the pretrained model

    model = model or get_model("htdemucs")  # the standard Demucs v4 model (vocals, drums, bass, other)
    model.eval()  # inference mode: no training behaviour
    stereo = to_2d(song)  # standard (channels, samples) shape
    if stereo.shape[0] == 1:  # a mono song...
        stereo = np.repeat(stereo, 2, axis=0)  # ...becomes centred stereo (Demucs expects 2 channels)
    wav = torch.from_numpy(stereo[:2].astype(np.float32))  # numpy -> torch tensor, max 2 channels
    ref = wav.mean(0)  # mono version, used to normalise the level like Demucs' own tool does
    mean, std = ref.mean(), ref.std() + 1e-8  # level statistics (the +1e-8 avoids dividing by zero)
    devices = ["mps", "cpu"] if torch.backends.mps.is_available() else ["cpu"]  # the M1 GPU is ~2x faster
    for device in devices:  # try the GPU first, fall back to the CPU if it fails
        try:  # some torch versions miss an operation on the M1 GPU
            with torch.no_grad():  # no gradients needed: we only listen, we don't train
                out = apply_model(  # separate; shifts=0 = no random offset, so every run gives the same numbers
                    model, ((wav - mean) / std)[None], shifts=0, split=True, overlap=0.25, device=device, progress=False
                )[0].cpu()  # back to normal memory
            break  # success: stop trying
        except RuntimeError:  # this device failed...
            if device == devices[-1]:  # ...and it was the last option
                raise  # give up with the real error
    out = out * std + mean  # undo the normalisation, back to the song's real level
    vocal = out[model.sources.index("vocals")].numpy()  # the vocal stem
    beat = stereo[:2] - vocal  # everything else = the beat (song minus vocal, so nothing is lost)
    return vocal.astype(np.float32), beat.astype(np.float32)  # (vocal, beat)


def measure_pair(vocal: np.ndarray, beat: np.ndarray, sr: int) -> dict[str, float]:
    """Measure a vocal and its beat; return one flat dictionary of numbers."""
    vocal, beat = match_channels(to_2d(vocal), to_2d(beat))  # same channel layout (a mono file measures ~3 dB too quiet)
    v, b = measure(vocal, sr), measure(beat, sr)  # full meters on both
    row = {  # the headline numbers
        "vocal_lufs": v.lufs,  # vocal loudness
        "beat_lufs": b.lufs,  # beat loudness
        "gap_lu": v.lufs - b.lufs,  # how far the vocal sits above the beat (the key balance number)
        "vocal_crest_db": v.crest_db,  # vocal peak-to-average (inflated by gaps, so LRA is the main dynamics number)
        "vocal_lra_lu": loudness_range_lu(vocal, sr),  # vocal macro-dynamics (EBU Tech 3342)
        "beat_lra_lu": loudness_range_lu(beat, sr),  # beat macro-dynamics
        "vocal_brightness_hz": v.brightness_hz,  # vocal tone
        "beat_brightness_hz": b.brightness_hz,  # beat tone
    }
    row.update({f"vocal_{k}": val for k, val in v.bands_pct.items()})  # vocal tonal balance per band
    row.update({f"beat_{k}": val for k, val in b.bands_pct.items()})  # beat tonal balance per band
    return {k: float(val) for k, val in row.items()}  # plain floats, so JSON can save them


def curves_pair(vocal: np.ndarray, beat: np.ndarray, sr: int) -> dict[str, list[float]]:
    """Tonal-balance curves (dB per 1/3 octave) of a vocal and its beat."""
    return {"vocal": tonal_curve(vocal, sr).tolist(), "beat": tonal_curve(beat, sr).tolist()}  # lists, for JSON


def analyse_song(path: Path, stems_dir: Path, model=None) -> tuple[dict[str, float], dict[str, list[float]]]:
    """Split (or reuse saved stems) and measure one reference song. Returns (numbers, curves)."""
    v_path = stems_dir / f"{path.stem}_vocals.wav"  # where this song's vocal stem is saved
    b_path = stems_dir / f"{path.stem}_beat.wav"  # where this song's beat stem is saved
    if v_path.exists() and b_path.exists():  # split before: reuse, it's much faster
        vocal, sr = load_audio(v_path)  # saved vocal stem
        beat, _ = load_audio(b_path)  # saved beat stem
    else:  # first time: split the song
        song, sr = load_audio(path, target_sr=SEP_SR)  # read and convert to 44.1 kHz
        vocal, beat = separate(song, model)  # the slow part (~1-2 minutes)
        stems_dir.mkdir(parents=True, exist_ok=True)  # make the stems folder if needed
        save_audio(v_path, vocal, sr)  # keep the vocal stem (you can listen to it too)
        save_audio(b_path, beat, sr)  # keep the beat stem
    return measure_pair(vocal, beat, sr), curves_pair(vocal, beat, sr)  # the numbers and curves for this song


def build_profile(rows: dict[str, dict[str, float]]) -> dict[str, float]:
    """The target sound: the median of every number over all references (one odd song can't skew it)."""
    keys = next(iter(rows.values())).keys()  # the measurement names, from the first song
    profile = {}  # result
    for k in keys:  # one number at a time
        vals = np.array([r[k] for r in rows.values()], dtype=float)  # this number for every song
        vals = vals[np.isfinite(vals)]  # skip unmeasurable values (e.g. a silent stem)
        profile[k] = float(np.median(vals)) if vals.size else float("nan")  # the middle value
    return profile  # one target number per measurement


def median_curves(curves: dict[str, dict[str, list[float]]]) -> dict[str, list[float]]:
    """Median tonal curve over all references, per band (the target tone)."""
    out = {"freqs": THIRD_OCTAVES.tolist()}  # band centres, so the file explains itself
    for part in ("vocal", "beat"):  # one target curve for vocals, one for beats
        stack = np.array([c[part] for c in curves.values()], dtype=float)  # songs x bands
        with np.errstate(all="ignore"):  # all-NaN bands give a harmless warning
            out[part] = np.nanmedian(stack, axis=0).tolist()  # middle value per band
    return out  # {"freqs": [...], "vocal": [...], "beat": [...]}


def tone_notes(mine: list[float], target: list[float], tol_db: float = 2.0) -> list[str]:
    """Plain words for big tonal differences, per octave (e.g. 'about 3 dB more around 250 Hz')."""
    from .match import smooth_curve  # same smoothing as the matching EQ

    diff = smooth_curve(np.array(mine, float), 1.0) - smooth_curve(np.array(target, float), 1.0)  # yours minus target
    notes = []  # one sentence per region
    for fc in (125, 250, 500, 1000, 2000, 4000, 8000, 16000):  # one check per octave
        i = int(np.argmin(np.abs(THIRD_OCTAVES - fc)))  # nearest band
        if np.isfinite(diff[i]) and abs(diff[i]) > tol_db:  # a real difference
            where = f"{fc / 1000:g} kHz" if fc >= 1000 else f"{fc} Hz"  # readable frequency
            more = "more" if diff[i] > 0 else "less"  # direction
            notes.append(f"Vocal tone: about {abs(diff[i]):.1f} dB {more} around {where} than the references.")  # note
    return notes  # may be empty


def compare(mine: dict[str, float], profile: dict[str, float]) -> list[str]:
    """Plain-language notes on where your mix differs from the references."""
    notes = []  # one sentence per real difference
    for key, label, unit, tol in CHECKS:  # walk through the checks
        diff = mine.get(key, np.nan) - profile.get(key, np.nan)  # yours minus the target
        if not np.isfinite(diff) or abs(diff) <= tol:  # close enough (or not measurable)
            continue  # nothing to say
        more = "higher" if diff > 0 else "lower"  # direction of the difference
        notes.append(f"{label}: yours is {abs(diff):.1f} {unit} {more} than the references.")  # the note
    return notes or ["Your mix is within the tolerance of the references on every check."]  # all good


def print_table(rows: dict[str, dict[str, float]], profile: dict[str, float], mine: dict | None = None) -> None:
    """Print the main numbers per song, the target, and (optionally) your mix."""
    cols = [(k, label, unit) for k, label, unit, _ in CHECKS]  # which numbers to show
    print("\n" + " | ".join(["Song".ljust(24)] + [f"{label} ({unit})" for _, label, unit in cols]))  # header
    for name, r in rows.items():  # one line per reference song
        print(" | ".join([name[:24].ljust(24)] + [f"{r[k]:.1f}" for k, _, _ in cols]))  # its numbers
    print(" | ".join(["TARGET (median)".ljust(24)] + [f"{profile[k]:.1f}" for k, _, _ in cols]))  # the target
    if mine is not None:  # a mix to compare
        print(" | ".join(["YOUR MIX".ljust(24)] + [f"{mine[k]:.1f}" for k, _, _ in cols]))  # your numbers


def main() -> None:
    """Terminal entry point: analyse a folder of references, optionally compare a mix."""
    args = sys.argv[1:]  # what was typed after the command
    if not args:  # we need at least the folder
        print("Usage: uv run python -m vocalpilot.reference <references folder> [--compare vocal.wav beat.wav]")  # help
        sys.exit(1)  # exit with an error code
    folder = Path(args[0])  # the references folder
    songs = sorted(p for p in folder.iterdir() if p.suffix.lower() in SUPPORTED)  # every audio file in it
    if not songs:  # empty folder
        print(f"No audio files in {folder}. Supported: {sorted(SUPPORTED)}")  # explain
        sys.exit(1)  # exit with an error code

    from demucs.pretrained import get_model  # load the separator once, reuse it for every song

    model = get_model("htdemucs")  # downloads ~80 MB the first time
    rows, curves = {}, {}  # song name -> its numbers / its tonal curves
    for i, song in enumerate(songs, 1):  # one song at a time
        print(f"[{i}/{len(songs)}] {song.name} ...", flush=True)  # progress, so you know it's working
        rows[song.stem], curves[song.stem] = analyse_song(song, folder / "stems", model)  # split + measure
    profile = build_profile(rows)  # the target numbers
    target_curves = median_curves(curves)  # the target tone
    (folder / "profile.json").write_text(  # save everything for match.py, beat.py and (later) the Critic
        json.dumps({"songs": rows, "target": profile, "curves": target_curves, "song_curves": curves}, indent=2)
    )

    mine, my_curves = None, None  # no comparison unless asked
    if "--compare" in args:  # compare your own vocal + beat
        i = args.index("--compare")  # where the switch is
        vocal, sr = load_audio(args[i + 1])  # your (mixed) vocal
        beat, beat_sr = load_audio(args[i + 2], target_sr=sr)  # its beat, at the same sample rate
        n = min(vocal.shape[1], beat.shape[1])  # same length for both
        mine = measure_pair(vocal[:, :n], beat[:, :n], sr)  # your numbers, measured the same way
        my_curves = curves_pair(vocal[:, :n], beat[:, :n], sr)  # your tonal curves

    print_table(rows, profile, mine)  # show everything
    print(f"\nTarget saved to {folder / 'profile.json'}")  # where the profile went
    if mine is not None:  # explain the differences
        print("\nYour mix vs. the references:")  # heading
        tone = tone_notes(my_curves["vocal"], target_curves["vocal"])  # tonal differences
        numbers = compare(mine, profile)  # level / dynamics / brightness differences
        if tone and "within the tolerance" in numbers[0]:  # don't say "all good" when the tone differs
            numbers = []  # drop the all-good sentence
        notes = tone + numbers  # everything to say
        for note in notes:  # one note per difference
            print(f"- {note}")  # bullet


if __name__ == "__main__":  # only when run from the terminal
    main()  # start
