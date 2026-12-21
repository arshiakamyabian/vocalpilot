"""Build the PUBLIC online showcase (a static website for Vercel) without any private audio.

    uv run python -m vocalpilot.web.public_site            # builds web_runs/site/
    uv run python -m vocalpilot.web.public_site --publish  # puts it online: GitHub Pages (gh-pages branch)

What is different from the local website:
  * Demo songs: open-licence MUSDB18 7-second excerpts (CC BY 4.0), never Arshia's own songs.
    Each demo = a vocal damaged on purpose (vocalpilot.data.degrade) mixed by VocalPilot over that song's own
    instrumental (drums + bass + other stems). RAW = the damaged vocal over the instrumental.
  * No Python server online: the API answers are saved as JSON files, and the Studio says it runs locally.
"""

import json  # API answers as files
import shutil  # copy files and folders
import subprocess  # ffmpeg for the instrumental
import tempfile  # temporary files
import time  # timing
import zipfile  # read the stems zip
from pathlib import Path  # file paths

import soundfile as sf  # read WAV

from ..audio_io import load_audio  # read audio
from ..data.degrade import describe_damage  # plain-language damage list
from ..data.download import ROOT as DATA  # <project>/data
from ..engine import mix  # the engine
from .server import RUNS, STATIC, save_result, status  # shared website pieces

SITE = RUNS / "site"  # the static website goes here (ignored by git)
STEMS_ZIP = DATA / "downloads" / "musdb18-7" / "MUSDB18-7-STEMS.zip"  # from vocalpilot.data.download
DATASET = DATA / "datasets" / "musdb18-7"  # from vocalpilot.data.build
DEMO_SONGS = [  # rap first (closest to VocalPilot's target genre), then a sung example
    "M.E.R.C. Music - Knockout",
    "Little Chicago's Finest - My Own",
    "Speak Softly - Broken Man",
]
CREDIT = "MUSDB18 7-second excerpt (Rafii et al., SigSep), CC BY 4.0"  # licence attribution shown on the page


def instrumental(song: str, zip_path: Path = STEMS_ZIP) -> tuple:
    """The song's instrumental = drums + bass + other stems summed (streams 1-3 of the .stem.mp4)."""
    with zipfile.ZipFile(zip_path) as z, tempfile.TemporaryDirectory() as tmp:  # open the zip; private temp folder
        name = next(n for n in z.namelist() if n.endswith(f"/{song}.stem.mp4"))  # the song's stems file
        stems = Path(tmp) / "song.stem.mp4"  # copy it out
        stems.write_bytes(z.read(name))
        out = Path(tmp) / "inst.wav"  # the instrumental
        cmd = ["ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(stems),  # read the stems
               "-filter_complex", "[0:1][0:2][0:3]amix=inputs=3:normalize=0",  # add the three (no level change)
               "-c:a", "pcm_f32le", str(out)]  # float WAV (no clipping)
        subprocess.run(cmd, check=True)  # run ffmpeg
        return load_audio(out)  # (audio, sr)


def pick_pair(song: str) -> dict:
    """The song's fixed test/val pair with the most kinds of damage (most to fix = clearest demo)."""
    rows = [json.loads(line) for line in (DATASET / "manifest.jsonl").read_text().splitlines()]  # every example
    pairs = [r for r in rows if r["song"] == song and r["damaged"]]  # this song's fixed pairs
    kinds = lambda r: sum(r["params"][k] is not None for k in ("boom", "mud", "dull", "air", "sib", "ride"))  # noqa: E731
    return max(pairs, key=lambda r: (kinds(r), r["id"]))  # the most damaged one


def build_demos(songs: list[str] = DEMO_SONGS) -> list[dict]:
    """Mix each demo with the engine and save it into SITE/media/demo/<slug>/. Returns the reports."""
    reports = []  # for the page
    for song in songs:  # one at a time
        start = time.time()  # stopwatch
        pair = pick_pair(song)  # which damaged version
        vocal, sr = sf.read(str(DATASET / pair["damaged"]), dtype="float32", always_2d=True)  # damaged vocal
        beat, beat_sr = instrumental(song)  # its own instrumental
        assert beat_sr == sr, f"{song}: sample rates differ"  # both 44.1 kHz in MUSDB
        result = mix({"vocal": vocal.T}, sr, beat=beat)  # VocalPilot's own choices
        slug = pair["id"].split("__")[0]  # e.g. m-e-r-c-music-knockout
        artist, _, title = song.partition(" - ")  # "Artist - Title"
        report = save_result(result, SITE / "media" / "demo" / slug, f"{title} · {artist}", f"/media/demo/{slug}")
        report.update({"slug": slug, "credit": CREDIT, "damage": describe_damage(pair["params"])})  # extra info
        (SITE / "media" / "demo" / slug / "report.json").write_text(json.dumps(report, indent=1))  # save again
        reports.append(report)  # keep
        print(f"{song}: mixed in {time.time() - start:.1f} s")  # progress
    return reports  # all demos


def public_status() -> dict:
    """The local status, marked as the static showcase, with no names of private songs."""
    st = status()  # same honest status as the local site
    st["mode"] = "static"  # the page switches the Studio off
    for src in st.get("data", {}).get("sources", []):  # data sources list
        if src["name"].startswith("Own recordings"):  # private songs: count only, no names
            src["detail"] = "Never used for training · English + Farsi · private, not online"
    return st


def export(demos: list[dict]) -> Path:
    """Write the static site: page files, API answers as JSON, example audio, Vercel settings."""
    for f in ("index.html", "style.css", "app.js"):  # the page itself
        shutil.copy2(STATIC / f, SITE / f)
    api = SITE / "api"  # API answers
    api.mkdir(parents=True, exist_ok=True)

    def answer(name: str, data) -> None:  # save one API answer
        text = json.dumps(data).replace('"/media/', '"media/')  # relative audio links (site may live in a subfolder)
        (api / name).write_text(text)  # api/status: the exact URL the page asks for (GitHub Pages: no rewrites)
        (api / f"{name}.json").write_text(text)  # api/status.json: same answer, for hosts that rewrite (Vercel)

    answer("status", public_status())  # status
    answer("demos", demos)  # the demo songs
    examples = RUNS / "examples"  # training pairs (built by vocalpilot.data.examples; MUSDB, CC BY 4.0)
    index = json.loads((examples / "index.json").read_text()) if (examples / "index.json").exists() else []
    if examples.exists():  # copy their audio
        shutil.copytree(examples, SITE / "media" / "examples", dirs_exist_ok=True)
    answer("examples", index)  # the list
    (SITE / ".nojekyll").write_text("")  # GitHub Pages: serve files as they are (no Jekyll processing)
    vercel = {  # the same URLs the local server answers, pointed at the files
        "cleanUrls": False,
        "rewrites": [{"source": f"/api/{n}", "destination": f"/api/{n}.json"} for n in ("status", "demos", "examples")],
        "headers": [{"source": "/(.*)\\.(html|js|css|json)", "headers": [{"key": "Cache-Control", "value": "no-cache"}]}],
    }
    (SITE / "vercel.json").write_text(json.dumps(vercel, indent=1))  # Vercel reads this
    return SITE  # where it is


REPO_URL = "https://github.com/arshiakamyabian/vocalpilot.git"  # where the showcase is published
PAGES_URL = "https://arshiakamyabian.github.io/vocalpilot/"  # its free public address


def publish(site: Path = SITE) -> str:
    """Push the built site to the repo's gh-pages branch (GitHub Pages serves that branch). Returns the address.

    The branch holds ONLY the built site and is replaced on every publish (it is an output, like a printout)."""
    git = lambda *args: subprocess.run(["git", "-C", str(site), *args], check=True, capture_output=True, text=True)  # noqa: E731
    if not (site / ".git").exists():  # first publish: make the site folder its own small repo
        git("init", "-q", "-b", "gh-pages")
    project = Path(__file__).resolve().parents[2]  # the main repo: reuse its (private noreply) commit identity
    for key in ("user.name", "user.email"):
        value = subprocess.run(["git", "-C", str(project), "config", key], capture_output=True, text=True).stdout.strip()
        if value:
            git("config", key, value)
    git("add", "-A")  # every file of the build
    if git("status", "--porcelain").stdout.strip():  # something changed since the last publish
        git("commit", "-q", "-m", f"Showcase build {time.strftime('%Y-%m-%d %H:%M')}")
    git("push", "-q", "--force", REPO_URL, "gh-pages")  # replace the published build
    return PAGES_URL  # where it appears (a minute later)


def main() -> None:
    import argparse  # command-line options

    parser = argparse.ArgumentParser(description="Build (and optionally publish) the public VocalPilot showcase")
    parser.add_argument("--publish", action="store_true", help="push the build to GitHub Pages")  # go online
    args = parser.parse_args()  # read the options
    if SITE.exists():  # an older build (made by this script)
        for p in SITE.iterdir():  # clear it, but keep the publishing history (.git) and any Vercel link
            if p.name not in (".git", ".vercel"):
                shutil.rmtree(p) if p.is_dir() else p.unlink()
    SITE.mkdir(parents=True, exist_ok=True)  # make it
    out = export(build_demos())  # build demos, then the site
    print(f"static site ready: {out}")  # where it is
    if args.publish:  # put it online
        print(f"published: {publish(out)}")  # the address


if __name__ == "__main__":  # only when run from the terminal
    main()  # start
