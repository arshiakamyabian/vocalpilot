"""Build the demo songs for the website from samples/songs/<song>/ (vocal stems + beat).

Run it once (and again after changing the chain):
    uv run python -m vocalpilot.web.demo
Each demo is mixed with the engine and saved in web_runs/demo/<song>/ (audio + report.json).
"""

import json  # write the demo list
import sys  # optional: only some songs
import time  # how long each song took

from ..engine import mix  # the engine
from ..session import load_session  # read a stems folder
from .server import RUNS, ROOT, save_result  # where demos go; how results are saved

SONGS = ROOT / "samples" / "songs"  # the session folders


def build(only: list[str] | None = None) -> list[str]:
    """Mix every song folder (or only the given ones) into a demo. Returns the demo slugs."""
    folders = sorted(p for p in SONGS.iterdir() if p.is_dir()) if SONGS.exists() else []  # song folders
    slugs = []  # built demos
    for folder in folders:  # one song at a time
        if only and folder.name not in only:  # not asked for
            slugs.append(folder.name)  # keep it in the list (built before)
            continue  # skip mixing
        start = time.time()  # stopwatch
        tracks, beat, sr, beat_name = load_session(folder)  # stems + beat
        result = mix(tracks, sr, beat=beat)  # VocalPilot's own choices (no add-ons)
        title = folder.name.replace("-", " ").title()  # "dooste-man" -> "Dooste Man"
        save_result(result, RUNS / "demo" / folder.name, title, f"/media/demo/{folder.name}")  # audio + report
        slugs.append(folder.name)  # done
        print(f"{title}: {len(tracks)} vocal tracks over {beat_name}, mixed in {time.time() - start:.0f} s")  # progress
    (RUNS / "demo").mkdir(parents=True, exist_ok=True)  # make sure the folder exists
    (RUNS / "demo" / "index.json").write_text(json.dumps(slugs))  # the list the server reads
    return slugs  # for the caller


if __name__ == "__main__":  # only when run from the terminal
    build(sys.argv[1:] or None)  # all songs, or only the ones named after the command
