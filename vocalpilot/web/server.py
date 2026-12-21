"""VocalPilot website: a small local web server around the engine.

Start it:
    uv run python -m vocalpilot.web.server
then open http://localhost:8000 in the browser.

What it serves:
    /                 the page (static/index.html, style.css, app.js)
    /api/status       what is live today (engine), what waits for training (model), the data status
    /api/demos        the prepared demo songs (build them with: uv run python -m vocalpilot.web.demo)
    /api/mix          upload vocal track(s) + an optional beat -> a mixing job
    /api/jobs/<id>    the job's progress and, when done, its report and audio links
    /media/<path>     the audio files the jobs and demos wrote
"""

import json  # read/write the reports
import shutil  # copy uploads
import threading  # a lock so two requests don't edit the job list at once
import time  # timestamps for the jobs
import uuid  # unique job ids
from concurrent.futures import ThreadPoolExecutor  # run mixing jobs in the background
from pathlib import Path  # file paths

import numpy as np  # array math
from fastapi import FastAPI, File, Form, HTTPException, UploadFile  # the web framework
from fastapi.responses import FileResponse  # send audio files
from fastapi.staticfiles import StaticFiles  # serve the page's files

from ..analyze import loudness_lufs  # loudness meter
from ..audio_io import load_audio, resample, save_mp3  # file helpers
from ..engine import MixResult, describe, mix  # the VocalPilot engine

ROOT = Path(__file__).resolve().parents[2]  # the project folder (vocalpilot/web/server.py -> project)
RUNS = ROOT / "web_runs"  # where jobs and demos write their files (ignored by git)
STATIC = Path(__file__).parent / "static"  # the page's HTML/CSS/JS
DATA_STATUS = ROOT / "data" / "status.json"  # written by the data pipeline (vocalpilot/data)
CHECKPOINTS = ROOT / "runs" / "checkpoints"  # where trained models will be saved (Phase 4, on TRUBA)

app = FastAPI(title="VocalPilot", docs_url=None, redoc_url=None)  # the web app (no auto-docs page needed)


@app.middleware("http")
async def always_fresh(request, call_next):
    """Make the browser re-check the page files every time, so a changed app.js/style.css is never served stale."""
    response = await call_next(request)  # let FastAPI answer first
    if not request.url.path.startswith("/media/"):  # audio files may be cached; the page's own files may not
        response.headers["Cache-Control"] = "no-cache"  # "ask the server before reusing your copy"
    return response  # send it
JOBS: dict[str, dict] = {}  # job id -> its status and results
LOCK = threading.Lock()  # protects JOBS
POOL = ThreadPoolExecutor(max_workers=1)  # ONE mix at a time: an 8 GB laptop can't do two songs at once


def encode(audio: np.ndarray, sr: int, path_no_ext: Path) -> str:
    """Save audio for the browser (MP3, or WAV without ffmpeg). Returns the file name."""
    return save_mp3(path_no_ext, audio, sr).name  # shared helper in audio_io


def save_result(result: MixResult, folder: Path, title: str, url_base: str) -> dict:
    """Write a mix's audio + report into `folder`; return the report (with audio links) for the page."""
    folder.mkdir(parents=True, exist_ok=True)  # make the folder
    names = {  # the three versions the page plays
        "before": encode(result.before, result.sr, folder / "before"),  # raw vocals, same loudness as after
        "after": encode(result.after_ab, result.sr, folder / "after"),  # VocalPilot, same loudness as before
        "vocals": encode(result.vocals, result.sr, folder / "vocals"),  # the processed vocals alone
    }
    report = describe(result)  # numbers, curves and the explanation
    report["title"] = title  # shown on the page
    report["ab_lufs"] = round(loudness_lufs(result.before, result.sr), 1)  # the A/B pair's common loudness
    report["audio"] = {k: f"{url_base}/{v}" for k, v in names.items()}  # links the page can load
    (folder / "report.json").write_text(json.dumps(report, indent=1))  # keep it on disk too
    return report  # for the API


def set_job(job_id: str, **fields) -> None:
    """Update a job's status safely."""
    with LOCK:  # one writer at a time
        JOBS[job_id].update(fields)  # change only the given fields


def run_job(job_id: str, folder: Path, vocal_paths: list[Path], beat_path: Path | None, addons: dict, glue: bool) -> None:
    """The background work of one /api/mix request."""
    try:  # any error is reported to the page instead of crashing the server
        set_job(job_id, status="running", stage="Reading audio")  # tell the page
        first, sr = load_audio(vocal_paths[0])  # the first vocal decides the sample rate
        tracks = {vocal_paths[0].stem: first}  # name -> audio
        for p in vocal_paths[1:]:  # the other vocal tracks
            tracks[p.stem] = load_audio(p, target_sr=sr)[0]  # same sample rate
        beat = None  # no beat unless uploaded
        if beat_path is not None:  # a beat was uploaded
            beat, beat_sr = load_audio(beat_path)  # read it
            beat = resample(beat, beat_sr, sr) if beat_sr != sr else beat  # same sample rate
        set_job(job_id, stage="Mixing (measuring, chain, glue, balance)")  # tell the page
        result = mix(tracks, sr, beat=beat, addons=addons, glue_on=glue)  # THE ENGINE
        set_job(job_id, stage="Encoding audio")  # tell the page
        report = save_result(result, folder, "Your session", f"/media/jobs/{job_id}")  # write files
        set_job(job_id, status="done", stage="Done", report=report, finished=time.time())  # finished
    except Exception as exc:  # anything went wrong
        set_job(job_id, status="error", stage="Error", error=str(exc), finished=time.time())  # explain it


@app.get("/api/status")
def status() -> dict:
    """What is real today: the engine is live; the model waits for GPU training; the data pipeline's state."""
    data = json.loads(DATA_STATUS.read_text()) if DATA_STATUS.exists() else {}  # written by vocalpilot/data
    trained = sorted(CHECKPOINTS.glob("*.pt")) if CHECKPOINTS.exists() else []  # any trained model files?
    return {
        "mode": "local",  # the full local site (the online showcase says "static")
        "engine": {"state": "live", "label": "Rule-based vocal chain (thesis baseline)"},  # works today
        "model": {  # the AI part
            "state": "trained" if trained else "awaiting_gpu",  # honest status
            "label": "Ear (CLAP) + Brain (parameter predictor)",  # what it is
            "checkpoints": [p.name for p in trained],  # files, if any
        },
        "critic": {"state": "planned", "label": "Critic agent: measure, correct, re-measure"},  # Phase 4-5
        "data": data,  # dataset numbers
    }


@app.get("/api/demos")
def demos() -> list[dict]:
    """The prepared demo songs (reports with audio links)."""
    index = RUNS / "demo" / "index.json"  # written by vocalpilot.web.demo
    if not index.exists():  # not built yet
        return []  # no demos
    out = []  # the reports
    for slug in json.loads(index.read_text()):  # each demo folder
        report_file = RUNS / "demo" / slug / "report.json"  # its report
        if report_file.exists():  # skip half-built demos
            out.append({"slug": slug, **json.loads(report_file.read_text())})  # slug + report
    return out  # list for the page


@app.get("/api/examples")
def examples() -> list[dict]:
    """Training-pair examples (damaged vs. original vocal) written by the data pipeline, for the Research page."""
    index = RUNS / "examples" / "index.json"  # written by vocalpilot.data.examples
    return json.loads(index.read_text()) if index.exists() else []  # list or nothing


@app.post("/api/mix")
async def start_mix(
    vocals: list[UploadFile] = File(...),  # one or more vocal tracks
    beat: UploadFile | None = File(None),  # optional beat
    addons: str = Form("{}"),  # the four knobs as JSON text
    glue: bool = Form(True),  # glue on/off
) -> dict:
    """Receive the files, start a background mixing job, return its id."""
    job_id = uuid.uuid4().hex[:12]  # short unique id
    folder = RUNS / "jobs" / job_id  # this job's folder
    inputs = folder / "inputs"  # uploaded files go here
    inputs.mkdir(parents=True, exist_ok=True)  # make it

    def keep(upload: UploadFile, fallback: str) -> Path:  # save one upload safely
        name = Path(upload.filename or fallback).name or fallback  # file name only (never a path from the browser)
        target = inputs / name  # where it goes
        with target.open("wb") as f:  # write it
            shutil.copyfileobj(upload.file, f)  # stream the upload to disk
        return target  # its path

    vocal_paths = [keep(v, f"vocal{i}.wav") for i, v in enumerate(vocals, 1)]  # save every vocal
    beat_path = keep(beat, "beat.wav") if beat is not None and beat.filename else None  # save the beat, if any
    try:  # the knobs arrive as JSON text
        knobs = json.loads(addons) if addons else {}  # e.g. {"space": 0.3}
    except json.JSONDecodeError as exc:  # broken JSON
        raise HTTPException(400, f"addons must be JSON: {exc}")  # tell the page
    with LOCK:  # register the job
        JOBS[job_id] = {"id": job_id, "status": "queued", "stage": "Waiting", "created": time.time()}  # first state
    POOL.submit(run_job, job_id, folder, vocal_paths, beat_path, knobs, glue)  # start it in the background
    return {"job_id": job_id}  # the page polls /api/jobs/<id>


@app.get("/api/jobs/{job_id}")
def job(job_id: str) -> dict:
    """A job's status (and its report when done)."""
    with LOCK:  # read safely
        if job_id not in JOBS:  # unknown id
            raise HTTPException(404, "No such job")  # not found
        info = dict(JOBS[job_id])  # a copy
    info["elapsed"] = round((info.get("finished") or time.time()) - info["created"], 1)  # seconds so far
    return info  # for the page


@app.get("/media/{path:path}")
def media(path: str) -> FileResponse:
    """Serve a file from web_runs/ (and only from there)."""
    target = (RUNS / path).resolve()  # the real path
    if not target.is_relative_to(RUNS.resolve()) or not target.is_file():  # outside web_runs, or missing
        raise HTTPException(404, "Not found")  # refuse
    return FileResponse(target)  # send it


app.mount("/", StaticFiles(directory=STATIC, html=True), name="static")  # the page itself (mounted last)


def main() -> None:
    """Start the server on this computer only (http://localhost:8000)."""
    import uvicorn  # the web server program

    print("VocalPilot is running: open http://localhost:8000  (stop with Ctrl+C)")  # tell the user where
    uvicorn.run(app, host="127.0.0.1", port=8000, log_level="warning")  # localhost only: nobody else can reach it


if __name__ == "__main__":  # only when run from the terminal
    main()  # start
