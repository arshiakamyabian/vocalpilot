"""Tests for the engine API and the local website server (FastAPI TestClient: no real network)."""

import io  # in-memory files for uploads
import time  # waiting for the mixing job

import numpy as np  # array math
import pytest  # skips and approx
import soundfile as sf  # WAV bytes

from vocalpilot.engine import Addons, describe, mix  # the engine

SR = 44100  # sample rate


def voice(seconds: float = 6.0, seed: int = 0) -> np.ndarray:
    """Voice-like test signal with short pauses (so the meters see singing and gaps)."""
    t = np.arange(int(SR * seconds)) / SR  # sample times
    tone = sum(0.2 / k * np.sin(2 * np.pi * 180 * k * t) for k in range(1, 10))  # harmonics
    hiss = np.random.default_rng(seed).normal(0, 0.01, t.size)  # breath
    words = (np.sin(2 * np.pi * 1.5 * t) > -0.6).astype(float)  # on/off like words
    return ((tone + hiss) * words).astype(np.float32)[np.newaxis, :]  # (1, samples)


def beat(seconds: float = 6.0) -> np.ndarray:
    """A simple 120 BPM kick + hat pattern in stereo."""
    t = np.arange(int(SR * seconds)) / SR  # sample times
    kick = np.sin(2 * np.pi * 55 * t) * np.exp(-((t % 0.5) * 12))  # a kick every half second
    hat = np.random.default_rng(1).normal(0, 0.05, t.size) * np.exp(-((t % 0.25) * 60))  # hats
    return np.stack([kick + hat, kick + hat]).astype(np.float32) * 0.5  # stereo


def test_addons_are_clipped_to_range():
    a = Addons.from_dict({"space": 3, "echo": -5, "presence": 0.5})  # out-of-range values
    assert (a.space, a.echo, a.presence, a.width) == (1.0, -1.0, 0.5, 0.0)  # clipped, missing = 0


def test_mix_with_beat_and_report():
    result = mix({"lead": voice()}, SR, beat=beat(), addons={"space": 0.3})  # the whole engine
    assert result.after.shape[-1] == result.before.shape[-1]  # same length A/B
    report = describe(result)  # what the website shows
    assert report["info"]["has_beat"] is True  # beat was used
    assert set(report["metrics"]) == {"before", "after"}  # both measured
    assert len(report["curves"]["freqs"]) == len(report["curves"]["after"])  # chart data lines up
    assert report["steps"]  # plain-language explanation exists


def test_mix_refuses_silent_vocals():
    with pytest.raises(ValueError, match="No singing"):  # a clear message instead of a crash
        mix({"lead": np.zeros((1, SR * 3), np.float32)}, SR)


@pytest.fixture()
def client(tmp_path, monkeypatch):
    """The website with its output folders moved into a temporary folder."""
    from fastapi.testclient import TestClient  # in-process HTTP client

    from vocalpilot.web import server  # the app

    monkeypatch.setattr(server, "RUNS", tmp_path / "web_runs")  # jobs and media go here
    monkeypatch.setattr(server, "DATA_STATUS", tmp_path / "status.json")  # no data status yet
    monkeypatch.setattr(server, "CHECKPOINTS", tmp_path / "checkpoints")  # no trained model
    return TestClient(server.app)


def test_status_is_honest(client):
    s = client.get("/api/status").json()  # ask
    assert s["engine"]["state"] == "live"  # the rule-based engine works
    assert s["model"]["state"] == "awaiting_gpu"  # no checkpoint = not trained yet
    assert s["critic"]["state"] == "planned"  # not built yet


def test_page_and_static_files(client):
    page = client.get("/")  # the website
    assert page.status_code == 200 and "VOCALPILOT" in page.text  # it is our page
    assert page.headers["cache-control"] == "no-cache"  # never served stale
    assert client.get("/app.js").status_code == 200  # the script exists


def test_media_cannot_escape_web_runs(client):
    assert client.get("/media/../pyproject.toml").status_code == 404  # no reading outside web_runs
    assert client.get("/media/%2e%2e/%2e%2e/pyproject.toml").status_code == 404  # encoded dots too


def test_mix_job_end_to_end(client):
    def wav_bytes(audio: np.ndarray) -> bytes:  # audio -> WAV file in memory
        buf = io.BytesIO()
        sf.write(buf, audio.T, SR, format="WAV")
        return buf.getvalue()

    files = [("vocals", ("lead.wav", wav_bytes(voice()), "audio/wav")), ("beat", ("beat.wav", wav_bytes(beat()), "audio/wav"))]
    job_id = client.post("/api/mix", files=files, data={"addons": '{"echo": -1}', "glue": "true"}).json()["job_id"]  # start
    for _ in range(240):  # wait up to about 2 minutes
        job = client.get(f"/api/jobs/{job_id}").json()  # ask
        if job["status"] in ("done", "error"):  # finished
            break
        time.sleep(0.5)
    assert job["status"] == "done", job.get("error")  # it worked
    report = job["report"]  # the result
    for url in report["audio"].values():  # every audio link works
        assert client.get(url).status_code == 200
    assert report["ab_lufs"] < 0  # the A/B loudness is reported


def test_bad_addons_json_is_refused(client):
    files = [("vocals", ("lead.wav", b"RIFF", "audio/wav"))]  # content does not matter here
    r = client.post("/api/mix", files=files, data={"addons": "{not json"})  # broken knobs
    assert r.status_code == 400  # refused with a reason


def test_public_status_hides_private_songs(tmp_path, monkeypatch):
    """The online showcase is marked static and never names the private songs."""
    import json  # write a fake data status

    from vocalpilot.web import public_site, server  # what we test

    status_file = tmp_path / "status.json"  # a data status that names private songs
    status_file.write_text(json.dumps({"sources": [{"name": "Own recordings · locked test set", "detail": "away, dooste-man"}]}))
    monkeypatch.setattr(server, "DATA_STATUS", status_file)  # use it
    st = public_site.public_status()  # what goes online
    assert st["mode"] == "static"  # the Studio switches itself off
    assert "away" not in json.dumps(st) and "dooste" not in json.dumps(st)  # no private names
