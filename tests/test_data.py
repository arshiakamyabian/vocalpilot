"""Tests for the data pipeline: damage generator, split by song, segments, dataset build, PyTorch pairs."""

import json  # manifest lines

import numpy as np  # array math
import pytest  # approx comparisons
import soundfile as sf  # write fake vocal stems

from vocalpilot.data import build as build_mod  # dataset builder
from vocalpilot.data.degrade import apply_damage, describe_damage, random_params  # damage generator

SR = 44100  # sample rate for the fake audio


def voice(seconds: float, seed: int = 0, gaps: bool = False) -> np.ndarray:
    """A voice-like test signal (harmonics + breath noise), optionally with silent gaps."""
    t = np.arange(int(SR * seconds)) / SR  # sample times
    tone = sum(0.2 / k * np.sin(2 * np.pi * 200 * k * t) for k in range(1, 10))  # harmonics
    hiss = np.random.default_rng(seed).normal(0, 0.01, t.size)  # breath noise
    x = tone + hiss  # the "voice"
    if gaps:  # silence in the second half
        x[t > seconds / 2] = 0.0
    return x.astype(np.float32)[np.newaxis, :]  # (1, samples)


def test_same_params_same_damage():
    """Recorded settings must reproduce the damaged audio exactly (needed for fixed val/test pairs)."""
    x = voice(2.0)  # input
    params = random_params(np.random.default_rng(7))  # one set of settings
    a, b = apply_damage(x, SR, params), apply_damage(x, SR, params)  # apply twice
    assert np.array_equal(a, b)  # identical
    assert a.shape == x.shape  # same length and channels


def test_damage_changes_level_by_gain_only_when_nothing_else():
    """With every other damage off, the output is the input times the level error."""
    x = voice(1.0)  # input
    params = {"gain_db": -6.0, "boom": None, "mud": None, "dull": None, "air": None, "sib": None, "ride": None}
    y = apply_damage(x, SR, params)  # apply
    assert y == pytest.approx(x * 10 ** (-6 / 20), abs=1e-6)  # exactly -6 dB


def test_damage_descriptions_are_plain_language():
    params = random_params(np.random.default_rng(3))  # random settings
    lines = describe_damage(params)  # sentences
    assert lines[-1].startswith("Level:")  # the level is always listed last
    assert all(isinstance(s, str) and s for s in lines)  # non-empty text


def test_split_by_song_is_stable_and_respects_official_test():
    assert build_mod.split_of("Any Song", "test") == "test"  # official test stays test
    first = build_mod.split_of("Some Song", "train")  # decided by name only
    assert first == build_mod.split_of("Some Song", "train")  # same answer every time
    assert first in ("train", "val")  # never test


def test_segments_skip_silence():
    x = voice(12.0, gaps=True)  # voice in the first 6 s, silence after
    kept = build_mod.segments(x, SR, seconds=3.0)  # 3-second windows
    assert [n for n, _ in kept] == [0, 1]  # only the two windows with singing
    assert build_mod.segments(np.zeros((1, SR * 10), np.float32), SR, 3.0) == []  # silent stem: nothing


def test_build_dataset_end_to_end(tmp_path):
    """Fake stems -> build -> manifest with no song in two splits, normalised originals, fixed eval damage."""
    for split, names in {"train": [f"Train Song {i}" for i in range(12)], "test": ["Test Song A", "Test Song B"]}.items():
        for i, name in enumerate(names):  # write fake vocal stems
            folder = tmp_path / "sources" / "fake" / split / name
            folder.mkdir(parents=True)
            sf.write(str(folder / "vocals.wav"), voice(7.0, seed=i).T, SR)
    summary = build_mod.build("fake", root=tmp_path, seconds=6.0, eval_versions=2)  # build
    rows = [json.loads(line) for line in (tmp_path / "datasets" / "fake" / "manifest.jsonl").read_text().splitlines()]
    by_split = {s: {r["song"] for r in rows if r["split"] == s} for s in ("train", "val", "test")}  # songs per split
    assert by_split["test"] == {"Test Song A", "Test Song B"}  # official test songs
    assert not (by_split["train"] & by_split["val"])  # no song in two splits
    assert summary["songs"]["train"] + summary["songs"]["val"] == 12  # every training song used
    test_rows = [r for r in rows if r["split"] == "test"]  # fixed damaged versions
    assert len(test_rows) == 4 and all(r["damaged"] and r["params"] for r in test_rows)  # 2 songs x 2 versions
    clean, sr = sf.read(str(tmp_path / "datasets" / "fake" / rows[0]["clean"]), always_2d=True)  # an original
    from vocalpilot.analyze import loudness_lufs  # meter

    assert loudness_lufs(clean.T, sr) == pytest.approx(build_mod.TARGET_LUFS, abs=0.1)  # normalised


def test_vocal_pairs_give_matching_tensors(tmp_path):
    torch = pytest.importorskip("torch")  # PyTorch is installed (via demucs), skip otherwise
    from vocalpilot.data.pairs import VocalPairs, collate  # the dataset class

    for split, name in (("train", "Song One"), ("train", "Song Two"), ("test", "Song Three")):  # tiny dataset
        folder = tmp_path / "sources" / "fake" / split / name
        folder.mkdir(parents=True)
        sf.write(str(folder / "vocals.wav"), voice(7.0).T, SR)
    build_mod.build("fake", root=tmp_path, seconds=6.0)  # build it
    root = tmp_path / "datasets" / "fake"  # dataset folder
    test = VocalPairs(root, "test")  # fixed damage
    item = test[0]  # one pair
    assert item["damaged"].shape == item["clean"].shape == (1, 6 * SR)  # same shape, mono, 6 s
    batch = collate([test[0], test[1]])  # a batch of 2
    assert batch["damaged"].shape == (2, 1, 6 * SR) and batch["damaged"].dtype == torch.float32  # stacked
