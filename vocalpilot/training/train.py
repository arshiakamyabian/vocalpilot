"""Train VocalPilot: damaged vocal -> Ear -> Brain -> Hands -> compare with the original.

    # Mac, tiny test on the 7-second sample (CPU/MPS, a few minutes):
    uv run python -m vocalpilot.training.train --config configs/e2_frozen.json --data data/datasets/musdb18-7 --out runs/test
    # TRUBA (scripts/truba/train.sbatch does this for you):
    python -m vocalpilot.training.train --config configs/e2_frozen.json --data /tmp/musdb18hq --out $RUNS/... --seed 0

Who wrote what:
  * Claude (plumbing, done): options, config, seeds, device, data loaders, CSV log, checkpoints.
  * Arshia (>>> YOUR TURN <<<): build_model, the two losses, train_one_epoch, evaluate.
"""

import argparse  # command-line options
import csv  # the metrics log
import json  # config files
import random  # Python's random numbers (seeded for repeatable runs)
import time  # timing
from pathlib import Path  # file paths

import numpy as np  # array math
import torch  # deep learning
from torch.utils.data import DataLoader  # batches

from ..data.pairs import VocalPairs, collate  # (damaged, clean) pairs


# ---------- plumbing (Claude) ----------

def load_config(path: str | Path) -> dict:
    """Read an experiment config (JSON). Every run saves a copy next to its results."""
    return json.loads(Path(path).read_text())  # e.g. {"ear": {...}, "brain": {...}, "train": {...}}


def set_seed(seed: int) -> None:
    """Same seed -> same random choices -> a run can be repeated exactly (needed for 3-seed experiments)."""
    random.seed(seed)  # Python
    np.random.seed(seed)  # NumPy
    torch.manual_seed(seed)  # PyTorch (CPU and GPU)


def pick_device() -> torch.device:
    """GPU on TRUBA (cuda), Apple GPU on the Mac (mps), otherwise the CPU."""
    if torch.cuda.is_available():  # NVIDIA GPU
        return torch.device("cuda")
    if torch.backends.mps.is_available():  # Apple Silicon GPU
        return torch.device("mps")
    return torch.device("cpu")  # fallback


def make_loaders(data: str | Path, batch_size: int, workers: int, seed: int) -> tuple[DataLoader, DataLoader]:
    """Training batches (new random damage each time, shuffled) and validation batches (fixed damage, in order)."""
    train = VocalPairs(data, "train", seed=seed)  # damaged on the fly
    val = VocalPairs(data, "val")  # fixed, saved damage: every run is scored on the same pairs
    # persistent_workers keeps the loader processes alive between epochs (faster); only allowed with workers > 0
    common = dict(collate_fn=collate, num_workers=workers, persistent_workers=workers > 0)
    return (DataLoader(train, batch_size=batch_size, shuffle=True, drop_last=True, **common),
            DataLoader(val, batch_size=batch_size, shuffle=False, **common))


class CsvLog:
    """Append one row of numbers per epoch to metrics.csv (easy to plot for the thesis)."""

    def __init__(self, path: Path):
        self.path = path  # where the log goes
        self.fields: list[str] | None = None  # column names, fixed by the first row

    def write(self, row: dict) -> None:
        new = self.fields is None  # first row: write the header too
        self.fields = self.fields or list(row)  # remember the columns
        with self.path.open("a", newline="") as f:  # append
            w = csv.DictWriter(f, fieldnames=self.fields)  # a CSV writer
            if new:
                w.writeheader()  # column names
            w.writerow(row)  # the numbers
        print("  ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in row.items()))  # to the log


def save_checkpoint(path: Path, model: torch.nn.Module, optimizer: torch.optim.Optimizer, epoch: int, best: float) -> None:
    """Save everything needed to continue training or to use the model in the engine."""
    torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(), "epoch": epoch, "best_val": best}, path)


# ---------- the model and the training (>>> YOUR TURN <<<) ----------

def build_model(cfg: dict, sr: int) -> torch.nn.Module:
    """Ear -> Brain -> Hands as one nn.Module whose forward(damaged) returns (processed audio, knobs).

    TODO (YOUR TURN): import Ear, Brain, Hands from vocalpilot.models, build them from cfg["ear"], cfg["brain"],
    and join them in a small nn.Module. Return it.
    """
    raise NotImplementedError("YOUR TURN: build_model")


def audio_loss(processed: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """Multi-resolution STFT loss: compares the SOUND (spectra at several window sizes), not the knob values.

    TODO (YOUR TURN): hint: auraloss.freq.MultiResolutionSTFTLoss() does this.
    """
    raise NotImplementedError("YOUR TURN: audio_loss")


def loudness_loss(processed: torch.Tensor, clean: torch.Tensor) -> torch.Tensor:
    """Penalise a wrong overall level (the STFT loss alone cares little about loudness).

    TODO (YOUR TURN): simplest version: difference of the RMS levels in dB. Must stay differentiable (torch only).
    """
    raise NotImplementedError("YOUR TURN: loudness_loss")


def train_one_epoch(model, loader, optimizer, device, cfg: dict) -> dict:
    """One pass over the training data. Return averages, e.g. {"train_loss": ...}.

    TODO (YOUR TURN): the classic loop: for each batch -> move to device -> model(damaged) -> loss vs clean
    (audio_loss + weight * loudness_loss) -> optimizer.zero_grad() -> loss.backward() -> optimizer.step().
    """
    raise NotImplementedError("YOUR TURN: train_one_epoch")


@torch.no_grad()  # no gradients needed when only measuring
def evaluate(model, loader, device, cfg: dict) -> dict:
    """Score on the validation pairs. Return e.g. {"val_loss": ..., "val_stft": ..., "val_loudness": ...}.

    TODO (YOUR TURN): like train_one_epoch, without backward/step; model.eval() first, model.train() after.
    """
    raise NotImplementedError("YOUR TURN: evaluate")


# ---------- the run (plumbing, Claude) ----------

def main() -> None:
    parser = argparse.ArgumentParser(description="Train VocalPilot")  # help text
    parser.add_argument("--config", required=True)  # experiment settings (configs/*.json)
    parser.add_argument("--data", required=True)  # a built dataset folder (vocalpilot.data.build)
    parser.add_argument("--out", required=True)  # where this run's results go
    parser.add_argument("--seed", type=int, default=0)  # which seed
    args = parser.parse_args()  # read the options

    cfg = load_config(args.config)  # the experiment
    out = Path(args.out)  # results folder
    out.mkdir(parents=True, exist_ok=True)  # make it
    (out / "config.json").write_text(json.dumps({**cfg, "seed": args.seed, "data": args.data}, indent=1))  # record
    set_seed(args.seed)  # repeatable
    device = pick_device()  # cuda / mps / cpu
    t = cfg["train"]  # training settings
    train_loader, val_loader = make_loaders(args.data, t["batch_size"], t["workers"], args.seed)  # data
    print(f"device {device} | train batches {len(train_loader)} | val batches {len(val_loader)}")  # sanity line

    model = build_model(cfg, train_loader.dataset.sr).to(device)  # YOUR TURN
    params = [p for p in model.parameters() if p.requires_grad]  # only what is allowed to learn (frozen Ear = not)
    optimizer = torch.optim.AdamW(params, lr=t["lr"], weight_decay=t.get("weight_decay", 0.0))  # a standard choice
    log = CsvLog(out / "metrics.csv")  # numbers per epoch
    best = float("inf")  # best validation loss so far
    for epoch in range(1, t["epochs"] + 1):  # the epochs
        start = time.time()  # stopwatch
        row = {"epoch": epoch}  # this epoch's numbers
        row.update(train_one_epoch(model, train_loader, optimizer, device, cfg))  # YOUR TURN
        row.update(evaluate(model, val_loader, device, cfg))  # YOUR TURN
        row["seconds"] = round(time.time() - start, 1)  # how long it took
        log.write(row)  # save + print
        save_checkpoint(out / "last.pt", model, optimizer, epoch, best)  # always keep the latest
        if row["val_loss"] < best:  # a new best model
            best = row["val_loss"]  # remember
            save_checkpoint(out / "best.pt", model, optimizer, epoch, best)  # keep it
    print(f"done: best val_loss {best:.4f} -> {out / 'best.pt'}")  # result


if __name__ == "__main__":  # only when run from the terminal
    main()  # start
