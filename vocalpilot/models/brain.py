"""BRAIN: a network built from scratch that predicts every effect setting from the Ear's embedding.  >>> YOUR TURN <<<

Concept: the Brain is the engineer's decision-making. Input: the description of the voice (embedding).
Output: one number per knob of the chain. Networks are happiest predicting numbers between 0 and 1, so the Brain
outputs 0..1 ("how far the knob is turned") and `to_real_units` turns that into dB, Hz and ratios.

Experiment E4 compares Brain sizes (small / medium / large): make the size a constructor argument.
"""

import torch  # tensors
from torch import nn  # neural-network building blocks

# Every knob of the Hands chain, with the range the Brain may turn it (lowest, highest) in real units.
# The ranges come from the rule-based chain (vocalpilot/mixing_rules.py) and the damage ranges (data/degrade.py):
# wide enough to undo any damage in the dataset. (Claude wrote this table; change it if you change the chain.)
KNOBS: dict[str, tuple[float, float]] = {
    "hpf_hz": (40.0, 250.0),  # high-pass corner
    "low_shelf_db": (-12.0, 6.0),  # boom control (low shelf ~150 Hz)
    "mud_hz": (150.0, 600.0),  # corrective cut: where
    "mud_db": (-12.0, 3.0),  # corrective cut: how much
    "presence_db": (-6.0, 12.0),  # tone EQ around 3 kHz
    "air_db": (-6.0, 12.0),  # high shelf ~10 kHz
    "comp_threshold_db": (-40.0, 0.0),  # compressor threshold
    "comp_ratio": (1.0, 8.0),  # compressor ratio
    "deess_threshold_db": (-40.0, 0.0),  # de-esser threshold
    "saturation_drive_db": (0.0, 12.0),  # saturation amount
    "gain_db": (-12.0, 24.0),  # final level
}


class Brain(nn.Module):
    """embedding (batch, in_dim) -> knob positions (batch, len(KNOBS)), each between 0 and 1."""

    def __init__(self, in_dim: int, hidden: int = 256, layers: int = 2, dropout: float = 0.1):
        super().__init__()  # required first line of every nn.Module
        self.knobs = list(KNOBS)  # knob names, in a fixed order
        # TODO (YOUR TURN): build the network: a few nn.Linear layers with activations (and maybe dropout/LayerNorm),
        #   ending in len(self.knobs) outputs.
        #   Hint: nn.Sequential(...) is the shortest way; `layers` and `hidden` set the size (experiment E4).
        raise NotImplementedError("YOUR TURN: build the Brain")

    def forward(self, embedding: torch.Tensor) -> torch.Tensor:
        # TODO (YOUR TURN): run the network and squeeze the outputs into 0..1.
        #   Hint: which activation function maps any number to 0..1?
        raise NotImplementedError("YOUR TURN: run the Brain")


def to_real_units(knobs01: torch.Tensor) -> dict[str, torch.Tensor]:
    """0..1 positions (batch, K) -> {"hpf_hz": tensor(batch), ...} in real units.  >>> YOUR TURN <<<

    Small example for ONE knob with range (lo, hi):  value = lo + position * (hi - lo)
    Think: is a straight line right for frequencies? (Hint: our ears hear Hz on a log scale.)
    """
    raise NotImplementedError("YOUR TURN: map 0..1 to real units")
