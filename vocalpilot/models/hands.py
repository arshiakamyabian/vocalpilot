"""HANDS: the vocal chain as DIFFERENTIABLE effects, so the training error can flow back through them.  >>> YOUR TURN <<<

Concept: a normal plugin is a black box: you can hear the result but not ask "which way should I turn the knob to
get closer?". A differentiable effect answers exactly that question (the gradient). That is why the loss can be
computed on the AUDIO and still teach the Brain how to turn the knobs (Steinmetz et al. 2022, read first).

Chain order (same as the rule-based chain in preset_chain.py, which is our baseline):
    high-pass -> EQ (low shelf, mud cut, presence, air) -> compressor -> de-esser -> saturation -> gain

Library: dasp-pytorch (github.com/csteinmetz1/dasp-pytorch), functions in dasp_pytorch.functional, e.g.
parametric_eq, compressor, gain, distortion. Read each function's docstring: some want parameters in 0..1, some in
real units, and the shapes are (batch, channels, samples).

Tip before writing the whole chain: make ONE effect work first (gain), check that a gradient arrives:
    x = torch.randn(1, 1, 44100); g = torch.tensor([0.0], requires_grad=True)
    y = <your gain effect>(x, g); y.abs().mean().backward(); print(g.grad)   # not None = it is differentiable
"""

import torch  # tensors
from torch import nn  # neural-network building blocks


class Hands(nn.Module):
    """(audio (batch, 1, samples), knobs in real units) -> processed audio, same shape."""

    def __init__(self, sr: int = 44100):
        super().__init__()  # required first line of every nn.Module
        self.sr = sr  # sample rate the effects run at
        # TODO (YOUR TURN): anything the chain needs to keep (usually nothing: the effects are functions).

    def forward(self, audio: torch.Tensor, knobs: dict[str, torch.Tensor]) -> torch.Tensor:
        # TODO (YOUR TURN): apply the chain in order, each effect using its knobs from `knobs`.
        #   De-esser hint: dasp has no ready de-esser. Version 1 may leave it out (and say so in the thesis);
        #   version 2: split off 5-10 kHz with a filter, compress only that band, add it back.
        raise NotImplementedError("YOUR TURN: build the differentiable chain")
