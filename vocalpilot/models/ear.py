"""EAR: a pretrained audio encoder that turns a vocal into one embedding vector.  >>> YOUR TURN <<<

Concept (studio version): the Ear is an engineer who has listened to millions of sounds. It cannot mix, but it can
describe what it hears as a list of numbers (the embedding): "breathy, dark, boomy, loud...". The Brain reads that list.

Plan (PLAN.md Phase 4):
  * CLAP first: Hugging Face model "laion/clap-htsat-unfused" (expects 48 kHz audio, ~10 s windows).
  * MERT later, as a comparison (experiment E5): "m-a-p/MERT-v1-95M" (expects 24 kHz).
  * Experiment E2 changes how much of the Ear learns: frozen -> last blocks unfrozen -> LoRA (peft) -> fully.

Small example of "frozen" in PyTorch (this is the idea, not the answer):
    for p in some_module.parameters():
        p.requires_grad = False          # the optimiser will not change these weights
"""

import torch  # tensors
from torch import nn  # neural-network building blocks


class Ear(nn.Module):
    """audio (batch, 1, samples) at `sr` Hz  ->  embedding (batch, dim)."""

    def __init__(self, name: str = "laion/clap-htsat-unfused", train_mode: str = "frozen"):
        super().__init__()  # required first line of every nn.Module
        self.name = name  # which pretrained model
        self.train_mode = train_mode  # "frozen" | "last_blocks" | "lora" | "full"  (experiment E2)
        # TODO (YOUR TURN): load the pretrained model.
        #   Hint: from transformers import ClapModel  ->  ClapModel.from_pretrained(name)
        #         CLAP has an audio part and a text part: you only need the audio part.
        # TODO (YOUR TURN): apply self.train_mode (freeze everything, or unfreeze some layers, or wrap with LoRA).
        #   Hint: print the model to see its layer names; peft.LoraConfig + get_peft_model for LoRA.
        # TODO (YOUR TURN): store the embedding size in self.dim (the Brain needs it).
        raise NotImplementedError("YOUR TURN: build the Ear")

    def forward(self, audio: torch.Tensor, sr: int) -> torch.Tensor:
        # TODO (YOUR TURN): resample to the rate the encoder expects (torchaudio.functional.resample).
        # TODO (YOUR TURN): turn audio into the encoder's input features (for CLAP: log-mel features;
        #   the ClapProcessor / ClapFeatureExtractor does this, check whether it keeps gradients if you need them).
        # TODO (YOUR TURN): run the encoder and return one vector per example: (batch, self.dim).
        raise NotImplementedError("YOUR TURN: run the Ear")
