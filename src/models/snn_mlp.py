"""Small deterministic spiking MLP used for SPAC-SNN smoke tests."""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class SpikingLinearBlock(nn.Module):
    """Linear + leaky integrate-and-fire style thresholding.

    The membrane state is local to one forward call, so every session starts from
    a zero membrane by construction.
    """

    def __init__(self, in_dim: int, out_dim: int, *, timesteps: int, threshold: float = 1.0, leak: float = 0.5) -> None:
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)
        self.timesteps = int(timesteps)
        self.register_buffer("threshold", torch.tensor(float(threshold), dtype=torch.float32))
        self.register_buffer("leak", torch.tensor(float(leak), dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 2:
            frames = x.unsqueeze(0).expand(self.timesteps, -1, -1)
        elif x.dim() == 3:
            frames = x
        else:
            raise ValueError(f"expected [B,D] or [T,B,D], got shape {tuple(x.shape)}")

        membrane = torch.zeros(frames.shape[1], self.linear.out_features, device=frames.device, dtype=frames.dtype)
        spikes = []
        for frame in frames:
            current = self.linear(frame)
            membrane = self.leak.to(frame.dtype) * membrane + current
            spike = (membrane >= self.threshold.to(frame.dtype)).to(frame.dtype)
            membrane = membrane * (1.0 - spike)
            spikes.append(spike)
        return torch.stack(spikes, dim=0)


class ReadoutBlock(nn.Module):
    """Spiking readout that keeps the payload as a spike train."""

    def __init__(self, in_dim: int, out_dim: int, *, timesteps: int, threshold: float = 1.0, leak: float = 0.5) -> None:
        super().__init__()
        self.block = SpikingLinearBlock(in_dim, out_dim, timesteps=timesteps, threshold=threshold, leak=leak)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


def create_snn_mlp_shards(
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    num_shards: int,
    *,
    timesteps: int = 4,
    seed: int = 42,
) -> List[nn.Module]:
    if num_shards < 2:
        raise ValueError("num_shards must be at least 2")
    torch.manual_seed(seed)
    dims = [input_dim] + [hidden_dim] * (num_shards - 1) + [output_dim]
    shards: list[nn.Module] = []
    for idx in range(num_shards):
        block_cls = ReadoutBlock if idx == num_shards - 1 else SpikingLinearBlock
        shards.append(block_cls(dims[idx], dims[idx + 1], timesteps=timesteps).eval())
    return shards
