"""Sanity checks for the split ViT path."""

from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from src.config import (
    RESNET_INPUT_CHANNELS,
    VIT_DIM,
    VIT_HEADS,
    VIT_IMAGE_SIZE,
    VIT_LAYERS,
    VIT_MLP_DIM,
    VIT_NUM_CLASSES,
    VIT_PATCH_SIZE,
)
from src.models.vit import create_vit_shards


def test_vit_supports_n10_split() -> None:
    shards = create_vit_shards(
        VIT_IMAGE_SIZE,
        VIT_PATCH_SIZE,
        RESNET_INPUT_CHANNELS,
        VIT_DIM,
        VIT_HEADS,
        VIT_LAYERS,
        VIT_MLP_DIM,
        VIT_NUM_CLASSES,
        10,
        seed=42,
    )
    assert len(shards) == 10
    assert isinstance(shards[-1], torch.nn.Identity)
    assert all(len(shard) == 1 for shard in shards[:-1])
    x_input = torch.randn(1, RESNET_INPUT_CHANNELS, VIT_IMAGE_SIZE, VIT_IMAGE_SIZE)
    activation = x_input
    with torch.no_grad():
        for shard in shards:
            activation = shard(activation)
    assert activation.shape == (1, VIT_NUM_CLASSES)
    print("PASS: test_vit_supports_n10_split")


if __name__ == "__main__":
    test_vit_supports_n10_split()
    print("\nAll ViT model tests passed!")
