"""Fresh split-model definitions for the SPAC redo.

Written from the frozen checkpoint's state-dict structure (B3-asset style),
NOT imported from the old repo (engineering red line: no old protocol/ code).

Architecture (from assets/checkpoints/resnet/cifar10_resnet.pt, 98 keys):
  stem   : Conv2d(3->16, 3x3, bias=False), BatchNorm2d(16), ReLU
  stage1 : BasicBlock(16->32, stride=s1), BasicBlock(32->32)
  stage2 : BasicBlock(32->64, stride=s2), BasicBlock(64->64)
  stage3 : BasicBlock(64->128, stride=s3), BasicBlock(128->128)
  head   : AdaptiveAvgPool2d(1), Flatten, Linear(128->10)

The state dict does not encode strides; `stage_strides` must be pinned by the
asset probe (see idea-stage/pilots/p0_asset_probe.py) and frozen in
spac/assets/model_card.json. Do not guess at call sites.
"""
from __future__ import annotations

import torch
from torch import nn


class BasicBlock(nn.Module):
    """Pre-activation-free classic residual block: conv-bn-relu-conv-bn + shortcut."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_ch)
        self.conv2 = nn.Conv2d(out_ch, out_ch, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_ch)
        if stride != 1 or in_ch != out_ch:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_ch, out_ch, 1, stride=stride, bias=False),
                nn.BatchNorm2d(out_ch),
            )
        else:
            self.shortcut = nn.Identity()
        self.relu = nn.ReLU(inplace=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return self.relu(out + self.shortcut(x))


class SplitResNet(nn.Module):
    """Custom 6-BasicBlock CIFAR-10 ResNet (NOT torchvision ResNet-18).

    Exposes `atoms()` for hop splitting: every child of stem/stages/head is an
    atomic module; a residual block is never cut internally.
    """

    def __init__(self, num_classes: int = 10, stage_strides: tuple[int, int, int] = (2, 2, 2)) -> None:
        super().__init__()
        s1, s2, s3 = stage_strides
        self.stem = nn.Sequential(
            nn.Conv2d(3, 16, 3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=False),
        )
        self.stage1 = nn.Sequential(BasicBlock(16, 32, s1), BasicBlock(32, 32, 1))
        self.stage2 = nn.Sequential(BasicBlock(32, 64, s2), BasicBlock(64, 64, 1))
        self.stage3 = nn.Sequential(BasicBlock(64, 128, s3), BasicBlock(128, 128, 1))
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, num_classes),
        )

    def atoms(self) -> list[nn.Module]:
        """Atomic modules in execution order (3 stem + 6 blocks + 3 head = 12)."""
        mods: list[nn.Module] = []
        for seg in (self.stem, self.stage1, self.stage2, self.stage3, self.head):
            mods.extend(seg.children())
        return mods

    def split(self, n: int) -> list[nn.Sequential]:
        """Split into n contiguous shards on atom boundaries only."""
        atoms = self.atoms()
        if not 1 <= n <= len(atoms):
            raise ValueError(f"shard count {n} outside [1, {len(atoms)}]")
        q, r = divmod(len(atoms), n)
        shards, start = [], 0
        for i in range(n):
            end = start + q + (i < r)
            shards.append(nn.Sequential(*atoms[start:end]).eval())
            start = end
        return shards

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.head(x)


def load_frozen_resnet(
    ckpt_path: str,
    stage_strides: tuple[int, int, int] | None = None,
) -> tuple[nn.Module, dict]:
    """Load the frozen checkpoint. If stage_strides is None, use spac/assets/model_card.json."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
    if stage_strides is None:
        import json
        from pathlib import Path

        card = json.loads((Path(__file__).resolve().parents[1] / "assets" / "model_card.json").read_text())
        stage_strides = tuple(card["resnet"]["stage_strides"])
    model = SplitResNet(stage_strides=stage_strides)
    model.load_state_dict(state, strict=True)
    model.eval()
    meta = {k: v for k, v in ckpt.items() if k != "model_state_dict"} if isinstance(ckpt, dict) else {}
    return model, meta
