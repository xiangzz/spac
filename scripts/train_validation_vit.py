"""Fit a new CIFAR-10 ViT using only the official training split.

This is separate from the original seeded protocol grids and both legacy
checkpoints. Evaluation is a second command, after weights and steps are fixed.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys

import numpy as np
import torch
from torch.nn import functional as F
from torchvision.datasets import CIFAR10

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spac.tests.b3_utils import MEAN, STD, sha256_file
from spac.tests.run_context import cifar_root, runtime
from src.models.vit import SplitVisionTransformer

MODEL = dict(image_size=32, patch_size=4, in_channels=3, dim=64, heads=4,
             num_layers=6, mlp_dim=256, num_classes=10)
SEED = 42
EPOCHS = 50
BATCH = 256
DEPTHS = (3, 5)
BEST = "vit_validation.pt"


def split_indices(labels):
    """Draw 500 validation images per class. Calibration only uses fit images."""
    labels = np.asarray(labels)
    rng = np.random.default_rng(SEED)
    if labels.shape != (50000,) or not np.all(np.bincount(labels, minlength=10) == 5000):
        raise ValueError("Expected all 50,000 CIFAR-10 training examples")
    val = np.sort(np.concatenate([rng.permutation(np.flatnonzero(labels == c))[:500]
                                  for c in range(10)]))
    fit = np.setdiff1d(np.arange(len(labels)), val)
    return fit, val, fit[:1024]


def index_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype="<i4").tobytes()).hexdigest()


def augment(padded, ids):
    """Independent reflection-padded crops and horizontal flips, NCHW input."""
    b, device = len(ids), padded.device
    offsets = torch.randint(9, (2, b, 1, 1), device=device)
    axis = torch.arange(32, device=device)
    row = offsets[0] + axis[:, None]
    flip = torch.rand(b, 1, 1, device=device) < 0.5
    col = offsets[1] + torch.where(flip, 31 - axis, axis)
    return padded.permute(0, 2, 3, 1)[ids[:, None, None], row, col].permute(0, 3, 1, 2)


@torch.no_grad()
def calibrate(model, x):
    """FP32 CPU absolute maxima on the fixed, unaugmented training subset."""
    result = {}
    for n in DEPTHS:
        shards = [s.eval() for s in model.split(n)]
        maxima = [0.0] * n
        shapes = []
        for group in x.split(128):
            z = group
            shapes = []
            for i, shard in enumerate(shards):
                z = shard(z)
                maxima[i] = max(maxima[i], float(z.abs().max()))
                shapes.append([1, *z.shape[1:]])
        if not all(math.isfinite(m) and m > 0 for m in maxima):
            raise ValueError("Invalid calibration")
        result[str(n)] = dict(steps=[m / 127 for m in maxima], shapes=shapes)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.out.exists():
        parser.error("Choose a fresh output directory")
    torch.set_num_threads(2)
    torch.manual_seed(SEED)
    device = torch.device(args.device)
    use_amp = device.type == "cuda" and torch.cuda.is_bf16_supported()
    ds = CIFAR10(str(cifar_root()), train=True, download=False)
    fit, val, cal = split_indices(ds.targets)
    train_idx, val_idx = (torch.as_tensor(v, device=device) for v in (fit, val))
    x = torch.as_tensor(ds.data, device=device).float().div_(255)
    x.sub_(torch.tensor(MEAN, device=device)).div_(torch.tensor(STD, device=device))
    x = x.permute(0, 3, 1, 2)
    cal_x = x[torch.as_tensor(cal, device=device)].contiguous().cpu()
    padded = F.pad(x, (4, 4, 4, 4), mode="reflect")
    y = torch.as_tensor(ds.targets, device=device)
    model = SplitVisionTransformer(**MODEL).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.05)
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=0.001, pct_start=0.1, epochs=EPOCHS,
        steps_per_epoch=math.ceil(len(fit) / BATCH), cycle_momentum=False)
    args.out.mkdir(parents=True)
    best = -1
    history = []
    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = train_idx[torch.randperm(len(fit), device=device)]
        for ids in order.split(BATCH):
            inputs = augment(padded, ids)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                loss = F.cross_entropy(model(inputs), y[ids], label_smoothing=0.1)
            loss.backward()
            opt.step()
            schedule.step()
        model.eval()
        with torch.no_grad():
            count = int(sum((model(x[idx]).argmax(1) == y[idx]).sum()
                            for idx in val_idx.split(BATCH)))
        history.append(count)
        if count > best:
            best = count
            torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, args.out / BEST)
        print(f"Epoch {epoch:2}/{EPOCHS} validation {count}/5000, best {best}", flush=True)

    selected = SplitVisionTransformer(**MODEL)
    selected.load_state_dict(torch.load(args.out / BEST, map_location="cpu", weights_only=True))
    calibration = calibrate(selected.eval(), cal_x)
    result = {
        "generated_utc": datetime.now(timezone.utc).isoformat(), "environment": runtime(args.device),
        "seed": SEED, "model": MODEL, "epochs": EPOCHS, "batch": BATCH,
        "training": "AdamW weight decay 0.05, one-cycle peak 0.001, 10% warmup, smoothing 0.1",
        "augmentation": "4-pixel reflection padding, random crop and horizontal flip",
        "bf16_autocast_train_only": use_amp, "mean": MEAN, "std": STD,
        "source": "CIFAR-10 train only. 500 validation examples per class using NumPy default_rng.",
        "splits": {k: {"n": len(v), "sha256_le_int32": index_hash(v)}
                   for k, v in (("fit", fit), ("validation", val), ("calibration", cal))},
        "validation_correct": history, "selection": "earliest highest validation count",
        "selected_epoch": history.index(best) + 1, "checkpoint_sha256": sha256_file(args.out / BEST),
        "calibration": "First 1,024 fit examples in original index order, no augmentation. "
                       "CPU FP32 absolute maximum divided by 127 per output edge.",
        "edges": calibration,
    }
    (args.out / "selection.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(f"Frozen {BEST} with validation {best}/5000 at epoch {result['selected_epoch']}")


if __name__ == "__main__":
    main()
