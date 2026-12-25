"""Shared B3 utilities: real-model sessions with CALIBRATION-frozen per-edge
quantization steps (train[:1024], R-Quant Δ=absmax/127), stratified test
sampling, and the wire-faithful split loader.

session_utils.build_session calibrates from synthetic acts (B1/B2 controlled
modules). B3 runs the real split ResNet, so the per-edge steps must come from
the frozen calibration split — this module builds those sessions WITHOUT
touching reviewed B1/B2 code paths.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torchvision.datasets import CIFAR10
from torchvision.transforms import Compose, Normalize, ToTensor

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from spac.models.split_resnet import load_frozen_resnet  # noqa: E402
from spac.protocol.chain import Session, mu_spec_for_shard  # noqa: E402
from spac.protocol.crypto import digest, gen_key  # noqa: E402
from spac.tests.run_context import cifar_root
from spac.tests.session_utils import sid_from_nonce  # noqa: E402
from spac.protocol.encoding import (  # noqa: E402
    EncodingConfig,
    calibrate_W1_step,
    encode_digest,
    quant_sanity,
    recv_tensor,
    wire_bytes,
    wire_digest,
)

MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2470, 0.2435, 0.2616)
CODE_DIGEST = digest(b"b3-real-code-v1")

CALIB_N = 1024          # frozen: train[:1024] (B3 official; pilot used 256)
DEV_N = 128             # frozen: train[1024:1152]
STRAT_PER_CLASS = 100   # frozen safety eval: stratified 1000 test

CKPT = ROOT / "assets" / "checkpoints" / "resnet" / "cifar10_resnet.pt"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    h.update(Path(p).read_bytes())
    return h.hexdigest()


def load_split_model(n_shards: int):
    """Frozen checkpoint + card strides -> (model, shards, meta)."""
    card = json.loads((ROOT / "spac" / "assets" / "model_card.json").read_text(encoding="utf-8"))
    if sha256_file(CKPT) != card["checkpoint"]["sha256"]:
        raise ValueError("CIFAR checkpoint does not match the model card")
    model, meta = load_frozen_resnet(str(CKPT))
    shards = [sh.eval() for sh in model.split(n_shards)]
    return model, shards, meta, card


def data_batches(indices: list[int], batch: int = 128, device: str = "cpu"):
    """Yield (x_batch, y_batch) tensors for the given CIFAR10 train indices."""
    tf = Compose([ToTensor(), Normalize(MEAN, STD)])
    ds = CIFAR10(str(cifar_root()), train=True, transform=tf)
    xs = torch.stack([ds[i][0] for i in indices])
    ys = torch.tensor([ds[i][1] for i in indices])
    for s in range(0, len(indices), batch):
        yield xs[s:s + batch].to(device), ys[s:s + batch].to(device)


def stratified_test_indices(per_class: int = STRAT_PER_CLASS) -> list[int]:
    """First `per_class` test indices of each class, class order 0..9."""
    tf = Compose([ToTensor(), Normalize(MEAN, STD)])
    ds = CIFAR10(str(cifar_root()), train=False, transform=tf)
    targets = np.array(ds.targets)
    out: list[int] = []
    for c in range(10):
        out.extend(np.where(targets == c)[0][:per_class].tolist())
    return out


def calibrate_edge_steps(n_shards: int, device: str = "cpu") -> tuple[list[float], list[dict], list[tuple]]:
    """Frozen per-edge steps Δ_e = absmax/127 over train[:1024], W0 reference
    pass (PTQ on clean activations — disclosed choice). Also returns
    quant_sanity per edge and the pinned edge shapes (batch=1 sample)."""
    model, shards, _, _ = load_split_model(n_shards)
    for sh in shards:
        sh.to(device)
    absmax: list[float] = [0.0] * n_shards
    shape_probe: list[tuple] | None = None
    with torch.no_grad():
        for xb, _ in data_batches(list(range(CALIB_N)), device=device):
            x = xb
            for i, sh in enumerate(shards):
                payload = wire_bytes(EncodingConfig(mode="W0"), x)
                x = sh(recv_tensor(EncodingConfig(mode="W0"), payload, tuple(x.shape)))
                absmax[i] = max(absmax[i], float(x.abs().max().item()))
            if shape_probe is None:
                # shapes of the FIRST batch only (batch dimension kept)
                pass
    # batch=1 shape probe (pinned edge shapes are per-sample)
    with torch.no_grad():
        x = torch.zeros(1, 3, 32, 32, device=device)
        shapes = [tuple(x.shape)]
        for sh in shards:
            x = sh(x)
            shapes.append(tuple(x.shape))
    steps = [calibrate_W1_step(torch.tensor([m]), mode="absmax") if m > 0 else 1.0 / 127
             for m in absmax]
    # quant_sanity over a 128-sample activation slice (utilization/clip/roundtrip)
    sanity = []
    with torch.no_grad():
        acts = None
        for xb, _ in data_batches(list(range(128)), device=device):
            x = xb
            for i, sh in enumerate(shards):
                x = sh(x)
            break  # first batch (128,·) is the sanity slice
        # per-edge sanity needs per-edge activations — rerun capturing all edges
        edge_acts = [[] for _ in range(n_shards)]
        for xb, _ in data_batches(list(range(128)), device=device):
            x = xb
            for i, sh in enumerate(shards):
                x = sh(x)
                edge_acts[i].append(x.cpu())
        for i, chunks in enumerate(edge_acts):
            a = torch.cat(chunks).flatten()
            cfg = EncodingConfig(mode="W1", scale=steps[i])
            sanity.append(quant_sanity(cfg, a))
    return steps, sanity, shapes


def build_real_session(
    scheme: str,
    shards: list[nn.Module],
    a0: torch.Tensor,
    modes: list[str],
    steps: list[float],
    seed: int = 7,
) -> Session:
    """Real-model session: per-edge frozen steps, pinned shapes, REAL μ specs,
    registered input digest (wire-faithful reference execution for shapes),
    frozen-spec sid via sid_from_nonce (binds the per-input digest)."""
    N = len(shards)
    torch.manual_seed(seed)
    if len(modes) != N + 1:
        raise ValueError(f"{len(modes)} edge modes for {N}+1 edges")
    if modes[0] != "W0":
        raise ValueError("edge 0 (session input a_0) is W0 by contract — "
                         "no calibrated quantization step exists for it")
    if len(steps) != N:
        raise ValueError(f"{len(steps)} calibrated steps for {N} output edges")
    # modes[i] is the codec of EDGE i (0=input, 1..N=output edges); steps is
    # indexed over OUTPUT edges 1..N — smoke-caught off-by-one: steps[i] read
    # the next edge's Δ and crashed at edge N.
    cfgs = [
        EncodingConfig(mode=m, scale=(steps[i - 1] if m in ("W1", "W2") else 0.0))
        for i, m in enumerate(modes)
    ]
    with torch.no_grad():
        x = a0
        shapes = [tuple(a0.shape)]
        for i, sh in enumerate(shards):
            payload = wire_bytes(cfgs[i], x)
            x = sh(recv_tensor(cfgs[i], payload, tuple(x.shape)))
            shapes.append(tuple(x.shape))
    mu_specs = [mu_spec_for_shard(shards[i], CODE_DIGEST, cfgs[i], cfgs[i + 1])
                for i in range(N)]
    # frozen-spec sid (r6/r7-reviewed construction): sid binds ν, expiry, route,
    # version AND the input digest — one sid per input, never shared across the
    # 32 inputs of a seed group (the pre-review draft hashed only seed/scheme/
    # modes, leaving 32 different inputs under one sid). ν derives from the
    # seed deterministically, so sid is replayable; hop keys stay fresh
    # os.urandom per call and are never archived.
    registered_input_digest = wire_digest(cfgs[0], wire_bytes(cfgs[0], a0), shapes[0])
    route_id = digest(f"route-b3-{seed}".encode())
    sid = sid_from_nonce(
        nonce=digest(f"b3-nu-{seed}-{scheme}-{','.join(modes)}".encode()),
        expiry=b"2099-01-01T00:00:00Z",
        route_id=route_id,
        version=b"spac-b3-v1",
        input_digest=registered_input_digest,
    )
    return Session(
        sid=sid,
        route_id=route_id,
        scheme=scheme,
        node_ids=[f"node{i + 1}" for i in range(N)],
        hop_keys={f"node{i + 1}": gen_key() for i in range(N)},
        edge_cfgs=cfgs,
        edge_shapes=shapes,
        mu_specs=mu_specs,
        registered_input_digest=registered_input_digest,
        registered_output_digest=None,
    )
