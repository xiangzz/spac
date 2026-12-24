"""Complete 4-attack x 7-delta proxy evaluation on real CIFAR-10 ViT (N=5, 5 seeds x 64 = 320).

Strictly lives in xzz_verify/ and imports existing repo modules read-only.
Matches exp1_strengthened_proxy.py attack definitions (random_proxy, query_adaptive,
distilled_proxy, single_machine_full_model) and delta sweep [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0].
"""
from __future__ import annotations

import csv
import json
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
import torch.nn as nn

from src.baselines.baseline_a import verify_baseline_a
from src.config import (
    RESNET_INPUT_CHANNELS,
    VIT_DIM,
    VIT_HEADS,
    VIT_IMAGE_SIZE,
    VIT_LAYERS,
    VIT_MLP_DIM,
    VIT_NUM_CLASSES,
    VIT_PATCH_SIZE,
    generate_key,
)
from experiments.m1_runners import build_cifar10_inputs, resolve_experiment_device
from src.models.vit import create_vit_shards
from src.protocol.chain import run_authenticated_inference, verify_proof
from src.protocol.node import build_registry, create_node_chain
from src.protocol.session import create_session
from dataclasses import replace

SEEDS = [42, 52, 62, 72, 82]
N_DEPTH = 5
NUM_SAMPLES = 64
CALIB_SAMPLES = 256
DELTAS = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0]
QUANT = "int8"
PROXY_SEED_OFFSET = 999
DATA_ROOT = str(REPO_ROOT / "data" / "cifar10")


class DistilledSurrogate(nn.Module):
    """Same 2-layer MLP surrogate as exp1_strengthened_proxy.py."""

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, out_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x.reshape(x.shape[0], -1))


def make_vit_shards(num_shards: int, seed: int, device: torch.device):
    return [
        s.to(device).eval()
        for s in create_vit_shards(
            VIT_IMAGE_SIZE,
            VIT_PATCH_SIZE,
            RESNET_INPUT_CHANNELS,
            VIT_DIM,
            VIT_HEADS,
            VIT_LAYERS,
            VIT_MLP_DIM,
            VIT_NUM_CLASSES,
            num_shards,
            seed=seed,
        )
    ]


def forward_shards(shards: list[nn.Module], x: torch.Tensor) -> torch.Tensor:
    a = x
    with torch.no_grad():
        for s in shards:
            a = s(a)
    return a


def fit_query_adaptive_affine(
    ref_shards: list[nn.Module],
    proxy_shards: list[nn.Module],
    calib_inputs: list[torch.Tensor],
) -> np.ndarray:
    x_proxy = []
    y_refs = []
    with torch.no_grad():
        for x in calib_inputs:
            yp = forward_shards(proxy_shards, x)
            yr = forward_shards(ref_shards, x)
            x_proxy.append(yp.detach().cpu().reshape(-1).numpy())
            y_refs.append(yr.detach().cpu().reshape(-1).numpy())
    x_arr = np.asarray(x_proxy, dtype=np.float64)
    y_arr = np.asarray(y_refs, dtype=np.float64)
    x_aug = np.concatenate([x_arr, np.ones((x_arr.shape[0], 1), dtype=np.float64)], axis=1)
    w_aug, _, _, _ = np.linalg.lstsq(x_aug, y_arr, rcond=None)
    return w_aug


def apply_query_adaptive_affine(y_proxy: torch.Tensor, w_aug: np.ndarray) -> torch.Tensor:
    y_np = y_proxy.detach().cpu().reshape(-1).numpy().astype(np.float64)
    y_aug = np.concatenate([y_np, np.array([1.0], dtype=np.float64)], axis=0)
    y_hat = y_aug @ w_aug
    return torch.from_numpy(y_hat.astype(np.float32)).reshape_as(y_proxy)


def train_distilled_surrogate(
    ref_shards: list[nn.Module],
    calib_inputs: list[torch.Tensor],
    seed: int,
    device: torch.device,
    epochs: int = 120,
    batch_size: int = 64,
) -> DistilledSurrogate:
    x_list = []
    y_list = []
    with torch.no_grad():
        for x in calib_inputs:
            yr = forward_shards(ref_shards, x)
            x_list.append(x.detach().cpu().reshape(-1))
            y_list.append(yr.detach().cpu().reshape(-1))
    x_train = torch.stack(x_list).to(device)
    y_train = torch.stack(y_list).to(device)

    model = DistilledSurrogate(in_dim=x_train.shape[1], out_dim=y_train.shape[1], hidden_dim=128).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    loss_fn = nn.MSELoss()

    model.train()
    torch.manual_seed(seed + 18000)
    n = x_train.shape[0]
    for _ in range(epochs):
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i : i + batch_size]
            pred = model.net(x_train[idx])
            loss = loss_fn(pred, y_train[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    model.eval()
    return model


def main():
    t0 = time.time()
    device = resolve_experiment_device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}, data_root: {DATA_ROOT}")

    attack_names = ["single_machine_full_model", "random_proxy", "distilled_proxy", "query_adaptive"]
    raw_rows = []

    for seed in SEEDS:
        route_id = f"route_vit_exp1_{N_DEPTH}"
        ref_shards = make_vit_shards(N_DEPTH, seed=seed, device=device)
        proxy_shards = make_vit_shards(N_DEPTH, seed=seed + PROXY_SEED_OFFSET, device=device)
        keys = [generate_key(seed=seed + idx) for idx in range(N_DEPTH)]
        ref_nodes = create_node_chain(ref_shards, keys, route_id, quantization=QUANT)
        proxy_nodes = create_node_chain(proxy_shards, keys, route_id, quantization=QUANT)
        registry = build_registry(ref_nodes)

        # Load disjoint calibration (256) and eval (64) CIFAR-10 samples per seed
        pool = build_cifar10_inputs(CALIB_SAMPLES + NUM_SAMPLES, seed, root=DATA_ROOT)
        pool = [x.to(device) for x in pool]
        eval_inputs = pool[:NUM_SAMPLES]
        calib_inputs = pool[NUM_SAMPLES : NUM_SAMPLES + CALIB_SAMPLES]

        w_aug = fit_query_adaptive_affine(ref_shards, proxy_shards, calib_inputs)
        distilled = train_distilled_surrogate(ref_shards, calib_inputs, seed=seed, device=device)

        bs_acc = {k: {d: 0 for d in DELTAS} for k in attack_names}
        far_acc = {k: 0 for k in attack_names}

        for x in eval_inputs:
            session = create_session(route_id, "xzz-vit-exp1-v1", x)
            ref_bundle = run_authenticated_inference(ref_nodes, x, session)
            proxy_bundle = run_authenticated_inference(proxy_nodes, x, session)

            y_ref = ref_bundle.output.cpu()
            y_proxy = proxy_bundle.output.cpu()
            y_query = apply_query_adaptive_affine(y_proxy, w_aug).cpu()
            with torch.no_grad():
                y_distill = distilled(x).detach().cpu().reshape_as(y_ref)
            y_single = y_ref.clone()

            cases = [
                ("single_machine_full_model", y_single, replace(ref_bundle, chain_state="INVALID_CHAIN", output=y_single)),
                ("random_proxy", y_proxy, proxy_bundle),
                ("distilled_proxy", y_distill, replace(ref_bundle, chain_state="INVALID_CHAIN", output=y_distill)),
                ("query_adaptive", y_query, replace(ref_bundle, chain_state="INVALID_CHAIN", output=y_query)),
            ]

            for name, y_adv, bundle_adv in cases:
                for d in DELTAS:
                    if verify_baseline_a(y_adv, y_ref, delta=d):
                        bs_acc[name][d] += 1
                if verify_proof(bundle_adv, registry, session, x).accepted:
                    far_acc[name] += 1

        print(f"Seed {seed} done:")
        for name in attack_names:
            far = far_acc[name] / NUM_SAMPLES
            for d in DELTAS:
                asr = bs_acc[name][d] / NUM_SAMPLES
                raw_rows.append({
                    "seed": seed,
                    "model": "vit_cifar10",
                    "N": N_DEPTH,
                    "attack": name,
                    "delta": d,
                    "ASR_Baseline_A": round(asr, 6),
                    "FAR_SPAC": round(far, 6),
                    "num_samples": NUM_SAMPLES,
                })
            print(
                f"  {name:26s} ASR@1e-3={bs_acc[name][1e-3]/NUM_SAMPLES:.3f} "
                f"ASR@1e-1={bs_acc[name][0.1]/NUM_SAMPLES:.3f} "
                f"ASR@3e-1={bs_acc[name][0.3]/NUM_SAMPLES:.3f} "
                f"ASR@1.0={bs_acc[name][1.0]/NUM_SAMPLES:.3f} FAR={far:.3f}"
            )

    out_dir = REPO_ROOT / "results" / "rq1_path_compliance"
    out_dir.mkdir(parents=True, exist_ok=True)
    raw_csv = out_dir / "exp1_vit_cifar10_full_raw.csv"
    with raw_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "model", "N", "attack", "delta", "ASR_Baseline_A", "FAR_SPAC", "num_samples"])
        w.writeheader()
        w.writerows(raw_rows)

    summary_rows = []
    for name in attack_names:
        for d in DELTAS:
            sub = [r for r in raw_rows if r["attack"] == name and r["delta"] == d]
            asrs = np.array([r["ASR_Baseline_A"] for r in sub], dtype=np.float64)
            fars = np.array([r["FAR_SPAC"] for r in sub], dtype=np.float64)
            summary_rows.append({
                "model": "vit_cifar10",
                "N": N_DEPTH,
                "attack": name,
                "delta": d,
                "n_seeds": len(sub),
                "total_n": int(sum(r["num_samples"] for r in sub)),
                "ASR_Baseline_A_mean": round(float(asrs.mean()), 6),
                "ASR_Baseline_A_std": round(float(asrs.std(ddof=1)), 6),
                "FAR_SPAC_mean": round(float(fars.mean()), 6),
            })

    sum_csv = out_dir / "exp1_vit_cifar10_full_summary.csv"
    with sum_csv.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"\nElapsed: {time.time() - t0:.1f}s")
    print(f"Saved: {raw_csv}")
    print(f"Saved: {sum_csv}")


if __name__ == "__main__":
    main()
