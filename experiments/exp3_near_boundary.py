"""Experiment 3 supplement: local boundary diagnostics without protocol verification."""

from __future__ import annotations

import argparse
import math
from datetime import datetime
from pathlib import Path
import statistics
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import EXP_NUM_SAMPLES, SEED
from experiments.common.quant_attack_utils import (
    boundary_statistics,
    build_nominal_constraint,
    build_suffix_model,
    collect_device_activations,
    projected_drift_attack,
)
from experiments.exp3_quant import MODEL_ORDER, _build_shards, _make_generator, _make_input, _resolve_device
from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json


DEFAULT_MODELS = ("mlp", "resnet")
DEFAULT_TOPOLOGIES = (5,)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--num-samples", type=int, default=EXP_NUM_SAMPLES)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--models", type=str, nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--topologies", type=int, nargs="+", default=list(DEFAULT_TOPOLOGIES))
    parser.add_argument("--encoding", type=str, default="int8", choices=["fp16", "int8", "mixed"])
    parser.add_argument("--target-hop", type=int, default=0, help="0 means use the middle honest boundary")
    parser.add_argument("--budget-factor", type=float, default=0.25)
    parser.add_argument("--honest-active-frac", type=float, default=0.001)
    parser.add_argument("--near-threshold", type=float, default=0.33, help="lower quantile cutoff for active-boundary-distance grouping")
    parser.add_argument("--far-threshold", type=float, default=0.67, help="upper quantile cutoff for active-boundary-distance grouping")
    parser.add_argument("--honest-trials", type=int, default=4)
    parser.add_argument("--attack-steps", type=int, default=24)
    parser.add_argument("--attack-restarts", type=int, default=4)
    parser.add_argument("--relative-drift-threshold", type=float, default=0.05)
    return parser.parse_args()


def _seed_offset(model_type: str, num_shards: int) -> int:
    return MODEL_ORDER.index(model_type) * 10_000 + num_shards * 100


def _resolve_target_hop(num_shards: int, requested: int) -> int:
    if requested > 0:
        if requested >= num_shards:
            raise ValueError(f"target_hop must be smaller than N={num_shards}")
        return requested
    return max(1, num_shards // 2)


def _group_name(active_distance_mean: float, near_cutoff: float, far_cutoff: float) -> str:
    if active_distance_mean <= near_cutoff:
        return "near"
    if active_distance_mean >= far_cutoff:
        return "far"
    return "mid"


def _active_boundary_profile(
    reference_activation: torch.Tensor,
    constraint,
    *,
    active_fraction: float,
) -> tuple[torch.Tensor, float, float]:
    if active_fraction <= 0.0:
        mask = torch.zeros_like(reference_activation)
        return mask, 0.0, 0.0
    distances = torch.from_numpy(constraint.normalized_distances(reference_activation)).to(
        reference_activation.device, dtype=reference_activation.dtype
    )
    flat_distances = distances.reshape(-1)
    numel = flat_distances.numel()
    active_k = max(1, min(numel, math.ceil(numel * active_fraction)))
    active_idx = torch.argsort(flat_distances)[:active_k]
    mask = torch.zeros(numel, device=reference_activation.device, dtype=reference_activation.dtype)
    mask[active_idx] = 1.0
    mask = mask.reshape_as(reference_activation)
    selected = flat_distances[active_idx]
    return mask, float(selected.mean().item()), float(selected.max().item())


def _sample_local_mismatch_rate(
    reference_activation: torch.Tensor,
    constraint,
    epsilon_tensor: torch.Tensor,
    *,
    active_mask: torch.Tensor,
    trials: int,
) -> float:
    if bool(torch.all(epsilon_tensor <= 0.0)) or bool(torch.all(active_mask <= 0.0)):
        return 0.0

    mismatch_count = 0
    for _ in range(max(trials, 1)):
        noise = (torch.rand_like(reference_activation) * 2.0 - 1.0) * epsilon_tensor * active_mask
        perturbed = reference_activation + noise
        if not constraint.preserves_encoding(perturbed):
            mismatch_count += 1
    return mismatch_count / max(trials, 1)


def _summarize_group(
    *,
    rows: list[dict[str, object]],
    model: str,
    num_shards: int,
    encoding: str,
    hop: int,
    group: str,
    num_samples: int,
    budget_factor: float,
    honest_active_frac: float,
    relative_drift_threshold: float,
) -> dict[str, object]:
    if not rows:
        return {
            "model": model,
            "N": num_shards,
            "encoding": encoding,
            "target_hop": hop,
            "group": group,
            "n_group": 0,
            "num_samples": num_samples,
            "budget_factor": round(budget_factor, 6),
            "honest_active_frac": round(honest_active_frac, 6),
            "relative_drift_threshold": round(relative_drift_threshold, 6),
            "local_mismatch_rate": None,
            "preserved_drift_rate": None,
            "label_flip_rate": 0.0,
            "mean_attack_relative_drift": 0.0,
            "max_attack_drift_linf": 0.0,
            "mean_distance_p05": 0.0,
            "mean_boundary_frac_0p10": 0.0,
        }
    return {
        "model": model,
        "N": num_shards,
        "encoding": encoding,
        "target_hop": hop,
        "group": group,
        "n_group": len(rows),
        "num_samples": num_samples,
        "budget_factor": round(budget_factor, 6),
        "honest_active_frac": round(honest_active_frac, 6),
        "relative_drift_threshold": round(relative_drift_threshold, 6),
        "local_mismatch_rate": round(statistics.fmean(float(row["local_mismatch_rate"]) for row in rows), 6),
        "preserved_drift_rate": round(statistics.fmean(float(row["preserved_drift_event"]) for row in rows), 6),
        "label_flip_rate": round(statistics.fmean(float(row["label_flip"]) for row in rows), 6),
        "mean_attack_relative_drift": round(statistics.fmean(float(row["attack_relative_drift"]) for row in rows), 6),
        "max_attack_drift_linf": round(max(float(row["attack_drift_linf"]) for row in rows), 6),
        "mean_distance_p05": round(statistics.fmean(float(row["distance_p05"]) for row in rows), 6),
        "mean_boundary_frac_0p10": round(statistics.fmean(float(row["boundary_frac_0p10"]) for row in rows), 6),
    }


def run_exp3_near_boundary(
    *,
    seed: int = SEED,
    num_samples: int = EXP_NUM_SAMPLES,
    device_arg: str = "auto",
    models: tuple[str, ...] = DEFAULT_MODELS,
    topologies: tuple[int, ...] = DEFAULT_TOPOLOGIES,
    encoding: str = "int8",
    target_hop: int = 0,
    budget_factor: float = 0.25,
    honest_active_frac: float = 0.001,
    near_threshold: float = 0.33,
    far_threshold: float = 0.67,
    honest_trials: int = 4,
    attack_steps: int = 24,
    attack_restarts: int = 4,
    relative_drift_threshold: float = 0.05,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    device = _resolve_device(device_arg)
    raw_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    print("=" * 72)
    print("Experiment 3 Supplement: Near-Boundary Analysis")
    print("=" * 72)
    print(
        f"Device: {device}, encoding={encoding}, budget_factor={budget_factor:.3f}, "
        f"honest_active_frac={honest_active_frac:.4f}, "
        f"near_quantile={near_threshold:.2f}, far_quantile={far_threshold:.2f}"
    )

    for model_type in models:
        for num_shards in topologies:
            seed_offset = _seed_offset(model_type, num_shards)
            generator = _make_generator(seed + seed_offset, device)
            shards = _build_shards(model_type, num_shards, seed + seed_offset, device)
            hop = _resolve_target_hop(num_shards, target_hop)
            suffix_model = build_suffix_model(shards, hop)
            config_rows: list[dict[str, object]] = []

            print(f"  model={model_type}, N={num_shards}, hop={hop}")
            for sample_idx in range(num_samples):
                x_input = _make_input(model_type, generator, device)
                activations = collect_device_activations(shards, x_input)
                reference_activation = activations[hop - 1]
                constraint = build_nominal_constraint(reference_activation, encoding)
                boundary_stats = boundary_statistics(constraint, reference_activation)
                active_mask, active_distance_mean, active_distance_max = _active_boundary_profile(
                    reference_activation,
                    constraint,
                    active_fraction=honest_active_frac,
                )
                epsilon_tensor = budget_factor * constraint.half_width_tensor()
                epsilon_mean = float(epsilon_tensor.mean().item())
                same_lower, same_upper = constraint.intersect_linf_box(reference_activation, epsilon_tensor)
                candidate, metrics = projected_drift_attack(
                    reference_activation,
                    suffix_model,
                    same_lower,
                    same_upper,
                    restarts=attack_restarts,
                    steps=attack_steps,
                )
                encoding_preserved = int(constraint.preserves_encoding(candidate))
                preserved_drift_event = int(
                    encoding_preserved
                    and metrics.relative_drift >= relative_drift_threshold
                )
                local_mismatch_rate = _sample_local_mismatch_rate(
                    reference_activation,
                    constraint,
                    epsilon_tensor,
                    active_mask=active_mask,
                    trials=honest_trials,
                )
                row = {
                    "seed": seed,
                    "model": model_type,
                    "N": num_shards,
                    "encoding": encoding,
                    "effective_mode": constraint.effective_mode,
                    "target_hop": hop,
                    "sample_idx": sample_idx,
                    "group": "all",
                    "epsilon": round(epsilon_mean, 8),
                    "honest_active_frac": round(honest_active_frac, 6),
                    "active_coordinates": int(active_mask.sum().item()),
                    "honest_trials": max(1, honest_trials),
                    "local_mismatch_rate": round(local_mismatch_rate, 6),
                    "encoding_preserved": encoding_preserved,
                    "preserved_drift_event": preserved_drift_event,
                    "label_flip": int(encoding_preserved and metrics.label_flip),
                    "attack_drift_linf": round(metrics.output_drift_linf, 6),
                    "attack_relative_drift": round(metrics.relative_drift, 6),
                    "active_distance_mean": round(active_distance_mean, 6),
                    "active_distance_max": round(active_distance_max, 6),
                    "distance_min": round(boundary_stats["distance_min"], 6),
                    "distance_mean": round(boundary_stats["distance_mean"], 6),
                    "distance_p05": round(boundary_stats["distance_p05"], 6),
                    "boundary_frac_0p10": round(boundary_stats["boundary_frac_0p10"], 6),
                }
                config_rows.append(row)
                raw_rows.append(row)

            if config_rows:
                active_distances = torch.tensor([float(row["active_distance_mean"]) for row in config_rows], dtype=torch.float32)
                near_cutoff = float(torch.quantile(active_distances, near_threshold).item())
                far_cutoff = float(torch.quantile(active_distances, far_threshold).item())
                for row in config_rows:
                    row["near_cutoff"] = near_cutoff
                    row["far_cutoff"] = far_cutoff
                    row["group"] = _group_name(float(row["active_distance_mean"]), near_cutoff, far_cutoff)

            for group in ("all", "near", "mid", "far"):
                grouped_rows = config_rows if group == "all" else [row for row in config_rows if row["group"] == group]
                summary_row = _summarize_group(
                    rows=grouped_rows,
                    model=model_type,
                    num_shards=num_shards,
                    encoding=encoding,
                    hop=hop,
                    group=group,
                    num_samples=num_samples,
                    budget_factor=budget_factor,
                    honest_active_frac=honest_active_frac,
                    relative_drift_threshold=relative_drift_threshold,
                )
                summary_rows.append(summary_row)
                if not grouped_rows:
                    print(f"    group={group:>4} n=0 (no observations)")
                    continue
                print(
                    "    "
                    f"group={group:>4} n={summary_row['n_group']:>3} "
                    f"local_mismatch_rate={summary_row['local_mismatch_rate']:.3f} preserved_drift_rate={summary_row['preserved_drift_rate']:.3f}"
                )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_versioned, raw_latest = write_versioned_csv(
        Path("results") / "exp3_near_boundary_raw.csv",
        raw_rows,
        fieldnames=list(raw_rows[0].keys()),
        timestamp=timestamp,
    )
    summary_versioned, summary_latest = write_versioned_csv(
        Path("results") / "exp3_near_boundary_summary.csv",
        summary_rows,
        fieldnames=list(summary_rows[0].keys()),
        timestamp=timestamp,
    )
    bundle_versioned, bundle_latest = write_versioned_json(
        Path("results") / "exp3_near_boundary_bundle.json",
        {
            "experiment": "exp3_near_boundary",
            "seed": seed,
            "num_samples": num_samples,
            "device": str(device),
            "encoding": encoding,
            "target_hop": target_hop,
            "budget_factor": budget_factor,
            "honest_active_frac": honest_active_frac,
            "near_threshold": near_threshold,
            "far_threshold": far_threshold,
            "honest_trials": honest_trials,
            "relative_drift_threshold": relative_drift_threshold,
            "raw_rows": raw_rows,
            "summary_rows": summary_rows,
        },
        timestamp=timestamp,
    )

    manifest_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_timestamp, "/run-experiment", raw_versioned.as_posix(), "results", "exp3 near-boundary raw rows"),
            (manifest_timestamp, "/run-experiment", raw_latest.as_posix(), "results", "latest copy"),
            (manifest_timestamp, "/run-experiment", summary_versioned.as_posix(), "results", "exp3 near-boundary summary"),
            (manifest_timestamp, "/run-experiment", summary_latest.as_posix(), "results", "latest copy"),
            (manifest_timestamp, "/run-experiment", bundle_versioned.as_posix(), "results", "exp3 near-boundary bundle"),
            (manifest_timestamp, "/run-experiment", bundle_latest.as_posix(), "results", "latest copy"),
        ]
    )

    print(f"\nSaved {summary_latest.as_posix()}")
    print(f"Saved {bundle_latest.as_posix()}")
    return raw_rows, summary_rows


def main() -> None:
    args = _parse_args()
    run_exp3_near_boundary(
        seed=args.seed,
        num_samples=args.num_samples,
        device_arg=args.device,
        models=tuple(args.models),
        topologies=tuple(args.topologies),
        encoding=args.encoding,
        target_hop=args.target_hop,
        budget_factor=args.budget_factor,
        honest_active_frac=args.honest_active_frac,
        near_threshold=args.near_threshold,
        far_threshold=args.far_threshold,
        honest_trials=args.honest_trials,
        attack_steps=args.attack_steps,
        attack_restarts=args.attack_restarts,
        relative_drift_threshold=args.relative_drift_threshold,
    )


if __name__ == "__main__":
    main()
