"""Experiment 3 supplement: fixed-cell same-bin attack under registered encoding."""

from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import torch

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


def run_exp3_same_bin_attack(
    *,
    seed: int = SEED,
    num_samples: int = EXP_NUM_SAMPLES,
    device_arg: str = "auto",
    models: tuple[str, ...] = DEFAULT_MODELS,
    topologies: tuple[int, ...] = DEFAULT_TOPOLOGIES,
    encoding: str = "int8",
    target_hop: int = 0,
    attack_steps: int = 24,
    attack_restarts: int = 4,
    relative_drift_threshold: float = 0.05,
) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
    device = _resolve_device(device_arg)
    raw_rows: list[dict[str, object]] = []
    summary_rows: list[dict[str, object]] = []

    print("=" * 72)
    print("Experiment 3 Supplement: Same-Bin Attack")
    print("=" * 72)
    print(f"Device: {device}, encoding={encoding}, relative_drift_threshold={relative_drift_threshold:.3f}")

    for model_type in models:
        for num_shards in topologies:
            seed_offset = _seed_offset(model_type, num_shards)
            generator = _make_generator(seed + seed_offset, device)
            shards = _build_shards(model_type, num_shards, seed + seed_offset, device)
            hop = _resolve_target_hop(num_shards, target_hop)
            suffix_model = build_suffix_model(shards, hop)

            success_count = 0
            label_flip_count = 0
            relative_drifts: list[float] = []
            max_drifts: list[float] = []
            p05_scores: list[float] = []
            boundary_fracs: list[float] = []

            print(f"  model={model_type}, N={num_shards}, hop={hop}")
            for sample_idx in range(num_samples):
                x_input = _make_input(model_type, generator, device)
                activations = collect_device_activations(shards, x_input)
                reference_activation = activations[hop - 1]
                constraint = build_nominal_constraint(reference_activation, encoding)
                boundary_stats = boundary_statistics(constraint, reference_activation)
                candidate, metrics = projected_drift_attack(
                    reference_activation,
                    suffix_model,
                    constraint.lower,
                    constraint.upper,
                    restarts=attack_restarts,
                    steps=attack_steps,
                )
                encoding_preserved = int(constraint.preserves_encoding(candidate))
                attack_success = int(
                    encoding_preserved
                    and metrics.relative_drift >= relative_drift_threshold
                )
                success_count += attack_success
                label_flip_count += int(encoding_preserved and metrics.label_flip)
                relative_drifts.append(metrics.relative_drift if encoding_preserved else 0.0)
                max_drifts.append(metrics.output_drift_linf if encoding_preserved else 0.0)
                p05_scores.append(boundary_stats["distance_p05"])
                boundary_fracs.append(boundary_stats["boundary_frac_0p10"])

                raw_rows.append(
                    {
                        "seed": seed,
                        "model": model_type,
                        "N": num_shards,
                        "encoding": encoding,
                        "effective_mode": constraint.effective_mode,
                        "target_hop": hop,
                        "sample_idx": sample_idx,
                        "encoding_preserved": encoding_preserved,
                        "attack_success": attack_success,
                        "label_flip": int(encoding_preserved and metrics.label_flip),
                        "output_drift_linf": round(metrics.output_drift_linf, 6),
                        "output_drift_l2": round(metrics.output_drift_l2, 6),
                        "relative_drift": round(metrics.relative_drift, 6),
                        "distance_min": round(boundary_stats["distance_min"], 6),
                        "distance_p05": round(boundary_stats["distance_p05"], 6),
                        "boundary_frac_0p10": round(boundary_stats["boundary_frac_0p10"], 6),
                    }
                )

            summary_row = {
                "seed": seed,
                "model": model_type,
                "N": num_shards,
                "encoding": encoding,
                "target_hop": hop,
                "num_samples": num_samples,
                "attack_success_rate": round(success_count / num_samples, 6),
                "label_flip_rate": round(label_flip_count / num_samples, 6),
                "mean_relative_drift": round(statistics.fmean(relative_drifts) if relative_drifts else 0.0, 6),
                "max_output_drift_linf": round(max(max_drifts) if max_drifts else 0.0, 6),
                "mean_distance_p05": round(statistics.fmean(p05_scores) if p05_scores else 0.0, 6),
                "mean_boundary_frac_0p10": round(statistics.fmean(boundary_fracs) if boundary_fracs else 0.0, 6),
                "relative_drift_threshold": round(relative_drift_threshold, 6),
            }
            summary_rows.append(summary_row)
            print(
                "    "
                f"success={summary_row['attack_success_rate']:.3f}, "
                f"label_flip={summary_row['label_flip_rate']:.3f}, "
                f"max_drift={summary_row['max_output_drift_linf']:.4f}"
            )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_versioned, raw_latest = write_versioned_csv(
        Path("results") / "exp3_same_bin_attack_raw.csv",
        raw_rows,
        fieldnames=list(raw_rows[0].keys()),
        timestamp=timestamp,
    )
    summary_versioned, summary_latest = write_versioned_csv(
        Path("results") / "exp3_same_bin_attack_summary.csv",
        summary_rows,
        fieldnames=list(summary_rows[0].keys()),
        timestamp=timestamp,
    )
    bundle_versioned, bundle_latest = write_versioned_json(
        Path("results") / "exp3_same_bin_attack_bundle.json",
        {
            "experiment": "exp3_same_bin_attack",
            "seed": seed,
            "num_samples": num_samples,
            "device": str(device),
            "encoding": encoding,
            "target_hop": target_hop,
            "relative_drift_threshold": relative_drift_threshold,
            "raw_rows": raw_rows,
            "summary_rows": summary_rows,
        },
        timestamp=timestamp,
    )

    manifest_timestamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_timestamp, "/run-experiment", raw_versioned.as_posix(), "results", "exp3 same-bin attack raw rows"),
            (manifest_timestamp, "/run-experiment", raw_latest.as_posix(), "results", "latest copy"),
            (manifest_timestamp, "/run-experiment", summary_versioned.as_posix(), "results", "exp3 same-bin attack summary"),
            (manifest_timestamp, "/run-experiment", summary_latest.as_posix(), "results", "latest copy"),
            (manifest_timestamp, "/run-experiment", bundle_versioned.as_posix(), "results", "exp3 same-bin attack bundle"),
            (manifest_timestamp, "/run-experiment", bundle_latest.as_posix(), "results", "latest copy"),
        ]
    )

    print(f"\nSaved {summary_latest.as_posix()}")
    print(f"Saved {bundle_latest.as_posix()}")
    return raw_rows, summary_rows


def main() -> None:
    args = _parse_args()
    run_exp3_same_bin_attack(
        seed=args.seed,
        num_samples=args.num_samples,
        device_arg=args.device,
        models=tuple(args.models),
        topologies=tuple(args.topologies),
        encoding=args.encoding,
        target_hop=args.target_hop,
        attack_steps=args.attack_steps,
        attack_restarts=args.attack_restarts,
        relative_drift_threshold=args.relative_drift_threshold,
    )


if __name__ == "__main__":
    main()
