"""Targeted multi-seed runner and aggregator for Block 5 / activation-injection results."""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np

from src.config import RESNET_INPUT_CHANNELS, RESNET_NUM_CLASSES, RESULTS_DIR
from experiments.m3_runners import (
    build_cifar10_inputs,
    build_random_vector_inputs,
    run_activation_injection_experiment,
    run_baseline_e_sanity,
)
from src.models.mlp import create_mlp_shards
from src.models.resnet import create_resnet_shards
from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json


DEFAULT_SEEDS = [42, 52, 62, 72, 82]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_shared_run_args(target: argparse.ArgumentParser) -> None:
        target.add_argument("--mlp-num-samples", type=int, default=64)
        target.add_argument("--resnet-num-samples", type=int, default=16)
        target.add_argument("--artifact-prefix", type=str, default="exp5_multiseed")
        target.add_argument("--input-dim", type=int, default=64)
        target.add_argument("--hidden-dim", type=int, default=128)
        target.add_argument("--output-dim", type=int, default=10)
        target.add_argument("--base-layers", type=int, default=6)
        target.add_argument("--baseline-depth", type=int, default=3)
        target.add_argument("--mlp-topologies", type=int, nargs="+", default=[3])
        target.add_argument("--mlp-target-hops", type=int, nargs="+", default=[2])
        target.add_argument("--mlp-strengths", type=float, nargs="+", default=[0.05, 0.1, 0.2, 0.5])
        target.add_argument("--resnet-topologies", type=int, nargs="+", default=[5])
        target.add_argument("--resnet-target-hops", type=int, nargs="+", default=[2, 3, 4])
        target.add_argument("--resnet-strengths", type=float, nargs="+", default=[0.05, 0.1, 0.2])
        target.add_argument("--quant-mode", type=str, default="int8")
        target.add_argument("--baseline-model-version", type=str, default="m3-mlp-v1")
        target.add_argument("--mlp-model-version", type=str, default="m3-mlp-v1")
        target.add_argument("--resnet-model-version", type=str, default="m3-resnet-v1")
        target.add_argument("--data-root", type=str, default="data/cifar10")

    run_seed = subparsers.add_parser("run-seed", help="run Block 5 for one seed and save a seed-specific snapshot")
    add_shared_run_args(run_seed)
    run_seed.add_argument("--seed", type=int, required=True)

    aggregate = subparsers.add_parser("aggregate", help="aggregate seed-specific Block 5 snapshots into multiseed tables")
    aggregate.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    aggregate.add_argument("--artifact-prefix", type=str, default="exp5_multiseed")
    aggregate.add_argument("--summary-prefix", type=str, default="multiseed_exp5")

    run_all = subparsers.add_parser("run-all", help="run Block 5 sequentially for multiple seeds and aggregate locally")
    run_all.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    add_shared_run_args(run_all)
    run_all.add_argument("--summary-prefix", type=str, default="multiseed_exp5")

    return parser.parse_args()


def _read_csv(path: str | Path) -> list[dict[str, str]]:
    with Path(path).open("r", encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def _read_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _summarize(
    rows: list[dict[str, object]],
    *,
    group_keys: list[str],
    metric_keys: list[str],
) -> list[dict[str, object]]:
    groups: dict[tuple[object, ...], list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(tuple(row[key] for key in group_keys), []).append(row)

    summary_rows: list[dict[str, object]] = []
    for group_key, items in groups.items():
        out_row = {key: value for key, value in zip(group_keys, group_key)}
        n = len(items)
        out_row["n_seeds"] = n
        for metric in metric_keys:
            values = np.array([float(item[metric]) for item in items], dtype=np.float64)
            mean = float(values.mean())
            std = float(values.std(ddof=1)) if n > 1 else 0.0
            ci95 = 1.96 * std / math.sqrt(n) if n > 1 else 0.0
            out_row[f"{metric}_mean"] = round(mean, 6)
            out_row[f"{metric}_std"] = round(std, 6)
            out_row[f"{metric}_ci95"] = round(ci95, 6)
        summary_rows.append(out_row)

    summary_rows.sort(key=lambda row: tuple(row[key] for key in group_keys))
    return summary_rows


def _materialize_seed_snapshot(*, seed: int, artifact_prefix: str, smoke_summary: dict[str, object]) -> tuple[Path, Path, Path]:
    mlp_rows = _read_csv(Path(RESULTS_DIR) / "m3_activation_injection_mlp.csv")
    resnet_rows = _read_csv(Path(RESULTS_DIR) / "m3_activation_injection_resnet.csv")
    air_rows = [{"run_id": "R015", **row} for row in mlp_rows] + [{"run_id": "R016", **row} for row in resnet_rows]

    bundle_payload = {
        "seed": seed,
        "artifact_prefix": artifact_prefix,
        "smoke_summary": smoke_summary,
        "mlp_summary": _read_json(Path(RESULTS_DIR) / "m3_activation_injection_mlp.json"),
        "resnet_summary": _read_json(Path(RESULTS_DIR) / "m3_activation_injection_resnet.json"),
        "air_rows": air_rows,
        "source_latest_files": [
            (Path(RESULTS_DIR) / "m3_baseline_e_smoke.json").as_posix(),
            (Path(RESULTS_DIR) / "m3_activation_injection_mlp.json").as_posix(),
            (Path(RESULTS_DIR) / "m3_activation_injection_resnet.json").as_posix(),
            (Path(RESULTS_DIR) / "m3_activation_injection_mlp.csv").as_posix(),
            (Path(RESULTS_DIR) / "m3_activation_injection_resnet.csv").as_posix(),
        ],
    }

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    smoke_versioned, smoke_latest = write_versioned_json(
        Path(RESULTS_DIR) / f"{artifact_prefix}_seed{seed}_smoke_summary.json",
        smoke_summary,
        timestamp=timestamp,
    )
    air_versioned, air_latest = write_versioned_csv(
        Path(RESULTS_DIR) / f"{artifact_prefix}_seed{seed}_air_rows.csv",
        air_rows,
        fieldnames=list(air_rows[0].keys()),
        timestamp=timestamp,
    )
    bundle_versioned, bundle_latest = write_versioned_json(
        Path(RESULTS_DIR) / f"{artifact_prefix}_seed{seed}_bundle.json",
        bundle_payload,
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/experiment-bridge", smoke_versioned.as_posix(), "results", f"exp5 seed {seed} CRA smoke summary"),
            (manifest_ts, "/experiment-bridge", smoke_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", air_versioned.as_posix(), "results", f"exp5 seed {seed} AIR rows"),
            (manifest_ts, "/experiment-bridge", air_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", bundle_versioned.as_posix(), "results", f"exp5 seed {seed} bundle JSON"),
            (manifest_ts, "/experiment-bridge", bundle_latest.as_posix(), "results", "latest copy"),
        ]
    )
    return smoke_latest, air_latest, bundle_latest


def run_one_seed(
    *,
    seed: int,
    artifact_prefix: str,
    mlp_num_samples: int,
    resnet_num_samples: int,
    input_dim: int,
    hidden_dim: int,
    output_dim: int,
    base_layers: int,
    baseline_depth: int,
    mlp_topologies: list[int],
    mlp_target_hops: list[int],
    mlp_strengths: list[float],
    resnet_topologies: list[int],
    resnet_target_hops: list[int],
    resnet_strengths: list[float],
    quant_mode: str,
    baseline_model_version: str,
    mlp_model_version: str,
    resnet_model_version: str,
    data_root: str,
) -> tuple[Path, Path, Path]:
    print(
        f"[exp5-multiseed] running seed={seed} "
        f"mlp_samples={mlp_num_samples} resnet_samples={resnet_num_samples}"
    )

    mlp_inputs = build_random_vector_inputs(mlp_num_samples, input_dim, seed)
    smoke_inputs = mlp_inputs[:baseline_depth * 5 + 1]
    smoke_summary = run_baseline_e_sanity(
        model_name="MLP",
        model_slug="mlp",
        num_samples=min(len(smoke_inputs), 16),
        seed=seed,
        depth=baseline_depth,
        model_version=baseline_model_version,
        input_samples=smoke_inputs,
        create_shards_fn=lambda *, num_shards, seed: create_mlp_shards(
            input_dim,
            hidden_dim,
            output_dim,
            max(base_layers, num_shards),
            num_shards,
            seed=seed,
        ),
        latest_json_path=Path(RESULTS_DIR) / "m3_baseline_e_smoke.json",
        latest_csv_path=Path(RESULTS_DIR) / "m3_baseline_e_smoke.csv",
        data_source="synthetic Gaussian vectors",
    )

    run_activation_injection_experiment(
        model_name="MLP",
        model_slug="mlp",
        num_samples=mlp_num_samples,
        seed=seed,
        topologies=mlp_topologies,
        target_hops=mlp_target_hops,
        strengths=mlp_strengths,
        quant_mode=quant_mode,
        model_version=mlp_model_version,
        input_samples=mlp_inputs,
        create_shards_fn=lambda *, num_shards, seed: create_mlp_shards(
            input_dim,
            hidden_dim,
            output_dim,
            max(base_layers, num_shards),
            num_shards,
            seed=seed,
        ),
        latest_json_path=Path(RESULTS_DIR) / "m3_activation_injection_mlp.json",
        latest_csv_path=Path(RESULTS_DIR) / "m3_activation_injection_mlp.csv",
        data_source="synthetic Gaussian vectors",
        run_id="R015",
    )

    resnet_inputs = build_cifar10_inputs(resnet_num_samples, seed, root=data_root)
    run_activation_injection_experiment(
        model_name="ResNet",
        model_slug="resnet",
        num_samples=resnet_num_samples,
        seed=seed,
        topologies=resnet_topologies,
        target_hops=resnet_target_hops,
        strengths=resnet_strengths,
        quant_mode=quant_mode,
        model_version=resnet_model_version,
        input_samples=resnet_inputs,
        create_shards_fn=lambda *, num_shards, seed: create_resnet_shards(
            RESNET_NUM_CLASSES,
            RESNET_INPUT_CHANNELS,
            num_shards,
            seed=seed,
        ),
        latest_json_path=Path(RESULTS_DIR) / "m3_activation_injection_resnet.json",
        latest_csv_path=Path(RESULTS_DIR) / "m3_activation_injection_resnet.csv",
        data_source="CIFAR-10 test subset",
        run_id="R016",
    )

    return _materialize_seed_snapshot(seed=seed, artifact_prefix=artifact_prefix, smoke_summary=smoke_summary)


def aggregate_seed_snapshots(*, seeds: list[int], artifact_prefix: str, summary_prefix: str) -> tuple[Path, Path, Path, Path, Path]:
    smoke_raw_rows: list[dict[str, object]] = []
    air_raw_rows: list[dict[str, object]] = []
    source_files: list[str] = []

    for seed in seeds:
        bundle_path = Path(RESULTS_DIR) / f"{artifact_prefix}_seed{seed}_bundle.json"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Missing seed snapshot: {bundle_path.as_posix()}")
        payload = _read_json(bundle_path)
        source_files.append(bundle_path.as_posix())

        smoke = payload["smoke_summary"]
        smoke_raw_rows.append(
            {
                "seed": seed,
                "run_id": str(smoke["run_id"]),
                "model": str(smoke["model"]).lower(),
                "N": int(smoke["route_id"].split("_")[-1]),
                "accept_rate": float(smoke["accept_rate"]),
                "accepted_runs": float(smoke["accepted_runs"]),
                "num_samples": float(smoke["num_samples"]),
            }
        )

        for row in payload["air_rows"]:
            air_raw_rows.append(
                {
                    "seed": seed,
                    "run_id": row["run_id"],
                    "model": row["model"],
                    "N": int(row["N"]),
                    "target_hop": int(row["target_hop"]),
                    "strength": float(row["strength"]),
                    "baseline_e_air": float(row["baseline_e_air"]),
                    "method_c_air": float(row["method_c_air"]),
                    "injection_l2": float(row["injection_l2_mean"]),
                    "output_shift_l2": float(row["output_shift_l2_mean"]),
                    "alternate_gap_l2": float(row["alternate_gap_l2_mean"]),
                    "num_samples": float(row["num_samples"]),
                }
            )

    smoke_summary_rows = _summarize(
        smoke_raw_rows,
        group_keys=["run_id", "model", "N"],
        metric_keys=["accept_rate", "accepted_runs", "num_samples"],
    )
    air_summary_rows = _summarize(
        air_raw_rows,
        group_keys=["run_id", "model", "N", "target_hop", "strength"],
        metric_keys=["baseline_e_air", "method_c_air", "injection_l2", "output_shift_l2", "alternate_gap_l2", "num_samples"],
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    smoke_raw_versioned, smoke_raw_latest = write_versioned_csv(
        Path(RESULTS_DIR) / f"{summary_prefix}_smoke_raw.csv",
        smoke_raw_rows,
        fieldnames=list(smoke_raw_rows[0].keys()),
        timestamp=timestamp,
    )
    smoke_summary_versioned, smoke_summary_latest = write_versioned_csv(
        Path(RESULTS_DIR) / f"{summary_prefix}_smoke_summary.csv",
        smoke_summary_rows,
        fieldnames=list(smoke_summary_rows[0].keys()),
        timestamp=timestamp,
    )
    air_raw_versioned, air_raw_latest = write_versioned_csv(
        Path(RESULTS_DIR) / f"{summary_prefix}_raw.csv",
        air_raw_rows,
        fieldnames=list(air_raw_rows[0].keys()),
        timestamp=timestamp,
    )
    air_summary_versioned, air_summary_latest = write_versioned_csv(
        Path(RESULTS_DIR) / f"{summary_prefix}_summary.csv",
        air_summary_rows,
        fieldnames=list(air_summary_rows[0].keys()),
        timestamp=timestamp,
    )
    bundle_versioned, bundle_latest = write_versioned_json(
        Path(RESULTS_DIR) / f"{summary_prefix}_bundle.json",
        {
            "seeds": seeds,
            "artifact_prefix": artifact_prefix,
            "source_files": source_files,
            "smoke_raw_rows": smoke_raw_rows,
            "smoke_summary_rows": smoke_summary_rows,
            "air_raw_rows": air_raw_rows,
            "air_summary_rows": air_summary_rows,
        },
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/experiment-bridge", smoke_raw_versioned.as_posix(), "results", "exp5 multiseed smoke raw table"),
            (manifest_ts, "/experiment-bridge", smoke_raw_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", smoke_summary_versioned.as_posix(), "results", "exp5 multiseed smoke summary table"),
            (manifest_ts, "/experiment-bridge", smoke_summary_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", air_raw_versioned.as_posix(), "results", "exp5 multiseed AIR raw table"),
            (manifest_ts, "/experiment-bridge", air_raw_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", air_summary_versioned.as_posix(), "results", "exp5 multiseed AIR summary table"),
            (manifest_ts, "/experiment-bridge", air_summary_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", bundle_versioned.as_posix(), "results", "exp5 multiseed bundle JSON"),
            (manifest_ts, "/experiment-bridge", bundle_latest.as_posix(), "results", "latest copy"),
        ]
    )
    return smoke_summary_latest, air_raw_latest, air_summary_latest, smoke_raw_latest, bundle_latest


def main() -> None:
    args = _parse_args()

    if args.command == "run-seed":
        paths = run_one_seed(
            seed=args.seed,
            artifact_prefix=args.artifact_prefix,
            mlp_num_samples=args.mlp_num_samples,
            resnet_num_samples=args.resnet_num_samples,
            input_dim=args.input_dim,
            hidden_dim=args.hidden_dim,
            output_dim=args.output_dim,
            base_layers=args.base_layers,
            baseline_depth=args.baseline_depth,
            mlp_topologies=args.mlp_topologies,
            mlp_target_hops=args.mlp_target_hops,
            mlp_strengths=args.mlp_strengths,
            resnet_topologies=args.resnet_topologies,
            resnet_target_hops=args.resnet_target_hops,
            resnet_strengths=args.resnet_strengths,
            quant_mode=args.quant_mode,
            baseline_model_version=args.baseline_model_version,
            mlp_model_version=args.mlp_model_version,
            resnet_model_version=args.resnet_model_version,
            data_root=args.data_root,
        )
        print("seed_snapshot_files=" + ",".join(path.as_posix() for path in paths))
        return

    if args.command == "aggregate":
        paths = aggregate_seed_snapshots(seeds=args.seeds, artifact_prefix=args.artifact_prefix, summary_prefix=args.summary_prefix)
        print("aggregate_files=" + ",".join(path.as_posix() for path in paths))
        return

    if args.command == "run-all":
        for seed in args.seeds:
            run_one_seed(
                seed=seed,
                artifact_prefix=args.artifact_prefix,
                mlp_num_samples=args.mlp_num_samples,
                resnet_num_samples=args.resnet_num_samples,
                input_dim=args.input_dim,
                hidden_dim=args.hidden_dim,
                output_dim=args.output_dim,
                base_layers=args.base_layers,
                baseline_depth=args.baseline_depth,
                mlp_topologies=args.mlp_topologies,
                mlp_target_hops=args.mlp_target_hops,
                mlp_strengths=args.mlp_strengths,
                resnet_topologies=args.resnet_topologies,
                resnet_target_hops=args.resnet_target_hops,
                resnet_strengths=args.resnet_strengths,
                quant_mode=args.quant_mode,
                baseline_model_version=args.baseline_model_version,
                mlp_model_version=args.mlp_model_version,
                resnet_model_version=args.resnet_model_version,
                data_root=args.data_root,
            )
        paths = aggregate_seed_snapshots(seeds=args.seeds, artifact_prefix=args.artifact_prefix, summary_prefix=args.summary_prefix)
        print("aggregate_files=" + ",".join(path.as_posix() for path in paths))


if __name__ == "__main__":
    main()
