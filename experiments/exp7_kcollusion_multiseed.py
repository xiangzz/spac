"""Targeted multi-seed runner and aggregator for Experiment 7 k-collusion results."""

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

from src.config import RESULTS_DIR
from experiments.exp7_kcollusion import run_exp7_kcollusion
from src.utils.artifacts import append_manifest, write_versioned_csv, write_versioned_json


DEFAULT_SEEDS = [42, 52, 62, 72, 82]


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    def add_shared_run_args(target: argparse.ArgumentParser) -> None:
        target.add_argument("--num-samples", type=int, default=64)
        target.add_argument("--device", type=str, default="cpu", choices=["auto", "cpu", "cuda"])
        target.add_argument("--artifact-prefix", type=str, default="exp7_kcollusion_multiseed")

    run_seed = subparsers.add_parser("run-seed", help="run Experiment 7 for one seed")
    add_shared_run_args(run_seed)
    run_seed.add_argument("--seed", type=int, required=True)

    aggregate = subparsers.add_parser("aggregate", help="aggregate seed snapshots")
    aggregate.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    aggregate.add_argument("--artifact-prefix", type=str, default="exp7_kcollusion_multiseed")
    aggregate.add_argument("--summary-prefix", type=str, default="multiseed_exp7_kcollusion")

    run_all = subparsers.add_parser("run-all", help="run Experiment 7 for multiple seeds and aggregate")
    run_all.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    add_shared_run_args(run_all)
    run_all.add_argument("--summary-prefix", type=str, default="multiseed_exp7_kcollusion")

    return parser.parse_args()


def _read_json(path: str | Path) -> dict:
    with Path(path).open("r", encoding="utf-8") as handle:
        return json.load(handle)


def _summarize(rows: list[dict[str, object]], *, group_keys: list[str], metric_keys: list[str]) -> list[dict[str, object]]:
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

    summary_rows.sort(
        key=lambda row: (
            row["model"],
            int(row["N"]),
            int(row["k"]),
            row["corruption_pattern"],
            row["corrupted_indices"],
            row["attack_type"],
        )
    )
    return summary_rows


def _materialize_seed_snapshot(*, seed: int, artifact_prefix: str, rows: list[dict[str, str]], num_samples: int, device: str) -> Path:
    payload = {
        "seed": seed,
        "artifact_prefix": artifact_prefix,
        "num_samples": num_samples,
        "device": device,
        "rows": rows,
    }
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    bundle_versioned, bundle_latest = write_versioned_json(
        Path(RESULTS_DIR) / f"{artifact_prefix}_seed{seed}_bundle.json",
        payload,
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/experiment-bridge", bundle_versioned.as_posix(), "results", f"exp7 k-collusion seed {seed} bundle"),
            (manifest_ts, "/experiment-bridge", bundle_latest.as_posix(), "results", "latest copy"),
        ]
    )
    return bundle_latest


def run_one_seed(*, seed: int, artifact_prefix: str, num_samples: int, device: str) -> Path:
    print(f"[exp7-kcollusion-multiseed] running seed={seed} num_samples={num_samples} device={device}")
    rows = run_exp7_kcollusion(base_seed=seed, num_samples=num_samples, device_arg=device)
    return _materialize_seed_snapshot(
        seed=seed,
        artifact_prefix=artifact_prefix,
        rows=rows,
        num_samples=num_samples,
        device=device,
    )


def aggregate_seed_snapshots(*, seeds: list[int], artifact_prefix: str, summary_prefix: str) -> tuple[Path, Path, Path]:
    raw_rows: list[dict[str, object]] = []
    source_files: list[str] = []

    for seed in seeds:
        bundle_path = Path(RESULTS_DIR) / f"{artifact_prefix}_seed{seed}_bundle.json"
        if not bundle_path.exists():
            raise FileNotFoundError(f"Missing seed snapshot: {bundle_path.as_posix()}")
        payload = _read_json(bundle_path)
        source_files.append(bundle_path.as_posix())
        for row in payload["rows"]:
            raw_rows.append(
                {
                    "seed": seed,
                    "model": row["model"],
                    "N": int(row["N"]),
                    "k": int(row["k"]),
                    "N_minus_k": int(row["N_minus_k"]),
                    "corruption_pattern": row["corruption_pattern"],
                    "corrupted_indices": row["corrupted_indices"],
                    "attack_type": row["attack_type"],
                    "forged_ASR": float(row["forged_ASR"]),
                    "bound_satisfied": int(row["bound_satisfied"]),
                }
            )

    summary_rows = _summarize(
        raw_rows,
        group_keys=["model", "N", "k", "N_minus_k", "corruption_pattern", "corrupted_indices", "attack_type"],
        metric_keys=["forged_ASR", "bound_satisfied"],
    )

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    raw_versioned, raw_latest = write_versioned_csv(
        Path(RESULTS_DIR) / f"{summary_prefix}_raw.csv",
        raw_rows,
        fieldnames=list(raw_rows[0].keys()),
        timestamp=timestamp,
    )
    summary_versioned, summary_latest = write_versioned_csv(
        Path(RESULTS_DIR) / f"{summary_prefix}_summary.csv",
        summary_rows,
        fieldnames=list(summary_rows[0].keys()),
        timestamp=timestamp,
    )
    bundle_versioned, bundle_latest = write_versioned_json(
        Path(RESULTS_DIR) / f"{summary_prefix}_bundle.json",
        {
            "seeds": seeds,
            "artifact_prefix": artifact_prefix,
            "source_files": source_files,
            "raw_rows": raw_rows,
            "summary_rows": summary_rows,
        },
        timestamp=timestamp,
    )

    manifest_ts = datetime.now().strftime("%Y-%m-%d %H:%M")
    append_manifest(
        [
            (manifest_ts, "/experiment-bridge", raw_versioned.as_posix(), "results", "exp7 k-collusion multiseed raw table"),
            (manifest_ts, "/experiment-bridge", raw_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", summary_versioned.as_posix(), "results", "exp7 k-collusion multiseed summary table"),
            (manifest_ts, "/experiment-bridge", summary_latest.as_posix(), "results", "latest copy"),
            (manifest_ts, "/experiment-bridge", bundle_versioned.as_posix(), "results", "exp7 k-collusion multiseed bundle"),
            (manifest_ts, "/experiment-bridge", bundle_latest.as_posix(), "results", "latest copy"),
        ]
    )
    return raw_latest, summary_latest, bundle_latest


def main() -> None:
    args = _parse_args()

    if args.command == "run-seed":
        path = run_one_seed(
            seed=args.seed,
            artifact_prefix=args.artifact_prefix,
            num_samples=args.num_samples,
            device=args.device,
        )
        print(f"seed_snapshot_file={path.as_posix()}")
        return

    if args.command == "aggregate":
        paths = aggregate_seed_snapshots(
            seeds=args.seeds,
            artifact_prefix=args.artifact_prefix,
            summary_prefix=args.summary_prefix,
        )
        print("aggregate_files=" + ",".join(path.as_posix() for path in paths))
        return

    if args.command == "run-all":
        for seed in args.seeds:
            run_one_seed(
                seed=seed,
                artifact_prefix=args.artifact_prefix,
                num_samples=args.num_samples,
                device=args.device,
            )
        paths = aggregate_seed_snapshots(
            seeds=args.seeds,
            artifact_prefix=args.artifact_prefix,
            summary_prefix=args.summary_prefix,
        )
        print("aggregate_files=" + ",".join(path.as_posix() for path in paths))


if __name__ == "__main__":
    main()
